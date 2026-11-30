"""
SQLite Job Queue & Resource Scheduler.
Manages persistent job queue, status updates, cancellation, and GPU/model residency.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.scheduler.disk_guard import DiskGuard

log = get_logger("scheduler.queue")


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELED = "canceled"


class ResidencyState(str, Enum):
    NONE = "none"
    LLM_TEXT = "llm_text"
    LLM_VISION = "llm_vision"
    WHISPER = "whisper"
    ENCODE = "encode"


@dataclass
class JobRecord:
    id: str
    kind: str
    params: Dict[str, Any]
    state: JobState = JobState.QUEUED
    progress: float = 0.0
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


class JobQueue:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    params TEXT NOT NULL,
                    state TEXT NOT NULL,
                    progress REAL DEFAULT 0.0,
                    error TEXT,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL
                )
            """)
            conn.commit()

    def enqueue(self, job_id: str, kind: str, params: Dict[str, Any]) -> JobRecord:
        record = JobRecord(id=job_id, kind=kind, params=params)
        with self._lock, self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs (id, kind, params, state, progress, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (record.id, record.kind, json.dumps(record.params), record.state.value, record.progress, record.error, record.created_at),
            )
            conn.commit()
        return record

    def update_state(
        self,
        job_id: str,
        state: JobState,
        progress: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        now = time.time()
        with self._lock, self._get_conn() as conn:
            if state == JobState.RUNNING:
                conn.execute(
                    "UPDATE jobs SET state = ?, started_at = coalesce(started_at, ?) WHERE id = ?",
                    (state.value, now, job_id),
                )
            elif state in (JobState.DONE, JobState.FAILED, JobState.CANCELED):
                conn.execute(
                    "UPDATE jobs SET state = ?, finished_at = ?, error = coalesce(?, error) WHERE id = ?",
                    (state.value, now, error, job_id),
                )
            if progress is not None:
                conn.execute("UPDATE jobs SET progress = ? WHERE id = ?", (progress, job_id))
            conn.commit()

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock, self._get_conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return JobRecord(
                id=row["id"],
                kind=row["kind"],
                params=json.loads(row["params"]),
                state=JobState(row["state"]),
                progress=row["progress"],
                error=row["error"],
                created_at=row["created_at"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
            )

    def list_jobs(self, limit: int = 50) -> List[JobRecord]:
        with self._lock, self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [
                JobRecord(
                    id=row["id"],
                    kind=row["kind"],
                    params=json.loads(row["params"]),
                    state=JobState(row["state"]),
                    progress=row["progress"],
                    error=row["error"],
                    created_at=row["created_at"],
                    started_at=row["started_at"],
                    finished_at=row["finished_at"],
                )
                for row in rows
            ]

    def pop_next_queued(self) -> Optional[JobRecord]:
        with self._lock, self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE state = ? ORDER BY created_at ASC LIMIT 1",
                (JobState.QUEUED.value,),
            ).fetchone()
            if not row:
                return None
            return JobRecord(
                id=row["id"],
                kind=row["kind"],
                params=json.loads(row["params"]),
                state=JobState(row["state"]),
                progress=row["progress"],
                error=row["error"],
                created_at=row["created_at"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
            )


class ResidencyManager:
    """Manages exclusive GPU / process residency."""

    def __init__(self, exclusive_gpu: bool = False, llm_manager: Optional[Any] = None) -> None:
        self.exclusive_gpu = exclusive_gpu
        self.llm_manager = llm_manager
        self._current_state = ResidencyState.NONE
        self._lock = threading.Lock()

    @property
    def current_state(self) -> ResidencyState:
        return self._current_state

    def acquire(self, target: ResidencyState) -> None:
        with self._lock:
            if not self.exclusive_gpu:
                self._current_state = target
                return

            if self._current_state == target:
                return

            log.info("Residency transition: %s -> %s", self._current_state, target)
            if self._current_state in (ResidencyState.LLM_TEXT, ResidencyState.LLM_VISION):
                if self.llm_manager and hasattr(self.llm_manager, "stop"):
                    self.llm_manager.stop()

            self._current_state = target

    def release(self, target: ResidencyState) -> None:
        with self._lock:
            if self._current_state == target:
                self._current_state = ResidencyState.NONE


class Scheduler:
    """Background worker processing jobs from the queue."""

    def __init__(self, cfg: ClipForgeConfig, llm_manager: Optional[Any] = None) -> None:
        self.cfg = cfg
        self.disk_guard = DiskGuard(cfg)
        self.db_path = resolve(cfg.scheduler.job_db)
        self.queue = JobQueue(self.db_path)
        self.residency = ResidencyManager(
            exclusive_gpu=cfg.scheduler.exclusive_gpu,
            llm_manager=llm_manager,
        )
        self._handlers: Dict[str, Callable[[JobRecord, Callable[[float], None]], Any]] = {}
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._cancel_requested: set[str] = set()

    def register_handler(self, kind: str, handler: Callable[[JobRecord, Callable[[float], None]], Any]) -> None:
        self._handlers[kind] = handler

    def submit(self, job_id: str, kind: str, params: Dict[str, Any]) -> JobRecord:
        return self.queue.enqueue(job_id, kind, params)

    def cancel(self, job_id: str) -> None:
        self._cancel_requested.add(job_id)
        self.queue.update_state(job_id, JobState.CANCELED, error="Canceled by user")

    def is_canceled(self, job_id: str) -> bool:
        return job_id in self._cancel_requested

    def start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._run_loop, daemon=True, name="SchedulerWorker")
        self._worker_thread.start()
        log.info("Scheduler background worker started.")

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5)
        log.info("Scheduler worker stopped.")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self.queue.pop_next_queued()
            if not job:
                time.sleep(0.5)
                continue

            if self.is_canceled(job.id):
                continue

            handler = self._handlers.get(job.kind)
            if not handler:
                self.queue.update_state(job.id, JobState.FAILED, error=f"No handler registered for {job.kind}")
                continue

            # Disk check before job
            estimated_space = job.params.get("estimated_space_gb", 1.0)
            if not self.disk_guard.check_space(estimated_space):
                self.queue.update_state(
                    job.id,
                    JobState.FAILED,
                    error=f"Disk space too low (< {self.cfg.disk.min_free_gb} GB free)"
                )
                continue

            self.queue.update_state(job.id, JobState.RUNNING, progress=0.0)

            def progress_cb(pct: float) -> None:
                self.queue.update_state(job.id, JobState.RUNNING, progress=max(0.0, min(1.0, pct)))

            try:
                log.info("Starting job %s [%s]", job.id, job.kind)
                handler(job, progress_cb)
                if not self.is_canceled(job.id):
                    self.queue.update_state(job.id, JobState.DONE, progress=1.0)
                    log.info("Job %s completed successfully", job.id)
            except Exception as e:
                log.exception("Job %s failed: %s", job.id, e)
                self.queue.update_state(job.id, JobState.FAILED, error=str(e))
