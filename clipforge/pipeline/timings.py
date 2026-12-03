"""
Throughput timing cache, ETA estimation, Rich progress helpers, and 30s heartbeat monitor.
Stores seconds-of-work per media-minute per stage and per hardware profile in cache/timings.json.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from clipforge.config import ClipForgeConfig, resolve

console = Console()

# Conservative defaults: seconds of wall-clock work per 1 minute of source media
DEFAULT_SEC_PER_MEDIA_MIN: Dict[str, Dict[str, float]] = {
    "home_rx580": {
        "audio_extract": 1.5,
        "transcribe": 12.0,
        "signals": 3.0,
        "candidates": 2.0,
        "judge": 25.0,
        "render": 20.0,
    },
    "laptop_cpu": {
        "audio_extract": 2.5,
        "transcribe": 40.0,
        "signals": 5.0,
        "candidates": 3.0,
        "judge": 60.0,
        "render": 45.0,
    },
    "default": {
        "audio_extract": 2.0,
        "transcribe": 25.0,
        "signals": 4.0,
        "candidates": 2.5,
        "judge": 40.0,
        "render": 30.0,
    },
}


def get_timings_path(cfg: ClipForgeConfig) -> Path:
    return resolve(cfg.paths.cache) / "timings.json"


def load_timings(timings_path: Path) -> Dict[str, Any]:
    if not timings_path.exists():
        return {}
    try:
        return json.loads(timings_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_timings(timings_path: Path, data: Dict[str, Any]) -> None:
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_sec_per_media_min(
    cfg: ClipForgeConfig,
    profile_name: str,
    stage: str,
) -> float:
    data = load_timings(get_timings_path(cfg))
    prof_data = data.get(profile_name, {})
    if stage in prof_data and isinstance(prof_data[stage], dict):
        val = float(prof_data[stage].get("sec_per_media_min", 0.0))
        if val > 0:
            return val
    defaults = DEFAULT_SEC_PER_MEDIA_MIN.get(profile_name, DEFAULT_SEC_PER_MEDIA_MIN["default"])
    return defaults.get(stage, 10.0)


def estimate_stage_s(
    cfg: ClipForgeConfig,
    profile_name: str,
    stage: str,
    media_duration_s: float,
) -> float:
    media_min = max(0.1, media_duration_s / 60.0)
    return get_sec_per_media_min(cfg, profile_name, stage) * media_min


def estimate_total_s(
    cfg: ClipForgeConfig,
    profile_name: str,
    stages: List[str],
    media_duration_s: float,
) -> float:
    return sum(estimate_stage_s(cfg, profile_name, st, media_duration_s) for st in stages)


def format_estimate(est_s: float) -> str:
    if est_s < 30.0:
        return "Estimated ~<1 min"
    mins = max(1, int(round(est_s / 60.0)))
    return f"Estimated ~{mins} min"


def record_timing(
    cfg: ClipForgeConfig,
    profile_name: str,
    stage: str,
    work_s: float,
    media_duration_s: float,
) -> None:
    if work_s <= 0 or media_duration_s <= 0:
        return
    media_min = max(0.05, media_duration_s / 60.0)
    rate = work_s / media_min
    path = get_timings_path(cfg)
    data = load_timings(path)
    prof_data = data.setdefault(profile_name, {})
    entry = prof_data.get(stage)
    if isinstance(entry, dict) and entry.get("samples", 0) > 0:
        recent = [float(v) for v in entry.get("recent", []) if v]
        recent = (recent + [round(rate, 3)])[-5:]
        new_rate = round(sum(recent) / len(recent), 3)
        samples = int(entry["samples"]) + 1
    else:
        recent = [round(rate, 3)]
        new_rate = round(rate, 3)
        samples = 1
    prof_data[stage] = {
        "sec_per_media_min": new_rate,
        "samples": samples,
        "recent": recent,
    }
    save_timings(path, data)


def parse_ffmpeg_progress_line(line: str) -> Optional[float]:
    """Parse ffmpeg `-progress pipe:1` line into seconds elapsed."""
    s = line.strip()
    if s.startswith("out_time_us="):
        try:
            us = int(s.split("=", 1)[1])
            return max(0.0, us / 1_000_000.0)
        except Exception:
            return None
    if s.startswith("out_time_ms="):
        try:
            # ffmpeg's out_time_ms is actually microseconds in many builds
            val = int(s.split("=", 1)[1])
            return max(0.0, val / 1_000_000.0)
        except Exception:
            return None
    if s.startswith("out_time="):
        raw = s.split("=", 1)[1].strip()
        if raw and raw != "N/A":
            try:
                parts = raw.split(":")
                if len(parts) == 3:
                    return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
            except Exception:
                return None
    return None


def make_rich_progress() -> Progress:
    """Create a standard Rich progress bar with percent, elapsed, and ETA."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


class HeartbeatMonitor:
    """Prints a heartbeat line at least every interval_s seconds if no progress is reported."""

    def __init__(self, stage: str, waiting_on: str, interval_s: float = 30.0) -> None:
        self.stage = stage
        self.waiting_on = waiting_on
        self.interval_s = interval_s
        self._start = time.monotonic()
        self._last_touch = self._start
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def touch(self, waiting_on: Optional[str] = None) -> None:
        self._last_touch = time.monotonic()
        if waiting_on is not None:
            self.waiting_on = waiting_on

    def _run(self) -> None:
        while not self._stop.wait(timeout=1.0):
            now = time.monotonic()
            if (now - self._last_touch) >= self.interval_s:
                elapsed = int(now - self._start)
                console.print(
                    f"[dim]Still running {self.stage}: waiting on {self.waiting_on} ({elapsed}s elapsed)...[/dim]"
                )
                self._last_touch = now

    def __enter__(self) -> "HeartbeatMonitor":
        self._start = time.monotonic()
        self._last_touch = self._start
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"Heartbeat-{self.stage}")
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
