"""
Phase 1 acceptance tests.
Acceptance requirements (§16):
- Job queue + scheduler + disk guard
- Ingest (VFR detect, audio extraction, offset compensation)
- Whisper stage (chunked, resumable)
- Signals & candidate ranking (planted loud/laughing segment ranked in top N)
- Disk guard blocks job when free space is faked low
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from clipforge.config import load_config
from clipforge.pipeline.candidates import generate_candidates
from clipforge.pipeline.ingest import compute_source_id, extract_audio, ingest_source, probe_file
from clipforge.pipeline.signals import compute_signals
from clipforge.pipeline.transcribe import SegmentItem, Transcriber, TranscriptResult, WordItem
from clipforge.scheduler.disk_guard import DiskGuard, DiskGuardError
from clipforge.scheduler.queue import JobQueue, JobState, Scheduler


def _create_synthetic_wav(path: Path, duration_s: float = 30.0, loud_sec: int = 10) -> Path:
    """Generate a 16kHz mono 16-bit PCM WAV with a loud burst at loud_sec."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 16000
    total_samples = int(duration_s * rate)
    t = np.linspace(0, duration_s, total_samples, endpoint=False, dtype=np.float32)

    # Base low-level background noise + tone
    audio = 0.05 * np.sin(2 * np.pi * 440 * t)

    # Planted loud burst at loud_sec for 3 seconds
    burst_mask = (t >= loud_sec) & (t <= (loud_sec + 3.0))
    audio[burst_mask] += 0.8 * np.sin(2 * np.pi * 880 * t[burst_mask])

    audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(audio_int16.tobytes())

    return path


class TestDiskGuard:
    def test_disk_guard_normal(self):
        cfg, _ = load_config(profile_name="laptop_cpu")
        guard = DiskGuard(cfg)
        free = guard.get_free_gb()
        assert free > 0.0

    def test_disk_guard_blocks_when_space_low(self, monkeypatch):
        cfg, _ = load_config(profile_name="laptop_cpu")
        guard = DiskGuard(cfg)
        # Mock get_free_gb to return only 5 GB (below cfg.disk.min_free_gb = 20)
        monkeypatch.setattr(guard, "get_free_gb", lambda target=None: 5.0)

        assert guard.check_space(1.0) is False
        with pytest.raises(DiskGuardError):
            guard.assert_space(1.0)


class TestJobQueue:
    def test_queue_lifecycle(self, tmp_path):
        db_path = tmp_path / "test_jobs.db"
        queue = JobQueue(db_path)

        job = queue.enqueue("j001", "scan", {"source_id": "s_test", "estimated_space_gb": 0.5})
        assert job.state == JobState.QUEUED

        popped = queue.pop_next_queued()
        assert popped is not None
        assert popped.id == "j001"

        queue.update_state("j001", JobState.RUNNING, progress=0.5)
        running = queue.get_job("j001")
        assert running.state == JobState.RUNNING
        assert running.progress == 0.5

        queue.update_state("j001", JobState.DONE, progress=1.0)
        done = queue.get_job("j001")
        assert done.state == JobState.DONE
        assert done.progress == 1.0


class TestScheduler:
    def test_scheduler_executes_job(self, tmp_path, monkeypatch):
        cfg, _ = load_config(profile_name="laptop_cpu")
        cfg.scheduler.job_db = str(tmp_path / "sched_jobs.db")
        scheduler = Scheduler(cfg)

        job_executed = False

        def dummy_handler(job, progress_cb):
            nonlocal job_executed
            progress_cb(0.5)
            job_executed = True

        scheduler.register_handler("test_job", dummy_handler)
        scheduler.start()

        try:
            scheduler.submit("job_test_1", "test_job", {"estimated_space_gb": 0.1})
            time.sleep(1.0)
            assert job_executed is True
            job = scheduler.queue.get_job("job_test_1")
            assert job.state == JobState.DONE
        finally:
            scheduler.stop()


class TestSignalsAndCandidates:
    def test_planted_loud_segment_ranked_in_top_n(self, tmp_path):
        cfg, _ = load_config(profile_name="laptop_cpu")
        wav_path = tmp_path / "audio.wav"
        _create_synthetic_wav(wav_path, duration_s=40.0, loud_sec=15)

        # Mock transcript with laugh text around the loud sec
        words = [
            WordItem(word="hello", start=1.0, end=2.0),
            WordItem(word="world", start=2.1, end=3.0),
            WordItem(word="this", start=13.0, end=13.5),
            WordItem(word="is", start=13.6, end=14.0),
            WordItem(word="hilarious", start=14.1, end=15.0),
            WordItem(word="hahaha", start=15.1, end=17.0),
            WordItem(word="omg", start=17.1, end=18.0),
            WordItem(word="done", start=30.0, end=31.0),
        ]
        transcript = TranscriptResult(
            source_id="s_mock",
            duration_s=40.0,
            segments=[SegmentItem(id=0, start=1.0, end=31.0, text="hello world hilarious hahaha omg done", words=words)],
        )

        timeline = compute_signals(
            source_id="s_mock",
            wav_path=wav_path,
            duration_s=40.0,
            transcript=transcript,
            cfg=cfg,
            work_dir=tmp_path,
        )

        candidates = generate_candidates(
            timeline=timeline,
            transcript=transcript,
            cfg=cfg,
            work_dir=tmp_path,
        )

        assert len(candidates) > 0
        top_candidate = candidates[0]
        # The peak was at second 15; candidate range should encompass it
        assert top_candidate.start <= 16.0
        assert top_candidate.end >= 15.0
        assert top_candidate.suggested_type == "funny"


class TestWhisperResumable:
    def test_chunked_checkpoint_resumption(self, tmp_path):
        cfg, _ = load_config(profile_name="laptop_cpu")
        cfg.whisper.chunk_len_s = 10  # 10s chunks

        wav_path = tmp_path / "audio.wav"
        _create_synthetic_wav(wav_path, duration_s=25.0)

        transcriber = Transcriber(cfg)
        checkpoints_dir = tmp_path / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        # Pre-seed finished chunk 0 checkpoint
        pre_chunk = [
            {
                "id": 0,
                "start": 0.0,
                "end": 9.9,
                "text": "first pre-existing chunk",
                "words": [{"word": "first", "start": 0.0, "end": 1.0, "confidence": 1.0}],
            }
        ]
        with open(checkpoints_dir / "chunk_0000.json", "w", encoding="utf-8") as f:
            json.dump(pre_chunk, f)

        res = transcriber.transcribe(
            audio_wav=wav_path,
            source_id="s_resume_test",
            total_duration_s=25.0,
            work_dir=tmp_path,
        )

        assert len(res.segments) >= 2
        # Verify first chunk was loaded from checkpoint
        assert res.segments[0].text == "first pre-existing chunk"
