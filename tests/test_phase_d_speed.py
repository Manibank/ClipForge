"""
Phase D tests: parallel Whisper chunking, RAM-aware worker count, model size
selection, checkpoint resume and rolling ETA timings.
"""
from __future__ import annotations

import json
import time
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from clipforge.config import load_config
from clipforge.pipeline.timings import get_sec_per_media_min, record_timing
from clipforge.pipeline.transcribe import (
    SegmentItem,
    Transcriber,
    WordItem,
    _normalize_model_size,
    cut_wav_chunk,
)


def _make_wav(path: Path, seconds: float = 3.0, rate: int = 8000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))


def _cfg(tmp_path, workers=4, threads=0, beam=1, chunk_len=1):
    cfg, _ = load_config("laptop_cpu")
    cfg.whisper.workers = workers
    cfg.whisper.threads = threads
    cfg.whisper.beam_size = beam
    cfg.whisper.chunk_len_s = chunk_len
    cfg.paths.cache = str(tmp_path / "cache")
    return cfg


def test_model_size_aliases():
    assert _normalize_model_size("large-v3-turbo") == "whisper_large_v3_turbo"
    assert _normalize_model_size("small.en") == "whisper_small_en"
    assert _normalize_model_size("small_en") == "whisper_small_en"
    assert _normalize_model_size("") is None


def test_worker_plan_defaults_and_ram_guard(tmp_path):
    cfg = _cfg(tmp_path, workers=4, threads=0, beam=1)
    tr = Transcriber(cfg)
    with patch("clipforge.pipeline.transcribe._available_ram_gb", return_value=32.0):
        plan = tr.worker_plan()
    assert plan["workers"] == 4
    assert plan["threads"] >= 1
    assert plan["beam_size"] == 1
    assert plan["model"] and (
        plan["model"].endswith(".bin") or plan["model"] in ("whisper_large_v3_turbo", "unavailable")
    )

    # 6 GB free -> (6 - 3) / 1.5 = 2 workers, never below 1.
    with patch("clipforge.pipeline.transcribe._available_ram_gb", return_value=6.0):
        assert tr.effective_workers() == 2
    with patch("clipforge.pipeline.transcribe._available_ram_gb", return_value=4.0):
        assert tr.effective_workers() == 1

    cfg.whisper.threads = 2
    assert tr.threads_per_worker() == 2


def test_parallel_chunks_keep_source_order(tmp_path):
    cfg = _cfg(tmp_path, workers=3, chunk_len=1)
    audio = tmp_path / "audio.wav"
    _make_wav(audio, seconds=3.0)
    work = tmp_path / "work"

    tr = Transcriber(cfg)
    tr.is_available = lambda: True  # type: ignore[assignment]

    def fake_chunk(chunk_wav: Path, time_offset_s: float):
        # Finish later chunks first to prove ordering comes from chunk index.
        time.sleep(0.05 * (3 - int(time_offset_s)))
        return [SegmentItem(
            id=0, start=time_offset_s, end=time_offset_s + 1.0,
            text=f"chunk{int(time_offset_s)}",
            words=[WordItem(f"w{int(time_offset_s)}", time_offset_s, time_offset_s + 1.0)],
        )]

    tr.transcribe_chunk = fake_chunk  # type: ignore[assignment]
    result = tr.transcribe(audio, "s1", 3.0, work)
    assert [s.text for s in result.segments] == ["chunk0", "chunk1", "chunk2"]
    assert [s.start for s in result.segments] == [0.0, 1.0, 2.0]
    assert [s.id for s in result.segments] == [0, 1, 2]

    checkpoints = sorted((work / "checkpoints").glob("chunk_*.json"))
    assert len(checkpoints) == 3
    assert not list((work / "checkpoints").glob("temp_*.wav"))


def test_finished_chunks_resume_without_retranscribing(tmp_path):
    cfg = _cfg(tmp_path, workers=2, chunk_len=1)
    audio = tmp_path / "audio.wav"
    _make_wav(audio, seconds=2.0)
    work = tmp_path / "work"

    tr = Transcriber(cfg)
    tr.is_available = lambda: True  # type: ignore[assignment]
    calls = {"n": 0}

    def fake_chunk(chunk_wav: Path, time_offset_s: float):
        calls["n"] += 1
        return [SegmentItem(
            id=0, start=time_offset_s, end=time_offset_s + 1.0,
            text=f"c{int(time_offset_s)}", words=[],
        )]

    tr.transcribe_chunk = fake_chunk  # type: ignore[assignment]
    tr.transcribe(audio, "s1", 2.0, work)
    assert calls["n"] == 2

    # Drop only the merged transcript; checkpoints must let us resume.
    (work / "transcript.json").unlink()
    tr.transcribe_chunk = lambda *a, **k: (_ for _ in ()).throw(AssertionError("re-ran whisper"))  # type: ignore[assignment]
    result = tr.transcribe(audio, "s1", 2.0, work)
    assert [s.text for s in result.segments] == ["c0", "c1"]


def test_transcript_cache_is_reused(tmp_path):
    cfg = _cfg(tmp_path, workers=1, chunk_len=1)
    audio = tmp_path / "audio.wav"
    _make_wav(audio, seconds=1.0)
    work = tmp_path / "work"
    work.mkdir(parents=True)
    (work / "transcript.json").write_text(json.dumps({
        "source_id": "s1", "duration_s": 1.0,
        "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "cached", "words": []}],
    }), encoding="utf-8")

    tr = Transcriber(cfg)
    tr.transcribe_chunk = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run"))  # type: ignore[assignment]
    result = tr.transcribe(audio, "s1", 1.0, work)
    assert result.segments[0].text == "cached"


def test_cut_wav_chunk_writes_requested_slice(tmp_path):
    src = tmp_path / "src.wav"
    _make_wav(src, seconds=4.0, rate=8000)
    out = tmp_path / "part.wav"
    cut_wav_chunk(src, out, start_s=1.0, dur_s=2.0)
    with wave.open(str(out), "rb") as wf:
        assert wf.getnframes() == pytest.approx(16000, abs=10)


def test_record_timing_uses_rolling_average(tmp_path):
    cfg = _cfg(tmp_path)
    # 1 minute of media, 60 s of work => 60 sec per media min
    record_timing(cfg, "laptop_cpu", "transcribe", 60.0, 60.0)
    assert get_sec_per_media_min(cfg, "laptop_cpu", "transcribe") == pytest.approx(60.0)
    # A faster second run pulls the rolling average down but not to 10.
    record_timing(cfg, "laptop_cpu", "transcribe", 10.0, 60.0)
    rate = get_sec_per_media_min(cfg, "laptop_cpu", "transcribe")
    assert 10.0 < rate < 60.0
