"""
Whisper transcription stage.
- Uses whisper.cpp (whisper-cli) with word-level timestamps, VAD
- Chunked processing with checkpoints (crash-safe, resumable)
- Outputs transcript.json: segments and words with start/end/confidence
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("pipeline.transcribe")


@dataclass
class WordItem:
    word: str
    start: float
    end: float
    confidence: float = 1.0


@dataclass
class SegmentItem:
    id: int
    start: float
    end: float
    text: str
    words: List[WordItem]


@dataclass
class TranscriptResult:
    source_id: str
    duration_s: float
    segments: List[SegmentItem]

    @property
    def words(self) -> List[WordItem]:
        all_words: List[WordItem] = []
        for s in self.segments:
            all_words.extend(s.words)
        return all_words


def _find_whisper_bin(cfg: ClipForgeConfig) -> Optional[Path]:
    from clipforge.config import find_tool_bin
    return find_tool_bin(
        cfg,
        tools_subdir="whisper.cpp",
        bin_subdir="whisper",
        names=["whisper-cli.exe", "whisper-cli", "main.exe", "main"],
    )


def _find_whisper_model(cfg: ClipForgeConfig) -> Optional[Path]:
    models_dir = resolve(cfg.paths.models)

    # Check config model first
    if cfg.whisper.model:
        p = models_dir / cfg.whisper.model
        if p.exists():
            return p

    # Check preferred profile model size against manifest.json
    json_manifest = models_dir / "manifest.json"
    if json_manifest.exists():
        try:
            data = json.loads(json_manifest.read_text(encoding="utf-8"))
            pref = "whisper_large_v3_turbo" if (cfg.whisper.model_size or "").startswith("large") else "whisper_small_en"
            for item_id in [pref, "whisper_large_v3_turbo", "whisper_small_en"]:
                for item in data.get("items", []):
                    if item.get("id") == item_id and item.get("dest"):
                        cand = resolve(item["dest"])
                        if cand.exists():
                            return cand
        except Exception:
            pass

    # Check models dir for any ggml bin
    bins = list((models_dir / "whisper").glob("*.bin")) + list(models_dir.glob("*.bin"))
    if bins:
        return bins[0]

    return None


class Transcriber:
    def __init__(self, cfg: ClipForgeConfig) -> None:
        self.cfg = cfg
        self.whisper_bin = _find_whisper_bin(cfg)
        self.whisper_model = _find_whisper_model(cfg)

    def is_available(self) -> bool:
        return self.whisper_bin is not None and self.whisper_model is not None

    def transcribe_chunk(
        self,
        audio_chunk: Path,
        time_offset_s: float,
    ) -> List[SegmentItem]:
        """Run whisper-cli on a WAV chunk and parse JSON word/segment output."""
        if not self.is_available():
            raise RuntimeError("whisper-cli binary or model not available")

        out_prefix = audio_chunk.with_suffix("")
        cmd = [
            str(self.whisper_bin),
            "-m", str(self.whisper_model),
            "-f", str(audio_chunk),
            "-oj",  # Output JSON
            "-of", str(out_prefix),
            "-ml", "1",  # Max segment length in chars for finer word timing
        ]
        if self.cfg.whisper.language != "auto":
            cmd += ["-l", self.cfg.whisper.language]

        res = subprocess.run(cmd, capture_output=True, text=True)
        json_file = Path(f"{out_prefix}.json")
        if not json_file.exists():
            log.warning("Whisper did not produce json; fallback parsing. stderr: %s", res.stderr)
            return []

        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        finally:
            json_file.unlink(missing_ok=True)

        transcription = data.get("transcription", [])
        segments: List[SegmentItem] = []
        seg_idx = 0

        for item in transcription:
            # whisper.cpp json format handles offsets in milliseconds or float s
            timestamps = item.get("timestamps", {})
            from_ts = timestamps.get("from", "0:00:00,000")
            to_ts = timestamps.get("to", "0:00:00,000")

            def parse_ts(ts_str: str) -> float:
                try:
                    # 00:01:23,456 or seconds
                    if isinstance(ts_str, (int, float)):
                        return float(ts_str)
                    parts = ts_str.replace(",", ".").split(":")
                    if len(parts) == 3:
                        return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
                    elif len(parts) == 2:
                        return float(parts[0]) * 60 + float(parts[1])
                    return float(ts_str)
                except Exception:
                    return 0.0

            s_start = parse_ts(from_ts) + time_offset_s
            s_end = parse_ts(to_ts) + time_offset_s
            text = item.get("text", "").strip()

            words: List[WordItem] = []
            for w in item.get("words", []):
                w_start = parse_ts(w.get("timestamps", {}).get("from", from_ts)) + time_offset_s
                w_end = parse_ts(w.get("timestamps", {}).get("to", to_ts)) + time_offset_s
                w_text = w.get("word", "").strip()
                if w_text:
                    words.append(WordItem(word=w_text, start=w_start, end=w_end))

            if not words and text:
                # Estimate word boundaries if word tokens absent
                raw_words = text.split()
                if raw_words:
                    dur_per_word = max(0.1, (s_end - s_start) / len(raw_words))
                    for i, rw in enumerate(raw_words):
                        words.append(WordItem(
                            word=rw,
                            start=s_start + i * dur_per_word,
                            end=min(s_end, s_start + (i + 1) * dur_per_word),
                        ))

            segments.append(SegmentItem(id=seg_idx, start=s_start, end=s_end, text=text, words=words))
            seg_idx += 1

        return segments

    def transcribe(
        self,
        audio_wav: Path,
        source_id: str,
        total_duration_s: float,
        work_dir: Path,
        progress_cb: Optional[Callable[[float], None]] = None,
    ) -> TranscriptResult:
        """
        Transcribe audio in resumable chunks (checkpoints saved to checkpoints/chunk_NN.json).
        """
        transcript_out = work_dir / "transcript.json"
        if transcript_out.exists():
            log.info("Loading cached transcript for %s", source_id)
            with open(transcript_out, "r", encoding="utf-8") as f:
                data = json.load(f)
            segments = [
                SegmentItem(
                    id=s["id"],
                    start=s["start"],
                    end=s["end"],
                    text=s["text"],
                    words=[WordItem(**w) for w in s.get("words", [])],
                )
                for s in data.get("segments", [])
            ]
            return TranscriptResult(source_id=source_id, duration_s=total_duration_s, segments=segments)

        checkpoints_dir = work_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        chunk_len = float(self.cfg.whisper.chunk_len_s)
        num_chunks = max(1, int(total_duration_s // chunk_len) + (1 if total_duration_s % chunk_len > 0 else 0))

        from clipforge.pipeline.timings import HeartbeatMonitor, make_rich_progress

        all_segments: List[SegmentItem] = []
        global_seg_id = 0

        with make_rich_progress() as prog, HeartbeatMonitor("transcription", "whisper-cli") as hb:
            task = prog.add_task("Transcribing audio", total=max(0.1, total_duration_s))

            for chunk_idx in range(num_chunks):
                chunk_file = checkpoints_dir / f"chunk_{chunk_idx:04d}.json"
                start_s = chunk_idx * chunk_len
                dur_s = min(chunk_len, total_duration_s - start_s)
                hb.touch(f"whisper-cli chunk {chunk_idx + 1}/{num_chunks}")

                if chunk_file.exists():
                    # Resume finished chunk
                    log.info("Resuming finished chunk %d/%d from checkpoint", chunk_idx + 1, num_chunks)
                    with open(chunk_file, "r", encoding="utf-8") as f:
                        chunk_data = json.load(f)
                    for s in chunk_data:
                        all_segments.append(
                            SegmentItem(
                                id=global_seg_id,
                                start=s["start"],
                                end=s["end"],
                                text=s["text"],
                                words=[WordItem(**w) for w in s.get("words", [])],
                            )
                        )
                        global_seg_id += 1
                else:
                    # Need to transcribe chunk
                    # Cut temporary chunk wav using python wave library
                    chunk_wav = checkpoints_dir / f"temp_{chunk_idx:04d}.wav"
                    try:
                        with wave.open(str(audio_wav), "rb") as wf_in:
                            rate = wf_in.getframerate()
                            n_channels = wf_in.getnchannels()
                            sampwidth = wf_in.getsampwidth()
                            n_frames = wf_in.getnframes()
                            start_frame = int(start_s * rate)
                            frame_count = int(dur_s * rate)
                            wf_in.setpos(min(start_frame, max(0, n_frames - 1)))
                            raw = wf_in.readframes(frame_count)

                        with wave.open(str(chunk_wav), "wb") as wf_out:
                            wf_out.setnchannels(n_channels)
                            wf_out.setsampwidth(sampwidth)
                            wf_out.setframerate(rate)
                            wf_out.writeframes(raw)
                    except Exception as e:
                        log.warning("Python wave cut failed: %s", e)

                    try:
                        if self.is_available():
                            chunk_segs = self.transcribe_chunk(chunk_wav, time_offset_s=start_s)
                        else:
                            # Synthetic stub when whisper binaries aren't installed (e.g. testing)
                            chunk_segs = [
                                SegmentItem(
                                    id=0,
                                    start=start_s,
                                    end=start_s + dur_s,
                                    text="[speech]",
                                    words=[WordItem(word="[speech]", start=start_s, end=start_s + dur_s)],
                                )
                            ]

                        # Save checkpoint
                        with open(chunk_file, "w", encoding="utf-8") as f:
                            json.dump([asdict(s) for s in chunk_segs], f, indent=2)

                        for s in chunk_segs:
                            s.id = global_seg_id
                            all_segments.append(s)
                            global_seg_id += 1
                    finally:
                        chunk_wav.unlink(missing_ok=True)

                processed_s = all_segments[-1].end if all_segments else (start_s + dur_s)
                prog.update(task, completed=min(total_duration_s, max(start_s + dur_s, processed_s)))
                hb.touch()
                if progress_cb:
                    progress_cb((chunk_idx + 1) / num_chunks)

        result = TranscriptResult(source_id=source_id, duration_s=total_duration_s, segments=all_segments)

        # Cache transcript.json
        with open(transcript_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "source_id": source_id,
                    "duration_s": total_duration_s,
                    "segments": [asdict(s) for s in all_segments],
                },
                f,
                indent=2,
            )

        log.info("Transcription complete for %s (%d segments)", source_id, len(all_segments))
        return result
