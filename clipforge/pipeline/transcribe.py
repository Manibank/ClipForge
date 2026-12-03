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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("pipeline.transcribe")

# Approximate RAM each whisper-cli worker needs, plus OS/other headroom.
WORKER_RAM_GB = 1.5
RAM_HEADROOM_GB = 3.0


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
        return clean_words(all_words)

    @property
    def text(self) -> str:
        """Cleaned, whitespace-normalized transcript text built from word timings."""
        return " ".join(w.word.strip() for w in self.words if w.word and not is_punct_only(w.word))


SPECIAL_WORD_TOKENS = {
    "[music]", "[laughter]", "[applause]", "[breath]", "[cough]", "[silence]",
    "[beg]", "[end]", "[pause]", "[noise]", "[static]",
}

_CLITIC_STARTS = ("'", "’", "`")
_PUNCT_CHARS = " .,!?;:()[]{}<>\"'“”‘’“”*-_/\\n\t"


def clean_word_token(token: str) -> str:
    """Strip whisper special tokens / empty entries, keep the spoken text."""
    t = (token or "").strip()
    if not t:
        return ""
    if t.lower() in SPECIAL_WORD_TOKENS or (t.startswith("[") and t.endswith("]")):
        return ""
    return t


def is_punct_only(text: str) -> bool:
    core = (text or "").strip(_PUNCT_CHARS)
    return len(core) == 0


def clean_words(words: List[WordItem]) -> List[WordItem]:
    """
    Rebuild clean words from possibly dirty Whisper token lists.

    - Drops empty / special tokens (music, laughter, ...).
    - Merges clitic splits onto the previous word ("I" + "'m" -> "I'm").
    - Merges subword / hyphen continuations ("low-" + "key" -> "low-key", "##m" + "##oney" -> "money").
    - Attaches punctuation-only tokens ("bad" + "." -> "bad.").
    - Deduplicates doubled words.
    - Word start = first token start, end = last token end.
    """
    cleaned: List[WordItem] = []
    for w in words or []:
        text = clean_word_token(w.word)
        start, end = float(w.start), float(w.end)
        if not text:
            continue
        if is_punct_only(text):
            # Punctuation belongs to the preceding word; drop it when there is none.
            if cleaned:
                p = cleaned[-1]
                core = p.word.rstrip(_PUNCT_CHARS)
                tail = text.strip()
                cleaned[-1] = WordItem(
                    word=core + tail,
                    start=p.start,
                    end=max(p.end, end),
                    confidence=p.confidence,
                )
            continue

        t = text.strip()
        subword = t.startswith("#")
        if subword:
            t = t.lstrip("#").strip()
        merge_into_prev = False
        if cleaned:
            p = cleaned[-1]
            merge_into_prev = (
                bool(t) and t[:1] in _CLITIC_STARTS
                or subword
                or p.word.endswith("-")
                or p.word[-1:] in "'’"
            )
        if merge_into_prev and cleaned:
            p = cleaned[-1]
            p.word = p.word + t
            p.end = max(p.end, end)
        else:
            cleaned.append(WordItem(word=t, start=start, end=end, confidence=float(w.confidence or 1.0)))

    out: List[WordItem] = []
    seen = set()
    for w in cleaned:
        key = (round(float(w.start), 3), (w.word or "").strip().lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(w)
    return out


def format_seconds_mmss(seconds: float) -> str:
    """Format seconds as MM:SS.cs (minutes roll over, e.g. 1140.0 -> '19:00.0')."""
    t = round(max(0.0, float(seconds)), 1)
    total_min = int(t // 60)
    sec = t - total_min * 60
    return f"{total_min:02d}:{sec:04.1f}"


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc"""
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _find_whisper_bin(cfg: ClipForgeConfig) -> Optional[Path]:
    from clipforge.config import find_tool_bin
    return find_tool_bin(
        cfg,
        tools_subdir="whisper.cpp",
        bin_subdir="whisper",
        names=["whisper-cli.exe", "whisper-cli", "main.exe", "main"],
    )


def _normalize_model_size(size: Optional[str]) -> Optional[str]:
    """Map friendly model_size values to manifest ids."""
    s = (size or "").strip().lower().replace("_", "-")
    if not s:
        return None
    if s in ("large-v3-turbo", "large-v3", "large", "turbo"):
        return "whisper_large_v3_turbo"
    if s in ("small.en", "small-en", "small", "small-en-us"):
        return "whisper_small_en"
    return size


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
            pref = _normalize_model_size(cfg.whisper.model_size) or "whisper_large_v3_turbo"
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


def _available_ram_gb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        return float(psutil.virtual_memory().available) / (1024 ** 3)
    except Exception:
        return None


def cut_wav_chunk(audio_wav: Path, chunk_wav: Path, start_s: float, dur_s: float) -> None:
    """Cut a WAV slice with the stdlib so parallel workers never share a handle."""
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


class Transcriber:
    def __init__(self, cfg: ClipForgeConfig) -> None:
        self.cfg = cfg
        self.whisper_bin = _find_whisper_bin(cfg)
        self.whisper_model = _find_whisper_model(cfg)

    def is_available(self) -> bool:
        return self.whisper_bin is not None and self.whisper_model is not None

    def model_label(self) -> str:
        """Human-readable model choice for /scan."""
        if self.whisper_model is not None:
            return self.whisper_model.name
        return _normalize_model_size(self.cfg.whisper.model_size) or "unavailable"

    def threads_per_worker(self, workers: Optional[int] = None) -> int:
        cfg_threads = int(getattr(self.cfg.whisper, "threads", 0) or 0)
        if cfg_threads > 0:
            return cfg_threads
        w = max(1, workers or self.effective_workers())
        return max(1, (os.cpu_count() or 4) // w)

    def effective_workers(self) -> int:
        """Requested workers, reduced when free RAM is tight.

        If cfg.whisper.force_workers is set, it overrides the RAM guard entirely.
        Otherwise, workers are capped by available RAM (minus headroom) per WORKER_RAM_GB.
        A reason message is logged when the guard reduces the count from the requested value.
        """
        requested = max(1, int(getattr(self.cfg.whisper, "workers", 4) or 4))
        force = int(getattr(self.cfg.whisper, "force_workers", None) or 0)
        if force > 0:
            # user explicitly forced a worker count; use it regardless of RAM.
            # still log if it exceeds available RAM for visibility.
            import math
            available = _available_ram_gb()
            if available is not None and force > int((available - RAM_HEADROOM_GB) // WORKER_RAM_GB):
                log.warning(
                    "whisper.force_workers=%d exceeds RAM guard (available %.1f GB, needed %.1f GB for %d workers); proceeding anyway",
                    force, available, force * WORKER_RAM_GB + RAM_HEADROOM_GB, force,
                )
            return max(1, force)

        available = _available_ram_gb()
        if available is None:
            return requested
        affordable = int((available - RAM_HEADROOM_GB) // WORKER_RAM_GB)
        effective = max(1, min(requested, affordable))
        if effective < requested:
            log.info(
                "RAM guard reduced whisper workers from %d to %d (available %.1f GB, %.1f GB per worker + %.1f GB headroom)",
                requested, effective, available, WORKER_RAM_GB, RAM_HEADROOM_GB,
            )
        return effective

    def worker_plan(self) -> Dict[str, Any]:
        workers = self.effective_workers()
        return {
            "workers": workers,
            "threads": self.threads_per_worker(workers),
            "beam_size": int(getattr(self.cfg.whisper, "beam_size", 1) or 1),
            "model": self.model_label(),
        }

    def transcribe_chunk(
        self,
        audio_chunk: Path,
        time_offset_s: float,
        beam_size: Optional[int] = None,
        split_on_word: bool = True,
    ) -> List[SegmentItem]:
        """Run whisper-cli on a WAV chunk and parse JSON word/segment output."""
        if not self.is_available():
            raise RuntimeError("whisper-cli binary or model not available")

        out_prefix = audio_chunk.with_suffix("")
        beam = int(beam_size) if beam_size is not None else max(1, int(getattr(self.cfg.whisper, "beam_size", 1) or 1))
        cmd = [
            str(self.whisper_bin),
            "-m", str(self.whisper_model),
            "-f", str(audio_chunk),
            "-oj",  # Output JSON
            "-of", str(out_prefix),
            "-ml", "0",  # Max segment length in chars (0 = unlimited)
            "-t", str(self.threads_per_worker()),
            "-bs", str(beam),
        ]
        if split_on_word:
            cmd += ["-sow",]  # split on word rather than token -> clean whole words ("money", not "m"+"oney")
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

            segments.append(SegmentItem(id=seg_idx, start=s_start, end=s_end, text=text, words=clean_words(words)))
            seg_idx += 1

        return segments

    def transcribe_slice(self, audio_wav: Path, source_id: str, start_s: float, dur_s: float) -> TranscriptResult:
        """
        Caption-grade transcription of a time slice: cut audio with 1s padding on both sides,
        run whisper with the best caption settings (beam 5, split-on-word), and map back.
        """
        if not self.is_available():
            return TranscriptResult(source_id=source_id, duration_s=float(dur_s), segments=[])
        pad = 1.0
        lo = max(0.0, float(start_s) - pad)
        hi = float(start_s) + float(dur_s) + pad
        chunk_wav = Path(str(audio_wav) + f".slice_{source_id}")
        try:
            cut_wav_chunk(audio_wav, chunk_wav, lo, hi - lo)
            segs = self.transcribe_chunk(chunk_wav, time_offset_s=lo, beam_size=5, split_on_word=True)
        except Exception as e:
            log.warning("Caption-grade slice transcribe failed for %s: %s", source_id, e)
            return TranscriptResult(source_id=source_id, duration_s=float(dur_s), segments=[])
        finally:
            try:
                chunk_wav.unlink(missing_ok=True)
            except Exception:
                pass
        return TranscriptResult(source_id=source_id, duration_s=float(dur_s), segments=segs)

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
                    words=clean_words([WordItem(**w) for w in s.get("words", [])]),
                )
                for s in data.get("segments", [])
            ]
            return TranscriptResult(source_id=source_id, duration_s=total_duration_s, segments=segments)

        checkpoints_dir = work_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        chunk_len = float(self.cfg.whisper.chunk_len_s)
        num_chunks = max(1, int(total_duration_s // chunk_len) + (1 if total_duration_s % chunk_len > 0 else 0))

        plan = self.worker_plan()
        log.info(
            "Whisper plan: workers=%d threads=%d beam=%d model=%s chunks=%d",
            plan["workers"], plan["threads"], plan["beam_size"], plan["model"], num_chunks,
        )

        from clipforge.pipeline.timings import HeartbeatMonitor, make_rich_progress

        results: Dict[int, List[SegmentItem]] = {}
        pending: List[tuple[int, float, float, Path]] = []
        for chunk_idx in range(num_chunks):
            chunk_file = checkpoints_dir / f"chunk_{chunk_idx:04d}.json"
            start_s = chunk_idx * chunk_len
            dur_s = min(chunk_len, total_duration_s - start_s)
            if chunk_file.exists():
                log.info("Resuming finished chunk %d/%d from checkpoint", chunk_idx + 1, num_chunks)
                with open(chunk_file, "r", encoding="utf-8") as f:
                    results[chunk_idx] = [
                        SegmentItem(
                            id=s["id"], start=s["start"], end=s["end"], text=s["text"],
                            words=clean_words([WordItem(**w) for w in s.get("words", [])]),
                        )
                        for s in json.load(f)
                    ]
            else:
                pending.append((chunk_idx, start_s, dur_s, chunk_file))

        def _run_chunk(chunk_idx: int, start_s: float, dur_s: float, chunk_file: Path) -> List[SegmentItem]:
            chunk_wav = checkpoints_dir / f"temp_{chunk_idx:04d}.wav"
            try:
                try:
                    cut_wav_chunk(audio_wav, chunk_wav, start_s, dur_s)
                except Exception as e:
                    log.warning("Python wave cut failed for chunk %d: %s", chunk_idx, e)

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
                except Exception as e:
                    log.warning("Chunk %d transcription failed; using stub: %s", chunk_idx, e)
                    chunk_segs = [
                        SegmentItem(
                            id=0, start=start_s, end=start_s + dur_s,
                            text="[speech]",
                            words=[WordItem(word="[speech]", start=start_s, end=start_s + dur_s)],
                        )
                    ]

                with open(chunk_file, "w", encoding="utf-8") as f:
                    json.dump([asdict(s) for s in chunk_segs], f, indent=2)
                return chunk_segs
            finally:
                chunk_wav.unlink(missing_ok=True)

        with make_rich_progress() as prog, HeartbeatMonitor("transcription", "whisper-cli") as hb:
            task = prog.add_task("Transcribing audio", total=max(0.1, total_duration_s))
            done = len(results)
            if pending:
                workers = max(1, min(int(plan["workers"]), len(pending)))
                hb.touch(f"whisper-cli {workers} workers")
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="whisper") as pool:
                    futures = {
                        pool.submit(_run_chunk, idx, start_s, dur_s, chunk_file): idx
                        for idx, start_s, dur_s, chunk_file in pending
                    }
                    for fut in as_completed(futures):
                        idx = futures[fut]
                        results[idx] = fut.result()
                        done += 1
                        prog.update(task, completed=min(total_duration_s, done * chunk_len))
                        hb.touch(f"whisper-cli {done}/{num_chunks} chunks")
                        if progress_cb:
                            progress_cb(done / num_chunks)
            else:
                prog.update(task, completed=total_duration_s)

        all_segments: List[SegmentItem] = []
        global_seg_id = 0
        for chunk_idx in range(num_chunks):
            for s in results.get(chunk_idx, []):
                s.id = global_seg_id
                all_segments.append(s)
                global_seg_id += 1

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
