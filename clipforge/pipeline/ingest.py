"""
Ingest pipeline stage.
- source_id generation (first/last 1MB + size hash)
- ffprobe metadata, VFR detection, timeline start_time offsets
- audio.wav extraction (16 kHz mono) with timeline offset compensation
- Optional low-res proxy generation
- Idempotent and cached by content key
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("pipeline.ingest")


@dataclass
class VideoStreamInfo:
    index: int
    codec_name: str
    width: int
    height: int
    duration_s: float
    fps: float
    r_frame_rate: str
    avg_frame_rate: str
    is_vfr: bool
    start_time_s: float


@dataclass
class AudioStreamInfo:
    index: int
    codec_name: str
    sample_rate: int
    channels: int
    start_time_s: float


@dataclass
class SourceMetadata:
    source_id: str
    file_path: str
    duration_s: float
    size_bytes: int
    video: Optional[VideoStreamInfo]
    audio: Optional[AudioStreamInfo]
    has_chat: bool = False


def compute_source_id(file_path: Path) -> str:
    """Compute short unique hash: first 1MB + last 1MB + file size."""
    size = file_path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode("utf-8"))

    chunk_size = 1024 * 1024
    with open(file_path, "rb") as f:
        head = f.read(chunk_size)
        h.update(head)
        if size > chunk_size:
            f.seek(max(0, size - chunk_size))
            tail = f.read(chunk_size)
            h.update(tail)

    return f"s_{h.hexdigest()[:10]}"


def _find_ffmpeg_bin(cfg: ClipForgeConfig, name: str) -> str:
    bin_dir = resolve(cfg.paths.bin) / "ffmpeg"
    for cand in [bin_dir / f"{name}.exe", bin_dir / name]:
        if cand.exists():
            return str(cand)
    # Check system PATH
    sys_path = shutil.which(name)
    if sys_path:
        return sys_path
    return name


def probe_file(file_path: Path, cfg: ClipForgeConfig) -> SourceMetadata:
    """ffprobe media file and extract format/stream properties, including VFR detection."""
    ffprobe = _find_ffmpeg_bin(cfg, "ffprobe")
    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        data = json.loads(res.stdout)
    except Exception as e:
        log.error("ffprobe failed on %s: %s", file_path, e)
        raise RuntimeError(f"Could not probe file {file_path}: {e}")

    format_info = data.get("format", {})
    streams = data.get("streams", [])

    duration_s = float(format_info.get("duration", 0.0))
    size_bytes = int(format_info.get("size", file_path.stat().st_size))

    video_info: Optional[VideoStreamInfo] = None
    audio_info: Optional[AudioStreamInfo] = None

    for s in streams:
        c_type = s.get("codec_type")
        start_time = float(s.get("start_time", 0.0) or 0.0)

        if c_type == "video" and video_info is None:
            r_fps = s.get("r_frame_rate", "0/1")
            avg_fps = s.get("avg_frame_rate", "0/1")

            def parse_ratio(ratio: str) -> float:
                try:
                    num, den = ratio.split("/")
                    return float(num) / float(den) if float(den) != 0 else 0.0
                except Exception:
                    return 0.0

            r_val = parse_ratio(r_fps)
            avg_val = parse_ratio(avg_fps)

            # VFR heuristic: difference between r_fps and avg_fps
            is_vfr = abs(r_val - avg_val) > 0.05 if (r_val > 0 and avg_val > 0) else False
            fps = avg_val if avg_val > 0 else (r_val if r_val > 0 else 30.0)
            stream_dur = float(s.get("duration", duration_s) or duration_s)

            video_info = VideoStreamInfo(
                index=int(s.get("index", 0)),
                codec_name=s.get("codec_name", "unknown"),
                width=int(s.get("width", 0)),
                height=int(s.get("height", 0)),
                duration_s=stream_dur,
                fps=fps,
                r_frame_rate=r_fps,
                avg_frame_rate=avg_fps,
                is_vfr=is_vfr,
                start_time_s=start_time,
            )
        elif c_type == "audio" and audio_info is None:
            audio_info = AudioStreamInfo(
                index=int(s.get("index", 1)),
                codec_name=s.get("codec_name", "unknown"),
                sample_rate=int(s.get("sample_rate", 44100)),
                channels=int(s.get("channels", 2)),
                start_time_s=start_time,
            )

    source_id = compute_source_id(file_path)
    return SourceMetadata(
        source_id=source_id,
        file_path=str(file_path.resolve()),
        duration_s=duration_s,
        size_bytes=size_bytes,
        video=video_info,
        audio=audio_info,
    )


def extract_audio(
    source_path: Path,
    output_wav: Path,
    cfg: ClipForgeConfig,
    start_time_offset: float = 0.0,
) -> Path:
    """
    Extract 16 kHz mono WAV audio with start_time offset compensation.
    Guarantees audio timeline starts at 0 relative to video source timeline.
    """
    ffmpeg = _find_ffmpeg_bin(cfg, "ffmpeg")
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
    ]

    # If stream has start_time offset, compensate so audio syncs with video presentation timeline
    if abs(start_time_offset) > 0.001:
        # Pad or trim offset at start
        if start_time_offset > 0:
            cmd += ["-itsoffset", f"-{start_time_offset}"]

    cmd += [
        "-i", str(source_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(cfg.ingest.audio_sample_rate),
        "-ac", "1",
        str(output_wav),
    ]

    log.debug("Extracting audio: %s", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {res.stderr}")

    return output_wav


def ingest_source(
    file_path: Path,
    work_dir: Path,
    cfg: ClipForgeConfig,
    copy_source: bool = False,
    sources_dir: Optional[Path] = None,
) -> Tuple[SourceMetadata, Path]:
    """
    Ingest source video:
    - probe metadata and determine source_id
    - set up work directory under projects/<p>/work/<source_id>
    - extract 16kHz audio.wav
    - save metadata.json
    Returns (SourceMetadata, audio_wav_path).
    """
    meta = probe_file(file_path, cfg)
    source_work = work_dir / meta.source_id
    source_work.mkdir(parents=True, exist_ok=True)

    # Copy if requested
    actual_path = file_path
    if copy_source and sources_dir:
        sources_dir.mkdir(parents=True, exist_ok=True)
        dest = sources_dir / file_path.name
        if not dest.exists():
            shutil.copy2(file_path, dest)
        actual_path = dest
        meta.file_path = str(actual_path.resolve())

    # Metadata cache
    meta_json = source_work / "metadata.json"
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, indent=2)

    # Audio extraction
    audio_wav = source_work / "audio.wav"
    start_offset = 0.0
    if meta.video and meta.audio:
        start_offset = meta.audio.start_time_s - meta.video.start_time_s

    if not audio_wav.exists() or audio_wav.stat().st_size == 0:
        extract_audio(actual_path, audio_wav, cfg, start_time_offset=start_offset)

    log.info("Ingest complete for %s (id: %s, duration: %.1fs)", file_path.name, meta.source_id, meta.duration_s)
    return meta, audio_wav
