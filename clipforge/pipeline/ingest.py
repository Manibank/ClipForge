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
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
    title: Optional[str] = None
    uploader: Optional[str] = None
    source_url: Optional[str] = None
    has_heatmap: bool = False


class IngestError(RuntimeError):
    """User-friendly ingest error without raw tracebacks."""


class DownloadStalledError(IngestError):
    pass


class DownloadTimeoutError(IngestError):
    pass


_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_DOMAIN_LIKE_RE = re.compile(
    r"^(?:www\.)?(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?::\d+)?(?:[/?#]|$)"
)


def is_url(target: str) -> bool:
    """Return True if target looks like an HTTP(S) or streaming URL."""
    return bool(_URL_SCHEME_RE.match(target.strip()))


def looks_like_url(target: str) -> bool:
    """Lenient URL detection for /ingest: scheme URL, www.*, or domain.tld/path."""
    t = target.strip().strip("\"'")
    if not t:
        return False
    if _URL_SCHEME_RE.match(t):
        return True
    if t.lower().startswith("www."):
        return True
    return bool(_DOMAIN_LIKE_RE.match(t))


def normalize_ingest_target(raw: str) -> tuple[str, str]:
    """
    Classify an ingest target.
    Returns ("file", path_str), ("url", normalized_url), or ("invalid", message).
    """
    cleaned = raw.strip().strip("\"'")
    if not cleaned or cleaned == "--copy":
        return ("invalid", "Empty ingest target.")
    p = Path(cleaned)
    if p.exists():
        return ("file", cleaned)
    if is_url(cleaned):
        return ("url", cleaned)
    if looks_like_url(cleaned):
        return ("url", "https://" + cleaned.lstrip("/"))
    return (
        "invalid",
        "Not a file or URL. For links, paste the full address starting with https://",
    )


def expand_ingest_targets(args: List[str]) -> Tuple[List[str], bool]:
    """Expand CLI args into (targets, copy_source). Supports .txt batch files."""
    copy_source = False
    targets: List[str] = []
    for raw in args:
        cleaned = raw.strip().strip("\"'")
        if not cleaned:
            continue
        if cleaned == "--copy":
            copy_source = True
            continue
        p = Path(cleaned)
        if p.is_file() and p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                item = line.strip().strip("\"'")
                if item and not item.startswith("#"):
                    targets.append(item)
        else:
            targets.append(cleaned)
    return targets, copy_source


def map_ytdlp_error(err: Exception | str) -> str:
    """Map yt-dlp / download errors to friendly, actionable messages."""
    msg = str(err)
    low = msg.lower()

    if (
        "ffmpeg is not installed" in low
        or "ffmpeg not installed" in low
        or "ffmpeg not found" in low
        or ("requested merging of multiple formats" in low and "ffmpeg" in low)
        or ("postprocessing" in low and "ffmpeg" in low and "not found" in low)
    ):
        return (
            "FFmpeg not found. ClipForge needs FFmpeg to merge and process downloads. "
            "Run `launch.bat --doctor` to check your installation."
        )
    if "429" in low or "too many requests" in low or "rate limit" in low:
        return (
            "Rate limited by the site (HTTP 429). Wait a few minutes and retry, "
            "or set CLIPFORGE_COOKIES / CLIPFORGE_BROWSER."
        )
    if "sign in to confirm your age" in low or "age-restricted" in low or "age gate" in low:
        return (
            "Video is age-restricted. Set CLIPFORGE_COOKIES=<path to cookies.txt> "
            "or CLIPFORGE_BROWSER=firefox to authenticate."
        )
    if "not a bot" in low or "captcha" in low:
        return (
            "Bot check / login required by YouTube. Export browser cookies and set "
            "CLIPFORGE_COOKIES=<path to cookies.txt> or CLIPFORGE_BROWSER=firefox."
        )
    if (
        "private video" in low
        or "members-only" in low
        or "members only" in low
        or "join this channel" in low
        or "login required" in low
        or "sign in" in low
        or "authentication" in low
    ):
        return (
            "Video is private, members-only, or requires login. "
            "Set CLIPFORGE_COOKIES or CLIPFORGE_BROWSER if your account has access."
        )
    if "geo" in low or "not available in your country" in low or "blocked in your country" in low:
        return "Video is geo-blocked and not available in your region."
    if (
        "live event will begin" in low
        or "is live" in low
        or "premiere" in low
        or "live stream" in low
        or "not finished" in low
    ):
        return "Live stream has not finished yet. Wait until the stream ends and the VOD is available."
    if "unsupported url" in low:
        return "Unsupported URL. Verify the link or update yt-dlp (`pip install -U yt-dlp`)."
    if (
        "deno" in low
        or "js runtime" in low
        or "nsig" in low
        or "signature extraction" in low
        or "js challenge" in low
    ):
        return (
            "YouTube JS challenge failed (missing JS runtime). "
            "Install Deno with `winget install DenoLand.Deno` and restart ClipForge."
        )
    if "no space left" in low or "enospc" in low or "disk full" in low:
        return "Disk full. Free up space on the drive or run `/cleanup --confirm`."
    if isinstance(err, DownloadStalledError) or "no bytes received" in low:
        return (
            f"Download stalled: no bytes received for the stall window ({msg.splitlines()[0]}). "
            "Check your connection and retry."
        )
    if isinstance(err, DownloadTimeoutError) or ("timed out" in low or "timeout" in low):
        return (
            f"Download timed out ({msg.splitlines()[0]}). "
            "Check your connection and retry, or increase the ingest timeout."
        )
    if "stalled" in low:
        return f"Download stalled ({msg.splitlines()[0]}). Check your connection and retry."
    if (
        "connection" in low
        or "network" in low
        or "urlopen" in low
        or "name or service not known" in low
        or "failed to resolve" in low
        or "ssl" in low
    ):
        return "Network failure while downloading. Check your internet connection, VPN, or firewall and retry."

    first_line = msg.strip().splitlines()[0] if msg.strip() else "Unknown error"
    return f"Download failed: {first_line}. Check the URL or try setting CLIPFORGE_COOKIES."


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
    from clipforge.config import find_tool_bin
    found = find_tool_bin(cfg, tools_subdir="ffmpeg", bin_subdir="ffmpeg", names=[f"{name}.exe", name])
    return str(found) if found else name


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
    duration_s: float = 0.0,
) -> Path:
    """
    Extract 16 kHz mono WAV audio with start_time offset compensation.
    Guarantees audio timeline starts at 0 relative to video source timeline.
    """
    from clipforge.pipeline.timings import (
        HeartbeatMonitor,
        make_rich_progress,
        parse_ffmpeg_progress_line,
    )

    ffmpeg = _find_ffmpeg_bin(cfg, "ffmpeg")
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-nostats",
        "-progress", "pipe:1",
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
    total = duration_s if duration_s > 0 else None
    with make_rich_progress() as prog, HeartbeatMonitor("audio extraction", "ffmpeg"):
        task = prog.add_task("Extracting audio", total=total)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sec = parse_ffmpeg_progress_line(line)
            if sec is not None and total:
                prog.update(task, completed=min(total, sec))
        stderr_out = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg audio extraction failed: {stderr_out}")
        if total:
            prog.update(task, completed=total)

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
        extract_audio(actual_path, audio_wav, cfg, start_time_offset=start_offset, duration_s=meta.duration_s)

    log.info("Ingest complete for %s (id: %s, duration: %.1fs)", file_path.name, meta.source_id, meta.duration_s)
    return meta, audio_wav


def _ytdlp_cookie_opts() -> Dict[str, Any]:
    """Read optional CLIPFORGE_COOKIES or CLIPFORGE_BROWSER without logging or persisting."""
    opts: Dict[str, Any] = {}
    cookies_file = os.environ.get("CLIPFORGE_COOKIES", "").strip()
    browser = os.environ.get("CLIPFORGE_BROWSER", "").strip()
    if cookies_file:
        opts["cookiefile"] = cookies_file
    elif browser:
        opts["cookiesfrombrowser"] = (browser,)
    return opts


def _make_url_source_id(info: Dict[str, Any], url: str) -> str:
    ext = re.sub(r"[^a-zA-Z0-9]+", "", (info.get("extractor_key") or info.get("extractor") or "url").lower())[:8]
    vid_id = re.sub(r"[^a-zA-Z0-9_-]+", "", str(info.get("id") or ""))
    if vid_id:
        return f"s_{ext}_{vid_id}"[:40]
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    return f"s_url_{h}"


def _convert_live_chat(raw_chat_path: Path, out_chat_path: Path) -> bool:
    """Convert yt-dlp .live_chat.json (ndjson) into [{timestamp_s, author, text}, ...]."""
    if not raw_chat_path.exists():
        return False
    messages: List[Dict[str, Any]] = []
    try:
        with open(raw_chat_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                replay = obj.get("replayChatItemAction", {})
                offset_ms = replay.get("videoOffsetTimeMsec")
                if offset_ms is None:
                    continue
                ts_s = max(0.0, float(offset_ms) / 1000.0)
                text = ""
                author = ""
                for act in replay.get("actions", []):
                    item = act.get("addChatItemAction", {}).get("item", {})
                    renderer = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer") or {}
                    if renderer:
                        author = renderer.get("authorName", {}).get("simpleText", "")
                        runs = renderer.get("message", {}).get("runs", [])
                        text = "".join(r.get("text", "") for r in runs)
                        break
                if text or offset_ms is not None:
                    messages.append({"timestamp_s": round(ts_s, 2), "author": author, "text": text})
        if messages:
            out_chat_path.write_text(json.dumps(messages, indent=2), encoding="utf-8")
            return True
    except Exception as e:
        log.warning("Failed to convert live chat %s: %s", raw_chat_path, e)
    return False


def download_url(
    url: str,
    work_dir: Path,
    cfg: ClipForgeConfig,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Path, Dict[str, Any], str]:
    """
    Download a URL via yt-dlp into work_dir/<source_id>/<source_id>.mp4.
    Reuses existing file if already downloaded. Uses .part temp file and moves on completion.
    Returns (mp4_path, info_dict, source_id).
    """
    try:
        import yt_dlp
    except ImportError as e:
        raise IngestError("yt-dlp is not installed in the virtual environment. Run `pip install yt-dlp[default]`.") from e

    cookie_opts = _ytdlp_cookie_opts()
    ffmpeg_bin = _find_ffmpeg_bin(cfg, "ffmpeg")
    ffmpeg_location = str(Path(ffmpeg_bin).resolve().parent) if Path(ffmpeg_bin).exists() else None
    probe_opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        **cookie_opts,
    }
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            info = ydl.extract_info(url, download=False) or {}
    except Exception as e:
        raise IngestError(map_ytdlp_error(e)) from e

    if info.get("is_live"):
        raise IngestError(map_ytdlp_error("live stream is live and not finished"))

    source_id = _make_url_source_id(info, url)
    source_work = work_dir / source_id
    source_work.mkdir(parents=True, exist_ok=True)
    final_mp4 = source_work / f"{source_id}.mp4"

    # Save heatmap & live chat if available even when reusing
    heatmap = info.get("heatmap")
    if heatmap:
        (source_work / "heatmap.json").write_text(json.dumps(heatmap, indent=2), encoding="utf-8")

    if final_mp4.exists() and final_mp4.stat().st_size > 0:
        log.info("Reusing already-downloaded file for %s: %s", source_id, final_mp4)
        return final_mp4, info, source_id

    format_chain = []
    for fmt in [
        cfg.ingest.ytdlp_format,
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "best",
    ]:
        if fmt and fmt not in format_chain:
            format_chain.append(fmt)

    stall_timeout_s = max(10, int(getattr(cfg.ingest, "ytdlp_stall_timeout_s", 120)))
    total_timeout_s = int(getattr(cfg.ingest, "ytdlp_timeout_s", 3600))
    start_t = time.monotonic()
    last_bytes = 0
    last_progress_t = start_t

    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    with Progress(
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ) as rich_prog:
        task_id = rich_prog.add_task(f"Downloading {source_id}", total=None)

        def _hook(d: Dict[str, Any]) -> None:
            nonlocal last_bytes, last_progress_t
            now = time.monotonic()
            if total_timeout_s > 0 and (now - start_t) > total_timeout_s:
                raise DownloadTimeoutError(f"exceeded total timeout of {total_timeout_s}s")

            status = d.get("status")
            if status == "downloading":
                dl = int(d.get("downloaded_bytes") or 0)
                total = d.get("total_bytes") or d.get("total_bytes_estimate")
                if dl > last_bytes:
                    last_bytes = dl
                    last_progress_t = now
                elif (now - last_progress_t) > stall_timeout_s:
                    raise DownloadStalledError(f"no bytes received for {stall_timeout_s}s")

                if total:
                    rich_prog.update(task_id, total=int(total), completed=dl)
                else:
                    rich_prog.update(task_id, completed=dl)
                if progress_cb and total:
                    progress_cb(min(1.0, dl / max(1, int(total))), "downloading")
            elif status == "finished":
                total = d.get("total_bytes") or d.get("downloaded_bytes") or 1
                rich_prog.update(task_id, total=int(total), completed=int(total))
                if progress_cb:
                    progress_cb(1.0, "finished")

        sub_langs = ["live_chat"] if "live_chat" in (info.get("subtitles") or {}) else []
        part_stem = source_work / f"{source_id}.part_dl"

        last_err: Optional[Exception] = None
        for fmt in format_chain:
            ydl_opts: Dict[str, Any] = {
                "format": fmt,
                "outtmpl": f"{part_stem}.%(ext)s",
                "merge_output_format": "mp4",
                "nopart": False,
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "progress_hooks": [_hook],
                **cookie_opts,
            }
            if ffmpeg_location:
                ydl_opts["ffmpeg_location"] = ffmpeg_location
            if sub_langs:
                ydl_opts["writesubtitles"] = True
                ydl_opts["subtitleslangs"] = sub_langs

            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([url])
                last_err = None
                break
            except (DownloadStalledError, DownloadTimeoutError) as e:
                raise IngestError(map_ytdlp_error(e)) from e
            except Exception as e:
                last_err = e
                # Only retry next format if format unavailable
                if "requested format is not available" in str(e).lower():
                    continue
                raise IngestError(map_ytdlp_error(e)) from e

        if last_err is not None:
            raise IngestError(map_ytdlp_error(last_err)) from last_err

    # Move downloaded media file to final_mp4
    downloaded_candidates = [
        p for p in source_work.glob(f"{source_id}.part_dl*")
        if p.is_file() and p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")
    ]
    if not downloaded_candidates:
        raise IngestError("Download finished but no output video file was found.")
    shutil.move(str(downloaded_candidates[0]), str(final_mp4))

    # Convert live chat if downloaded
    for chat_cand in source_work.glob("*.live_chat.json"):
        _convert_live_chat(chat_cand, source_work / "chat.json")
        break

    return final_mp4, info, source_id


def ingest_url(
    url: str,
    work_dir: Path,
    cfg: ClipForgeConfig,
) -> Tuple[SourceMetadata, Path]:
    """Download URL (or reuse cached), probe it, extract audio, and enrich metadata.json."""
    mp4_path, info, source_id = download_url(url, work_dir, cfg)
    meta = probe_file(mp4_path, cfg)
    meta.source_id = source_id
    meta.title = info.get("title")
    meta.uploader = info.get("uploader") or info.get("channel")
    meta.source_url = info.get("webpage_url") or url
    if info.get("duration") and meta.duration_s <= 0:
        meta.duration_s = float(info["duration"])

    source_work = work_dir / source_id
    source_work.mkdir(parents=True, exist_ok=True)
    meta.has_heatmap = (source_work / "heatmap.json").exists()
    meta.has_chat = (source_work / "chat.json").exists()

    meta_json = source_work / "metadata.json"
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, indent=2)

    audio_wav = source_work / "audio.wav"
    start_offset = 0.0
    if meta.video and meta.audio:
        start_offset = meta.audio.start_time_s - meta.video.start_time_s
    if not audio_wav.exists() or audio_wav.stat().st_size == 0:
        extract_audio(mp4_path, audio_wav, cfg, start_time_offset=start_offset, duration_s=meta.duration_s)

    log.info("URL ingest complete for %s (id: %s, duration: %.1fs)", url, meta.source_id, meta.duration_s)
    return meta, audio_wav
