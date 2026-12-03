"""
Pure Python FFmpeg Command Builder.
Builds the argument list for rendering an EditSpec to vertical 9:16 (1080x1920) mp4:
- Frame-accurate re-encode (never -c copy)
- CFR normalization (-fps_mode cfr -r <fps>)
- 9:16 layout filters: center_crop, blur_fit, stacked
- Overlays (image / text)
- Burn-in ASS captions
- Fallback chain on encoder failure (AMF -> libx264)
- Outputs to temporary file first before moving to final path
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from clipforge.config import ClipForgeConfig, resolve
from clipforge.edit.models import EditSpec
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.pipeline.captions import escape_ffmpeg_filter_path

log = get_logger("pipeline.render")


def build_filter_graph(
    spec: EditSpec,
    ass_path: Optional[Path],
    cfg: ClipForgeConfig,
    source_width: int = 1920,
    source_height: int = 1080,
) -> str:
    """Build the ffmpeg -filter_complex string for 9:16 reframing, overlays, and captions."""
    filters = []
    out_w = cfg.ffmpeg.output_width  # 1080
    out_h = cfg.ffmpeg.output_height  # 1920

    mode = spec.layout.mode

    if mode == "center_crop":
        # Scale height to 1920, crop 1080 width at crop_x offset
        # in_h -> 1920 means scaled width is in_w * (1920 / in_h)
        scaled_w = int(source_width * (out_h / max(1, source_height)))
        crop_x_expr = f"(in_w-{out_w})*{spec.layout.crop_x}"
        v_filter = f"[0:v]scale={scaled_w}:{out_h},crop={out_w}:{out_h}:{crop_x_expr}:0[base]"
        filters.append(v_filter)
        cur_v = "[base]"

    elif mode == "blur_fit":
        # Background: blurred scaled to fit height/width, Foreground: letterboxed
        v_filter = (
            f"[0:v]split=2[fg][bg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h},boxblur=20:5[bgblur];"
            f"[fg]scale={out_w}:-1[fgfit];"
            f"[bgblur][fgfit]overlay=(W-w)/2:(H-h)/2[base]"
        )
        filters.append(v_filter)
        cur_v = "[base]"

    elif mode == "stacked":
        # Top 60% gameplay, bottom 40% facecam (or vice versa)
        top_h = int(out_h * 0.6)
        bot_h = out_h - top_h
        v_filter = (
            f"[0:v]split=2[top_in][bot_in];"
            f"[top_in]scale=-1:{top_h},crop={out_w}:{top_h}[top];"
            f"[bot_in]scale=-1:{bot_h},crop={out_w}:{bot_h}[bot];"
            f"[top][bot]vstack[base]"
        )
        filters.append(v_filter)
        cur_v = "[base]"

    else:
        # Default center crop
        scaled_w = int(source_width * (out_h / max(1, source_height)))
        filters.append(f"[0:v]scale={scaled_w}:{out_h},crop={out_w}:{out_h}:(in_w-{out_w})/2:0[base]")
        cur_v = "[base]"

    # Color adjustments
    if spec.color.brightness != 0 or spec.color.contrast != 1.0 or spec.color.saturation != 1.0:
        next_v = "[colored]"
        filters.append(
            f"{cur_v}eq=brightness={spec.color.brightness}:contrast={spec.color.contrast}:saturation={spec.color.saturation}{next_v}"
        )
        cur_v = next_v

    # ASS Captions burn-in
    if spec.captions.enabled and ass_path and ass_path.exists():
        escaped_ass = escape_ffmpeg_filter_path(ass_path)
        next_v = "[capped]"
        filters.append(f"{cur_v}subtitles=filename='{escaped_ass}'{next_v}")
        cur_v = next_v

    # Overlays
    for idx, ov in enumerate(spec.overlays):
        if ov.kind == "text" and ov.text:
            next_v = f"[ov_{idx}]"
            x_pos = "(w-tw)/2" if ov.position in ("center", "lower_third") else "50"
            y_pos = "h-th-200" if ov.position == "lower_third" else "100"
            clean_text = ov.text.replace("'", "").replace(":", "")
            filters.append(
                f"{cur_v}drawtext=text='{clean_text}':fontsize=48:fontcolor=white:x={x_pos}:y={y_pos}:box=1:boxcolor=black@0.5{next_v}"
            )
            cur_v = next_v

    return ";".join(filters), cur_v


def build_ffmpeg_render_args(
    source_path: Path,
    output_path: Path,
    spec: EditSpec,
    ass_path: Optional[Path],
    cfg: ClipForgeConfig,
    encoder: str = "libx264",
    source_width: int = 1920,
    source_height: int = 1080,
    ffmpeg_bin: str = "ffmpeg",
) -> List[str]:
    """
    Construct command list:
    [ffmpeg, -ss, ..., -to, ..., -i, source, -filter_complex, ..., -c:v, encoder, ..., output]
    """
    clip_dur = spec.end - spec.start
    filter_graph, out_v = build_filter_graph(spec, ass_path, cfg, source_width, source_height)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss", str(spec.start),
        "-t", str(clip_dur),
        "-i", str(source_path),
        "-filter_complex", filter_graph,
        "-map", out_v,
        "-map", "0:a?",
        "-fps_mode", "cfr",
        "-r", str(cfg.ffmpeg.fps),
        "-c:a", cfg.ffmpeg.audio.codec,
        "-b:a", cfg.ffmpeg.audio.bitrate,
        "-ar", str(cfg.ffmpeg.audio.rate),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]

    # Encoder parameters
    if encoder == "h264_amf":
        cmd += [
            "-c:v", "h264_amf",
            "-usage", cfg.ffmpeg.amf.usage,
            "-quality", cfg.ffmpeg.amf.quality,
            "-rc", cfg.ffmpeg.amf.rc,
            "-b:v", cfg.ffmpeg.amf.bitrate,
            "-maxrate", cfg.ffmpeg.amf.maxrate,
        ]
    else:
        cmd += [
            "-c:v", "libx264",
            "-preset", cfg.ffmpeg.x264.preset,
            "-crf", str(cfg.ffmpeg.x264.crf),
        ]

    cmd.append(str(output_path))
    return cmd


def render_clip(
    source_path: Path,
    spec: EditSpec,
    ass_path: Optional[Path],
    output_dir: Path,
    cfg: ClipForgeConfig,
    source_width: int = 1920,
    source_height: int = 1080,
) -> Path:
    """
    Render clip with temporary file safety and encoder fallback (AMF -> libx264).
    Returns final Path of rendered MP4.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = resolve(cfg.disk.temp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    final_name = f"{spec.clip_id}_{spec.type}_v{spec.version}.mp4"
    final_output = output_dir / final_name
    temp_output = tmp_dir / f"rendering_{final_name}"

    from clipforge.config import find_tool_bin
    found_ff = find_tool_bin(cfg, tools_subdir="ffmpeg", bin_subdir="ffmpeg", names=["ffmpeg.exe", "ffmpeg"])
    ffmpeg_bin = str(found_ff) if found_ff else "ffmpeg"

    # Encoder determination
    preferred_encoder = cfg.ffmpeg.encoder
    if preferred_encoder == "auto":
        preferred_encoder = "h264_amf" if cfg.scheduler.exclusive_gpu else "libx264"

    encoders_to_try = [preferred_encoder]
    if preferred_encoder == "h264_amf":
        encoders_to_try.append("libx264")

    success = False
    last_err = ""
    clip_dur = max(1.0, float(spec.end - spec.start))
    timeout_s = max(120, int(8 * clip_dur))

    from clipforge.pipeline.timings import (
        HeartbeatMonitor,
        make_rich_progress,
        parse_ffmpeg_progress_line,
    )

    for enc in encoders_to_try:
        cmd = build_ffmpeg_render_args(
            source_path=source_path,
            output_path=temp_output,
            spec=spec,
            ass_path=ass_path,
            cfg=cfg,
            encoder=enc,
            source_width=source_width,
            source_height=source_height,
            ffmpeg_bin=ffmpeg_bin,
        )
        # Insert -nostats -progress pipe:1 right after ffmpeg_bin
        cmd = [cmd[0], "-nostats", "-progress", "pipe:1", *cmd[1:]]

        log.info("Rendering %s with %s (timeout=%ds)...", spec.clip_id, enc, timeout_s)
        try:
            with make_rich_progress() as prog, HeartbeatMonitor("rendering", f"ffmpeg ({enc})") as hb:
                task = prog.add_task(f"Rendering {spec.clip_id} ({enc})", total=clip_dur)
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                import threading
                timed_out = threading.Event()

                def _kill_on_timeout() -> None:
                    timed_out.set()
                    try:
                        proc.kill()
                    except Exception:
                        pass

                timer = threading.Timer(timeout_s, _kill_on_timeout)
                timer.start()
                try:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        sec = parse_ffmpeg_progress_line(line)
                        if sec is not None:
                            prog.update(task, completed=min(clip_dur, sec))
                            hb.touch()
                    stderr_out = proc.stderr.read() if proc.stderr else ""
                    rc = proc.wait()
                finally:
                    timer.cancel()

                if timed_out.is_set():
                    last_err = f"Timed out after {timeout_s}s"
                    log.warning("Encoder %s timed out after %ds; killing and falling back", enc, timeout_s)
                    from clipforge.pipeline.timings import console as _c
                    _c.print(f"[yellow]⚠ {enc} timed out after {timeout_s}s — falling back to next encoder...[/yellow]")
                elif rc == 0 and temp_output.exists() and temp_output.stat().st_size > 1000:
                    prog.update(task, completed=clip_dur)
                    success = True
                    log.info("Render succeeded with encoder %s", enc)
                    break
                else:
                    last_err = stderr_out[-200:] if stderr_out else "Empty output file"
                    log.warning("Render with %s failed (rc=%s): %s", enc, rc, last_err)
                    if enc == "h264_amf":
                        from clipforge.pipeline.timings import console as _c
                        _c.print(f"[yellow]⚠ h264_amf failed ({last_err.splitlines()[-1] if last_err else 'error'}) — falling back to libx264...[/yellow]")
        except Exception as e:
            last_err = str(e)
            log.warning("Encoder %s exception: %s", enc, e)

    if not success:
        if temp_output.exists():
            temp_output.unlink(missing_ok=True)
        raise RuntimeError(f"Rendering failed on all encoders ({encoders_to_try}): {last_err}")

    # Move temp to final output
    shutil.move(temp_output, final_output)
    log.info("Saved render to %s", final_output)
    return final_output
