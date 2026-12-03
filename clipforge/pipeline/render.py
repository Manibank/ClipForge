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

import json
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


def _facecam_rect_tuple(facecam_region: Optional[Any]) -> Optional[Tuple[float, float, float, float]]:
    """Accept FacecamRegion, dict, or (x,y,w,h) and return a normalized tuple."""
    if facecam_region is None:
        return None
    if isinstance(facecam_region, (tuple, list)) and len(facecam_region) >= 4:
        return tuple(float(v) for v in facecam_region[:4])  # type: ignore[return-value]
    if isinstance(facecam_region, dict):
        try:
            return (
                float(facecam_region["x"]), float(facecam_region["y"]),
                float(facecam_region["w"]), float(facecam_region["h"]),
            )
        except Exception:
            return None
    try:
        return (float(facecam_region.x), float(facecam_region.y),
                float(facecam_region.w), float(facecam_region.h))
    except Exception:
        return None


def _zoom_filter(spec: EditSpec, out_w: int, out_h: int, fps: int) -> str:
    """Smooth eased punch-in around the first keyframe (and quick_zoom transitions)."""
    keyframes = [k for k in spec.zoom_keyframes if k.zoom > 1.001]
    if not keyframes and spec.transition.kind == "quick_zoom":
        from clipforge.edit.models import ZoomKeyframe
        keyframes = [ZoomKeyframe(t=0.0, zoom=1.15, hold_s=0.5)]
    if not keyframes:
        return ""
    k = keyframes[0]
    hold = max(0.2, float(k.hold_s))
    t0 = max(0.0, float(k.t) - hold / 2.0)
    t1 = t0 + hold
    span = max(0.1, t1 - t0)
    expr = (
        f"if(between(in_time,{t0:.3f},{t1:.3f}),"
        f"1+({k.zoom:.3f}-1)*sin(PI*(in_time-{t0:.3f})/{span:.3f}),1)"
    )
    return (
        f"zoompan=z='{expr}':x='(iw-iw/zoom)*{k.x:.3f}':y='(ih-ih/zoom)*{k.y:.3f}'"
        f":d=1:s={out_w}x{out_h}:fps={fps}"
    )


def _overlay_fontfile() -> str:
    """Windows font path for drawtext (empty when none is available)."""
    for candidate in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(candidate).exists():
            return candidate
    return ""


def _corner_overlay_xy(corner: str) -> Tuple[str, str]:
    if corner == "top_left":
        return "40", "40"
    if corner == "bottom_left":
        return "40", "H-h-40"
    if corner == "bottom_right":
        return "W-w-40", "H-h-40"
    return "W-w-40", "40"


def _sample_motion_centroids(
    source_path: Path,
    cfg: ClipForgeConfig,
    work_dir: Path,
    num_samples: int = 40,
    sample_s: float = 0.5,
    downscale_w: int = 320,
) -> Tuple[List[float], float]:
    """Sample motion every `sample_s` seconds on a downscaled copy.

    Returns (centroids, total_duration) where centroids are float x-positions
    in the output width (0..out_w) relative to the center, one per sample interval.
    If motion is flat, centroids are all 0.0 (center).
    """
    import cv2

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        log.warning("Could not open video for motion sampling: %s", source_path)
        return [0.0] * num_samples, 0.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_duration = total_frames / fps if fps > 0 else 0.0
    if total_duration <= 0:
        cap.release()
        return [0.0] * num_samples, 0.0

    # Read first frame, downscale, convert to gray
    ret, prev_frame = cap.read()
    if not ret:
        cap.release()
        return [0.0] * num_samples, 0.0
    prev_gray = cv2.cvtColor(
        cv2.resize(prev_frame, (downscale_w, int(prev_frame.shape[1] * downscale_w / prev_frame.shape[0]))),
        cv2.COLOR_BGR2GRAY,
    )
    prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)

    n_samples = max(1, int(total_duration / sample_s) + 1)
    sample_interval_frames = max(1, int(sample_s * fps))
    centroids: List[float] = []

    # EMA state
    ema_x = 0.0
    alpha = 0.3  # smoothing factor
    dead_zone = 8.0  # pixels; ignore small movements
    max_speed = 20.0  # px per sample interval

    last_x = downscale_w // 2  # start in the center

    for i in range(n_samples):
        t = i * sample_s
        frame_idx = int(t * fps)
        frame_idx = min(frame_idx, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            # use last known centroid
            centroids.append(last_x)
            continue

        # Resize and blur
        gray = cv2.cvtColor(
            cv2.resize(frame, (downscale_w, int(frame.shape[1] * downscale_w / frame.shape[0]))),
            cv2.COLOR_BGR2GRAY,
        )
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Frame difference
        diff = cv2.absdiff(prev_gray, gray)
        _, diff_thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        diff_thresh = cv2.dilate(diff_thresh, dilate_kernel, iterations=1)

        # Find centroid of motion
        moments = cv2.moments(diff_thresh)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
        else:
            cx = downscale_w / 2.0

        # Weight by motion magnitude (pixel count)
        motion_magnitude = min(moments["m00"] / (downscale_w * downscale_w), 1.0)

        # EMA towards current centroid, weighted by motion
        if motion_magnitude > 0.01:
            target_x = cx
        else:
            target_x = downscale_w / 2.0

        # Apply max speed limit
        diff_x = target_x - last_x
        if abs(diff_x) > max_speed:
            diff_x = max_speed * (1 if diff_x > 0 else -1)
        smoothed_x = last_x + diff_x

        # EMA blend
        ema_x = alpha * smoothed_x + (1 - alpha) * ema_x
        last_x = ema_x

        # Dead zone: if movement is within dead zone and motion is weak, go to center
        if abs(ema_x - last_x) < dead_zone / 2.0 and motion_magnitude < 0.02:
            ema_x = downscale_w / 2.0

        centroids.append(ema_x)
        prev_gray = gray

    cap.release()
    return centroids, total_duration


def build_filter_graph(
    spec: EditSpec,
    ass_path: Optional[Path],
    cfg: ClipForgeConfig,
    source_width: int = 1920,
    source_height: int = 1080,
    facecam_region: Optional[Any] = None,
    output_w: Optional[int] = None,
    output_h: Optional[int] = None,
    source_label: str = "[0:v]",
    clip_duration: Optional[float] = None,
) -> Tuple[str, str]:
    """Build the ffmpeg -filter_complex string for 9:16 reframing, overlays, and captions."""
    filters: List[str] = []
    out_w = int(output_w or spec.output.width or cfg.ffmpeg.output_width)  # 1080
    out_h = int(output_h or spec.output.height or cfg.ffmpeg.output_height)  # 1920
    fps = int(spec.output.fps or cfg.ffmpeg.fps)

    mode = spec.layout.mode
    if mode == "auto":
        mode = cfg.layout.default if cfg.layout.default != "auto" else ("split" if facecam_region else "blurfill")
    if mode == "blur_fit":
        mode = "blurfill"
    if mode == "face_follow":
        mode = "center_crop"
    rect = _facecam_rect_tuple(facecam_region)
    if mode in ("split", "pip") and not rect:
        mode = "blurfill"

    zoom = max(1.0, min(2.0, float(spec.layout.zoom or 1.0)))

    if mode == "center_crop":
        scaled_w = int(source_width * (out_h / max(1, source_height)) * zoom)
        scaled_h = int(out_h * zoom)
        crop_x_expr = f"(in_w-{out_w})*{spec.layout.crop_x}"
        v_filter = f"{source_label}scale={scaled_w}:{scaled_h},crop={out_w}:{out_h}:{crop_x_expr}:(in_h-{out_h})/2[base]"
        filters.append(v_filter)
        cur_v = "[base]"

    elif mode == "crop_fill":
        # Crop-to-fill with motion following:
        # Sample motion every 0.5 s on a downscaled copy, compute horizontal centroid,
        # smooth with EMA, add dead zone and max pan speed, generate at most 40 keyframes.
        # Render ALL zoom keyframes in sequence. If motion is flat, fall back to center.
        import json as _json
        work_dir_path = Path(spec.source_path).parent if hasattr(spec, "source_path") else Path(".")
        centroids_cache = work_dir_path / "crop_fill_centroids.json"
        if centroids_cache.exists():
            cached = _json.loads(centroids_cache.read_text(encoding="utf-8"))
            centroids = cached.get("centroids", [0.0] * 40)
            while len(centroids) < 40:
                centroids.append(0.0)
            centroids = centroids[:40]
        else:
            from clipforge.pipeline.render import _sample_motion_centroids
            centroids, _ = _sample_motion_centroids(
                Path(spec.source_path) if hasattr(spec, "source_path") else Path(source_width),
                cfg,
                work_dir_path,
                num_samples=40,
                sample_s=0.5,
            )
            work_dir_path.mkdir(parents=True, exist_ok=True)
            centroids_cache.write_text(
                _json.dumps({"centroids": centroids}, indent=2),
                encoding="utf-8",
            )

        # Build piecewise-constant crop x expression from centroids.
        zoom_val = max(1.0, min(2.0, float(getattr(spec.layout, "zoom", 1.0) or 1.0)))
        scaled_w = int(source_width * (out_h / max(1, source_height)) * zoom_val)
        scaled_h = int(out_h * zoom_val)
        base_crop_x = (scaled_w - out_w) / 2.0

        if all(c == 0.0 for c in centroids):
            # Flat motion: use center crop
            v_filter = f"{source_label}scale={scaled_w}:{scaled_h},crop={out_w}:{out_h}:(in_w-{out_w})/2:(in_h-{out_h})/2[base]"
            filters.append(v_filter)
            cur_v = "[base]"
        else:
            max_offset = (scaled_w - out_w) * 0.30
            offsets = [c * max_offset for c in centroids]
            sample_s = 0.5
            n = len(centroids)

            expr_parts: List[str] = []
            x0 = base_crop_x + offsets[0]
            x0_clamped = max(0.0, min(float(scaled_w - out_w), x0))
            expr_parts.append(f"({x0_clamped:.6f})")

            for i in range(1, n):
                offset_i = base_crop_x + offsets[i]
                offset_i_clamped = max(0.0, min(float(scaled_w - out_w), offset_i))
                offset_prev = base_crop_x + offsets[i - 1]
                offset_prev_clamped = max(0.0, min(float(scaled_w - out_w), offset_prev))
                expr_parts.append(
                    f"if(in_time>={i*sample_s:.3f},{offset_i_clamped:.6f},{offset_prev_clamped:.6f})"
                )

            expr_parts.append(f"({base_crop_x + offsets[-1]:.6f})")
            x_expr = " + ".join(expr_parts)

            y_expr = f"(in_h-{out_h})/2"
            v_filter = f"{source_label}scale={scaled_w}:{scaled_h},crop={out_w}:{out_h}:{x_expr}:{y_expr}[base]"
            filters.append(v_filter)
            cur_v = "[base]"

    elif mode == "blurfill":
        # Background: blurred scaled to fill, Foreground: letterboxed gameplay.
        v_filter = (
            f"{source_label}split=2[fg][bg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h},boxblur=20:5[bgblur];"
            f"[fg]scale={out_w}:-1[fgfit];"
            f"[bgblur][fgfit]overlay=(W-w)/2:(H-h)/2[base]"
        )
        filters.append(v_filter)
        cur_v = "[base]"

    elif mode == "split":
        assert rect is not None
        fx, fy, fw, fh = rect
        face_ratio = max(0.20, min(0.50, float(cfg.layout.split_face_ratio)))
        top_h = int(out_h * face_ratio)
        bot_h = out_h - top_h
        v_filter = (
            f"{source_label}split=2[fc_src][gp_src];"
            f"[fc_src]crop=iw*{fw:.4f}:ih*{fh:.4f}:iw*{fx:.4f}:ih*{fy:.4f},"
            f"scale={out_w}:{top_h}:force_original_aspect_ratio=increase,crop={out_w}:{top_h}[fc];"
            f"[gp_src]scale={out_w}:{bot_h}:force_original_aspect_ratio=increase,crop={out_w}:{bot_h}[gp];"
            f"[fc][gp]vstack=inputs=2[base]"
        )
        filters.append(v_filter)
        cur_v = "[base]"

    elif mode == "pip":
        assert rect is not None
        fx, fy, fw, fh = rect
        pip_w = max(160, int(out_w * float(cfg.layout.pip_scale)))
        corner = getattr(cfg.layout, "facecam_corner", "top_right")
        x_expr, y_expr = _corner_overlay_xy(corner)
        v_filter = (
            f"{source_label}split=2[bg_src][fc_src];"
            f"[bg_src]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h}[base];"
            f"[fc_src]crop=iw*{fw:.4f}:ih*{fh:.4f}:iw*{fx:.4f}:ih*{fy:.4f},"
            f"scale={pip_w}:-1,pad=iw+8:ih+8:4:4:color=white[fc];"
            f"[base][fc]overlay={x_expr}:{y_expr}[out]"
        )
        filters.append(v_filter)
        cur_v = "[out]"

    elif mode == "stacked":
        top_h = int(out_h * 0.6)
        bot_h = out_h - top_h
        v_filter = (
            f"{source_label}split=2[top_in][bot_in];"
            f"[top_in]scale=-1:{top_h},crop={out_w}:{top_h}[top];"
            f"[bot_in]scale=-1:{bot_h},crop={out_w}:{bot_h}[bot];"
            f"[top][bot]vstack[base]"
        )
        filters.append(v_filter)
        cur_v = "[base]"

    else:
        # Default center crop
        scaled_w = int(source_width * (out_h / max(1, source_height)) * zoom)
        scaled_h = int(out_h * zoom)
        filters.append(f"{source_label}scale={scaled_w}:{scaled_h},crop={out_w}:{out_h}:(in_w-{out_w})/2:(in_h-{out_h})/2[base]")
        cur_v = "[base]"

    # Color adjustments
    if spec.color.brightness != 0 or spec.color.contrast != 1.0 or spec.color.saturation != 1.0:
        next_v = "[colored]"
        filters.append(
            f"{cur_v}eq=brightness={spec.color.brightness}:contrast={spec.color.contrast}:saturation={spec.color.saturation}{next_v}"
        )
        cur_v = next_v

    # Eased punch-in zoom before captions so text stays crisp.
    zoom_filter = _zoom_filter(spec, out_w, out_h, fps)
    if zoom_filter:
        filters.append(f"{cur_v}{zoom_filter}[zoomed]")
        cur_v = "[zoomed]"

    # ASS Captions burn-in (libass via the dedicated ass filter)
    if spec.captions.enabled and ass_path and ass_path.exists():
        escaped_ass = escape_ffmpeg_filter_path(ass_path)
        next_v = "[capped]"
        filters.append(f"{cur_v}ass=filename='{escaped_ass}'{next_v}")
        cur_v = next_v

    # Timed text overlays (title/hook lines at the top, callouts elsewhere)
    dur = float(clip_duration or (spec.end - spec.start) or 1.0)
    for idx, ov in enumerate(spec.overlays):
        if ov.kind == "text" and ov.text:
            next_v = f"[ov_{idx}]"
            x_pos = "(w-tw)/2" if ov.position in ("center", "lower_third", "top_left", "top_right") else "50"
            if ov.position == "lower_third":
                y_pos = "h-th-260"
            elif ov.position in ("top_left", "top_right"):
                y_pos = "140"
            else:
                y_pos = "100"
            size = max(20, int(out_h * max(1, ov.size_pct) / 100.0 / 2))
            start = max(0.0, float(ov.start or 0.0))
            end = min(dur, float(ov.end)) if ov.end is not None else dur
            clean_text = ov.text.replace("\\", "").replace("'", "").replace(":", "").replace("%", "")
            fontfile = _overlay_fontfile()
            font_part = f":fontfile='{fontfile.replace(':', chr(92) + ':')}'" if fontfile else ""
            filters.append(
                f"{cur_v}drawtext=text='{clean_text}'{font_part}:fontsize={size}:fontcolor=white@"
                f"{max(0.0, min(1.0, ov.opacity)):.2f}:x={x_pos}:y={y_pos}:box=1:boxcolor=black@0.45"
                f":enable='between(t,{start:.3f},{max(start + 0.1, end):.3f})'{next_v}"
            )
            cur_v = next_v

    # Global fades / transition polish
    fade_in = max(0.0, float(spec.fade_in_s))
    fade_out = max(0.0, float(spec.fade_out_s))
    if spec.transition.kind == "fade" and fade_in == 0.0:
        fade_in = min(0.35, max(0.0, spec.transition.duration_s))
    if fade_in > 0:
        filters.append(f"{cur_v}fade=t=in:st=0:d={min(fade_in, max(0.1, dur)):.3f}[fadein]")
        cur_v = "[fadein]"
    if fade_out > 0:
        start = max(0.0, dur - fade_out)
        filters.append(f"{cur_v}fade=t=out:st={start:.3f}:d={min(fade_out, max(0.1, dur)):.3f}[fadeout]")
        cur_v = "[fadeout]"

    return ";".join(filters), cur_v


def build_segment_graph(spec: EditSpec) -> Tuple[List[str], str, Optional[str], float]:
    """
    Build trim/speed filters for multi-cut edits.
    Returns (filters, video_label, audio_label, output_duration).
    A single implicit segment is handled by the outer -ss/-t input trim.
    """
    segments = spec.effective_segments()
    duration = sum(
        max(0.0, s.end - s.start) / max(0.5, min(2.0, float(s.speed)))
        for s in segments
    )
    if not spec.segments:
        return [], "[0:v]", None, max(0.1, duration)

    filters: List[str] = []
    pairs: List[str] = []
    for i, seg in enumerate(segments):
        speed = max(0.5, min(2.0, float(seg.speed)))
        filters.append(
            f"[0:v]trim=start={seg.start:.3f}:end={seg.end:.3f},"
            f"setpts=(PTS-STARTPTS)/{speed:.4f}[v{i}]"
        )
        filters.append(
            f"[0:a]atrim=start={seg.start:.3f}:end={seg.end:.3f},"
            f"asetpts=PTS-STARTPTS,atempo={speed:.4f}[a{i}]"
        )
        pairs.append(f"[v{i}][a{i}]")
    filters.append("".join(pairs) + f"concat=n={len(segments)}:v=1:a=1[vcat][acat]")
    return filters, "[vcat]", "[acat]", max(0.1, duration)


def build_audio_filter(spec: EditSpec, source_label: Optional[str], clip_duration: float) -> Tuple[List[str], Optional[str]]:
    """Return audio filters (loudnorm/ducking/speed) and the mapped audio label."""
    filters: List[str] = []
    label = source_label
    if source_label is None:
        if abs(float(spec.speed) - 1.0) > 1e-3:
            speed = max(0.5, min(2.0, float(spec.speed)))
            filters.append(f"[0:a]atempo={speed:.4f}[asped]")
            label = "[asped]"
        else:
            label = "[0:a]"
    if spec.audio.loudnorm:
        filters.append(
            f"{label}loudnorm=I={float(spec.audio.lufs):.1f}:TP=-1.5:LRA=11[anorm]"
        )
        label = "[anorm]"
    if spec.audio.ducking:
        filters.append(
            f"{label}acompressor=threshold=-18dB:ratio=3:attack=20:release=250[aduck]"
        )
        label = "[aduck]"
    if not filters:
        return [], (source_label if source_label else None)
    return filters, label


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
    facecam_region: Optional[Any] = None,
    preview: bool = False,
    output_w: Optional[int] = None,
    output_h: Optional[int] = None,
) -> List[str]:
    """
    Construct command list:
    [ffmpeg, -ss, ..., -to, ..., -i, source, -filter_complex, ..., -c:v, encoder, ..., output]
    """
    source_dur = max(0.1, float(spec.end - spec.start))
    seg_filters, src_v, src_a, out_dur = build_segment_graph(spec)
    pre_filters: List[str] = list(seg_filters)

    # Global speed (single implicit segment) is applied before the layout.
    if not spec.segments and abs(float(spec.speed) - 1.0) > 1e-3:
        speed = max(0.5, min(2.0, float(spec.speed)))
        pre_filters.append(f"[0:v]setpts=PTS/{speed:.4f}[sped]")
        src_v = "[sped]"
        out_dur = source_dur / speed

    filter_graph, out_v = build_filter_graph(
        spec, ass_path, cfg, source_width, source_height,
        facecam_region=facecam_region, output_w=output_w, output_h=output_h,
        source_label=src_v, clip_duration=out_dur,
    )
    ydl_w = int(output_w or spec.output.width or cfg.ffmpeg.output_width)
    ydl_h = int(output_h or spec.output.height or cfg.ffmpeg.output_height)
    ydl_fps = int(spec.output.fps or cfg.ffmpeg.fps)

    audio_filters, audio_label = build_audio_filter(spec, src_a, out_dur)
    full_graph = ";".join([f for f in pre_filters if f] + [filter_graph] + [f for f in audio_filters if f])

    input_args = [str(source_path)]
    if spec.watermark_path and Path(spec.watermark_path).exists():
        input_args.append(str(spec.watermark_path))
        full_graph += (
            f";[1:v]scale=iw*0.14:-1[wm];"
            f"{out_v}[wm]overlay=W-w-32:H-h-32[wmout]"
        )
        out_v = "[wmout]"

    cmd = [ffmpeg_bin, "-y"]
    if spec.segments:
        # Trim filters use absolute source timestamps, so read the whole input.
        cmd += ["-i", input_args[0]]
    else:
        cmd += ["-ss", str(spec.start), "-t", str(source_dur), "-i", input_args[0]]
    for extra in input_args[1:]:
        cmd += ["-i", extra]
    cmd += [
        "-filter_complex", full_graph,
        "-map", out_v,
        "-map", audio_label or "0:a?",
        "-fps_mode", "cfr",
        "-r", str(ydl_fps),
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
        preset = "ultrafast" if preview else cfg.ffmpeg.x264.preset
        crf = 30 if preview else cfg.ffmpeg.x264.crf
        cmd += [
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
        ]

    cmd.append(str(output_path))
    return cmd


def _load_transcript_words(source_path: Path, work_dir: Optional[Path] = None) -> List[Any]:
    """Load word timestamps from work/<source_id>/transcript.json."""
    candidates = []
    if work_dir:
        candidates.append(Path(work_dir) / "transcript.json")
    candidates.append(Path(source_path).parent / "transcript.json")
    tx = next((p for p in candidates if p.exists()), None)
    if tx is None:
        return []
    try:
        data = json.loads(tx.read_text(encoding="utf-8"))
        from clipforge.pipeline.transcribe import WordItem
        words: List[WordItem] = []
        for seg in data.get("segments", []):
            for w in seg.get("words", []):
                words.append(WordItem(
                    word=str(w.get("word", "")),
                    start=float(w.get("start", 0.0)),
                    end=float(w.get("end", 0.0)),
                    confidence=float(w.get("confidence", 1.0)),
                ))
        return words
    except Exception as e:
        log.warning("Could not load transcript words for captions: %s", e)
        return []


def remap_words_for_edit(words: List[Any], spec: EditSpec) -> Tuple[List[Any], float]:
    """Map absolute Whisper words onto output time after cuts and speed changes."""
    from clipforge.pipeline.transcribe import WordItem

    out: List[Any] = []
    if spec.segments:
        offset = 0.0
        for seg in spec.segments:
            seg_dur = max(0.0, seg.end - seg.start)
            speed = max(0.5, min(2.0, float(seg.speed)))
            for w in words:
                if w.end <= seg.start or w.start >= seg.end:
                    continue
                ws = max(seg.start, float(w.start))
                we = min(seg.end, float(w.end))
                if we <= ws:
                    continue
                out.append(WordItem(
                    word=w.word,
                    start=offset + (ws - seg.start) / speed,
                    end=offset + (we - seg.start) / speed,
                    confidence=w.confidence,
                ))
            offset += seg_dur / speed
        return out, max(0.1, offset)

    speed = max(0.5, min(2.0, float(spec.speed)))
    start = float(spec.start)
    end = float(spec.end)
    for w in words:
        if w.end <= start or w.start >= end:
            continue
        ws = max(start, float(w.start))
        we = min(end, float(w.end))
        if we <= ws:
            continue
        out.append(WordItem(
            word=w.word,
            start=(ws - start) / speed,
            end=(we - start) / speed,
            confidence=w.confidence,
        ))
    return out, max(0.1, (end - start) / speed)


def prepare_caption_file(
    source_path: Path,
    spec: EditSpec,
    cfg: ClipForgeConfig,
    tmp_dir: Path,
    work_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Generate an ASS file for this clip from Whisper word timestamps."""
    if not spec.captions.enabled or not getattr(cfg.captions, "burn_in", True):
        return None
    words = _load_transcript_words(source_path, work_dir=work_dir)
    quality = str(getattr(cfg.captions, "quality", "best") or "best")
    cache_path = Path(tmp_dir) / f"{spec.clip_id}_v{spec.version}_best_words.json"
    if quality == "best" and getattr(cfg.captions, "burn_in", True) and words:
        # Second, caption-grade pass: cut audio with 1s padding, best beam (5) + split-on-word.
        audio_wav = None
        if work_dir:
            audio_wav = Path(work_dir) / str(spec.source_id) / "audio.wav"
        if audio_wav and audio_wav.exists():
            try:
                from clipforge.pipeline.transcribe import Transcriber
                if cache_path.exists():
                    import json as _json
                    cached = _json.loads(cache_path.read_text(encoding="utf-8"))
                    words = [WordItem(**w) for w in cached.get("words", [])]
                else:
                    tr = Transcriber(cfg).transcribe_slice(
                        audio_wav, str(spec.source_id), float(spec.start), max(0.1, float(spec.end - spec.start))
                    )
                    words = [w for w in tr.words if w and not (w.word or "").strip()]
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps([{"word": w.word, "start": w.start, "end": w.end, "confidence": w.confidence} for w in words], indent=2),
                        encoding="utf-8",
                    )
            except Exception as e:
                log.warning("Caption-grade best pass failed for %s; using transcript words: %s", spec.clip_id, e)

    if not words:
        log.info("No word timestamps for %s; captions skipped", spec.clip_id)
        return None
    words, caption_dur = remap_words_for_edit(words, spec)
    if not words:
        log.info("No words inside the kept segments for %s; captions skipped", spec.clip_id)
        return None
    from clipforge.pipeline.captions import generate_ass_file

    style = getattr(cfg.captions, "style", None) or spec.captions.preset or "bold_yellow"
    layout_mode = spec.layout.mode
    if layout_mode == "auto":
        layout_mode = cfg.layout.default
    margin_v = int(getattr(cfg.captions, "safe_margin_v", 120))
    if layout_mode == "split":
        # Keep captions in the gameplay half, never on the facecam.
        margin_v = max(margin_v, 160)
    ass_path = tmp_dir / f"{spec.clip_id}_v{spec.version}_captions.ass"
    return generate_ass_file(
        words=words,
        clip_start=0.0,
        clip_end=caption_dur,
        output_ass=ass_path,
        preset_name=style,
        size_pct=spec.captions.size_pct,
        words_per_line=int(getattr(cfg.captions, "words_per_line", 3)),
        uppercase=bool(getattr(cfg.captions, "uppercase", True)),
        margin_v=margin_v,
        max_lines=int(getattr(cfg.captions, "max_lines", 2)),
        emphasis_words=list(getattr(cfg.captions, "emphasis_words", [])),
        font_override=getattr(cfg.captions, "font", None),
    )


def resolve_facecam_region(
    source_path: Path,
    spec: EditSpec,
    cfg: ClipForgeConfig,
    work_dir: Optional[Path] = None,
) -> Optional[Any]:
    """Use an explicit spec rect, then the cached detection, then auto-detect."""
    if spec.layout.facecam_rect:
        return tuple(spec.layout.facecam_rect)
    from clipforge.pipeline.facecam import detect_facecam, facecam_cache_path, load_facecam
    wd = Path(work_dir) if work_dir else Path(source_path).parent
    if facecam_cache_path(wd).exists():
        return load_facecam(wd)
    return detect_facecam(Path(source_path), cfg, wd)


def render_clip(
    source_path: Path,
    spec: EditSpec,
    ass_path: Optional[Path],
    output_dir: Path,
    cfg: ClipForgeConfig,
    source_width: int = 1920,
    source_height: int = 1080,
    preview: bool = False,
    work_dir: Optional[Path] = None,
) -> Path:
    """
    Render clip with burnt-in captions, automatic facecam layout, temporary file
    safety, and encoder fallback (AMF -> libx264). Returns final Path of the MP4.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = resolve(cfg.disk.temp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_preview" if preview else ""
    final_name = f"{spec.clip_id}_{spec.type}_v{spec.version}{suffix}.mp4"
    final_output = output_dir / final_name
    temp_output = tmp_dir / f"rendering_{final_name}"

    from clipforge.config import find_tool_bin
    found_ff = find_tool_bin(cfg, tools_subdir="ffmpeg", bin_subdir="ffmpeg", names=["ffmpeg.exe", "ffmpeg"])
    ffmpeg_bin = str(found_ff) if found_ff else "ffmpeg"

    # Captions are generated from the clip's own cut times unless explicitly supplied.
    if spec.captions.enabled and not (ass_path and Path(ass_path).exists()):
        ass_path = prepare_caption_file(Path(source_path), spec, cfg, tmp_dir, work_dir=work_dir)

    facecam_region = resolve_facecam_region(Path(source_path), spec, cfg, work_dir=work_dir)

    # Encoder determination
    preferred_encoder = "libx264" if preview else cfg.ffmpeg.encoder
    if preferred_encoder == "auto":
        preferred_encoder = "h264_amf" if cfg.scheduler.exclusive_gpu else "libx264"

    encoders_to_try = [preferred_encoder]
    if preferred_encoder == "h264_amf":
        encoders_to_try.append("libx264")

    success = False
    last_err = ""
    segments = spec.effective_segments()
    clip_dur = max(
        0.1,
        sum((s.end - s.start) / max(0.5, min(2.0, s.speed)) for s in segments)
        if spec.segments else float(spec.end - spec.start) / max(0.5, min(2.0, spec.speed)),
    )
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
            facecam_region=facecam_region,
            preview=preview,
            output_w=360 if preview else None,
            output_h=640 if preview else None,
        )
        # Insert -nostats -progress pipe:1 right after ffmpeg_bin
        cmd = [cmd[0], "-nostats", "-progress", "pipe:1", *cmd[1:]]

        log.info("Rendering %s with %s (timeout=%ds)...", spec.clip_id, enc, timeout_s)
        try:
            with make_rich_progress() as prog, HeartbeatMonitor("rendering", f"ffmpeg ({enc})") as hb:
                task = prog.add_task(f"Rendering {spec.clip_id} ({enc})", total=clip_dur)
                # Merge stderr into stdout: a full stderr pipe would deadlock the
                # reader while ffmpeg is still writing progress to stdout.
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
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
                tail: List[str] = []
                try:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        tail.append(line)
                        if len(tail) > 80:
                            tail.pop(0)
                        sec = parse_ffmpeg_progress_line(line)
                        if sec is not None:
                            prog.update(task, completed=min(clip_dur, sec))
                            hb.touch()
                    rc = proc.wait()
                finally:
                    timer.cancel()
                stderr_out = "".join(tail[-40:])

                if timed_out.is_set():
                    last_err = f"Timed out after {timeout_s}s"
                    log.warning("Encoder %s timed out after %ds; killing and falling back", enc, timeout_s)
                    from clipforge.pipeline.timings import console as _c
                    _c.print(f"[yellow]Warning: {enc} timed out after {timeout_s}s - falling back to next encoder...[/yellow]")
                elif rc == 0 and temp_output.exists() and temp_output.stat().st_size > 1000:
                    prog.update(task, completed=clip_dur)
                    success = True
                    log.info("Render succeeded with encoder %s", enc)
                    break
                else:
                    last_err = stderr_out[-400:] if stderr_out else "Empty output file"
                    log.warning("Render with %s failed (rc=%s): %s", enc, rc, last_err)
                    if enc == "h264_amf":
                        from clipforge.pipeline.timings import console as _c
                        _c.print(f"[yellow]Warning: h264_amf failed - falling back to libx264...[/yellow]")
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
