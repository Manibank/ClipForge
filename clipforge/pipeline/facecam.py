"""
Facecam detection and caching.

Samples a handful of frames across the source, detects faces with MediaPipe
(falling back to OpenCV's Haar cascade), and derives a stable corner rectangle
for the streamer's facecam. Results are cached per source in work/<id>/facecam.json.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from clipforge.config import ClipForgeConfig
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("pipeline.facecam")


@dataclass
class FacecamRegion:
    x: float
    y: float
    w: float
    h: float
    corner: str = "top_right"
    confidence: float = 0.0
    samples: int = 0
    method: str = "mediapipe"


def facecam_cache_path(work_dir: Path) -> Path:
    return Path(work_dir) / "facecam.json"


def load_facecam(work_dir: Path) -> Optional[FacecamRegion]:
    path = facecam_cache_path(work_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("off"):
            return None
        return FacecamRegion(
            x=float(data["x"]), y=float(data["y"]),
            w=float(data["w"]), h=float(data["h"]),
            corner=str(data.get("corner", "top_right")),
            confidence=float(data.get("confidence", 0.0)),
            samples=int(data.get("samples", 0)),
            method=str(data.get("method", "cache")),
        )
    except Exception as e:
        log.warning("Could not read facecam cache %s: %s", path, e)
        return None


def save_facecam(work_dir: Path, region: Optional[FacecamRegion]) -> None:
    path = facecam_cache_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if region is None:
        path.write_text(json.dumps({"off": True}, indent=2), encoding="utf-8")
        return
    path.write_text(json.dumps(asdict(region), indent=2), encoding="utf-8")


def _corner_for(cx: float, cy: float) -> Optional[str]:
    if 0.32 <= cx <= 0.68 and 0.32 <= cy <= 0.68:
        return None  # centered face = gameplay face, not a corner facecam
    left = cx < 0.5
    top = cy < 0.5
    if left and top:
        return "top_left"
    if not left and top:
        return "top_right"
    if left and not top:
        return "bottom_left"
    return "bottom_right"


def _detect_faces_mediapipe(frame_rgb: np.ndarray) -> List[Tuple[float, float, float, float]]:
    try:
        import mediapipe as mp
        face_detection = mp.solutions.face_detection
        with face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.4) as detector:
            result = detector.process(frame_rgb)
        boxes: List[Tuple[float, float, float, float]] = []
        h, w = frame_rgb.shape[:2]
        for det in (result.detections or []):
            bb = det.location_data.relative_bounding_box
            boxes.append((float(bb.xmin), float(bb.ymin), float(bb.width), float(bb.height)))
            _ = (h, w)
        return boxes
    except Exception as e:
        log.debug("MediaPipe face detection unavailable: %s", e)
        return []


def _detect_faces_haar(frame_bgr: np.ndarray) -> List[Tuple[float, float, float, float]]:
    try:
        import cv2
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(40, 40))
        h, w = frame_bgr.shape[:2]
        return [(float(x) / w, float(y) / h, float(fw) / w, float(fh) / h) for (x, y, fw, fh) in faces]
    except Exception as e:
        log.debug("OpenCV Haar face detection unavailable: %s", e)
        return []


def _corner_rect(corner: str, frac_w: float, frac_h: float) -> Tuple[float, float, float, float]:
    if corner == "top_left":
        return 0.0, 0.0, frac_w, frac_h
    if corner == "top_right":
        return 1.0 - frac_w, 0.0, frac_w, frac_h
    if corner == "bottom_left":
        return 0.0, 1.0 - frac_h, frac_w, frac_h
    return 1.0 - frac_w, 1.0 - frac_h, frac_w, frac_h


def detect_facecam(
    video_path: Path,
    cfg: ClipForgeConfig,
    work_dir: Optional[Path] = None,
    sample_count: Optional[int] = None,
    force: bool = False,
) -> Optional[FacecamRegion]:
    """Detect and cache a stable corner facecam rectangle. Returns None if absent."""
    work_dir = Path(work_dir) if work_dir else Path(video_path).parent
    if not force and facecam_cache_path(work_dir).exists():
        # A cache file (including {"off": true}) is authoritative.
        return load_facecam(work_dir)

    if not video_path or not Path(video_path).exists():
        return None

    try:
        import cv2
    except Exception as e:
        log.warning("OpenCV unavailable; cannot detect facecam: %s", e)
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.warning("Could not open video for facecam detection: %s", video_path)
        return None

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        n = max(4, int(sample_count or getattr(cfg.layout, "sample_frames", 12)))
        indices = [int(i * max(1, total_frames - 1) / max(1, n - 1)) for i in range(n)] if total_frames > 0 else list(range(n))
        corner_votes: Dict[str, int] = {}
        boxes_by_corner: Dict[str, List[Tuple[float, float, float, float]]] = {}
        samples = 0
        method = "mediapipe"

        for idx in indices:
            if total_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            samples += 1
            # Downscale for speed.
            h, w = frame.shape[:2]
            if w > 960:
                scale = 960.0 / w
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = _detect_faces_mediapipe(rgb)
            if not boxes:
                boxes = _detect_faces_haar(frame)
                if boxes:
                    method = "haar"
            if not boxes:
                continue

            # Use largest detected face.
            bx, by, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            corner = _corner_for(cx, cy)
            if not corner:
                continue
            corner_votes[corner] = corner_votes.get(corner, 0) + 1
            boxes_by_corner.setdefault(corner, []).append((bx, by, bw, bh))
    finally:
        cap.release()

    if not corner_votes or samples == 0:
        save_facecam(work_dir, None)
        return None

    corner, hits = max(corner_votes.items(), key=lambda kv: kv[1])
    min_hits = int(getattr(cfg.layout, "min_face_hits", 3))
    confidence = hits / max(1, samples)
    # Require repeatable detections; a single stray face is not a facecam.
    if hits < min_hits and confidence < 0.5:
        log.info("Facecam not stable enough (%d hits / %d samples)", hits, samples)
        save_facecam(work_dir, None)
        return None

    frac = float(getattr(cfg.reframe, "face_corner_fraction", 0.35))
    # Expand the typical face box into a webcam-like rectangle.
    boxes = boxes_by_corner.get(corner, [])
    if boxes:
        med_w = float(np.median([b[2] for b in boxes]))
        med_h = float(np.median([b[3] for b in boxes]))
        frac_w = min(0.55, max(frac * 0.8, med_w * 2.4))
        frac_h = min(0.55, max(frac * 0.8, med_h * 2.4))
    else:
        frac_w = frac_h = frac
    x, y, w, h = _corner_rect(corner, frac_w, frac_h)
    region = FacecamRegion(
        x=round(x, 4), y=round(y, 4), w=round(w, 4), h=round(h, 4),
        corner=corner, confidence=round(confidence, 3), samples=samples, method=method,
    )
    save_facecam(work_dir, region)
    log.info("Detected facecam %s at %s (%.0f%% of samples)", corner, (region.x, region.y, region.w, region.h), confidence * 100)
    return region


def region_from_values(values: List[float], video_width: int, video_height: int) -> FacecamRegion:
    """Accept normalized 0..1 or pixel x y w h values."""
    if len(values) != 4:
        raise ValueError("facecam requires x y w h")
    x, y, w, h = [float(v) for v in values]
    if any(v > 1.0 for v in (x, y, w, h)):
        if video_width <= 0 or video_height <= 0:
            raise ValueError("pixel facecam coordinates need a readable video")
        x, w = x / video_width, w / video_width
        y, h = y / video_height, h / video_height
    x = max(0.0, min(1.0, x)); y = max(0.0, min(1.0, y))
    w = max(0.05, min(1.0 - x, w)); h = max(0.05, min(1.0 - y, h))
    cx, cy = x + w / 2.0, y + h / 2.0
    corner = _corner_for(cx, cy) or "top_right"
    return FacecamRegion(x=round(x, 4), y=round(y, 4), w=round(w, 4), h=round(h, 4), corner=corner, confidence=1.0, samples=0, method="manual")


def probe_video_size(video_path: Path, cfg: ClipForgeConfig) -> Tuple[int, int]:
    from clipforge.pipeline.ingest import probe_file
    try:
        meta = probe_file(Path(video_path), cfg)
        if meta.video:
            return meta.video.width, meta.video.height
    except Exception as e:
        log.warning("Could not probe video size: %s", e)
    return 0, 0
