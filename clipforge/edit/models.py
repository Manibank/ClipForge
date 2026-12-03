"""
EditSpec data models and versioned history management.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

LayoutMode = Literal[
    "auto", "center_crop", "blur_fit", "blurfill", "stacked", "face_follow",
    "split", "pip", "crop_fill",
]
PositionAnchor = Literal["top_left", "top_right", "bottom_left", "bottom_right", "center", "lower_third"]


class TrimSilenceSpec(BaseModel):
    enabled: bool = False
    threshold_db: float = -35.0
    min_gap_s: float = 0.6


class LayoutSpec(BaseModel):
    mode: LayoutMode = "auto"
    crop_x: float = 0.5  # 0.0 left to 1.0 right
    zoom: float = 1.0
    facecam_region: Optional[PositionAnchor] = None
    # Normalized [x, y, w, h] in source frame; None = use cached detection
    facecam_rect: Optional[List[float]] = None


class CaptionsSpec(BaseModel):
    enabled: bool = True
    preset: str = "bold_karaoke"
    size_pct: int = 100
    position: PositionAnchor = "lower_third"


class OverlayItem(BaseModel):
    id: str
    kind: Literal["image", "text"] = "image"
    asset_id: Optional[str] = None
    text: Optional[str] = None
    position: PositionAnchor = "top_right"
    size_pct: int = 18
    opacity: float = 1.0
    start: float = 0.0
    end: Optional[float] = None
    animation: Literal["none", "fade", "slide"] = "fade"


class ColorSpec(BaseModel):
    brightness: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0


class CutSegment(BaseModel):
    """A piece of the source kept in the edit (absolute source seconds)."""
    start: float
    end: float
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class ZoomKeyframe(BaseModel):
    """Relative clip time inside the output (seconds) plus focus point."""
    t: float = 0.0
    zoom: float = Field(default=1.0, ge=1.0, le=2.0)
    x: float = Field(default=0.5, ge=0.0, le=1.0)
    y: float = Field(default=0.5, ge=0.0, le=1.0)
    hold_s: float = Field(default=0.8, ge=0.1, le=8.0)


class TransitionSpec(BaseModel):
    kind: Literal["cut", "fade", "quick_zoom"] = "cut"
    duration_s: float = Field(default=0.2, ge=0.0, le=1.0)


class AudioSpec(BaseModel):
    loudnorm: bool = True
    ducking: bool = False
    lufs: float = -16.0


class OutputSpec(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    preset: str = "veryfast"
    crf: int = 18


class EditSpec(BaseModel):
    clip_id: str
    source_id: str
    type: str = "funny"
    version: int = 1
    start: float
    end: float
    trim_silence: TrimSilenceSpec = Field(default_factory=TrimSilenceSpec)
    layout: LayoutSpec = Field(default_factory=LayoutSpec)
    captions: CaptionsSpec = Field(default_factory=CaptionsSpec)
    overlays: List[OverlayItem] = Field(default_factory=list)
    speed: float = 1.0
    color: ColorSpec = Field(default_factory=ColorSpec)
    # Phase C editing toolkit
    segments: List[CutSegment] = Field(default_factory=list)
    zoom_keyframes: List[ZoomKeyframe] = Field(default_factory=list)
    transition: TransitionSpec = Field(default_factory=TransitionSpec)
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0
    audio: AudioSpec = Field(default_factory=AudioSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)
    watermark_path: Optional[str] = None
    preset: Optional[str] = None

    def effective_segments(self) -> List[CutSegment]:
        """Return explicit segments, or one segment covering the whole clip."""
        if self.segments:
            return [s for s in self.segments if s.end > s.start]
        return [CutSegment(start=self.start, end=self.end, speed=max(0.5, min(2.0, self.speed)))]


class EditHistoryManager:
    """Manages undo/redo stacks of EditSpec files stored on disk."""

    def __init__(self, clip_dir: Path) -> None:
        self.clip_dir = clip_dir
        self.clip_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir = clip_dir / "history"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self._undo_stack: List[int] = []
        self._redo_stack: List[int] = []

    def get_current_spec(self, clip_id: str) -> Optional[EditSpec]:
        spec_path = self.clip_dir / f"{clip_id}.json"
        if not spec_path.exists():
            return None
        with open(spec_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return EditSpec.model_validate(data)

    def save_spec(self, spec: EditSpec) -> None:
        spec_path = self.clip_dir / f"{spec.clip_id}.json"
        # If exists, save to history before overwriting
        if spec_path.exists():
            with open(spec_path, "r", encoding="utf-8") as f:
                old_data = json.load(f)
            v = old_data.get("version", 1)
            hist_file = self.history_dir / f"{spec.clip_id}_v{v}.json"
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump(old_data, f, indent=2)
            self._undo_stack.append(v)
            self._redo_stack.clear()

        spec.version += 1
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec.model_dump(), f, indent=2)

    def undo(self, clip_id: str) -> Optional[EditSpec]:
        if not self._undo_stack:
            return None
        current = self.get_current_spec(clip_id)
        if current:
            # push to redo
            self._redo_stack.append(current.version)

        prev_v = self._undo_stack.pop()
        hist_file = self.history_dir / f"{clip_id}_v{prev_v}.json"
        if not hist_file.exists():
            return None

        with open(hist_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        spec = EditSpec.model_validate(data)
        spec_path = self.clip_dir / f"{clip_id}.json"
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec.model_dump(), f, indent=2)
        return spec

    def redo(self, clip_id: str) -> Optional[EditSpec]:
        if not self._redo_stack:
            return None
        next_v = self._redo_stack.pop()
        hist_file = self.history_dir / f"{clip_id}_v{next_v}.json"
        if not hist_file.exists():
            return None

        with open(hist_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        spec = EditSpec.model_validate(data)
        spec_path = self.clip_dir / f"{clip_id}.json"
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec.model_dump(), f, indent=2)
        return spec
