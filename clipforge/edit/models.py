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
    "split", "pip",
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
