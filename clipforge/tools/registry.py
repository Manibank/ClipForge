"""
Tool Registry and Handlers for the LLM.
Tools allow the AI in chat to mutate EditSpecs, inspect candidates, add overlays, etc.
All tool calls are validated with Pydantic and logged to logs/tools.jsonl.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from clipforge.edit.models import EditHistoryManager, EditSpec, OverlayItem
from clipforge.evalkit.logging_helpers import get_logger, log_tool_call

log = get_logger("tools.registry")


class FindCandidatesArgs(BaseModel):
    source_id: Optional[str] = None
    types: Optional[List[str]] = None
    top_n: int = 5


class SetClipRangeArgs(BaseModel):
    clip_id: str
    start: float
    end: float


class SetClipTypeArgs(BaseModel):
    clip_id: str
    type: str


class SetLayoutArgs(BaseModel):
    clip_id: str
    mode: str
    crop_x: Optional[float] = 0.5
    zoom: Optional[float] = 1.0


class SetCaptionsArgs(BaseModel):
    clip_id: str
    enabled: Optional[bool] = None
    preset: Optional[str] = None
    size_pct: Optional[int] = None
    position: Optional[str] = None


class AddOverlayArgs(BaseModel):
    clip_id: str
    kind: str = "text"
    text: Optional[str] = None
    asset_id: Optional[str] = None
    position: str = "top_right"
    size_pct: int = 18
    opacity: float = 1.0
    start: float = 0.0
    end: Optional[float] = None


class TrimSilenceArgs(BaseModel):
    clip_id: str
    enabled: bool = True
    threshold_db: float = -35.0
    min_gap_s: float = 0.6


class UndoRedoArgs(BaseModel):
    clip_id: str


class ToolRegistry:
    def __init__(self, proj_dir: Path) -> None:
        self.proj_dir = proj_dir
        self.clips_dir = proj_dir / "clips"
        self.history_mgr = EditHistoryManager(self.clips_dir)

    def get_definitions(self) -> List[Dict[str, Any]]:
        """Return OpenAI-compatible tools schema."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "set_clip_range",
                    "description": "Adjust start and end seconds of a clip",
                    "parameters": SetClipRangeArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_layout",
                    "description": "Change 9:16 layout mode (center_crop, blur_fit, stacked, face_follow)",
                    "parameters": SetLayoutArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_captions",
                    "description": "Modify subtitle preset, size, or enabled state",
                    "parameters": SetCaptionsArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_overlay",
                    "description": "Add an overlay image or text callout to the clip",
                    "parameters": AddOverlayArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "trim_silence",
                    "description": "Enable or configure silence/dead-air trimming",
                    "parameters": TrimSilenceArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "undo",
                    "description": "Undo last edit for a clip",
                    "parameters": UndoRedoArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "redo",
                    "description": "Redo last undone edit for a clip",
                    "parameters": UndoRedoArgs.model_json_schema(),
                },
            },
        ]

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, Any, str]:
        """Execute a tool call with pydantic arg validation and history recording."""
        try:
            if tool_name == "set_clip_range":
                args = SetClipRangeArgs.model_validate(arguments)
                spec = self._get_or_create_spec(args.clip_id)
                spec.start = args.start
                spec.end = args.end
                self.history_mgr.save_spec(spec)
                res = {"clip_id": spec.clip_id, "start": spec.start, "end": spec.end, "version": spec.version}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Updated clip {args.clip_id} range to {args.start:.1f}s - {args.end:.1f}s"

            elif tool_name == "set_layout":
                args = SetLayoutArgs.model_validate(arguments)
                spec = self._get_or_create_spec(args.clip_id)
                spec.layout.mode = args.mode  # type: ignore
                if args.crop_x is not None:
                    spec.layout.crop_x = args.crop_x
                if args.zoom is not None:
                    spec.layout.zoom = args.zoom
                self.history_mgr.save_spec(spec)
                res = {"clip_id": spec.clip_id, "layout": spec.layout.model_dump(), "version": spec.version}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Set layout for {args.clip_id} to {args.mode}"

            elif tool_name == "set_captions":
                args = SetCaptionsArgs.model_validate(arguments)
                spec = self._get_or_create_spec(args.clip_id)
                if args.enabled is not None:
                    spec.captions.enabled = args.enabled
                if args.preset:
                    spec.captions.preset = args.preset
                if args.size_pct is not None:
                    spec.captions.size_pct = args.size_pct
                if args.position:
                    spec.captions.position = args.position  # type: ignore
                self.history_mgr.save_spec(spec)
                res = {"clip_id": spec.clip_id, "captions": spec.captions.model_dump(), "version": spec.version}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Updated captions for {args.clip_id}"

            elif tool_name == "add_overlay":
                args = AddOverlayArgs.model_validate(arguments)
                spec = self._get_or_create_spec(args.clip_id)
                ov_id = f"ov_{len(spec.overlays) + 1}"
                ov = OverlayItem(
                    id=ov_id,
                    kind=args.kind,  # type: ignore
                    text=args.text,
                    asset_id=args.asset_id,
                    position=args.position,  # type: ignore
                    size_pct=args.size_pct,
                    opacity=args.opacity,
                    start=args.start,
                    end=args.end,
                )
                spec.overlays.append(ov)
                self.history_mgr.save_spec(spec)
                res = {"clip_id": spec.clip_id, "overlay_id": ov_id, "version": spec.version}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Added overlay to {args.clip_id}: {args.text or args.asset_id} at {args.position}"

            elif tool_name == "trim_silence":
                args = TrimSilenceArgs.model_validate(arguments)
                spec = self._get_or_create_spec(args.clip_id)
                spec.trim_silence.enabled = args.enabled
                spec.trim_silence.threshold_db = args.threshold_db
                spec.trim_silence.min_gap_s = args.min_gap_s
                self.history_mgr.save_spec(spec)
                res = {"clip_id": spec.clip_id, "trim_silence": spec.trim_silence.model_dump()}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Silence trimming {'enabled' if args.enabled else 'disabled'} for {args.clip_id}"

            elif tool_name == "undo":
                args = UndoRedoArgs.model_validate(arguments)
                undone = self.history_mgr.undo(args.clip_id)
                if undone:
                    res = {"clip_id": args.clip_id, "version": undone.version}
                    log_tool_call(tool_name, arguments, res, ok=True)
                    return True, res, f"Undid last edit. Current version is v{undone.version}"
                return False, None, "Nothing to undo"

            elif tool_name == "redo":
                args = UndoRedoArgs.model_validate(arguments)
                redone = self.history_mgr.redo(args.clip_id)
                if redone:
                    res = {"clip_id": args.clip_id, "version": redone.version}
                    log_tool_call(tool_name, arguments, res, ok=True)
                    return True, res, f"Redid edit. Current version is v{redone.version}"
                return False, None, "Nothing to redo"

            else:
                err = f"Unknown tool: {tool_name}"
                log_tool_call(tool_name, arguments, None, ok=False, error=err)
                return False, None, err

        except Exception as e:
            log_tool_call(tool_name, arguments, None, ok=False, error=str(e))
            return False, None, f"Tool error: {e}"

    def _get_or_create_spec(self, clip_id: str) -> EditSpec:
        spec = self.history_mgr.get_current_spec(clip_id)
        if not spec:
            spec = EditSpec(clip_id=clip_id, source_id="default", start=0.0, end=20.0)
            self.history_mgr.save_spec(spec)
        return spec
