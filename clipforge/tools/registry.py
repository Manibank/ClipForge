"""
Tool Registry and Handlers for the LLM.
Tools allow the AI in chat to mutate EditSpecs, inspect candidates, add overlays, etc.
All tool calls are validated with Pydantic and logged to logs/tools.jsonl.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from clipforge.edit.models import EditHistoryManager, EditSpec, OverlayItem
from clipforge.evalkit.logging_helpers import get_logger, log_tool_call

log = get_logger("tools.registry")


class GetCandidatesArgs(BaseModel):
    source_id: Optional[str] = None
    top_n: int = 10


class GetDiagnosticsArgs(BaseModel):
    log_lines: int = 20


class RunScanArgs(BaseModel):
    source_id: Optional[str] = None


class QueueRenderArgs(BaseModel):
    clip_id: str
    confirmed: bool = False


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


class SetCaptionQualityArgs(BaseModel):
    quality: str = Field(..., description="Caption transcription quality: 'best' (caption-grade two-pass) or 'fast' (signal-based transcript)")


class SetInspectClipArgs(BaseModel):
    clip_id: str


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


class IngestSourceArgs(BaseModel):
    target: str = Field(..., description="Local file path or URL to ingest")
    copy_source: bool = False


class EditClipArgs(BaseModel):
    clip_id: str
    instruction: str = Field(
        default="",
        description="Free-text edit direction, e.g. 'punch in on the kill and add a hook title'",
    )
    auto: bool = Field(default=False, description="Use a rule-based preset instead of free text")


class ToolRegistry:
    def __init__(
        self,
        proj_dir: Path,
        cfg: Optional[Any] = None,
        profile_name: str = "laptop_cpu",
        llm_client: Optional[Any] = None,
    ) -> None:
        self.proj_dir = proj_dir
        self.clips_dir = proj_dir / "clips"
        self.history_mgr = EditHistoryManager(self.clips_dir)
        self.cfg = cfg
        self.profile_name = profile_name
        self.llm_client = llm_client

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
                    "description": "Change 9:16 layout mode (auto, split, pip, blurfill, center_crop, stacked)",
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
                    "name": "set_caption_quality",
                    "description": "Set caption transcription quality: 'best' runs a caption-grade two-pass Whisper pass per final clip, 'fast' uses the signal-based transcript",
                    "parameters": SetCaptionQualityArgs.model_json_schema(),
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
            {
                "type": "function",
                "function": {
                    "name": "get_candidates",
                    "description": "Read ranked clip candidates, scores, and reasons from candidates.json",
                    "parameters": GetCandidatesArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_diagnostics",
                    "description": "Read recent app logs and environment diagnostics",
                    "parameters": GetDiagnosticsArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_scan",
                    "description": "Run /scan (transcribe, compute signals, rank candidates) on the current source",
                    "parameters": RunScanArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "queue_render",
                    "description": "Render a clip (requires confirmed=true after user confirmation)",
                    "parameters": QueueRenderArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ingest_source",
                    "description": "Ingest a local video file or URL (YouTube/Twitch/etc.) into the current project. Use when the user asks to download/import a video.",
                    "parameters": IngestSourceArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_clip",
                    "description": "Apply a Qwen-directed or automatic edit to a clip and save a new EditSpec version (layout, zoom, cuts, captions, fades).",
                    "parameters": EditClipArgs.model_json_schema(),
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

            elif tool_name == "set_caption_quality":
                args = SetCaptionQualityArgs.model_validate(arguments)
                if not self.cfg:
                    return False, None, "Config not available for set_caption_quality."
                if args.quality not in ("best", "fast"):
                    return False, None, f"Unknown caption quality: {args.quality}"
                self.cfg.captions.quality = args.quality
                res = {"quality": self.cfg.captions.quality}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Set caption quality to {args.quality}"

            elif tool_name == "inspect_clip":
                args = SetInspectClipArgs.model_validate(arguments)
                from clipforge.pipeline.manager import PipelineManager
                from clipforge.edit.models import EditSpec
                from clipforge.pipeline.render import render_clip
                pm = PipelineManager(self.cfg, self.proj_dir.name, profile_name=self.profile_name)
                # find the clip spec
                spec = pm.get_current_spec(args.clip_id)
                if spec is None:
                    # look in candidates
                    candidates = pm.get_candidates()
                    cand = next((c for c in candidates if c.id == args.clip_id), None)
                    if cand is None:
                        return False, None, f"Clip {args.clip_id} not found."
                    spec = EditSpec(clip_id=cand.id, source_id=cand.source_id, start=cand.start, end=cand.end, type=cand.suggested_type)
                # build inspection data
                # basic info from spec
                lines: List[str] = []
                lines.append(f"Clip ID: {spec.clip_id}")
                lines.append(f"Source ID: {spec.source_id}")
                lines.append(f"Version: {spec.version}")
                lines.append(f"Start: {spec.start:.1f}s, End: {spec.end:.1f}s, Duration: {spec.end - spec.start:.1f}s")
                lines.append(f"Type: {spec.type}")
                lines.append(f"Layout mode: {spec.layout.mode}")
                lines.append(f"Captions preset: {spec.captions.preset}")
                lines.append(f"Captions enabled: {spec.captions.enabled}")
                lines.append(f"Speed: {spec.speed}")
                # try to read metadata
                meta_file = pm.work_dir / spec.source_id / "metadata.json"
                if meta_file.exists():
                    try:
                        import json as _json
                        meta = _json.loads(meta_file.read_text(encoding="utf-8"))
                        vid = meta.get("video", {})
                        lines.append(f"Video: {vid.get('width', '?')}x{vid.get('height', '?')} {vid.get('codec', '?')}")
                        lines.append(f"Duration from metadata: {meta.get('duration', '?')}s")
                    except Exception:
                        pass
                # look for facecam
                from clipforge.pipeline.facecam import load_facecam, facecam_cache_path
                fc_path = facecam_cache_path(pm.work_dir / spec.source_id)
                if fc_path.exists():
                    fc = load_facecam(pm.work_dir / spec.source_id)
                    if fc:
                        lines.append(f"Facecam: corner={fc.corner}, rect=({fc.x}, {fc.y}, {fc.w}, {fc.h})")
                    else:
                        lines.append("Facecam: none cached")
                else:
                    lines.append("Facecam: none cached")
                # look for recent render
                renders_dir = pm.proj_dir / "renders"
                if renders_dir.exists():
                    rfiles = list(renders_dir.glob(f"{spec.clip_id}_*.mp4"))
                    if rfiles:
                        lines.append(f"Last render: {rfiles[0].name}")
                    else:
                        lines.append("Last render: none")
                else:
                    lines.append("Last render: none")
                msg = "\n".join(lines)
                res = {"clip_id": spec.clip_id, "mode": spec.layout.mode, "captions_preset": spec.captions.preset}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, msg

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

            elif tool_name == "get_candidates":
                args = GetCandidatesArgs.model_validate(arguments)
                work_dir = self.proj_dir / "work"
                cand_file = None
                if args.source_id:
                    cand_file = work_dir / args.source_id / "candidates.json"
                elif work_dir.exists():
                    found = list(work_dir.glob("*/candidates.json"))
                    if found:
                        cand_file = found[0]
                if not cand_file or not cand_file.exists():
                    return False, [], "No candidates.json found. Run /scan first."
                cands = json.loads(cand_file.read_text(encoding="utf-8"))[: max(1, args.top_n)]
                log_tool_call(tool_name, arguments, {"count": len(cands)}, ok=True)
                return True, cands, json.dumps(cands, indent=2)

            elif tool_name == "get_diagnostics":
                args = GetDiagnosticsArgs.model_validate(arguments)
                from clipforge.config import resolve
                log_path = resolve("logs/app.log")
                tail = ""
                if log_path.exists():
                    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                    tail = "\n".join(lines[-max(5, args.log_lines) :])
                res = {"log_tail": tail or "(empty)"}
                log_tool_call(tool_name, arguments, {"lines": len(tail.splitlines())}, ok=True)
                return True, res, f"Recent app.log:\n{res['log_tail']}"

            elif tool_name == "run_scan":
                args = RunScanArgs.model_validate(arguments)
                if not self.cfg:
                    return False, None, "Config not available for run_scan."
                from clipforge.pipeline.manager import PipelineManager
                pm = PipelineManager(self.cfg, self.proj_dir.name, profile_name=self.profile_name)
                cands = pm.scan(source_id=args.source_id)
                res = {"candidate_count": len(cands)}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Scan complete: {len(cands)} candidates generated."

            elif tool_name == "queue_render":
                args = QueueRenderArgs.model_validate(arguments)
                if not args.confirmed:
                    msg = f"Confirmation required: please ask the user to confirm rendering clip '{args.clip_id}' before calling queue_render with confirmed=true."
                    log_tool_call(tool_name, arguments, {"confirmed": False}, ok=False, error=msg)
                    return False, None, msg
                if not self.cfg:
                    return False, None, "Config not available for queue_render."
                from clipforge.pipeline.render import render_clip
                spec = self._get_or_create_spec(args.clip_id)
                meta_file = self.proj_dir / "work" / spec.source_id / "metadata.json"
                if not meta_file.exists():
                    return False, None, f"Metadata missing for source {spec.source_id}"
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                src_w = int((meta.get("video") or {}).get("width", 1920) or 1920)
                src_h = int((meta.get("video") or {}).get("height", 1080) or 1080)
                out = render_clip(
                    source_path=Path(meta["file_path"]),
                    spec=spec,
                    ass_path=None,
                    output_dir=self.proj_dir / "renders",
                    cfg=self.cfg,
                    source_width=src_w,
                    source_height=src_h,
                    work_dir=self.proj_dir / "work" / spec.source_id,
                )
                res = {"rendered_path": str(out)}
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, f"Rendered clip {args.clip_id} to {out}"

            elif tool_name == "ingest_source":
                args = IngestSourceArgs.model_validate(arguments)
                if not self.cfg:
                    return False, None, "Config not available for ingest_source."
                from clipforge.pipeline.manager import PipelineManager

                pm = PipelineManager(self.cfg, self.proj_dir.name, profile_name=self.profile_name)
                meta = pm.ingest(args.target, copy_source=args.copy_source)
                res = {
                    "source_id": meta.source_id,
                    "file_path": meta.file_path,
                    "duration_s": meta.duration_s,
                    "title": meta.title,
                    "uploader": meta.uploader,
                    "source_url": meta.source_url,
                    "width": meta.video.width if meta.video else None,
                    "height": meta.video.height if meta.video else None,
                }
                log_tool_call(tool_name, arguments, res, ok=True)
                msg = (
                    f"Ingested {args.target} as {meta.source_id}"
                    f" ({meta.duration_s:.1f}s"
                    + (f", {meta.video.width}x{meta.video.height}" if meta.video else "")
                    + ")"
                )
                return True, res, msg

            elif tool_name == "edit_clip":
                args = EditClipArgs.model_validate(arguments)
                from clipforge.edit.presets import apply_preset, choose_preset, edit_with_llm

                spec = self.history_mgr.get_current_spec(args.clip_id)
                cand = None
                work_dir = self.proj_dir / "work"
                for cand_file in (work_dir.glob("*/candidates.json") if work_dir.exists() else []):
                    try:
                        for c in json.loads(cand_file.read_text(encoding="utf-8")):
                            if c.get("id") == args.clip_id:
                                cand = c
                                break
                    except Exception:
                        continue
                    if cand:
                        break
                if spec is None:
                    if not cand:
                        return False, None, f"Unknown clip {args.clip_id}; run /scan first."
                    spec = EditSpec(
                        clip_id=cand["id"], source_id=cand.get("source_id", "default"),
                        start=float(cand.get("start", 0.0)), end=float(cand.get("end", 20.0)),
                        type=str(cand.get("suggested_type", "funny")),
                    )

                transcript_text = ""
                tx = work_dir / spec.source_id / "transcript.json"
                if tx.exists():
                    try:
                        data = json.loads(tx.read_text(encoding="utf-8"))
                        transcript_text = " ".join(s.get("text", "") for s in data.get("segments", []))
                    except Exception:
                        transcript_text = ""

                if args.auto or not args.instruction.strip():
                    preset = choose_preset(None, spec.type)
                    if cand:
                        preset = choose_preset(cand.get("clip_category"), cand.get("suggested_type"))
                    spec = apply_preset(spec, preset)
                    source = "preset"
                else:
                    spec, source = edit_with_llm(
                        spec, args.instruction, self.llm_client, self.cfg,
                        transcript_text=transcript_text,
                        primary_emotion=(cand or {}).get("primary_emotion"),
                        humor_type=(cand or {}).get("humor_type"),
                    )
                self.history_mgr.save_spec(spec)
                res = {
                    "clip_id": spec.clip_id,
                    "source": source,
                    "version": spec.version,
                    "layout": spec.layout.mode,
                    "captions": spec.captions.preset,
                    "segments": len(spec.segments),
                    "zoom_keyframes": len(spec.zoom_keyframes),
                }
                log_tool_call(tool_name, arguments, res, ok=True)
                return True, res, (
                    f"Edited {spec.clip_id} ({source}): layout={spec.layout.mode}, "
                    f"captions={spec.captions.preset}, v{spec.version}. Use /render to export."
                )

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
