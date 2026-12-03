"""
Rule-based edit presets and a validated Qwen edit loop.

Presets are intentionally simple and deterministic: they give every clip a
finished look even when the LLM is unavailable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from clipforge.config import ClipForgeConfig
from clipforge.edit.models import (
    CutSegment,
    EditSpec,
    OverlayItem,
    TransitionSpec,
    ZoomKeyframe,
)
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("edit.presets")

PRESET_NAMES = ("quick_reaction", "action_clutch", "funny_setup", "story_explain")


def choose_preset(clip_category: Optional[str], clip_type: Optional[str] = None) -> str:
    if clip_category in PRESET_NAMES:
        return clip_category  # type: ignore[return-value]
    return {
        "hype": "action_clutch",
        "funny": "funny_setup",
        "emotional": "story_explain",
        "tutorial": "story_explain",
        "opinion": "story_explain",
        "suspense": "quick_reaction",
    }.get(clip_type or "", "quick_reaction")


def apply_preset(spec: EditSpec, preset_name: str) -> EditSpec:
    """Mutate the spec with a deterministic look and return it."""
    name = preset_name if preset_name in PRESET_NAMES else "quick_reaction"
    duration = max(1.0, spec.end - spec.start)
    spec.preset = name
    spec.output.width = spec.output.width or 1080
    spec.output.height = spec.output.height or 1920
    spec.output.fps = spec.output.fps or 30
    spec.audio.loudnorm = True

    if name == "quick_reaction":
        spec.captions.preset = "karaoke_pop"
        spec.layout.mode = "auto"
        spec.zoom_keyframes = [ZoomKeyframe(t=duration * 0.55, zoom=1.12, hold_s=0.7)]
        spec.transition = TransitionSpec(kind="fade", duration_s=0.12)
        spec.fade_in_s = 0.08
        spec.fade_out_s = 0.10
    elif name == "action_clutch":
        spec.captions.preset = "bold_yellow"
        spec.layout.mode = "auto"
        spec.zoom_keyframes = [ZoomKeyframe(t=duration * 0.72, zoom=1.16, hold_s=0.9)]
        spec.transition = TransitionSpec(kind="quick_zoom", duration_s=0.2)
        spec.fade_in_s = 0.05
        spec.fade_out_s = 0.12
    elif name == "funny_setup":
        spec.captions.preset = "bold_yellow"
        spec.layout.mode = "auto"
        spec.zoom_keyframes = [ZoomKeyframe(t=duration * 0.68, zoom=1.08, hold_s=0.6)]
        spec.transition = TransitionSpec(kind="cut", duration_s=0.0)
        spec.fade_in_s = 0.0
        spec.fade_out_s = 0.15
    else:  # story_explain
        spec.captions.preset = "clean"
        spec.layout.mode = "auto"
        spec.zoom_keyframes = []
        spec.transition = TransitionSpec(kind="fade", duration_s=0.3)
        spec.fade_in_s = 0.25
        spec.fade_out_s = 0.3

    # A short hook line at the top makes the clip feel intentional.
    if not any(o.kind == "text" and o.position in ("top_left", "top_right") for o in spec.overlays):
        title = str(spec.type).replace("_", " ").capitalize()
        spec.overlays.insert(0, OverlayItem(
            id="hook_title", kind="text", text=title,
            position="top_left", size_pct=12, start=0.0, end=min(3.0, duration),
        ))
    return spec


def build_cuts_from_pauses(
    spec: EditSpec,
    words: List[Any],
    max_pause_s: float = 1.6,
    min_keep_s: float = 1.0,
) -> List[CutSegment]:
    """Create jump-cut segments that remove dead air between spoken words."""
    if not words:
        return []
    kept: List[CutSegment] = []
    seg_start = max(spec.start, float(words[0].start))
    prev_end = seg_start
    for w in words:
        ws, we = float(w.start), float(w.end)
        if we <= spec.start or ws >= spec.end:
            continue
        if ws - prev_end > max_pause_s and ws - seg_start >= min_keep_s:
            kept.append(CutSegment(start=round(seg_start, 3), end=round(prev_end, 3)))
            seg_start = max(spec.start, ws)
        prev_end = max(prev_end, min(spec.end, we))
    if prev_end - seg_start >= min_keep_s:
        kept.append(CutSegment(start=round(seg_start, 3), end=round(prev_end, 3)))
    if len(kept) <= 1:
        return []
    return kept


EDIT_SYSTEM_PROMPT = """You are ClipForge's video editor. You receive the current EditSpec as JSON,
the clip transcript and emotion labels. Return a COMPLETE replacement EditSpec as valid JSON only.

Rules:
- Keep clip_id, source_id and version unchanged.
- Keep start/end within the source and the clip 15-60 seconds long.
- Allowed layout.mode: auto, split, pip, blurfill, center_crop, stacked.
- Allowed caption presets: clean, bold_yellow, karaoke_pop.
- Allowed transition.kind: cut, fade, quick_zoom.
- speed and segment speed must be between 0.5 and 2.0.
- zoom_keyframes zoom between 1.0 and 2.0; t is relative to the output clip.
- Never invent transcript words. Do not add copyrighted music.
- No thinking, no markdown, JSON only.
"""


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None


def edit_with_llm(
    spec: EditSpec,
    instruction: str,
    llm_client: Any,
    cfg: ClipForgeConfig,
    transcript_text: str = "",
    primary_emotion: Optional[str] = None,
    humor_type: Optional[str] = None,
) -> tuple[EditSpec, str]:
    """
    Ask Qwen for a full EditSpec, validate it, retry once, then fall back to a preset.
    Returns (spec, source) where source is "qwen", "qwen_retry", or "preset".
    """
    fallback = apply_preset(spec.model_copy(deep=True), choose_preset(None, spec.type))
    if llm_client is None:
        return fallback, "preset"

    base_payload = {
        "current_spec": spec.model_dump(),
        "instruction": instruction or "Choose a finished short-form edit automatically.",
        "clip_transcript": transcript_text[:4000],
        "emotion": primary_emotion,
        "humor_type": humor_type,
    }
    messages = [
        {"role": "system", "content": EDIT_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(base_payload, ensure_ascii=False)},
    ]
    last_error = ""
    for attempt in range(2):
        try:
            if attempt:
                messages.append({
                    "role": "user",
                    "content": f"Previous answer was invalid: {last_error}. Return only valid EditSpec JSON.",
                })
            raw = llm_client.chat(messages, temperature=0.1, max_tokens=1400, thinking=False)
            if isinstance(raw, dict):
                content = str(raw.get("content") or raw.get("reasoning_content") or "")
            else:
                content = str(getattr(raw, "content", raw))
            data = _extract_json(content)
            if not data:
                last_error = "not JSON"
                continue
            data["clip_id"] = spec.clip_id
            data["source_id"] = spec.source_id
            data["version"] = spec.version
            edited = EditSpec.model_validate(data)
            if edited.end <= edited.start:
                last_error = "end must be after start"
                continue
            if edited.layout.mode not in (
                "auto", "center_crop", "blur_fit", "blurfill", "stacked", "face_follow", "split", "pip",
            ):
                last_error = "invalid layout mode"
                continue
            log.info("Qwen edit accepted for %s (attempt %d)", spec.clip_id, attempt + 1)
            return edited, ("qwen_retry" if attempt else "qwen")
        except Exception as e:
            last_error = str(e)
            log.warning("Qwen edit attempt %d failed for %s: %s", attempt + 1, spec.clip_id, e)
    log.warning("Falling back to rule-based preset for %s: %s", spec.clip_id, last_error)
    return fallback, "preset"
