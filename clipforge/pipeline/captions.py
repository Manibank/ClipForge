"""
ASS (Advanced SubStation Alpha) subtitle generator.
Supports:
- Presets (clean, bold_yellow, karaoke_pop, bold_karaoke, clean_white)
- Karaoke word-by-word highlight with emphasis words larger/colored
- Max 2 lines, safe lower-third margins
- Remapping timestamps after silence trimming
- Proper Windows path escaping for ffmpeg ass/subtitles filters
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from clipforge.config import ROOT
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.pipeline.transcribe import WordItem

log = get_logger("pipeline.captions")

# Fonts that ship with Windows. Anything else falls back to Arial so libass
# never silently picks a missing/mismatched font.
_WINDOWS_FONTS = {
    "arial", "arial black", "impact", "segoe ui", "tahoma", "verdana",
    "calibri", "trebuchet ms", "georgia", "times new roman", "courier new",
}


def resolve_caption_font(requested: Optional[str], override: Optional[str] = None) -> str:
    """Return a font that exists on Windows, or Arial as a safe fallback."""
    name = (override or requested or "Arial").strip()
    if name.lower() in _WINDOWS_FONTS:
        return name
    log.info("Caption font %r not in Windows font whitelist; using Arial", name)
    return "Arial"


def escape_ffmpeg_filter_path(path: Path) -> str:
    """
    Escape a Windows file path for use in ffmpeg filter arguments:
    e.g. C:\\path\\to\\file.ass -> C\\:/path/to/file.ass
    Ffmpeg requires escaping colons with \\: and backslashes with /.
    """
    p_str = str(path.resolve()).replace("\\", "/")
    # Escape drive colon C: -> C\:
    if len(p_str) >= 2 and p_str[1] == ":":
        p_str = p_str[0] + "\\:" + p_str[2:]
    return p_str


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc"""
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def load_caption_preset(preset_name: str) -> Dict[str, Any]:
    preset_file = ROOT / "config" / "caption_presets" / f"{preset_name}.yaml"
    if not preset_file.exists():
        # Accept older names and map to the closest new style.
        aliases = {"bold_karaoke": "bold_yellow", "clean_white": "clean"}
        alt = aliases.get(preset_name)
        if alt:
            preset_file = ROOT / "config" / "caption_presets" / f"{alt}.yaml"
    if not preset_file.exists():
        preset_file = ROOT / "config" / "caption_presets" / "bold_yellow.yaml"
    with open(preset_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _ass_color(hex_rgb: str) -> str:
    """Convert RRGGBB to ASS &H00BBGGRR."""
    h = re.sub(r"[^0-9A-Fa-f]", "", str(hex_rgb or "FFFFFF")).upper()
    if len(h) != 6:
        h = "FFFFFF"
    rr, gg, bb = h[0:2], h[2:4], h[4:6]
    return f"&H00{bb}{gg}{rr}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _split_two_lines(text: str, max_chars: int = 24) -> str:
    """Keep captions to at most two lines with a manual break."""
    if len(text) <= max_chars or " " not in text:
        return text
    mid = len(text) // 2
    left = text.rfind(" ", 0, mid)
    right = text.find(" ", mid)
    split_at = left if left != -1 and (right == -1 or mid - left <= right - mid) else right
    if split_at == -1:
        return text
    return text[:split_at].rstrip() + "\\N" + text[split_at:].strip()


def _is_emphasis(word: str, emphasis_words: List[str]) -> bool:
    clean = word.lower().strip(".,!?:;\"'()[]")
    return clean in {w.lower() for w in emphasis_words}


def generate_ass_file(
    words: List[WordItem],
    clip_start: float,
    clip_end: float,
    output_ass: Path,
    preset_name: str = "bold_yellow",
    size_pct: int = 100,
    words_per_line: int = 3,
    uppercase: bool = True,
    time_remap_fn: Optional[Any] = None,
    margin_v: Optional[int] = None,
    max_lines: int = 2,
    emphasis_words: Optional[List[str]] = None,
    font_override: Optional[str] = None,
) -> Path:
    """
    Generate an ASS file with karaoke styling for words within clip boundaries.

    Each event covers a short line of words; karaoke presets emit one event per
    word so the active word is highlighted while the rest of the line stays white.
    """
    preset = load_caption_preset(preset_name)
    output_ass.parent.mkdir(parents=True, exist_ok=True)

    font_name = resolve_caption_font(preset.get("font", "Arial"), font_override)
    base_font_size = int(preset.get("font_size", 72))
    font_size = int(base_font_size * (size_pct / 100.0))
    outline = int(preset.get("outline_width", 3))
    karaoke_enabled = bool(preset.get("karaoke", True))
    margin_v_final = int(margin_v if margin_v is not None else preset.get("margin_v", 120))
    margin_h = int(preset.get("margin_h", 60))
    alignment = int(preset.get("alignment", 2))  # bottom center
    emphasis = list(emphasis_words or [])
    emphasis_scale = float(preset.get("emphasis_scale", 1.15))
    emphasis_size = int(font_size * emphasis_scale)

    primary = _ass_color(preset.get("primary_color", "FFFFFF"))
    secondary = _ass_color(preset.get("secondary_color", "FFD700"))
    outline_color = _ass_color(preset.get("outline_color", "000000"))
    shadow_color = _ass_color(preset.get("shadow_color", "000000"))
    bold = -1 if preset.get("bold", True) else 0
    italic = -1 if preset.get("italic", False) else 0
    shadow = int(preset.get("shadow_depth", 1))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{primary},{secondary},{outline_color},{shadow_color},{bold},{italic},0,0,100,100,0,0,1,{outline},{shadow},{alignment},{margin_h},{margin_h},{margin_v_final},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    # Filter words inside clip
    clip_words = [w for w in words if w.end > clip_start and w.start < clip_end]
    lines: List[str] = []

    def _render_word_text(
        line_words: List[WordItem],
        active_idx: int,
        include_suffix: bool = True,
    ) -> str:
        """Build line text with karaoke highlight and emphasis scaling."""
        pieces: List[str] = []
        for idx, w in enumerate(line_words):
            raw = w.word.strip()
            if not raw:
                continue
            text = raw.upper() if uppercase else raw
            text = _ass_escape(text)
            active = idx == active_idx
            emphasized = _is_emphasis(raw, emphasis)
            tags: List[str] = []
            if karaoke_enabled and include_suffix:
                dur_cs = max(1, int(round((w.end - w.start) * 100)))
                tags.append(f"\\k{dur_cs}")
            if active and karaoke_enabled:
                tags.append(f"\\c{secondary}")
            else:
                tags.append(f"\\c{primary}")
            if emphasized:
                tags.append(f"\\fs{emphasis_size}")
            if tags:
                pieces.append("{" + "".join(tags) + "}" + text)
            else:
                pieces.append(text)
        line = " ".join(pieces)
        return _split_two_lines(line)

    for i in range(0, len(clip_words), max(1, words_per_line)):
        chunk = clip_words[i : i + max(1, words_per_line)]
        if not chunk:
            continue

        raw_start = max(clip_start, chunk[0].start) - clip_start
        raw_end = min(clip_end, chunk[-1].end) - clip_start

        if time_remap_fn:
            raw_start = time_remap_fn(raw_start)
            raw_end = time_remap_fn(raw_end)

        if raw_end <= raw_start:
            raw_end = raw_start + 0.5

        if karaoke_enabled:
            # One event per word so the active word is highlighted.
            for w_idx, w in enumerate(chunk):
                w_start = max(clip_start, w.start) - clip_start
                w_end = min(clip_end, max(w.end, w.start + 0.12)) - clip_start
                if time_remap_fn:
                    w_start, w_end = time_remap_fn(w_start), time_remap_fn(w_end)
                if w_end <= w_start:
                    w_end = w_start + 0.12
                ass_start = format_ass_timestamp(max(0.0, w_start))
                ass_end = format_ass_timestamp(max(w_end, w_start + 0.05))
                text = _render_word_text(chunk, w_idx)
                lines.append(f"Dialogue: 0,{ass_start},{ass_end},Default,,0,0,0,,{text}")
        else:
            ass_start = format_ass_timestamp(max(0.0, raw_start))
            ass_end = format_ass_timestamp(max(raw_end, raw_start + 0.05))
            text = _render_word_text(chunk, -1, include_suffix=False)
            lines.append(f"Dialogue: 0,{ass_start},{ass_end},Default,,0,0,0,,{text}")

    content = header + "\n".join(lines) + "\n"
    output_ass.write_text(content, encoding="utf-8")
    log.info("Generated ASS caption file at %s (%d dialogue lines)", output_ass, len(lines))
    return output_ass


def find_words_for_clip(words: List[WordItem], clip_start: float, clip_end: float) -> List[WordItem]:
    """Return words overlapping the clip range, clipped to the range."""
    out: List[WordItem] = []
    for w in words:
        if w.end <= clip_start or w.start >= clip_end:
            continue
        out.append(WordItem(
            word=w.word,
            start=max(clip_start, w.start),
            end=min(clip_end, w.end),
            confidence=w.confidence,
        ))
    return out
