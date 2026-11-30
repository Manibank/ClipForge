"""
ASS (Advanced SubStation Alpha) subtitle generator.
Supports:
- Presets (bold_karaoke, clean_white)
- Karaoke highlighting (\\k tags with centisecond duration)
- Remapping timestamps after silence trimming
- Proper Windows path escaping for ffmpeg subtitles filter (colons, backslashes)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from clipforge.config import ROOT
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.pipeline.transcribe import WordItem

log = get_logger("pipeline.captions")


def escape_ffmpeg_filter_path(path: Path) -> str:
    """
    Escape a Windows file path for use in ffmpeg filter arguments:
    e.g. C:\\path\\to\\file.ass -> C\\:/path/to/file.ass or C\\:\\\\path\\\\to\\\\file.ass
    Ffmpeg requires escaping colons with \\: and backslashes with / or \\\\.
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
        preset_file = ROOT / "config" / "caption_presets" / "bold_karaoke.yaml"
    with open(preset_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def generate_ass_file(
    words: List[WordItem],
    clip_start: float,
    clip_end: float,
    output_ass: Path,
    preset_name: str = "bold_karaoke",
    size_pct: int = 100,
    words_per_line: int = 3,
    uppercase: bool = True,
    time_remap_fn: Optional[Any] = None,
) -> Path:
    """
    Generate an ASS file with karaoke styling for words within clip boundaries.
    """
    preset = load_caption_preset(preset_name)
    output_ass.parent.mkdir(parents=True, exist_ok=True)

    font_name = preset.get("font", "Arial")
    base_font_size = preset.get("font_size", 72)
    font_size = int(base_font_size * (size_pct / 100.0))
    outline = preset.get("outline_width", 3)
    karaoke_enabled = preset.get("karaoke", True)
    margin_v = preset.get("margin_v", 80)
    alignment = preset.get("alignment", 2)  # bottom center

    # ASS color format &HAABBGGRR
    primary_color = "&H00FFFFFF"
    secondary_color = "&H0000D7FF"  # Gold for karaoke highlight
    outline_color = "&H00000000"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{primary_color},{secondary_color},{outline_color},&H00000000,1,0,0,0,100,100,0,0,1,{outline},1,{alignment},40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    # Filter words inside clip
    clip_words = [w for w in words if w.end > clip_start and w.start < clip_end]

    lines = []
    # Group words into chunks of `words_per_line`
    for i in range(0, len(clip_words), words_per_line):
        chunk = clip_words[i : i + words_per_line]
        if not chunk:
            continue

        raw_start = max(clip_start, chunk[0].start) - clip_start
        raw_end = min(clip_end, chunk[-1].end) - clip_start

        if time_remap_fn:
            start_s = time_remap_fn(raw_start)
            end_s = time_remap_fn(raw_end)
        else:
            start_s = raw_start
            end_s = raw_end

        if end_s <= start_s:
            end_s = start_s + 0.5

        ass_start = format_ass_timestamp(start_s)
        ass_end = format_ass_timestamp(end_s)

        if karaoke_enabled:
            text_parts = []
            for w in chunk:
                w_text = w.word.upper() if uppercase else w.word
                dur_cs = max(1, int(round((w.end - w.start) * 100)))
                text_parts.append(f"{{\\k{dur_cs}}}{w_text}")
            dialogue_text = " ".join(text_parts)
        else:
            words_text = [w.word.upper() if uppercase else w.word for w in chunk]
            dialogue_text = " ".join(words_text)

        lines.append(f"Dialogue: 0,{ass_start},{ass_end},Default,,0,0,0,,{dialogue_text}")

    content = header + "\n".join(lines) + "\n"
    output_ass.write_text(content, encoding="utf-8")
    log.info("Generated ASS caption file at %s (%d dialogue lines)", output_ass, len(lines))
    return output_ass
