"""
Phase A acceptance tests: finished-looking clips.

Covers:
- default 9:16 layout selection (split with facecam, blurfill without)
- word-level ASS caption generation with karaoke highlight
- transcript discovery from the project work folder
- facecam cache / manual override / off
- a real ffmpeg smoke render (1080x1920, h264+aac, ass filter)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from clipforge.config import find_tool_bin, load_config
from clipforge.edit.models import EditSpec
from clipforge.pipeline.captions import generate_ass_file
from clipforge.pipeline.facecam import (
    FacecamRegion,
    facecam_cache_path,
    load_facecam,
    region_from_values,
    save_facecam,
)
from clipforge.pipeline.render import (
    build_ffmpeg_render_args,
    build_filter_graph,
    prepare_caption_file,
    render_clip,
)
from clipforge.pipeline.transcribe import WordItem


def _ffmpeg(cfg) -> str:
    found = find_tool_bin(cfg, tools_subdir="ffmpeg", bin_subdir="ffmpeg", names=["ffmpeg.exe", "ffmpeg"])
    return str(found) if found else "ffmpeg"


def _ffprobe(cfg) -> str:
    found = find_tool_bin(cfg, tools_subdir="ffmpeg", bin_subdir="ffmpeg", names=["ffprobe.exe", "ffprobe"])
    return str(found) if found else "ffprobe"


def test_default_layout_split_when_facecam_found():
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=20.0)
    graph, out = build_filter_graph(
        spec, None, cfg, source_width=1920, source_height=1080,
        facecam_region=FacecamRegion(x=0.68, y=0.02, w=0.30, h=0.30, corner="top_right"),
    )
    assert "vstack" in graph
    assert "crop=iw*0.3000" in graph
    assert out == "[base]"


def test_default_layout_blurfill_without_facecam():
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=20.0)
    graph, out = build_filter_graph(spec, None, cfg, source_width=1920, source_height=1080)
    assert "boxblur" in graph
    assert "vstack" not in graph
    assert out == "[base]"


def test_pip_layout_builds_overlay():
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=20.0)
    spec.layout.mode = "pip"
    graph, out = build_filter_graph(
        spec, None, cfg, source_width=1920, source_height=1080,
        facecam_region=(0.7, 0.03, 0.28, 0.28),
    )
    assert "overlay=" in graph
    assert "[out]" == out


def test_ass_captions_are_word_level_and_karaoke(tmp_path):
    words = [
        WordItem("this", 0.0, 0.2),
        WordItem("is", 0.2, 0.35),
        WordItem("insane", 0.35, 0.8),
        WordItem("clutch", 0.8, 1.2),
    ]
    out = tmp_path / "cap.ass"
    generate_ass_file(words, 0.0, 1.5, out, preset_name="bold_yellow", margin_v=160)
    text = out.read_text(encoding="utf-8")
    # One dialogue event per word (karaoke highlight), not one per segment.
    assert text.count("Dialogue:") == 4
    assert "\\k" in text
    assert "INSANE" in text
    assert "PlayResX: 1080" in text and "PlayResY: 1920" in text
    assert "MarginV" not in text or "160" in text


def test_prepare_caption_file_uses_project_work_dir(tmp_path):
    cfg, _ = load_config("laptop_cpu")
    work = tmp_path / "work" / "s1"
    work.mkdir(parents=True)
    source = work / "source.mp4"
    source.write_bytes(b"not a real video")
    transcript = {
        "source_id": "s1",
        "duration_s": 3.0,
        "segments": [
            {"id": 0, "start": 0.0, "end": 2.0, "text": "hello there",
             "words": [
                 {"word": "hello", "start": 0.1, "end": 0.5, "confidence": 1.0},
                 {"word": "there", "start": 0.5, "end": 0.9, "confidence": 1.0},
             ]},
        ],
    }
    (work / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=2.0)
    ass = prepare_caption_file(source, spec, cfg, tmp_path, work_dir=work)
    assert ass is not None and ass.exists()
    assert "HELLO" in ass.read_text(encoding="utf-8")


def test_facecam_cache_roundtrip_and_off(tmp_path):
    region = FacecamRegion(x=0.7, y=0.02, w=0.28, h=0.28, corner="top_right")
    save_facecam(tmp_path, region)
    assert facecam_cache_path(tmp_path).exists()
    loaded = load_facecam(tmp_path)
    assert loaded is not None and loaded.corner == "top_right"

    save_facecam(tmp_path, None)
    assert load_facecam(tmp_path) is None


def test_facecam_manual_pixel_values_are_normalized():
    region = region_from_values([960, 40, 480, 480], 1920, 1080)
    assert 0.45 < region.x < 0.55
    assert region.w > 0.2


def test_ffmpeg_args_include_ass_and_layout_filter(tmp_path):
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=1.0, end=6.0)
    ass = tmp_path / "c.ass"
    ass.write_text("dummy", encoding="utf-8")
    args = build_ffmpeg_render_args(
        Path("in.mp4"), Path("out.mp4"), spec, ass, cfg,
        facecam_region=(0.7, 0.03, 0.28, 0.28),
        source_width=1920, source_height=1080,
    )
    graph = args[args.index("-filter_complex") + 1]
    assert "ass=" in graph
    assert "vstack" in graph  # split layout
    assert args[args.index("-r") + 1] == "30"


@pytest.mark.timeout(90)
def test_real_render_smoke_1080x1920_with_captions(tmp_path):
    """Generate a synthetic clip and render it through the real render path."""
    cfg, _ = load_config("laptop_cpu")
    cfg.ffmpeg.encoder = "libx264"
    cfg.scheduler.exclusive_gpu = False
    cfg.disk.temp_dir = str(tmp_path / "tmp")
    ffmpeg = _ffmpeg(cfg)
    ffprobe = _ffprobe(cfg)

    work = tmp_path / "work" / "s_smoke"
    work.mkdir(parents=True)
    # Explicitly disable facecam so layout picks blurfill deterministically.
    save_facecam(work, None)
    source = work / "source.mp4"
    subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", "3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    transcript = {
        "source_id": "s_smoke",
        "duration_s": 3.0,
        "segments": [{
            "id": 0, "start": 0.0, "end": 3.0, "text": "this is insane clutch",
            "words": [
                {"word": "this", "start": 0.1, "end": 0.3, "confidence": 1.0},
                {"word": "is", "start": 0.3, "end": 0.5, "confidence": 1.0},
                {"word": "insane", "start": 0.5, "end": 1.0, "confidence": 1.0},
                {"word": "clutch", "start": 1.0, "end": 1.4, "confidence": 1.0},
            ],
        }],
    }
    (work / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")

    spec = EditSpec(clip_id="smoke", source_id="s_smoke", start=0.2, end=2.2)
    out = render_clip(
        source_path=source,
        spec=spec,
        ass_path=None,
        output_dir=tmp_path / "renders",
        cfg=cfg,
        source_width=640,
        source_height=360,
        work_dir=work,
    )
    assert out.exists()

    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(out)],
        check=True, capture_output=True, text=True,
    )
    data = json.loads(probe.stdout)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next(s for s in data["streams"] if s["codec_type"] == "audio")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert video["codec_name"] == "h264"
    assert audio["codec_name"] == "aac"
    assert abs(float(data["format"]["duration"]) - 2.0) <= 0.5

    # The burnt-in caption file and the layout graph were actually used.
    generated = list((Path(tmp_path) / "renders").glob("*.mp4"))
    assert generated
    ass_files = list(Path(cfg.disk.temp_dir).glob("*_captions.ass"))
    assert ass_files, "expected a generated caption ASS file"
    assert "INSANE" in ass_files[0].read_text(encoding="utf-8")

    # A blurfill frame must differ from a plain center crop of the same source.
    out_frame = tmp_path / "out_frame.png"
    ref_frame = tmp_path / "ref_frame.png"
    subprocess.run([ffmpeg, "-y", "-ss", "1.0", "-i", str(out), "-frames:v", "1", str(out_frame)],
                   check=True, capture_output=True)
    subprocess.run(
        [ffmpeg, "-y", "-ss", "1.2", "-i", str(source),
         "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
         "-frames:v", "1", str(ref_frame)],
        check=True, capture_output=True,
    )
    try:
        import numpy as np
        from PIL import Image
        a = np.asarray(Image.open(out_frame).convert("RGB"), dtype=float)
        b = np.asarray(Image.open(ref_frame).convert("RGB"), dtype=float)
        assert float(np.mean(np.abs(a - b))) > 1.0
    except ImportError:
        pass
