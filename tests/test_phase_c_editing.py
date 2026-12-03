"""
Phase C acceptance tests: EditSpec multi-cut/reframe/zoom/transitions/overlays,
rule-based presets, Qwen edit validation with fallback, and a real render smoke.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from clipforge.config import find_tool_bin, load_config
from clipforge.edit.models import (
    CutSegment,
    EditSpec,
    OverlayItem,
    TransitionSpec,
    ZoomKeyframe,
)
from clipforge.edit.presets import (
    PRESET_NAMES,
    apply_preset,
    build_cuts_from_pauses,
    choose_preset,
    edit_with_llm,
)
from clipforge.pipeline.render import (
    build_audio_filter,
    build_ffmpeg_render_args,
    build_segment_graph,
    remap_words_for_edit,
    render_clip,
)
from clipforge.pipeline.transcribe import WordItem


def _ffmpeg(cfg) -> str:
    found = find_tool_bin(cfg, tools_subdir="ffmpeg", bin_subdir="ffmpeg", names=["ffmpeg.exe", "ffmpeg"])
    return str(found) if found else "ffmpeg"


def _ffprobe(cfg) -> str:
    found = find_tool_bin(cfg, tools_subdir="ffmpeg", bin_subdir="ffmpeg", names=["ffprobe.exe", "ffprobe"])
    return str(found) if found else "ffprobe"


class _GoodClient:
    def chat(self, messages, **kwargs):
        spec = json.loads(messages[-1]["content"] if len(messages) == 2 else messages[1]["content"])
        current = spec["current_spec"]
        current["zoom_keyframes"] = [{"t": 1.0, "zoom": 1.3, "x": 0.5, "y": 0.4, "hold_s": 0.8}]
        current["layout"]["mode"] = "split"
        current["captions"]["preset"] = "karaoke_pop"
        return {"content": "```json\n" + json.dumps(current) + "\n```"}


class _BadClient:
    def chat(self, messages, **kwargs):
        return {"content": "not json at all"}


def test_presets_cover_promised_names_and_are_valid():
    assert set(PRESET_NAMES) == {"quick_reaction", "action_clutch", "funny_setup", "story_explain"}
    cfg, _ = load_config("laptop_cpu")
    for name in PRESET_NAMES:
        spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=30.0)
        out = apply_preset(spec, name)
        assert out.preset == name
        assert (out.output.width, out.output.height, out.output.fps) == (1080, 1920, 30)
        assert out.captions.preset in ("clean", "bold_yellow", "karaoke_pop")
        assert any(o.position == "top_left" for o in out.overlays)
        # Re-validating proves every preset stays a legal EditSpec.
        EditSpec.model_validate(out.model_dump())
    assert choose_preset(None, "hype") == "action_clutch"
    assert choose_preset(None, "funny") == "funny_setup"
    assert choose_preset("story_explain", "funny") == "story_explain"


def test_edit_with_llm_uses_validated_patch():
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=30.0)
    edited, source = edit_with_llm(spec, "punch in on the kill", _GoodClient(), cfg)
    assert source == "qwen"
    assert edited.layout.mode == "split"
    assert edited.captions.preset == "karaoke_pop"
    assert edited.zoom_keyframes and edited.zoom_keyframes[0].zoom == pytest.approx(1.3)
    assert (edited.clip_id, edited.source_id, edited.version) == ("c1", "s1", spec.version)


def test_edit_with_llm_invalid_json_falls_back_to_preset():
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=30.0, type="hype")
    edited, source = edit_with_llm(spec, "make it crazy", _BadClient(), cfg)
    assert source == "preset"
    assert edited.preset == "action_clutch"
    assert edited.end > edited.start


def test_edit_with_llm_without_client_is_deterministic_preset():
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=20.0)
    edited, source = edit_with_llm(spec, "", None, cfg)
    assert source == "preset"
    assert edited.preset in PRESET_NAMES


def test_segment_graph_trims_speeds_and_concats():
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=20.0)
    spec.segments = [
        CutSegment(start=1.0, end=4.0, speed=1.0),
        CutSegment(start=6.0, end=8.0, speed=2.0),
    ]
    filters, v_label, a_label, duration = build_segment_graph(spec)
    text = "\n".join(filters)
    assert v_label == "[vcat]" and a_label == "[acat]"
    assert "trim=start=1.000:end=4.000" in text
    assert "setpts=(PTS-STARTPTS)/1.0000" in text
    assert "atempo=2.0000" in text
    assert "concat=n=2:v=1:a=1[vcat][acat]" in text
    assert duration == pytest.approx(4.0)


def test_remap_words_accounts_for_cuts_and_speed():
    words = [
        WordItem("a", 0.0, 1.0),
        WordItem("b", 4.5, 5.5),
        WordItem("c", 7.0, 8.0),
    ]
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=20.0)
    spec.segments = [
        CutSegment(start=0.0, end=2.0, speed=1.0),
        CutSegment(start=4.0, end=6.0, speed=2.0),
    ]
    out, duration = remap_words_for_edit(words, spec)
    assert [w.word for w in out] == ["a", "b"]
    assert out[0].start == pytest.approx(0.0)
    assert out[1].start == pytest.approx(2.25)
    assert duration == pytest.approx(3.0)


def test_ffmpeg_args_include_zoom_overlay_fade_and_loudnorm(tmp_path):
    cfg, _ = load_config("laptop_cpu")
    spec = EditSpec(clip_id="c1", source_id="s1", start=1.0, end=6.0)
    spec.zoom_keyframes = [ZoomKeyframe(t=2.0, zoom=1.2, x=0.4, y=0.4, hold_s=0.8)]
    spec.fade_in_s = 0.2
    spec.fade_out_s = 0.3
    spec.overlays = [OverlayItem(id="hook", kind="text", text="INSANE CLUTCH",
                                position="top_left", size_pct=12, start=0.0, end=2.0)]
    spec.transition = TransitionSpec(kind="fade", duration_s=0.2)
    args = build_ffmpeg_render_args(Path("in.mp4"), Path("out.mp4"), spec, None, cfg,
                                    source_width=1920, source_height=1080)
    graph = args[args.index("-filter_complex") + 1]
    assert "zoompan" in graph
    assert "drawtext" in graph and "INSANE CLUTCH" in graph
    assert "fade=t=in" in graph and "fade=t=out" in graph
    assert "loudnorm" in graph
    assert args[args.index("-r") + 1] == "30"
    assert "-n" not in args  # -y must be present for unattended renders
    assert args[0].endswith("ffmpeg.exe") or args[0].endswith("ffmpeg")


def test_audio_filter_handles_silent_and_segment_inputs():
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=10.0)
    filters, label = build_audio_filter(spec, None, 10.0)
    assert filters and label == "[anorm]"
    assert filters[0].startswith("[0:a]")

    filters, label = build_audio_filter(spec, "[acat]", 10.0)
    assert label == "[anorm]"
    assert filters[0].startswith("[acat]")


def test_build_cuts_from_pauses_removes_dead_air():
    spec = EditSpec(clip_id="c1", source_id="s1", start=0.0, end=20.0)
    words = [
        WordItem("one", 0.0, 0.5), WordItem("two", 0.6, 1.0),
        WordItem("three", 4.0, 4.5), WordItem("four", 4.6, 5.0),
    ]
    cuts = build_cuts_from_pauses(spec, words, max_pause_s=1.5, min_keep_s=0.8)
    assert len(cuts) == 2
    assert cuts[0].end == pytest.approx(1.0)
    assert cuts[1].start == pytest.approx(4.0)


@pytest.mark.timeout(90)
def test_real_render_multicut_zoom_overlay(tmp_path):
    """Multi-cut + zoom + overlay + loudnorm through the real render path."""
    cfg, _ = load_config("laptop_cpu")
    cfg.ffmpeg.encoder = "libx264"
    cfg.scheduler.exclusive_gpu = False
    cfg.disk.temp_dir = str(tmp_path / "tmp")
    ffmpeg, ffprobe = _ffmpeg(cfg), _ffprobe(cfg)

    work = tmp_path / "work" / "s_c"
    work.mkdir(parents=True)
    from clipforge.pipeline.facecam import save_facecam
    save_facecam(work, None)
    source = work / "source.mp4"
    subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", "4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(source),
        ],
        check=True, capture_output=True,
    )
    transcript = {
        "source_id": "s_c", "duration_s": 4.0,
        "segments": [{
            "id": 0, "start": 0.0, "end": 4.0, "text": "this is insane clutch",
            "words": [
                {"word": "this", "start": 0.1, "end": 0.3, "confidence": 1.0},
                {"word": "is", "start": 0.3, "end": 0.5, "confidence": 1.0},
                {"word": "insane", "start": 0.5, "end": 0.9, "confidence": 1.0},
                {"word": "clutch", "start": 2.5, "end": 2.9, "confidence": 1.0},
            ],
        }],
    }
    (work / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")

    spec = EditSpec(clip_id="mc", source_id="s_c", start=0.0, end=4.0)
    spec.segments = [
        CutSegment(start=0.1, end=1.5, speed=1.0),
        CutSegment(start=2.4, end=3.4, speed=2.0),
    ]
    spec.zoom_keyframes = [ZoomKeyframe(t=0.6, zoom=1.15, hold_s=0.4)]
    spec.fade_in_s = 0.1
    spec.fade_out_s = 0.1
    spec.overlays = [OverlayItem(id="hook", kind="text", text="CLUTCH",
                                position="top_left", size_pct=12, start=0.0, end=1.2)]
    out = render_clip(
        source_path=source, spec=spec, ass_path=None,
        output_dir=tmp_path / "renders", cfg=cfg,
        source_width=640, source_height=360, work_dir=work,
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
    # 1.4s + 1.0s/2.0 = 1.9s expected output.
    assert abs(float(data["format"]["duration"]) - 1.9) <= 0.6
