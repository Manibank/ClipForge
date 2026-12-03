"""
Phase 3 acceptance tests.
Acceptance requirements (§16):
- Pure python command builder produces ffmpeg argument list (assert on arg list, no shell strings)
- Windows path-escaping tests pass (spaces, colon, non-ASCII)
- ASS captions generation & formatting
- EditSpec versioned history (undo/redo)
"""
from __future__ import annotations

from pathlib import Path
import pytest

from clipforge.config import load_config
from clipforge.edit.models import EditHistoryManager, EditSpec, OverlayItem
from clipforge.pipeline.captions import escape_ffmpeg_filter_path, format_ass_timestamp, generate_ass_file
from clipforge.pipeline.render import build_ffmpeg_render_args
from clipforge.pipeline.transcribe import WordItem


class TestCaptionsAndPathEscaping:
    def test_windows_path_escaping(self):
        # Colon must be escaped with \: and backslashes converted to /
        p = Path("C:/Users/Test User/ClipForge/sub titles/test:file.ass")
        escaped = escape_ffmpeg_filter_path(p)
        assert "\\:" in escaped
        assert "\\" not in escaped.replace("\\:", "")

    def test_ass_timestamp_formatting(self):
        assert format_ass_timestamp(0.0) == "0:00:00.00"
        assert format_ass_timestamp(65.45) == "0:01:05.45"
        assert format_ass_timestamp(3605.12) == "1:00:05.12"

    def test_generate_ass_file_karaoke(self, tmp_path):
        out_ass = tmp_path / "captions.ass"
        words = [
            WordItem(word="HELLO", start=10.0, end=10.5),
            WordItem(word="WORLD", start=10.6, end=11.2),
        ]
        generate_ass_file(
            words=words,
            clip_start=10.0,
            clip_end=15.0,
            output_ass=out_ass,
            preset_name="bold_karaoke",
            size_pct=100,
        )
        assert out_ass.exists()
        content = out_ass.read_text(encoding="utf-8")
        assert "[Script Info]" in content
        assert "PlayResX: 1080" in content
        assert "PlayResY: 1920" in content
        assert "\\k" in content  # Karaoke tags present
        assert "HELLO" in content


class TestCommandBuilder:
    def test_build_ffmpeg_args_center_crop(self):
        cfg, _ = load_config(profile_name="laptop_cpu")
        spec = EditSpec(
            clip_id="k001",
            source_id="s_test",
            type="funny",
            start=10.0,
            end=30.0,
        )
        source = Path("D:/Videos/stream with spaces.mp4")
        output = Path("D:/Clipforge/renders/k001_funny_v1.mp4")

        args = build_ffmpeg_render_args(
            source_path=source,
            output_path=output,
            spec=spec,
            ass_path=None,
            cfg=cfg,
            encoder="libx264",
        )

        # Assert pure list (no single shell string)
        assert isinstance(args, list)
        assert "-ss" in args
        assert "10.0" in args
        assert "-t" in args
        assert "20.0" in args
        assert "-fps_mode" in args
        assert "cfr" in args
        assert "-c:v" in args
        assert "libx264" in args
        assert str(source) in args
        assert str(output) in args
        # Ensure never using copy
        assert "-c copy" not in " ".join(args)

    def test_build_ffmpeg_args_blur_fit_and_overlay(self, tmp_path):
        cfg, _ = load_config(profile_name="laptop_cpu")
        spec = EditSpec(
            clip_id="k002",
            source_id="s_test",
            type="hype",
            start=0.0,
            end=20.0,
            overlays=[
                OverlayItem(id="o1", kind="text", text="Follow @Gamer", position="lower_third")
            ]
        )
        spec.layout.mode = "blur_fit"
        ass_file = tmp_path / "sub.ass"
        ass_file.write_text("dummy ass")

        args = build_ffmpeg_render_args(
            source_path=Path("test.mp4"),
            output_path=Path("out.mp4"),
            spec=spec,
            ass_path=ass_file,
            cfg=cfg,
            encoder="libx264",
        )

        filter_idx = args.index("-filter_complex")
        fg = args[filter_idx + 1]
        assert "boxblur" in fg  # Blur fit active
        assert "ass=" in fg or "subtitles" in fg  # Subtitles burned in
        assert "drawtext" in fg  # Text overlay active


class TestEditHistory:
    def test_undo_redo_lifecycle(self, tmp_path):
        mgr = EditHistoryManager(tmp_path / "clips")
        spec = EditSpec(clip_id="clip_hist", source_id="s1", start=5.0, end=25.0)

        # Initial save (v1)
        spec.version = 0
        mgr.save_spec(spec)
        assert spec.version == 1

        # Mutation 1 (v2)
        spec.start = 7.0
        mgr.save_spec(spec)
        assert spec.version == 2

        # Mutation 2 (v3)
        spec.end = 28.0
        mgr.save_spec(spec)
        assert spec.version == 3

        # Undo to v2
        undone = mgr.undo("clip_hist")
        assert undone is not None
        assert undone.version == 2
        assert undone.start == 7.0

        # Undo to v1
        undone = mgr.undo("clip_hist")
        assert undone is not None
        assert undone.version == 1
        assert undone.start == 5.0

        # Redo back to v2
        redone = mgr.redo("clip_hist")
        assert redone is not None
        assert redone.version == 2
