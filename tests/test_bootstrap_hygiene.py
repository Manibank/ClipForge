"""
Release / DevOps bootstrap & git-hygiene tests.
"""
from __future__ import annotations

import json
from pathlib import Path

from clipforge.config import ROOT, find_tool_bin, load_config


class TestReleaseHygiene:
    def test_manifest_json_valid_and_pinned(self):
        manifest_path = ROOT / "models" / "manifest.json"
        assert manifest_path.exists()
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = data.get("items", [])
        ids = {it["id"] for it in items}
        assert {"qwen_text", "qwen_mmproj", "whisper_large_v3_turbo", "whisper_small_en", "ffmpeg", "llama_cpp_vulkan", "whisper_cpp"} <= ids

        for it in items:
            assert it["url"].startswith("https://")
            assert len(it["sha256"]) == 64
            assert int(it["size"]) > 0
            assert not Path(it["dest"]).is_absolute()

    def test_lockfile_and_hygiene_files_present(self):
        assert (ROOT / "ClipForge.bat").exists()
        assert (ROOT / "scripts" / "bootstrap.ps1").exists()
        assert (ROOT / "scripts" / "check_repo.ps1").exists()
        assert (ROOT / "requirements.lock").exists()
        assert (ROOT / ".gitattributes").exists()
        assert (ROOT / ".env.example").exists()
        assert (ROOT / "assets" / "test_frame.png").exists()

    def test_find_tool_bin_prefers_tools_over_bin(self, tmp_path, monkeypatch):
        import clipforge.config as cfg_mod
        monkeypatch.setattr(cfg_mod, "ROOT", tmp_path)
        (tmp_path / "config" / "profiles").mkdir(parents=True)
        import shutil
        orig = Path(__file__).resolve().parent.parent
        shutil.copy(orig / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
        shutil.copy(orig / "config" / "profiles" / "laptop_cpu.yaml", tmp_path / "config" / "profiles" / "laptop_cpu.yaml")

        cfg, _ = load_config(profile_name="laptop_cpu")
        (tmp_path / "tools" / "ffmpeg").mkdir(parents=True)
        (tmp_path / "bin" / "ffmpeg").mkdir(parents=True)
        t_ff = tmp_path / "tools" / "ffmpeg" / "ffmpeg.exe"
        b_ff = tmp_path / "bin" / "ffmpeg" / "ffmpeg.exe"
        t_ff.write_text("tools")
        b_ff.write_text("bin")

        found = find_tool_bin(cfg, "ffmpeg", "ffmpeg", ["ffmpeg.exe"], allow_system_path=False)
        assert found == t_ff
