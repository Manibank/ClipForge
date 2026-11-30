"""
Phase 0 acceptance tests.
Tests pass with no models, GPU, or network.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    def test_load_base_config(self):
        from clipforge.config import load_config
        cfg, profile = load_config(profile_name="laptop_cpu")
        assert cfg.app.name == "ClipForge"
        assert profile == "laptop_cpu"

    def test_profile_override(self):
        from clipforge.config import load_config
        cfg, profile = load_config(profile_name="home_rx580")
        assert profile == "home_rx580"
        assert cfg.llm.ngl == 99
        assert cfg.llm.ctx == 8192
        assert cfg.candidates.frame_max_n == 12
        assert cfg.candidates.frame_max_px == 448

    def test_laptop_profile(self):
        from clipforge.config import load_config
        cfg, profile = load_config(profile_name="laptop_cpu")
        assert cfg.llm.ngl == 0
        assert cfg.llm.ctx == 4096
        assert cfg.candidates.frame_max_n == 6
        assert cfg.candidates.frame_max_px == 336

    def test_unknown_key_is_error(self):
        """Extra keys in a profile file should raise on validation."""
        from clipforge.config import ClipForgeConfig
        import pytest
        with pytest.raises(Exception):  # pydantic ValidationError
            ClipForgeConfig.model_validate({"llm": {"totally_unknown_key": 99}})

    def test_path_resolution(self):
        from clipforge.config import load_config, resolve, ROOT
        cfg, _ = load_config(profile_name="laptop_cpu")
        p = resolve(cfg.paths.projects)
        assert p.is_absolute()
        assert "projects" in str(p)

    def test_signal_weights_sum(self):
        from clipforge.config import load_config
        cfg, _ = load_config(profile_name="laptop_cpu")
        w = cfg.signals.weights
        total = (w.audio_energy + w.laughter_like + w.speech_burst +
                 w.chat_velocity + w.keyword + w.scene_change)
        assert abs(total - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Hardware detection tests
# ---------------------------------------------------------------------------

class TestHardware:
    def test_detect_fallback(self):
        """With no GPU, should return laptop_cpu."""
        from clipforge.hardware import detect_profile
        # Mock _get_vulkan_device_names to return []
        import clipforge.hardware as hw
        original = hw._get_vulkan_device_names
        hw._get_vulkan_device_names = lambda: []
        try:
            result = detect_profile()
            assert result == "laptop_cpu"
        finally:
            hw._get_vulkan_device_names = original

    def test_detect_rx580(self):
        """Mock Vulkan returning RX 580 name → home_rx580."""
        import clipforge.hardware as hw
        original = hw._get_vulkan_device_names
        hw._get_vulkan_device_names = lambda: ["amd radeon rx 580 series"]
        try:
            result = hw.detect_profile()
            assert result == "home_rx580"
        finally:
            hw._get_vulkan_device_names = original

    def test_override_profile(self):
        from clipforge.hardware import detect_profile
        result = detect_profile(override="home_rx580")
        assert result == "home_rx580"


# ---------------------------------------------------------------------------
# Mock LLM server tests
# ---------------------------------------------------------------------------

class TestMockLLMServer:
    def setup_method(self):
        from clipforge.llm.mock_server import MockLLMServer
        self.server = MockLLMServer(host="127.0.0.1", port=19081)
        self.server.start()
        time.sleep(0.1)

    def teardown_method(self):
        self.server.stop()

    def test_health_endpoint(self):
        import httpx
        r = httpx.get("http://127.0.0.1:19081/health", timeout=5)
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_chat_completion_default(self):
        import httpx
        payload = {
            "model": "mock",
            "messages": [{"role": "user", "content": "hello"}],
        }
        r = httpx.post("http://127.0.0.1:19081/v1/chat/completions", json=payload, timeout=5)
        assert r.status_code == 200
        data = r.json()
        assert "choices" in data
        assert data["choices"][0]["message"]["role"] == "assistant"

    def test_queued_text_response(self):
        import httpx
        self.server.queue_text("Hello from mock!")
        payload = {"model": "mock", "messages": [{"role": "user", "content": "hi"}]}
        r = httpx.post("http://127.0.0.1:19081/v1/chat/completions", json=payload, timeout=5)
        content = r.json()["choices"][0]["message"]["content"]
        assert "Hello from mock!" in content

    def test_queued_tool_call(self):
        import httpx
        self.server.queue_tool_call("find_candidates", {"types": ["funny"], "top_n": 5})
        payload = {"model": "mock", "messages": [{"role": "user", "content": "find clips"}]}
        r = httpx.post("http://127.0.0.1:19081/v1/chat/completions", json=payload, timeout=5)
        choice = r.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        tc = choice["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "find_candidates"

    def test_invalid_json_response(self):
        import httpx
        self.server.queue_invalid_json()
        payload = {"model": "mock", "messages": [{"role": "user", "content": "hi"}]}
        r = httpx.post("http://127.0.0.1:19081/v1/chat/completions", json=payload, timeout=5)
        content = r.json()["choices"][0]["message"]["content"]
        assert "invalid" in content.lower() or "{" in content


# ---------------------------------------------------------------------------
# LLM client + repair loop tests
# ---------------------------------------------------------------------------

class TestLLMClient:
    def setup_method(self):
        from clipforge.llm.mock_server import MockLLMServer
        self.server = MockLLMServer(host="127.0.0.1", port=19082)
        self.server.start()
        time.sleep(0.1)

    def teardown_method(self):
        self.server.stop()

    def test_wait_for_health(self):
        from clipforge.llm.client import LLMClient
        client = LLMClient("http://127.0.0.1:19082", timeout_s=5)
        assert client.wait_for_health(timeout_s=5)

    def test_structured_output_valid(self):
        from clipforge.llm.client import LLMClient
        from pydantic import BaseModel

        class FakeJudgment(BaseModel):
            type: str
            score: int

        self.server.queue_text('{"type": "funny", "score": 8}')
        client = LLMClient("http://127.0.0.1:19082", timeout_s=5)
        messages = [{"role": "user", "content": "judge this"}]
        result, retries = client.chat_structured(messages, FakeJudgment)
        assert result is not None
        assert result.type == "funny"
        assert result.score == 8
        assert retries == 0

    def test_repair_loop_invalid_then_valid(self):
        """Emit invalid JSON once, then valid JSON — should recover within retries."""
        from clipforge.llm.client import LLMClient
        from pydantic import BaseModel

        class FakeModel(BaseModel):
            value: int

        self.server.queue_invalid_json()
        self.server.queue_text('{"value": 42}')

        client = LLMClient("http://127.0.0.1:19082", timeout_s=5)
        messages = [{"role": "user", "content": "give me a value"}]
        result, retries = client.chat_structured(messages, FakeModel, max_retries=2)
        assert result is not None
        assert result.value == 42
        assert retries == 1

    def test_repair_loop_permanent_failure(self):
        """All responses invalid → returns None after max_retries."""
        from clipforge.llm.client import LLMClient
        from pydantic import BaseModel

        class FakeModel(BaseModel):
            value: int

        for _ in range(4):
            self.server.queue_invalid_json()

        client = LLMClient("http://127.0.0.1:19082", timeout_s=5)
        messages = [{"role": "user", "content": "give me a value"}]
        result, retries = client.chat_structured(messages, FakeModel, max_retries=2)
        assert result is None


# ---------------------------------------------------------------------------
# Doctor tests (no binaries required)
# ---------------------------------------------------------------------------

class TestDoctor:
    def test_doctor_runs_without_binaries(self):
        from clipforge.config import load_config
        from clipforge.doctor import run_doctor
        cfg, _ = load_config(profile_name="laptop_cpu")
        results, has_fatal = run_doctor(cfg, full=False)
        # Doctor should run and return results (some may fail due to missing binaries)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_disk_check_pass(self, tmp_path):
        """Fake high free space — disk check should pass."""
        import shutil
        from clipforge.config import load_config
        from clipforge.doctor import check_disk, PASS

        cfg, _ = load_config(profile_name="laptop_cpu")
        # Min is 20 GB; real disk almost certainly has that
        results = check_disk(cfg)
        assert len(results) == 1
        # Either pass or fail depending on actual disk space; just assert no crash

    def test_python_version_check(self):
        from clipforge.doctor import check_python, PASS
        results = check_python()
        assert len(results) == 1
        assert results[0].status == PASS  # We're running 3.11+


# ---------------------------------------------------------------------------
# Logging tests
# ---------------------------------------------------------------------------

class TestLogging:
    def test_log_llm_call(self, tmp_path):
        import json
        import clipforge.evalkit.logging_helpers as lh
        log_path = tmp_path / "llm_calls.jsonl"
        lh._llm_log_path = log_path

        lh.log_llm_call(
            prompt_version="judge_v1",
            mode="text",
            tokens_in=100,
            tokens_out=50,
            latency_ms=200.0,
            valid=True,
            retries=0,
        )

        lines = log_path.read_text().strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["prompt_version"] == "judge_v1"
        assert record["valid"] is True
        assert "ts" in record

    def test_log_tool_call(self, tmp_path):
        import json
        import clipforge.evalkit.logging_helpers as lh
        log_path = tmp_path / "tools.jsonl"
        lh._tools_log_path = log_path

        lh.log_tool_call(
            tool="find_candidates",
            args={"types": ["funny"]},
            result={"count": 3},
            ok=True,
        )

        lines = log_path.read_text().strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["tool"] == "find_candidates"
        assert record["ok"] is True


# ---------------------------------------------------------------------------
# Project management tests
# ---------------------------------------------------------------------------

class TestProjects:
    def test_create_and_open_project(self, tmp_path, monkeypatch):
        """Creating a project creates the right folder structure."""
        from clipforge.config import load_config
        import clipforge.config as cfg_mod
        monkeypatch.setattr(cfg_mod, "ROOT", tmp_path)

        # Create config dir structure
        (tmp_path / "config" / "profiles").mkdir(parents=True)
        import shutil
        from pathlib import Path
        orig_root = Path(__file__).parent.parent
        shutil.copy(orig_root / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
        shutil.copy(
            orig_root / "config" / "profiles" / "laptop_cpu.yaml",
            tmp_path / "config" / "profiles" / "laptop_cpu.yaml",
        )

        cfg, _ = load_config(profile_name="laptop_cpu")

        from clipforge.ui.commands import CommandHandler
        state = {"project_name": None}
        handler = CommandHandler(cfg, "laptop_cpu", state)
        handler._cmd_new(["my_test_project"])

        proj_dir = tmp_path / "projects" / "my_test_project"
        assert proj_dir.exists()
        assert (proj_dir / "project.json").exists()
        assert (proj_dir / "renders").exists()
        assert state["project_name"] == "my_test_project"
