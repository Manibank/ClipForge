"""
llama-server process manager: start, stop, health-check, mode switching.
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("llm.server")


def _find_free_port(start: int) -> int:
    """Find a free TCP port starting from start."""
    for port in range(start, start + 100):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free port found in range")


class LlamaServerManager:
    """Manages the llama-server subprocess."""

    def __init__(self, cfg: ClipForgeConfig, profile_name: str = "laptop_cpu") -> None:
        self.cfg = cfg
        self.profile_name = profile_name
        self._proc: Optional[subprocess.Popen] = None
        self._port: int = cfg.llm.port
        self._mode: str = "none"  # none | text | vision
        self._mock: bool = False

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg.llm.host}:{self._port}"

    @property
    def mode(self) -> str:
        return self._mode

    def _llama_binary(self) -> Optional[Path]:
        from clipforge.config import find_tool_bin
        return find_tool_bin(
            self.cfg,
            tools_subdir="llama.cpp",
            bin_subdir="llama",
            names=["llama-server.exe", "llama-server", "server.exe", "server"],
            allow_system_path=False,
        )

    def _manifest_item_path(self, item_id: str) -> Optional[Path]:
        import json
        models_dir = resolve(self.cfg.paths.models)
        json_manifest = models_dir / "manifest.json"
        if json_manifest.exists():
            try:
                data = json.loads(json_manifest.read_text(encoding="utf-8"))
                for item in data.get("items", []):
                    if item.get("id") == item_id and item.get("dest"):
                        return resolve(item["dest"])
            except Exception:
                pass
        import yaml
        yaml_manifest = models_dir / "manifest.yaml"
        if yaml_manifest.exists():
            with open(yaml_manifest, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            path_str = data.get("models", {}).get(item_id, {}).get("path")
            if path_str:
                return models_dir / path_str
        return None

    def _model_path(self) -> Optional[Path]:
        return self._manifest_item_path("qwen_text")

    def _mmproj_path(self) -> Optional[Path]:
        return self._manifest_item_path("qwen_mmproj")

    def _build_cmd(self, mode: str) -> List[str]:
        binary = self._llama_binary()
        if not binary:
            raise RuntimeError("llama-server binary not found")

        model = self._model_path()
        if not model or not model.exists():
            raise RuntimeError(f"LLM model not found at {model}")

        llm = self.cfg.llm
        cmd = [
            str(binary),
            "--model", str(model),
            "--host", llm.host,
            "--port", str(self._port),
            "--ctx-size", str(llm.ctx),
            "--n-gpu-layers", str(llm.ngl),
            "--parallel", str(llm.parallel_slots),
            "-ctk", llm.kv_cache_type_k,
            "-ctv", llm.kv_cache_type_v,
            "--jinja",
            "--log-disable",
        ]
        if llm.flash_attn:
            cmd += ["--flash-attn", "on"]
        if mode == "vision":
            mmproj = self._mmproj_path()
            if mmproj and mmproj.exists():
                cmd += ["--mmproj", str(mmproj)]
        return cmd

    def start(self, mode: str = "text") -> bool:
        """Start llama-server. Returns True if healthy."""
        if self._proc and self._proc.poll() is None:
            if self._mode == mode:
                return True
            self.stop()

        # Pick port
        try:
            self._port = _find_free_port(self.cfg.llm.port)
        except RuntimeError:
            self._port = self.cfg.llm.port

        try:
            cmd = self._build_cmd(mode)
        except RuntimeError as e:
            log.warning("Cannot start llama-server: %s", e)
            return False

        log.info("Starting llama-server (%s mode) on port %d", mode, self._port)
        log.debug("Command: %s", " ".join(cmd))

        # Start process (suppress output unless debug)
        binary = self._llama_binary()
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(binary.parent) if binary else None,
        )
        self._mode = mode

        # Wait for health
        from clipforge.llm.client import LLMClient
        client = LLMClient(self.base_url, timeout_s=5)
        healthy = client.wait_for_health(timeout_s=self.cfg.llm.health_timeout_s)

        if not healthy:
            log.error("llama-server did not become healthy in time")
            self.stop()
            return False

        log.info("llama-server healthy (port %d, mode %s)", self._port, mode)
        return True

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        self._mode = "none"

    def switch_mode(self, mode: str) -> bool:
        """Stop and restart in a different mode."""
        self.stop()
        return self.start(mode)

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def set_mock(self, port: int) -> None:
        """Point this manager at a mock server (no subprocess)."""
        self._port = port
        self._mode = "text"
        self._mock = True

    def stop_mock(self) -> None:
        self._mock = False
        self._mode = "none"
