"""
Doctor: environment checks and smoke tests.
- Fast doctor (run_doctor(cfg, full=False)): startup checks (binaries, models, disk, ffmpeg encoders).
- Quick self-test (run_quick_self_test(cfg)): imports, FFmpeg 1s encode, GPU/Vulkan, Qwen3.5 text,
  Qwen3.5 vision on assets/test_frame.png, strict-JSON tool call round trip, VRAM fit, projects/ writable.
- Full doctor (run_doctor(cfg, full=True)): also verifies manifest SHA256 hashes and Whisper 10s smoke test.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from rich.console import Console
from rich.table import Table

from clipforge.config import ClipForgeConfig, ROOT, find_tool_bin, resolve


console = Console()

PASS = "[green]PASS[/green]"
FAIL = "[red]FAIL[/red]"
WARN = "[yellow]WARN[/yellow]"
SKIP = "[dim]SKIP[/dim]"


@dataclass
class CheckResult:
    name: str
    status: str          # PASS | FAIL | WARN | SKIP
    detail: str = ""
    fix: str = ""
    elapsed_ms: Optional[float] = None
    fatal: bool = False


def _run(cmd: List[str], timeout: int = 30, cwd: Optional[Path] = None) -> Tuple[int, str, str]:
    """Run a subprocess, return (returncode, stdout, stderr)."""
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd) if cwd else None,
        )
        return r.returncode, r.stdout, r.stderr
    except FileNotFoundError:
        return -1, "", f"Not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return -2, "", "Timeout"
    except Exception as e:
        return -3, "", str(e)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_ffmpeg(cfg: ClipForgeConfig) -> List[CheckResult]:
    results = []
    ffmpeg_bin = find_tool_bin(cfg, "ffmpeg", "ffmpeg", ["ffmpeg.exe", "ffmpeg"], allow_system_path=False)
    ffprobe_bin = find_tool_bin(cfg, "ffmpeg", "ffmpeg", ["ffprobe.exe", "ffprobe"], allow_system_path=False)

    t0 = time.monotonic()
    if ffmpeg_bin and ffmpeg_bin.exists():
        rc, out, err = _run([str(ffmpeg_bin), "-version"])
        ok = rc == 0
        elapsed = (time.monotonic() - t0) * 1000
        results.append(CheckResult(
            name="ffmpeg binary",
            status=PASS if ok else FAIL,
            detail=out.splitlines()[0] if ok and out.splitlines() else err[:80],
            fix="" if ok else "Run ClipForge.bat or `python -m clipforge repair` to install ffmpeg",
            elapsed_ms=elapsed,
            fatal=not ok,
        ))
    else:
        results.append(CheckResult(
            name="ffmpeg binary",
            status=FAIL,
            detail="Not found in tools/ffmpeg or bin/ffmpeg",
            fix="Run ClipForge.bat or `python -m clipforge repair` to download ffmpeg",
            fatal=True,
        ))
        return results

    if ffprobe_bin and ffprobe_bin.exists():
        rc, out, err = _run([str(ffprobe_bin), "-version"])
        results.append(CheckResult(
            name="ffprobe binary",
            status=PASS if rc == 0 else FAIL,
            detail=out.splitlines()[0] if rc == 0 and out.splitlines() else err[:80],
            fix="" if rc == 0 else "Run `python -m clipforge repair` to re-download ffmpeg",
        ))
    else:
        results.append(CheckResult(
            name="ffprobe binary",
            status=FAIL,
            detail="Not found in tools/ffmpeg or bin/ffmpeg",
            fix="Run `python -m clipforge repair` to re-download ffmpeg",
            fatal=True,
        ))

    rc, out, err = _run([str(ffmpeg_bin), "-encoders"])
    combined = out + err
    for encoder, friendly in [("h264_amf", "h264_amf (AMD GPU)"), ("libx264", "libx264 (CPU)")]:
        present = encoder in combined
        results.append(CheckResult(
            name=f"encoder:{encoder}",
            status=PASS if present else (WARN if encoder == "h264_amf" else FAIL),
            detail=f"{friendly} {'available' if present else 'NOT available'}",
            fix="" if present else (
                "h264_amf missing; libx264 fallback active"
                if encoder == "h264_amf"
                else "ffmpeg build missing libx264; run `python -m clipforge repair`"
            ),
            fatal=(not present and encoder == "libx264"),
        ))

    return results


def check_llama(cfg: ClipForgeConfig) -> List[CheckResult]:
    srv = find_tool_bin(
        cfg,
        "llama.cpp",
        "llama",
        ["llama-server.exe", "llama-server", "server.exe", "server"],
        allow_system_path=False,
    )
    if not srv:
        return [CheckResult(
            name="llama-server binary",
            status=FAIL,
            detail="Not found in tools/llama.cpp or bin/llama",
            fix="Run ClipForge.bat or `python -m clipforge repair` to download llama.cpp",
            fatal=False,
        )]
    t0 = time.monotonic()
    rc, out, err = _run([str(srv), "--version"], timeout=10, cwd=srv.parent)
    elapsed = (time.monotonic() - t0) * 1000
    text = (out + err).strip()
    return [CheckResult(
        name="llama-server binary",
        status=PASS if rc == 0 else FAIL,
        detail=text.splitlines()[0][:80] if text else str(srv.name),
        fix="" if rc == 0 else "Run `python -m clipforge repair` to fetch CPU fallback llama.cpp",
        elapsed_ms=elapsed,
    )]


def check_whisper(cfg: ClipForgeConfig) -> List[CheckResult]:
    wbin = find_tool_bin(
        cfg,
        "whisper.cpp",
        "whisper",
        ["whisper-cli.exe", "whisper-cli", "main.exe", "main"],
        allow_system_path=False,
    )
    if not wbin:
        return [CheckResult(
            name="whisper-cli binary",
            status=FAIL,
            detail="Not found in tools/whisper.cpp or bin/whisper",
            fix="Run ClipForge.bat or `python -m clipforge repair` to download whisper.cpp",
            fatal=False,
        )]
    return [CheckResult(
        name="whisper-cli binary",
        status=PASS,
        detail=str(wbin.name),
    )]


def check_models(cfg: ClipForgeConfig, verify_sha: bool = False) -> List[CheckResult]:
    results = []
    models_dir = resolve(cfg.paths.models)
    json_manifest = models_dir / "manifest.json"

    if json_manifest.exists():
        from clipforge.bootstrap import sha256_file
        manifest = json.loads(json_manifest.read_text(encoding="utf-8"))
        for item in manifest.get("items", []):
            if item.get("kind") != "model":
                continue
            dest = resolve(item["dest"])
            if not dest.exists():
                results.append(CheckResult(
                    name=f"model:{item['id']}",
                    status=FAIL,
                    detail=f"Missing: {item['dest']}",
                    fix="Run ClipForge.bat or `python -m clipforge repair`",
                ))
                continue

            size_gb = dest.stat().st_size / 1e9
            expected_size = item.get("size")
            if expected_size and dest.stat().st_size != int(expected_size):
                results.append(CheckResult(
                    name=f"model:{item['id']}",
                    status=FAIL,
                    detail=f"Size mismatch ({dest.stat().st_size} != {expected_size})",
                    fix="Run `python -m clipforge repair` to re-download",
                ))
                continue

            if verify_sha and item.get("sha256"):
                actual_sha = sha256_file(dest)
                if actual_sha != item["sha256"].lower():
                    results.append(CheckResult(
                        name=f"model:{item['id']}",
                        status=FAIL,
                        detail="SHA256 mismatch (corrupt file)",
                        fix="Run `python -m clipforge repair` to re-download",
                    ))
                    continue

            results.append(CheckResult(
                name=f"model:{item['id']}",
                status=PASS,
                detail=f"{dest.name} ({size_gb:.2f} GB)" + (" [sha256 ok]" if verify_sha else ""),
            ))
        return results

    yaml_manifest = models_dir / "manifest.yaml"
    if not yaml_manifest.exists():
        results.append(CheckResult(
            name="models/manifest.json",
            status=FAIL,
            detail="manifest.json and manifest.yaml missing",
            fix="Restore models/manifest.json from git",
        ))
        return results

    import yaml
    with open(yaml_manifest, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f) or {}

    for model_key, model_info in manifest.get("models", {}).items():
        path_str = model_info.get("path")
        if not path_str:
            results.append(CheckResult(
                name=f"model:{model_key}",
                status=SKIP,
                detail="path not set in manifest",
            ))
            continue
        model_path = models_dir / path_str
        if model_path.exists():
            size_gb = model_path.stat().st_size / 1e9
            results.append(CheckResult(
                name=f"model:{model_key}",
                status=PASS,
                detail=f"{model_path.name} ({size_gb:.2f} GB)",
            ))
        else:
            results.append(CheckResult(
                name=f"model:{model_key}",
                status=FAIL,
                detail=f"Not found: {model_path}",
                fix="Run `python -m clipforge repair`",
            ))
    return results


def check_disk(cfg: ClipForgeConfig) -> List[CheckResult]:
    root_drive = str(ROOT)[:3]
    usage = shutil.disk_usage(root_drive)
    free_gb = usage.free / 1e9
    min_gb = cfg.disk.min_free_gb
    ok = free_gb >= min_gb
    return [CheckResult(
        name="free disk space",
        status=PASS if ok else WARN,
        detail=f"{free_gb:.1f} GB free (recommended {min_gb} GB)",
        fix="" if ok else f"Free up disk space on {root_drive} (>= {min_gb} GB recommended)",
        fatal=False,
    )]


def check_python() -> List[CheckResult]:
    import sys
    major, minor = sys.version_info[:2]
    ok = (3, 10) <= (major, minor) <= (3, 12)
    return [CheckResult(
        name="Python version",
        status=PASS if ok else WARN,
        detail=f"Python {major}.{minor}.{sys.version_info[2]}",
        fix="" if ok else "Install Python 3.10-3.12 or run ClipForge.bat",
        fatal=False,
    )]


def check_imports() -> List[CheckResult]:
    results = []
    required = [
        ("rich", "rich"),
        ("prompt_toolkit", "prompt_toolkit"),
        ("pydantic", "pydantic"),
        ("yaml", "pyyaml"),
        ("httpx", "httpx"),
        ("numpy", "numpy"),
        ("cv2", "opencv-python"),
        ("PIL", "pillow"),
        ("psutil", "psutil"),
    ]
    optional = [
        ("yt_dlp", "yt-dlp"),
        ("mediapipe", "mediapipe"),
        ("scipy", "scipy"),
        ("pypdf", "pypdf"),
        ("docx", "python-docx"),
    ]
    for module, pkg in required:
        try:
            __import__(module)
            results.append(CheckResult(name=f"import:{module}", status=PASS))
        except ImportError:
            results.append(CheckResult(
                name=f"import:{module}",
                status=FAIL,
                detail=f"Missing package {pkg}",
                fix="Run ClipForge.bat to sync .venv from requirements.lock",
                fatal=True,
            ))
    for module, pkg in optional:
        try:
            __import__(module)
            results.append(CheckResult(name=f"import:{module}", status=PASS))
        except ImportError:
            results.append(CheckResult(
                name=f"import:{module}",
                status=WARN,
                detail=f"Optional; {pkg} not installed",
                fix="Run ClipForge.bat to sync .venv from requirements.lock",
            ))
    return results


def check_deno() -> CheckResult:
    """Check if Deno JS runtime is installed (needed by yt-dlp for YouTube JS challenges)."""
    code, out, _ = _run(["deno", "--version"], timeout=5)
    if code == 0:
        first_line = out.splitlines()[0] if out else "available"
        return CheckResult("deno JS runtime", PASS, first_line, fatal=False)
    return CheckResult(
        "deno JS runtime",
        WARN,
        "Not found (needed for YouTube JS challenges)",
        "Install: winget install DenoLand.Deno",
        fatal=False,
    )


def check_projects_writable(cfg: ClipForgeConfig) -> CheckResult:
    proj_dir = resolve(cfg.paths.projects)
    proj_dir.mkdir(parents=True, exist_ok=True)
    probe = proj_dir / ".write_test"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return CheckResult(name="projects/ writable", status=PASS, detail=str(proj_dir))
    except Exception as e:
        return CheckResult(
            name="projects/ writable",
            status=FAIL,
            detail=str(e),
            fix=f"Ensure write permission on {proj_dir}",
            fatal=True,
        )


def check_gpu_and_vram(cfg: ClipForgeConfig, profile_name: str) -> List[CheckResult]:
    import psutil
    from clipforge.hardware import _get_vulkan_device_names

    devices = _get_vulkan_device_names()
    dev_str = ", ".join(devices[:2]) if devices else "none detected"
    results = [
        CheckResult(
            name="GPU/Vulkan detection",
            status=PASS,
            detail=f"profile={profile_name}, devices=[{dev_str}]",
        )
    ]

    # VRAM / RAM fit check
    models_dir = resolve(cfg.paths.models)
    qwen_bytes = 0
    mmproj_bytes = 0
    json_manifest = models_dir / "manifest.json"
    if json_manifest.exists():
        manifest = json.loads(json_manifest.read_text(encoding="utf-8"))
        for it in manifest.get("items", []):
            if it.get("id") == "qwen_text":
                qwen_bytes = int(it.get("size") or 0)
            elif it.get("id") == "qwen_mmproj":
                mmproj_bytes = int(it.get("size") or 0)

    kv_est_gb = 0.65 if cfg.llm.ctx >= 8192 else 0.35
    total_model_gb = (qwen_bytes + mmproj_bytes) / (1024**3) + kv_est_gb
    sys_ram_gb = psutil.virtual_memory().total / (1024**3)

    if profile_name == "home_rx580":
        vram_gb = 8.0
        fits = total_model_gb < vram_gb
        results.append(CheckResult(
            name="VRAM fit check",
            status=PASS if fits else WARN,
            detail=f"Qwen3.5-4B + mmproj + KV (~{total_model_gb:.2f} GiB) vs {vram_gb:.1f} GiB VRAM",
            fix="" if fits else "Reduce llm.ctx to 4096 in config/profiles/home_rx580.yaml",
        ))
    else:
        fits = total_model_gb < (sys_ram_gb * 0.75)
        results.append(CheckResult(
            name="RAM fit check",
            status=PASS if fits else WARN,
            detail=f"Model footprint (~{total_model_gb:.2f} GiB) vs {sys_ram_gb:.1f} GiB RAM",
            fix="" if fits else "Close background apps or reduce llm.ctx",
        ))
    return results


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

def smoke_ffmpeg_encode(cfg: ClipForgeConfig) -> List[CheckResult]:
    """Encode a 1s test pattern with h264_amf (if present) and libx264."""
    results = []
    ffmpeg_bin = find_tool_bin(cfg, "ffmpeg", "ffmpeg", ["ffmpeg.exe", "ffmpeg"], allow_system_path=False)
    if not ffmpeg_bin or not ffmpeg_bin.exists():
        return [CheckResult(
            name="smoke:ffmpeg_encode",
            status=FAIL,
            detail="ffmpeg not found",
            fix="Run ClipForge.bat or `python -m clipforge repair`",
        )]

    tmp = resolve(cfg.disk.temp_dir)
    tmp.mkdir(parents=True, exist_ok=True)

    for encoder, extra in [
        ("libx264", ["-preset", "ultrafast", "-crf", "30"]),
        ("h264_amf", ["-usage", "transcoding", "-quality", "speed"]),
    ]:
        out = tmp / f"smoke_{encoder}.mp4"
        cmd = [
            str(ffmpeg_bin), "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-vcodec", encoder, *extra,
            "-acodec", "aac", "-t", "1",
            str(out),
        ]
        t0 = time.monotonic()
        rc, _, err = _run(cmd, timeout=30)
        elapsed = (time.monotonic() - t0) * 1000
        ok = rc == 0 and out.exists() and out.stat().st_size > 1000

        results.append(CheckResult(
            name=f"smoke:encode_{encoder}",
            status=PASS if ok else (WARN if encoder == "h264_amf" else FAIL),
            detail=f"{elapsed:.0f} ms" if ok else (err[-120:] or "encode failed"),
            fix="" if ok else (
                "h264_amf unavailable; libx264 fallback active"
                if encoder == "h264_amf" else
                "FFmpeg encode failed; run `python -m clipforge repair`"
            ),
            elapsed_ms=elapsed,
        ))

        if out.exists():
            out.unlink(missing_ok=True)

    return results


def smoke_whisper(cfg: ClipForgeConfig) -> List[CheckResult]:
    """Run whisper-cli on a 10s synthetic WAV if binary and model exist."""
    from clipforge.pipeline.transcribe import _find_whisper_bin, _find_whisper_model

    wbin = _find_whisper_bin(cfg)
    wmodel = _find_whisper_model(cfg)
    if not wbin or not wmodel:
        return [CheckResult(
            name="smoke:whisper",
            status=FAIL,
            detail="whisper-cli or whisper model missing",
            fix="Run ClipForge.bat or `python -m clipforge repair`",
        )]

    tmp = resolve(cfg.disk.temp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    wav_path = tmp / "smoke_whisper.wav"
    out_prefix = tmp / "smoke_whisper_out"

    try:
        rate = 16000
        t = np.linspace(0, 10.0, rate * 10, endpoint=False, dtype=np.float32)
        audio = (0.1 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(audio.tobytes())

        t0 = time.monotonic()
        rc, _, err = _run(
            [str(wbin), "-m", str(wmodel), "-f", str(wav_path), "-oj", "-of", str(out_prefix)],
            timeout=60,
            cwd=wbin.parent,
        )
        elapsed = (time.monotonic() - t0) * 1000
        ok = rc == 0
        return [CheckResult(
            name="smoke:whisper",
            status=PASS if ok else FAIL,
            detail=f"10s wav in {elapsed:.0f} ms" if ok else err[-120:],
            fix="" if ok else "Run `python -m clipforge repair`",
            elapsed_ms=elapsed,
        )]
    finally:
        wav_path.unlink(missing_ok=True)
        Path(f"{out_prefix}.json").unlink(missing_ok=True)


def smoke_qwen_text_vision_and_tools(cfg: ClipForgeConfig, profile_name: str) -> List[CheckResult]:
    """
    Start llama-server in vision mode (which serves both text + vision + tools),
    verify:
      1. Qwen3.5 text prompt
      2. Qwen3.5 vision call on assets/test_frame.png
      3. Strict-JSON tool call round trip
    """
    from clipforge.llm.client import LLMClient
    from clipforge.llm.server import LlamaServerManager

    mgr = LlamaServerManager(cfg, profile_name)
    binary = mgr._llama_binary()
    model = mgr._model_path()
    mmproj = mgr._mmproj_path()

    if not binary or not model or not model.exists():
        return [CheckResult(
            name="smoke:qwen_text",
            status=FAIL,
            detail="llama-server or Qwen3.5-4B model missing",
            fix="Run ClipForge.bat or `python -m clipforge repair`",
        )]

    mode = "vision" if (mmproj and mmproj.exists()) else "text"
    results: List[CheckResult] = []
    t0 = time.monotonic()
    started = mgr.start(mode=mode)
    load_ms = (time.monotonic() - t0) * 1000

    if not started:
        return [CheckResult(
            name="smoke:qwen_load",
            status=FAIL,
            detail="llama-server failed to start or become healthy",
            fix="Run `python -m clipforge repair` or try `--profile laptop_cpu`",
        )]

    try:
        client = LLMClient(mgr.base_url, timeout_s=120)

        # 1. Text prompt
        t1 = time.monotonic()
        try:
            resp = client.chat(
                [{"role": "user", "content": "Reply with the single word OK."}],
                temperature=0.0,
                max_tokens=32,
                thinking=False,
            )
            txt = (resp["choices"][0]["message"].get("content") or "").strip()
            results.append(CheckResult(
                name="smoke:qwen_text",
                status=PASS if txt else FAIL,
                detail=f"load={load_ms:.0f}ms, reply='{txt[:40]}'",
                elapsed_ms=(time.monotonic() - t1) * 1000,
            ))
        except Exception as e:
            results.append(CheckResult(
                name="smoke:qwen_text",
                status=FAIL,
                detail=str(e)[:120],
                fix="Check logs/app.log or try `--profile laptop_cpu`",
            ))

        # 2. Vision call with mmproj
        test_img = resolve(cfg.paths.assets) / "test_frame.png"
        if mode != "vision":
            results.append(CheckResult(
                name="smoke:qwen_vision",
                status=FAIL,
                detail="mmproj GGUF missing",
                fix="Run `python -m clipforge repair` to download mmproj",
            ))
        elif not test_img.exists():
            results.append(CheckResult(
                name="smoke:qwen_vision",
                status=FAIL,
                detail="assets/test_frame.png missing",
                fix="Restore assets/test_frame.png from git",
            ))
        else:
            t2 = time.monotonic()
            try:
                b64 = base64.b64encode(test_img.read_bytes()).decode("ascii")
                resp = client.chat(
                    [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Briefly name one shape you see."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }],
                    temperature=0.0,
                    max_tokens=48,
                    thinking=False,
                )
                vtxt = (resp["choices"][0]["message"].get("content") or "").strip()
                results.append(CheckResult(
                    name="smoke:qwen_vision",
                    status=PASS if vtxt else FAIL,
                    detail=f"vision='{vtxt[:50]}'",
                    elapsed_ms=(time.monotonic() - t2) * 1000,
                ))
            except Exception as e:
                results.append(CheckResult(
                    name="smoke:qwen_vision",
                    status=FAIL,
                    detail=str(e)[:120],
                    fix="Ensure mmproj matches Qwen3.5-4B; run `python -m clipforge repair`",
                ))

        # 3. Strict-JSON tool call round trip
        t3 = time.monotonic()
        try:
            tools = [{
                "type": "function",
                "function": {
                    "name": "set_clip_range",
                    "description": "Set clip start and end seconds",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "clip_id": {"type": "string"},
                            "start": {"type": "number"},
                            "end": {"type": "number"},
                        },
                        "required": ["clip_id", "start", "end"],
                    },
                },
            }]
            resp = client.chat(
                [{"role": "user", "content": "Call set_clip_range for clip_id k001 with start 5 and end 25."}],
                temperature=0.0,
                tools=tools,
                max_tokens=128,
                thinking=False,
            )
            msg = resp["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            ok_tc = False
            detail_tc = "no tool_calls returned"
            if tcs:
                fn = tcs[0]["function"]
                args = json.loads(fn["arguments"])
                ok_tc = fn["name"] == "set_clip_range" and "clip_id" in args
                detail_tc = f"{fn['name']}({args})"
            results.append(CheckResult(
                name="smoke:json_tool_call",
                status=PASS if ok_tc else FAIL,
                detail=detail_tc[:70],
                fix="" if ok_tc else "Ensure --jinja is passed to llama-server",
                elapsed_ms=(time.monotonic() - t3) * 1000,
            ))
        except Exception as e:
            results.append(CheckResult(
                name="smoke:json_tool_call",
                status=FAIL,
                detail=str(e)[:120],
                fix="Ensure llama-server supports --jinja tool calling",
            ))
    finally:
        mgr.stop()

    return results


def smoke_llm(cfg: ClipForgeConfig) -> List[CheckResult]:
    """Check if an already-running llama-server is reachable."""
    import httpx
    url = f"http://{cfg.llm.host}:{cfg.llm.port}/health"
    try:
        t0 = time.monotonic()
        r = httpx.get(url, timeout=5)
        elapsed = (time.monotonic() - t0) * 1000
        ok = r.status_code == 200
        return [CheckResult(
            name="smoke:llm_health",
            status=PASS if ok else FAIL,
            detail=f"HTTP {r.status_code} in {elapsed:.0f} ms",
            elapsed_ms=elapsed,
        )]
    except Exception as e:
        return [CheckResult(
            name="smoke:llm_health",
            status=SKIP,
            detail=f"LLM server not running: {e}",
        )]


# ---------------------------------------------------------------------------
# Main doctor runners
# ---------------------------------------------------------------------------

def run_quick_self_test(cfg: ClipForgeConfig, profile_name: str = "laptop_cpu") -> Tuple[List[CheckResult], bool]:
    """Quick self-test required by Step C #6."""
    results: List[CheckResult] = []
    results += check_imports()
    results += check_ffmpeg(cfg)
    results += smoke_ffmpeg_encode(cfg)
    results += check_gpu_and_vram(cfg, profile_name)
    results.append(check_projects_writable(cfg))
    results += smoke_qwen_text_vision_and_tools(cfg, profile_name)

    has_fail = any(r.status == FAIL for r in results)
    return results, has_fail


def run_doctor(
    cfg: ClipForgeConfig,
    full: bool = False,
    profile_name: str = "laptop_cpu",
) -> Tuple[List[CheckResult], bool]:
    """Run checks. full=False is fast startup check; full=True runs hash + full smoke suite."""
    results: List[CheckResult] = []

    results += check_python()
    results += check_imports()
    results += check_disk(cfg)
    results += check_ffmpeg(cfg)
    results += check_llama(cfg)
    results += check_whisper(cfg)
    results += check_models(cfg, verify_sha=full)
    results.append(check_deno())
    results.append(check_projects_writable(cfg))

    if full:
        results += check_gpu_and_vram(cfg, profile_name)
        results += smoke_ffmpeg_encode(cfg)
        results += smoke_whisper(cfg)
        results += smoke_qwen_text_vision_and_tools(cfg, profile_name)

    has_fatal = any((r.fatal or full) and r.status == FAIL for r in results)
    return results, has_fatal


def print_doctor_table(results: List[CheckResult]) -> None:
    table = Table(title="ClipForge Doctor", show_header=True, header_style="bold cyan")
    table.add_column("Check", style="dim", min_width=28)
    table.add_column("Status", justify="center", min_width=6)
    table.add_column("Detail")
    table.add_column("Fix / Note", style="italic dim")

    for r in results:
        timing = f" ({r.elapsed_ms:.0f}ms)" if r.elapsed_ms is not None else ""
        table.add_row(r.name, r.status, r.detail + timing, r.fix)

    console.print(table)
