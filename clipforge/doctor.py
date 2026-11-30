"""
Doctor: environment checks and optional smoke tests.
Fast doctor (--fast): checks binary/model existence, free disk, ffmpeg encoders.
Full doctor (--full): also runs real smoke tests when binaries/models exist.
"""
from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from rich.console import Console
from rich.table import Table

from clipforge.config import ClipForgeConfig, ROOT, resolve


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


def _run(cmd: List[str], timeout: int = 30) -> Tuple[int, str, str]:
    """Run a subprocess, return (returncode, stdout, stderr)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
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
    ffmpeg_dir = resolve(cfg.paths.bin) / "ffmpeg"
    ffmpeg_bin = ffmpeg_dir / "ffmpeg.exe"
    ffprobe_bin = ffmpeg_dir / "ffprobe.exe"

    # Check ffmpeg binary
    t0 = time.monotonic()
    if ffmpeg_bin.exists():
        rc, out, err = _run([str(ffmpeg_bin), "-version"])
        ok = rc == 0
        elapsed = (time.monotonic() - t0) * 1000
        results.append(CheckResult(
            name="ffmpeg binary",
            status=PASS if ok else FAIL,
            detail=out.splitlines()[0] if ok else err[:80],
            fix="" if ok else f"Run setup.bat to download ffmpeg to {ffmpeg_dir}",
            elapsed_ms=elapsed,
            fatal=not ok,
        ))
    else:
        results.append(CheckResult(
            name="ffmpeg binary",
            status=FAIL,
            detail=f"Not found at {ffmpeg_bin}",
            fix="Run setup.bat to download ffmpeg",
            fatal=True,
        ))
        return results  # Can't check encoders without ffmpeg

    # Check ffprobe
    if ffprobe_bin.exists():
        rc, out, err = _run([str(ffprobe_bin), "-version"])
        results.append(CheckResult(
            name="ffprobe binary",
            status=PASS if rc == 0 else FAIL,
            detail=out.splitlines()[0] if rc == 0 else err[:80],
            fix="Re-download ffmpeg (ffprobe included)",
        ))
    else:
        results.append(CheckResult(
            name="ffprobe binary",
            status=FAIL,
            detail=f"Not found at {ffprobe_bin}",
            fix="Re-download ffmpeg (ffprobe included)",
            fatal=True,
        ))

    # Check encoders
    rc, out, err = _run([str(ffmpeg_bin), "-encoders"])
    combined = out + err
    for encoder, friendly in [("h264_amf", "h264_amf (AMD GPU)"), ("libx264", "libx264 (CPU)")]:
        present = encoder in combined
        results.append(CheckResult(
            name=f"encoder:{encoder}",
            status=PASS if present else (WARN if encoder == "h264_amf" else FAIL),
            detail=f"{friendly} {'available' if present else 'NOT available'}",
            fix="" if present else (
                "Install AMD AMF runtime or use libx264 (set ffmpeg.encoder: libx264 in config)"
                if encoder == "h264_amf"
                else "ffmpeg build missing libx264; download from setup.bat"
            ),
            fatal=(not present and encoder == "libx264"),
        ))

    return results


def check_llama(cfg: ClipForgeConfig) -> List[CheckResult]:
    llama_dir = resolve(cfg.paths.bin) / "llama"
    # Look for llama-server or llama-server.exe
    candidates = list(llama_dir.glob("llama-server*"))
    if not candidates:
        return [CheckResult(
            name="llama-server binary",
            status=FAIL,
            detail=f"Not found in {llama_dir}",
            fix="Run setup.bat to download llama-server",
            fatal=False,  # Not fatal if --no-llm
        )]
    srv = candidates[0]
    t0 = time.monotonic()
    rc, out, err = _run([str(srv), "--version"], timeout=10)
    elapsed = (time.monotonic() - t0) * 1000
    return [CheckResult(
        name="llama-server binary",
        status=PASS if rc == 0 else WARN,
        detail=(out + err).splitlines()[0][:80] if (out + err).strip() else str(srv.name),
        elapsed_ms=elapsed,
    )]


def check_whisper(cfg: ClipForgeConfig) -> List[CheckResult]:
    whisper_dir = resolve(cfg.paths.bin) / "whisper"
    candidates = list(whisper_dir.glob("whisper-cli*")) + list(whisper_dir.glob("main*"))
    if not candidates:
        return [CheckResult(
            name="whisper-cli binary",
            status=FAIL,
            detail=f"Not found in {whisper_dir}",
            fix="Run setup.bat to download whisper.cpp",
            fatal=False,
        )]
    return [CheckResult(
        name="whisper-cli binary",
        status=PASS,
        detail=str(candidates[0].name),
    )]


def check_models(cfg: ClipForgeConfig) -> List[CheckResult]:
    results = []
    models_dir = resolve(cfg.paths.models)
    manifest_path = models_dir / "manifest.yaml"

    if not manifest_path.exists():
        results.append(CheckResult(
            name="models/manifest.yaml",
            status=FAIL,
            detail="manifest.yaml missing",
            fix="Run setup.bat to create the manifest",
        ))
        return results

    import yaml
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f) or {}

    for model_key, model_info in manifest.get("models", {}).items():
        path_str = model_info.get("path")
        if not path_str:
            results.append(CheckResult(
                name=f"model:{model_key}",
                status=SKIP,
                detail="path not set in manifest (run setup to configure)",
            ))
            continue
        model_path = models_dir / path_str
        if model_path.exists():
            size_gb = model_path.stat().st_size / 1e9
            results.append(CheckResult(
                name=f"model:{model_key}",
                status=PASS,
                detail=f"{model_path.name} ({size_gb:.1f} GB)",
            ))
        else:
            results.append(CheckResult(
                name=f"model:{model_key}",
                status=FAIL,
                detail=f"Not found: {model_path}",
                fix=f"Run setup.bat to download {model_key}",
            ))
    return results


def check_disk(cfg: ClipForgeConfig) -> List[CheckResult]:
    import shutil as _shutil
    root_drive = str(ROOT)[:3]
    usage = _shutil.disk_usage(root_drive)
    free_gb = usage.free / 1e9
    min_gb = cfg.disk.min_free_gb
    ok = free_gb >= min_gb
    return [CheckResult(
        name="free disk space",
        status=PASS if ok else FAIL,
        detail=f"{free_gb:.1f} GB free (need {min_gb} GB)",
        fix=f"Free up disk space; {root_drive} has only {free_gb:.1f} GB free",
        fatal=not ok,
    )]


def check_python() -> List[CheckResult]:
    import sys
    major, minor = sys.version_info[:2]
    ok = (major, minor) >= (3, 11)
    return [CheckResult(
        name="Python version",
        status=PASS if ok else FAIL,
        detail=f"Python {major}.{minor}.{sys.version_info[2]}",
        fix="Install Python 3.11+",
        fatal=not ok,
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
                detail=f"pip install {pkg}",
                fix=f"pip install {pkg}",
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
                detail=f"Optional; pip install {pkg} for full functionality",
            ))
    return results


# ---------------------------------------------------------------------------
# Smoke tests (full doctor only)
# ---------------------------------------------------------------------------

def smoke_ffmpeg_encode(cfg: ClipForgeConfig) -> List[CheckResult]:
    """Encode a test pattern with libx264 and optionally h264_amf."""
    results = []
    ffmpeg_bin = resolve(cfg.paths.bin) / "ffmpeg" / "ffmpeg.exe"
    if not ffmpeg_bin.exists():
        return [CheckResult(name="smoke:ffmpeg_encode", status=SKIP, detail="ffmpeg not found")]

    tmp = resolve(cfg.disk.temp_dir)
    tmp.mkdir(parents=True, exist_ok=True)

    for encoder, extra in [
        ("libx264", ["-preset", "ultrafast", "-crf", "30"]),
        ("h264_amf", ["-usage", "transcoding", "-quality", "speed"]),
    ]:
        out = tmp / f"smoke_{encoder}.mp4"
        cmd = [
            str(ffmpeg_bin), "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-vcodec", encoder, *extra,
            "-acodec", "aac", "-t", "2",
            str(out)
        ]
        t0 = time.monotonic()
        rc, out_text, err = _run(cmd, timeout=30)
        elapsed = (time.monotonic() - t0) * 1000
        ok = rc == 0 and out.exists() and out.stat().st_size > 1000

        results.append(CheckResult(
            name=f"smoke:encode_{encoder}",
            status=PASS if ok else (WARN if encoder == "h264_amf" else FAIL),
            detail=f"{elapsed:.0f} ms" if ok else err[-120:],
            fix="" if ok else (
                "h264_amf not available; libx264 will be used (set ffmpeg.encoder: libx264)"
                if encoder == "h264_amf" else
                "ffmpeg encode failed — check ffmpeg binary"
            ),
            elapsed_ms=elapsed,
        ))

        if out.exists():
            out.unlink(missing_ok=True)

    return results


def smoke_llm(cfg: ClipForgeConfig) -> List[CheckResult]:
    """Check if llama-server is reachable (must be pre-started)."""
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
# Main doctor runner
# ---------------------------------------------------------------------------

def run_doctor(cfg: ClipForgeConfig, full: bool = False) -> Tuple[List[CheckResult], bool]:
    """Run all checks. Returns (results, has_fatal)."""
    results: List[CheckResult] = []

    results += check_python()
    results += check_imports()
    results += check_disk(cfg)
    results += check_ffmpeg(cfg)
    results += check_llama(cfg)
    results += check_whisper(cfg)
    results += check_models(cfg)

    if full:
        results += smoke_ffmpeg_encode(cfg)
        results += smoke_llm(cfg)

    has_fatal = any(r.fatal and r.status == FAIL for r in results)
    return results, has_fatal


def print_doctor_table(results: List[CheckResult]) -> None:
    table = Table(title="ClipForge Doctor", show_header=True, header_style="bold cyan")
    table.add_column("Check", style="dim", min_width=30)
    table.add_column("Status", justify="center", min_width=6)
    table.add_column("Detail")
    table.add_column("Fix / Note", style="italic dim")

    for r in results:
        timing = f" ({r.elapsed_ms:.0f}ms)" if r.elapsed_ms is not None else ""
        table.add_row(r.name, r.status, r.detail + timing, r.fix)

    console.print(table)
