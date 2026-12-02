"""
ClipForge provisioner & repair module (Step C & Step E).
Provisions binaries (FFmpeg, llama.cpp Vulkan/CPU fallback, whisper.cpp) into tools/
and model weights (Qwen3.5-4B GGUF + mmproj, Whisper) into models/ from models/manifest.json.
All downloads use resumable HTTP Range requests, SHA256 verification, and atomic rename.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from clipforge.config import ROOT, ClipForgeConfig, load_config, resolve
from clipforge.evalkit.logging_helpers import get_logger

console = Console()
log = get_logger("bootstrap")


def load_manifest() -> Dict[str, Any]:
    manifest_path = ROOT / "models" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _is_item_satisfied(item: Dict[str, Any], verify_hash: bool = False) -> bool:
    """Check if an item is already provisioned and valid."""
    dest = resolve(item["dest"])
    expected_sha = (item.get("sha256") or "").lower()

    if item["kind"] == "model":
        if not dest.exists() or not dest.is_file():
            return False
        if item.get("size") and dest.stat().st_size != int(item["size"]):
            return False
        marker = dest.parent / f".{dest.name}.sha256"
        if not verify_hash and marker.exists() and marker.read_text(encoding="utf-8").strip().lower() == expected_sha:
            return True
        if expected_sha:
            actual = sha256_file(dest)
            if actual != expected_sha:
                return False
            marker.write_text(expected_sha, encoding="utf-8")
        return True

    if item["kind"] == "binary_zip":
        verify_rel = item.get("verify_relpath")
        if not dest.exists():
            return False
        if verify_rel and not (dest / verify_rel).exists():
            return False
        marker = dest / ".verified.sha256"
        if marker.exists():
            recorded = marker.read_text(encoding="utf-8").strip().lower()
            fb_sha = (item.get("fallback", {}).get("sha256") or "").lower()
            if recorded in (expected_sha, fb_sha):
                return True
        # If marker missing but verify_rel exists, only force when verify_hash=True
        return (not verify_hash) and bool(verify_rel and (dest / verify_rel).exists())

    return False


def _download_with_resume(
    url: str,
    part_path: Path,
    expected_size: Optional[int],
    label: str,
    fallback_url: Optional[str] = None,
) -> Path:
    """Download URL to part_path using HTTP Range resume when possible."""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    urls = [u for u in [url, fallback_url] if u]
    last_err: Optional[Exception] = None

    for candidate_url in urls:
        for attempt in range(3):
            existing = part_path.stat().st_size if part_path.exists() else 0
            if expected_size and existing == expected_size:
                return part_path
            if expected_size and existing > expected_size:
                part_path.unlink(missing_ok=True)
                existing = 0

            headers = {}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            try:
                with httpx.stream(
                    "GET",
                    candidate_url,
                    headers=headers,
                    follow_redirects=True,
                    timeout=httpx.Timeout(30.0, read=120.0),
                ) as resp:
                    if resp.status_code == 416:
                        part_path.unlink(missing_ok=True)
                        continue
                    resp.raise_for_status()

                    if resp.status_code == 200 and existing > 0:
                        # Server ignored Range header; restart cleanly
                        existing = 0
                        mode = "wb"
                    elif resp.status_code == 206:
                        mode = "ab"
                    else:
                        mode = "wb"

                    total = expected_size
                    if not total:
                        cl = resp.headers.get("content-length")
                        if cl:
                            total = existing + int(cl)

                    with Progress(
                        TextColumn("[cyan]{task.description}"),
                        BarColumn(),
                        DownloadColumn(),
                        TransferSpeedColumn(),
                        TimeRemainingColumn(),
                        console=console,
                        transient=True,
                    ) as progress:
                        task = progress.add_task(label, total=total, completed=existing)
                        with open(part_path, mode) as f:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                f.write(chunk)
                                progress.update(task, advance=len(chunk))
                return part_path
            except Exception as e:
                last_err = e
                log.warning("Download attempt %d failed for %s: %s", attempt + 1, candidate_url, e)

    raise RuntimeError(f"Failed to download {label}: {last_err}")


def _extract_binary_zip(zip_path: Path, dest_dir: Path, verify_relpath: str, sha256: str) -> None:
    """Extract zip safely, locating the directory containing verify_relpath and moving it into dest_dir."""
    stage_dir = dest_dir.parent / f".stage_{dest_dir.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(stage_dir)

        matches = list(stage_dir.rglob(verify_relpath))
        if not matches:
            raise RuntimeError(f"Archive {zip_path.name} did not contain {verify_relpath}")

        src_root = matches[0].parent
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        dest_dir.mkdir(parents=True, exist_ok=True)

        for entry in src_root.iterdir():
            target = dest_dir / entry.name
            shutil.move(str(entry), str(target))

        (dest_dir / ".verified.sha256").write_text(sha256.lower(), encoding="utf-8")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _provision_item(item: Dict[str, Any], tmp_dir: Path) -> None:
    dest = resolve(item["dest"])
    expected_sha = (item.get("sha256") or "").lower()
    expected_size = item.get("size")

    if item["kind"] == "model":
        part = dest.parent / f"{dest.name}.part"
        _download_with_resume(
            url=item["url"],
            part_path=part,
            expected_size=expected_size,
            label=item["name"],
            fallback_url=item.get("fallback_url"),
        )
        console.print(f"[dim]Verifying SHA256 for {item['filename']}...[/dim]")
        actual_sha = sha256_file(part)
        if expected_sha and actual_sha != expected_sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 mismatch for {item['filename']}: expected {expected_sha}, got {actual_sha}"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, dest)
        (dest.parent / f".{dest.name}.sha256").write_text(actual_sha, encoding="utf-8")
        console.print(f"[green]✓[/green] {item['name']}")

    elif item["kind"] == "binary_zip":
        part = tmp_dir / f"{item['filename']}.part"
        _download_with_resume(
            url=item["url"],
            part_path=part,
            expected_size=expected_size,
            label=item["name"],
            fallback_url=item.get("fallback_url"),
        )
        console.print(f"[dim]Verifying SHA256 for {item['filename']}...[/dim]")
        actual_sha = sha256_file(part)
        if expected_sha and actual_sha != expected_sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 mismatch for {item['filename']}: expected {expected_sha}, got {actual_sha}"
            )
        _extract_binary_zip(part, dest, item["verify_relpath"], actual_sha)
        part.unlink(missing_ok=True)
        console.print(f"[green]✓[/green] {item['name']}")


def verify_ffmpeg_and_probe_amf(cfg: ClipForgeConfig) -> str:
    """Verify FFmpeg works, test h264_amf 1s encode, fallback to libx264 if unavailable."""
    ff_dir = resolve(cfg.paths.tools) / "ffmpeg"
    ffmpeg_bin = ff_dir / "ffmpeg.exe"
    if not ffmpeg_bin.exists():
        raise RuntimeError(f"ffmpeg.exe not found at {ffmpeg_bin}")

    enc_out = subprocess.run([str(ffmpeg_bin), "-encoders"], capture_output=True, text=True, timeout=15)
    has_amf = "h264_amf" in (enc_out.stdout + enc_out.stderr)

    chosen = "libx264"
    tmp_dir = resolve(cfg.disk.temp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if has_amf:
        amf_test = tmp_dir / "amf_probe.mp4"
        try:
            r = subprocess.run(
                [
                    str(ffmpeg_bin), "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=30",
                    "-vcodec", "h264_amf", "-usage", "transcoding", "-quality", "speed",
                    str(amf_test),
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if r.returncode == 0 and amf_test.exists() and amf_test.stat().st_size > 500:
                chosen = "h264_amf"
        except Exception:
            pass
        finally:
            amf_test.unlink(missing_ok=True)

    if chosen == "libx264":
        x264_test = tmp_dir / "x264_probe.mp4"
        try:
            r = subprocess.run(
                [
                    str(ffmpeg_bin), "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=30",
                    "-vcodec", "libx264", "-preset", "ultrafast",
                    str(x264_test),
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if r.returncode != 0:
                raise RuntimeError(f"FFmpeg libx264 1-second test encode failed: {r.stderr[-160:]}")
        finally:
            x264_test.unlink(missing_ok=True)

    cap_file = resolve(cfg.paths.cache) / "capabilities.json"
    cap_file.parent.mkdir(parents=True, exist_ok=True)
    cap_data: Dict[str, Any] = {}
    if cap_file.exists():
        try:
            cap_data = json.loads(cap_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    cap_data["ffmpeg_encoder"] = chosen
    cap_file.write_text(json.dumps(cap_data, indent=2), encoding="utf-8")
    console.print(f"[green]✓[/green] FFmpeg verified (encoder: [cyan]{chosen}[/cyan])")
    return chosen


def verify_llama_or_fallback(manifest: Dict[str, Any], cfg: ClipForgeConfig, profile_name: str = "laptop_cpu") -> str:
    """Verify llama-server binary runs with usable backend; fall back to CPU build if Vulkan fails or CPU profile active."""
    llama_dir = resolve(cfg.paths.tools) / "llama.cpp"
    srv = llama_dir / "llama-server.exe"
    tmp_dir = resolve(cfg.disk.temp_dir)

    vulkan_item = next((i for i in manifest["items"] if i["id"] == "llama_cpp_vulkan"), None)
    marker = llama_dir / ".verified.sha256"
    cpu_sha = (vulkan_item.get("fallback", {}).get("sha256") or "").lower() if vulkan_item else ""
    already_cpu = marker.exists() and marker.read_text(encoding="utf-8").strip().lower() == cpu_sha

    ok = False
    if srv.exists():
        try:
            r = subprocess.run(
                [str(srv), "--version"],
                capture_output=True,
                text=True,
                timeout=15,
                cwd=str(llama_dir),
            )
            if r.returncode == 0:
                if profile_name == "laptop_cpu" and not already_cpu:
                    # On CPU-only profile (e.g. Intel iGPU), Vulkan mmproj buffer allocation can OOM; use CPU build
                    ok = False
                elif profile_name != "laptop_cpu":
                    dev_r = subprocess.run(
                        [str(srv), "--list-devices"],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        cwd=str(llama_dir),
                    )
                    ok = "Vulkan" in (dev_r.stdout + dev_r.stderr)
                else:
                    ok = True
        except Exception:
            ok = False

    if ok:
        mode_lbl = "cpu" if already_cpu else "vulkan"
        console.print(f"[green]✓[/green] llama.cpp server verified ({mode_lbl})")
        return mode_lbl

    if vulkan_item and vulkan_item.get("fallback"):
        console.print("[yellow]Using llama.cpp CPU fallback build for current hardware...[/yellow]")
        fb = dict(vulkan_item["fallback"])
        fb["kind"] = "binary_zip"
        _provision_item(fb, tmp_dir)
        return "cpu"

    raise RuntimeError("llama-server.exe verification failed and no fallback was configured")


def provision_all(repair: bool = False) -> None:
    cfg, profile_name = load_config()
    # Keep HF cache isolated inside repo
    os.environ["HF_HOME"] = str(resolve(cfg.paths.cache) / "hf")

    manifest = load_manifest()
    items = manifest.get("items", [])

    pending = [it for it in items if not _is_item_satisfied(it, verify_hash=repair)]
    if not pending:
        console.print("[green]✓[/green] All models and binaries verified in manifest.")
        verify_ffmpeg_and_probe_amf(cfg)
        verify_llama_or_fallback(manifest, cfg, profile_name)
        return

    total_bytes = sum(int(it.get("size") or 0) for it in pending)
    total_gb = total_bytes / 1e9

    drive = str(ROOT.resolve())[:3]
    free_bytes = shutil.disk_usage(drive).free
    free_gb = free_bytes / 1e9

    console.print(
        f"[cyan]ClipForge Bootstrap[/cyan] — {len(pending)} item(s) to provision "
        f"(total download: [bold]{total_gb:.2f} GB[/bold], free on {drive}: {free_gb:.2f} GB)"
    )

    # Require download size + 1 GB safety buffer (20 GB runtime guard checked by doctor)
    if free_bytes < (total_bytes + 1_000_000_000):
        raise RuntimeError(
            f"Insufficient disk space on {drive}: {free_gb:.2f} GB free, need at least {total_gb + 1.0:.2f} GB."
        )

    tmp_dir = resolve(cfg.disk.temp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for it in pending:
        _provision_item(it, tmp_dir)

    verify_ffmpeg_and_probe_amf(cfg)
    verify_llama_or_fallback(manifest, cfg, profile_name)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="ClipForge model & tool provisioner")
    p.add_argument("--repair", action="store_true", help="Verify SHA256 hashes and re-download corrupt/missing items")
    args = p.parse_args(argv)
    try:
        provision_all(repair=args.repair)
        return 0
    except Exception as e:
        console.print(f"[red]Provisioning failed:[/red] {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
