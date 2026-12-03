# ClipForge

A local, offline-first, terminal-driven tool that turns long videos and gaming streams into 9:16 short clips (15–60 s) with Qwen3.5-4B (text + vision), Whisper, OpenCV/MediaPipe, and FFmpeg (`h264_amf` / `libx264`).

## Quick Start (Home PC — Zero Manual Setup)

**Home PC: install Git, `git clone <url>`, double-click `ClipForge.bat`.**

```bat
git clone https://github.com/Manibank/ClipForge.git
cd ClipForge
ClipForge.bat
```

On first run, `ClipForge.bat` (`scripts/bootstrap.ps1`) automatically provisions everything inside this folder:
1. Detects or installs **Python 3.10–3.12** (via `winget` or standalone embeddable in `tools/python/`).
2. Creates `.venv/` and installs pinned packages from `requirements.lock`.
3. Downloads **FFmpeg** (`tools/ffmpeg/`, with `h264_amf` probe + `libx264` fallback), **llama.cpp** Vulkan/CPU (`tools/llama.cpp/`), and **whisper.cpp** (`tools/whisper.cpp/`).
4. Downloads **Qwen3.5-4B Q4_K_M** + **vision mmproj** + **Whisper** weights into `models/` with resumable HTTP Range downloads and SHA256 verification.
5. Runs `clipforge doctor --quick` (imports, FFmpeg encode, GPU/Vulkan, Qwen text, vision on `assets/test_frame.png`, strict-JSON tool call, VRAM fit, `projects/` writable).
6. Launches the terminal UI.

* **First-run download size:** **4.41 GB** (**4.10 GiB**, verified from `models/manifest.json`).
* **Subsequent runs:** start in seconds (all satisfied steps skip automatically; after `git pull`, changed `requirements.lock` or `models/manifest.json` re-sync automatically).
* **Offline & free:** zero API keys, zero telemetry, everything stored inside this single folder (`projects/`, `models/`, `tools/`, `cache/`).

## Repair & Diagnostics

```bat
.venv\Scripts\python -m clipforge doctor --quick   # Fast runtime + Qwen text/vision + tool check
.venv\Scripts\python -m clipforge doctor           # Full check (also verifies SHA256 hashes + Whisper)
.venv\Scripts\python -m clipforge repair           # Re-download any missing or corrupt files
```

Non-interactive provision check (used in CI / verification):

```bat
ClipForge.bat --check
```

## Daily Use (REPL)

```text
/new my_stream                 # create a project
/ingest C:\Videos\stream.mp4   # add a local video, YouTube/Twitch URL, or urls.txt batch file
/scan                          # transcribe, compute signals, rank candidates
/candidates                    # view ranked clips with scores
Make captions bigger and add text "EPIC WIN" top right   # free-form chat
/render top 3                  # render 9:16 vertical clips into projects\<name>\renders\
```

### URL Ingest Notes
* **YouTube JS runtime:** Install Deno (`winget install DenoLand.Deno`) so `yt-dlp` can solve YouTube JS challenges.
* **Cookies / age-restricted / members-only:** Set `CLIPFORGE_COOKIES=C:\path\to\cookies.txt` (priority) or `CLIPFORGE_BROWSER=firefox` in your environment before launching. Cookies are never saved in the repo or project folders.

## Hardware Profiles

| Profile | Target | Notes |
|---|---|---|
| `home_rx580` | AMD RX 580 8 GB (Polaris) | Vulkan `llama-server` (`-ngl 99`, ctx 8192) + `h264_amf` (auto fallback `libx264`) |
| `laptop_cpu` | CPU-only fallback | CPU `llama-server` (ctx 4096) + `libx264` |

Override profile: `launch.bat --profile laptop_cpu` or `--mock-llm` for testing without models.

## Development & Pre-Push Check

```bat
.venv\Scripts\python -m pytest
powershell -ExecutionPolicy Bypass -File scripts\check_repo.ps1
```
