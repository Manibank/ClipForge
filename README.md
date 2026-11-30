# ClipForge

A local, offline-first, terminal-driven tool that turns long gaming streams into 9:16 short clips (15–60 s) and lets you refine them through free-form chat.

## Requirements

- **Windows 10/11**, Python 3.11+
- AMD RX 580 or any CPU (auto-detected)
- ~20 GB free disk space

## First-time setup

```bat
setup.bat
```

Then download the binaries manually (links shown by setup):
- **ffmpeg** → `bin\ffmpeg\ffmpeg.exe` + `ffprobe.exe`
- **llama-server** (Vulkan or CPU build) → `bin\llama\llama-server.exe`
- **whisper-cli** → `bin\whisper\whisper-cli.exe`
- **Qwen GGUF model** + mmproj → `models\qwen\`
- **Whisper GGUF model** → `models\whisper\`

Verify everything works:

```bat
launch.bat --doctor
```

## Daily use

```bat
launch.bat
```

Inside the REPL:

```
/new mygaming_stream          # create a project
/ingest C:\Videos\stream.mp4  # add a video (or paste a YouTube URL)
/scan                         # find the best moments
/candidates                   # view ranked clips with scores
Find the funniest 30s moments, add bold captions   # free-text chat
/render top 3                 # render the best 3 clips
```

Output files land in `projects\<name>\renders\`.

## Hardware profiles

| Profile | When used |
|---|---|
| `home_rx580` | AMD RX 580 detected via Vulkan — GPU-accelerated LLM + AMF encoding |
| `laptop_cpu` | Fallback — CPU-only, smaller context, software encode |

Override: `launch.bat --profile laptop_cpu`

## Flags

| Flag | Effect |
|---|---|
| `--doctor` | Run full environment check then exit |
| `--no-llm` | Start without the LLM (editing/rendering only) |
| `--mock-llm` | Use built-in mock server (testing) |
| `--profile NAME` | Force a hardware profile |
| `--project NAME` | Open a project on startup |

## Development

```bat
.venv\Scripts\python -m pytest   # run tests (no models/GPU needed)
```

All config in `config\config.yaml`. Profile overrides in `config\profiles\`. Decisions log at `docs\DECISIONS.md`.
