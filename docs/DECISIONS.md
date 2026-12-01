# Architectural and implementation decisions for ClipForge
# Format: decision / rationale / date

## D001 — CFR normalization per clip, not whole source
- Decided: normalize to CFR only at render time per clip (not the whole source video)
- Rationale: avoids bloating disk with gigabyte CFR copies; ffmpeg can apply `-fps_mode cfr` during encoding
- Date: Phase 0

## D002 — Source referenced in place by default
- Decided: default to referencing source files in place (path stored); --copy option copies into sources/
- Rationale: gaming streams can be 50+ GB; copying by default would be wasteful
- Date: Phase 0

## D003 — No shell strings for ffmpeg; always list arguments
- Decided: all ffmpeg invocations use Python list of arguments passed to subprocess.run
- Rationale: security, Windows path correctness with spaces, testability (assert on list)
- Date: Phase 0

## D004 — Mock LLM server port default 18080
- Decided: mock server uses port 18080 (--mock-port flag) to avoid clashing with real llama-server (8080)
- Rationale: allows running both simultaneously during development
- Date: Phase 0

## D005 — BM25 pure-Python for knowledge retrieval
- Decided: implement BM25 without external dependencies (no Elasticsearch, no Tantivy)
- Rationale: offline-first; avoids JVM/Rust binary dep; corpus is small (project notes only)
- Date: Phase 0

## D006 — ASS subtitles for captions, not SRT
- Decided: generate ASS (Advanced SubStation Alpha) for captions
- Rationale: supports karaoke highlighting, per-word timing, fine styling; ffmpeg subtitles filter supports ASS natively
- Date: Phase 0

## D007 — Qwen3.5-4B GGUF + mmproj pinned in models/manifest.json
- Decided: pin official `ggml-org/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf` + `mmproj-Qwen3.5-4B-Q8_0.gguf`) at exact commit SHA in `models/manifest.json` (and `models/manifest.yaml`)
- Rationale: matches SPEC v1 Qwen3.5-4B Q4_K_M + mmproj; fits inside 8 GB RX 580 VRAM alongside 8192 q8_0 KV cache
- Date: Release/DevOps pass

## D008 — Self-contained bootstrap in tools/ and models/
- Decided: provision Python (if missing), `.venv` (via `requirements.lock`), FFmpeg (`tools/ffmpeg`), llama.cpp (`tools/llama.cpp`), whisper.cpp (`tools/whisper.cpp`), and all weights (`models/`) inside repo root via `ClipForge.bat` -> `scripts/bootstrap.ps1`
- Rationale: `git clone` + one double-click on a fresh Windows PC with zero manual steps or HF cache pollution
- Date: Release/DevOps pass
