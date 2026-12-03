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

## D009 — Captions generated inside render_clip, not by callers
- Decided: `render_clip` always calls `prepare_caption_file` when no ASS path was supplied, loading words from `projects/<p>/work/<source>/transcript.json` and remapping them onto output time (cuts + speed)
- Rationale: the previous `/render` path passed `ass_path=None` and the filter graph only burned an existing file, so clips silently shipped without captions
- Date: v1.1 Phase A

## D010 — Default layout is `auto` (split if facecam else blurfill)
- Decided: `LayoutSpec.mode` defaults to `auto`; MediaPipe detection is cached per source and `/facecam` can override it
- Rationale: a fixed center crop ignored the streamer cam and produced the "wrong crop" clips; split/blurfill are safe defaults that look finished
- Date: v1.1 Phase A

## D011 — Judge labels + verbatim quote verification + context gate
- Decided: `ClipJudgment` carries emotion family/label, intensity, humor type and a verbatim `punchline_quote`; quotes missing from the transcript discard the candidate. A separate context-gate call may extend a clip twice (sentence-snapped) before dropping it
- Rationale: makes the 4B model smarter through structure without fine-tuning, and prevents mid-thought clips
- Date: v1.1 Phase B

## D012 — Taste memory and calibration are plain files
- Decided: ratings/labels live in `projects/<p>/clip-labels.csv` and `cache/taste_examples.json`; `/calibrate` fits a numpy least-squares model into ignored `config/calibration.json`
- Rationale: offline, inspectable, no database; similar past examples are injected into the judge via the existing BM25 index
- Date: v1.1 Phase B

## D013 — Parallel Whisper chunks with RAM-aware worker count
- Decided: `whisper.workers` defaults to 4, `threads` to `max(1, cpu_count // workers)`, `beam_size` to 1; chunks run in a thread pool and are reassembled in source order; workers are reduced to fit ~1.5 GB each plus 3 GB headroom
- Rationale: CPU transcription dominated scan time; finished chunk checkpoints already existed and now double as resume points
- Date: v1.1 Phase D
