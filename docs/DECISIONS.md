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

## D007 — Ambiguity: Qwen3.5-4B doesn't exist as of spec write; using Qwen2.5-3B/7B as closest match
- Decided: manifest.yaml uses Qwen2.5 family placeholders; exact model chosen by user at setup time
- Rationale: spec says "Do not invent exact file names"; setup lists repo files and user picks
- Date: Phase 0
