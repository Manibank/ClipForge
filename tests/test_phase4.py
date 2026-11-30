"""
Phase 4 acceptance tests.
Acceptance requirements (§16):
- Tool registry: tool calls mutate EditSpec versions
- Undo / redo restores exact EditSpec states
- Knowledge store: document attachments chunked and retrievable via BM25
- Prompt safety: document content wrapped in data delimiters, instructions ignored
"""
from __future__ import annotations

from pathlib import Path
import pytest

from clipforge.knowledge.store import BM25Index, DocumentChunk, KnowledgeStore
from clipforge.tools.registry import ToolRegistry


class TestBM25KnowledgeStore:
    def test_bm25_pure_python_search(self):
        index = BM25Index()
        chunks = [
            DocumentChunk(id="c1", doc_name="guide.txt", chunk_index=0, text="GTA 6 stream rules and sponsor logos", token_count=7),
            DocumentChunk(id="c2", doc_name="rules.txt", chunk_index=0, text="Never use copyrighted music in shorts", token_count=6),
            DocumentChunk(id="c3", doc_name="guide.txt", chunk_index=1, text="The primary sponsor logo must be placed top right", token_count=9),
        ]
        index.build(chunks)

        results = index.search("sponsor logo top right", top_k=2)
        assert len(results) > 0
        top_chunk, score = results[0]
        assert top_chunk.id == "c3"
        assert score > 0.0

    def test_knowledge_store_indexing(self, tmp_path):
        notes_dir = tmp_path / "notes"
        store = KnowledgeStore(notes_dir)

        doc = tmp_path / "channel_guide.md"
        doc.write_text(
            "# Channel Guide\n"
            "Our brand uses yellow captions and the Acme Gaming logo on all hype clips.\n"
            "Always include the player reaction camera when available.",
            encoding="utf-8",
        )

        n_chunks = store.add_document(doc)
        assert n_chunks >= 1

        matches = store.query("brand logo acme gaming", top_k=1)
        assert len(matches) == 1
        assert "Acme Gaming" in matches[0][0].text


class TestToolRegistry:
    def test_tool_execution_mutates_editspec(self, tmp_path):
        registry = ToolRegistry(tmp_path)

        # 1. set_clip_range
        ok, res, msg = registry.execute("set_clip_range", {"clip_id": "k10", "start": 5.0, "end": 25.0})
        assert ok is True
        assert res["start"] == 5.0
        assert res["end"] == 25.0

        # 2. add_overlay
        ok, res, msg = registry.execute(
            "add_overlay",
            {
                "clip_id": "k10",
                "kind": "text",
                "text": "EPIC WIN",
                "position": "top_right",
                "start": 1.0,
            },
        )
        assert ok is True
        assert "overlay_id" in res

        # 3. set_layout
        ok, res, msg = registry.execute("set_layout", {"clip_id": "k10", "mode": "blur_fit"})
        assert ok is True
        assert res["layout"]["mode"] == "blur_fit"

        # Check saved EditSpec
        spec = registry.history_mgr.get_current_spec("k10")
        assert spec is not None
        assert spec.layout.mode == "blur_fit"
        assert len(spec.overlays) == 1
        assert spec.overlays[0].text == "EPIC WIN"

        # 4. Undo reverts layout to default
        ok, res, msg = registry.execute("undo", {"clip_id": "k10"})
        assert ok is True
        spec_after_undo = registry.history_mgr.get_current_spec("k10")
        assert spec_after_undo.layout.mode == "center_crop"
