"""
Pure-Python BM25 Index & Knowledge / Attachment Manager.
Extracts documents (pdf, docx, txt, md), chunks them into 300-500 token chunks,
and indexes them with Okapi BM25 for prompt augmentation.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("knowledge.bm25")


@dataclass
class DocumentChunk:
    id: str
    doc_name: str
    chunk_index: int
    text: str
    token_count: int


def _tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in re.findall(r"\b\w+\b", text)]


class BM25Index:
    """Okapi BM25 implementation in pure Python."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: List[DocumentChunk] = []
        self.doc_lens: List[int] = []
        self.avg_dl: float = 0.0
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_term_freqs: List[Dict[str, int]] = []

    def build(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        n_docs = len(chunks)
        if n_docs == 0:
            return

        self.doc_lens = []
        self.doc_term_freqs = []
        self.df = {}

        for ch in chunks:
            tokens = _tokenize(ch.text)
            self.doc_lens.append(len(tokens))
            tf: Dict[str, int] = {}
            seen = set()
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
                if t not in seen:
                    self.df[t] = self.df.get(t, 0) + 1
                    seen.add(t)
            self.doc_term_freqs.append(tf)

        self.avg_dl = sum(self.doc_lens) / max(1, n_docs)

        # Precompute IDF
        self.idf = {}
        for term, freq in self.df.items():
            # Standard Lucene/Okapi smoothed IDF
            self.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        if not self.chunks:
            return []

        q_tokens = _tokenize(query)
        scores = [0.0] * len(self.chunks)

        for q in q_tokens:
            idf_val = self.idf.get(q, 0.0)
            if idf_val <= 0:
                continue

            for idx, tf_dict in enumerate(self.doc_term_freqs):
                f = tf_dict.get(q, 0)
                if f > 0:
                    dl = self.doc_lens[idx]
                    numerator = f * (self.k1 + 1.0)
                    denominator = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                    scores[idx] += idf_val * (numerator / denominator)

        scored = [(self.chunks[i], scores[i]) for i in range(len(self.chunks)) if scores[i] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class KnowledgeStore:
    def __init__(self, notes_dir: Path) -> None:
        self.notes_dir = notes_dir
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_file = notes_dir / "chunks.json"
        self.index = BM25Index()
        self._load()

    def _load(self) -> None:
        if self.chunks_file.exists():
            with open(self.chunks_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            chunks = [DocumentChunk(**item) for item in data]
            self.index.build(chunks)

    def _save(self) -> None:
        with open(self.chunks_file, "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.index.chunks], f, indent=2)

    def add_document(self, file_path: Path) -> int:
        """Extract text from txt/md/pdf/docx, chunk, and index."""
        ext = file_path.suffix.lower()
        text = ""

        if ext in (".txt", ".md"):
            text = file_path.read_text(encoding="utf-8", errors="replace")
        elif ext == ".pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(str(file_path))
                text = "\n".join(p.extract_text() or "" for p in reader.pages)
            except Exception as e:
                log.warning("PDF extraction failed: %s", e)
        elif ext in (".docx", ".doc"):
            try:
                import docx
                doc = docx.Document(str(file_path))
                text = "\n".join(p.text for p in doc.paragraphs)
            except Exception as e:
                log.warning("DOCX extraction failed: %s", e)

        if not text.strip():
            return 0

        # Chunk into ~300-500 words with 50 word overlap
        words = text.split()
        chunk_size = 350
        overlap = 50
        chunks: List[DocumentChunk] = list(self.index.chunks)

        idx = 0
        doc_name = file_path.name
        for i in range(0, len(words), chunk_size - overlap):
            ch_words = words[i : i + chunk_size]
            if not ch_words:
                continue
            chunk_text = " ".join(ch_words)
            chunks.append(
                DocumentChunk(
                    id=f"{doc_name}_{idx}",
                    doc_name=doc_name,
                    chunk_index=idx,
                    text=chunk_text,
                    token_count=len(ch_words),
                )
            )
            idx += 1

        self.index.build(chunks)
        self._save()
        log.info("Indexed document %s (%d new chunks)", doc_name, idx)
        return idx

    def query(self, query_str: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        return self.index.search(query_str, top_k=top_k)
