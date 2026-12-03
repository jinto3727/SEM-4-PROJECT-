"""Shared fixtures.

The tests deliberately avoid downloading a Sentence Transformers model: a
deterministic bag-of-words :class:`FakeEmbedder` exercises the real ChromaDB
code paths at full speed and with no network access.
"""

from __future__ import annotations

import sys
import textwrap
import zlib
from pathlib import Path

import pytest

# Make the project root importable when pytest is launched from anywhere.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chunker import TextChunk  # noqa: E402
from core.pdf_processor import ParsedDocument, extract_pdf
from core.vector_store import VectorStore

DIMENSION = 256


class FakeEmbedder:
    """Deterministic, offline stand-in for the real embedding model."""

    model_name = "fake-embedder"

    def __init__(self, dimension: int = DIMENSION) -> None:
        self.dimension = dimension
        self.warm = False

    def warm_up(self) -> None:
        self.warm = True

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in text.lower().split():
            cleaned = "".join(char for char in token if char.isalnum())
            if not cleaned:
                continue
            vector[zlib.crc32(cleaned.encode("utf-8")) % self.dimension] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str):
        return self._vector(text)


def make_pdf(pages: list[str]) -> bytes:
    """Build a real PDF in memory so PyMuPDF parsing is exercised for real."""
    import pymupdf

    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if not text:
            continue
        y = 72
        for line in textwrap.wrap(text, width=88):
            if y > page.rect.height - 40:
                break
            page.insert_text((50, y), line, fontsize=10)
            y += 13
    data = document.tobytes()
    document.close()
    return data


SAMPLE_PAGES = [
    "Photosynthesis converts light energy into chemical energy inside chloroplasts. "
    "The process releases oxygen as a by-product and stores sugar for the plant.",
    "",  # intentionally blank page
    "Cellular respiration converts glucose into ATP inside the mitochondria. "
    "It is the reverse energy pathway of photosynthesis and releases carbon dioxide.",
]


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return make_pdf(SAMPLE_PAGES)


@pytest.fixture
def parsed_document(sample_pdf_bytes: bytes) -> ParsedDocument:
    return extract_pdf(sample_pdf_bytes, "biology-notes.pdf", max_size_mb=25)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path) -> VectorStore:
    return VectorStore(tmp_path / "chroma", "test_chunks")


@pytest.fixture
def seeded_chunks() -> list[TextChunk]:
    return [
        TextChunk(
            chunk_id="docA-p1-0",
            doc_id="docA",
            doc_name="ai-report.pdf",
            page_number=1,
            chunk_index=0,
            page_chunk_index=0,
            text="Artificial intelligence systems learn patterns from data using neural networks.",
        ),
        TextChunk(
            chunk_id="docA-p4-0",
            doc_id="docA",
            doc_name="ai-report.pdf",
            page_number=4,
            chunk_index=1,
            page_chunk_index=0,
            text="The methodology trained a convolutional neural network on labelled images "
            "and measured accuracy on a held-out test set.",
        ),
        TextChunk(
            chunk_id="docB-p2-0",
            doc_id="docB",
            doc_name="finance-report.pdf",
            page_number=2,
            chunk_index=0,
            page_chunk_index=0,
            text="Revenue increased by twelve percent while operating costs decreased, "
            "improving the annual profit margin.",
        ),
    ]


@pytest.fixture
def seeded_store(store: VectorStore, embedder: FakeEmbedder,
                 seeded_chunks: list[TextChunk]) -> VectorStore:
    store.add_chunks(
        seeded_chunks,
        embedder.embed_documents([chunk.text for chunk in seeded_chunks]),
        extra_metadata={"doc_page_count": 4, "indexed_at": "2026-01-01 00:00 UTC"},
    )
    return store
