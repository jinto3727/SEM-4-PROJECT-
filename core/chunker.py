"""Sentence-aware text chunking.

Chunks never cross a page boundary, which keeps every citation's page number
exact. Long sentences are hard-split, and consecutive chunks share a
configurable overlap so answers are not cut in half at an edge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import ChunkingError
from .pdf_processor import ParsedDocument

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass(frozen=True)
class TextChunk:
    """One embeddable unit of text plus everything needed to cite it."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int  # position inside the document
    page_chunk_index: int  # position inside its page
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Fail fast on impossible chunk settings."""
    if chunk_size < 50:
        raise ChunkingError("CHUNK_SIZE must be at least 50 characters.")
    if chunk_overlap < 0:
        raise ChunkingError("CHUNK_OVERLAP cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ChunkingError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part and part.strip()]


def _hard_split(sentence: str, chunk_size: int) -> list[str]:
    """Break a single oversized sentence into chunk-sized pieces."""
    return [sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size)]


def _units(text: str, chunk_size: int) -> list[str]:
    units: list[str] = []
    for sentence in _split_sentences(text):
        if len(sentence) <= chunk_size:
            units.append(sentence)
        else:
            units.extend(_hard_split(sentence, chunk_size))
    return units


def _overlap_tail(current: list[str], overlap: int) -> list[str]:
    """Trailing units of the previous chunk whose total length fits `overlap`."""
    if overlap <= 0 or len(current) <= 1:
        return []
    tail: list[str] = []
    used = 0
    for unit in reversed(current[1:]):  # keep at least one fresh unit
        cost = len(unit) + 1
        if used + cost > overlap:
            break
        tail.insert(0, unit)
        used += cost
    return tail


def chunk_page_text(
    text: str,
    *,
    doc_id: str,
    doc_name: str,
    page_number: int,
    chunk_size: int,
    chunk_overlap: int,
    start_index: int = 0,
) -> list[TextChunk]:
    """Split one page into overlapping chunks that never exceed `chunk_size`."""
    validate_chunk_params(chunk_size, chunk_overlap)
    units = _units(text, chunk_size)
    if not units:
        return []

    packed: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        cost = len(unit) + 1
        if current and current_len + cost > chunk_size:
            packed.append(" ".join(current))
            current = _overlap_tail(current, chunk_overlap)
            current_len = sum(len(part) + 1 for part in current)
        current.append(unit)
        current_len += cost

    if current:
        packed.append(" ".join(current))

    chunks: list[TextChunk] = []
    for page_chunk_index, chunk_text in enumerate(packed):
        clean = chunk_text.strip()
        if not clean:
            continue
        chunks.append(
            TextChunk(
                chunk_id=f"{doc_id}-p{page_number}-{page_chunk_index}",
                doc_id=doc_id,
                doc_name=doc_name,
                page_number=page_number,
                chunk_index=start_index + len(chunks),
                page_chunk_index=page_chunk_index,
                text=clean,
            )
        )
    return chunks


def chunk_document(
    document: ParsedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk every non-empty page of `document`, preserving page numbers."""
    validate_chunk_params(chunk_size, chunk_overlap)

    all_chunks: list[TextChunk] = []
    for page in document.pages:
        if page.is_empty:
            continue
        page_chunks = chunk_page_text(
            page.text,
            doc_id=document.doc_id,
            doc_name=document.doc_name,
            page_number=page.page_number,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_index=len(all_chunks),
        )
        all_chunks.extend(page_chunks)
    return all_chunks
