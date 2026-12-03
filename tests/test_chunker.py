"""Chunking: size limits, overlap, page metadata and parameter validation."""

from __future__ import annotations

import pytest

from core.chunker import (
    TextChunk,
    chunk_document,
    chunk_page_text,
    validate_chunk_params,
)
from core.errors import ChunkingError
from core.pdf_processor import PageText, ParsedDocument

LONG_PAGE = " ".join(
    f"Sentence {index} explains a distinct detail about the experiment and its results."
    for index in range(1, 40)
)


def _document(pages: list[tuple[int, str]]) -> ParsedDocument:
    page_objects = tuple(PageText(page_number=number, text=text) for number, text in pages)
    return ParsedDocument(
        doc_id="doc123",
        doc_name="report.pdf",
        page_count=len(page_objects),
        pages=page_objects,
        total_chars=sum(page.char_count for page in page_objects),
        empty_pages=tuple(page.page_number for page in page_objects if page.is_empty),
        title="",
        author="",
        file_size_bytes=1000,
        content_hash="hash",
    )


def test_long_page_is_split_into_more_than_one_chunk():
    chunks = chunk_page_text(
        LONG_PAGE,
        doc_id="doc123",
        doc_name="report.pdf",
        page_number=3,
        chunk_size=400,
        chunk_overlap=60,
    )
    assert len(chunks) > 1
    assert all(chunk.char_count <= 400 for chunk in chunks)
    assert all(chunk.page_number == 3 for chunk in chunks)


def test_chunks_overlap_so_context_is_not_cut():
    chunks = chunk_page_text(
        LONG_PAGE,
        doc_id="doc123",
        doc_name="report.pdf",
        page_number=1,
        chunk_size=400,
        chunk_overlap=120,
    )
    tail_words = chunks[0].text.split()[-4:]
    assert " ".join(tail_words) in chunks[1].text


def test_short_page_becomes_a_single_chunk():
    chunks = chunk_page_text(
        "A short paragraph that comfortably fits in one chunk.",
        doc_id="doc123",
        doc_name="report.pdf",
        page_number=7,
        chunk_size=1000,
        chunk_overlap=150,
    )
    assert len(chunks) == 1
    assert chunks[0].text.startswith("A short paragraph")


def test_chunk_ids_are_unique_across_pages():
    document = _document([(1, LONG_PAGE), (2, LONG_PAGE)])
    chunks = chunk_document(document, chunk_size=400, chunk_overlap=50)
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert {chunk.page_number for chunk in chunks} == {1, 2}


def test_page_numbers_and_order_are_preserved():
    document = _document([(1, "First page text."), (2, ""), (5, "Fifth page text.")])
    chunks = chunk_document(document, chunk_size=300, chunk_overlap=50)
    assert [chunk.page_number for chunk in chunks] == [1, 5]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]


def test_empty_pages_produce_no_chunks():
    document = _document([(1, ""), (2, "   ")])
    assert chunk_document(document, chunk_size=300, chunk_overlap=50) == []


def test_oversized_sentence_is_hard_split():
    chunks = chunk_page_text(
        "x" * 1200,
        doc_id="doc123",
        doc_name="report.pdf",
        page_number=1,
        chunk_size=500,
        chunk_overlap=50,
    )
    assert len(chunks) >= 2
    assert all(chunk.char_count <= 500 for chunk in chunks)


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(1000, 1000), (1000, 1200), (-1, 0), (10, 0)],
)
def test_invalid_chunk_settings_raise(size, overlap):
    with pytest.raises(ChunkingError):
        validate_chunk_params(size, overlap)


def test_chunk_keeps_document_metadata():
    chunk = TextChunk(
        chunk_id="a-p1-0",
        doc_id="doc123",
        doc_name="report.pdf",
        page_number=1,
        chunk_index=0,
        page_chunk_index=0,
        text="text",
    )
    assert chunk.doc_name == "report.pdf"
    assert chunk.char_count == 4
