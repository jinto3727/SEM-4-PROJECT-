"""Ingestion: end-to-end indexing, de-duplication and upload validation."""

from __future__ import annotations

from dataclasses import replace

from core.config import get_settings
from core.ingestion import IngestionService, validate_files
from core.vector_store import VectorStore


def _service(embedder, store: VectorStore) -> IngestionService:
    settings = replace(get_settings(), chunk_size=300, chunk_overlap=50)
    return IngestionService(embedder=embedder, store=store, settings=settings)


def test_pdf_is_parsed_chunked_and_indexed(embedder, store, sample_pdf_bytes):
    result = _service(embedder, store).ingest_pdf(sample_pdf_bytes, "biology-notes.pdf")

    assert result.ok is True
    assert result.skipped is False
    assert result.page_count == 3
    assert result.chunk_count >= 1
    assert store.count() == result.chunk_count
    assert store.document_exists(result.doc_id) is True


def test_document_metadata_is_preserved_in_the_store(embedder, store, sample_pdf_bytes):
    service = _service(embedder, store)
    result = service.ingest_pdf(sample_pdf_bytes, "biology-notes.pdf")

    documents = store.list_documents()
    assert len(documents) == 1
    assert documents[0].page_count == 3
    assert documents[0].doc_name == "biology-notes.pdf"
    assert documents[0].indexed_at

    chunks = store.get_chunks([result.doc_id])
    assert chunks
    assert all(chunk.page_number in {1, 3} for chunk in chunks)


def test_reindexing_the_same_file_is_skipped(embedder, store, sample_pdf_bytes):
    service = _service(embedder, store)
    first = service.ingest_pdf(sample_pdf_bytes, "biology-notes.pdf")
    second = service.ingest_pdf(sample_pdf_bytes, "biology-notes-copy.pdf")

    assert second.skipped is True
    assert second.doc_id == first.doc_id
    assert store.count() == first.chunk_count
    assert "already indexed" in second.message.lower()


def test_batch_ingestion_reports_failures_without_stopping(embedder, store, sample_pdf_bytes):
    service = _service(embedder, store)
    results = service.ingest_many(
        [
            ("biology-notes.pdf", sample_pdf_bytes),
            ("broken.pdf", b"%PDF-1.7 not really a pdf"),
        ]
    )

    assert len(results) == 2
    assert results[0].ok is True
    assert results[1].ok is False
    assert "broken.pdf" in results[1].message or "PDF" in results[1].message
    assert store.count() == results[0].chunk_count


def test_progress_callback_is_called_per_file(embedder, store, sample_pdf_bytes):
    service = _service(embedder, store)
    seen: list[tuple[int, int]] = []

    service.ingest_many(
        [("biology-notes.pdf", sample_pdf_bytes)],
        on_progress=lambda done, total, result: seen.append((done, total)),
    )

    assert seen == [(1, 1)]


def test_validate_files_flags_empty_oversized_and_wrong_types():
    settings = replace(get_settings(), max_file_size_mb=1, max_files_per_upload=1)
    problems = validate_files(
        [
            ("empty.pdf", b""),
            ("huge.pdf", b"%PDF-" + b"0" * (2 * 1024 * 1024)),
            ("notes.txt", b"%PDF-1.7 text"),
        ],
        settings,
    )

    assert len(problems) >= 3
    assert any("empty" in problem.lower() for problem in problems)
    assert any("limit" in problem.lower() for problem in problems)
    assert any("not a pdf" in problem.lower() for problem in problems)


def test_validate_files_reports_too_many_uploads():
    settings = replace(get_settings(), max_files_per_upload=1)
    problems = validate_files(
        [("a.pdf", b"%PDF-1.7 x"), ("b.pdf", b"%PDF-1.7 y")], settings
    )
    assert any("at most" in problem.lower() for problem in problems)


def test_validate_files_accepts_a_valid_batch(sample_pdf_bytes):
    assert validate_files([("ok.pdf", sample_pdf_bytes)]) == []
