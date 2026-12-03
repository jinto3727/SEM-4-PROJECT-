"""Ingestion service: PDF -> chunks -> embeddings -> ChromaDB.

Keeps the orchestration out of the UI and makes de-duplication explicit:
a document whose content hash is already indexed is skipped, never re-added.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from .chunker import chunk_document
from .config import Settings, get_settings
from .embeddings import Embedder
from .errors import ChunkingError, EmbeddingError, KnowlyError, VectorStoreError
from .pdf_processor import ParsedDocument, extract_pdf
from .vector_store import VectorStore


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of indexing one uploaded file."""

    doc_id: str
    doc_name: str
    page_count: int
    chunk_count: int
    total_chars: int
    ok: bool
    skipped: bool
    message: str

    @property
    def status(self) -> str:
        if not self.ok:
            return "failed"
        return "already indexed" if self.skipped else "indexed"


class IngestionService:
    """Turns uploaded PDFs into searchable vectors."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.store = store

    def ingest_pdf(self, file_bytes: bytes, filename: str) -> IngestionResult:
        """Parse, chunk, embed and store one PDF.

        Raises:
            PDFProcessingError, ChunkingError, EmbeddingError, VectorStoreError
        """
        document: ParsedDocument = extract_pdf(
            file_bytes,
            filename,
            max_size_mb=self.settings.max_file_size_mb,
        )

        existing = self.store.get_document(document.doc_id)
        if existing is not None:
            return IngestionResult(
                doc_id=document.doc_id,
                doc_name=existing.doc_name,
                page_count=existing.page_count,
                chunk_count=existing.chunk_count,
                total_chars=0,
                ok=True,
                skipped=True,
                message=(
                    f"'{existing.doc_name}' is already indexed "
                    f"({existing.chunk_count} chunks). Nothing was duplicated."
                ),
            )

        chunks = chunk_document(
            document,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ChunkingError(
                f"'{document.doc_name}' produced no text chunks, so it was not indexed."
            )

        embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
        if len(embeddings) != len(chunks):
            raise EmbeddingError(
                f"'{document.doc_name}' produced {len(embeddings)} vectors for "
                f"{len(chunks)} chunks, so it was not indexed."
            )

        added = self.store.add_chunks(
            chunks,
            embeddings,
            extra_metadata={
                "doc_page_count": document.page_count,
                "indexed_at": _utc_now(),
                "doc_title": document.title,
                "doc_author": document.author,
            },
        )
        if added == 0:
            return IngestionResult(
                doc_id=document.doc_id,
                doc_name=document.doc_name,
                page_count=document.page_count,
                chunk_count=len(chunks),
                total_chars=document.total_chars,
                ok=True,
                skipped=True,
                message=f"'{document.doc_name}' was already present in the vector store.",
            )

        return IngestionResult(
            doc_id=document.doc_id,
            doc_name=document.doc_name,
            page_count=document.page_count,
            chunk_count=added,
            total_chars=document.total_chars,
            ok=True,
            skipped=False,
            message=(
                f"Indexed '{document.doc_name}': {document.page_count} pages, "
                f"{added} chunks."
            ),
        )

    def ingest_many(
        self,
        files: Sequence[tuple[str, bytes]],
        on_progress: Callable[[int, int, IngestionResult], None] | None = None,
    ) -> list[IngestionResult]:
        """Index several uploads, converting expected errors into results."""
        results: list[IngestionResult] = []
        total = len(files)
        for index, (name, data) in enumerate(files, start=1):
            try:
                result = self.ingest_pdf(data, name)
            except KnowlyError as exc:
                result = IngestionResult(
                    doc_id="",
                    doc_name=name,
                    page_count=0,
                    chunk_count=0,
                    total_chars=0,
                    ok=False,
                    skipped=False,
                    message=exc.user_message,
                )
            except Exception as exc:  # noqa: BLE001 - one file must not stop the batch
                result = IngestionResult(
                    doc_id="",
                    doc_name=name,
                    page_count=0,
                    chunk_count=0,
                    total_chars=0,
                    ok=False,
                    skipped=False,
                    message=f"'{name}' could not be indexed: {type(exc).__name__}.",
                )
            results.append(result)
            if on_progress is not None:
                on_progress(index, total, result)
        return results


def validate_files(
    files: Sequence[tuple[str, bytes]],
    settings: Settings | None = None,
) -> list[str]:
    """Return human-readable problems with an upload batch (empty list is OK)."""
    settings = settings or get_settings()
    problems: list[str] = []
    if not files:
        problems.append("No files were provided.")
    if len(files) > settings.max_files_per_upload:
        problems.append(
            f"Upload at most {settings.max_files_per_upload} PDFs at a time "
            f"({len(files)} selected)."
        )
    limit = settings.max_file_size_mb * 1024 * 1024
    for name, data in files:
        if not data:
            problems.append(f"'{name}' is empty.")
        elif len(data) > limit:
            problems.append(
                f"'{name}' is larger than the {settings.max_file_size_mb} MB limit."
            )
        elif not name.lower().endswith(".pdf"):
            problems.append(f"'{name}' is not a PDF file.")
    return problems


__all__ = ["IngestionResult", "IngestionService", "VectorStoreError", "validate_files"]
