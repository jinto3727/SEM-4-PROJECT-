"""PDF extraction built on PyMuPDF.

The module turns uploaded bytes into an immutable :class:`ParsedDocument`
holding one :class:`PageText` per page, so page numbers survive every later
stage of the RAG pipeline and citations can point at the real page.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

try:  # PyMuPDF >= 1.24 exposes the modern module name.
    import pymupdf as fitz
except ImportError:  # pragma: no cover - fallback for older installs
    import fitz  # type: ignore[no-redef]

from .errors import PDFProcessingError

MAX_PAGES = 600
MIN_DOCUMENT_CHARS = 10
_PDF_MAGIC = b"%PDF-"

_HYPHEN_BREAK = re.compile(r"(\w)-\n([a-z])")
_INLINE_SPACE = re.compile(r"[ \t\x0b\x0c]+")
_LINE_SPACE = re.compile(r" *\n *")
_MANY_BREAKS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class PageText:
    """Text of a single page, numbered exactly as it appears in the PDF."""

    page_number: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def is_empty(self) -> bool:
        return not self.text


@dataclass(frozen=True)
class ParsedDocument:
    """A fully parsed PDF ready for chunking."""

    doc_id: str
    doc_name: str
    page_count: int
    pages: tuple[PageText, ...]
    total_chars: int
    empty_pages: tuple[int, ...]
    title: str
    author: str
    file_size_bytes: int
    content_hash: str

    @property
    def has_text(self) -> bool:
        return self.total_chars >= MIN_DOCUMENT_CHARS

    @property
    def pages_with_text(self) -> int:
        return sum(1 for page in self.pages if not page.is_empty)

    def preview(self, max_chars: int = 600) -> str:
        """First readable text across pages, for UI previews."""
        parts: list[str] = []
        used = 0
        for page in self.pages:
            if page.is_empty:
                continue
            take = page.text[: max(0, max_chars - used)]
            parts.append(take)
            used += len(take)
            if used >= max_chars:
                break
        return "\n\n".join(parts).strip()


def _clean_text(raw: str) -> str:
    """Normalise extracted text without changing its meaning or order."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # re-join words split across lines
    text = _INLINE_SPACE.sub(" ", text)
    text = _LINE_SPACE.sub("\n", text)
    text = _MANY_BREAKS.sub("\n\n", text)
    return text.strip()


def compute_content_hash(file_bytes: bytes) -> str:
    """SHA-256 of the raw bytes; identical uploads share a hash."""
    return hashlib.sha256(file_bytes).hexdigest()


def make_doc_id(file_bytes: bytes) -> str:
    """Short deterministic id used for de-duplication and citation lookups."""
    return compute_content_hash(file_bytes)[:16]


def validate_upload(
    file_bytes: bytes | None,
    filename: str | None,
    max_size_mb: int | None = None,
) -> None:
    """Raise :class:`PDFProcessingError` for obviously unusable uploads."""
    name = Path(filename or "document.pdf").name
    if not file_bytes:
        raise PDFProcessingError(f"'{name}' is empty (0 bytes).")
    if not name.lower().endswith(".pdf"):
        raise PDFProcessingError(f"'{name}' is not a PDF file.")
    if not file_bytes.lstrip().startswith(_PDF_MAGIC):
        raise PDFProcessingError(f"'{name}' is not a valid PDF file.")
    if max_size_mb is not None:
        limit = max_size_mb * 1024 * 1024
        if len(file_bytes) > limit:
            size_mb = len(file_bytes) / (1024 * 1024)
            raise PDFProcessingError(
                f"'{name}' is {size_mb:.1f} MB, which is above the {max_size_mb} MB limit."
            )


def _read_page_text(page: "fitz.Page") -> str:
    """Extract one page defensively; a broken page yields empty text."""
    try:
        return _clean_text(page.get_text("text"))
    except Exception:  # noqa: BLE001 - a single bad page must not kill the file
        return ""


def _safe_metadata(pdf: "fitz.Document") -> dict[str, str]:
    raw = pdf.metadata or {}
    cleaned: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str):
            continue
        text = " ".join(value.split())
        if text and text.lower() not in {"none", "untitled", "unknown"}:
            cleaned[key] = text[:200]
    return cleaned


def extract_pdf(
    file_bytes: bytes,
    filename: str,
    max_size_mb: int | None = None,
) -> ParsedDocument:
    """Parse PDF bytes into a :class:`ParsedDocument`.

    Raises:
        PDFProcessingError: for empty, non-PDF, encrypted, empty or
            image-only (no extractable text) documents.
    """
    name = Path(filename or "document.pdf").name
    validate_upload(file_bytes, name, max_size_mb=max_size_mb)

    try:
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several types
        raise PDFProcessingError(
            f"'{name}' is not a valid PDF or the file is corrupted."
        ) from exc

    try:
        if pdf.needs_pass or pdf.is_encrypted:
            raise PDFProcessingError(
                f"'{name}' is password protected. Remove the password and upload it again."
            )

        page_count = pdf.page_count
        if page_count == 0:
            raise PDFProcessingError(f"'{name}' contains no pages.")
        if page_count > MAX_PAGES:
            raise PDFProcessingError(
                f"'{name}' has {page_count} pages; Knowly AI accepts up to {MAX_PAGES}."
            )

        pages: list[PageText] = []
        for index in range(page_count):
            text = _read_page_text(pdf[index])
            pages.append(PageText(page_number=index + 1, text=text))

        metadata = _safe_metadata(pdf)
    finally:
        pdf.close()

    empty_pages = tuple(page.page_number for page in pages if page.is_empty)
    total_chars = sum(page.char_count for page in pages)
    if total_chars < MIN_DOCUMENT_CHARS:
        raise PDFProcessingError(
            f"'{name}' has no extractable text. Scanned PDFs need OCR before upload."
        )

    return ParsedDocument(
        doc_id=make_doc_id(file_bytes),
        doc_name=name,
        page_count=page_count,
        pages=tuple(pages),
        total_chars=total_chars,
        empty_pages=empty_pages,
        title=metadata.get("title", ""),
        author=metadata.get("author", ""),
        file_size_bytes=len(file_bytes),
        content_hash=compute_content_hash(file_bytes),
    )
