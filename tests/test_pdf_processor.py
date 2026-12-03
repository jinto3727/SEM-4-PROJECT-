"""PDF extraction: page numbers, blank pages and invalid uploads."""

from __future__ import annotations

import pytest

from core.errors import PDFProcessingError
from core.pdf_processor import (
    compute_content_hash,
    extract_pdf,
    make_doc_id,
    validate_upload,
)
from tests.conftest import make_pdf


def test_every_page_is_extracted_with_its_original_number(parsed_document):
    assert parsed_document.page_count == 3
    assert [page.page_number for page in parsed_document.pages] == [1, 2, 3]
    assert "photosynthesis" in parsed_document.pages[0].text.lower()
    assert "mitochondria" in parsed_document.pages[2].text.lower()


def test_blank_page_is_preserved_and_reported(parsed_document):
    blank = parsed_document.pages[1]
    assert blank.page_number == 2
    assert blank.is_empty
    assert parsed_document.empty_pages == (2,)
    assert parsed_document.pages_with_text == 2


def test_metadata_and_size_are_recorded(parsed_document):
    assert parsed_document.doc_name == "biology-notes.pdf"
    assert parsed_document.total_chars > 50
    assert parsed_document.file_size_bytes > 0
    assert len(parsed_document.content_hash) == 64


def test_document_id_is_stable_for_identical_bytes(sample_pdf_bytes):
    first = extract_pdf(sample_pdf_bytes, "a.pdf")
    second = extract_pdf(sample_pdf_bytes, "renamed.pdf")
    assert first.doc_id == second.doc_id
    assert make_doc_id(sample_pdf_bytes) == compute_content_hash(sample_pdf_bytes)[:16]


def test_empty_file_is_rejected():
    with pytest.raises(PDFProcessingError, match="empty"):
        extract_pdf(b"", "empty.pdf")


def test_non_pdf_content_is_rejected():
    with pytest.raises(PDFProcessingError):
        extract_pdf(b"this is plain text, not a pdf", "notes.pdf")


def test_corrupted_pdf_is_rejected():
    with pytest.raises(PDFProcessingError):
        extract_pdf(b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog", "broken.pdf")


def test_document_without_text_is_rejected():
    image_only = make_pdf(["", "", ""])
    with pytest.raises(PDFProcessingError, match="no extractable text"):
        extract_pdf(image_only, "scanned.pdf")


def test_size_limit_is_enforced(sample_pdf_bytes):
    with pytest.raises(PDFProcessingError, match="MB limit"):
        extract_pdf(sample_pdf_bytes, "big.pdf", max_size_mb=0)


def test_validate_upload_rejects_wrong_extension():
    with pytest.raises(PDFProcessingError, match="not a PDF"):
        validate_upload(b"%PDF-1.7 data", "notes.docx")


def test_validate_upload_accepts_a_real_pdf(sample_pdf_bytes):
    validate_upload(sample_pdf_bytes, "ok.pdf", max_size_mb=25)
