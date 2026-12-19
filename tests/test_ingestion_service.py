"""End-to-end tests: native, two-column and scanned PDFs all produce the same schema.

The OCR tests need the Tesseract binary. They skip themselves when it is missing, and CI
installs it (see the Day 2 guide), so they do run there.
"""

import pytest

pytestmark = pytest.mark.skip(reason="Day 2: implement lexguard.ingestion.service first")


def test_native_pdf_produces_document() -> None:
    """3 pages, all NATIVE, blocks have bboxes inside the page and reading_order 0..n-1."""


def test_two_column_pdf_produces_document() -> None:
    """Same schema; page 1 has num_columns == 2."""


def test_scanned_pdf_produces_document() -> None:
    """Same schema; pages are OCR, words have confidences, ocr_mean_confidence is set."""


def test_scanned_text_matches_native_text() -> None:
    """CER between scanned_pdf body text and native_pdf body text is below 0.05."""


def test_ocr_bboxes_line_up_with_native_bboxes() -> None:
    """Matching blocks on native and scanned page 1 have IoU above 0.5 (coordinate check)."""


def test_all_three_types_share_one_schema() -> None:
    """The JSON of all three Documents validates against Document.model_json_schema()."""


def test_same_bytes_give_same_doc_id_and_use_cache() -> None:
    """Ingesting the same file twice returns the cached Document without re-parsing."""


def test_non_pdf_bytes_are_rejected() -> None:
    """b'hello' raises UnsupportedFileError."""


def test_corrupt_pdf_is_rejected() -> None:
    """A truncated PDF raises CorruptPdfError, not a PyMuPDF exception."""


def test_page_limit_is_enforced() -> None:
    """IngestionLimits(max_pages=2) on a 3-page PDF raises LimitExceededError."""
