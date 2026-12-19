"""Tests for per-page native/OCR detection."""

import pytest

pytestmark = pytest.mark.skip(reason="Day 2: implement lexguard.ingestion.detection first")


def test_garbage_ratio_of_clean_text_is_zero() -> None:
    """Normal contract text scores 0.0."""


def test_garbage_ratio_counts_cid_runs_and_private_use() -> None:
    """'(cid:12)(cid:7)' and U+E000 characters push the ratio above the threshold."""


def test_native_page_is_classified_native() -> None:
    """Signals from native_pdf page 1 -> NATIVE, with no OCR reasons."""


def test_scanned_page_is_classified_ocr() -> None:
    """Signals from scanned_pdf page 1 -> OCR; reasons mention char_count and image_coverage."""


def test_garbled_text_layer_is_classified_ocr() -> None:
    """garbled_pdf has plenty of characters but they are junk -> OCR."""


def test_mixed_pdf_is_decided_per_page() -> None:
    """mixed_pdf -> [NATIVE, NATIVE, OCR]."""
