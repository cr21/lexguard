"""Shared fixtures. Ingestion fixtures BUILD small PDFs in code instead of reading data/.

Why generate fixtures: data/ is not in Git, so CI cannot see it; generated PDFs are tiny,
deterministic, and you know exactly what text is on them, which makes them ground truth.
Build them with PyMuPDF (``page.insert_textbox`` / ``insert_text``), render to images for
the scanned version, and write image-only PDFs with ``page.insert_image``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Text placed on the fixtures. Tests compare parser output against these.
LEFT_COLUMN = [
    "1. DEFINITIONS. Capitalized terms have the meanings given in this Section 1.",
    "2. TERM. This Agreement begins on the Effective Date and lasts three years.",
]
RIGHT_COLUMN = [
    "3. ASSIGNMENT. Neither party may assign this Agreement without prior written consent.",
    "4. GOVERNING LAW. This Agreement is governed by the laws of the State of Delaware.",
]
HEADER_TEXT = "CONFIDENTIAL - MASTER SERVICES AGREEMENT"


@pytest.fixture(scope="session")
def native_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 3-page, single-column, born-digital PDF.

    Every page has HEADER_TEXT at the top and "Page N of 3" at the bottom, a bold
    heading and two paragraphs (one ends with a hyphenated word split over two lines).
    """
    raise NotImplementedError


@pytest.fixture(scope="session")
def two_column_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-page PDF: a full-width title, then LEFT_COLUMN and RIGHT_COLUMN side by side.

    Correct reading order is title, all of LEFT_COLUMN, then all of RIGHT_COLUMN.
    Naive top-to-bottom sorting interleaves them, which the test must catch.
    """
    raise NotImplementedError


@pytest.fixture(scope="session")
def scanned_pdf(native_pdf: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``native_pdf`` rendered at 200 DPI, slightly rotated (about 1 degree), with light
    noise, saved as an image-only PDF with no text layer."""
    raise NotImplementedError


@pytest.fixture(scope="session")
def mixed_pdf(
    native_pdf: Path, scanned_pdf: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Pages 1-2 of ``native_pdf`` followed by page 3 of ``scanned_pdf``.

    Models a contract with a scanned signature page: the service must pick NATIVE for
    pages 1-2 and OCR for page 3.
    """
    raise NotImplementedError


@pytest.fixture(scope="session")
def garbled_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A PDF whose text layer is junk: write private-use characters (U+E000 range) so
    extraction returns garbage. Detection must route it to OCR."""
    raise NotImplementedError
