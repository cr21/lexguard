"""Sanity checks for the generated fixture PDFs in conftest.py.

If a fixture is wrong, every parser test built on it is meaningless, so check the
fixtures themselves with plain PyMuPDF (no LexGuard code involved).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf
import pytest

from conftest import (
    HEADER_TEXT,
    LEFT_COLUMN,
    NATIVE_PAGES,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    RIGHT_COLUMN,
    SCAN_DPI,
    TITLE_TEXT,
    _build_native,
    _build_scanned,
    footer_text,
    native_body_text,
    paragraph_text,
)
from lexguard.ingestion.metrics import character_error_rate


def _spans(page: pymupdf.Page) -> list[dict[str, object]]:
    return [
        span
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    ]


def _block_containing(page: pymupdf.Page, needle: str) -> pymupdf.Rect:
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        if needle in " ".join(text.split()):
            return pymupdf.Rect(x0, y0, x1, y1)
    raise AssertionError(f"no block contains {needle!r}")


# --------------------------------------------------------------------------- helpers


def test_paragraph_text_undoes_hyphenation() -> None:
    assert paragraph_text(["hold harmless and indem-", "nify Customer"]) == (
        "hold harmless and indemnify Customer"
    )
    assert paragraph_text(["one", "two"]) == "one two"


def test_every_native_page_has_one_hyphenated_break() -> None:
    for heading, first, second in NATIVE_PAGES:
        breaks = [line for line in first + second if line.endswith("-")]
        assert len(breaks) == 1, heading


# --------------------------------------------------------------------------- native


def test_native_pdf_structure(native_pdf: Path) -> None:
    with pymupdf.open(native_pdf) as doc:
        assert doc.page_count == 3
        for number, page in enumerate(doc, start=1):
            assert page.rect == pymupdf.Rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT)
            text = page.get_text()
            assert HEADER_TEXT in text
            assert footer_text(number) in text
            assert page.get_images() == []

            heading = NATIVE_PAGES[number - 1][0]
            heading_spans = [s for s in _spans(page) if s["text"] == heading]
            assert heading_spans, heading
            assert int(heading_spans[0]["flags"]) & 16, "heading must be bold"  # type: ignore[call-overload]


def test_native_pdf_header_on_top_footer_at_bottom(native_pdf: Path) -> None:
    with pymupdf.open(native_pdf) as doc:
        page = doc[0]
        header = _block_containing(page, HEADER_TEXT)
        footer = _block_containing(page, footer_text(1))
        assert header.y1 < 0.1 * PAGE_HEIGHT
        assert footer.y0 > 0.9 * PAGE_HEIGHT


def test_native_pdf_keeps_the_physical_hyphen(native_pdf: Path) -> None:
    """The raw text layer has 'indem-' at a line end; de-hyphenation is the parser's job."""
    with pymupdf.open(native_pdf) as doc:
        lines = doc[0].get_text().splitlines()
    assert "Provider shall defend, hold harmless and indem-" in lines
    assert "indemnify" in native_body_text(1)


# --------------------------------------------------------------------------- two-column


def test_two_column_layout(two_column_pdf: Path) -> None:
    with pymupdf.open(two_column_pdf) as doc:
        assert doc.page_count == 2
        page = doc[0]
        title = _block_containing(page, TITLE_TEXT)
        lefts = [_block_containing(page, t) for t in LEFT_COLUMN]
        rights = [_block_containing(page, t) for t in RIGHT_COLUMN]

    middle = PAGE_WIDTH / 2
    # Title is centred and above both columns.
    assert title.x0 < middle < title.x1
    assert all(title.y1 <= b.y0 for b in lefts + rights)
    # Columns do not overlap horizontally, and sit either side of the middle.
    assert all(b.x1 < middle for b in lefts)
    assert all(b.x0 > middle for b in rights)
    # Clause i of each column shares a baseline, so naive y-sorting interleaves them.
    for left, right in zip(lefts, rights, strict=True):
        assert left.y0 == pytest.approx(right.y0, abs=1.0)


def test_naive_sort_interleaves_columns(two_column_pdf: Path) -> None:
    """The trap the layout code must avoid: sort by (y, x) reads straight across."""
    with pymupdf.open(two_column_pdf) as doc:
        blocks = doc[0].get_text("blocks")
    naive = [" ".join(b[4].split()) for b in sorted(blocks, key=lambda b: (b[1], b[0]))]
    assert naive == [TITLE_TEXT, LEFT_COLUMN[0], RIGHT_COLUMN[0], LEFT_COLUMN[1], RIGHT_COLUMN[1]]


# --------------------------------------------------------------------------- scanned


def test_scanned_pdf_is_image_only(scanned_pdf: Path) -> None:
    with pymupdf.open(scanned_pdf) as doc:
        assert doc.page_count == 3
        assert doc.metadata is not None
        assert "Scanner" in doc.metadata["producer"]
        for page in doc:
            assert page.get_text().strip() == ""
            images = page.get_image_info()
            assert len(images) == 1
            assert pymupdf.Rect(images[0]["bbox"]) == page.rect  # covers the whole page
            # 8.5in x 11in at SCAN_DPI.
            assert (images[0]["width"], images[0]["height"]) == (
                int(8.5 * SCAN_DPI),
                int(11 * SCAN_DPI),
            )


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_scanned_pdf_is_readable_by_ocr(native_pdf: Path, scanned_pdf: Path) -> None:
    """The 'scan' must be hard enough to be realistic but easy enough to OCR well."""
    import pytesseract
    from PIL import Image

    with pymupdf.open(native_pdf) as native, pymupdf.open(scanned_pdf) as scanned:
        for native_page, scanned_page in zip(native, scanned, strict=True):
            reference = native_page.get_text(sort=True)  # top-to-bottom, like OCR
            pix = scanned_page.get_pixmap(dpi=SCAN_DPI)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            ocr_text = pytesseract.image_to_string(image)
            assert character_error_rate(reference, ocr_text) < 0.05, native_page.number


# --------------------------------------------------------------------------- mixed / garbled


def test_mixed_pdf_has_two_native_pages_then_a_scan(mixed_pdf: Path) -> None:
    with pymupdf.open(mixed_pdf) as doc:
        assert doc.page_count == 3
        assert NATIVE_PAGES[0][0] in doc[0].get_text()
        assert NATIVE_PAGES[1][0] in doc[1].get_text()
        assert doc[2].get_text().strip() == ""
        assert len(doc[2].get_images()) == 1


def test_garbled_pdf_extracts_private_use_junk(garbled_pdf: Path) -> None:
    with pymupdf.open(garbled_pdf) as doc:
        assert doc.page_count == 1
        text = doc[0].get_text()
    visible = [c for c in text if not c.isspace()]
    private_use = [c for c in visible if 0xE000 <= ord(c) <= 0xF8FF]
    assert len(visible) > 500, "must have plenty of characters, so char count alone passes"
    assert len(private_use) / len(visible) > 0.9
    assert "Agreement" not in text


# --------------------------------------------------------------------------- determinism


def test_fixtures_are_byte_for_byte_deterministic(tmp_path: Path) -> None:
    """Same bytes on every run: doc_id/caching tests and CI depend on it."""
    first = _build_native(tmp_path / "a.pdf").read_bytes()
    second = _build_native(tmp_path / "b.pdf").read_bytes()
    assert first == second
    scan_a = _build_scanned(tmp_path / "a.pdf", tmp_path / "scan_a.pdf").read_bytes()
    scan_b = _build_scanned(tmp_path / "b.pdf", tmp_path / "scan_b.pdf").read_bytes()
    assert scan_a == scan_b
