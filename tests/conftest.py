"""Shared fixtures. Ingestion fixtures BUILD small PDFs in code instead of reading data/.

Why generate fixtures: data/ is not in Git, so CI cannot see it; generated PDFs are tiny,
deterministic, and you know exactly what text is on them, which makes them ground truth.
Build them with PyMuPDF (``page.insert_textbox`` / ``insert_text``), render to images for
the scanned version, and write image-only PDFs with ``page.insert_image``.

Page geometry shared by every fixture: US Letter (612 x 792 pt), 1 inch side margins.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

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
TITLE_TEXT = "MASTER SERVICES AGREEMENT"

# Page 2 of two_column_pdf: same two-column layout, no title.
LEFT_COLUMN_PAGE_2 = [
    "5. PAYMENT. Customer shall pay each undisputed invoice within thirty days.",
    "6. TAXES. Fees exclude taxes, which Customer pays except taxes on Provider income.",
]
RIGHT_COLUMN_PAGE_2 = [
    "7. CONFIDENTIALITY. Each party shall protect the other party's Confidential Information.",
    "8. NOTICES. Notices must be in writing and delivered to the addresses set out below.",
]

# native_pdf content, one entry per page: (bold heading, paragraph 1, paragraph 2).
# Each paragraph is a list of PHYSICAL lines, exactly as drawn. A line ending in "-"
# continues a hyphenated word on the next line (one per page, as the docstring asks), so
# parsers can be tested on de-hyphenation. Use ``paragraph_text`` for the logical text.
# Lines starting with "By: " get a drawn signature rule after "By:" (a vector line, as in
# real contracts; typed "____" would be dropped by OCR and skew every CER comparison).
NATIVE_PAGES: list[tuple[str, list[str], list[str]]] = [
    (
        "ARTICLE 1. DEFINITIONS",
        [
            "In this Agreement, the following capitalized terms have the meanings set out",
            "below. Headings are for convenience only and do not affect interpretation.",
        ],
        [
            "Provider shall defend, hold harmless and indem-",
            "nify Customer against all third-party claims arising from the Services.",
        ],
    ),
    (
        "ARTICLE 2. TERM AND TERMINATION",
        [
            "This Agreement begins on the Effective Date and continues for three years",
            "unless terminated earlier in accordance with this Article 2.",
        ],
        [
            "Either party may terminate this Agreement for material breach that remains uncor-",
            "rected thirty days after written notice describing the breach in reasonable detail.",
        ],
    ),
    (
        "IN WITNESS WHEREOF",
        [
            "The parties have caused this Agreement to be executed by their duly author-",
            "ized representatives as of the Effective Date.",
        ],
        [
            "By: Name: Jane Smith  Title: Chief Executive Officer",
            "By: Name: John Doe  Title: General Counsel",
        ],
    ),
]
NATIVE_PAGE_COUNT = len(NATIVE_PAGES)

PAGE_WIDTH = 612.0
PAGE_HEIGHT = 792.0
MARGIN = 72.0

SCAN_DPI = 200
SCAN_ROTATION_DEGREES = 1.0
_SCAN_SEED = 20_260_101  # fixed: the "scan" must be identical on every run and in CI


def footer_text(page_number: int, total: int = NATIVE_PAGE_COUNT) -> str:
    """The footer drawn on native_pdf page ``page_number`` (1-based)."""
    return f"Page {page_number} of {total}"


def paragraph_text(lines: list[str]) -> str:
    """Join physical lines into logical text, undoing end-of-line hyphenation."""
    text = ""
    for line in lines:
        if text.endswith("-"):
            text = text[:-1] + line
        elif text:
            text += " " + line
        else:
            text = line
    return text


def native_body_text(page_number: int) -> str:
    """The logical body of native_pdf page ``page_number``: heading + both paragraphs,
    blank-line separated, without header or footer. Ground truth for CER tests."""
    heading, first, second = NATIVE_PAGES[page_number - 1]
    return "\n\n".join([heading, paragraph_text(first), paragraph_text(second)])


# --------------------------------------------------------------------------- builders


def _new_page(doc: pymupdf.Document) -> pymupdf.Page:
    return doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)


def _save(doc: pymupdf.Document, path: Path) -> Path:
    # garbage/deflate give small, deterministic files; no_new_id keeps /ID stable.
    doc.save(path, garbage=4, deflate=True, no_new_id=True)
    doc.close()
    return path


def _insert_wrapped(page: pymupdf.Page, rect: pymupdf.Rect, text: str, **kwargs: object) -> None:
    """insert_textbox, but fail loudly instead of silently dropping text that overflows."""
    spare = page.insert_textbox(rect, text, **kwargs)  # type: ignore[arg-type]
    assert spare >= 0, f"fixture text overflows its box by {-spare:.1f}pt: {text!r}"


_SIGNATURE_PREFIX = "By: "
_SIGNATURE_RULE_LENGTH = 150.0


def _draw_body_line(page: pymupdf.Page, baseline: float, line: str) -> None:
    """Draw one 11pt body line; signature lines get a rule between "By:" and the rest."""
    x = MARGIN
    if line.startswith(_SIGNATURE_PREFIX):
        page.insert_text((x, baseline), _SIGNATURE_PREFIX.strip(), fontsize=11)
        x += pymupdf.get_text_length(_SIGNATURE_PREFIX, fontsize=11)
        page.draw_line((x, baseline + 1), (x + _SIGNATURE_RULE_LENGTH, baseline + 1), width=0.6)
        x += _SIGNATURE_RULE_LENGTH + 8
        line = line[len(_SIGNATURE_PREFIX) :]
    assert x + pymupdf.get_text_length(line, fontsize=11) <= PAGE_WIDTH - MARGIN, line
    page.insert_text((x, baseline), line, fontsize=11, fontname="helv")


def _build_native(path: Path) -> Path:
    doc = pymupdf.open()
    line_height = 15.0
    for number, (heading, first, second) in enumerate(NATIVE_PAGES, start=1):
        page = _new_page(doc)
        # Header: small, at the very top, identical on every page.
        page.insert_text((MARGIN, 40), HEADER_TEXT, fontsize=9, fontname="helv")
        # Footer: centred near the bottom, changes only in the page number.
        footer = footer_text(number)
        width = pymupdf.get_text_length(footer, fontname="helv", fontsize=9)
        page.insert_text(((PAGE_WIDTH - width) / 2, PAGE_HEIGHT - 36), footer, fontsize=9)
        # Bold heading (Helvetica-Bold sets the bold bit, 16, in span flags).
        page.insert_text((MARGIN, 100), heading, fontsize=14, fontname="hebo")
        # Paragraphs drawn line by line so the hyphenated break lands exactly where we say.
        y = 135.0
        for paragraph in (first, second):
            for line in paragraph:
                _draw_body_line(page, y, line)
                y += line_height
            y += line_height  # blank line between paragraphs
    return _save(doc, path)


def _build_two_column(path: Path) -> Path:
    doc = pymupdf.open()
    gutter = 24.0
    column_width = (PAGE_WIDTH - 2 * MARGIN - gutter) / 2
    left_x = MARGIN
    right_x = MARGIN + column_width + gutter
    clause_height = 70.0
    pages = [(LEFT_COLUMN, RIGHT_COLUMN, True), (LEFT_COLUMN_PAGE_2, RIGHT_COLUMN_PAGE_2, False)]
    for left, right, has_title in pages:
        page = _new_page(doc)
        top = 90.0
        if has_title:
            # Full-width, centred title spanning both columns.
            _insert_wrapped(
                page,
                pymupdf.Rect(MARGIN, top - 20, PAGE_WIDTH - MARGIN, top + 10),
                TITLE_TEXT,
                fontsize=16,
                fontname="hebo",
                align=pymupdf.TEXT_ALIGN_CENTER,
            )
            top += 40
        # Clause i of each column starts at the SAME y, so a naive top-to-bottom sort
        # interleaves them (L1, R1, L2, R2) instead of reading down the left column first.
        for i, (left_text, right_text) in enumerate(zip(left, right, strict=True)):
            y = top + i * clause_height
            for x, text in ((left_x, left_text), (right_x, right_text)):
                rect = pymupdf.Rect(x, y, x + column_width, y + clause_height - 10)
                _insert_wrapped(page, rect, text, fontsize=10, fontname="helv")
    return _save(doc, path)


def _scan_page(page: pymupdf.Page, rng: np.random.Generator) -> bytes:
    """Render one page like a cheap office scanner: grey, skewed, noisy, JPEG."""
    pix = page.get_pixmap(dpi=SCAN_DPI, colorspace=pymupdf.csGRAY, alpha=False)
    image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    # Skew about the centre; the corners that rotate in are filled with paper white.
    image = image.rotate(SCAN_ROTATION_DEGREES, resample=Image.Resampling.BICUBIC, fillcolor=255)
    pixels = np.asarray(image, dtype=np.float32)
    pixels += rng.normal(0.0, 8.0, pixels.shape)  # sensor noise
    specks = rng.random(pixels.shape) < 0.0005  # dust
    pixels[specks] = 0.0
    noisy = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
    buffer = io.BytesIO()
    noisy.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


def _build_scanned(source: Path, path: Path) -> Path:
    rng = np.random.default_rng(_SCAN_SEED)
    out = pymupdf.open()
    with pymupdf.open(source) as src:
        for src_page in src:
            image_bytes = _scan_page(src_page, rng)
            page = out.new_page(width=src_page.rect.width, height=src_page.rect.height)
            # Image fills the page exactly: 1 image pixel = 72/SCAN_DPI points.
            page.insert_image(page.rect, stream=image_bytes)
    # Scanner software usually identifies itself here; detection may use it as a hint.
    out.set_metadata({"producer": "LexGuard Test Scanner 1.0"})
    return _save(out, path)


def _build_mixed(native: Path, scanned: Path, path: Path) -> Path:
    out = pymupdf.open()
    with pymupdf.open(native) as native_doc, pymupdf.open(scanned) as scanned_doc:
        out.insert_pdf(native_doc, from_page=0, to_page=1)
        out.insert_pdf(scanned_doc, from_page=2, to_page=2)
    return _save(out, path)


# A /ToUnicode CMap that maps every one-byte code to the Private Use Area (U+E000 + code).
# This is how real "garbled text layer" PDFs happen: the glyphs render correctly on
# screen, but the map from glyphs back to characters is broken, so extraction is junk.
_GARBLING_TO_UNICODE = b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CMapName /LexGuard-Garbled def
/CMapType 2 def
1 begincodespacerange <00> <FF> endcodespacerange
1 beginbfrange <00> <FF> <E000> endbfrange
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"""


def _build_garbled(path: Path) -> Path:
    doc = pymupdf.open()
    page = _new_page(doc)
    body = " ".join([*LEFT_COLUMN, *RIGHT_COLUMN] * 3)  # plenty of characters
    _insert_wrapped(
        page,
        pymupdf.Rect(MARGIN, MARGIN, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - MARGIN),
        body,
        fontsize=11,
        fontname="helv",
    )
    cmap_xref = doc.get_new_xref()
    doc.update_object(cmap_xref, "<<>>")
    doc.update_stream(cmap_xref, _GARBLING_TO_UNICODE)
    for font_xref, *_ in page.get_fonts():
        doc.xref_set_key(font_xref, "ToUnicode", f"{cmap_xref} 0 R")
    return _save(doc, path)


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="session")
def native_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 3-page, single-column, born-digital PDF.

    Every page has HEADER_TEXT at the top and "Page N of 3" at the bottom, a bold
    heading and two paragraphs (one ends with a hyphenated word split over two lines).
    Content is in ``NATIVE_PAGES``; ``native_body_text(n)`` gives page n's ground truth.
    """
    return _build_native(tmp_path_factory.mktemp("pdfs") / "native.pdf")


@pytest.fixture(scope="session")
def two_column_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-page PDF: a full-width title, then LEFT_COLUMN and RIGHT_COLUMN side by side.

    Correct reading order is title, all of LEFT_COLUMN, then all of RIGHT_COLUMN.
    Naive top-to-bottom sorting interleaves them, which the test must catch.
    Page 2 repeats the layout without a title (LEFT_COLUMN_PAGE_2, RIGHT_COLUMN_PAGE_2).
    """
    return _build_two_column(tmp_path_factory.mktemp("pdfs") / "two_column.pdf")


@pytest.fixture(scope="session")
def scanned_pdf(native_pdf: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``native_pdf`` rendered at 200 DPI, slightly rotated (about 1 degree), with light
    noise, saved as an image-only PDF with no text layer."""
    return _build_scanned(native_pdf, tmp_path_factory.mktemp("pdfs") / "scanned.pdf")


@pytest.fixture(scope="session")
def mixed_pdf(
    native_pdf: Path, scanned_pdf: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Pages 1-2 of ``native_pdf`` followed by page 3 of ``scanned_pdf``.

    Models a contract with a scanned signature page: the service must pick NATIVE for
    pages 1-2 and OCR for page 3.
    """
    return _build_mixed(native_pdf, scanned_pdf, tmp_path_factory.mktemp("pdfs") / "mixed.pdf")


@pytest.fixture(scope="session")
def garbled_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A PDF whose text layer is junk: write private-use characters (U+E000 range) so
    extraction returns garbage. Detection must route it to OCR."""
    return _build_garbled(tmp_path_factory.mktemp("pdfs") / "garbled.pdf")
