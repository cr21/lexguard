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


def _draw_furniture(page: pymupdf.Page, number: int, total: int) -> None:
    """Draw the running header and the "Page N of M" footer."""
    # Header: small, at the very top, identical on every page.
    page.insert_text((MARGIN, 40), HEADER_TEXT, fontsize=9, fontname="helv")
    # Footer: centred near the bottom, changes only in the page number.
    footer = footer_text(number, total)
    width = pymupdf.get_text_length(footer, fontname="helv", fontsize=9)
    page.insert_text(((PAGE_WIDTH - width) / 2, PAGE_HEIGHT - 36), footer, fontsize=9)


def _draw_body_line(
    page: pymupdf.Page, baseline: float, line: str, *, indent: float = 0.0, fontname: str = "helv"
) -> None:
    """Draw one 11pt body line; signature lines get a rule between "By:" and the rest."""
    x = MARGIN + indent
    if line.startswith(_SIGNATURE_PREFIX):
        page.insert_text((x, baseline), _SIGNATURE_PREFIX.strip(), fontsize=11)
        x += pymupdf.get_text_length(_SIGNATURE_PREFIX, fontsize=11)
        page.draw_line((x, baseline + 1), (x + _SIGNATURE_RULE_LENGTH, baseline + 1), width=0.6)
        x += _SIGNATURE_RULE_LENGTH + 8
        line = line[len(_SIGNATURE_PREFIX) :]
    width = pymupdf.get_text_length(line, fontname=fontname, fontsize=11)
    assert x + width <= PAGE_WIDTH - MARGIN, line
    page.insert_text((x, baseline), line, fontsize=11, fontname=fontname)


def _build_native(path: Path) -> Path:
    doc = pymupdf.open()
    line_height = 15.0
    for number, (heading, first, second) in enumerate(NATIVE_PAGES, start=1):
        page = _new_page(doc)
        _draw_furniture(page, number, NATIVE_PAGE_COUNT)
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


def _build_nested_clauses(path: Path) -> Path:
    doc = pymupdf.open()
    line_height = 14.0
    # The parser splits unnumbered paragraphs by the gap alone, so leave a full blank line.
    paragraph_gap = 14.0
    indent = 24.0
    body_bottom = PAGE_HEIGHT - 84  # Well clear of the footer band.
    for number, entries in enumerate(NESTED_CLAUSES_PAGES, start=1):
        page = _new_page(doc)
        _draw_furniture(page, number, len(NESTED_CLAUSES_PAGES))
        y = 100.0
        for depth, is_bold, lines in entries:
            for line in lines:
                assert y <= body_bottom, f"page {number} is too long at: {line!r}"
                _draw_body_line(
                    page, y, line, indent=depth * indent, fontname="hebo" if is_bold else "helv"
                )
                y += line_height
            y += paragraph_gap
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


# --- Day 3 fixtures ----------------------------------------------------------------------

# Rows of the fee schedule (header first). Tests compare to_records() against these.
FEE_HEADER = ["Service", "Tier", "Fees (USD) / Monthly", "Fees (USD) / Annual"]
FEE_ROWS = [
    ["Platform licence", "Standard", "1,200", "13,200"],
    ["Platform licence", "Premium", "2,500", "27,500"],
    ["Support", "Business hours", "300", "3,300"],
    ["Support", "24x7", "900", "9,900"],
    ["Onboarding", "One-time", "-", "5,000"],
]

# The clause tree nested_clauses_pdf must produce: (path, title), in document order.
EXPECTED_OUTLINE = [
    ("Preamble", None),
    ("Recitals", None),
    ("1", "Definitions"),
    ("2", "Term"),
    ("3", "Termination"),
    ("3.1", "Termination for Convenience"),
    ("3.2", "Termination for Cause"),
    ("3.2(a)", None),
    ("3.2(b)", None),
    ("3.2(b)(i)", None),
    ("3.2(b)(ii)", None),
    ("Signatures", None),
    ("Exhibit A", "Service Levels"),
    ("Exhibit A > 1", "Availability"),
    ("Exhibit A > 2", "Service Credits"),
]

# nested_clauses_pdf content, one list per page: (nesting depth, is bold, physical lines).
# Each entry becomes one parsed block (two for a "By:" line, split at the signature rule),
# so two rules apply when editing the text:
#   * no line after an entry's first may open with a clause number: the parser would start
#     a new block there ("Section 3.2" in clause 2 is deliberately mid-line);
#   * the last entry of page 1 and the first of page 2 are one sentence: clause 3.2(b).
NESTED_CLAUSES_PAGES: list[list[tuple[int, bool, list[str]]]] = [
    [
        (0, True, [TITLE_TEXT]),
        (
            0,
            False,
            [
                "This Master Services Agreement is entered into between Acme Cloud, Inc.",
                '("Provider") and Birch Retail LLC ("Customer").',
            ],
        ),
        (
            0,
            False,
            [
                "WHEREAS, Provider offers hosted software and related support services to",
                "business customers; and",
            ],
        ),
        (
            0,
            False,
            ["WHEREAS, Customer wishes to purchase those services on the terms set out below."],
        ),
        (0, True, ["1. Definitions"]),
        (
            0,
            False,
            [
                '"Affiliate" means any entity that controls, is controlled by, or is under common',
                "control with a party.",
            ],
        ),
        (
            0,
            False,
            [
                'The parties sign this Agreement on January 15, 2026 (the "Effective Date"), and',
                "every period in it is counted from that day.",
            ],
        ),
        (0, True, ["2. Term"]),
        (
            0,
            False,
            [
                "This Agreement begins on the Effective Date and continues for three years unless",
                "it is ended earlier as set forth in Section 3.2 or by mutual written agreement.",
            ],
        ),
        (0, True, ["3. Termination"]),
        (
            0,
            False,
            [
                "3.1 Termination for Convenience. Customer may terminate this Agreement at any",
                "time by giving Provider ninety days' written notice.",
            ],
        ),
        (
            0,
            False,
            [
                "3.2 Termination for Cause. Either party may terminate this Agreement with",
                "immediate effect by written notice if:",
            ],
        ),
        (
            1,
            False,
            [
                "(a) the other party materially breaches this Agreement and does not cure the",
                "breach within thirty days after written notice; or",
            ],
        ),
        (
            1,
            False,
            [
                "(b) the other party becomes insolvent, makes an assignment for the benefit of",
                "creditors, or becomes the subject of a bankruptcy petition that is not",
            ],
        ),
    ],
    [
        (
            1,
            False,
            [
                "dismissed within sixty days after filing, in which case the terminating party",
                "must:",
            ],
        ),
        (
            2,
            False,
            [
                "(i) deliver written notice of termination to the other party and to any",
                "court-appointed trustee; and",
            ],
        ),
        (
            2,
            False,
            [
                "(ii) return or destroy all Confidential Information of the other party within",
                "thirty days after the termination date.",
            ],
        ),
        (
            0,
            False,
            [
                "IN WITNESS WHEREOF, the parties have caused this Agreement to be executed by",
                "their duly authorized representatives as of the Effective Date.",
            ],
        ),
        (0, False, ["By: Name: Jane Smith  Title: Chief Executive Officer"]),
        (0, False, ["By: Name: John Doe  Title: General Counsel"]),
    ],
    [
        (0, True, ["EXHIBIT A - Service Levels"]),
        (
            0,
            False,
            [
                "1. Availability. Provider shall make the Services available at least 99.9% of the",
                "time in each calendar month, excluding scheduled maintenance.",
            ],
        ),
        (
            0,
            False,
            [
                "2. Service Credits. If Provider misses the availability target in a month,",
                "Customer receives a credit of five percent of the fees paid for that month.",
            ],
        ),
    ],
]


@pytest.fixture(scope="session")
def fee_schedule_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 3-page native PDF built in code.

    Page 1: a short clause, then the caption 'Schedule A - Fees' and a RULED table
    (draw cell borders with ``page.draw_rect``) with FEE_HEADER as a two-row grouped header
    ('Fees (USD)' merged over 'Monthly' and 'Annual'), then the first 3 of FEE_ROWS, ending
    near the bottom of the page.
    Page 2: the remaining FEE_ROWS at the top of the page, header repeated (a table that
    continues across the page break).
    Page 3: a signature block laid out as a 2x3 grid ('By:', 'Name:', 'Title:' under each
    party) that must NOT be accepted as a table.
    """
    raise NotImplementedError


@pytest.fixture(scope="session")
def nested_clauses_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 3-page native contract whose clause tree is exactly EXPECTED_OUTLINE.

    Include: a title and parties (Preamble); two WHEREAS paragraphs (Recitals);
    '1. Definitions' with '"Affiliate" means ...' and an inline '(the "Effective Date")';
    '3.2 Termination for Cause.' with a lead-in sentence ending in a colon, then (a), (b),
    and under (b) the items (i) and (ii); clause 3.2(b) must start on page 1 and continue
    on page 2; a sentence in 2 containing 'as set forth in Section 3.2' (a cross-reference);
    'IN WITNESS WHEREOF' and signature lines; 'EXHIBIT A - Service Levels' on page 3
    with its own '1.' and '2.'. Use the same header/footer helpers as native_pdf.
    The text is in ``NESTED_CLAUSES_PAGES``.
    """
    return _build_nested_clauses(tmp_path_factory.mktemp("pdfs") / "nested_clauses.pdf")
