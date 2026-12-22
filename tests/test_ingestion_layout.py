"""Tests for headers and footers, columns and reading order."""

import itertools
from pathlib import Path
from statistics import median

import pytest

from conftest import (
    HEADER_TEXT,
    LEFT_COLUMN,
    LEFT_COLUMN_PAGE_2,
    NATIVE_PAGE_COUNT,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    RIGHT_COLUMN,
    RIGHT_COLUMN_PAGE_2,
    TITLE_TEXT,
)
from lexguard.ingestion.backend import PyMuPDFBackend
from lexguard.ingestion.layout import (
    LayoutConfig,
    assign_columns,
    body_font_size,
    classify_block_type,
    detect_columns,
    furniture_signature,
    mark_headers_and_footers,
    merge_bboxes,
    reading_order,
)
from lexguard.ingestion.metrics import reading_order_agreement
from lexguard.ingestion.native import group_lines_into_blocks, group_spans_into_lines
from lexguard.ingestion.schema import BBox, Block, BlockType, ExtractionMethod, Page

# US Letter with the default 8% bands: header band is y <= 63.36, footer band y >= 728.64.
TOP = (30.0, 42.0)  # Inside the header band.
BODY = (300.0, 315.0)  # Middle of the page.
BOTTOM = (746.0, 758.0)  # Inside the footer band.


# ---------------------------------------------------------------------------- helpers


def _block(text: str, y: tuple[float, float], page_number: int = 1, index: int = 0) -> Block:
    return Block(
        block_id=f"doc_test0000-p{page_number}-b{index}",
        page_number=page_number,
        block_type=BlockType.PARAGRAPH,
        text=text,
        bbox=BBox(x0=72.0, y0=y[0], x1=300.0, y1=y[1]),
        reading_order=index,
        method=ExtractionMethod.NATIVE,
    )


def _page(
    page_number: int,
    items: list[tuple[str, tuple[float, float]]],
    height: float = PAGE_HEIGHT,
) -> Page:
    return Page(
        page_number=page_number,
        width=PAGE_WIDTH,
        height=height,
        method=ExtractionMethod.NATIVE,
        blocks=[_block(text, y, page_number, i) for i, (text, y) in enumerate(items)],
    )


def _contract(n_pages: int, header: str = "Acme Corp - Confidential") -> list[Page]:
    """n pages, each with a running header, one body clause and a 'Page N of n' footer."""
    return [
        _page(
            p,
            [
                (header, TOP),
                (f"{p}. Clause number {p} says something binding.", BODY),
                (f"Page {p} of {n_pages}", BOTTOM),
            ],
        )
        for p in range(1, n_pages + 1)
    ]


def _types(page: Page) -> list[BlockType]:
    return [b.block_type for b in page.blocks]


def _native_pages(pdf: Path) -> list[Page]:
    """Real blocks from the native parser, without the rest of the service."""
    pages: list[Page] = []
    with PyMuPDFBackend(pdf.read_bytes()) as backend:
        for n in range(1, backend.page_count + 1):
            info = backend.page_info(n)
            drafts = group_lines_into_blocks(group_spans_into_lines(backend.spans(n)))
            blocks = [
                Block(
                    block_id=f"doc_test0000-p{n}-b{i}",
                    page_number=n,
                    block_type=BlockType.PARAGRAPH,
                    text=d.text,
                    bbox=d.bbox,
                    reading_order=i,
                    method=ExtractionMethod.NATIVE,
                    font_size=median(line.font_size for line in d.lines),
                    is_bold=sum(line.is_bold for line in d.lines) > len(d.lines) / 2,
                )
                for i, d in enumerate(drafts)
            ]
            pages.append(
                Page(
                    page_number=n,
                    width=info.width,
                    height=info.height,
                    method=ExtractionMethod.NATIVE,
                    blocks=blocks,
                )
            )
    return pages


# ---------------------------------------------------------------- furniture_signature


def test_furniture_signature_ignores_page_numbers() -> None:
    """'Page 3 of 12' and 'Page 4 of 12' have the same signature."""
    assert furniture_signature("Page 3 of 12") == furniture_signature("Page 4 of 12")
    assert furniture_signature("Page 3 of 12") == "page # of #"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  CONFIDENTIAL \n\t Draft  ", "confidential draft"),  # case + whitespace
        ("Page 7", "page #"),
        ("- 12 -", "- # -"),
        ("3/12", "#/#"),
        ("Page iv", "page #"),  # Roman numerals count as digits ...
        ("Page XII", "page #"),  # ... in either case.
        ("Version 2024-01", "version #-#"),
        ("Master Services Agreement", "master services agreement"),  # untouched words
        ("Civil liability", "civil liability"),  # roman letters inside a word stay
        ("Page 3of12", "page #of#"),  # every digit run, even touching letters
        ("v2 draft", "v# draft"),
        ("Confidential - Page iv of xii", "confidential - page # of #"),
        ("- iv -", "- # -"),
        ("iv / xii", "# / #"),
        # Outside a page-number position, Roman-looking words are just words.
        ("I agree", "i agree"),
        ("Mix of terms", "mix of terms"),
        ("Exhibit C", "exhibit c"),
        ("Schedule D - Pricing", "schedule d - pricing"),
    ],
)
def test_furniture_signature_normalises(text: str, expected: str) -> None:
    assert furniture_signature(text) == expected


def test_furniture_signature_of_blank_text_is_empty() -> None:
    assert furniture_signature("   \n ") == ""


def test_different_exhibits_keep_different_signatures() -> None:
    """'Exhibit C' and 'Exhibit D' headers are different text, not page numbers."""
    assert furniture_signature("Exhibit C") != furniture_signature("Exhibit D")


def test_roman_and_arabic_page_numbers_share_a_signature() -> None:
    """Front matter numbered i, ii, iii matches body pages numbered 1, 2, 3."""
    assert furniture_signature("Page ii") == furniture_signature("Page 2")


# ----------------------------------------------------------- mark_headers_and_footers


def test_repeated_header_and_page_numbers_are_marked() -> None:
    """A running header and 'Page N of M' are furniture on every page; body is not."""
    pages = _contract(3)
    mark_headers_and_footers(pages, LayoutConfig())
    for page in pages:
        assert _types(page) == [BlockType.HEADER, BlockType.PARAGRAPH, BlockType.FOOTER]


def test_native_fixture_header_and_footer_are_marked(native_pdf: Path) -> None:
    """On native_pdf, HEADER_TEXT is HEADER and 'Page N of 3' is FOOTER on every page."""
    pages = _native_pages(native_pdf)
    assert len(pages) == NATIVE_PAGE_COUNT
    mark_headers_and_footers(pages, LayoutConfig())
    for page in pages:
        by_text = {b.text: b.block_type for b in page.blocks}
        assert by_text[HEADER_TEXT] == BlockType.HEADER
        assert by_text[f"Page {page.page_number} of {NATIVE_PAGE_COUNT}"] == BlockType.FOOTER
        body = [b for b in page.blocks if b.text not in (HEADER_TEXT,) and "Page " not in b.text]
        assert body, "the page should have body blocks"
        assert all(b.block_type == BlockType.PARAGRAPH for b in body)


def _two_line_header_contract() -> list[Page]:
    """3 pages whose running header (y 40-70) crosses the 8% line at 63.36 pt."""
    return [
        _page(
            p,
            [
                ("Acme Corp - Confidential Subject to NDA", (40.0, 70.0)),
                ("Body text of the page.", BODY),
                (f"Page {p} of 3", BOTTOM),
            ],
        )
        for p in (1, 2, 3)
    ]


def test_header_crossing_the_band_edge_is_marked() -> None:
    """The band test uses the block centre (55 pt), so a header 7 pt over the line counts."""
    pages = _two_line_header_contract()
    mark_headers_and_footers(pages, LayoutConfig())
    for page in pages:
        assert _types(page) == [BlockType.HEADER, BlockType.PARAGRAPH, BlockType.FOOTER]


def test_one_off_title_straddling_the_band_is_not_marked() -> None:
    """Centre in the band is not enough: a title seen on one page only is not furniture."""
    pages = _two_line_header_contract()
    pages[0].blocks.insert(0, _block(TITLE_TEXT, (48.0, 72.0), 1, 9))  # centre 60 pt
    mark_headers_and_footers(pages, LayoutConfig())
    assert pages[0].blocks[0].block_type == BlockType.PARAGRAPH
    assert pages[0].blocks[1].block_type == BlockType.HEADER


def test_title_on_first_page_is_not_marked_header() -> None:
    """A title that appears once, near the top of page 1, stays a TITLE/HEADING."""
    pages = _contract(3)
    pages[0].blocks.insert(0, _block(TITLE_TEXT, (45.0, 60.0), 1, 99))
    mark_headers_and_footers(pages, LayoutConfig())
    title = next(b for b in pages[0].blocks if b.text == TITLE_TEXT)
    assert title.block_type == BlockType.PARAGRAPH


def test_clause_near_the_top_of_one_page_is_not_marked() -> None:
    pages = _contract(4)
    pages[2].blocks.append(_block("7.1 Termination for convenience.", (48.0, 60.0), 3, 9))
    mark_headers_and_footers(pages, LayoutConfig())
    assert pages[2].blocks[-1].block_type == BlockType.PARAGRAPH


def test_repeat_share_threshold() -> None:
    """With min_repeat_share=0.5: on 1 of 4 pages -> not furniture, on 2 of 4 -> furniture."""
    once = [_page(p, [("Draft for discussion", TOP)] if p == 1 else []) for p in range(1, 5)]
    mark_headers_and_footers(once, LayoutConfig())
    assert once[0].blocks[0].block_type == BlockType.PARAGRAPH

    twice = [_page(p, [("Draft for discussion", TOP)] if p <= 2 else []) for p in range(1, 5)]
    mark_headers_and_footers(twice, LayoutConfig())
    assert twice[0].blocks[0].block_type == BlockType.HEADER
    assert twice[1].blocks[0].block_type == BlockType.HEADER


def test_repeats_count_pages_not_blocks() -> None:
    """The same text twice on ONE page is still one page out of four."""
    pages = [
        _page(1, [("Exhibit list", TOP), ("Exhibit list", (44.0, 56.0))]),
        *[_page(p, []) for p in range(2, 5)],
    ]
    mark_headers_and_footers(pages, LayoutConfig())
    assert _types(pages[0]) == [BlockType.PARAGRAPH, BlockType.PARAGRAPH]


def test_header_text_in_the_body_is_not_marked() -> None:
    """Repetition only counts inside the band: the same words mid-page stay body text."""
    pages = _contract(3)
    pages[1].blocks.append(_block("Acme Corp - Confidential", BODY, 2, 9))
    mark_headers_and_footers(pages, LayoutConfig())
    assert pages[1].blocks[-1].block_type == BlockType.PARAGRAPH


@pytest.mark.parametrize("n_pages", [1, 2])
def test_short_documents_only_mark_lone_page_numbers(n_pages: int) -> None:
    """With one or two pages, a repeated header is not trusted; page numbers still are."""
    pages = _contract(n_pages)
    mark_headers_and_footers(pages, LayoutConfig())
    for page in pages:
        assert _types(page) == [BlockType.PARAGRAPH, BlockType.PARAGRAPH, BlockType.FOOTER]


@pytest.mark.parametrize("number", ["7", "- 7 -", "Page 7", "vii", "7 / 9"])
def test_lone_page_number_in_footer_band_is_footer(number: str) -> None:
    pages = [_page(1, [("Body text of the only page.", BODY), (number, BOTTOM)])]
    mark_headers_and_footers(pages, LayoutConfig())
    assert _types(pages[0]) == [BlockType.PARAGRAPH, BlockType.FOOTER]


def test_lone_number_outside_the_footer_band_is_not_footer() -> None:
    pages = [_page(1, [("7", BODY)])]
    mark_headers_and_footers(pages, LayoutConfig())
    assert pages[0].blocks[0].block_type == BlockType.PARAGRAPH


def test_unique_footer_text_is_not_marked() -> None:
    """A one-off note in the footer band is not furniture unless it is a page number."""
    pages = _contract(3)
    pages[0].blocks.append(_block("Signed copy on file with Legal.", (732.0, 742.0), 1, 9))
    mark_headers_and_footers(pages, LayoutConfig())
    assert pages[0].blocks[-1].block_type == BlockType.PARAGRAPH


def test_bands_scale_with_each_page_height() -> None:
    """A legal-size page (1008 pt) has its footer band lower than a letter page."""
    legal_footer = (950.0, 962.0)  # In legal's footer band, below letter's page bottom.
    pages = [
        _page(1, [("Acme", TOP), ("Page 1 of 3", BOTTOM)]),
        _page(2, [("Acme", TOP), ("Page 2 of 3", legal_footer)], height=1008.0),
        _page(3, [("Acme", TOP), ("Page 3 of 3", (760.0, 772.0))], height=1008.0),
    ]
    mark_headers_and_footers(pages, LayoutConfig())
    assert pages[1].blocks[1].block_type == BlockType.FOOTER
    # y=760 is inside letter's footer band but in the BODY of a legal page.
    assert pages[2].blocks[1].block_type == BlockType.PARAGRAPH


def test_custom_config_changes_the_threshold() -> None:
    pages = [_page(p, [("Draft", TOP)] if p <= 2 else []) for p in range(1, 5)]
    mark_headers_and_footers(pages, LayoutConfig(min_repeat_share=0.75))
    assert pages[0].blocks[0].block_type == BlockType.PARAGRAPH


def test_empty_input_and_idempotence() -> None:
    mark_headers_and_footers([], LayoutConfig())  # must not raise
    pages = _contract(3)
    mark_headers_and_footers(pages, LayoutConfig())
    first = [_types(p) for p in pages]
    mark_headers_and_footers(pages, LayoutConfig())
    assert [_types(p) for p in pages] == first


def test_config_is_optional() -> None:
    """Like every other layout function, the config defaults to LayoutConfig()."""
    pages = _contract(3)
    mark_headers_and_footers(pages)
    assert _types(pages[0])[0] == BlockType.HEADER


# --------------------------------------------------------------------- not yet written


# ------------------------------------------------------------------------ detect_columns


def _box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    text: str = "Some clause text.",
    block_type: BlockType = BlockType.PARAGRAPH,
    *,
    hidden: bool = False,
) -> Block:
    return Block(
        block_id="doc_test0000-p1-b0",
        page_number=1,
        block_type=block_type,
        text=text,
        bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
        reading_order=0,
        method=ExtractionMethod.NATIVE,
        is_hidden_text=hidden,
    )


def _columns(
    x_ranges: list[tuple[float, float]], rows: int = 4, row_h: float = 40.0
) -> list[Block]:
    """``rows`` clauses per column, side by side, each row_h tall with a 10 pt gap."""
    return [
        _box(x0, 100 + r * (row_h + 10), x1, 100 + r * (row_h + 10) + row_h)
        for r in range(rows)
        for x0, x1 in x_ranges
    ]


def _gutter(columns: list[tuple[float, float]]) -> tuple[float, float]:
    assert len(columns) == 2, columns
    return columns[0][1], columns[1][0]


def test_two_columns_are_detected(two_column_pdf: Path) -> None:
    """two_column_pdf: both pages have 2 columns; the centred title does not hide the gutter."""
    for page in _native_pages(two_column_pdf):
        columns = detect_columns(page.blocks, page.width)
        gutter_start, gutter_end = _gutter(columns)
        # Fixture: columns are 222 pt wide from x=72, with a 24 pt gutter at 294..318.
        assert 270 < gutter_start <= 294
        assert gutter_end == pytest.approx(318, abs=1)
        assert columns[0][0] == pytest.approx(72, abs=1)
        assert columns[1][1] <= PAGE_WIDTH - 72 + 1


def test_native_pages_are_single_column(native_pdf: Path) -> None:
    """Headings, a signature line and a centred page number must not invent a gutter."""
    for page in _native_pages(native_pdf):
        assert len(detect_columns(page.blocks, page.width)) == 1


def test_no_blocks_gives_the_whole_page() -> None:
    assert detect_columns([], PAGE_WIDTH) == [(0.0, PAGE_WIDTH)]


def test_single_column_range_is_the_text_extent() -> None:
    blocks = [_box(72, 100, 540, 160), _box(72, 170, 300, 185, "1. HEADING")]
    assert detect_columns(blocks, PAGE_WIDTH) == [(72, 540)]


def test_three_columns() -> None:
    columns = detect_columns(_columns([(72, 220), (240, 380), (400, 540)]), PAGE_WIDTH)
    assert columns == [(72, 220), (240, 380), (400, 540)]


def test_columns_are_left_to_right_and_do_not_overlap() -> None:
    columns = detect_columns(_columns([(72, 290), (320, 540)]), PAGE_WIDTH)
    assert columns == sorted(columns)
    assert all(a[1] < b[0] for a, b in itertools.pairwise(columns))


def test_full_width_blocks_do_not_close_the_gutter() -> None:
    """A full-width clause between the two-column sections spans the gutter; ignore it."""
    blocks = [*_columns([(72, 290), (320, 540)]), _box(72, 320, 540, 360)]
    assert _gutter(detect_columns(blocks, PAGE_WIDTH)) == (290, 320)


def test_short_centred_heading_over_the_gutter_is_tolerated() -> None:
    """'ARTICLE 4' centred over a long gutter barely covers it, so the gutter survives."""
    blocks = [*_columns([(72, 290), (320, 540)], rows=6), _box(260, 60, 350, 75, "ARTICLE 4")]
    assert _gutter(detect_columns(blocks, PAGE_WIDTH)) == (290, 320)


def test_gutter_narrower_than_min_gap_is_ignored() -> None:
    blocks = _columns([(72, 300), (310, 540)])  # 10 pt gap < 18 pt
    assert len(detect_columns(blocks, PAGE_WIDTH)) == 1
    assert len(detect_columns(blocks, PAGE_WIDTH, LayoutConfig(min_column_gap=8))) == 2


def test_left_and_right_text_on_one_line_is_not_two_columns() -> None:
    """'Acme Corp' left and 'Dated: 1 May 2025' right share a 12 pt line: not columns."""
    blocks = [
        _box(72, 60, 200, 72, "Acme Corp"),
        _box(400, 60, 540, 72, "Dated: 1 May 2025"),
        _box(72, 100, 540, 400),  # the single-column body
    ]
    assert len(detect_columns(blocks, PAGE_WIDTH)) == 1


def test_heading_and_right_aligned_text_on_different_lines_are_not_columns() -> None:
    blocks = [
        _box(72, 100, 220, 140, "1. DEFINITIONS"),
        _box(380, 200, 540, 240, "Initials: ____"),
        _box(72, 300, 540, 500),
    ]
    assert len(detect_columns(blocks, PAGE_WIDTH)) == 1


def test_min_column_overlap_is_configurable() -> None:
    blocks = _columns([(72, 290), (320, 540)], rows=1, row_h=24)  # only 24 pt side by side
    assert len(detect_columns(blocks, PAGE_WIDTH)) == 1
    assert len(detect_columns(blocks, PAGE_WIDTH, LayoutConfig(min_column_overlap=20))) == 2


def test_furniture_and_hidden_text_are_ignored() -> None:
    """Side-by-side HEADER blocks or invisible text must not create columns."""
    single = [_box(72, 100, 540, 600)]
    header_pair = [
        _box(72, 20, 250, 60, "Acme", BlockType.HEADER),
        _box(350, 20, 540, 60, "Confidential", BlockType.HEADER),
    ]
    hidden_pair = [_box(72, 620, 250, 700, hidden=True), _box(350, 620, 540, 700, hidden=True)]
    assert len(detect_columns(single + header_pair + hidden_pair, PAGE_WIDTH)) == 1
    unmarked = [b.model_copy(update={"block_type": BlockType.PARAGRAPH}) for b in header_pair]
    assert len(detect_columns(unmarked, PAGE_WIDTH)) == 2


# ------------------------------------------------------------------------ assign_columns

TWO = [(72.0, 290.0), (320.0, 540.0)]
THREE = [(72.0, 220.0), (240.0, 380.0), (400.0, 540.0)]


def _column(x0: float, x1: float, columns: list[tuple[float, float]]) -> int | None:
    block = _box(x0, 100, x1, 120)
    assign_columns([block], columns)
    return block.column


def _norm(text: str) -> str:
    return " ".join(text.split())


def test_full_width_title_has_no_column(two_column_pdf: Path) -> None:
    """two_column_pdf page 1: the centred title is None, clauses are 0 (left) and 1 (right)."""
    page = _native_pages(two_column_pdf)[0]
    assign_columns(page.blocks, detect_columns(page.blocks, page.width))
    by_text = {_norm(b.text): b.column for b in page.blocks}
    assert by_text[TITLE_TEXT] is None
    for text in LEFT_COLUMN:
        assert by_text[_norm(text)] == 0
    for text in RIGHT_COLUMN:
        assert by_text[_norm(text)] == 1


def test_single_column_page_puts_everything_in_column_zero(native_pdf: Path) -> None:
    for page in _native_pages(native_pdf):
        assign_columns(page.blocks, detect_columns(page.blocks, page.width))
        assert {b.column for b in page.blocks} == {0}


@pytest.mark.parametrize(
    ("x0", "x1", "expected"),
    [
        (72, 290, 0),  # exactly the left column
        (320, 540, 1),  # exactly the right column
        (100, 200, 0),  # a short line inside the left column
        (72, 540, None),  # full-width clause
        (250, 360, None),  # centred heading straddling the gutter
        (72, 325, 0),  # ragged line poking 5 pt into the right column: still left
        (295, 315, None),  # sits only in the gutter
        (20, 60, 0),  # margin note left of the text
        (560, 600, 1),  # margin note right of the text
        (150, 150, 0),  # zero-width box, placed by its centre
    ],
)
def test_two_column_assignment(x0: float, x1: float, expected: int | None) -> None:
    assert _column(x0, x1, TWO) == expected


@pytest.mark.parametrize(
    ("x0", "x1", "expected"),
    [
        (72, 220, 0),
        (240, 380, 1),
        (400, 540, 2),
        (240, 540, None),  # spans columns 1 and 2
        (72, 380, None),  # spans columns 0 and 1
    ],
)
def test_three_column_assignment(x0: float, x1: float, expected: int | None) -> None:
    assert _column(x0, x1, THREE) == expected


def test_one_column_takes_every_block_even_full_width() -> None:
    assert _column(72, 540, [(72.0, 540.0)]) == 0
    assert _column(200, 260, [(72.0, 540.0)]) == 0


def test_no_columns_gives_none() -> None:
    assert _column(72, 540, []) is None


def test_assign_is_in_place_and_overwrites() -> None:
    blocks = [_box(72, 100, 290, 120), _box(320, 100, 540, 120)]
    blocks[0].column = 5
    assert assign_columns(blocks, TWO) is None  # type: ignore[func-returns-value]
    assert [b.column for b in blocks] == [0, 1]
    assign_columns(blocks, [(72.0, 540.0)])
    assert [b.column for b in blocks] == [0, 0]


# ------------------------------------------------------------------------- reading_order


def _named(name: str, x0: float, y0: float, x1: float, y1: float, **update: object) -> Block:
    return _box(x0, y0, x1, y1, name).model_copy(update=update)


def _read(blocks: list[Block]) -> list[str]:
    return [b.text for b in reading_order(blocks, PAGE_WIDTH, PAGE_HEIGHT)]


def _rows(prefix: str, y0: float, rows: int, columns: list[tuple[float, float]]) -> list[Block]:
    """Clauses side by side: f"{prefix}{column letter}{row}", rows 40 pt tall, 10 pt apart."""
    return [
        _named(f"{prefix}{'LMR'[c] if len(columns) == 3 else 'LR'[c]}{r}", x0, y, x1, y + 40)
        for r in range(rows)
        for c, (x0, x1) in enumerate(columns)
        for y in [y0 + r * 50]
    ]


def test_two_column_reading_order(two_column_pdf: Path) -> None:
    """Order is title, LEFT_COLUMN..., RIGHT_COLUMN...; reading_order_agreement == 1.0."""
    expected_pages = [
        [TITLE_TEXT, *LEFT_COLUMN, *RIGHT_COLUMN],
        [*LEFT_COLUMN_PAGE_2, *RIGHT_COLUMN_PAGE_2],
    ]
    for page, expected in zip(_native_pages(two_column_pdf), expected_pages, strict=True):
        ordered = reading_order(page.blocks, page.width, page.height)
        texts = [_norm(b.text) for b in ordered]
        assert texts == [_norm(t) for t in expected]
        assert reading_order_agreement(expected, texts) == 1.0


def test_naive_top_to_bottom_sort_would_interleave(two_column_pdf: Path) -> None:
    """Guards the fixture: plain y-sorting scores below 1.0, so the test above means something."""
    page = _native_pages(two_column_pdf)[0]
    naive = [b.text for b in sorted(page.blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))]
    assert reading_order_agreement([TITLE_TEXT, *LEFT_COLUMN, *RIGHT_COLUMN], naive) < 1.0


def test_native_pages_read_header_body_footer(native_pdf: Path) -> None:
    pages = _native_pages(native_pdf)
    mark_headers_and_footers(pages)
    for page in pages:
        shuffled = list(reversed(page.blocks))
        ordered = reading_order(shuffled, page.width, page.height)
        assert ordered[0].text == HEADER_TEXT
        assert ordered[-1].text == f"Page {page.page_number} of {NATIVE_PAGE_COUNT}"
        body = ordered[1:-1]
        assert [b.bbox.y0 for b in body] == sorted(b.bbox.y0 for b in body)


def test_single_column_reads_top_to_bottom_then_left_to_right() -> None:
    blocks = [
        _named("third", 72, 300, 540, 340),
        _named("first", 72, 100, 540, 140),
        _named("By:", 72, 200, 120, 215),  # two short blocks on one line
        _named("Name:", 300, 200, 400, 215),
    ]
    assert _read(blocks) == ["first", "By:", "Name:", "third"]


def test_columns_are_read_one_after_the_other() -> None:
    blocks = _rows("", 100, 3, [(72, 290), (320, 540)])
    assert _read(blocks) == ["L0", "L1", "L2", "R0", "R1", "R2"]


def test_three_columns_are_read_left_to_right() -> None:
    blocks = _rows("", 100, 2, [(72, 220), (240, 380), (400, 540)])
    assert _read(blocks) == ["L0", "L1", "M0", "M1", "R0", "R1"]


def test_full_width_block_separates_two_column_sections() -> None:
    """Two columns, a full-width clause, two more columns: never read across the clause."""
    two = [(72.0, 290.0), (320.0, 540.0)]
    blocks = [
        *_rows("top", 100, 2, two),
        _named("FULL WIDTH CLAUSE", 72, 210, 540, 250),
        *_rows("bottom", 270, 2, two),
    ]
    assert _read(blocks) == [
        "topL0", "topL1", "topR0", "topR1",
        "FULL WIDTH CLAUSE",
        "bottomL0", "bottomL1", "bottomR0", "bottomR1",
    ]  # fmt: skip


def test_centred_heading_over_the_gutter_is_a_separator() -> None:
    two = [(72.0, 290.0), (320.0, 540.0)]
    blocks = [
        *_rows("a", 100, 3, two),
        _named("ARTICLE 2", 250, 260, 360, 275),
        *_rows("b", 290, 3, two),
    ]
    order = _read(blocks)
    assert order.index("ARTICLE 2") == 6
    assert order[:6] == ["aL0", "aL1", "aL2", "aR0", "aR1", "aR2"]


def test_sections_with_different_gutters_each_find_their_own() -> None:
    """Gutter at ~300 on top, ~250 below: no page-wide gutter, so the strip cut must recurse."""
    blocks = [
        *_rows("top", 100, 2, [(72, 290), (310, 540)]),
        *_rows("bot", 300, 2, [(72, 240), (260, 430)]),
    ]
    assert _read(blocks) == [
        "topL0", "topL1", "topR0", "topR1",
        "botL0", "botL1", "botR0", "botR1",
    ]  # fmt: skip


def test_furniture_first_and_last_footnotes_after_body() -> None:
    blocks = [
        _named("footer", 72, 750, 540, 760, block_type=BlockType.FOOTER),
        _named("note 1", 72, 700, 540, 710, block_type=BlockType.FOOTNOTE),
        _named("body 2", 72, 400, 540, 440),
        _named("header 2", 72, 40, 540, 50, block_type=BlockType.HEADER),
        _named("body 1", 72, 100, 540, 140),
        _named("header 1", 72, 20, 540, 30, block_type=BlockType.HEADER),
        _named("note 0", 72, 690, 540, 699, block_type=BlockType.FOOTNOTE),
    ]
    assert _read(blocks) == [
        "header 1", "header 2", "body 1", "body 2", "note 0", "note 1", "footer",
    ]  # fmt: skip


def test_reading_order_is_renumbered_and_nothing_is_lost() -> None:
    blocks = [*_rows("", 100, 3, [(72, 290), (320, 540)]), _named("x", 72, 600, 540, 640)]
    for block in blocks:
        block.reading_order = 99
    ordered = reading_order(list(reversed(blocks)), PAGE_WIDTH, PAGE_HEIGHT)
    assert [b.reading_order for b in ordered] == list(range(len(blocks)))
    assert sorted(map(id, ordered)) == sorted(map(id, blocks))


def test_does_not_trust_stale_column_values() -> None:
    blocks = _rows("", 100, 2, [(72, 290), (320, 540)])
    for block in blocks:
        block.column = 7
    assert _read(blocks) == ["L0", "L1", "R0", "R1"]


def test_input_list_is_not_reordered_and_result_is_stable() -> None:
    blocks = _rows("", 100, 2, [(72, 290), (320, 540)])
    before = [b.text for b in blocks]
    first = _read(blocks)
    assert [b.text for b in blocks] == before
    assert _read(blocks) == first


def test_empty_page() -> None:
    assert reading_order([], PAGE_WIDTH, PAGE_HEIGHT) == []


# ------------------------------------------------------------------------ body_font_size


def _sized(text: str, size: float | None, **update: object) -> Block:
    block = _box(72, 100, 400, 120, text)
    return block.model_copy(update={"font_size": size, **update})


def test_body_size_is_the_most_common_not_the_mean() -> None:
    """A 16 pt title and 11 pt paragraphs: the mean would be ~12.6, the body is 11."""
    blocks = [_sized("Agreement title", 16.0), *[_sized("x" * 40, 11.0) for _ in range(2)]]
    assert body_font_size(blocks) == 11.0


def test_body_size_is_weighted_by_characters() -> None:
    """Three short 14 pt headings lose to one long 11 pt paragraph."""
    headings = [_sized(f"Heading {i}", 14.0) for i in range(3)]
    assert body_font_size([*headings, _sized("word " * 60, 11.0)]) == 11.0


def test_whitespace_does_not_vote() -> None:
    assert body_font_size([_sized("a" + " " * 100, 9.0), _sized("abcdef", 11.0)]) == 11.0


def test_near_equal_sizes_vote_together() -> None:
    blocks = [_sized("a" * 10, 10.98), _sized("a" * 10, 11.02), _sized("a" * 15, 9.0)]
    assert body_font_size(blocks) == 11.0


def test_tie_goes_to_the_smaller_size() -> None:
    assert body_font_size([_sized("abcd", 12.0), _sized("wxyz", 10.0)]) == 10.0


def test_ocr_pages_and_empty_pages_have_no_body_size() -> None:
    assert body_font_size([]) is None
    ocr = [_sized("OCR text", None, method=ExtractionMethod.OCR)]
    assert body_font_size(ocr) is None


def test_ocr_blocks_on_a_hybrid_page_do_not_vote() -> None:
    blocks = [
        _sized("native body text", 11.0),
        _sized("x" * 500, None, method=ExtractionMethod.OCR),
    ]
    assert body_font_size(blocks) == 11.0


def test_furniture_and_hidden_text_do_not_vote() -> None:
    blocks = [
        _sized("Confidential running header text", 9.0, block_type=BlockType.HEADER),
        _sized("x" * 300, 1.0, is_hidden_text=True),
        _sized("The body.", 11.0),
    ]
    assert body_font_size(blocks) == 11.0


def test_fixture_body_sizes(native_pdf: Path, two_column_pdf: Path) -> None:
    assert {body_font_size(p.blocks) for p in _native_pages(native_pdf)} == {11.0}
    assert {body_font_size(p.blocks) for p in _native_pages(two_column_pdf)} == {10.0}


# ------------------------------------------------------------------- classify_block_type

BODY_SIZE = 11.0


def _typed(
    text: str,
    *,
    size: float | None = BODY_SIZE,
    bold: bool | None = False,
    y: float = 300.0,
    page: int = 1,
    block_type: BlockType = BlockType.PARAGRAPH,
    body: float | None = BODY_SIZE,
    config: LayoutConfig | None = None,
) -> BlockType:
    """Classify one block. size=None, body=None models an OCR block."""
    block = Block(
        block_id=f"doc_test0000-p{page}-b0",
        page_number=page,
        block_type=block_type,
        text=text,
        bbox=BBox(x0=72.0, y0=y, x1=400.0, y1=y + 14),
        reading_order=0,
        method=ExtractionMethod.NATIVE if size else ExtractionMethod.OCR,
        font_size=size,
        is_bold=bold,
    )
    return classify_block_type(block, body, PAGE_HEIGHT, config=config)


LONG = "shall deliver the goods to the Customer within thirty days of the order date"


def test_clause_numbers_start_headings_or_list_items() -> None:
    """'12.3 Termination' -> HEADING, '(a) the Customer' -> LIST_ITEM."""
    assert _typed("12.3 Termination") == BlockType.HEADING
    assert _typed("(a) the Customer") == BlockType.LIST_ITEM


@pytest.mark.parametrize(
    "text",
    [
        "ARTICLE IV",
        "Article 4 Payment",
        "Section 3.2 Payment Terms",
        "Schedule A",
        "12. TERMINATION",
        "1. DEFINITIONS.",  # final period, but the title after the number is in capitals
        "7.1.2 Notices",
    ],
)
def test_numbered_short_lines_are_headings(text: str) -> None:
    assert _typed(text) == BlockType.HEADING


@pytest.mark.parametrize(
    "text",
    [
        "(a) the Customer",
        "(iv) any other amounts;",
        "(12) the twelfth item",
        "a) first item",
        "b. second item",
        "iii. third item",
        "\u2022 Bullet point",
        "- dash item",
        "\u2013 en-dash item",
        f"12.3 The Supplier {LONG}.",  # a long numbered provision
        f"1. DEFINITIONS. Capitalized terms {LONG}.",
        f"Section 5 The Supplier {LONG}.",
    ],
)
def test_list_items(text: str) -> None:
    assert _typed(text) == BlockType.LIST_ITEM


@pytest.mark.parametrize(
    ("text", "kwargs"),
    [
        ("Governing Law", {"bold": True}),  # bold, short, no final period
        ("Confidentiality", {"size": 13.0}),  # bigger font (1.18x)
        ("INDEMNIFICATION", {}),  # all capitals
        ("INDEMNIFICATION", {"size": None, "body": None}),  # OCR: capitals still work
    ],
)
def test_headings_by_look(text: str, kwargs: dict[str, object]) -> None:
    assert _typed(text, **kwargs) == BlockType.HEADING  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "kwargs"),
    [
        (f"The Supplier {LONG}.", {}),
        ("The Supplier shall deliver.", {}),  # short, but plain with a final period
        ("This clause is important.", {"bold": True}),  # bold sentence
        ("Governing Law", {}),  # short title case, nothing else marks it
        ("2024 was a strong year for both parties.", {}),  # a year is not a clause number
        ("Title to the goods passes on delivery.", {}),  # "Title" without a colon
        (f"{LONG} " * 2, {"bold": True}),  # bold but long
    ],
)
def test_paragraphs(text: str, kwargs: dict[str, object]) -> None:
    assert _typed(text, **kwargs) == BlockType.PARAGRAPH  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        "IN WITNESS WHEREOF, the parties have executed this Agreement.",
        "In Witness Whereof",
        "By: ____________________",
        "By: By:",
        "Name: Jane Smith  Title: Chief Executive Officer",
        "Title: CEO",
        "Its: President",
        "Date: 1 May 2025",
        "Signature:",
        "______________________",
    ],
)
def test_signatures(text: str) -> None:
    assert _typed(text) == BlockType.SIGNATURE


def test_title_needs_page_one_top_and_a_big_font() -> None:
    assert _typed("MASTER SERVICES AGREEMENT", size=18, y=80) == BlockType.TITLE
    assert _typed("MASTER SERVICES AGREEMENT", size=18, y=80, page=2) == BlockType.HEADING
    assert _typed("MASTER SERVICES AGREEMENT", size=18, y=500) == BlockType.HEADING
    assert _typed("ARTICLE 1. DEFINITIONS", size=14, y=80) == BlockType.HEADING  # 1.27x
    assert _typed("MASTER SERVICES AGREEMENT", size=None, body=None, y=80) == BlockType.HEADING


@pytest.mark.parametrize(
    ("text", "kwargs", "expected"),
    [
        ("1 See Section 4.2 for details.", {"size": 8.0, "y": 700}, BlockType.FOOTNOTE),
        ("* Excludes VAT.", {"size": 8.0, "y": 700}, BlockType.FOOTNOTE),
        ("\u2020 Subject to audit.", {"size": 8.0, "y": 700}, BlockType.FOOTNOTE),
        ("\u00b2 Ibid.", {"size": None, "body": None, "y": 700}, BlockType.FOOTNOTE),  # OCR
        ("1 See Section 4.2 for details.", {"size": 8.0, "y": 300}, BlockType.PARAGRAPH),
        ("1 See Section 4.2 for details.", {"y": 700}, BlockType.PARAGRAPH),  # body size
        (f"1. The Supplier {LONG}.", {"size": 8.0, "y": 700}, BlockType.LIST_ITEM),
    ],
)
def test_footnotes(text: str, kwargs: dict[str, object], expected: BlockType) -> None:
    assert _typed(text, **kwargs) == expected  # type: ignore[arg-type]


def test_table_candidate() -> None:
    row = "Item  Qty  Price  Widget  10  $5.00  Gadget  4  $12.00"
    assert _typed(row) == BlockType.TABLE
    assert _typed("Item\tQty\tPrice\tWidget\t10\t$5.00") == BlockType.TABLE
    assert _typed("Name: Jane  Title: CEO") == BlockType.SIGNATURE  # two cells: not a table


@pytest.mark.parametrize("furniture", [BlockType.HEADER, BlockType.FOOTER])
def test_furniture_is_left_alone(furniture: BlockType) -> None:
    assert _typed("ARTICLE IV", block_type=furniture) == furniture
    assert _typed("By: ____", block_type=furniture) == furniture


def test_blank_text_is_unknown() -> None:
    assert _typed("   ") == BlockType.UNKNOWN


def test_ocr_block_on_a_native_page_has_no_font_rules() -> None:
    """HYBRID: the page has a body size but the OCR block has no font size."""
    assert _typed("Confidentiality", size=None) == BlockType.PARAGRAPH
    assert _typed("CONFIDENTIALITY", size=None) == BlockType.HEADING


def test_heading_size_ratio_comes_from_config() -> None:
    assert _typed("Confidentiality", size=12.0) == BlockType.PARAGRAPH  # 1.09x < 1.15
    loose = LayoutConfig(heading_size_ratio=1.05)
    assert _typed("Confidentiality", size=12.0, config=loose) == BlockType.HEADING


def _classify_page(page: Page, body: float) -> dict[str, BlockType]:
    for block in page.blocks:
        block.block_type = classify_block_type(block, body, page.height)
    return {_norm(b.text): b.block_type for b in page.blocks}


def test_native_fixture_types(native_pdf: Path) -> None:
    """After furniture marking: headings, paragraphs and the signature page."""
    pages = _native_pages(native_pdf)
    mark_headers_and_footers(pages)
    types = [_classify_page(page, 11.0) for page in pages]
    for page_types in types:
        assert page_types[HEADER_TEXT] == BlockType.HEADER
    assert types[0]["ARTICLE 1. DEFINITIONS"] == BlockType.HEADING
    assert types[1]["ARTICLE 2. TERM AND TERMINATION"] == BlockType.HEADING
    assert types[2]["IN WITNESS WHEREOF"] == BlockType.SIGNATURE
    assert types[2]["By: By:"] == BlockType.SIGNATURE
    assert sum(t == BlockType.PARAGRAPH for page in types for t in page.values()) == 5


def test_two_column_fixture_types(two_column_pdf: Path) -> None:
    """The big centred title is TITLE; each numbered clause is a LIST_ITEM."""
    page = _native_pages(two_column_pdf)[0]
    types = _classify_page(page, 10.0)
    assert types[TITLE_TEXT] == BlockType.TITLE
    for text in LEFT_COLUMN + RIGHT_COLUMN:
        assert types[_norm(text)] == BlockType.LIST_ITEM


# -------------------------------------------------------------------------- merge_bboxes


def test_merge_bboxes_is_the_union() -> None:
    boxes = [BBox(x0=72, y0=100, x1=200, y1=120), BBox(x0=60, y0=130, x1=300, y1=140)]
    assert merge_bboxes(boxes) == BBox(x0=60, y0=100, x1=300, y1=140)


def test_merge_one_box_returns_an_equal_box() -> None:
    box = BBox(x0=1, y0=2, x1=3, y1=4)
    assert merge_bboxes([box]) == box


def test_merge_matches_pairwise_union() -> None:
    boxes = [BBox(x0=i, y0=10 - i, x1=i + 5, y1=20 + i) for i in range(5)]
    expected = boxes[0]
    for box in boxes[1:]:
        expected = expected.union(box)
    assert merge_bboxes(boxes) == expected


def test_merge_empty_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        merge_bboxes([])
