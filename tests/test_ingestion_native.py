"""Tests for text-layer line and block grouping (lexguard.ingestion.native)."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import (
    HEADER_TEXT,
    LEFT_COLUMN,
    LEFT_COLUMN_PAGE_2,
    NATIVE_PAGES,
    RIGHT_COLUMN,
    RIGHT_COLUMN_PAGE_2,
    TITLE_TEXT,
    footer_text,
    paragraph_text,
)
from lexguard.ingestion.backend import PyMuPDFBackend, RawSpan
from lexguard.ingestion.native import (
    CLAUSE_START_RE,
    DraftLine,
    build_vocabulary,
    group_lines_into_blocks,
    group_spans_into_lines,
    join_lines,
    normalize_text,
)
from lexguard.ingestion.schema import BBox


def _span(
    text: str,
    x0: float,
    y0: float,
    x1: float,
    *,
    size: float = 10.0,
    bold: bool = False,
    invisible: bool = False,
    color: int = 0,
) -> RawSpan:
    """A span on a line whose box is ``size * 1.2`` points tall."""
    return RawSpan(
        text=text,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y0 + size * 1.2,
        font_name="Helvetica-Bold" if bold else "Helvetica",
        font_size=size,
        is_bold=bold,
        color=color,
        block_index=0,
        line_index=0,
        is_invisible=invisible,
    )


def _page_blocks(path: Path, page_number: int) -> list[str]:
    """Backend -> lines -> blocks -> text, for one page of a fixture PDF."""
    with PyMuPDFBackend.from_path(path) as backend:
        lines = group_spans_into_lines(backend.spans(page_number))
    return [block.text for block in group_lines_into_blocks(lines)]


# --------------------------------------------------------------------------- normalize_text


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        pytest.param("de\ufb01ned \ufb00ect \ufb02oor", "defined ffect floor", id="ligatures"),
        pytest.param("e\ufb03cient ra\ufb04e", "efficient raffle", id="triple-ligatures"),
        pytest.param("indemni\u00adfication", "indemnification", id="soft-hyphen"),
        pytest.param("ab\u200bc\u200cd\u200de\u2060f\ufeffg", "abcdefg", id="zero-width"),
        pytest.param("Section\u00a04", "Section 4", id="nbsp-becomes-space"),
        pytest.param("a   b\t\tc", "a b c", id="collapse-spaces"),
        pytest.param("line one\nline two", "line one\nline two", id="keep-newlines"),
        pytest.param("a  \n  b", "a \n b", id="collapse-around-newline"),
        pytest.param("\uff21\uff22\uff23", "ABC", id="fullwidth-nfkc"),
    ],
)
def test_normalize_text_cleans(raw: str, clean: str) -> None:
    assert normalize_text(raw) == clean


@pytest.mark.parametrize(
    "text",
    [
        "Section 12.3(b) of the Agreement",
        "\u00a7 4.2 applies",
        "the \u201cPrice\u201d and the \u2018Goods\u2019",
        "$1,000,000.00 (USD) at 5% per annum",
        "MIXED Case Stays Exactly",
    ],
)
def test_normalize_text_preserves_meaning(text: str) -> None:
    """No lowercasing, no punctuation stripping, section signs and curly quotes survive."""
    assert normalize_text(text) == text


def test_normalize_text_is_idempotent() -> None:
    raw = "de\ufb01ned\u00a0\u00a7\u00a012.3(b)  indemni\u00adfication\u200b"
    once = normalize_text(raw)
    assert normalize_text(once) == once


# --------------------------------------------------------------------------- lines


def test_group_spans_into_lines_empty() -> None:
    assert group_spans_into_lines([]) == []


def test_spans_on_one_baseline_become_one_line_in_x_order() -> None:
    """Spans arrive out of order; each appears exactly once (the old doubling bug)."""
    spans = [
        _span("binding.", 150, 100, 190),
        _span("This", 72, 100, 92),
        _span("Agreement is", 95, 100, 147),
    ]
    lines = group_spans_into_lines(spans)
    assert [line.text for line in lines] == ["This Agreement is binding."]


def test_lines_are_returned_top_to_bottom_without_loss() -> None:
    """Every line survives once; rows far apart are never merged (the running-sum bug)."""
    spans = [_span(f"Line {i}", 72, 100 + 14 * i, 120) for i in reversed(range(6))]
    lines = group_spans_into_lines(spans)
    assert [line.text for line in lines] == [f"Line {i}" for i in range(6)]


def test_rows_far_down_the_page_stay_separate() -> None:
    """A heading at y=85 and a body line at y=123 once merged because the y-sum leaked."""
    spans = [
        _span("HEADER", 72, 30, 200, size=9),
        _span("ARTICLE 1", 72, 85, 200, size=14),
        _span("In this Agreement", 72, 123, 300),
        _span("below.", 72, 138, 300),
    ]
    assert [line.text for line in group_spans_into_lines(spans)] == [
        "HEADER",
        "ARTICLE 1",
        "In this Agreement",
        "below.",
    ]


def test_y_tolerance_merges_slightly_offset_baselines() -> None:
    """A superscript-ish or mis-set span 1 pt off the baseline is still the same line."""
    spans = [_span("Clause", 72, 100, 110), _span("12", 113, 101, 125)]
    assert [line.text for line in group_spans_into_lines(spans)] == ["Clause 12"]
    assert len(group_spans_into_lines(spans, y_tolerance=0.1)) == 2


def test_space_inserted_only_for_real_gaps() -> None:
    """Gap > font/4 gets a space; touching spans (kerning, a font switch) do not."""
    spans = [
        _span("Indemni", 72, 100, 110),
        _span("fication", 110.5, 100, 150),  # 0.5 pt gap: same word
        _span("applies", 155, 100, 190),  # 5 pt gap: new word
    ]
    assert group_spans_into_lines(spans)[0].text == "Indemnification applies"


def test_no_double_space_when_a_span_already_has_one() -> None:
    spans = [_span("Section ", 72, 100, 115), _span("4", 120, 100, 126)]
    assert group_spans_into_lines(spans)[0].text == "Section 4"


def test_column_gutter_splits_a_row() -> None:
    """Left column ends at 292, right starts at 318: a 26 pt gutter at 10 pt type."""
    spans = [_span("left column text", 72, 100, 292), _span("right column text", 318, 100, 530)]
    assert [line.text for line in group_spans_into_lines(spans)] == [
        "left column text",
        "right column text",
    ]


def test_column_gap_ratio_is_configurable() -> None:
    spans = [_span("left", 72, 100, 280), _span("right", 300, 100, 500)]  # 20 pt gap
    assert len(group_spans_into_lines(spans)) == 2
    assert [line.text for line in group_spans_into_lines(spans, column_gap_ratio=5.0)] == [
        "left right"
    ]


def test_line_geometry_and_font_size() -> None:
    spans = [_span("Big", 72, 100, 100, size=12), _span("small", 104, 101, 130, size=8)]
    (line,) = group_spans_into_lines(spans)
    # Union of both boxes: the 12 pt span is the taller one (100 + 12 * 1.2).
    assert (line.bbox.x0, line.bbox.y0, line.bbox.x1) == (72, 100, 130)
    assert line.bbox.y1 == pytest.approx(114.4)
    assert line.font_size == 10.0  # median of 12 and 8


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        pytest.param([_span("HEADING", 72, 100, 150, bold=True)], True, id="all-bold"),
        pytest.param([_span("plain", 72, 100, 150)], False, id="all-plain"),
        pytest.param(
            [_span("Definitions", 72, 100, 140, bold=True), _span("x", 143, 100, 150)],
            True,
            id="mostly-bold",
        ),
        pytest.param(
            [_span("   A   ", 72, 100, 100, bold=True), _span("bc", 102, 100, 120)],
            False,
            id="spaces-do-not-count",
        ),
    ],
)
def test_line_is_bold_by_majority_of_visible_characters(
    spans: list[RawSpan], expected: bool
) -> None:
    assert group_spans_into_lines(spans)[0].is_bold is expected


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        pytest.param([_span("visible", 72, 100, 150)], False, id="visible"),
        pytest.param([_span("ghost", 72, 100, 150, invisible=True)], True, id="render-mode-3"),
        pytest.param([_span("white", 72, 100, 150, color=0xFFFFFF)], True, id="white"),
        pytest.param(
            [_span("seen", 72, 100, 100), _span("ghost", 103, 100, 150, invisible=True)],
            False,
            id="partly-hidden",
        ),
    ],
)
def test_line_is_hidden_only_when_every_span_is(spans: list[RawSpan], expected: bool) -> None:
    assert group_spans_into_lines(spans)[0].is_hidden is expected


# --------------------------------------------------------------------------- join_lines


@pytest.mark.parametrize(
    ("lines", "joined"),
    [
        pytest.param([], "", id="empty"),
        pytest.param(["  ", ""], "", id="blank"),
        pytest.param(["one"], "one", id="single"),
        pytest.param(["first line", "second line"], "first line second line", id="space"),
        pytest.param(["  padded  ", "  lines "], "padded lines", id="strip"),
        pytest.param(["indemni-", "fication"], "indemnification", id="mid-word-break"),
        pytest.param(["uncor-", "rected"], "uncorrected", id="fixture-page-2"),
        # Short prefixes that also start ordinary words: merge (the bug this fixes).
        pytest.param(["re-", "quired"], "required", id="re"),
        pytest.param(["pro-", "vided"], "provided", id="pro"),
        pytest.param(["sub-", "ject"], "subject", id="sub"),
        pytest.param(["un-", "der"], "under", id="un"),
        pytest.param(["ex-", "ecution"], "execution", id="ex"),
        pytest.param(["inter-", "est"], "interest", id="inter"),
        # Unambiguous compound prefixes: keep.
        pytest.param(["non-", "compete"], "non-compete", id="non"),
        pytest.param(["self-", "insured"], "self-insured", id="self"),
        pytest.param(["third-", "party claims"], "third-party claims", id="third"),
        pytest.param(["Non-", "compete"], "Non-compete", id="prefix-case-insensitive"),
        # Capitalised or non-alphabetic continuation: keep.
        pytest.param(["Force-", "Majeure"], "Force-Majeure", id="capital"),
        pytest.param(["Section-", "12"], "Section-12", id="digits"),
        pytest.param(["state-", "of-the-art"], "state-of-the-art", id="more-hyphens"),
        # Hyphens that are not line-break hyphens.
        pytest.param(["pages 4 -", "6"], "pages 4 - 6", id="spaced-dash"),
        pytest.param(["the term -", "renewal"], "the term - renewal", id="spaced-dash-word"),
        pytest.param(["see clause", "-(a)"], "see clause -(a)", id="leading-dash"),
    ],
)
def test_join_lines(lines: list[str], joined: str) -> None:
    assert join_lines(lines) == joined


def test_join_lines_three_lines_with_two_breaks() -> None:
    assert (
        join_lines(["The non-", "compete and indemni-", "fication survive."])
        == "The non-compete and indemnification survive."
    )


def test_vocabulary_merges_words_the_document_spells_closed() -> None:
    """'anti' is a compound prefix, but the document says 'anticipated'."""
    vocabulary = build_vocabulary(["All anticipated costs are borne by Customer."])
    assert join_lines(["the anti-", "cipated costs"]) == "the anti-cipated costs"
    assert join_lines(["the anti-", "cipated costs"], vocabulary) == "the anticipated costs"


def test_vocabulary_keeps_compounds_the_document_hyphenates() -> None:
    """'sub' is not a listed prefix, but the document writes 'sub-lease' elsewhere."""
    vocabulary = build_vocabulary(["This sub-lease is subject to the head lease."])
    assert join_lines(["the sub-", "lease"]) == "the sublease"
    assert join_lines(["the sub-", "lease"], vocabulary) == "the sub-lease"


def test_vocabulary_closed_spelling_wins_over_hyphenated() -> None:
    """If both spellings occur, the break is most likely typesetting, so merge."""
    vocabulary = build_vocabulary(["re-sign the form", "the Director may resign"])
    assert join_lines(["re-", "sign"], vocabulary) == "resign"


def test_vocabulary_does_not_override_capital_or_digit_rules() -> None:
    vocabulary = build_vocabulary(["forcemajeure section12"])
    assert join_lines(["Force-", "Majeure"], vocabulary) == "Force-Majeure"
    assert join_lines(["Section-", "12"], vocabulary) == "Section-12"


def test_build_vocabulary() -> None:
    vocabulary = build_vocabulary(["The Non-Compete, and 12.3(b) indem-", "nify!"])
    assert vocabulary == frozenset({"the", "non-compete", "and", "b", "indem", "nify"})


# --------------------------------------------------------------------------- CLAUSE_START_RE


@pytest.mark.parametrize(
    "line",
    [
        # Lettered list items: the regression this file was written for.
        "a. Seller shall deliver the Goods.",
        "b) the Buyer shall pay the Price.",
        "B) The Buyer shall pay the Price.",
        "c. within thirty days",
        # Parenthesised items, including Roman numerals.
        "(a) Seller shall deliver the Goods.",
        "(B) The Buyer",
        "(iv) any other remedy",
        "(xii) notices",
        "(1) first",
        # Decimal and hierarchical numbering.
        "1. Definitions",
        "12. Term",
        "4) Payment",
        "12.3. Payment",
        "12.3(b) The Buyer",
        "12.3(b)(ii) The Buyer",
        "4.2.1. Invoices",
        # Structural headings.
        "Section 4 Payment",
        "Section 4.2 Payment",
        "Section 4. Payment",
        "Section 4.2(a) Payment",
        "Section 4.2(a)(iii) Late fees",
        "Section 4.2(a). Payment",
        "Sec. 9(b) Waiver",
        "Article II(c) Remedies",
        "Clause 12.1(a)",
        "SECTION 7 NOTICES",
        "Article II Terms",
        "ARTICLE 1. DEFINITIONS",
        "Clause 12.1 Indemnity",
        "Exhibit A",
        "Schedule 3",
        # A number alone on its line (the heading text follows on the next line).
        "7.",
        "(c)",
    ],
)
def test_clause_start_matches(line: str) -> None:
    assert CLAUSE_START_RE.match(line), line


@pytest.mark.parametrize(
    "line",
    [
        # Ordinary wrapped prose must NOT start a new block.
        "the Buyer shall pay within thirty days",
        "Seller agrees to deliver",
        "12 months after the Effective Date",
        "2024 was the first year",
        "1,000 units per month",
        "12.3% interest per annum",
        # Abbreviations that look like "letter + dot".
        "e.g. the Goods",
        "i.e. any Affiliate",
        "U.S. federal law applies",
        "a.m. Eastern Time",
        "No. 5 of the Schedule",
        # Parentheses that hold words, not item labels.
        '(the "Price") payable in advance',
        "(including reasonable attorneys' fees)",
        # Plural or run-on heading words.
        "Sections 4 and 5 survive termination",
        # The label must still end at a space or the end of the line.
        "Section 4.2(a)of the Agreement",
        "Articles of Incorporation",
        "",
    ],
)
def test_clause_start_does_not_match_prose(line: str) -> None:
    assert not CLAUSE_START_RE.match(line), line


def test_initials_match_as_a_known_trade_off() -> None:
    """Documented trade-off: a regex cannot tell "A. Smith" from "a. Seller".

    If this starts failing because the regex got smarter, make sure lettered list items
    above still match, then delete this test.
    """
    assert CLAUSE_START_RE.match("A. Smith, Director")


# --------------------------------------------------------------------------- blocks


def _line(text: str, y0: float, *, x0: float = 72.0) -> DraftLine:
    """A 10 pt body line; consecutive lines 12 pt apart touch-but-don't-gap."""
    return DraftLine(
        text=text,
        bbox=BBox(x0=x0, y0=y0, x1=x0 + 300.0, y1=y0 + 12.0),
        font_size=10.0,
        is_bold=False,
        is_hidden=False,
    )


def test_lettered_items_each_start_a_new_block() -> None:
    """Same margin, no vertical gap, same font: only the item labels separate them."""
    lines = [
        _line("The parties agree that:", 100),
        _line("a. Seller shall deliver the Goods to the", 112),
        _line("delivery address; and", 124),
        _line("b) the Buyer shall pay the Price.", 136),
    ]
    blocks = group_lines_into_blocks(lines)
    assert [block.text for block in blocks] == [
        "The parties agree that:",
        "a. Seller shall deliver the Goods to the delivery address; and",
        "b) the Buyer shall pay the Price.",
    ]


def test_wrapped_prose_stays_in_one_block() -> None:
    """Counter-check: continuation lines that merely begin with words do not split."""
    lines = [
        _line("Provider shall defend and hold harmless the", 100),
        _line("Customer against all claims arising within", 112),
        _line("12 months after the Effective Date.", 124),
    ]
    assert len(group_lines_into_blocks(lines)) == 1


# --------------------------------------------------------------------------- fixture PDFs


@pytest.mark.parametrize("page_number", [1, 2])
def test_native_pages_give_exact_blocks(native_pdf: Path, page_number: int) -> None:
    """Header, bold heading, two paragraphs (one with a line-break hyphen), footer."""
    heading, first, second = NATIVE_PAGES[page_number - 1]
    assert _page_blocks(native_pdf, page_number) == [
        HEADER_TEXT,
        heading,
        paragraph_text(first),
        paragraph_text(second),
        footer_text(page_number),
    ]


def test_native_page_3_paragraph_is_dehyphenated(native_pdf: Path) -> None:
    _, first, _ = NATIVE_PAGES[2]
    assert paragraph_text(first) in _page_blocks(native_pdf, 3)


@pytest.mark.parametrize(
    ("page_number", "expected"),
    [
        (1, [TITLE_TEXT, *LEFT_COLUMN, *RIGHT_COLUMN]),
        (2, [*LEFT_COLUMN_PAGE_2, *RIGHT_COLUMN_PAGE_2]),
    ],
)
def test_two_column_pages_give_one_block_per_clause(
    two_column_pdf: Path, page_number: int, expected: list[str]
) -> None:
    """Each clause wraps onto two lines in its own column and must come out whole.

    Compared as a set: blocks come back in creation order, and reading order is
    ``layout``'s job, not this module's.
    """
    blocks = _page_blocks(two_column_pdf, page_number)
    assert len(blocks) == len(expected)
    assert set(blocks) == set(expected)
