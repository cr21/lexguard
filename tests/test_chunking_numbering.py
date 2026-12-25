"""Tests for clause marker parsing."""

import pytest

from lexguard.chunking.models import ClauseMarker, MarkerStyle
from lexguard.chunking.numbering import (
    alpha_to_int,
    is_cross_reference_context,
    is_next_in_sequence,
    parse_marker,
    resolve_ambiguous,
    roman_to_int,
)


def marker(text: str) -> ClauseMarker:
    """Parse ``text`` and require a marker."""
    parsed, _ = parse_marker(text)
    assert parsed is not None, text
    return parsed


ROMAN_IV = marker("(iv)")
ROMAN_I = ClauseMarker(raw="(i)", style=MarkerStyle.ROMAN_LOWER, parts=("i",), value=1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("i", 1),
        ("iv", 4),
        ("xiv", 14),
        ("XII", 12),
        ("MCMXCIV", 1994),
        ("iiii", None),
        ("vx", None),
        ("iV", None),
        ("abc", None),
        ("", None),
    ],
)
def test_roman_conversion(text: str, expected: int | None) -> None:
    assert roman_to_int(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("a", 1), ("Z", 26), ("aa", 27), ("bb", 28), ("ab", None), ("aaa", None), ("", None)],
)
def test_alpha_conversion(text: str, expected: int | None) -> None:
    assert alpha_to_int(text) == expected


@pytest.mark.parametrize(
    ("text", "style", "parts", "value", "rest"),
    [
        ("ARTICLE IV TERM", MarkerStyle.ARTICLE, ("IV",), 4, "TERM"),
        ("ARTICLE I\nDEFINITIONS", MarkerStyle.ARTICLE, ("I",), 1, "DEFINITIONS"),
        ("Article 4. Term", MarkerStyle.ARTICLE, ("4",), 4, "Term"),
        ("Section 12.3 Fees", MarkerStyle.SECTION_WORD, ("12", "3"), 3, "Fees"),
        ("SECTION 4.01. Fees", MarkerStyle.SECTION_WORD, ("4", "01"), 1, "Fees"),
        ("§ 4.1 Fees", MarkerStyle.SECTION_WORD, ("4", "1"), 1, "Fees"),
        ("1. Definitions", MarkerStyle.DECIMAL, ("1",), 1, "Definitions"),
        ("1.Definitions", MarkerStyle.DECIMAL, ("1",), 1, "Definitions"),
        ("12.3.1 Notice", MarkerStyle.DECIMAL, ("12", "3", "1"), 1, "Notice"),
        ("  12.3. Notice", MarkerStyle.DECIMAL, ("12", "3"), 3, "Notice"),
        ("12.3", MarkerStyle.DECIMAL, ("12", "3"), 3, ""),
        ("12.3(b) Notice", MarkerStyle.DECIMAL, ("12", "3"), 3, "(b) Notice"),
        ("5.1 Month-to-Month", MarkerStyle.DECIMAL, ("5", "1"), 1, "Month-to-Month"),
        ("(1) Fees", MarkerStyle.PAREN_NUMBER, ("1",), 1, "Fees"),
        ("12) Fees", MarkerStyle.PAREN_NUMBER, ("12",), 12, "Fees"),
        ("(b) thirty days", MarkerStyle.ALPHA_LOWER, ("b",), 2, "thirty days"),
        ("(b)Customer", MarkerStyle.ALPHA_LOWER, ("b",), 2, "Customer"),
        ("b) thirty days", MarkerStyle.ALPHA_LOWER, ("b",), 2, "thirty days"),
        ("b. thirty days", MarkerStyle.ALPHA_LOWER, ("b",), 2, "thirty days"),
        ("(cc) more", MarkerStyle.ALPHA_LOWER, ("cc",), 29, "more"),
        ("(i) more", MarkerStyle.ALPHA_LOWER, ("i",), 9, "more"),
        ("(A) more", MarkerStyle.ALPHA_UPPER, ("A",), 1, "more"),
        ("(iv) more", MarkerStyle.ROMAN_LOWER, ("iv",), 4, "more"),
        ("(IV) more", MarkerStyle.ROMAN_UPPER, ("IV",), 4, "more"),
        ("IV. more", MarkerStyle.ROMAN_UPPER, ("IV",), 4, "more"),
        ("I. more", MarkerStyle.ROMAN_UPPER, ("I",), 1, "more"),
        ("EXHIBIT A", MarkerStyle.EXHIBIT, ("A",), 1, ""),
        ("Exhibit A-1: Fees", MarkerStyle.EXHIBIT, ("A", "1"), 1, "Fees"),
        ('Exhibit "B" Fees', MarkerStyle.EXHIBIT, ("B",), 2, "Fees"),
        ("Exhibit I", MarkerStyle.EXHIBIT, ("I",), 9, ""),
        ("Schedule 2 - Fees", MarkerStyle.EXHIBIT, ("2",), 2, "Fees"),
        ("Annex I", MarkerStyle.EXHIBIT, ("I",), 1, ""),
        ("Appendix B", MarkerStyle.EXHIBIT, ("B",), 2, ""),
    ],
)
def test_parse_common_markers(
    text: str, style: MarkerStyle, parts: tuple[str, ...], value: int, rest: str
) -> None:
    parsed, actual_rest = parse_marker(text)
    assert parsed is not None
    assert (parsed.style, parsed.parts, parsed.value) == (style, parts, value)
    assert actual_rest == rest


def test_raw_is_kept_as_written() -> None:
    assert marker("Section 12.3 Fees").raw == "Section 12.3"
    assert marker("(iv) more").raw == "(iv)"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  The Customer shall pay",
        "as set forth in Section 3.2",
        "A party may terminate",
        "i.e. the Customer",
        "J. Smith",
        "(the Customer)",
        "(s)he may",
        "SCHEDULE OF FEES",
        "EXHIBIT TO AGREEMENT",
        "Articles 4 and 5",
        "ARTICLE IIII",
    ],
)
def test_no_marker_in_plain_text(text: str) -> None:
    assert parse_marker(text) == (None, text)


@pytest.mark.parametrize(
    "text",
    [
        "12.5% of fees",
        "12.5 % of fees",
        "3.2 million",
        "1.5 times the fees",
        "12.50 USD",
        "2026. The parties",
        "25.12.2026 is the date",
        "1.000 units",
        "30 days after",
        "(30) days after",
        "(10) business days after",
        "(123) 456-7890",
        "(2026) edition",
        "0.5 of the fees",
    ],
)
def test_numbers_that_are_not_markers(text: str) -> None:
    assert parse_marker(text) == (None, text)


def test_i_after_h_is_alpha() -> None:
    resolved = resolve_ambiguous(marker("(i)"), marker("(h)"), None)
    assert (resolved.style, resolved.value) == (MarkerStyle.ALPHA_LOWER, 9)


def test_i_as_first_child_of_alpha_is_roman() -> None:
    resolved = resolve_ambiguous(marker("(i)"), None, marker("(a)"))
    assert (resolved.style, resolved.value) == (MarkerStyle.ROMAN_LOWER, 1)


@pytest.mark.parametrize("parent", [None, "12.3", "ARTICLE IV", "(1)", "(a)"])
def test_first_i_is_roman_under_any_parent(parent: str | None) -> None:
    above = marker(parent) if parent else None
    first = resolve_ambiguous(marker("(i)"), None, above)
    assert (first.style, first.value) == (MarkerStyle.ROMAN_LOWER, 1)
    assert is_next_in_sequence(first, marker("(ii)"))


def test_v_after_iv_is_roman() -> None:
    resolved = resolve_ambiguous(marker("(v)"), ROMAN_IV, marker("(a)"))
    assert (resolved.style, resolved.value) == (MarkerStyle.ROMAN_LOWER, 5)


def test_upper_case_v_after_iv_is_roman() -> None:
    resolved = resolve_ambiguous(marker("(V)"), marker("(IV)"), None)
    assert (resolved.style, resolved.value) == (MarkerStyle.ROMAN_UPPER, 5)


@pytest.mark.parametrize(
    ("text", "previous", "parent"),
    [
        ("(b)", None, "(a)"),  # Not a roman letter.
        ("(v)", None, "12.3"),  # Not 'i', and the parent is not alpha.
        ("(i)", "(c)", "(a)"),  # Follows neither as a letter nor as a numeral.
        ("(ii)", None, "(a)"),  # Already roman.
        ("12.3", "12.2", None),
    ],
)
def test_resolve_leaves_marker_unchanged(
    text: str, previous: str | None, parent: str | None
) -> None:
    before = marker(previous) if previous else None
    above = marker(parent) if parent else None
    assert resolve_ambiguous(marker(text), before, above) == marker(text)


def test_doubled_ii_after_hh_is_alpha() -> None:
    resolved = resolve_ambiguous(marker("(ii)"), marker("(hh)"), None)
    assert (resolved.style, resolved.value) == (MarkerStyle.ALPHA_LOWER, 35)
    assert resolve_ambiguous(marker("(ii)"), ROMAN_I, None).style is MarkerStyle.ROMAN_LOWER


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        ("12.3", "12.4", True),
        ("12.3", "12.5", False),
        ("12.3", "13.", True),
        ("12.3", "14.", False),
        ("12.3", "13.4", False),
        ("12.", "12.1", False),
        ("4.09", "4.10", True),
        ("(a)", "(b)", True),
        ("(z)", "(aa)", True),
        ("(a)", "(B)", False),
        ("(1)", "(2)", True),
        ("(1)", "2.", False),
        ("ARTICLE IV", "ARTICLE V", True),
        ("Exhibit A", "Exhibit B", True),
        ("Exhibit A-2", "Exhibit B", True),
        ("Exhibit A", "Schedule B", False),
    ],
)
def test_sequence_gaps(previous: str, current: str, expected: bool) -> None:
    assert is_next_in_sequence(marker(previous), marker(current)) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("as set forth in", True),
        ("Pursuant to ", True),
        ("subject to", True),
        ("under", True),
        ("the terms of", True),
        ("in accordance with", True),
        ("termination (see ", True),
        ("The", False),
        ("within", False),
        ("", False),
    ],
)
def test_cross_reference_context(text: str, expected: bool) -> None:
    assert is_cross_reference_context(text) is expected
