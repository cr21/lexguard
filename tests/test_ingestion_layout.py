"""Tests for headers and footers, columns and reading order."""

import pytest

pytestmark = pytest.mark.skip(reason="Day 2: implement lexguard.ingestion.layout first")


def test_furniture_signature_ignores_page_numbers() -> None:
    """'Page 3 of 12' and 'Page 4 of 12' have the same signature."""


def test_repeated_header_and_page_numbers_are_marked() -> None:
    """On native_pdf, HEADER_TEXT is HEADER and 'Page N of 3' is FOOTER on every page."""


def test_title_on_first_page_is_not_marked_header() -> None:
    """A title that appears once, near the top of page 1, stays a TITLE/HEADING."""


def test_two_columns_are_detected() -> None:
    """two_column_pdf page 1 -> 2 columns; the full-width title has column None."""


def test_two_column_reading_order() -> None:
    """Order is title, LEFT_COLUMN..., RIGHT_COLUMN...; reading_order_agreement == 1.0."""


def test_clause_numbers_start_headings_or_list_items() -> None:
    """'12.3 Termination' -> HEADING, '(a) the Customer' -> LIST_ITEM."""
