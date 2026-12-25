"""Tests for table models and table extraction. Remove the skip as you implement."""

import pytest

pytestmark = pytest.mark.skip(reason="Day 3: implement Table methods and ingestion.tables")


def test_grid_expands_merged_cells() -> None:
    """A cell with col_span=2 puts its text in its first position and '' in the second."""


def test_markdown_escapes_pipes_and_newlines() -> None:
    """'Fee | Tax' renders as 'Fee \\| Tax'; a wrapped cell becomes one line."""


def test_html_keeps_rowspan_and_colspan() -> None:
    """to_html emits rowspan/colspan attributes and header rows as <th> in <thead>."""


def test_to_records_uses_two_header_rows() -> None:
    """Grouped headers 'Fees (USD)' over 'Monthly' give the key 'Fees (USD) / Monthly'."""


def test_fee_schedule_table_round_trip() -> None:
    """fee_schedule_pdf page 1: one table, 4 columns, header row detected, caption
    'Schedule A - Fees', every amount from FEE_ROWS present in to_records()."""


def test_merged_header_cell_is_detected() -> None:
    """The 'Fees (USD)' header in fee_schedule_pdf spans two columns."""


def test_table_continuing_on_next_page_is_stitched() -> None:
    """fee_schedule_pdf page 2's table has continues_from = page 1's table_id."""


def test_signature_block_is_not_a_table() -> None:
    """The 'By: / Name: / Title:' grid on the last page is rejected with a reason."""


def test_two_column_prose_is_not_a_table() -> None:
    """two_column_pdf yields no tables even with the 'text' strategy."""


def test_table_blocks_are_linked() -> None:
    """Blocks inside the fee table get block_type TABLE and the table's table_id."""


def test_scanned_page_with_table_needs_fallback() -> None:
    """An OCR page with TABLE-candidate blocks -> needs_fallback is True with a reason."""
