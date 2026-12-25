"""Tests for the Docling adapter.

Most tests use tests/fixtures/docling_fee_schedule.json, which you create once on Colab
(see tests/fixtures/README.md), so they run everywhere without Docling installed. Only
the last test needs Docling itself and skips when it is missing.
"""

import pytest

pytestmark = pytest.mark.skip(reason="Day 3: implement ingestion.docling_adapter")


def test_bottom_left_box_is_flipped_to_top_left() -> None:
    """A box with t=700, b=650 on a 792pt page becomes y0=92, y1=142."""


def test_top_left_box_is_unchanged() -> None:
    """A TOPLEFT box keeps its coordinates."""


def test_unknown_origin_raises() -> None:
    """coord_origin='CENTER' raises ValueError."""


def test_tables_from_docling_fixture() -> None:
    """The fixture yields the fee table with the right shape, spans, header and caption,
    source DOCLING, and a bbox that overlaps the PyMuPDF table's bbox (IoU > 0.7)."""


def test_docling_tables_replace_only_processed_pages() -> None:
    """replace_page_tables swaps page 1's tables and leaves page 2's alone."""


def test_run_docling_live() -> None:
    """Needs Docling: run_docling on fee_schedule_pdf returns a dict with one table.
    Replace this module's skip with a skipif on docling_available() once implemented."""
