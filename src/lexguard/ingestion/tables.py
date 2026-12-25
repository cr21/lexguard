"""Turn raw table detections into clean ``Table`` grids, linked to page blocks. Day 3.

Contracts hide important terms in tables: fee schedules, payment milestones, service
levels and credits, pricing tiers. The text-only path from Day 2 flattens a table into a
jumble of short fragments; this module rebuilds rows and columns so later stages can read
"Fee for Premium Support = $1,200 per month" as one fact.

Pipeline for one page:
    backend.find_tables(strategy="lines")           -> RawTable list (ruled tables)
    + backend.find_tables(strategy="text") on pages with TABLE-candidate blocks only
    -> drop false positives (signature blocks, two-column prose)
    -> raw_table_to_table (grid with spans, header rows)
    -> find_caption, link_table_blocks
Then, across pages: stitch_cross_page_tables.

Pages where this path is weak (scanned pages, low confidence, many empty cells) are
handed to ``docling_adapter`` by the service; see ``needs_fallback``.
"""

from __future__ import annotations

from dataclasses import dataclass

from lexguard.ingestion.backend import PdfBackend, RawTable
from lexguard.ingestion.schema import Block, Page, Table


@dataclass(frozen=True, slots=True)
class TableConfig:
    """Tunable table settings. Record the values you settle on in the journal."""

    min_rows: int = 2
    min_cols: int = 2
    use_text_strategy: bool = True  # Second pass for borderless tables on candidate pages.
    max_empty_cell_ratio: float = 0.5  # Above this the table is suspicious.
    max_mean_cell_words: float = 25.0  # Prose misread as a table has long "cells".
    caption_max_gap: float = 24.0  # Points between a caption block and the table top.
    stitch_max_top_gap: float = 0.15  # Continuation must start in the top 15% of the page.
    stitch_max_bottom_gap: float = 0.15  # Previous part must end in the bottom 15%.


def table_id(doc_id: str, page_number: int, index: int) -> str:
    """Stable id '<doc_id[:12]>-p<page>-t<index>', mirroring the block id scheme."""
    raise NotImplementedError


def extract_page_tables(
    backend: PdfBackend,
    page: Page,
    doc_id: str,
    config: TableConfig | None = None,
) -> list[Table]:
    """Find, clean and return the tables on one native or hybrid page.

    Steps:
        1. ``backend.find_tables(page_number, "lines")``.
        2. If ``use_text_strategy`` and the page has TABLE-candidate blocks that no
           "lines" table covers, run the "text" strategy and keep only tables that
           overlap those candidate blocks (this limits false positives).
        3. Drop detections that ``is_false_positive`` rejects.
        4. Convert with ``raw_table_to_table``, then add captions.
    Skip OCR pages: the text layer they would need does not exist. The service routes
    those to Docling instead.
    """
    raise NotImplementedError


def is_false_positive(raw: RawTable, config: TableConfig | None = None) -> tuple[bool, str]:
    """Decide whether a detection is not really a table, and say why.

    Reject when:
        * fewer than ``min_rows`` rows or ``min_cols`` columns;
        * the mean words per non-empty cell is above ``max_mean_cell_words`` (two
          columns of prose read as a 2-column table);
        * it looks like a signature block: cells mostly "By:", "Name:", "Title:", "Date:",
          underscores, or party names;
        * more than ``max_empty_cell_ratio`` of cells are empty.
    Returns ``(True, reason)`` to reject, ``(False, "")`` to keep.
    """
    raise NotImplementedError


def raw_table_to_table(raw: RawTable, *, page_number: int, doc_id: str, index: int) -> Table:
    """Convert a ``RawTable`` into a ``Table`` with merged cells and header rows.

    Merged cells: PyMuPDF reports a position covered by a merged neighbour with
    ``text=None``. Walk the grid; a None to the right of a real cell extends that cell's
    ``col_span``, a None below extends its ``row_span``. Positions covered by a span get
    no ``TableCell`` of their own.

    Text cleanup: collapse internal newlines to spaces (cells wrap), strip, and apply the
    same ``native.normalize_text`` as body text so ligatures and soft hyphens are gone.

    Header rows: use ``detect_header_rows``. Mark those cells ``is_header=True``.
    """
    raise NotImplementedError


def detect_header_rows(cells: list[list[str]], *, header_names: list[str] | None = None) -> int:
    """Return how many leading rows are headers (0, 1 or 2).

    Signals: the library's ``header_names`` match row 0; row 0 has no digits while the
    body rows are mostly numeric or currency; a second row is a header when it is also
    non-numeric and row 0 has merged cells above it (a grouped header such as
    "Fees (USD)" spanning "Monthly" and "Annual"). Be conservative: a wrong header shifts
    every record key.
    """
    raise NotImplementedError


def find_caption(
    table: Table, blocks: list[Block], config: TableConfig | None = None
) -> str | None:
    """Return the caption text for a table, or None.

    A caption is the nearest block directly above the table (within ``caption_max_gap``
    points, horizontally overlapping it) that is a HEADING, or starts with "Table",
    "Schedule", "Exhibit", "Annex" or "Appendix", or is bold and short. Fall back to the
    nearest block directly below that starts with "Table".
    """
    raise NotImplementedError


def link_table_blocks(page: Page) -> None:
    """Point the page's text blocks at the tables that contain them (in place).

    A block whose bbox is mostly (>= 60% of its area) inside a table bbox gets
    ``block_type = TABLE`` and ``table_id`` set. Chunking then emits the table once, as a
    table chunk, instead of also emitting its fragments as prose. Keep the blocks: their
    word boxes are still the most precise citation targets.
    """
    raise NotImplementedError


def stitch_cross_page_tables(pages: list[Page], config: TableConfig | None = None) -> None:
    """Link a table that continues onto the next page (in place).

    Table B on page n+1 continues table A on page n when: A is the last table on page n
    and ends in the bottom ``stitch_max_bottom_gap`` of the page (ignoring footers);
    B is the first table on page n+1 and starts in the top ``stitch_max_top_gap``
    (ignoring headers); they have the same number of columns; and the column x-ranges
    roughly match. Set ``B.continues_from = A.table_id``. If B repeats A's header row,
    mark it as a header in B too (it is not data).
    """
    raise NotImplementedError


def table_quality_warnings(table: Table) -> list[str]:
    """Return human-readable warnings, e.g. 'empty cells 42%', 'ragged rows', 'no header'.

    Stored on ``Table.warnings`` and used by ``needs_fallback``.
    """
    raise NotImplementedError


def needs_fallback(page: Page, tables: list[Table]) -> tuple[bool, list[str]]:
    """Should this page's tables be re-done by Docling? Return the decision and reasons.

    Yes when: the page is OCR and has TABLE-candidate blocks (no text layer to find cells
    in); or any table has a quality warning for empty cells or ragged rows; or there are
    TABLE-candidate blocks that no table covers. Reasons go into ``Page.warnings``.
    """
    raise NotImplementedError
