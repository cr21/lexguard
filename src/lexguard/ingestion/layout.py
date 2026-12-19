"""Layout analysis: headers and footers, columns, block types and reading order.

Works the same for native and OCR pages, because both arrive here as boxes with text.
All rules are heuristics on geometry and fonts. Day 2 deliberately uses no ML model:
you should understand what a layout model like Docling's is learning before you use one.
"""

from __future__ import annotations

from dataclasses import dataclass

from lexguard.ingestion.schema import BBox, Block, BlockType, Page


@dataclass(frozen=True, slots=True)
class LayoutConfig:
    """Tunable layout settings."""

    header_band: float = 0.08  # Top share of the page where running headers live.
    footer_band: float = 0.08  # Bottom share where footers and page numbers live.
    min_repeat_share: float = 0.5  # Text must repeat on at least half the pages.
    min_column_gap: float = 18.0  # Points of empty vertical gutter between columns.
    heading_size_ratio: float = 1.15  # Font this much bigger than body text = heading.


def furniture_signature(text: str) -> str:
    """Normalise text so that repeated headers and footers compare equal.

    Lowercase, collapse whitespace and replace every run of digits with "#", so "Page 3
    of 12" and "Page 4 of 12" both become "page # of #". Roman numerals count as digits.
    """
    raise NotImplementedError


def mark_headers_and_footers(pages: list[Page], config: LayoutConfig | None = None) -> None:
    """Set ``block_type`` to HEADER or FOOTER on repeated page furniture (in place).

    A block is furniture when it sits inside the top or bottom band AND its
    ``furniture_signature`` appears in the same band on at least ``min_repeat_share`` of
    pages. A lone page number in the footer band is a FOOTER even without repeats.

    Careful: do not mark the document title on page 1 or a clause that happens to sit near
    the top of one page. Requiring repetition is what protects real content. With one or
    two pages, only mark lone page numbers.
    """
    raise NotImplementedError


def detect_columns(
    blocks: list[Block], page_width: float, config: LayoutConfig | None = None
) -> list[tuple[float, float]]:
    """Find column x-ranges from vertical gutters, ignoring furniture and full-width blocks.

    Method: build a histogram of x-coverage of body blocks across the page width, then find
    empty runs wider than ``min_column_gap`` that are not at the page edges. N gutters ->
    N+1 columns. Return ``[(x_start, x_end), ...]`` left to right; a single-column page
    returns one range.
    """
    raise NotImplementedError


def assign_columns(blocks: list[Block], columns: list[tuple[float, float]]) -> None:
    """Set ``Block.column`` from the column ranges (in place).

    A block wider than one column (a centred title, a full-width clause heading) gets
    ``column = None``: it spans columns and acts as a separator in reading order.
    """
    raise NotImplementedError


def reading_order(blocks: list[Block], page_width: float, page_height: float) -> list[Block]:
    """Return blocks in the order a person reads them, with ``reading_order`` renumbered.

    Use recursive XY-cut:
        1. Split the page horizontally at full-width blocks and wide horizontal gaps.
        2. Inside each band, split vertically at column gutters.
        3. Read bands top to bottom; inside a band read columns left to right, each
           column top to bottom.
    Furniture (HEADER/FOOTER) goes first and last respectively, so it is easy to drop.
    Footnotes go after body text of the same page.

    Known failure cases to mention in interviews: sidebars, text wrapped around images,
    tables (cells look like tiny columns) and rotated pages.
    """
    raise NotImplementedError


def body_font_size(blocks: list[Block]) -> float | None:
    """The most common font size on the page, weighted by characters. None for OCR pages."""
    raise NotImplementedError


def classify_block_type(block: Block, body_size: float | None, page_height: float) -> BlockType:
    """Assign a type from text patterns, font and position. Leave furniture alone.

    Heuristics:
        * HEADING: bigger or bold font, short (under ~15 words), no final period, or a
          clause number like "12.", "ARTICLE IV", "Section 3.2".
        * LIST_ITEM: starts with "(a)", "(i)", "1.", a bullet.
        * SIGNATURE: "By:", "Name:", "Title:", "IN WITNESS WHEREOF" near the end.
        * FOOTNOTE: small font in the bottom quarter starting with a digit or symbol.
        * TABLE: many short aligned fragments; just a candidate on Day 2.
        * Otherwise PARAGRAPH.
    OCR pages have no font sizes, so fall back to box height and text patterns.
    """
    raise NotImplementedError


def merge_bboxes(boxes: list[BBox]) -> BBox:
    """Union of a non-empty list of boxes. Raise ValueError for an empty list."""
    raise NotImplementedError
