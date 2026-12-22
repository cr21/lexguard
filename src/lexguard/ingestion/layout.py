"""Layout analysis: headers and footers, columns, block types and reading order.

Works the same for native and OCR pages, because both arrive here as boxes with text.
All rules are heuristics on geometry and fonts. Day 2 deliberately uses no ML model:
you should understand what a layout model like Docling's is learning before you use one.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np

from lexguard.ingestion.schema import BBox, Block, BlockType, ExtractionMethod, Page


@dataclass(frozen=True, slots=True)
class LayoutConfig:
    """Tunable layout settings."""

    header_band: float = 0.08  # Top share of the page where running headers live.
    footer_band: float = 0.08  # Bottom share where footers and page numbers live.
    min_repeat_share: float = 0.5  # Text must repeat on at least half the pages.
    min_column_gap: float = 18.0  # Points of empty vertical gutter between columns.
    # Points of text that must sit side by side across a gutter to prove it splits columns.
    # One line is ~12 pt: a left logo + right date on one line is not a two-column page.
    min_column_overlap: float = 30.0
    heading_size_ratio: float = 1.15  # Font this much bigger than body text = heading.


# Repeats below this many pages are not evidence: with 1-2 pages only page numbers count.
_MIN_PAGES_FOR_REPEATS = 3

_SPACE_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")
# A valid lowercase Roman numeral (1-3999). The lookahead stops it matching "".
_ROMAN = r"(?=[mdclxvi])m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"
_NUM = rf"(?:#|{_ROMAN})"
_DASH = "[-\u2013\u2014]"  # hyphen, en dash, em dash
# The whole text is a page number: "#", "iv", "- # -", "page #", "# of #", "iv / xii".
_PAGE_NUMBER_SHAPE = (
    rf"(?:page\s+)?(?:{_NUM}|{_DASH}\s*{_NUM}\s*{_DASH}|{_NUM}\s*(?:of|/)\s*{_NUM})"
)
_LONE_NUMBER_RE = re.compile(rf"^{_PAGE_NUMBER_SHAPE}$")
_ROMAN_TOKEN_RE = re.compile(rf"(?<![a-z0-9]){_ROMAN}(?![a-z0-9])")
# Inside longer text, a Roman numeral only counts right after "page " ("Draft - Page iv")
# or after "page # of" ("page # of xii"). Elsewhere "I", "Mix" and "Exhibit C" are words.
_ROMAN_AFTER_PAGE_RE = re.compile(rf"(?<=page ){_ROMAN}(?![a-z0-9])")
_ROMAN_AFTER_OF_RE = re.compile(
    rf"(?:(?<=page # of )|(?<=page #/)|(?<=page # / )){_ROMAN}(?![a-z0-9])"
)
# A signature that is nothing but a page number (Roman numerals already became "#").
_LONE_PAGE_NUM_RE = re.compile(rf"^(?:page\s+)?(?:#|{_DASH}\s*#\s*{_DASH}|#\s*(?:of|/)\s*#)$")


def furniture_signature(text: str) -> str:
    """Normalise text so that repeated headers and footers compare equal.

    Lowercase, collapse whitespace and replace every run of digits with "#", so "Page 3
    of 12" and "Page 4 of 12" both become "page # of #". Roman numerals count as digits,
    but only where a page number can be: as the whole text ("iv", "- iv -") or after
    "page" ("Page iv of xii"). Elsewhere they are ordinary words ("I agree", "Exhibit C").
    """
    signature = _DIGITS_RE.sub("#", _SPACE_RE.sub(" ", text.lower()).strip())
    if _LONE_NUMBER_RE.match(signature):
        return _ROMAN_TOKEN_RE.sub("#", signature)
    signature = _ROMAN_AFTER_PAGE_RE.sub("#", signature)
    return _ROMAN_AFTER_OF_RE.sub("#", signature)


Band = Literal["header", "footer"]


def _band(block: Block, page: Page, cfg: LayoutConfig) -> Band | None:
    """Which furniture band the block's vertical centre falls in, if any.

    The centre, not "entirely inside": real headers often cross the band edge by a few
    points (a second line, a bigger font, OCR boxes after deskew). Being in the band is
    only half the test; repetition (or being a page number) is what protects body text.
    """
    centre_y = (block.bbox.y0 + block.bbox.y1) / 2
    if centre_y <= page.height * cfg.header_band:
        return "header"
    if centre_y >= page.height * (1 - cfg.footer_band):
        return "footer"
    return None


def mark_headers_and_footers(pages: list[Page], config: LayoutConfig | None = None) -> None:
    """Set ``block_type`` to HEADER or FOOTER on repeated page furniture (in place).

    A block is furniture when it sits inside the top or bottom band AND its
    ``furniture_signature`` appears in the same band on at least ``min_repeat_share`` of
    pages. A lone page number in the footer band is a FOOTER even without repeats.

    Careful: do not mark the document title on page 1 or a clause that happens to sit near
    the top of one page. Requiring repetition is what protects real content. With one or
    two pages, only mark lone page numbers.
    """
    if not pages:
        return
    cfg = config or LayoutConfig()

    # Pass 1: find band candidates once, and count each signature once per page per band.
    candidates: list[tuple[Block, str, Band]] = []
    page_counts: dict[Band, Counter[str]] = {"header": Counter(), "footer": Counter()}
    for page in pages:
        seen: dict[Band, set[str]] = {"header": set(), "footer": set()}
        for block in page.blocks:
            band = _band(block, page, cfg)
            if band is None:
                continue
            signature = furniture_signature(block.text)
            if not signature:
                continue
            candidates.append((block, signature, band))
            seen[band].add(signature)
        for band, signatures in seen.items():
            page_counts[band].update(signatures)

    # Pass 2: label. Runs once, after every page has been counted.
    min_pages = cfg.min_repeat_share * len(pages)
    trust_repeats = len(pages) >= _MIN_PAGES_FOR_REPEATS
    for block, signature, band in candidates:
        repeated = trust_repeats and page_counts[band][signature] >= min_pages
        if band == "header" and repeated:
            block.block_type = BlockType.HEADER
        elif band == "footer" and (repeated or _LONE_PAGE_NUM_RE.match(signature)):
            block.block_type = BlockType.FOOTER


# A block wider than this share of the text area cannot fit inside one of two columns
# (each is under half, the gutter takes the rest), so it spans columns or the page is
# single-column. Either way it says nothing about where gutters are.
_SPANNING_SHARE = 0.5
# An x position counts as empty when the text covering it is at most this share of the
# densest x position. Lets a short centred heading cross a long gutter without closing it.
_EMPTY_COVERAGE_SHARE = 0.15
# A block "uses" a column when it overlaps it by more than this share of the narrower of
# the two. 0.25 ignores a ragged line poking into the next column, but catches a centred
# heading that straddles the gutter.
_COLUMN_OVERLAP_SHARE = 0.25
_FURNITURE = frozenset({BlockType.HEADER, BlockType.FOOTER})


def _layout_blocks(blocks: list[Block]) -> list[Block]:
    """Blocks that shape the page: visible body text, not headers, footers or blanks."""
    return [
        b
        for b in blocks
        if b.block_type not in _FURNITURE and not b.is_hidden_text and b.text.strip()
    ]


def _side_by_side_height(left: list[Block], right: list[Block]) -> float:
    """Total height (points) where text exists both left and right of a gutter."""
    total = 0.0
    for interval in _merge_intervals([(b.bbox.y0, b.bbox.y1) for b in left]):
        for other in _merge_intervals([(b.bbox.y0, b.bbox.y1) for b in right]):
            total += max(0.0, min(interval[1], other[1]) - max(interval[0], other[0]))
    return total


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of 1-D intervals, sorted, with overlapping ones merged."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def detect_columns(
    blocks: list[Block], page_width: float, config: LayoutConfig | None = None
) -> list[tuple[float, float]]:
    """Find column x-ranges from vertical gutters, ignoring furniture and full-width blocks.

    Method: build a histogram of x-coverage of body blocks across the page width, then find
    empty runs wider than ``min_column_gap`` that are not at the page edges. N gutters ->
    N+1 columns. Return ``[(x_start, x_end), ...]`` left to right; a single-column page
    returns one range.

    Details:
        * Coverage is weighted by block height (1 pt bins), so a short centred heading
          over the gutter barely registers next to the columns' text. A run counts as
          empty when its coverage is at most ``_EMPTY_COVERAGE_SHARE`` of the peak.
        * Blocks wider than half the text area are left out of the histogram: they span
          columns (a centred title) or the page has one column.
        * Each candidate gutter must have at least ``min_column_overlap`` points of text
          side by side across it. That rejects a heading and a right-aligned date on
          different lines, and a left/right header on one line.
        * Ranges run from the text's left edge to the first gutter, between gutters, and
          from the last gutter to the text's right edge.
    """
    cfg = config or LayoutConfig()
    body = _layout_blocks(blocks)
    if not body:
        return [(0.0, page_width)]

    left_edge = max(0.0, min(b.bbox.x0 for b in body))
    right_edge = min(page_width, max(b.bbox.x1 for b in body))
    text_width = right_edge - left_edge
    narrow = [b for b in body if b.bbox.width <= _SPANNING_SHARE * text_width]
    if len(narrow) < 2 or text_width <= 0:
        return [(left_edge, right_edge)]

    # Height-weighted coverage, one bin per point, starting at left_edge.
    origin = math.floor(left_edge)
    coverage = np.zeros(math.ceil(right_edge) - origin + 1)
    for b in narrow:
        start = max(0, math.floor(b.bbox.x0) - origin)
        end = min(len(coverage), math.ceil(b.bbox.x1) - origin)
        coverage[start:end] += b.bbox.height
    filled = np.flatnonzero(coverage > _EMPTY_COVERAGE_SHARE * coverage.max())

    # Interior empty runs: gaps between consecutive filled bins. Edges never count.
    gutters: list[tuple[float, float]] = []
    for before, after in itertools.pairwise(filled.tolist()):
        if after - before - 1 < cfg.min_column_gap:
            continue
        # Snap the run to real block edges. Blocks crossing its middle (a centred
        # heading) belong to neither side; low coverage let them through above.
        middle = origin + (before + 1 + after) / 2
        left = [b for b in narrow if b.bbox.x1 <= middle]
        right = [b for b in narrow if b.bbox.x0 >= middle]
        if not left or not right:
            continue
        gutter = (max(b.bbox.x1 for b in left), min(b.bbox.x0 for b in right))
        if gutter[1] - gutter[0] < cfg.min_column_gap:
            continue
        if _side_by_side_height(left, right) >= cfg.min_column_overlap:
            gutters.append(gutter)

    edges = [left_edge, *(x for gutter in gutters for x in gutter), right_edge]
    return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]


def assign_columns(blocks: list[Block], columns: list[tuple[float, float]]) -> None:
    """Set ``Block.column`` from the column ranges (in place).

    A block wider than one column (a centred title, a full-width clause heading) gets
    ``column = None``: it spans columns and acts as a separator in reading order.

    Rules, per block:
        * It "uses" a column when it overlaps it by more than ``_COLUMN_OVERLAP_SHARE`` of
          the narrower of the two (block or column). So a ragged line poking a few points
          into the next column does not count, but a centred heading over the gutter does.
        * Uses exactly one column -> that column. Uses two or more -> None (spanning).
        * Uses none: its centre is in a gutter -> None; it is off to the side of the text
          (a margin note, a page number outside the text area) -> the nearest column.
        * A zero-width box is placed by its centre alone.
    With one column every block gets 0; with no columns every block gets None.
    """
    for block in blocks:
        block.column = _column_of(block.bbox, columns)


def _column_of(bbox: BBox, columns: list[tuple[float, float]]) -> int | None:
    """Index of the one column ``bbox`` belongs to, or None if it spans or sits in a gutter."""
    if not columns:
        return None
    used = [
        index
        for index, (start, end) in enumerate(columns)
        if min(bbox.x1, end) - max(bbox.x0, start)
        > _COLUMN_OVERLAP_SHARE * min(bbox.width, end - start)
    ]
    if len(used) == 1:
        return used[0]
    if len(used) > 1:
        return None

    centre = (bbox.x0 + bbox.x1) / 2
    for index, (start, end) in enumerate(columns):
        if start <= centre <= end:
            return index  # A zero-width box inside a column.
    if columns[0][0] < centre < columns[-1][1]:
        return None  # In a gutter: belongs to neither side.
    return 0 if centre <= columns[0][0] else len(columns) - 1


def reading_order(
    blocks: list[Block],
    page_width: float,
    page_height: float,
    *,
    config: LayoutConfig | None = None,
) -> list[Block]:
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

    How the cut works (``_xy_cut``), on the body blocks only:
        * Find columns with ``detect_columns`` and place each block with the same rule as
          ``assign_columns``. ``Block.column`` is not trusted: this function works on its
          own, whether or not columns were assigned before.
        * Several columns: blocks that span them (``None``: a centred title, a full-width
          clause) are the horizontal cuts. Between two cuts is a band; inside a band each
          column is read top to bottom, left column first, then the cut itself.
        * One column: cut at the widest empty horizontal strip and handle each half the
          same way, so two sections with different gutters each find their own. With no
          empty strip left, read top to bottom, then left to right.
        * Every recursive call works on fewer blocks, so the recursion always ends.
    Order of the result: HEADER blocks, body, FOOTNOTE blocks, FOOTER blocks; each of the
    three non-body groups top to bottom. The input list is not changed; the blocks in it
    get their ``reading_order`` renumbered 0..n-1.
    """
    del page_height  # Bands come from the blocks themselves; kept for the API.

    def top_down(group: list[Block]) -> list[Block]:
        return sorted(group, key=lambda b: (b.bbox.y0, b.bbox.x0))

    headers = top_down([b for b in blocks if b.block_type == BlockType.HEADER])
    footers = top_down([b for b in blocks if b.block_type == BlockType.FOOTER])
    footnotes = top_down([b for b in blocks if b.block_type == BlockType.FOOTNOTE])
    special = {BlockType.HEADER, BlockType.FOOTER, BlockType.FOOTNOTE}
    body = [b for b in blocks if b.block_type not in special]

    ordered = [*headers, *_xy_cut(body, page_width, config), *footnotes, *footers]
    for index, block in enumerate(ordered):
        block.reading_order = index
    return ordered


def _xy_cut(blocks: list[Block], page_width: float, config: LayoutConfig | None) -> list[Block]:
    """Body blocks in reading order (see ``reading_order``)."""
    if len(blocks) <= 1:
        return list(blocks)

    columns = detect_columns(blocks, page_width, config)
    if len(columns) > 1:
        return _read_columns(blocks, columns, page_width, config)

    bands = _horizontal_bands(blocks)
    if len(bands) > 1:
        return [block for band in bands for block in _xy_cut(band, page_width, config)]
    return sorted(blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))


def _read_columns(
    blocks: list[Block],
    columns: list[tuple[float, float]],
    page_width: float,
    config: LayoutConfig | None,
) -> list[Block]:
    """Bands between spanning blocks; in each band, columns left to right."""
    placed = [(block, _column_of(block.bbox, columns)) for block in blocks]
    cuts = sorted((b for b, column in placed if column is None), key=_centre_y)
    cut_centres = [_centre_y(cut) for cut in cuts]

    # bands[k][c]: blocks of column c below cut k-1 and above cut k.
    bands: list[list[list[Block]]] = [[[] for _ in columns] for _ in range(len(cuts) + 1)]
    for block, column in placed:
        if column is not None:
            band = sum(centre < _centre_y(block) for centre in cut_centres)
            bands[band][column].append(block)

    ordered: list[Block] = []
    for index, band_columns in enumerate(bands):
        for column_blocks in band_columns:
            ordered.extend(_xy_cut(column_blocks, page_width, config))
        if index < len(cuts):
            ordered.append(cuts[index])
    return ordered


def _horizontal_bands(blocks: list[Block]) -> list[list[Block]]:
    """Split once, at the widest empty horizontal strip (classic XY-cut): [above, below].

    Only the widest gap: cutting at every gap would slice a two-column section into
    one band per row and read it row by row. The halves are cut again recursively.
    """
    strips = _merge_intervals([(b.bbox.y0, b.bbox.y1) for b in blocks])
    if len(strips) < 2:
        return [blocks]
    widest = max(range(len(strips) - 1), key=lambda i: strips[i + 1][0] - strips[i][1])
    cut = strips[widest][1]
    above = [b for b in blocks if b.bbox.y0 <= cut]
    below = [b for b in blocks if b.bbox.y0 > cut]
    return [above, below]


def _centre_y(block: Block) -> float:
    return (block.bbox.y0 + block.bbox.y1) / 2


def body_font_size(blocks: list[Block]) -> float | None:
    """The most common font size on the page, weighted by characters. None for OCR pages.

    Each block votes for its size with its number of visible characters, so one long
    paragraph outweighs a handful of short headings. Sizes are rounded to 0.1 pt so
    10.98 and 11.0 vote together. Furniture and hidden text do not vote. A tie goes to
    the smaller size: body text is rarely bigger than the text competing with it.
    """
    votes: Counter[float] = Counter()
    for block in _layout_blocks(blocks):
        if block.method == ExtractionMethod.OCR or block.font_size is None:
            continue
        votes[round(block.font_size, 1)] += sum(not c.isspace() for c in block.text)
    if not votes:
        return None
    return max(votes, key=lambda size: (votes[size], -size))


# ---- classify_block_type: thresholds and patterns ----------------------------------
_MAX_HEADING_WORDS = 15  # "short": headings and titles are at most this many words.
_TITLE_SIZE_RATIO = 1.4  # A title's font is at least this much bigger than body text.
_TITLE_TOP_SHARE = 1 / 3  # ... and it sits in the top third of page 1.
_FOOTNOTE_SIZE_RATIO = 0.85  # A footnote's font is at most this share of body text.
_FOOTNOTE_TOP_SHARE = 0.75  # ... and it starts in the bottom quarter of the page.
_TABLE_MIN_CELLS = 6  # Fragments separated by 2+ spaces or tabs.
_TABLE_MAX_MEAN_CELL = 20  # Mean characters per fragment.

_SIGNATURE_RE = re.compile(
    r"^\s*(?:in\s+witness\s+whereof\b|(?:by|name|title|its|date|signature)\s*:)",
    re.IGNORECASE,
)
_SIGNATURE_LINE_RE = re.compile(r"_{4,}")  # "By: ________"
# Footnote markers: a bare number (no "." or ")" - that would be a clause), a symbol or a
# superscript digit, then text: "1 See Section 4.", "* Excludes VAT.", "² Ibid."
_FOOTNOTE_RE = re.compile(
    r"^\s*(?:\d{1,3}|[*\u2020\u2021\u00a7]+|[\u00b9\u00b2\u00b3\u2070-\u2079]+)\s*\S"
)
# Structural headings: "ARTICLE IV", "Section 3.2", "Schedule A", "Exhibit 1".
_STRUCTURE_RE = re.compile(
    r"^\s*(?:article|section|schedule|exhibit|annex|appendix|part)\s+"
    r"(?:\d+(?:\.\d+)*|[ivxlc]+|[a-z])\b",
    re.IGNORECASE,
)
# Decimal clause numbers: "12.", "12.3", "12.3.1." (a dot is required, so "2024" is not one).
_CLAUSE_NUMBER_RE = re.compile(r"^\s*(?:\d{1,3}(?:\.\d{1,3})+\.?|\d{1,3}\.)(?=\s)")
# List markers: "(a)", "(iv)", "(12)", "a)", "a.", "iv.", "A.", bullets and dashes.
_LIST_MARKER_RE = re.compile(
    r"^\s*(?:\((?:[a-z]{1,2}|[ivxlc]{1,6}|\d{1,3})\)|[a-z]\)|(?:[a-z]|[ivxlc]{1,6})\.(?=\s)"
    r"|[\u2022\u25cf\u25aa\u25e6\u2023\u2043\u2013\u2014-](?=\s))",
    re.IGNORECASE,
)
_TABLE_SPLIT_RE = re.compile(r"\s{2,}|\t")


def classify_block_type(
    block: Block,
    body_size: float | None,
    page_height: float,
    *,
    config: LayoutConfig | None = None,
) -> BlockType:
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

    Rules run in this order; the first match wins:
        1. HEADER / FOOTER already set by ``mark_headers_and_footers`` -> unchanged.
        2. SIGNATURE: starts with "IN WITNESS WHEREOF", "By:", "Name:", "Title:", "Its:",
           "Date:" or "Signature:", or is short with a "____" signature line. Position
           in the document is not known here, so "near the end" is not checked.
        3. TITLE: page 1, top third, short, font >= 1.4x body. Native text only.
        4. FOOTNOTE: bottom quarter, starts with a bare number or symbol ("1 See ...",
           not "1. Term"), and a font <= 0.85x body. OCR has no font, so there the
           marker and the position must do.
        5. TABLE candidate: 6+ fragments split by runs of 2+ spaces, mean <= 20 chars.
        6. "ARTICLE IV ..." / "Section 3.2 ..." / decimal clause numbers ("12.3 ...",
           "1. ..."): HEADING when short with no final period (or the rest is in capitals),
           otherwise LIST_ITEM: a numbered provision.
        7. List markers "(a)", "(iv)", "a.", bullets -> LIST_ITEM, however short.
        8. HEADING by look, when short: font >= ``heading_size_ratio`` x body; or bold
           with no final period; or ALL CAPITALS with no final period (works on OCR).
        9. Otherwise PARAGRAPH.
    Box height is not used for OCR: one block's height mixes line count and font size,
    so without the page's other lines it says nothing reliable.
    """
    if block.block_type in _FURNITURE:
        return block.block_type
    cfg = config or LayoutConfig()
    text = block.text.strip()
    if not text:
        return BlockType.UNKNOWN

    words = len(text.split())
    short = words <= _MAX_HEADING_WORDS
    no_final_period = not text.endswith((".", ";", ","))
    size_ratio: float | None = None  # None on OCR blocks: no font size to compare.
    if body_size and block.font_size is not None:
        size_ratio = block.font_size / body_size

    if _SIGNATURE_RE.match(text) or (short and _SIGNATURE_LINE_RE.search(text)):
        return BlockType.SIGNATURE

    in_top_third = block.bbox.y0 < page_height * _TITLE_TOP_SHARE
    if (
        block.page_number == 1
        and in_top_third
        and short
        and size_ratio is not None
        and size_ratio >= _TITLE_SIZE_RATIO
    ):
        return BlockType.TITLE

    in_bottom_quarter = block.bbox.y0 >= page_height * _FOOTNOTE_TOP_SHARE
    small_or_unknown = size_ratio is None or size_ratio <= _FOOTNOTE_SIZE_RATIO
    footnote_marker = _FOOTNOTE_RE.match(text) and not _CLAUSE_NUMBER_RE.match(text)
    if in_bottom_quarter and small_or_unknown and footnote_marker:
        return BlockType.FOOTNOTE

    cells = [c for c in _TABLE_SPLIT_RE.split(text) if c]
    if len(cells) >= _TABLE_MIN_CELLS and sum(map(len, cells)) / len(cells) <= _TABLE_MAX_MEAN_CELL:
        return BlockType.TABLE

    numbered = _STRUCTURE_RE.match(text) or _CLAUSE_NUMBER_RE.match(text)
    if numbered:
        rest = text[numbered.end() :].strip()
        if short and (no_final_period or rest.isupper()):
            return BlockType.HEADING
        return BlockType.LIST_ITEM

    if _LIST_MARKER_RE.match(text):
        return BlockType.LIST_ITEM

    if short:
        if size_ratio is not None and size_ratio >= cfg.heading_size_ratio:
            return BlockType.HEADING
        if block.is_bold and no_final_period:
            return BlockType.HEADING
        letters = [c for c in text if c.isalpha()]
        if len(letters) >= 3 and text.isupper() and no_final_period:
            return BlockType.HEADING
    return BlockType.PARAGRAPH


def merge_bboxes(boxes: list[BBox]) -> BBox:
    """Union of a non-empty list of boxes. Raise ValueError for an empty list."""
    if not boxes:
        raise ValueError("merge_bboxes needs at least one box")
    return BBox(
        x0=min(b.x0 for b in boxes),
        y0=min(b.y0 for b in boxes),
        x1=max(b.x1 for b in boxes),
        y1=max(b.y1 for b in boxes),
    )
