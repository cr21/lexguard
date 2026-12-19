"""Turn text-layer spans into clean lines and draft blocks (no OCR here).

The PDF text layer is a bag of positioned glyph runs, not paragraphs. This module groups
spans into lines and lines into draft blocks, and cleans the text. ``layout`` then decides
block types, columns and reading order.
"""

from __future__ import annotations

from dataclasses import dataclass

from lexguard.ingestion.backend import RawSpan
from lexguard.ingestion.schema import BBox

LIGATURES: dict[str, str] = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
}


@dataclass(slots=True)
class DraftLine:
    """Spans on the same baseline, left to right."""

    text: str
    bbox: BBox
    font_size: float  # Median span size.
    is_bold: bool  # True when most characters are bold.
    is_hidden: bool


@dataclass(slots=True)
class DraftBlock:
    """Consecutive lines that belong together, before typing and ordering."""

    lines: list[DraftLine]
    bbox: BBox

    @property
    def text(self) -> str:
        """Lines joined with spaces after de-hyphenation (see ``join_lines``)."""
        raise NotImplementedError


def normalize_text(text: str) -> str:
    """Clean extracted text without changing its meaning.

    Steps:
        * Expand ligatures (``LIGATURES``) so "deﬁned" matches "defined".
        * Apply Unicode NFKC, except keep section signs and curly quotes as they are
          (legal citations rely on them).
        * Remove soft hyphens (U+00AD) and zero-width characters.
        * Collapse runs of spaces; keep newlines.
    Do NOT lowercase, strip punctuation or change numbers: "12.3(b)" must survive.
    """
    raise NotImplementedError


def group_spans_into_lines(spans: list[RawSpan], *, y_tolerance: float = 2.0) -> list[DraftLine]:
    """Group spans whose vertical centres are within ``y_tolerance`` points.

    Sort each line's spans by x0 and insert a space where the gap between spans is wider
    than about a quarter of the font size. Two columns side by side give lines at the
    same y: do NOT merge across a wide horizontal gap (more than ~3x the font size); keep
    them as separate lines so column detection can see them.
    """
    raise NotImplementedError


def group_lines_into_blocks(
    lines: list[DraftLine], *, max_gap_ratio: float = 0.8
) -> list[DraftBlock]:
    """Merge vertically adjacent lines into blocks.

    Start a new block when:
        * the vertical gap is bigger than ``max_gap_ratio`` x the line height,
        * the font size or boldness changes (a heading ends),
        * the left edges differ by more than a few points (a new indented list item),
        * the line starts with a clause number such as "12.", "(a)" or "Section 4".
    """
    raise NotImplementedError


def join_lines(lines: list[str]) -> str:
    """Join wrapped lines into one string, repairing hyphenation.

    "indemni-" + "fication" -> "indemnification", but "non-" + "compete" ->
    "non-compete". Keep the hyphen when the joined word is not a dictionary-like word
    or when the next line starts with a capital. Document the rule you choose.
    """
    raise NotImplementedError
