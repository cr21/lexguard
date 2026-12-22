"""Turn text-layer spans into clean lines and draft blocks (no OCR here).

The PDF text layer is a bag of positioned glyph runs, not paragraphs. This module groups
spans into lines and lines into draft blocks, and cleans the text. ``layout`` then decides
block types, columns and reading order.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from lexguard.ingestion.backend import RawSpan
from lexguard.ingestion.schema import BBox

LIGATURES: dict[str, str] = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
}

# Typed with ``str | int | None`` values because that is what ``str.maketrans`` accepts
# (``dict`` is invariant, so ``dict[str, str | None]`` is rejected by mypy).
INVISIBLE_CHARS: dict[str, str | int | None] = {
    "\u00ad": None,  # Soft hyphen (SHY)
    "\u200b": None,  # Zero-width space (ZWSP)
    "\u200c": None,  # Zero-width non-joiner (ZWNJ)
    "\u200d": None,  # Zero-width joiner (ZWJ)
    "\u2060": None,  # Word joiner (WJ)
    "\ufeff": None,  # Zero-width no-break space / BOM (ZWNBSP)
}

# Matches the entire Unicode Basic Multilingual Plane Private Use Area (U+E000 to U+F8FF)
PUA_RE = re.compile(r"[\ue000-\uf8ff]")

# Matches horizontal whitespace (spaces, tabs, non-breaking spaces) but keeps \n
HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
# Characters to protect from NFKC normalization (e.g., § and curly quotes)
# Written as escapes: section sign, left/right double quotes, left/right single quotes.
PRESERVE_CHARS = "\u00a7\u201c\u201d\u2018\u2019"

# Prefixes that keep their hyphen when a line breaks right after them, used only when the
# document itself gives no evidence (see ``join_lines``): "non-" + "compete" ->
# "non-compete", "self-" + "insured" -> "self-insured".
#
# Deliberately SHORT. Short prefixes such as "re", "pro", "sub", "un", "ex", "inter" and
# "under" also begin ordinary words that typesetters split at exactly that point
# ("re-quired", "pro-vided", "sub-ject", "un-der"), so listing them kept the hyphen inside
# common words. Every prefix here almost always forms a hyphenated compound in contracts.
HYPHENATED_PREFIXES = frozenset({"anti", "cross", "non", "self", "semi", "third", "two"})

# A word, including internal hyphens ("non-compete"); used to build a document vocabulary.
WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")

# Matches realistic legal clause/list prefixes at the start of a line:
#   - Decimal/hierarchical numbers up to 3 digits per segment: "12.", "12.3(b)", "4)"
#   - Parenthetical/lettered/Roman list items: "(a)", "(iv)", "(1)", "a.", "B)"
#   - Structural legal headings: "Section 4", "Section 4.2", "Section 4.", "Article II",
#     "Clause 12.1", "Exhibit A"
# Known trade-off: a single letter + "." also matches a line that starts with an initial
# ("A. Smith, Director"). A regex cannot tell "A. Smith" from "a. Seller shall", and
# excluding "letter + capitalised word" (an earlier attempt) also dropped real list items,
# because IGNORECASE made "[A-Z][a-z]+" match every word. A false match only starts a new
# draft block, and a line opening with an initial is usually a signature line that should
# stand alone anyway.
CLAUSE_START_RE = re.compile(
    r"^(?:"
    r"\d{1,3}(?:\.\d{1,3})*(?:(?:\([a-zA-Z0-9]+\))+[\.\)]?|[\.\)])"
    r"|\((?:[a-zA-Z0-9]{1,4}|[ivxlcdmIVXLCDM]+)\)"
    r"|[a-zA-Z][\.\)]"
    r"|(?:Section|Sec\.|Article|Art\.|Clause|Paragraph|Para\.|Exhibit|Schedule|Appendix)"
    r"\s+[A-Z0-9]+(?:\.[A-Z0-9]+)*"  # "4", "4.2", "II", "A"
    r"(?:\([a-zA-Z0-9]+\))*"  # Optional sub-clause labels: "4.2(a)", "4.2(a)(iii)"
    r"[\.\)]?"  # Optional trailing "." or ")": "Section 4."
    r")(?:\s|$)",
    re.IGNORECASE,
)

# Matches a trailing hyphenated word fragment at the end of a line (e.g., "indemni-")
TRAILING_HYPHEN_RE = re.compile(r"([A-Za-z]+)-$")

# Matches the leading word token at the start of the next line (e.g., "fication" or "12.3")
LEADING_WORD_RE = re.compile(r"^([A-Za-z0-9-]+)")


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
        return join_lines(lines=[line.text for line in self.lines])


def safe_nfkc(text: str, preserve: str = PRESERVE_CHARS) -> str:
    """
    * Apply Unicode NFKC, except keep section signs and curly quotes as they are
          (legal citations rely on them).
    """
    if not preserve:
        return unicodedata.normalize("NFKC", text)
    to_placeholder: dict[str, str | int | None] = {
        ch: chr(0xE000 + i) for i, ch in enumerate(preserve)
    }
    from_placeholder: dict[str, str | int | None] = {
        chr(0xE000 + i): ch for i, ch in enumerate(preserve)
    }
    # 1. Replace protected characters with safe placeholders
    protected_text = text.translate(str.maketrans(to_placeholder))
    normalize_text = unicodedata.normalize("NFKC", protected_text)
    return normalize_text.translate(str.maketrans(from_placeholder))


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
    # 1. Expand explicit ligatures
    ligatures_table = str.maketrans(LIGATURES)
    text = text.translate(ligatures_table)
    # 2.1 Strip raw PDF PUA glyphs so they don't collide with safe_nfkc placeholders
    text = PUA_RE.sub("", text)
    # 2.2 Apply NFKC while protecting section signs (§) and curly quotes
    text = safe_nfkc(text, preserve=PRESERVE_CHARS)
    # 3. Strip soft hyphens and zero-width characters
    text = text.translate(str.maketrans(INVISIBLE_CHARS))
    # 4. Collapse runs of horizontal spaces while keeping newlines intact
    text = HORIZONTAL_SPACE_RE.sub(" ", text)
    return text


def _ycenter(span: RawSpan) -> float:
    return (span.y0 + span.y1) / 2.0


def _build_draft_line(line_spans: list[RawSpan]) -> DraftLine:
    """Assemble a finalized horizontal group of spans into a single DraftLine."""
    parts: list[str] = [line_spans[0].text]
    for prev, curr in pairwise(line_spans):
        gap = curr.x0 - prev.x1
        ref_font_size = min(prev.font_size, curr.font_size)
        # Insert a space if the gap is wider than ~1/4 of the font size,
        # avoiding duplicate spaces if the PDF span already starts/ends with one.
        if (
            gap > 0.25 * ref_font_size
            and not parts[-1].endswith(" ")
            and not curr.text.startswith(" ")
        ):
            parts.append(" ")
        parts.append(curr.text)
    merged_box = BBox(
        x0=min(s.x0 for s in line_spans),
        y0=min(s.y0 for s in line_spans),
        x1=max(s.x1 for s in line_spans),
        y1=max(s.y1 for s in line_spans),
    )
    font_size = float(median(s.font_size for s in line_spans))
    total_chars = sum(1 for s in line_spans for ch in s.text if not ch.isspace()) or 1
    bold_chars = sum(1 for s in line_spans if s.is_bold for ch in s.text if not ch.isspace())
    is_bold = bold_chars > (total_chars / 2)
    is_hidden = all(s.is_invisible or s.color == 0xFFFFFF for s in line_spans)
    return DraftLine(
        text="".join(parts),
        bbox=merged_box,
        font_size=font_size,
        is_bold=is_bold,
        is_hidden=is_hidden,
    )


def group_spans_into_lines(
    spans: list[RawSpan], *, y_tolerance: float = 2.0, column_gap_ratio: float = 1.5
) -> list[DraftLine]:
    """Group spans whose vertical centres are within ``y_tolerance`` points.

    Sort each line's spans by x0 and insert a space where the gap between spans is wider
    than about a quarter of the font size. Two columns side by side give lines at the
    same y: do NOT merge across a wide horizontal gap (more than ``column_gap_ratio`` x
    the font size); keep them as separate lines so column detection can see them.
    """
    if not spans:
        return []

    # 1 . sort spans top to bottom by vertical midpoint (all the blocks having same
    # vertical midpoints are in same line)
    sorted_spans = sorted(spans, key=_ycenter)

    # 2. Cluster into vertical rows using a running y-center average
    raw_rows: list[list[RawSpan]] = []
    current_row: list[RawSpan] = [sorted_spans[0]]
    row_y_sum = _ycenter(sorted_spans[0])
    for span in sorted_spans[1:]:
        span_y = _ycenter(span)
        row_y_avg = row_y_sum / len(current_row)
        if abs(span_y - row_y_avg) <= y_tolerance:
            current_row.append(span)
            row_y_sum += span_y
        else:
            raw_rows.append(current_row)
            current_row = [span]
            row_y_sum = span_y
    raw_rows.append(current_row)

    # 3. Sort each row left-to-right and split across wide column gaps
    # (> column_gap_ratio * font_size)
    lines: list[DraftLine] = []
    for row in raw_rows:
        row.sort(key=lambda s: s.x0)
        current_group: list[RawSpan] = [row[0]]
        for prev, curr in pairwise(row):
            gap = curr.x0 - prev.x1
            ref_font_size = min(prev.font_size, curr.font_size)
            if gap > column_gap_ratio * ref_font_size:
                lines.append(_build_draft_line(current_group))
                current_group = [curr]
            else:
                current_group.append(curr)
        lines.append(_build_draft_line(current_group))
    return lines


def _line_height(line: DraftLine) -> float:
    """Return the line's bounding-box height, falling back to font_size if flat."""
    height = line.bbox.y1 - line.bbox.y0
    return height if height > 0 else line.font_size


def _build_draft_block(block_lines: list[DraftLine]) -> DraftBlock:
    """Assemble a finalized vertical sequence of lines into a single DraftBlock."""
    merged_bbox = BBox(
        x0=min(line.bbox.x0 for line in block_lines),
        y0=min(line.bbox.y0 for line in block_lines),
        x1=max(line.bbox.x1 for line in block_lines),
        y1=max(line.bbox.y1 for line in block_lines),
    )
    return DraftBlock(lines=block_lines, bbox=merged_bbox)


def _horizontal_overlap(a: BBox, b: BBox) -> float:
    """Width in points shared by two boxes' x-ranges; 0 or less means side by side."""
    return min(a.x1, b.x1) - max(a.x0, b.x0)


def _starts_new_block(
    block_lines: list[DraftLine],
    curr: DraftLine,
    *,
    max_gap_ratio: float,
    font_size_tolerance: float,
    indent_tolerance: float,
) -> bool:
    """Return True when ``curr`` must NOT continue the block ending in ``block_lines[-1]``."""
    prev = block_lines[-1]
    # 1. Vertical gap check
    vertical_gap = curr.bbox.y0 - prev.bbox.y1
    ref_height = max(_line_height(prev), _line_height(curr))
    big_vertical_gap = vertical_gap > (max_gap_ratio * ref_height)

    # 2. Typography check (heading end or style transition)
    font_changed = (
        abs(curr.font_size - prev.font_size) > font_size_tolerance or curr.is_bold != prev.is_bold
    )

    # 3. Left-edge indentation check
    # Allow a one-time indent shift between line 1 and line 2 (handles first-line
    # paragraph indents and hanging-indent clauses like "(a) Seller shall..."),
    # then anchor subsequent lines to the established body margin (block_lines[1]).
    if len(block_lines) == 1:
        # Only treat a line 1 -> line 2 x0 shift as a block break if line 1
        # looks complete (ends with terminal punctuation) or shifts wildly (> 36pt).
        x0_diff = abs(curr.bbox.x0 - prev.bbox.x0)
        ends_sentence = prev.text.rstrip().endswith((".", ":", ";"))
        indent_changed = (x0_diff > indent_tolerance and ends_sentence) or (x0_diff > 36.0)
    else:
        body_margin_x0 = block_lines[1].bbox.x0
        indent_changed = abs(curr.bbox.x0 - body_margin_x0) > indent_tolerance

    # 4. Explicit clause/list numbering check
    starts_new_clause = bool(CLAUSE_START_RE.match(curr.text.lstrip()))

    return big_vertical_gap or starts_new_clause or font_changed or indent_changed


def group_lines_into_blocks(
    lines: list[DraftLine],
    *,
    max_gap_ratio: float = 0.8,
    font_size_tolerance: float = 0.5,
    indent_tolerance: float = 4.0,
) -> list[DraftBlock]:
    """Merge vertically adjacent lines into blocks, column by column.

    "Adjacent" means directly above in the same column, not "next in the list": on a
    two-column page the lines arrive as L1, R1, L2, R2..., so comparing each line with
    the previous one would break every block at every column switch.

    Algorithm (one pass, top to bottom):
        1. Keep several blocks OPEN at once, one per column currently being read.
        2. For each line, the candidate is the open block whose last line overlaps it
           horizontally and is closest above it.
        3. If the candidate passes every check below, the line joins it; otherwise the
           line starts a new block.
        4. Every open block the line sits underneath (horizontal overlap) is then
           closed: text further down in that column belongs after this line, so those
           blocks can never continue. This is what stops a full-width title from
           swallowing the columns under it, and a column from resuming past a
           full-width paragraph.

    Start a new block when:
        * the vertical gap is bigger than ``max_gap_ratio`` x the line height,
        * the font size or boldness changes (a heading ends),
        * the left edges differ by more than a few points (a new indented list item),
        * the line starts with a clause number such as "12.", "(a)" or "Section 4".

    Blocks are returned in the order they were started (top to bottom, then left to
    right). That is NOT reading order; ``layout`` decides it.
    """
    if not lines:
        return []

    # Top to bottom, then left to right, whatever order the caller passed.
    ordered = sorted(lines, key=lambda line: (line.bbox.y0, line.bbox.x0))

    blocks: list[list[DraftLine]] = []  # Every block, in the order it was started.
    open_ids: list[int] = []  # Indexes into ``blocks`` that may still grow.

    for curr in ordered:
        # Step 2: open blocks in the same column (x-overlap) whose last line is above.
        candidates = [
            i
            for i in open_ids
            if _horizontal_overlap(blocks[i][-1].bbox, curr.bbox) > 0
            and blocks[i][-1].bbox.y0 < curr.bbox.y0
        ]
        # The closest one above; ties (same y) go to the larger overlap.
        target = max(
            candidates,
            key=lambda i: (
                blocks[i][-1].bbox.y1,
                _horizontal_overlap(blocks[i][-1].bbox, curr.bbox),
            ),
            default=None,
        )

        # Step 3: join the candidate, or start a new block.
        joins = target is not None and not _starts_new_block(
            blocks[target],
            curr,
            max_gap_ratio=max_gap_ratio,
            font_size_tolerance=font_size_tolerance,
            indent_tolerance=indent_tolerance,
        )
        if joins and target is not None:
            blocks[target].append(curr)
            placed = target
        else:
            blocks.append([curr])
            placed = len(blocks) - 1

        # Step 4: close every other open block this line sits under.
        open_ids = [i for i in open_ids if i not in candidates or i == placed]
        if placed not in open_ids:
            open_ids.append(placed)

    return [_build_draft_block(block_lines) for block_lines in blocks]


def build_vocabulary(texts: Iterable[str]) -> frozenset[str]:
    """Return every word in ``texts``, lowercased, for ``join_lines(vocabulary=...)``.

    Hyphenated compounds are kept whole ("non-compete"), so the vocabulary records both
    spellings a document uses. Pass the lines of a whole page or document: the more text,
    the more line-break hyphens it can settle. Fragments left by line-break hyphens
    ("indem", "nify") also land in it; that is harmless, because ``join_lines`` only ever
    looks up complete candidate words.
    """
    return frozenset(word.lower() for text in texts for word in WORD_RE.findall(text))


def _keep_line_break_hyphen(left: str, right: str, vocabulary: Collection[str]) -> bool:
    """Decide whether "left-" at a line end + "right" at the next line start keeps its hyphen.

    ``left`` is alphabetic; ``right`` is the next line's leading token. Rules in order
    (the first that applies wins):
        1. ``right`` starts with a capital -> keep ("Force-" + "Majeure").
        2. ``right`` is not purely alphabetic -> keep ("Section-" + "12",
           "state-" + "of-the-art").
        3. The document spells the joined word without a hyphen elsewhere -> merge
           ("re-" + "quired" when "required" appears in the vocabulary).
        4. The document spells it WITH a hyphen elsewhere -> keep ("sub-" + "lease" when
           "sub-lease" appears).
        5. No evidence: keep only after an unambiguous prefix in ``HYPHENATED_PREFIXES``
           ("non-" + "compete"); otherwise merge, because a typesetter's break inside a
           word is far more common than a compound that happens to wrap at its hyphen
           ("indemni-" + "fication" -> "indemnification").
    """
    if right[0].isupper() or not right.isalpha():
        return True
    joined = (left + right).lower()
    hyphenated = f"{left}-{right}".lower()
    if joined in vocabulary:
        return False
    if hyphenated in vocabulary:
        return True
    return left.lower() in HYPHENATED_PREFIXES


def join_lines(lines: list[str], vocabulary: Collection[str] = frozenset()) -> str:
    """Join wrapped lines into one string, repairing hyphenation.

    "indemni-" + "fication" -> "indemnification", but "non-" + "compete" ->
    "non-compete". Lines that do not end in a hyphenated word are joined with one space.

    Rule chosen for de-hyphenation: see ``_keep_line_break_hyphen``. In short, the
    capital-letter and non-alphabetic cases keep the hyphen; otherwise the document's own
    spelling decides when ``vocabulary`` has evidence (build it with ``build_vocabulary``
    over the page or document), and a short list of compound prefixes decides when it
    does not. Without a vocabulary only the capital, non-alphabetic and prefix rules apply.
    """
    cleaned_lines = [line.strip() for line in lines if line.strip()]
    if not cleaned_lines:
        return ""
    result = cleaned_lines[0]
    for next_line in cleaned_lines[1:]:
        trailing_match = TRAILING_HYPHEN_RE.search(result)
        leading_match = LEADING_WORD_RE.match(next_line)
        if trailing_match and leading_match:
            keep = _keep_line_break_hyphen(
                trailing_match.group(1), leading_match.group(1), vocabulary
            )
            # A line-break hyphen never has a space after it: keep it and attach the next
            # line, or drop it and close the word up.
            result = f"{result}{next_line}" if keep else f"{result[:-1]}{next_line}"
        else:
            result = f"{result} {next_line}"
    return result
