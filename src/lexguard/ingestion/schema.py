"""The one document schema every parser in LexGuard must produce.

Native PDFs, two-column PDFs and scanned PDFs all end up as a ``Document``. Everything
downstream (chunking, extraction, citations, the reviewer UI) reads only this schema, so
it never needs to know how a page was parsed.

Coordinate convention (decide once, document it, never mix):
    * Units are PDF points (1/72 inch), the same units PyMuPDF uses.
    * Origin is the TOP-LEFT corner of the page as it is displayed (after /Rotate is
      applied), x grows to the right, y grows downwards.
    * OCR results arrive in image pixels and must be converted to points
      (``points = pixels * 72 / dpi``) before they enter this schema.

Fields are declared here because the schema IS the design. Method bodies are yours.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"


class BBox(BaseModel):
    """An axis-aligned rectangle in PDF points, top-left origin.

    Invariants (enforce them in a model validator): ``x0 <= x1`` and ``y0 <= y1``, all
    values finite. A zero-area box is allowed (a single dot of text), a negative one is not.
    """

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _validate_bounds(self) -> BBox:
        coords = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(c) for c in coords):
            raise ValueError(f"BBox coordinates must be finite numbers, got {coords!r}")
        if self.x0 > self.x1:
            raise ValueError(f"BBox x0 ({self.x0}) must be <= x1 ({self.x1})")
        if self.y0 > self.y1:
            raise ValueError(f"BBox y0 ({self.y0}) must be <= y1 ({self.y1})")
        return self

    @property
    def width(self) -> float:
        """Width in points."""
        return abs(self.x1 - self.x0)

    @property
    def height(self) -> float:
        """Height in points."""
        return abs(self.y1 - self.y0)

    @property
    def area(self) -> float:
        """Area in square points. Never negative."""
        return self.height * self.width

    def union(self, other: BBox) -> BBox:
        """Return the smallest box that contains both boxes.

        Used to build a line's box from its words and a block's box from its lines.
        """
        return BBox(
            x0=min(self.x0, other.x0),
            y0=min(self.y0, other.y0),
            x1=max(self.x1, other.x1),
            y1=max(self.y1, other.y1),
        )

    def intersection_over_union(self, other: BBox) -> float:
        """Return IoU in [0, 1]; 0 when the boxes do not overlap.

        Used in tests to check that the native parser and the OCR parser put the same
        text in roughly the same place on the page.
        """
        inter_x0 = max(self.x0, other.x0)
        inter_y0 = max(self.y0, other.y0)
        inter_x1 = min(self.x1, other.x1)
        inter_y1 = min(self.y1, other.y1)
        inter_width = inter_x1 - inter_x0
        inter_height = inter_y1 - inter_y0
        if inter_width <= 0.0 or inter_height <= 0.0:
            return 0.0
        inter_area = inter_width * inter_height
        union_area = self.area + other.area - inter_area
        if union_area <= 0.0:
            return 0.0
        iou = inter_area / union_area
        return max(0.0, min(1.0, iou))
        # is_overlap = not (
        #     self.x1 <= other.x0
        #     or other.x1 <= self.x0
        #     or self.y1 <= other.y0
        #     or other.y1 <= self.y0
        # )
        # if not is_overlap:
        #     return 0
        # else:
        #     union_area =  self.union(other).area
        #     intersection_bbox = BBox(
        #             x0=max(self.x0, other.x0),
        #             y0=max(self.y0, other.y0),
        #             x1=min(self.x1, other.x1),
        #             y1=min(self.y1, other.y1),
        #         )
        #     intersection_area=intersection_bbox.area
        #     return intersection_area/union_area

    def scaled(self, factor: float) -> BBox:
        """Return a copy with every coordinate multiplied by ``factor``.

        The OCR path calls this with ``72 / dpi`` to turn pixel boxes into points.
        """
        return BBox(
            x0=self.x0 * factor, y0=self.y0 * factor, x1=self.x1 * factor, y1=self.y1 * factor
        )

    def normalized(
        self, page_width: float, page_height: float
    ) -> tuple[float, float, float, float]:
        """Return the box as fractions of the page size, each in [0, 1].

        Handy for the reviewer UI, which draws highlights on a page image of any size.
        """
        return (
            self.x0 / page_width,
            self.y0 / page_height,
            self.x1 / page_width,
            self.y1 / page_height,
        )


class BlockType(StrEnum):
    """What a block of text is. Assigned by ``layout.classify_block_type``."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"  # Day 2 only detects candidates; Day 3 parses the cells.
    HEADER = "header"  # Repeated at the top of pages ("Confidential", the company name).
    FOOTER = "footer"  # Repeated at the bottom (page numbers, "Page 3 of 12").
    FOOTNOTE = "footnote"
    SIGNATURE = "signature"  # "By: ____  Name:  Title:" blocks.
    FIGURE = "figure"
    UNKNOWN = "unknown"


class ExtractionMethod(StrEnum):
    """How the text of a page (or block) was obtained."""

    NATIVE = "native"  # Read from the PDF text layer.
    OCR = "ocr"  # Rendered to an image and recognised with Tesseract.
    HYBRID = "hybrid"  # Native text plus OCR for image regions on the same page.
    DOCLING_OCR = "docling_ocr"


class Word(BaseModel):
    """One recognised or extracted word. Kept so citations can point at exact words."""

    model_config = ConfigDict(frozen=True)

    text: str
    bbox: BBox
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="OCR confidence scaled to [0, 1]; None for native text.",
    )


class TableSource(StrEnum):
    """Which extractor produced a table. Day 3."""

    PYMUPDF = "pymupdf"  # page.find_tables() on the native text layer.
    DOCLING = "docling"  # Docling's TableFormer, used as the fallback for hard tables.


class TableCell(BaseModel):
    """One cell of a table, addressed by its top-left grid position. Day 3.

    A merged cell is stored ONCE, at its top-left position, with ``row_span`` /
    ``col_span`` > 1. The positions it covers have no cell of their own.
    """

    model_config = ConfigDict(frozen=True)

    row: int = Field(ge=0)
    col: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    text: str = ""
    bbox: BBox | None = Field(default=None, description="None when the extractor gives none.")
    is_header: bool = False


class Table(BaseModel):
    """A table rebuilt as a grid, with enough geometry to cite it. Day 3.

    The grid (cells with spans) is the source of truth. Markdown and HTML are renderings
    made on demand: Markdown cannot express merged cells, HTML can.
    """

    table_id: str = Field(description="Stable id: '<doc_id[:12]>-p<page>-t<index>'.")
    page_number: int = Field(ge=1)
    bbox: BBox
    n_rows: int = Field(ge=1)
    n_cols: int = Field(ge=1)
    cells: list[TableCell] = Field(default_factory=list)
    header_rows: int = Field(default=0, ge=0, description="Leading rows that are headers.")
    caption: str | None = Field(default=None, description="e.g. 'Schedule A - Fees'.")
    source: TableSource
    continues_from: str | None = Field(
        default=None,
        description="table_id of the part on the previous page when a table spans pages.",
    )
    warnings: list[str] = Field(default_factory=list)

    def grid(self) -> list[list[str]]:
        """Return an ``n_rows`` x ``n_cols`` list of cell texts.

        A merged cell's text goes in its top-left position; the other positions it covers
        get an empty string. Positions with no cell at all also get an empty string.
        """
        raise NotImplementedError

    def to_markdown(self) -> str:
        """Render as a GitHub-style Markdown table, for prompts and chunks.

        Use the first header row as the Markdown header (or blank headers if there are
        none). Escape pipes in cell text and replace newlines with spaces. Merged cells
        are lost here; that is acceptable because ``to_html`` keeps them.
        """
        raise NotImplementedError

    def to_html(self) -> str:
        """Render as a minimal HTML table with ``rowspan`` and ``colspan``, header rows in
        ``<thead>`` with ``<th>``. Escape cell text. Used where merged cells matter."""
        raise NotImplementedError

    def to_records(self) -> list[dict[str, str]]:
        """Return body rows as dicts keyed by header text, e.g.
        ``[{"Service": "Support", "Fee (USD)": "1,200"}]``.

        With several header rows, join them per column with " / ". With no header rows,
        use "col_0", "col_1"... as keys. Used by Day 4 extraction and Day 9 risk rules.
        """
        raise NotImplementedError


class Block(BaseModel):
    """A run of text the reader sees as one unit: a paragraph, a heading, a list item."""

    block_id: str = Field(description="Stable id: '<doc_id[:12]>-p<page>-b<index>'.")
    page_number: int = Field(ge=1, description="1-based page number.")
    block_type: BlockType = BlockType.UNKNOWN
    text: str
    bbox: BBox
    reading_order: int = Field(ge=0, description="0-based position on its page.")
    column: int | None = Field(default=None, ge=0, description="0 = left-most column.")
    method: ExtractionMethod
    words: list[Word] = Field(default_factory=list)
    font_size: float | None = Field(default=None, description="Median span size; native only.")
    is_bold: bool | None = None
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Mean OCR word confidence; None for native text.",
    )
    is_hidden_text: bool = Field(
        default=False,
        description=(
            "True when the text is invisible to a human (white on white, render mode 3, "
            "off-page). Kept, not dropped: Day 14 uses it to catch hidden prompt injection."
        ),
    )
    table_id: str | None = Field(
        default=None,
        description="Day 3: set on TABLE blocks that lie inside a parsed Table's bbox.",
    )


class Page(BaseModel):
    """One page, its size, how it was read and its blocks in reading order."""

    page_number: int = Field(ge=1)
    width: float = Field(gt=0, description="Points, after rotation is applied.")
    height: float = Field(gt=0, description="Points, after rotation is applied.")
    rotation: int = Field(default=0, description="The page's /Rotate value: 0, 90, 180, 270.")
    method: ExtractionMethod
    num_columns: int = Field(default=1, ge=1)
    blocks: list[Block] = Field(default_factory=list)
    ocr_mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    warnings: list[str] = Field(
        default_factory=list,
        description="Human-readable notes, e.g. 'low OCR confidence', 'garbled text layer'.",
    )
    tables: list[Table] = Field(default_factory=list, description="Day 3: parsed tables.")

    def text(self, *, include_furniture: bool = False) -> str:
        """Return the page text in reading order, blocks joined by blank lines.

        Args:
            include_furniture: When False (the default), HEADER and FOOTER blocks are left
                out, which is what chunking and the LLM should see.
        """
        blocks = self.blocks
        excluded = set() if include_furniture else {BlockType.FOOTER, BlockType.HEADER}
        blocks = [b for b in blocks if b.block_type not in excluded]
        ordered_blocks = sorted(blocks, key=lambda x: x.reading_order)
        text = "\n\n".join([b.text for b in ordered_blocks])
        return text


class DocumentMetadata(BaseModel):
    """Facts about the file and the run that produced this Document (for audit)."""

    source_uri: str = Field(description="Where the bytes came from: a local path or gs:// URI.")
    sha256: str = Field(description="Hash of the raw bytes. Also the basis of doc_id.")
    file_size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=0)
    pdf_title: str | None = None
    pdf_producer: str | None = Field(default=None, description="Scanner software shows up here.")
    is_encrypted: bool = False
    parser_name: str = "lexguard-ingestion"
    parser_version: str = Field(description="Bump when parsing logic changes; enables re-runs.")
    pymupdf_version: str | None = None
    tesseract_version: str | None = None
    docling_version: str | None = None
    processing_seconds: float | None = Field(default=None, ge=0.0)


class Document(BaseModel):
    """The parsed contract. Serialised to JSON and stored next to the raw PDF."""

    schema_version: str = SCHEMA_VERSION
    doc_id: str = Field(description="'doc_' + first 16 hex chars of sha256.")
    metadata: DocumentMetadata
    pages: list[Page] = Field(default_factory=list)

    @property
    def method_summary(self) -> dict[ExtractionMethod, int]:
        """Count of pages per extraction method, e.g. {NATIVE: 10, OCR: 2}."""
        extraction_counter = dict[ExtractionMethod, int](Counter(p.method for p in self.pages))
        return extraction_counter

    def iter_blocks(self, *, include_furniture: bool = False) -> list[Block]:
        """Return every block of every page in reading order.

        Args:
            include_furniture: Whether to keep HEADER and FOOTER blocks.
        """

        # excluded = {BlockType.FOOTER, BlockType.HEADER}
        # blocks = [
        #     block
        #     for page in sorted(self.pages, key=lambda p: p.page_number)
        #     for block in page.blocks
        #     if include_furniture or block.block_type not in excluded
        # ]
        # return sorted(blocks, key=lambda b: (b.page_number, b.reading_order))
        excluded = {BlockType.FOOTER, BlockType.HEADER}
        ordered_blocks: list[Block] = []
        for page in sorted(self.pages, key=lambda p: p.page_number):
            page_blocks = sorted(page.blocks, key=lambda b: b.reading_order)
            for block in page_blocks:
                if include_furniture or block.block_type not in excluded:
                    ordered_blocks.append(block)
        return ordered_blocks

    def full_text(self, *, include_furniture: bool = False) -> str:
        """Return the whole document as text, pages separated by a form feed (\\f).

        The form feed lets later code map a character offset back to its page.
        """
        all_pages = sorted(self.pages, key=lambda x: x.page_number)
        return "\f".join([p.text(include_furniture=include_furniture) for p in all_pages])

    def to_json_bytes(self) -> bytes:
        """Serialise to UTF-8 JSON (stable key order) for storage in GCS or on disk."""
        payload = self.model_dump(mode="json")
        return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")

    @classmethod
    def from_json_bytes(cls, data: bytes) -> Document:
        """Inverse of ``to_json_bytes``. Must round-trip exactly (there is a test for it)."""
        payload = json.loads(data.decode("utf-8"))
        return cls.model_validate(payload)
