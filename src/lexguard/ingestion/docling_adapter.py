"""Docling as a fallback for hard tables and pages, mapped into LexGuard's schema. Day 3.

Docling is NOT a dependency of the core package: it pulls in PyTorch and downloads layout
and table models, and PyTorch has no wheels for Intel Macs. So:
    * Only ``run_docling`` imports docling, lazily, inside the function.
    * Everything else converts Docling's exported JSON (``DoclingDocument.export_to_dict()``)
      into LexGuard models. Those functions need no Docling install and are unit-tested
      with a small JSON fixture you generate once on Colab and commit to tests/fixtures/.
    * Run Docling where it works: Colab, a Linux Docker container, or (later) a separate
      worker service.

Coordinates: Docling's provenance boxes usually use a BOTTOM-LEFT origin (PDF native),
while LexGuard uses TOP-LEFT. Check each box's ``coord_origin`` and convert:
``y_top = page_height - y_bottom_left``. Forgetting this flips every highlight vertically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lexguard.ingestion.schema import BBox, Table


@dataclass(frozen=True, slots=True)
class DoclingOptions:
    """How to run Docling."""

    do_ocr: bool = True
    ocr_engine: str = "tesseract"  # "easyocr", "tesseract", "rapidocr"; keep Tesseract for parity.
    table_mode: str = "accurate"  # TableFormer "accurate" or "fast".
    pages: tuple[int, ...] | None = None  # 1-based pages to convert; None = all.
    timeout_seconds: float = 300.0


def docling_available() -> bool:
    """True when ``import docling`` succeeds. Tests that need the real thing skip otherwise."""
    raise NotImplementedError


def docling_version() -> str | None:
    """Installed Docling version (for ``DocumentMetadata.docling_version``), or None."""
    raise NotImplementedError


def run_docling(data: bytes, options: DoclingOptions | None = None) -> dict[str, Any]:
    """Convert PDF bytes with Docling and return ``export_to_dict()`` of the result.

    Lazy-import docling here. Configure the PDF pipeline options from ``options``
    (OCR on/off and engine, table structure on with the chosen TableFormer mode), and
    convert only ``options.pages`` when given, so you pay for hard pages only.
    Raise ``IngestionError`` (not a Docling exception) on failure.
    """
    raise NotImplementedError


def to_top_left_bbox(box: dict[str, Any], page_height: float) -> BBox:
    """Convert one Docling bbox dict (keys l, t, r, b, coord_origin) to a LexGuard BBox.

    BOTTOMLEFT origin: y0 = page_height - t, y1 = page_height - b (t is the larger value).
    TOPLEFT origin: use as is. Raise ValueError for an unknown origin.
    """
    raise NotImplementedError


def page_heights(doc: dict[str, Any]) -> dict[int, float]:
    """Return {page_number: height_in_points} from the exported document's ``pages``."""
    raise NotImplementedError


def tables_from_docling(doc: dict[str, Any], *, doc_id: str) -> list[Table]:
    """Convert every table in an exported Docling document into LexGuard ``Table`` objects.

    For each item in ``doc["tables"]``:
        * page and bbox from its first provenance entry (convert with ``to_top_left_bbox``);
        * cells from its ``data.table_cells``: start/end row and column offsets give
          ``row``, ``col`` and the spans; header flags mark ``is_header``;
        * caption text from the referenced caption item, if any;
        * ``source = TableSource.DOCLING``, ids from ``tables.table_id``.
    Run ``tables.table_quality_warnings`` on each result, as for PyMuPDF tables.
    """
    raise NotImplementedError


def replace_page_tables(
    pages_tables: dict[int, list[Table]], docling_tables: list[Table]
) -> dict[int, list[Table]]:
    """Merge Docling tables into the per-page table map for the pages that were re-run.

    For each page Docling processed, its tables replace that page's PyMuPDF tables
    entirely (do not mix sources on one page). Pages Docling did not process keep theirs.
    """
    raise NotImplementedError
