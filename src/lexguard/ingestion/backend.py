"""A thin wrapper around the PDF library, so the library can be swapped later.

Why a wrapper: PyMuPDF is AGPL-3.0 licensed. That is fine for this portfolio project,
but a company running LexGuard as a closed-source service would need a commercial
licence from Artifex or a different backend (for example pypdfium2 + pdfplumber).
Every other module talks to ``PdfBackend``, never to ``pymupdf`` directly, so that swap
touches one file. Expect this question in interviews.

Only ``PyMuPDFBackend`` is implemented on Day 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import pymupdf
from PIL import Image

from lexguard.ingestion.errors import CorruptPdfError, EncryptedPdfError, UnsupportedFileError

_PDF_MAGIC = b"%PDF-"
_PDF_EOF = b"%%EOF"
_EOF_SEARCH_WINDOW = 1024  # Bytes from the end in which %%EOF must appear.


@dataclass(frozen=True, slots=True)
class RawSpan:
    """One run of text with the same font, as the PDF text layer reports it.

    Coordinates are PDF points, top-left origin, after page rotation is applied.
    """

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_name: str
    font_size: float
    is_bold: bool
    color: int  # sRGB integer, 0xFFFFFF is white.
    block_index: int  # The backend's own block grouping; a hint, not the final answer.
    line_index: int
    is_invisible: bool


@dataclass(frozen=True, slots=True)
class RawImage:
    """One image placed on a page and where it is drawn."""

    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True, slots=True)
class PageInfo:
    """Basic page geometry."""

    page_number: int  # 1-based.
    width: float  # Points, after rotation.
    height: float
    rotation: int


@dataclass(frozen=True, slots=True)
class RawTableCell:
    """One cell as the PDF library reports it. Day 3.

    ``text`` is None for positions covered by a merged neighbour (PyMuPDF reports those
    as None). Coordinates are PDF points, top-left origin, after rotation.
    """

    row: int
    col: int
    text: str | None
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True, slots=True)
class RawTable:
    """A table the PDF library found, before LexGuard cleans it up. Day 3."""

    x0: float
    y0: float
    x1: float
    y1: float
    n_rows: int
    n_cols: int
    cells: list[RawTableCell]
    header_names: list[str]  # The library's guess at column names; may be empty.
    header_is_external: bool  # True when the header row sits above the table bbox.
    strategy: str  # "lines" (ruled tables) or "text" (aligned whitespace).


class PdfBackend(Protocol):
    """What the rest of ingestion needs from a PDF library. Nothing more."""

    @property
    def page_count(self) -> int:
        """Number of pages."""
        ...

    @property
    def metadata(self) -> dict[str, Any]:
        """The PDF info dictionary (title, producer, creator...). May be empty."""
        ...

    def page_info(self, page_number: int) -> PageInfo:
        """Geometry of a 1-based page."""
        ...

    def spans(self, page_number: int) -> list[RawSpan]:
        """All text spans on the page, in the order the PDF stores them.

        The stored order is NOT reading order. Never assume it is; ``layout`` decides.
        """
        ...

    def images(self, page_number: int) -> list[RawImage]:
        """Every image drawn on the page with its placement box."""
        ...

    def render(self, page_number: int, dpi: int) -> Image.Image:
        """Render the page to an RGB image at ``dpi``. Used for OCR and for the UI."""
        ...

    def close(self) -> None:
        """Release the file handle and native memory."""
        ...

    def find_tables(self, page_number: int, strategy: str = "lines") -> list[RawTable]:
        """Day 3: tables found on the page with the given strategy ("lines" or "text")."""
        ...


class PyMuPDFBackend:
    """``PdfBackend`` implemented with PyMuPDF.

    Implementation notes:
        * Open from bytes (``pymupdf.open(stream=data, filetype="pdf")``), not from a path,
          so the same code works for local files and GCS downloads.
        * Wrap open errors in ``CorruptPdfError``; check ``needs_pass`` and raise
          ``EncryptedPdfError``.
        * ``spans``: use ``page.get_text("dict")`` and walk blocks -> lines -> spans. Bold
          comes from the span flags or a font name containing "Bold".
        * ``render``: ``page.get_pixmap(dpi=dpi)`` then build a PIL image. PyMuPDF renders
          without Poppler, so there is no extra system dependency on macOS.
        * Make it a context manager so callers can use ``with``.
    """

    def __init__(self, data: bytes) -> None:
        """Open a PDF from raw bytes.

        Raises:
            UnsupportedFileError: The bytes do not start with ``%PDF-``.
            CorruptPdfError: PyMuPDF cannot open them.
            EncryptedPdfError: A password is required.
        """
        # Magic bytes, not the file extension: an upload called "contract.pdf" can be anything.
        if not data.startswith(_PDF_MAGIC):
            raise UnsupportedFileError("not a PDF: the data does not start with %PDF-")

        # MuPDF silently REPAIRS truncated files and opens them with pages that are partly
        # or wholly empty, so a cut-off download would parse "successfully" with text
        # missing. Every complete PDF ends with %%EOF (a little trailing junk after it is
        # common, hence the window), so its absence means the file was truncated.
        if _PDF_EOF not in data[-_EOF_SEARCH_WINDOW:]:
            raise CorruptPdfError("truncated PDF: no %%EOF marker at the end of the file")

        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except (RuntimeError, ValueError) as exc:  # FileDataError subclasses RuntimeError.
            raise CorruptPdfError(f"PyMuPDF cannot open the PDF: {exc}") from exc

        # needs_pass is only true for a USER password. Owner-password-only files (print or
        # copy restrictions) open and extract normally, which is what we want.
        if doc.needs_pass:
            doc.close()
            raise EncryptedPdfError("the PDF requires a password to open")

        if doc.page_count == 0:
            doc.close()
            raise CorruptPdfError("the PDF has no pages")

        self._doc = doc

    @classmethod
    def from_path(cls, path: Path) -> PyMuPDFBackend:
        """Read the file and call the constructor."""
        return cls(path.read_bytes())

    @property
    def page_count(self) -> int:
        """See ``PdfBackend.page_count``."""
        return int(self._doc.page_count)

    @property
    def metadata(self) -> dict[str, Any]:
        """See ``PdfBackend.metadata``."""
        metadata: dict[str, Any] = {}
        if self._doc.metadata:
            metadata = {k: v for k, v in self._doc.metadata.items() if v}
        return metadata

    def _page(self, page_number: int) -> pymupdf.Page:
        """Validate a 1-based page_number and return the PyMuPDF Page."""
        if not 1 <= page_number <= self._doc.page_count:
            raise IndexError(f"page_number {page_number} out of range 1..{self._doc.page_count}")
        return self._doc[page_number - 1]

    def page_info(self, page_number: int) -> PageInfo:
        """See ``PdfBackend.page_info``."""
        page = self._page(page_number)
        rect = page.rect
        return PageInfo(
            width=rect.width, height=rect.height, page_number=page_number, rotation=page.rotation
        )

    def spans(self, page_number: int) -> list[RawSpan]:
        """See ``PdfBackend.spans``."""
        page = self._page(page_number)
        m = page.rotation_matrix
        # no need to keep image bytes
        text_dict = cast(
            dict[str, Any],
            page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES),
        )
        raw_spans: list[RawSpan] = []
        for block_id, block in enumerate(text_dict.get("blocks", [])):
            # If Block Type is 0 = Text Block, 1 = Image Block skipping Image block here
            if block.get("type") != 0:
                continue
            for line_idx, line in enumerate(block.get("lines", [])):
                for span in line.get("spans", []):
                    font_name: str = span["font"]
                    flags: int = span["flags"]
                    # Render mode 3 (alpha == 0): an invisible OCR layer
                    alpha: int = span.get("alpha", 255)
                    # PyMuPDF bold flag is bit 4 (16 == 2**4 == pymupdf.TEXT_FONT_BOLD)
                    is_bold = bool(flags & pymupdf.TEXT_FONT_BOLD) or ("bold" in font_name.lower())
                    bbox = span["bbox"]
                    rottated_bbox = pymupdf.Rect(bbox) * m
                    r_span = RawSpan(
                        text=span["text"],
                        x0=rottated_bbox.x0,
                        y0=rottated_bbox.y0,
                        x1=rottated_bbox.x1,
                        y1=rottated_bbox.y1,
                        font_name=font_name,
                        font_size=float(span["size"]),
                        is_bold=is_bold,
                        color=int(span["color"]),
                        block_index=block_id,
                        line_index=line_idx,
                        is_invisible=(alpha == 0),
                    )
                    raw_spans.append(r_span)
        return raw_spans

    def images(self, page_number: int) -> list[RawImage]:
        """See ``PdfBackend.images``. ``page.get_image_info()`` gives placement boxes."""
        page = self._page(page_number)
        m = page.rotation_matrix
        image_info = page.get_image_info()
        raw_images: list[RawImage] = []
        for image in image_info:
            rottated_bbox = pymupdf.Rect(image["bbox"]) * m
            raw_images.append(
                RawImage(
                    x0=float(rottated_bbox.x0),
                    y0=float(rottated_bbox.y0),
                    x1=float(rottated_bbox.x1),
                    y1=float(rottated_bbox.y1),
                )
            )
        return raw_images

    def render(self, page_number: int, dpi: int) -> Image.Image:
        """See ``PdfBackend.render``."""
        page = self._page(page_number)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    def close(self) -> None:
        """See ``PdfBackend.close``."""
        if not self._doc.is_closed:
            self._doc.close()

    def find_tables(self, page_number: int, strategy: str = "lines") -> list[RawTable]:
        """See ``PdfBackend.find_tables``. Day 3.

        Implementation notes:
            * ``page.find_tables(strategy=strategy)`` returns a TableFinder; iterate
              ``finder.tables``.
            * For each table: ``table.extract()`` gives rows of cell texts (None for
              positions covered by a merged cell); ``table.rows[i].cells[j]`` gives each
              cell's rectangle (also None when merged away). Build ``RawTableCell`` from
              both.
            * ``table.header.names`` and ``table.header.external`` fill the header fields.
            * Rotated pages: apply the same rotation matrix you used in ``spans`` so table
              boxes share the top-left convention.
            * "lines" needs ruling lines (bordered tables). "text" finds borderless tables
              from alignment but produces more false positives (two-column prose, signature
              blocks). Try "lines" first; use "text" only on TABLE-candidate blocks.
        """
        raise NotImplementedError

    def __enter__(self) -> PyMuPDFBackend:
        """Return self."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Call ``close``."""
        self.close()
