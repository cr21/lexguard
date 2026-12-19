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
from typing import Any, Protocol

from PIL import Image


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
        raise NotImplementedError

    @classmethod
    def from_path(cls, path: Path) -> PyMuPDFBackend:
        """Read the file and call the constructor."""
        raise NotImplementedError

    @property
    def page_count(self) -> int:
        """See ``PdfBackend.page_count``."""
        raise NotImplementedError

    @property
    def metadata(self) -> dict[str, Any]:
        """See ``PdfBackend.metadata``."""
        raise NotImplementedError

    def page_info(self, page_number: int) -> PageInfo:
        """See ``PdfBackend.page_info``."""
        raise NotImplementedError

    def spans(self, page_number: int) -> list[RawSpan]:
        """See ``PdfBackend.spans``."""
        raise NotImplementedError

    def images(self, page_number: int) -> list[RawImage]:
        """See ``PdfBackend.images``. ``page.get_image_info()`` gives placement boxes."""
        raise NotImplementedError

    def render(self, page_number: int, dpi: int) -> Image.Image:
        """See ``PdfBackend.render``."""
        raise NotImplementedError

    def close(self) -> None:
        """See ``PdfBackend.close``."""
        raise NotImplementedError

    def __enter__(self) -> PyMuPDFBackend:
        """Return self."""
        raise NotImplementedError

    def __exit__(self, *exc_info: object) -> None:
        """Call ``close``."""
        raise NotImplementedError
