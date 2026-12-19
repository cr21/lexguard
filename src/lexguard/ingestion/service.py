"""The ingestion service: PDF bytes in, ``Document`` out.

Flow for one file:
    1. Check limits and the ``%PDF-`` magic bytes; hash the bytes (sha256) -> ``doc_id``.
    2. Return the cached Document if one with this ``doc_id`` and ``parser_version``
       already exists (idempotency: uploading the same contract twice costs nothing).
    3. For each page: compute signals -> classify -> native and/or OCR -> layout.
    4. Cross-page layout: headers and footers (needs all pages), then reading order.
    5. Build metadata, save the JSON next to the raw file, return the Document.

Pages are independent until step 4, so steps 3 can run in parallel later (Day 16).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lexguard.ingestion.backend import PdfBackend
from lexguard.ingestion.detection import DetectionThresholds
from lexguard.ingestion.layout import LayoutConfig
from lexguard.ingestion.ocr import OcrConfig
from lexguard.ingestion.schema import Document, ExtractionMethod, Page

PARSER_VERSION = "0.2.0"  # Bump whenever parsing output can change.


@dataclass(frozen=True, slots=True)
class IngestionLimits:
    """Safety limits. Untrusted PDFs can be huge, malformed or deliberately hostile."""

    max_file_bytes: int = 100 * 1024 * 1024
    max_pages: int = 1_000
    max_seconds_per_page: float = 90.0


@dataclass(frozen=True, slots=True)
class IngestionConfig:
    """Everything that controls one ingestion run."""

    detection: DetectionThresholds = field(default_factory=DetectionThresholds)
    ocr: OcrConfig = field(default_factory=OcrConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    limits: IngestionLimits = field(default_factory=IngestionLimits)
    force_method: ExtractionMethod | None = None  # For tests and experiments only.
    output_dir: Path | None = None  # Local cache of Document JSON; None disables it.
    upload_to_gcs: bool = False  # Also store JSON at gs://<bucket>/parsed/<doc_id>.json.


def compute_doc_id(data: bytes) -> tuple[str, str]:
    """Return ``(doc_id, sha256_hex)`` where doc_id is 'doc_' + the first 16 hex chars."""
    raise NotImplementedError


class IngestionService:
    """Parses PDFs into ``Document`` objects. One instance can process many files."""

    def __init__(self, config: IngestionConfig | None = None) -> None:
        """Store the config. Check Tesseract once here and remember whether OCR is available."""
        raise NotImplementedError

    def ingest_path(self, path: Path) -> Document:
        """Read a local file and call ``ingest_bytes`` with its path as the source URI."""
        raise NotImplementedError

    def ingest_bytes(self, data: bytes, *, source_uri: str) -> Document:
        """Parse PDF bytes into a Document (steps 1-5 in the module docstring).

        Raises:
            UnsupportedFileError, CorruptPdfError, EncryptedPdfError, LimitExceededError:
                for bad input. A single unreadable page must NOT fail the document: record
                a warning on that page and continue.
            OcrUnavailableError: when a page needs OCR and Tesseract is missing.
        """
        raise NotImplementedError

    def _process_page(self, backend: PdfBackend, page_number: int, doc_id: str) -> Page:
        """Signals -> classify -> extract (native, OCR or both) -> per-page layout.

        For HYBRID pages, OCR only the image regions (crop the rendered page to each large
        image box) and drop OCR words that overlap native text, to avoid duplicates.
        """
        raise NotImplementedError

    def _finalize_layout(self, pages: list[Page]) -> None:
        """Cross-page steps: headers and footers, then reading order per page (in place)."""
        raise NotImplementedError

    def _load_cached(self, doc_id: str) -> Document | None:
        """Return a cached Document with the current ``PARSER_VERSION``, else None."""
        raise NotImplementedError

    def _save(self, document: Document) -> None:
        """Write JSON to ``output_dir`` and, if enabled, upload it with ``lexguard.storage``."""
        raise NotImplementedError
