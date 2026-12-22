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

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median

from PIL import Image

from lexguard import storage
from lexguard.ingestion.backend import PageInfo, PdfBackend, PyMuPDFBackend, RawImage
from lexguard.ingestion.detection import (
    DetectionThresholds,
    classify_page,
    clip_image_to_page,
    compute_page_signals,
)
from lexguard.ingestion.errors import LimitExceededError, OcrUnavailableError, UnsupportedFileError
from lexguard.ingestion.layout import (
    LayoutConfig,
    assign_columns,
    body_font_size,
    classify_block_type,
    detect_columns,
    mark_headers_and_footers,
    reading_order,
)
from lexguard.ingestion.native import (
    DraftBlock,
    group_lines_into_blocks,
    group_spans_into_lines,
    join_lines,
)
from lexguard.ingestion.ocr import OcrConfig, OcrLine, ocr_page, tesseract_version
from lexguard.ingestion.schema import (
    SCHEMA_VERSION,
    BBox,
    Block,
    Document,
    DocumentMetadata,
    ExtractionMethod,
    Page,
    Word,
)

logger = logging.getLogger(__name__)

PARSER_VERSION = "0.2.0"  # Bump whenever parsing output can change.
_PDF_MAGIC = b"%PDF-"
LOW_OCR_CONFIDENCE = 0.6  # Below this mean word confidence, flag the page for review.
# HYBRID: an OCR word whose box lies this much inside a native block is a duplicate.
_DUPLICATE_WORD_OVERLAP = 0.5
_MIN_CROP_PX = 16  # Crops smaller than this hold no readable text.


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
    sha256_hex = hashlib.sha256(data).hexdigest()
    return f"doc_{sha256_hex[:16]}", sha256_hex


def _package_version(name: str) -> str | None:
    """Installed version of a distribution, read from its metadata (no import needed)."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _block_id(doc_id: str, page_number: int, index: int) -> str:
    """Stable block id: '<doc_id[:12]>-p<page>-b<index>'."""
    return f"{doc_id[:12]}-p{page_number}-b{index}"


def _draft_to_block(draft: DraftBlock, *, page_number: int, index: int, doc_id: str) -> Block:
    """Convert a native ``DraftBlock`` to a schema ``Block``.

    A draft always comes from the text layer, so the block is NATIVE even on a HYBRID page.
    ``block_type`` and ``column`` are left at their defaults: per-page layout sets them.
    ``words`` stays empty, because draft lines only keep span-level boxes.
    """
    lines = draft.lines
    return Block(
        block_id=_block_id(doc_id, page_number, index),
        page_number=page_number,
        text=draft.text,
        bbox=draft.bbox,
        reading_order=index,  # Temporary: _finalize_layout renumbers it.
        method=ExtractionMethod.NATIVE,
        font_size=median(line.font_size for line in lines),
        is_bold=sum(line.is_bold for line in lines) > len(lines) / 2,
        is_hidden_text=all(line.is_hidden for line in lines),
    )


def _ocr_lines_to_blocks(
    lines: list[OcrLine], *, page_number: int, doc_id: str, start_index: int
) -> list[Block]:
    """One block per Tesseract paragraph ``(block_num, par_num)``, in Tesseract's order."""
    groups: dict[tuple[int, int], list[OcrLine]] = {}
    for line in lines:
        groups.setdefault((line.block_num, line.par_num), []).append(line)

    blocks: list[Block] = []
    for group in groups.values():
        words = [word for line in group for word in line.words]
        text = join_lines([" ".join(word.text for word in line.words) for line in group])
        if not words or not text.strip():
            continue
        bbox = words[0].bbox
        for word in words[1:]:
            bbox = bbox.union(word.bbox)
        confidences = [w.confidence for w in words if w.confidence is not None]
        blocks.append(
            Block(
                block_id=_block_id(doc_id, page_number, start_index + len(blocks)),
                page_number=page_number,
                text=text,
                bbox=bbox,
                reading_order=start_index + len(blocks),
                method=ExtractionMethod.OCR,
                words=words,
                confidence=sum(confidences) / len(confidences) if confidences else None,
            )
        )
    return blocks


def _overlap_share(inner: BBox, outer: BBox) -> float:
    """Share of ``inner``'s area that lies inside ``outer`` (not IoU: words are tiny)."""
    width = min(inner.x1, outer.x1) - max(inner.x0, outer.x0)
    height = min(inner.y1, outer.y1) - max(inner.y0, outer.y0)
    if width <= 0 or height <= 0 or inner.area <= 0:
        return 0.0
    return (width * height) / inner.area


def _shift_word(word: Word, dx: float, dy: float) -> Word:
    """Move a word from crop coordinates to page coordinates (both in points)."""
    b = word.bbox
    return word.model_copy(
        update={"bbox": BBox(x0=b.x0 + dx, y0=b.y0 + dy, x1=b.x1 + dx, y1=b.y1 + dy)}
    )


def _ocr_regions(info: PageInfo, images: list[RawImage], min_coverage: float) -> list[RawImage]:
    """Images on the page (clipped to it) big enough to be worth OCR on a HYBRID page."""
    page_area = info.width * info.height
    regions = []
    for image in images:
        clipped = clip_image_to_page(image, info)
        if clipped is None:
            continue
        area = (clipped.x1 - clipped.x0) * (clipped.y1 - clipped.y0)
        if area / page_area >= min_coverage:
            regions.append(clipped)
    return regions


class IngestionService:
    """Parses PDFs into ``Document`` objects. One instance can process many files."""

    def __init__(self, config: IngestionConfig | None = None) -> None:
        """Store the config. Check Tesseract once here and remember whether OCR is available."""
        self.config = config or IngestionConfig()
        # Checked once: spawning ``tesseract --version`` for every page would be wasteful.
        self.tesseract_version = tesseract_version()
        self.ocr_available = self.tesseract_version is not None
        # Per-instance, in-process cache keyed by doc_id. The parser version is fixed for
        # the life of the process, so it does not need to be part of the key here.
        self._memory_cache: dict[str, Document] = {}

    def ingest_path(self, path: Path) -> Document:
        """Read a local file and call ``ingest_bytes`` with its path as the source URI."""
        return self.ingest_bytes(path.read_bytes(), source_uri=str(path))

    def ingest_bytes(self, data: bytes, *, source_uri: str) -> Document:
        """Parse PDF bytes into a Document (steps 1-5 in the module docstring).

        Raises:
            UnsupportedFileError, CorruptPdfError, EncryptedPdfError, LimitExceededError:
                for bad input. A single unreadable page must NOT fail the document: record
                a warning on that page and continue.
            OcrUnavailableError: when a page needs OCR and Tesseract is missing.
        """
        started = time.perf_counter()
        limits = self.config.limits

        # 1. Limits and magic bytes BEFORE hashing or parsing: cheap checks first.
        if len(data) > limits.max_file_bytes:
            raise LimitExceededError(
                f"file is {len(data):,} bytes; the limit is {limits.max_file_bytes:,}"
            )
        if not data.startswith(_PDF_MAGIC):
            raise UnsupportedFileError(f"not a PDF (no %PDF- header): {source_uri}")
        doc_id, sha256_hex = compute_doc_id(data)

        # 2. Idempotency: the same bytes with the same parser version are parsed once.
        cached = self._memory_cache.get(doc_id)
        if cached is None and (self.config.output_dir is not None or self.config.upload_to_gcs):
            cached = self._load_cached(doc_id)
        if cached is not None:
            self._memory_cache[doc_id] = cached
            return cached

        # The backend raises CorruptPdfError / EncryptedPdfError itself; ``with`` closes it
        # even when a page fails.
        with PyMuPDFBackend(data) as backend:
            page_count = backend.page_count
            if page_count > limits.max_pages:
                raise LimitExceededError(
                    f"PDF has {page_count} pages; the limit is {limits.max_pages}"
                )

            # 3. Per page: signals -> classify -> native and/or OCR -> per-page layout.
            pages = [
                self._process_page_safely(backend, page_number, doc_id)
                for page_number in range(1, page_count + 1)
            ]
            pdf_info = backend.metadata

        # 4. Cross-page layout (headers/footers need every page), then reading order.
        self._finalize_layout(pages)

        # 5. Metadata, save, return.
        metadata = DocumentMetadata(
            source_uri=source_uri,
            sha256=sha256_hex,
            file_size_bytes=len(data),
            page_count=page_count,
            pdf_title=pdf_info.get("title") or None,
            pdf_producer=pdf_info.get("producer") or None,
            parser_version=PARSER_VERSION,
            pymupdf_version=_package_version("pymupdf"),
            tesseract_version=self.tesseract_version,
            processing_seconds=time.perf_counter() - started,
        )
        document = Document(doc_id=doc_id, metadata=metadata, pages=pages)
        if self.config.output_dir is not None or self.config.upload_to_gcs:
            self._save(document)
        self._memory_cache[doc_id] = document
        return document

    def _process_page_safely(self, backend: PdfBackend, page_number: int, doc_id: str) -> Page:
        """``_process_page``, but one broken page becomes an empty page with a warning.

        Missing Tesseract and broken limits still fail the whole document: those are not
        problems with one page, and hiding them would return a silently empty contract.
        """
        try:
            return self._process_page(backend, page_number, doc_id)
        except (OcrUnavailableError, LimitExceededError):
            raise
        except Exception as exc:  # A hostile PDF can make the library raise anything.
            info = backend.page_info(page_number)
            return Page(
                page_number=page_number,
                width=info.width,
                height=info.height,
                rotation=info.rotation,
                method=ExtractionMethod.NATIVE,
                warnings=[f"page could not be read: {type(exc).__name__}: {exc}"],
            )

    def _process_page(self, backend: PdfBackend, page_number: int, doc_id: str) -> Page:
        """Signals -> classify -> extract (native, OCR or both) -> per-page layout.

        For HYBRID pages, OCR only the image regions (crop the rendered page to each large
        image box) and drop OCR words that overlap native text, to avoid duplicates.
        """
        info = backend.page_info(page_number)
        spans = backend.spans(page_number)
        images = backend.images(page_number)
        signals = compute_page_signals(info=info, spans=spans, images=images)
        method, warnings = classify_page(signals, self.config.detection)

        # Forced method first, so a forced OCR run still hits the Tesseract check below.
        if self.config.force_method is not None:
            method = self.config.force_method
            warnings = [f"method forced to {method}"]

        if not self.ocr_available:
            if method == ExtractionMethod.OCR:
                raise OcrUnavailableError(f"page {page_number} needs OCR; tesseract is missing")
            if method == ExtractionMethod.HYBRID:
                # The text layer is still good: keep it and say what was skipped.
                method = ExtractionMethod.NATIVE
                warnings.append("image regions not OCR'd: tesseract missing")

        # The OCR timeout can never exceed the per-page safety limit.
        ocr_config = replace(
            self.config.ocr,
            timeout_seconds=min(
                self.config.ocr.timeout_seconds, self.config.limits.max_seconds_per_page
            ),
        )

        blocks: list[Block] = []
        ocr_mean_confidence: float | None = None

        # NATIVE and HYBRID both start from the text layer.
        if method in (ExtractionMethod.NATIVE, ExtractionMethod.HYBRID):
            for draft in group_lines_into_blocks(group_spans_into_lines(spans)):
                if draft.text.strip():
                    blocks.append(
                        _draft_to_block(
                            draft, page_number=page_number, index=len(blocks), doc_id=doc_id
                        )
                    )

        if method == ExtractionMethod.OCR:
            result = ocr_page(backend.render(page_number, ocr_config.dpi), ocr_config)
            blocks = _ocr_lines_to_blocks(
                result.lines, page_number=page_number, doc_id=doc_id, start_index=0
            )
            ocr_mean_confidence = result.mean_confidence

        elif method == ExtractionMethod.HYBRID:
            ocr_blocks, ocr_mean_confidence = self._ocr_image_regions(
                backend, info, images, ocr_config, native_blocks=blocks, doc_id=doc_id
            )
            blocks.extend(ocr_blocks)

        if ocr_mean_confidence is not None and ocr_mean_confidence < LOW_OCR_CONFIDENCE:
            warnings.append(f"low OCR confidence {ocr_mean_confidence:.2f}")
        if method != ExtractionMethod.NATIVE and not blocks:
            warnings.append("OCR found no text")

        # Per-page layout. Reading order waits for _finalize_layout (after headers/footers).
        body_size = body_font_size(blocks)
        for block in blocks:
            block.block_type = classify_block_type(block, body_size, info.height)
        columns = detect_columns(blocks, info.width, self.config.layout)
        assign_columns(blocks, columns)

        return Page(
            page_number=page_number,
            width=info.width,
            height=info.height,
            rotation=info.rotation,
            method=method,
            num_columns=max(1, len(columns)),
            blocks=blocks,
            ocr_mean_confidence=ocr_mean_confidence,
            warnings=warnings,
        )

    def _ocr_image_regions(
        self,
        backend: PdfBackend,
        info: PageInfo,
        images: list[RawImage],
        ocr_config: OcrConfig,
        *,
        native_blocks: list[Block],
        doc_id: str,
    ) -> tuple[list[Block], float | None]:
        """HYBRID: OCR each large image crop; drop words already covered by native text.

        Returns the new OCR blocks (numbered after the native ones) and the mean
        confidence of the words kept, or None when no word was kept.
        """
        regions = _ocr_regions(info, images, self.config.detection.hybrid_image_coverage)
        if not regions:
            return [], None

        dpi = ocr_config.dpi
        scale = dpi / 72.0
        page_image: Image.Image = backend.render(info.page_number, dpi)
        native_boxes = [block.bbox for block in native_blocks]

        kept_lines: list[OcrLine] = []
        for region_index, region in enumerate(regions):
            # Points -> pixels, clamped to the rendered image.
            px0 = max(0, int(region.x0 * scale))
            py0 = max(0, int(region.y0 * scale))
            px1 = min(page_image.width, round(region.x1 * scale))
            py1 = min(page_image.height, round(region.y1 * scale))
            if px1 - px0 < _MIN_CROP_PX or py1 - py0 < _MIN_CROP_PX:
                continue
            result = ocr_page(page_image.crop((px0, py0, px1, py1)), ocr_config)

            # The crop's origin in points: shift words from crop space to page space.
            dx, dy = px0 / scale, py0 / scale
            for line in result.lines:
                words = [
                    shifted
                    for shifted in (_shift_word(w, dx, dy) for w in line.words)
                    if all(
                        _overlap_share(shifted.bbox, box) <= _DUPLICATE_WORD_OVERLAP
                        for box in native_boxes
                    )
                ]
                if words:
                    # Keep paragraphs from different crops apart: Tesseract restarts its
                    # block numbers in every crop.
                    kept_lines.append(
                        OcrLine(
                            words=words,
                            block_num=region_index * 10_000 + line.block_num,
                            par_num=line.par_num,
                            line_num=line.line_num,
                        )
                    )

        blocks = _ocr_lines_to_blocks(
            kept_lines,
            page_number=info.page_number,
            doc_id=doc_id,
            start_index=len(native_blocks),
        )
        confidences = [
            w.confidence for line in kept_lines for w in line.words if w.confidence is not None
        ]
        mean = sum(confidences) / len(confidences) if confidences else None
        return blocks, mean

    def _finalize_layout(self, pages: list[Page]) -> None:
        """Cross-page steps: headers and footers, then reading order per page (in place)."""
        cfg = self.config.layout
        mark_headers_and_footers(pages, cfg)
        for page in pages:
            body_size = body_font_size(page.blocks)
            for block in page.blocks:
                block.block_type = classify_block_type(block, body_size, page.height, config=cfg)
            columns = detect_columns(page.blocks, page.width, cfg)
            assign_columns(page.blocks, columns)
            page.num_columns = len(columns)
            page.blocks = reading_order(page.blocks, page.width, page.height, config=cfg)

    def _load_cached(self, doc_id: str) -> Document | None:
        """Return a cached Document with the current ``PARSER_VERSION``, else None.

        Looks in ``output_dir`` first, then (if ``upload_to_gcs``) at
        ``gs://<bucket>/parsed/<doc_id>.json``. A cache must never break ingestion: a
        missing, unreadable or out-of-date copy, or an unreachable bucket, is a miss and
        the PDF is simply parsed again.
        """
        if self.config.output_dir is not None:
            path = self._cache_path(doc_id)
            if path.is_file():
                try:
                    cached = _current_document(path.read_bytes(), doc_id)
                except OSError as exc:
                    logger.warning("cannot read cached %s: %s", path, exc)
                    cached = None
                if cached is not None:
                    return cached

        if self.config.upload_to_gcs:
            key = _gcs_key(doc_id)
            try:
                if storage.exists(key):
                    return _current_document(storage.download_bytes(key), doc_id)
            except Exception as exc:  # Network, credentials, quota: all just a miss.
                logger.warning("GCS cache lookup for %s failed: %s", key, exc)
        return None

    def _save(self, document: Document) -> None:
        """Write JSON to ``output_dir`` and, if enabled, upload it with ``lexguard.storage``.

        The local write is atomic (temp file, then rename), so a crash or a concurrent
        reader never sees half a JSON file. Errors are raised: the caller asked for the
        copy to be stored, so silently losing it would be worse than failing loudly.
        """
        data = document.to_json_bytes()
        if self.config.output_dir is not None:
            path = self._cache_path(document.doc_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            try:
                tmp.write_bytes(data)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        if self.config.upload_to_gcs:
            storage.upload_bytes(_gcs_key(document.doc_id), data, content_type="application/json")

    def _cache_path(self, doc_id: str) -> Path:
        """Local JSON path for a document; only valid when ``output_dir`` is set."""
        assert self.config.output_dir is not None
        return self.config.output_dir / f"{doc_id}.json"


def _gcs_key(doc_id: str) -> str:
    """Object key of the parsed JSON in the bucket."""
    return f"parsed/{doc_id}.json"


def _current_document(data: bytes, doc_id: str) -> Document | None:
    """Parse cached JSON; None unless it is this document from this parser and schema."""
    try:
        document = Document.from_json_bytes(data)
    except (ValueError, UnicodeDecodeError) as exc:  # pydantic's ValidationError is one.
        logger.warning("ignoring unreadable cached document %s: %s", doc_id, exc)
        return None
    if (
        document.doc_id != doc_id
        or document.metadata.parser_version != PARSER_VERSION
        or document.schema_version != SCHEMA_VERSION
    ):
        return None
    return document
