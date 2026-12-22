"""End-to-end tests: native, two-column and scanned PDFs all produce the same schema.

The OCR tests need the Tesseract binary. They skip themselves when it is missing, and CI
installs it (see the Day 2 guide), so they do run there.
"""

import json
import shutil
from collections.abc import Callable
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from conftest import (
    HEADER_TEXT,
    LEFT_COLUMN,
    RIGHT_COLUMN,
    TITLE_TEXT,
    footer_text,
    native_body_text,
)
from lexguard import storage
from lexguard.ingestion import service as service_module
from lexguard.ingestion.backend import PdfBackend
from lexguard.ingestion.errors import (
    CorruptPdfError,
    LimitExceededError,
    OcrUnavailableError,
    UnsupportedFileError,
)
from lexguard.ingestion.metrics import character_error_rate, reading_order_agreement
from lexguard.ingestion.schema import BlockType, Document, ExtractionMethod, Page
from lexguard.ingestion.service import (
    PARSER_VERSION,
    IngestionConfig,
    IngestionLimits,
    IngestionService,
    compute_doc_id,
)

# ---------------------------------------------------------------------------- helpers


@pytest.fixture
def page_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record every page actually parsed (``_process_page`` calls), across all services."""
    calls: list[int] = []
    original: Callable[[IngestionService, PdfBackend, int, str], Page]
    original = IngestionService._process_page

    def counting(self: IngestionService, backend: PdfBackend, page: int, doc_id: str) -> Page:
        calls.append(page)
        return original(self, backend, page, doc_id)

    monkeypatch.setattr(IngestionService, "_process_page", counting)
    return calls


class FakeBucket:
    """Stands in for ``lexguard.storage``: an in-memory bucket, optionally broken."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.content_types: dict[str, str] = {}
        self.broken = False

    def exists(self, key: str) -> bool:
        if self.broken:
            raise ConnectionError("bucket unreachable")
        return key in self.objects

    def download_bytes(self, key: str) -> bytes:
        return self.objects[key]

    def upload_bytes(self, key: str, data: bytes, content_type: str = "application/pdf") -> str:
        self.objects[key] = data
        self.content_types[key] = content_type
        return f"gs://fake/{key}"


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch) -> FakeBucket:
    fake = FakeBucket()
    for name in ("exists", "download_bytes", "upload_bytes"):
        monkeypatch.setattr(storage, name, getattr(fake, name))
    return fake


def _service(**config: object) -> IngestionService:
    return IngestionService(IngestionConfig(**config))  # type: ignore[arg-type]


# ------------------------------------------------------------------ end to end

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="no tesseract")


@pytest.fixture(scope="module")
def native_doc(native_pdf: Path) -> Document:
    return IngestionService().ingest_path(native_pdf)


@pytest.fixture(scope="module")
def two_column_doc(two_column_pdf: Path) -> Document:
    return IngestionService().ingest_path(two_column_pdf)


@pytest.fixture(scope="module")
def scanned_doc(scanned_pdf: Path) -> Document:
    if shutil.which("tesseract") is None:
        pytest.skip("no tesseract")
    return IngestionService().ingest_path(scanned_pdf)


def _check_geometry(document: Document) -> None:
    """Every box sits on its page (1 pt slack for OCR rounding) and order is 0..n-1."""
    for page in document.pages:
        assert [b.reading_order for b in page.blocks] == list(range(len(page.blocks)))
        for block in page.blocks:
            assert block.page_number == page.page_number
            for box in [block.bbox, *(w.bbox for w in block.words)]:
                assert -1 <= box.x0 <= box.x1 <= page.width + 1, (block.text, box)
                assert -1 <= box.y0 <= box.y1 <= page.height + 1, (block.text, box)
        # Ids are given in extraction order and stay stable when layout reorders blocks,
        # so they are a permutation of b0..b(n-1), not necessarily in reading order.
        prefix = f"{document.doc_id[:12]}-p{page.page_number}-b"
        ids = [b.block_id for b in page.blocks]
        assert all(i.startswith(prefix) for i in ids), ids
        assert sorted(int(i.removeprefix(prefix)) for i in ids) == list(range(len(ids)))


def test_native_pdf_produces_document(native_doc: Document, native_pdf: Path) -> None:
    """3 pages, all NATIVE, blocks have bboxes inside the page and reading_order 0..n-1."""
    data = native_pdf.read_bytes()
    assert native_doc.doc_id == compute_doc_id(data)[0]
    meta = native_doc.metadata
    assert (meta.page_count, meta.sha256, meta.file_size_bytes) == (
        3,
        sha256(data).hexdigest(),
        len(data),
    )
    assert meta.parser_version == PARSER_VERSION
    assert meta.pymupdf_version
    assert meta.processing_seconds is not None and meta.processing_seconds > 0
    assert [p.method for p in native_doc.pages] == [ExtractionMethod.NATIVE] * 3
    _check_geometry(native_doc)
    for page in native_doc.pages:
        assert page.ocr_mean_confidence is None
        assert page.num_columns == 1
        assert page.blocks[0].text == HEADER_TEXT
        assert page.blocks[0].block_type == BlockType.HEADER
        assert page.blocks[-1].text == footer_text(page.page_number)
        assert page.blocks[-1].block_type == BlockType.FOOTER
        assert all(
            b.method == ExtractionMethod.NATIVE and b.confidence is None for b in page.blocks
        )
        assert character_error_rate(native_body_text(page.page_number), page.text()) < 0.05


def test_two_column_pdf_produces_document(two_column_doc: Document) -> None:
    """Same schema; page 1 has num_columns == 2."""
    _check_geometry(two_column_doc)
    assert [p.num_columns for p in two_column_doc.pages] == [2, 2]
    first = two_column_doc.pages[0]
    assert first.blocks[0].text == TITLE_TEXT
    assert first.blocks[0].block_type == BlockType.TITLE
    assert first.blocks[0].column is None
    reading = [b.text for b in first.blocks]
    expected = [TITLE_TEXT, *LEFT_COLUMN, *RIGHT_COLUMN]
    assert reading_order_agreement(expected, reading) == 1.0
    assert [b.column for b in first.blocks[1:]] == [0, 0, 1, 1]


@needs_tesseract
def test_scanned_pdf_produces_document(scanned_doc: Document) -> None:
    """Same schema; pages are OCR, words have confidences, ocr_mean_confidence is set."""
    assert scanned_doc.metadata.tesseract_version
    assert [p.method for p in scanned_doc.pages] == [ExtractionMethod.OCR] * 3
    _check_geometry(scanned_doc)
    for page in scanned_doc.pages:
        assert page.ocr_mean_confidence is not None and 0.8 < page.ocr_mean_confidence <= 1
        assert not any("low OCR confidence" in w for w in page.warnings)
        for block in page.blocks:
            assert block.method == ExtractionMethod.OCR
            assert block.words, block.text
            assert block.confidence is not None
            assert all(w.confidence is not None and 0 <= w.confidence <= 1 for w in block.words)
        types = {b.block_type for b in page.blocks}
        assert {BlockType.HEADER, BlockType.FOOTER} <= types  # furniture found on scans too


@needs_tesseract
def test_scanned_text_matches_native_text(native_doc: Document, scanned_doc: Document) -> None:
    """CER between scanned_pdf body text and native_pdf body text is below 0.05."""
    for native, scanned in zip(native_doc.pages, scanned_doc.pages, strict=True):
        assert character_error_rate(native.text(), scanned.text()) < 0.05
        truth = native_body_text(native.page_number)
        assert character_error_rate(truth, scanned.text()) < 0.05


@needs_tesseract
def test_ocr_bboxes_line_up_with_native_bboxes(native_doc: Document, scanned_doc: Document) -> None:
    """Matching blocks on native and scanned page 1 have IoU above 0.5 (coordinate check)."""
    native, scanned = native_doc.pages[0], scanned_doc.pages[0]
    for block in native.blocks:
        match = max(scanned.blocks, key=lambda o: SequenceMatcher(None, block.text, o.text).ratio())
        assert SequenceMatcher(None, block.text, match.text).ratio() > 0.9, block.text
        assert block.bbox.intersection_over_union(match.bbox) > 0.5, block.text


def _assert_matches_schema(value: object, schema: dict[str, Any], defs: dict[str, Any]) -> None:
    """Small structural check against a pydantic JSON schema (jsonschema is not a dep)."""
    if "$ref" in schema:
        schema = defs[schema["$ref"].rsplit("/", 1)[1]]
    if "anyOf" in schema:
        errors = []
        for option in schema["anyOf"]:
            try:
                _assert_matches_schema(value, option, defs)
                return
            except AssertionError as exc:
                errors.append(exc)
        raise AssertionError(f"{value!r} matches no option: {errors}")
    if "enum" in schema:
        assert value in schema["enum"], value
    kind = schema.get("type")
    if kind == "object":
        assert isinstance(value, dict)
        assert set(schema.get("required", [])) <= set(value), set(schema["required"]) - set(value)
        assert set(value) <= set(schema["properties"]), set(value) - set(schema["properties"])
        for key, item in value.items():
            _assert_matches_schema(item, schema["properties"][key], defs)
    elif kind == "array":
        assert isinstance(value, list)
        for item in value:
            _assert_matches_schema(item, schema["items"], defs)
    elif kind is not None:
        allowed: dict[str, tuple[type, ...]] = {
            "string": (str,),
            "integer": (int,),
            "number": (int, float),
            "boolean": (bool,),
            "null": (type(None),),
        }
        assert isinstance(value, allowed[kind]), (kind, value)
        assert kind == "boolean" or not isinstance(value, bool), (kind, value)
        if isinstance(value, int | float) and not isinstance(value, bool):
            assert value >= schema.get("minimum", value), (value, schema)
            assert value <= schema.get("maximum", value), (value, schema)


@needs_tesseract
def test_all_three_types_share_one_schema(
    native_doc: Document, two_column_doc: Document, scanned_doc: Document
) -> None:
    """The JSON of all three Documents validates against Document.model_json_schema()."""
    schema = Document.model_json_schema()
    for document in (native_doc, two_column_doc, scanned_doc):
        payload = json.loads(document.to_json_bytes())
        _assert_matches_schema(payload, schema, schema["$defs"])
        assert Document.from_json_bytes(document.to_json_bytes()) == document


@needs_tesseract
def test_mixed_pdf_picks_a_method_per_page(mixed_pdf: Path) -> None:
    """Native pages 1-2 plus a scanned signature page: NATIVE, NATIVE, OCR."""
    document = IngestionService().ingest_path(mixed_pdf)
    assert [p.method for p in document.pages] == [
        ExtractionMethod.NATIVE,
        ExtractionMethod.NATIVE,
        ExtractionMethod.OCR,
    ]
    assert all(p.blocks for p in document.pages)


@needs_tesseract
def test_garbled_text_layer_is_read_with_ocr(garbled_pdf: Path) -> None:
    page = IngestionService().ingest_path(garbled_pdf).pages[0]
    assert page.method == ExtractionMethod.OCR
    assert any("garbage_ratio" in w for w in page.warnings)
    assert "DEFINITIONS" in page.text()


EXHIBIT_LINES = [
    "EXHIBIT B - PRICING SCHEDULE",
    "Monthly fee is ten thousand dollars.",
    "Late payments accrue interest monthly.",
]
IMAGE_RECT = (72.0, 400.0, 540.0, 616.0)  # 468 x 216 pt: 21% of the page, >= 15% hybrid
NATIVE_INTRO = [
    "1. SERVICES. Provider shall perform the services described in this Agreement.",
    "2. TERM. This Agreement starts on the Effective Date and runs for one year.",
]


@pytest.fixture(scope="module")
def hybrid_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Native clauses on top, then a picture of an exhibit with three lines of text.

    The exhibit's first line is ALSO drawn as native text exactly over the picture, as
    some PDF tools do, so OCR finds it twice. Built with PyMuPDF only (its built-in
    Helvetica), so it is identical on macOS and in CI.
    """
    x0, y0, x1, y1 = IMAGE_RECT
    picture = pymupdf.open()
    sheet = picture.new_page(width=x1 - x0, height=y1 - y0)
    for i, line in enumerate(EXHIBIT_LINES):
        sheet.insert_text((14, 30 + i * 40), line, fontsize=14)
    png = sheet.get_pixmap(dpi=200).tobytes("png")

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for i, line in enumerate(NATIVE_INTRO):
        page.insert_text((72, 100 + i * 20), line, fontsize=11)
    page.insert_image(pymupdf.Rect(x0, y0, x1, y1), stream=png)
    page.insert_text((x0 + 14, y0 + 30), EXHIBIT_LINES[0], fontsize=14)  # the duplicate
    path = tmp_path_factory.mktemp("pdfs") / "hybrid.pdf"
    doc.save(path)
    return path


@needs_tesseract
def test_hybrid_page_ocrs_the_image_without_duplicates(hybrid_pdf: Path) -> None:
    """Native text stays native, the picture is OCR'd, and its duplicated line appears once."""
    document = IngestionService().ingest_path(hybrid_pdf)
    _check_geometry(document)
    page = document.pages[0]
    assert page.method == ExtractionMethod.HYBRID
    assert any("largest_image_coverage" in w for w in page.warnings)

    native = [b for b in page.blocks if b.method == ExtractionMethod.NATIVE]
    ocr = [b for b in page.blocks if b.method == ExtractionMethod.OCR]
    native_text = " ".join(b.text for b in native)
    for line in [*NATIVE_INTRO, EXHIBIT_LINES[0]]:
        assert line in native_text

    # Only the two lines that exist nowhere else come from OCR, with words and scores.
    ocr_text = " ".join(b.text for b in ocr)
    for line in EXHIBIT_LINES[1:]:
        assert character_error_rate(line, _closest_line(line, ocr_text)) < 0.05, ocr_text
    assert "EXHIBIT" not in ocr_text.upper()
    assert page.text().upper().count("PRICING SCHEDULE") == 1

    assert page.ocr_mean_confidence is not None and page.ocr_mean_confidence > 0.8
    x0, y0, x1, y1 = IMAGE_RECT
    for block in ocr:
        assert block.words and block.confidence is not None
        # Crop coordinates were shifted back onto the page: inside the picture.
        assert x0 - 2 <= block.bbox.x0 and block.bbox.x1 <= x1 + 2, block.bbox
        assert y0 - 2 <= block.bbox.y0 and block.bbox.y1 <= y1 + 2, block.bbox


def _closest_line(line: str, text: str) -> str:
    """The stretch of ``text`` most like ``line`` (OCR blocks may hold several lines)."""
    words = text.split()
    size = len(line.split())
    windows = [" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))]
    return max(windows, key=lambda w: SequenceMatcher(None, line, w).ratio())


def test_missing_tesseract_fails_a_scan_loudly(
    scanned_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not an empty Document with warnings: OcrUnavailableError reaches the caller."""
    monkeypatch.setattr(service_module, "tesseract_version", lambda: None)
    with pytest.raises(OcrUnavailableError):
        IngestionService().ingest_path(scanned_pdf)


# ------------------------------------------------------------------ input validation


def test_same_bytes_give_same_doc_id_and_use_cache(native_pdf: Path, page_calls: list[int]) -> None:
    """Ingesting the same file twice returns the cached Document without re-parsing."""
    service = IngestionService()
    first = service.ingest_path(native_pdf)
    second = service.ingest_bytes(native_pdf.read_bytes(), source_uri="elsewhere")
    assert second is first
    assert first.doc_id == compute_doc_id(native_pdf.read_bytes())[0]
    assert page_calls == [1, 2, 3]  # parsed once


def test_non_pdf_bytes_are_rejected() -> None:
    """b'hello' raises UnsupportedFileError."""
    with pytest.raises(UnsupportedFileError):
        IngestionService().ingest_bytes(b"hello", source_uri="hello.txt")


def test_corrupt_pdf_is_rejected(native_pdf: Path) -> None:
    """A truncated PDF raises CorruptPdfError, not a PyMuPDF exception."""
    data = native_pdf.read_bytes()
    with pytest.raises(CorruptPdfError):
        IngestionService().ingest_bytes(data[: len(data) // 2], source_uri="cut.pdf")


def test_page_limit_is_enforced(native_pdf: Path) -> None:
    """IngestionLimits(max_pages=2) on a 3-page PDF raises LimitExceededError."""
    service = _service(limits=IngestionLimits(max_pages=2))
    with pytest.raises(LimitExceededError):
        service.ingest_path(native_pdf)


# ------------------------------------------------------------------ local JSON cache


def test_save_writes_json_named_by_doc_id(native_pdf: Path, tmp_path: Path) -> None:
    out = tmp_path / "parsed" / "nested"  # created on demand
    document = _service(output_dir=out).ingest_path(native_pdf)
    path = out / f"{document.doc_id}.json"
    assert Document.from_json_bytes(path.read_bytes()) == document
    assert [p.name for p in out.iterdir()] == [path.name]  # no temp files left behind


def test_new_service_loads_from_disk_without_parsing(
    native_pdf: Path, tmp_path: Path, page_calls: list[int]
) -> None:
    first = _service(output_dir=tmp_path).ingest_path(native_pdf)
    page_calls.clear()
    second = _service(output_dir=tmp_path).ingest_path(native_pdf)  # empty memory cache
    assert second == first
    assert page_calls == []


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda raw: b"{not json",
        lambda raw: b"\xff\xfe binary junk",
        lambda raw: raw.replace(PARSER_VERSION.encode(), b"0.0.1"),  # older parser
        lambda raw: raw.replace(b'"schema_version": "1.0"', b'"schema_version": "0.9"'),
        lambda raw: raw.replace(b'"doc_id": "doc_', b'"doc_id": "xoc_'),  # someone else's
    ],
    ids=["bad-json", "binary", "old-parser", "old-schema", "wrong-doc"],
)
def test_bad_or_stale_cache_is_a_miss(
    native_pdf: Path,
    tmp_path: Path,
    page_calls: list[int],
    corrupt: Callable[[bytes], bytes],
) -> None:
    """The PDF is parsed again and the file is replaced with a good copy."""
    document = _service(output_dir=tmp_path).ingest_path(native_pdf)
    path = tmp_path / f"{document.doc_id}.json"
    raw = path.read_bytes()
    path.write_bytes(corrupt(raw))
    assert path.read_bytes() != raw, "the corruption must change the file"

    page_calls.clear()
    again = _service(output_dir=tmp_path).ingest_path(native_pdf)
    assert page_calls == [1, 2, 3]
    assert again.doc_id == document.doc_id
    assert Document.from_json_bytes(path.read_bytes()).metadata.parser_version == PARSER_VERSION


def test_no_output_dir_writes_nothing(
    native_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    IngestionService().ingest_path(native_pdf)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------------ GCS cache


def test_upload_to_gcs_stores_json_under_parsed(native_pdf: Path, bucket: FakeBucket) -> None:
    document = _service(upload_to_gcs=True).ingest_path(native_pdf)
    key = f"parsed/{document.doc_id}.json"
    assert Document.from_json_bytes(bucket.objects[key]) == document
    assert bucket.content_types[key] == "application/json"


def test_gcs_copy_is_used_without_output_dir(
    native_pdf: Path, bucket: FakeBucket, page_calls: list[int]
) -> None:
    first = _service(upload_to_gcs=True).ingest_path(native_pdf)
    page_calls.clear()
    assert _service(upload_to_gcs=True).ingest_path(native_pdf) == first
    assert page_calls == []


def test_local_copy_wins_over_gcs(native_pdf: Path, tmp_path: Path, bucket: FakeBucket) -> None:
    _service(output_dir=tmp_path, upload_to_gcs=True).ingest_path(native_pdf)
    bucket.broken = True  # would raise if it were asked
    _service(output_dir=tmp_path, upload_to_gcs=True).ingest_path(native_pdf)


def test_unreachable_bucket_is_a_miss_not_an_error(
    native_pdf: Path, bucket: FakeBucket, page_calls: list[int]
) -> None:
    bucket.broken = True
    document = _service(upload_to_gcs=True).ingest_path(native_pdf)
    assert page_calls == [1, 2, 3]
    assert f"parsed/{document.doc_id}.json" in bucket.objects  # the save still happened
