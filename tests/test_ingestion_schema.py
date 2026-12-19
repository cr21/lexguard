"""Tests for the Document schema."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from lexguard.ingestion.schema import (
    SCHEMA_VERSION,
    BBox,
    Block,
    BlockType,
    Document,
    DocumentMetadata,
    ExtractionMethod,
    Page,
    Word,
)

# --------------------------------------------------------------------------- helpers

# Non-ASCII on purpose (e acute, en dash, curly quotes, section sign) to test UTF-8 output.
DEFS = "1. DEFINITIONS. Caf\u00e9 \u2013 \u201cquoted\u201d \u00a7 1."


def _block(
    page: int,
    order: int,
    text: str,
    block_type: BlockType = BlockType.PARAGRAPH,
    method: ExtractionMethod = ExtractionMethod.NATIVE,
) -> Block:
    return Block(
        block_id=f"doc_abc-p{page}-b{order}",
        page_number=page,
        block_type=block_type,
        text=text,
        bbox=BBox(x0=72, y0=100 + 20 * order, x1=540, y1=115 + 20 * order),
        reading_order=order,
        method=method,
    )


def _page(number: int, blocks: list[Block], method: ExtractionMethod) -> Page:
    return Page(page_number=number, width=612, height=792, method=method, blocks=blocks)


@pytest.fixture
def document() -> Document:
    """Two native pages and one OCR page, with headers/footers and shuffled block order."""
    page1 = _page(
        1,
        [
            # Deliberately out of reading order in the list.
            _block(1, 2, "Second paragraph."),
            _block(1, 0, "CONFIDENTIAL", BlockType.HEADER),
            _block(1, 1, DEFS),
            _block(1, 3, "Page 1 of 3", BlockType.FOOTER),
        ],
        ExtractionMethod.NATIVE,
    )
    page2 = _page(2, [_block(2, 0, "2. TERM.")], ExtractionMethod.NATIVE)
    ocr_block = _block(3, 0, "IN WITNESS WHEREOF", method=ExtractionMethod.OCR).model_copy(
        update={
            "confidence": 0.91,
            "words": [
                Word(text="IN", bbox=BBox(x0=72, y0=100, x1=85, y1=115), confidence=0.95),
                Word(text="WITNESS", bbox=BBox(x0=88, y0=100, x1=150, y1=115), confidence=0.87),
            ],
        }
    )
    page3 = _page(3, [ocr_block], ExtractionMethod.OCR).model_copy(
        update={"ocr_mean_confidence": 0.91, "warnings": ["low contrast"]}
    )
    metadata = DocumentMetadata(
        source_uri="gs://bucket/contract.pdf",
        sha256="a" * 64,
        file_size_bytes=12345,
        page_count=3,
        parser_version="0.1.0",
        processing_seconds=1.5,
    )
    # Pages also out of order in the list.
    return Document(doc_id="doc_" + "a" * 16, metadata=metadata, pages=[page2, page3, page1])


# --------------------------------------------------------------------------- BBox


def test_bbox_rejects_inverted_coordinates() -> None:
    """BBox(x0=10, y0=0, x1=5, y1=5) raises a ValidationError."""
    with pytest.raises(ValidationError):
        BBox(x0=10, y0=0, x1=5, y1=5)
    with pytest.raises(ValidationError):
        BBox(x0=0, y0=10, x1=5, y1=5)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_bbox_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValidationError):
        BBox(x0=0, y0=0, x1=bad, y1=5)


def test_bbox_allows_zero_area() -> None:
    box = BBox(x0=5, y0=5, x1=5, y1=5)
    assert box.area == 0.0


def test_bbox_dimensions() -> None:
    box = BBox(x0=10, y0=20, x1=40, y1=60)
    assert box.width == 30
    assert box.height == 40
    assert box.area == 1200


def test_bbox_union_and_iou() -> None:
    """Union contains both boxes; IoU of a box with itself is 1.0, with a far box 0.0."""
    a = BBox(x0=0, y0=0, x1=10, y1=10)
    b = BBox(x0=5, y0=5, x1=20, y1=15)
    far = BBox(x0=100, y0=100, x1=110, y1=110)

    assert a.union(b) == BBox(x0=0, y0=0, x1=20, y1=15)
    assert a.union(b) == b.union(a)

    assert a.intersection_over_union(a) == pytest.approx(1.0)
    assert a.intersection_over_union(far) == 0.0
    # Overlap 5x5=25; union 100 + 150 - 25 = 225.
    assert a.intersection_over_union(b) == pytest.approx(25 / 225)
    assert a.intersection_over_union(b) == pytest.approx(b.intersection_over_union(a))


def test_bbox_iou_touching_edges_is_zero() -> None:
    a = BBox(x0=0, y0=0, x1=10, y1=10)
    touching = BBox(x0=10, y0=0, x1=20, y1=10)
    assert a.intersection_over_union(touching) == 0.0


def test_bbox_iou_zero_area_boxes() -> None:
    dot = BBox(x0=5, y0=5, x1=5, y1=5)
    assert dot.intersection_over_union(dot) == 0.0


def test_bbox_scaled_converts_pixels_to_points() -> None:
    """A 300 DPI pixel box scaled by 72/300 lands where the native text sits."""
    native = BBox(x0=72, y0=144, x1=288, y1=156)  # 1in, 2in, 4in, 2in+12pt
    pixels = BBox(x0=300, y0=600, x1=1200, y1=650)  # same place at 300 DPI
    scaled = pixels.scaled(72 / 300)
    assert scaled.x0 == pytest.approx(native.x0)
    assert scaled.y0 == pytest.approx(native.y0)
    assert scaled.x1 == pytest.approx(native.x1)
    assert scaled.y1 == pytest.approx(native.y1)
    assert scaled.intersection_over_union(native) == pytest.approx(1.0)


def test_bbox_normalized() -> None:
    box = BBox(x0=61.2, y0=79.2, x1=306, y1=792)
    assert box.normalized(612, 792) == pytest.approx((0.1, 0.1, 0.5, 1.0))


def test_bbox_is_frozen() -> None:
    box = BBox(x0=0, y0=0, x1=1, y1=1)
    with pytest.raises(ValidationError):
        box.x0 = 5  # type: ignore[misc]


# --------------------------------------------------------------------------- Document


def test_document_json_round_trip(document: Document) -> None:
    """Document -> to_json_bytes -> from_json_bytes gives an equal Document."""
    data = document.to_json_bytes()
    assert isinstance(data, bytes)
    restored = Document.from_json_bytes(data)
    assert restored == document
    # Stable: serialising again gives identical bytes.
    assert restored.to_json_bytes() == data
    # Enums survive as enums, not bare strings.
    assert restored.pages[0].method is ExtractionMethod.NATIVE
    assert restored.schema_version == SCHEMA_VERSION


def test_document_json_is_utf8_not_escaped(document: Document) -> None:
    data = document.to_json_bytes()
    assert "Caf\u00e9".encode() in data


def test_page_text_excludes_furniture_by_default(document: Document) -> None:
    """Page.text() drops HEADER and FOOTER blocks unless include_furniture=True."""
    page1 = next(p for p in document.pages if p.page_number == 1)
    assert page1.text() == f"{DEFS}\n\nSecond paragraph."
    assert page1.text(include_furniture=True) == (
        f"CONFIDENTIAL\n\n{DEFS}\n\nSecond paragraph.\n\nPage 1 of 3"
    )


def test_iter_blocks_orders_by_page_then_reading_order(document: Document) -> None:
    texts = [b.text for b in document.iter_blocks()]
    assert texts == [
        DEFS,
        "Second paragraph.",
        "2. TERM.",
        "IN WITNESS WHEREOF",
    ]
    assert len(document.iter_blocks(include_furniture=True)) == 6


def test_full_text_separates_pages_with_form_feed(document: Document) -> None:
    text = document.full_text()
    pages = text.split("\f")
    assert len(pages) == 3
    assert pages[0].startswith("1. DEFINITIONS")
    assert pages[1] == "2. TERM."
    assert pages[2] == "IN WITNESS WHEREOF"
    assert "CONFIDENTIAL" not in text
    assert "CONFIDENTIAL" in document.full_text(include_furniture=True)


def test_method_summary(document: Document) -> None:
    assert document.method_summary == {ExtractionMethod.NATIVE: 2, ExtractionMethod.OCR: 1}


def test_word_confidence_must_be_in_unit_range() -> None:
    with pytest.raises(ValidationError):
        Word(text="x", bbox=BBox(x0=0, y0=0, x1=1, y1=1), confidence=87.0)
