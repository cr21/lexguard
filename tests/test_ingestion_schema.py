"""Tests for the Document schema. Remove the skip marker as you implement each part."""

import pytest

pytestmark = pytest.mark.skip(reason="Day 2: implement lexguard.ingestion.schema first")


def test_bbox_rejects_inverted_coordinates() -> None:
    """BBox(x0=10, y0=0, x1=5, y1=5) raises a ValidationError."""


def test_bbox_union_and_iou() -> None:
    """Union contains both boxes; IoU of a box with itself is 1.0, with a far box 0.0."""


def test_bbox_scaled_converts_pixels_to_points() -> None:
    """A 300 DPI pixel box scaled by 72/300 lands where the native text sits."""


def test_document_json_round_trip() -> None:
    """Document -> to_json_bytes -> from_json_bytes gives an equal Document."""


def test_page_text_excludes_furniture_by_default() -> None:
    """Page.text() drops HEADER and FOOTER blocks unless include_furniture=True."""
