"""Tests for lexguard.ingestion.ocr.

Unit tests fake ``pytesseract.image_to_data`` so they run without the binary. The tests
marked ``needs_tesseract`` run the real thing on the scanned fixture; they skip when the
binary is missing (CI installs it).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytesseract
import pytest
from PIL import Image, ImageDraw

from conftest import NATIVE_PAGES, SCAN_ROTATION_DEGREES
from lexguard.ingestion import ocr
from lexguard.ingestion.backend import PyMuPDFBackend
from lexguard.ingestion.errors import LimitExceededError, OcrUnavailableError
from lexguard.ingestion.metrics import character_error_rate
from lexguard.ingestion.ocr import (
    OcrConfig,
    estimate_skew_angle,
    ocr_page,
    pixels_to_points,
    preprocess,
    run_tesseract,
    tesseract_version,
)
from lexguard.ingestion.schema import BBox

needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="tesseract not installed"
)


def _lined_page(angle: float = 0.0, size: tuple[int, int] = (1000, 1300)) -> Image.Image:
    """White page with dark horizontal 'text lines', rotated by ``angle`` (PIL, CCW)."""
    image = Image.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    for y in range(150, size[1] - 150, 40):
        draw.rectangle((120, y, size[0] - 120, y + 12), fill=0)
    return image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)


def _fake_data(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Build an ``image_to_data`` DICT from row dicts (missing keys get defaults)."""
    defaults: dict[str, Any] = {
        "level": 5,
        "block_num": 1,
        "par_num": 1,
        "line_num": 1,
        "word_num": 1,
        "left": 0,
        "top": 0,
        "width": 10,
        "height": 10,
        "conf": 90,
        "text": "",
    }
    return {key: [row.get(key, value) for row in rows] for key, value in defaults.items()}


def _patch_tesseract(monkeypatch: pytest.MonkeyPatch, result: Any) -> list[dict[str, Any]]:
    """Replace image_to_data; return a list that records each call's kwargs."""
    calls: list[dict[str, Any]] = []

    def fake(image: Image.Image, **kwargs: Any) -> Any:
        calls.append(kwargs)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    return calls


# --------------------------------------------------------------------------- tesseract_version


@needs_tesseract
def test_tesseract_version_when_installed() -> None:
    version = tesseract_version()
    assert version is not None
    assert version[0].isdigit()


def test_tesseract_version_is_none_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "get_tesseract_version", missing)
    assert tesseract_version() is None


# --------------------------------------------------------------------------- pixels_to_points


def test_pixels_to_points_scales_by_72_over_dpi() -> None:
    box = pixels_to_points(BBox(x0=300, y0=600, x1=900, y1=1200), dpi=300)
    assert box == BBox(x0=72, y0=144, x1=216, y1=288)


def test_pixels_to_points_at_72_dpi_is_identity() -> None:
    box = BBox(x0=1, y0=2, x1=3, y1=4)
    assert pixels_to_points(box, dpi=72) == box


def test_pixels_to_points_rejects_bad_dpi() -> None:
    with pytest.raises(ValueError, match="dpi"):
        pixels_to_points(BBox(x0=0, y0=0, x1=1, y1=1), dpi=0)


def test_pixels_to_points_needs_image_size_to_unrotate() -> None:
    with pytest.raises(ValueError, match="image_size"):
        pixels_to_points(BBox(x0=0, y0=0, x1=1, y1=1), dpi=72, deskew_angle_degrees=1.0)


def test_pixels_to_points_box_at_centre_is_unchanged_by_rotation() -> None:
    centre_box = BBox(x0=499, y0=649, x1=501, y1=651)
    box = pixels_to_points(centre_box, dpi=72, deskew_angle_degrees=3.0, image_size=(1000, 1300))
    assert (box.x0 + box.x1) / 2 == pytest.approx(500)
    assert (box.y0 + box.y1) / 2 == pytest.approx(650)


@pytest.mark.parametrize("angle", [-4.0, -1.0, 1.0, 4.0])
def test_pixels_to_points_undoes_a_pil_rotation(angle: float) -> None:
    """Draw a dot, rotate the image like the deskew does, find the dot, map it back.

    This pins the sign convention against PIL itself, not against our own formula.
    """
    size = (1000, 1300)
    original = (150, 200)
    image = Image.new("L", size, 255)
    ImageDraw.Draw(image).ellipse(
        (original[0] - 4, original[1] - 4, original[0] + 4, original[1] + 4), fill=0
    )
    rotated = np.asarray(image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255))
    ys, xs = np.nonzero(rotated < 128)
    cx, cy = float(xs.mean()), float(ys.mean())

    box = pixels_to_points(
        BBox(x0=cx, y0=cy, x1=cx, y1=cy), dpi=72, deskew_angle_degrees=angle, image_size=size
    )
    assert box.x0 == pytest.approx(original[0], abs=1.0)
    assert box.y0 == pytest.approx(original[1], abs=1.0)


def test_pixels_to_points_rotated_box_is_the_bounding_box_of_its_corners() -> None:
    box = pixels_to_points(
        BBox(x0=100, y0=100, x1=200, y1=110),
        dpi=72,
        deskew_angle_degrees=5.0,
        image_size=(1000, 1000),
    )
    # A rotated 100 x 10 box needs a taller axis-aligned box: about 100*sin(5) + 10*cos(5).
    assert box.height == pytest.approx(100 * np.sin(np.radians(5)) + 10 * np.cos(np.radians(5)))
    assert box.width == pytest.approx(100 * np.cos(np.radians(5)) + 10 * np.sin(np.radians(5)))


# --------------------------------------------------------------------------- deskew


@pytest.mark.parametrize("skew", [-3.0, -1.0, 0.0, 1.0, 2.5])
def test_estimate_skew_angle_levels_the_lines(skew: float) -> None:
    gray = np.asarray(_lined_page(skew), dtype=np.uint8)
    assert estimate_skew_angle(gray) == pytest.approx(-skew, abs=0.15)


def test_estimate_skew_angle_on_a_blank_page_is_zero() -> None:
    blank = np.full((800, 600), 255, dtype=np.uint8)
    assert estimate_skew_angle(blank) == 0.0


def test_estimate_skew_angle_never_exceeds_the_limit() -> None:
    gray = np.asarray(_lined_page(12.0), dtype=np.uint8)
    assert abs(estimate_skew_angle(gray)) <= ocr.MAX_DESKEW_DEGREES


# --------------------------------------------------------------------------- preprocess


def test_preprocess_with_every_step_off_is_just_grayscale() -> None:
    image = _lined_page(2.0).convert("RGB")
    config = OcrConfig(deskew=False, denoise=False, binarize=False)
    cleaned, angle = preprocess(image, config)
    assert angle == 0.0
    assert cleaned.mode == "L"
    assert np.array_equal(np.asarray(cleaned), np.asarray(image.convert("L")))


def test_preprocess_keeps_the_image_size() -> None:
    image = _lined_page(2.0, size=(900, 1100))
    cleaned, angle = preprocess(image, OcrConfig())
    assert cleaned.size == (900, 1100)
    assert angle == pytest.approx(-2.0, abs=0.15)


def test_preprocess_binarize_leaves_only_black_and_white() -> None:
    noisy = np.asarray(_lined_page(), dtype=np.float32)
    noisy += np.random.default_rng(0).normal(0, 20, noisy.shape)
    image = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), mode="L")
    cleaned, _ = preprocess(image, OcrConfig(deskew=False, denoise=False))
    assert set(np.unique(np.asarray(cleaned)).tolist()) <= {0, 255}


def test_preprocess_denoise_removes_isolated_specks() -> None:
    pixels = np.full((200, 200), 255, dtype=np.uint8)
    pixels[50, 50] = pixels[120, 30] = pixels[170, 160] = 0  # single-pixel dust
    image = Image.fromarray(pixels, mode="L")
    cleaned, _ = preprocess(image, OcrConfig(deskew=False, binarize=False))
    assert int(np.asarray(cleaned).min()) == 255


def test_preprocess_skips_tiny_angles() -> None:
    image = _lined_page(0.0)
    cleaned, angle = preprocess(image, OcrConfig(denoise=False, binarize=False))
    assert angle == 0.0
    assert np.array_equal(np.asarray(cleaned), np.asarray(image))


def test_preprocess_fills_rotated_corners_with_white() -> None:
    image = _lined_page(3.0)
    cleaned, angle = preprocess(image, OcrConfig(denoise=False, binarize=False))
    assert angle != 0.0
    assert np.asarray(cleaned)[0, 0] == 255


# --------------------------------------------------------------------------- run_tesseract


def test_run_tesseract_groups_words_into_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _fake_data(
        [
            {"level": 1, "conf": -1},  # page row
            {"level": 2, "conf": -1},  # block row
            {"text": "Section", "left": 10, "top": 20, "width": 50, "height": 12, "conf": 96},
            {"text": "4.2", "left": 65, "top": 20, "width": 20, "height": 12, "conf": 88.5},
            {"text": "Payment", "line_num": 2, "left": 10, "top": 40, "conf": 91},
            {"text": "Notices", "block_num": 2, "left": 300, "top": 20, "conf": 70},
        ]
    )
    _patch_tesseract(monkeypatch, data)
    lines = run_tesseract(Image.new("L", (100, 100), 255), OcrConfig())

    assert [[w.text for w in line.words] for line in lines] == [
        ["Section", "4.2"],
        ["Payment"],
        ["Notices"],
    ]
    assert [(ln.block_num, ln.par_num, ln.line_num) for ln in lines] == [
        (1, 1, 1),
        (1, 1, 2),
        (2, 1, 1),
    ]
    first = lines[0].words[0]
    assert first.bbox == BBox(x0=10, y0=20, x1=60, y1=32)  # still pixels
    assert first.confidence == pytest.approx(0.96)
    assert lines[0].words[1].confidence == pytest.approx(0.885)


def test_run_tesseract_skips_layout_rows_and_blank_words(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _fake_data(
        [
            {"conf": -1, "text": ""},
            {"conf": "-1", "text": ""},  # older pytesseract returns strings
            {"conf": 95, "text": "   "},
            {"conf": "93", "text": "kept"},
        ]
    )
    _patch_tesseract(monkeypatch, data)
    lines = run_tesseract(Image.new("L", (10, 10), 255), OcrConfig())
    assert [w.text for line in lines for w in line.words] == ["kept"]


def test_run_tesseract_applies_min_word_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _fake_data(
        [{"text": "low", "conf": 30}, {"text": "edge", "conf": 50}, {"text": "high", "conf": 99}]
    )
    _patch_tesseract(monkeypatch, data)
    lines = run_tesseract(Image.new("L", (10, 10), 255), OcrConfig(min_word_confidence=0.5))
    assert [w.text for line in lines for w in line.words] == ["edge", "high"]


def test_run_tesseract_passes_config_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_tesseract(monkeypatch, _fake_data([]))
    config = OcrConfig(language="deu", oem=3, psm=6, timeout_seconds=12.5)
    assert run_tesseract(Image.new("L", (10, 10), 255), config) == []
    (kwargs,) = calls
    assert kwargs["lang"] == "deu"
    assert kwargs["config"] == "--oem 3 --psm 6"
    assert kwargs["timeout"] == 13  # whole seconds, rounded up
    assert kwargs["output_type"] == pytesseract.Output.DICT


def test_run_tesseract_missing_binary_raises_our_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tesseract(monkeypatch, pytesseract.TesseractNotFoundError())
    with pytest.raises(OcrUnavailableError, match="not found"):
        run_tesseract(Image.new("L", (10, 10), 255), OcrConfig())


def test_run_tesseract_failure_raises_our_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tesseract(monkeypatch, pytesseract.TesseractError(1, "Failed loading language"))
    with pytest.raises(OcrUnavailableError, match="language"):
        run_tesseract(Image.new("L", (10, 10), 255), OcrConfig())


def test_run_tesseract_timeout_raises_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tesseract(monkeypatch, RuntimeError("Tesseract process timeout"))
    with pytest.raises(LimitExceededError, match="longer than"):
        run_tesseract(Image.new("L", (10, 10), 255), OcrConfig(timeout_seconds=5))


# --------------------------------------------------------------------------- ocr_page (faked)


def test_ocr_page_converts_boxes_to_points(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _fake_data(
        [
            {"text": "a", "left": 300, "top": 600, "width": 300, "height": 150, "conf": 80},
            {"text": "b", "left": 0, "top": 0, "width": 30, "height": 30, "conf": 100},
        ]
    )
    _patch_tesseract(monkeypatch, data)
    config = OcrConfig(deskew=False, denoise=False, binarize=False)
    result = ocr_page(Image.new("RGB", (2550, 3300), "white"), config)

    words = [w for line in result.lines for w in line.words]
    assert words[0].bbox == BBox(x0=72, y0=144, x1=144, y1=180)
    assert result.mean_confidence == pytest.approx(0.9)
    assert result.deskew_angle_degrees == 0.0
    assert result.seconds >= 0.0


def test_ocr_page_with_no_words_has_no_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tesseract(monkeypatch, _fake_data([{"conf": -1}]))
    result = ocr_page(Image.new("L", (100, 100), 255))
    assert result.lines == []
    assert result.mean_confidence is None


# --------------------------------------------------------------------------- real tesseract


def _ocr_scanned_page(scanned_pdf: Path, page_number: int) -> ocr.OcrPageResult:
    config = OcrConfig()
    with PyMuPDFBackend.from_path(scanned_pdf) as backend:
        return ocr_page(backend.render(page_number, config.dpi), config)


def _text(result: ocr.OcrPageResult) -> str:
    return "\n".join(" ".join(w.text for w in line.words) for line in result.lines)


@needs_tesseract
@pytest.mark.parametrize("page_number", range(1, len(NATIVE_PAGES) + 1))
def test_ocr_page_reads_the_scan(native_pdf: Path, scanned_pdf: Path, page_number: int) -> None:
    result = _ocr_scanned_page(scanned_pdf, page_number)
    with pymupdf.open(native_pdf) as native:
        reference = native[page_number - 1].get_text(sort=True)
    assert character_error_rate(reference, _text(result)) < 0.05
    assert result.mean_confidence is not None
    assert 0.8 < result.mean_confidence <= 1.0
    assert result.deskew_angle_degrees == pytest.approx(-SCAN_ROTATION_DEGREES, abs=0.15)


@needs_tesseract
def test_ocr_boxes_sit_on_the_scanned_text(native_pdf: Path, scanned_pdf: Path) -> None:
    """Each OCR word box should match where that word is drawn on the (skewed) scan.

    Expected position: the native word box rotated by the fixture's skew about the page
    centre, exactly as the fake scanner did it. IoU above 0.5 means highlights land on text.
    """
    result = _ocr_scanned_page(scanned_pdf, 1)
    with pymupdf.open(native_pdf) as native:
        page = native[0]
        native_words = {
            w[4]: BBox(x0=w[0], y0=w[1], x1=w[2], y1=w[3]) for w in page.get_text("words")
        }
        size = (round(page.rect.width), round(page.rect.height))

    checked = 0
    for line in result.lines:
        for word in line.words:
            target = native_words.get(word.text)
            if target is None or len(word.text) < 4:
                continue
            # The scan rotated the page by +SKEW; undoing a -SKEW deskew does the same.
            expected = pixels_to_points(
                target, dpi=72, deskew_angle_degrees=-SCAN_ROTATION_DEGREES, image_size=size
            )
            assert word.bbox.intersection_over_union(expected) > 0.5, word.text
            checked += 1
    assert checked >= 10


@needs_tesseract
def test_ocr_page_boxes_are_inside_the_page(scanned_pdf: Path) -> None:
    result = _ocr_scanned_page(scanned_pdf, 1)
    for line in result.lines:
        for word in line.words:
            assert -1 <= word.bbox.x0 <= word.bbox.x1 <= 613
            assert -1 <= word.bbox.y0 <= word.bbox.y1 <= 793
