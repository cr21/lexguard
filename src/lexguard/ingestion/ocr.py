"""OCR for scanned pages: render, clean up the image, run Tesseract, map back to points.

Pipeline for one page:
    render at ``dpi`` -> preprocess (grayscale, deskew, denoise, binarise)
    -> Tesseract ``image_to_data`` (words, boxes, confidences, block/par/line numbers)
    -> words grouped into lines and blocks using Tesseract's own numbering
    -> boxes converted from pixels to points (``72 / dpi``), undoing any deskew rotation.

Install Tesseract as a system package (macOS: ``brew install tesseract``; check first with
``tesseract --version``, it may already be there. Ubuntu/CI: ``apt-get install tesseract-ocr``).
``pytesseract`` only calls the binary.

Angle convention: a positive ``deskew_angle_degrees`` means the image was rotated
counter-clockwise (as seen on screen) by that many degrees about its centre, which is what
``PIL.Image.rotate`` and ``cv2.getRotationMatrix2D`` both do for a positive angle.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt
import pytesseract
from PIL import Image

from lexguard.ingestion.errors import LimitExceededError, OcrUnavailableError
from lexguard.ingestion.schema import BBox, Word

# Deskew search: scans are rarely more than a few degrees off. A bigger "skew" is usually
# a page placed sideways, which is a rotation problem (90/180/270), not a deskew problem.
MAX_DESKEW_DEGREES = 5.0
# Angles smaller than this are left alone: rotating resamples every pixel and blurs glyphs.
MIN_DESKEW_DEGREES = 0.1
# Angle estimation runs on a downscaled copy; text lines survive this size comfortably.
_DESKEW_WORK_SIDE_PX = 1200


@dataclass(frozen=True, slots=True)
class OcrConfig:
    """OCR settings. 300 DPI is the usual sweet spot for body text in contracts.

    Lower DPI loses small print and footnotes; much higher DPI is slower and can make
    Tesseract split characters on noisy scans.
    """

    dpi: int = 300
    language: str = "eng"
    oem: int = 1  # 1 = LSTM engine only.
    psm: int = 3  # 3 = fully automatic page segmentation. Try 4 or 6 on tough pages.
    deskew: bool = True
    denoise: bool = True
    binarize: bool = True
    min_word_confidence: float = 0.0  # Keep everything; flag, don't drop.
    timeout_seconds: float = 60.0


@dataclass(slots=True)
class OcrLine:
    """Words that Tesseract put on one line."""

    words: list[Word]
    block_num: int
    par_num: int
    line_num: int


@dataclass(slots=True)
class OcrPageResult:
    """Everything OCR produced for one page, already in PDF points."""

    lines: list[OcrLine] = field(default_factory=list)
    mean_confidence: float | None = None  # Mean over words with real text.
    deskew_angle_degrees: float = 0.0
    seconds: float = 0.0


def tesseract_version() -> str | None:
    """Return the installed Tesseract version, or None when the binary is missing.

    Used in ``DocumentMetadata`` and in a test that is skipped when Tesseract is absent.
    """
    try:
        return str(pytesseract.get_tesseract_version())
    except (pytesseract.TesseractNotFoundError, OSError):
        return None


# --------------------------------------------------------------------------- preprocessing


def _otsu_text_mask(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Binarise with Otsu and invert, so text pixels are 255 and paper is 0."""
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return np.asarray(mask, dtype=np.uint8)


def _projection_score(mask: npt.NDArray[np.uint8], angle: float) -> float:
    """How sharply text rows stand out after rotating ``mask`` by ``angle`` degrees.

    When the lines are level, each text row is dense and each gap between rows is empty,
    so the row sums jump up and down. Summing the squared jumps rewards that.
    """
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    rows = rotated.sum(axis=1, dtype=np.float64)
    return float(np.sum(np.diff(rows) ** 2))


def estimate_skew_angle(gray: npt.NDArray[np.uint8]) -> float:
    """Return the angle (degrees) that levels the text lines, within +/- MAX_DESKEW_DEGREES.

    Projection-profile search: a coarse sweep in 0.5 degree steps, then a fine sweep in
    0.05 degree steps around the best coarse angle. Returns 0.0 for a blank page.
    """
    h, w = gray.shape
    scale = min(1.0, _DESKEW_WORK_SIDE_PX / max(h, w))
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        gray = np.asarray(cv2.resize(gray, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
    mask = _otsu_text_mask(gray)
    if not mask.any():
        return 0.0

    def best(angles: npt.NDArray[np.float64]) -> float:
        scores = [_projection_score(mask, float(a)) for a in angles]
        return float(angles[int(np.argmax(scores))])

    coarse = best(np.arange(-MAX_DESKEW_DEGREES, MAX_DESKEW_DEGREES + 1e-9, 0.5))
    fine = best(np.arange(coarse - 0.5, coarse + 0.5 + 1e-9, 0.05))
    return max(-MAX_DESKEW_DEGREES, min(MAX_DESKEW_DEGREES, fine))


def preprocess(image: Image.Image, config: OcrConfig) -> tuple[Image.Image, float]:
    """Clean a rendered page before OCR. Return the cleaned image and the deskew angle.

    Steps (each one switchable in ``config``):
        * Convert to grayscale.
        * Deskew: estimate the text angle (projection profile or Hough lines on the
          binarised image) and rotate back; only correct angles under ~5 degrees.
        * Denoise: a small median filter removes salt-and-pepper speckle.
        * Binarise: Otsu for even lighting; adaptive thresholding for uneven lighting.
    Measure each step's effect on CER with your light/medium/heavy scans; keep a step
    only if it helps. That measurement is a strong interview story.

    The output always has the same size as the input (rotation does not expand the
    canvas), so ``pixels_to_points`` can rotate boxes back about the same centre.
    """
    gray_image = image.convert("L")
    angle = 0.0
    if config.deskew:
        angle = estimate_skew_angle(np.asarray(gray_image, dtype=np.uint8))
        if abs(angle) >= MIN_DESKEW_DEGREES:
            # Corners that rotate in are filled with paper white, not black.
            gray_image = gray_image.rotate(
                angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255
            )
        else:
            angle = 0.0

    pixels = np.asarray(gray_image, dtype=np.uint8)
    if config.denoise:
        pixels = np.asarray(cv2.medianBlur(pixels, 3), dtype=np.uint8)
    if config.binarize:
        _, binary = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        pixels = np.asarray(binary, dtype=np.uint8)
    return Image.fromarray(pixels, mode="L"), angle


# --------------------------------------------------------------------------- tesseract


def run_tesseract(image: Image.Image, config: OcrConfig) -> list[OcrLine]:
    """Run ``pytesseract.image_to_data`` and group its rows into lines.

    Notes:
        * Ask for ``Output.DICT``. Rows with ``conf == -1`` are layout rows, not words.
        * Tesseract confidence is 0-100; divide by 100 for ``Word.confidence``.
        * Boxes here are still in PIXELS of the preprocessed image.
        * Raise ``OcrUnavailableError`` if the binary is missing; respect the timeout.

    Raises:
        OcrUnavailableError: the binary is missing or fails (e.g. unknown language).
        LimitExceededError: Tesseract ran longer than ``config.timeout_seconds``.
    """
    try:
        data = pytesseract.image_to_data(
            image,
            lang=config.language,
            config=f"--oem {config.oem} --psm {config.psm}",
            output_type=pytesseract.Output.DICT,
            # pytesseract takes whole seconds; round up so a 0.5 s limit is not "no limit".
            timeout=max(1, math.ceil(config.timeout_seconds)),
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise OcrUnavailableError("Tesseract binary not found; install tesseract-ocr") from exc
    except pytesseract.TesseractError as exc:
        raise OcrUnavailableError(f"Tesseract failed: {exc}") from exc
    except RuntimeError as exc:  # pytesseract signals a timeout with a bare RuntimeError.
        raise LimitExceededError(
            f"OCR took longer than {config.timeout_seconds:.0f}s on one page"
        ) from exc

    lines: dict[tuple[int, int, int], OcrLine] = {}  # dicts keep Tesseract's order.
    for i, raw_text in enumerate(data["text"]):
        text = str(raw_text).strip()
        conf = float(data["conf"][i])
        if conf < 0 or not text:  # Layout row, or a "word" that is only whitespace.
            continue
        confidence = min(1.0, conf / 100.0)
        if confidence < config.min_word_confidence:
            continue
        left, top = float(data["left"][i]), float(data["top"][i])
        bbox = BBox(
            x0=left,
            y0=top,
            x1=left + float(data["width"][i]),
            y1=top + float(data["height"][i]),
        )
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        line = lines.get(key)
        if line is None:
            line = lines[key] = OcrLine(words=[], block_num=key[0], par_num=key[1], line_num=key[2])
        line.words.append(Word(text=text, bbox=bbox, confidence=confidence))
    return list(lines.values())


# --------------------------------------------------------------------------- coordinates


def pixels_to_points(
    bbox_px: BBox,
    *,
    dpi: int,
    deskew_angle_degrees: float = 0.0,
    image_size: tuple[int, int] | None = None,
) -> BBox:
    """Convert a pixel box to PDF points (``x * 72 / dpi``).

    If the image was deskewed, rotate the box corners back by ``-deskew_angle_degrees``
    around the image centre first, then take the bounding box. Without this step,
    citation highlights on skewed scans drift off the text.

    ``image_size`` is the ``(width, height)`` in pixels of the deskewed image; it fixes
    the centre of rotation and is required whenever the angle is not zero.
    """
    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}")
    corners = [
        (bbox_px.x0, bbox_px.y0),
        (bbox_px.x1, bbox_px.y0),
        (bbox_px.x0, bbox_px.y1),
        (bbox_px.x1, bbox_px.y1),
    ]
    if deskew_angle_degrees:
        if image_size is None:
            raise ValueError("image_size is required to undo a deskew rotation")
        cx, cy = image_size[0] / 2, image_size[1] / 2
        theta = math.radians(deskew_angle_degrees)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # The deskew turned the page counter-clockwise on screen (y points down):
        #   x' = dx*cos + dy*sin,  y' = -dx*sin + dy*cos.
        # Its inverse puts a point of the deskewed image back on the original scan.
        unrotated = []
        for x, y in corners:
            dx, dy = x - cx, y - cy
            unrotated.append((cx + dx * cos_t - dy * sin_t, cy + dx * sin_t + dy * cos_t))
        corners = unrotated

    scale = 72.0 / dpi
    xs = [x * scale for x, _ in corners]
    ys = [y * scale for _, y in corners]
    return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))


# --------------------------------------------------------------------------- one page


def ocr_page(image: Image.Image, config: OcrConfig | None = None) -> OcrPageResult:
    """Full OCR for one rendered page: preprocess, Tesseract, convert to points.

    Must be a pure function of the image and config (no globals), so pages can run in a
    process pool in parallel.

    ``image`` must be rendered at ``config.dpi``: that DPI is what turns pixels into points.
    """
    config = config or OcrConfig()
    start = time.perf_counter()

    cleaned, angle = preprocess(image, config)
    pixel_lines = run_tesseract(cleaned, config)

    lines: list[OcrLine] = []
    confidences: list[float] = []
    for line in pixel_lines:
        words = []
        for word in line.words:
            bbox = pixels_to_points(
                word.bbox, dpi=config.dpi, deskew_angle_degrees=angle, image_size=cleaned.size
            )
            words.append(word.model_copy(update={"bbox": bbox}))
            if word.confidence is not None:
                confidences.append(word.confidence)
        lines.append(
            OcrLine(
                words=words,
                block_num=line.block_num,
                par_num=line.par_num,
                line_num=line.line_num,
            )
        )

    return OcrPageResult(
        lines=lines,
        mean_confidence=sum(confidences) / len(confidences) if confidences else None,
        deskew_angle_degrees=angle,
        seconds=time.perf_counter() - start,
    )
