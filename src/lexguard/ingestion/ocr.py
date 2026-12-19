"""OCR for scanned pages: render, clean up the image, run Tesseract, map back to points.

Pipeline for one page:
    render at ``dpi`` -> preprocess (grayscale, deskew, denoise, binarise)
    -> Tesseract ``image_to_data`` (words, boxes, confidences, block/par/line numbers)
    -> words grouped into lines and blocks using Tesseract's own numbering
    -> boxes converted from pixels to points (``72 / dpi``), undoing any deskew rotation.

Install Tesseract as a system package (macOS: ``brew install tesseract``; Ubuntu/CI:
``apt-get install tesseract-ocr``). ``pytesseract`` only calls the binary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from lexguard.ingestion.schema import BBox, Word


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
    raise NotImplementedError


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
    """
    raise NotImplementedError


def run_tesseract(image: Image.Image, config: OcrConfig) -> list[OcrLine]:
    """Run ``pytesseract.image_to_data`` and group its rows into lines.

    Notes:
        * Ask for ``Output.DICT``. Rows with ``conf == -1`` are layout rows, not words.
        * Tesseract confidence is 0-100; divide by 100 for ``Word.confidence``.
        * Boxes here are still in PIXELS of the preprocessed image.
        * Raise ``OcrUnavailableError`` if the binary is missing; respect the timeout.
    """
    raise NotImplementedError


def pixels_to_points(bbox_px: BBox, *, dpi: int, deskew_angle_degrees: float = 0.0) -> BBox:
    """Convert a pixel box to PDF points (``x * 72 / dpi``).

    If the image was deskewed, rotate the box corners back by ``-deskew_angle_degrees``
    around the image centre first, then take the bounding box. Without this step,
    citation highlights on skewed scans drift off the text.
    """
    raise NotImplementedError


def ocr_page(image: Image.Image, config: OcrConfig | None = None) -> OcrPageResult:
    """Full OCR for one rendered page: preprocess, Tesseract, convert to points.

    Must be a pure function of the image and config (no globals), so pages can run in a
    process pool in parallel.
    """
    raise NotImplementedError
