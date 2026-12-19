"""Decide, page by page, whether to trust the text layer or run OCR.

Decide per PAGE, never per document: a contract can be born-digital except for a scanned
signature page or an attached exhibit, and a scanned PDF can carry an old, bad OCR text
layer on some pages only.

A page needs OCR when any of these hold:
    1. Almost no text, but an image covers most of the page (a plain scan).
    2. There is text, but it is garbage: fonts without a ToUnicode map produce
       replacement characters (U+FFFD), "(cid:12)" runs or private-use code points.
    3. The text is an invisible layer laid over a scan (OCR'd by the scanner) and its
       quality is poor. You only know "poor" by comparing a sample against fresh OCR.
A page is HYBRID when it has a good text layer AND large images that may hold text
(a pasted table screenshot, a stamped signature block).
"""

from __future__ import annotations

from dataclasses import dataclass

from lexguard.ingestion.backend import PageInfo, RawImage, RawSpan
from lexguard.ingestion.schema import ExtractionMethod


@dataclass(frozen=True, slots=True)
class PageSignals:
    """Cheap measurements of a page, computed without OCR."""

    page_number: int
    char_count: int  # Non-whitespace characters in the text layer.
    printable_ratio: float  # Share of chars that are normal letters, digits, punctuation.
    garbage_ratio: float  # Share of U+FFFD, private-use and "(cid:" junk.
    image_coverage: float  # Share of the page area covered by images, 0-1 (clip overlaps).
    largest_image_coverage: float  # The single biggest image's share of the page.
    hidden_text_ratio: float  # Share of chars that are invisible (render mode 3, white).
    words_per_1000_sq_pt: float  # Text density; a normal contract page is far above 0.


@dataclass(frozen=True, slots=True)
class DetectionThresholds:
    """Tunable cut-offs. Start with these, then tune them on your Day 1 scans.

    Record the values you settle on, and why, in the journal: interviewers like to
    hear how a threshold was chosen, not just what it is.
    """

    min_chars_for_native: int = 50
    max_garbage_ratio: float = 0.05
    scan_image_coverage: float = 0.80
    hybrid_image_coverage: float = 0.15
    max_hidden_text_ratio: float = 0.50


def compute_page_signals(
    info: PageInfo, spans: list[RawSpan], images: list[RawImage]
) -> PageSignals:
    """Measure a page from its spans and images.

    Notes:
        * Clip image boxes to the page before measuring; some PDFs place images off-page.
        * Merge overlapping image boxes (or rasterise a coarse occupancy grid) so two
          stacked images do not count as 200% coverage.
        * A span is "hidden" when its colour is white (0xFFFFFF) on a page without a dark
          background, or when the backend reports render mode 3 (invisible text).
    """
    raise NotImplementedError


def garbage_ratio(text: str) -> float:
    """Return the share of characters in ``text`` that signal a broken text layer.

    Count U+FFFD, characters in the Unicode private-use areas, control characters other
    than whitespace, and every character of literal "(cid:NNN)" sequences. Return 0.0 for
    empty text.
    """
    raise NotImplementedError


def classify_page(
    signals: PageSignals, thresholds: DetectionThresholds | None = None
) -> tuple[ExtractionMethod, list[str]]:
    """Choose NATIVE, OCR or HYBRID for a page and explain why.

    Returns:
        The method, plus human-readable reasons (stored in ``Page.warnings``), for example
        ``["char_count=3 < 50", "image_coverage=0.97"]``. Every decision must be
        explainable: when a lawyer asks why a page was misread, the reasons answer it.

    Rules, in order:
        1. Garbage ratio above the limit -> OCR.
        2. Too few characters and a dominant image -> OCR.
        3. Mostly hidden text over a dominant image (an OCR'd scan) -> OCR. Day 2 keeps it
           simple and re-OCRs; comparing old and new OCR quality is a stretch goal.
        4. Good text and large images -> HYBRID.
        5. Otherwise -> NATIVE.
    """
    raise NotImplementedError
