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

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from lexguard.ingestion.backend import PageInfo, RawImage, RawSpan
from lexguard.ingestion.schema import ExtractionMethod

_CID_RE = re.compile(r"\(cid:\d+\)")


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


def clip_image_to_page(img: RawImage, info: PageInfo) -> RawImage | None:
    """
    Clip an image's bounding box to the page boundaries.
    Returns None if the image lies completely outside the page or has zero area.

    """

    x0 = max(0.0, min(img.x0, info.width))
    y0 = max(0.0, min(img.y0, info.height))
    x1 = max(0.0, min(img.x1, info.width))
    y1 = max(0.0, min(img.y1, info.height))

    if x1 <= x0 or y1 <= y0:
        return None

    return RawImage(x0=x0, y0=y0, x1=x1, y1=y1)


def _union_area(boxes: list[RawImage]) -> float:
    """Return the exact area covered by ``boxes``, counting overlaps once.

    Sweep across x: every box edge splits the page into vertical slabs. Inside one slab
    the set of boxes crossing it is constant, so the covered height there is the length
    of the union of their y-intervals, and the slab contributes ``width * covered height``.
    O(n^2 log n) for n boxes, which is nothing for the handful of images on a page.
    """
    xs = sorted({x for box in boxes for x in (box.x0, box.x1)})
    total = 0.0
    for left, right in pairwise(xs):
        # Boxes spanning this whole slab (a box either spans it or misses it entirely,
        # because no box edge lies strictly inside a slab).
        intervals = sorted((b.y0, b.y1) for b in boxes if b.x0 <= left and b.x1 >= right)
        covered = 0.0
        run_start, run_end = None, None
        for y0, y1 in intervals:
            if run_end is None or y0 > run_end:  # A gap: close the current run.
                if run_start is not None and run_end is not None:
                    covered += run_end - run_start
                run_start, run_end = y0, y1
            else:  # Overlaps or touches the current run: extend it.
                run_end = max(run_end, y1)
        if run_start is not None and run_end is not None:
            covered += run_end - run_start
        total += (right - left) * covered
    return total


def get_printable_ratio(spans: Iterable[RawSpan]) -> float:
    """Return the fraction (0.0 to 1.0) of non-whitespace characters that are
    letters, digits, or punctuation. Returns 0.0 if there are no non-whitespace chars.
    """
    total = 0
    normal = 0
    for span in spans:
        for ch in span.text:
            if ch.isspace():
                continue
            total += 1
            # Unicode general categories starting with:
            # 'L' = Letter, 'N' = Number/Digit, 'P' = Punctuation, 'S'= Symbol
            if unicodedata.category(ch)[0] in {"L", "N", "P", "S"}:
                normal += 1
    return normal / total if total > 0 else 0.0


def hidden_text_ratio(spans: Iterable[RawSpan]) -> float:
    """Return the fraction (0.0 to 1.0) of non-whitespace characters that are
    invisible (render mode 3) or pure white (0xFFFFFF).
    """
    total_chars = 0
    hidden_chars = 0
    for span in spans:
        span_chars = sum(1 for ch in span.text if not ch.isspace())
        if span_chars == 0:
            continue
        total_chars += span_chars
        if span.is_invisible or span.color == 0xFFFFFF:
            hidden_chars += span_chars
    return hidden_chars / total_chars if total_chars > 0 else 0.0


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
    page_area = info.width * info.height
    largest_image_coverage = 0.0
    if page_area == 0:
        return PageSignals(
            page_number=info.page_number,
            char_count=0,
            printable_ratio=0.0,
            garbage_ratio=0.0,
            image_coverage=0.0,
            largest_image_coverage=0.0,
            hidden_text_ratio=0.0,
            words_per_1000_sq_pt=0.0,
        )
    clipped_boxes: list[RawImage] = []
    clipped_areas = []
    for _img in images:
        clipped = clip_image_to_page(_img, info)
        if clipped:
            clipped_boxes.append(clipped)
            clipped_area = max(0.0, clipped.x1 - clipped.x0) * max(0.0, clipped.y1 - clipped.y0)
            clipped_areas.append(clipped_area / page_area)
    if clipped_areas:
        largest_image_coverage = max(clipped_areas, default=0.0)
    # Union of the clipped boxes, so stacked or repeated images are not counted twice.
    # min() guards against float rounding nudging a full-page union just above 1.0.
    image_coverage = min(1.0, _union_area(clipped_boxes) / page_area)

    page_number = info.page_number
    # Non-whitespace characters in the text layer.
    char_count = sum(1 for span in spans for ch in span.text if not ch.isspace())
    # Share of chars that are normal letters, digits, punctuation.
    printable_ratio = get_printable_ratio(spans)
    # Share of U+FFFD, private-use and "(cid:" junk.
    total_text = " ".join([span.text for span in spans])
    garbage = garbage_ratio(total_text)
    # Share of chars that are invisible (render mode 3, white).
    hidden_ratio = hidden_text_ratio(spans)
    words = len(total_text.split())
    words_per_1000_sq_pt = words / (page_area / 1000) if page_area > 0 else 0.0

    return PageSignals(
        page_number=page_number,
        char_count=char_count,
        printable_ratio=printable_ratio,
        garbage_ratio=garbage,
        image_coverage=image_coverage,
        largest_image_coverage=largest_image_coverage,
        hidden_text_ratio=hidden_ratio,
        words_per_1000_sq_pt=words_per_1000_sq_pt,
    )


def garbage_ratio(text: str) -> float:
    """Return the share of characters in ``text`` that signal a broken text layer.

    Count U+FFFD, characters in the Unicode private-use areas, control characters other
    than whitespace, and every character of literal "(cid:NNN)" sequences. Return 0.0 for
    empty text.
    """
    if not text:
        return 0.0
    non_ws_count = sum(1 for ch in text if not ch.isspace())
    if non_ws_count == 0:
        return 0.0
    cid_char_count = sum(len(match) for match in _CID_RE.findall(text))

    # Strip "(cid:NNN)" sequences before scanning individual characters to prevent double-counting
    remaining_text = _CID_RE.sub("", text)

    # 2. Count U+FFFD, Private-Use Area ('Co'), and non-whitespace Control ('Cc') characters
    bad_char_count = sum(
        1
        for ch in remaining_text
        if ch == "\ufffd"
        or unicodedata.category(ch) == "Co"
        or (unicodedata.category(ch) == "Cc" and not ch.isspace())
    )

    return (cid_char_count + bad_char_count) / non_ws_count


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
    t = thresholds if thresholds else DetectionThresholds()

    if signals.garbage_ratio > t.max_garbage_ratio:
        return ExtractionMethod.OCR, [
            f"garbage_ratio={signals.garbage_ratio:.2f} > {t.max_garbage_ratio}"
        ]
    if (
        signals.char_count < t.min_chars_for_native
        and signals.image_coverage >= t.scan_image_coverage
    ):
        return ExtractionMethod.OCR, [
            f"char_count={signals.char_count} < {t.min_chars_for_native}",
            f"image_coverage={signals.image_coverage:.2f}",
        ]
    if (
        signals.hidden_text_ratio >= t.max_hidden_text_ratio
        and signals.image_coverage >= t.scan_image_coverage
    ):
        return ExtractionMethod.OCR, [
            f"hidden_text_ratio={signals.hidden_text_ratio:.2f} >= {t.max_hidden_text_ratio}",
            f"image_coverage={signals.image_coverage:.2f}",
        ]
    if signals.largest_image_coverage >= t.hybrid_image_coverage:
        return ExtractionMethod.HYBRID, [
            f"largest_image_coverage={signals.largest_image_coverage:.2f} "
            f">= {t.hybrid_image_coverage}"
        ]
    return ExtractionMethod.NATIVE, []
