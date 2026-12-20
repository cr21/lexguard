"""Tests for per-page native/OCR detection."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pymupdf
import pytest

from lexguard.ingestion.backend import PageInfo, PyMuPDFBackend, RawImage, RawSpan
from lexguard.ingestion.detection import (
    DetectionThresholds,
    PageSignals,
    classify_page,
    compute_page_signals,
    garbage_ratio,
)
from lexguard.ingestion.schema import ExtractionMethod

NATIVE = ExtractionMethod.NATIVE
OCR = ExtractionMethod.OCR
HYBRID = ExtractionMethod.HYBRID

LETTER = PageInfo(page_number=1, width=612.0, height=792.0, rotation=0)
FULL_PAGE = RawImage(x0=0.0, y0=0.0, x1=612.0, y1=792.0)


# --------------------------------------------------------------------------- helpers


def _span(text: str, *, color: int = 0, invisible: bool = False) -> RawSpan:
    """A span whose geometry does not matter to detection."""
    return RawSpan(
        text=text,
        x0=72.0,
        y0=72.0,
        x1=300.0,
        y1=84.0,
        font_name="Helvetica",
        font_size=11.0,
        is_bold=False,
        color=color,
        block_index=0,
        line_index=0,
        is_invisible=invisible,
    )


def _signals(**overrides: float) -> PageSignals:
    """Signals of a healthy born-digital page, with selected fields overridden."""
    base = PageSignals(
        page_number=1,
        char_count=1500,
        printable_ratio=1.0,
        garbage_ratio=0.0,
        image_coverage=0.0,
        largest_image_coverage=0.0,
        hidden_text_ratio=0.0,
        words_per_1000_sq_pt=0.6,
    )
    return dataclasses.replace(base, **overrides)  # type: ignore[arg-type]


def _classify_pdf(data: bytes) -> list[tuple[ExtractionMethod, list[str]]]:
    """Run backend -> signals -> classification on every page of a PDF."""
    with PyMuPDFBackend(data) as backend:
        return [
            classify_page(
                compute_page_signals(backend.page_info(n), backend.spans(n), backend.images(n))
            )
            for n in range(1, backend.page_count + 1)
        ]


def _signals_of(path: Path, page_number: int = 1) -> PageSignals:
    with PyMuPDFBackend.from_path(path) as backend:
        return compute_page_signals(
            backend.page_info(page_number),
            backend.spans(page_number),
            backend.images(page_number),
        )


# --------------------------------------------------------------------------- garbage_ratio


def test_garbage_ratio_of_clean_text_is_zero() -> None:
    """Normal contract text scores 0.0, including symbols and typographic punctuation."""
    text = (
        "Section 4.2: Buyer shall pay $1,000,000 (the \u201cPrice\u201d) \u00a7 12 \u2013 Delaware."
    )
    assert garbage_ratio(text) == 0.0


@pytest.mark.parametrize("text", ["", "   ", "\n\t \n"])
def test_garbage_ratio_of_empty_or_blank_text_is_zero(text: str) -> None:
    assert garbage_ratio(text) == 0.0


def test_garbage_ratio_counts_cid_runs_and_private_use() -> None:
    """'(cid:12)(cid:7)' and U+E000 characters push the ratio above the threshold."""
    limit = DetectionThresholds().max_garbage_ratio
    assert garbage_ratio("(cid:12)(cid:7)") == pytest.approx(1.0)
    assert garbage_ratio("\ue000\ue001\ue002") == pytest.approx(1.0)
    assert garbage_ratio("Agreement (cid:3)(cid:4)") > limit


def test_garbage_ratio_counts_every_character_of_a_cid_run() -> None:
    """'(cid:1)' is 7 junk characters; 'abcd' is 4 clean ones: 7 / 11."""
    assert garbage_ratio("abcd(cid:1)") == pytest.approx(7 / 11)


def test_garbage_ratio_counts_replacement_and_supplementary_private_use() -> None:
    """U+FFFD and plane-15 private use (U+F0000) are junk too: 2 of 4 characters."""
    assert garbage_ratio("ab\ufffd\U000f0000") == pytest.approx(0.5)


def test_garbage_ratio_counts_control_characters_but_not_whitespace() -> None:
    """NUL and BEL are junk; newlines and tabs are layout, not junk."""
    assert garbage_ratio("ab\x00\x07") == pytest.approx(0.5)
    assert garbage_ratio("ab\n\tcd") == 0.0


def test_garbage_ratio_ignores_whitespace_in_the_denominator() -> None:
    """Padding a broken page with spaces must not make it look healthy."""
    assert garbage_ratio("\ue000 \ue000    \ue000") == pytest.approx(1.0)


def test_garbage_ratio_does_not_flag_the_word_cid_alone() -> None:
    """Only the full '(cid:NNN)' form is junk, not prose that mentions 'cid'."""
    assert garbage_ratio("acid test (cid) incidental") == 0.0


# --------------------------------------------------------------------------- signals


def test_signals_of_an_empty_page_are_all_zero() -> None:
    signals = compute_page_signals(LETTER, [], [])
    assert signals.page_number == 1
    assert signals.char_count == 0
    assert signals.garbage_ratio == 0.0
    assert signals.image_coverage == 0.0
    assert signals.largest_image_coverage == 0.0
    assert signals.hidden_text_ratio == 0.0
    assert signals.words_per_1000_sq_pt == 0.0


def test_signals_of_a_zero_area_page_do_not_divide_by_zero() -> None:
    degenerate = PageInfo(page_number=3, width=0.0, height=0.0, rotation=0)
    signals = compute_page_signals(degenerate, [_span("text")], [FULL_PAGE])
    assert signals.page_number == 3
    assert signals.image_coverage == 0.0


def test_char_count_ignores_whitespace() -> None:
    signals = compute_page_signals(LETTER, [_span("ab c"), _span("  d\n")], [])
    assert signals.char_count == 4


def test_printable_ratio_accepts_symbols_and_rejects_private_use() -> None:
    assert (
        compute_page_signals(LETTER, [_span("$1,000 \u00a7 2 \u00a9")], []).printable_ratio == 1.0
    )
    assert compute_page_signals(LETTER, [_span("ab\ue000\ue001")], []).printable_ratio == 0.5


def test_hidden_text_ratio_counts_invisible_and_white_spans_by_characters() -> None:
    spans = [
        _span("visible"),  # 7 visible
        _span("ghost", invisible=True),  # 5 hidden (render mode 3)
        _span("white text", color=0xFFFFFF),  # 9 hidden (white)
    ]
    signals = compute_page_signals(LETTER, spans, [])
    assert signals.hidden_text_ratio == pytest.approx(14 / 21)


def test_words_per_1000_sq_pt() -> None:
    """100 words on a 1000 x 1000 pt page = 100 words / 1000 units of 1000 sq pt."""
    square = PageInfo(page_number=1, width=1000.0, height=1000.0, rotation=0)
    signals = compute_page_signals(square, [_span("word " * 60), _span("word " * 40)], [])
    assert signals.words_per_1000_sq_pt == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("images", "coverage", "largest"),
    [
        pytest.param([FULL_PAGE], 1.0, 1.0, id="full-page"),
        pytest.param([FULL_PAGE, FULL_PAGE], 1.0, 1.0, id="stacked-duplicates-count-once"),
        pytest.param(
            [RawImage(0, 0, 306, 396), RawImage(306, 396, 612, 792)], 0.5, 0.25, id="disjoint"
        ),
        pytest.param(
            [RawImage(0, 0, 408, 792), RawImage(204, 0, 612, 792)], 1.0, 2 / 3, id="overlapping"
        ),
        pytest.param(
            [RawImage(0, 0, 306, 792), RawImage(153, 198, 459, 594)],
            0.5 + 0.25 * 0.5,
            0.5,
            id="partly-overlapping",
        ),
        pytest.param([RawImage(306, 0, 5000, 792)], 0.5, 0.5, id="clipped-to-page"),
        pytest.param([RawImage(-900, -900, -100, -100)], 0.0, 0.0, id="entirely-off-page"),
        pytest.param([RawImage(100, 100, 100, 500)], 0.0, 0.0, id="zero-width"),
    ],
)
def test_image_coverage_clips_and_merges(
    images: list[RawImage], coverage: float, largest: float
) -> None:
    signals = compute_page_signals(LETTER, [], images)
    assert signals.image_coverage == pytest.approx(coverage)
    assert signals.largest_image_coverage == pytest.approx(largest)


def test_image_coverage_is_bounded_by_one_with_many_overlaps() -> None:
    images = [RawImage(i, i, 612 - i, 792 - i) for i in range(0, 300, 7)] + [FULL_PAGE]
    assert compute_page_signals(LETTER, [], images).image_coverage == pytest.approx(1.0)


# --------------------------------------------------------------------------- classify_page


def test_healthy_text_page_is_native_without_reasons() -> None:
    assert classify_page(_signals()) == (NATIVE, [])


def test_none_thresholds_mean_the_defaults() -> None:
    signals = _signals(char_count=10, image_coverage=0.9, largest_image_coverage=0.9)
    assert classify_page(signals) == classify_page(signals, DetectionThresholds())


def test_rule_1_garbage_wins_over_everything_else() -> None:
    signals = _signals(garbage_ratio=0.4, largest_image_coverage=0.5, image_coverage=0.5)
    method, reasons = classify_page(signals)
    assert method == OCR
    assert any(r.startswith("garbage_ratio=") for r in reasons)


def test_rule_1_is_strictly_above_the_limit() -> None:
    limit = DetectionThresholds().max_garbage_ratio
    assert classify_page(_signals(garbage_ratio=limit))[0] == NATIVE


def test_rule_2_few_chars_over_a_dominant_image_is_ocr() -> None:
    method, reasons = classify_page(
        _signals(char_count=3, image_coverage=0.97, largest_image_coverage=0.97)
    )
    assert method == OCR
    assert any(r.startswith("char_count=") for r in reasons)
    assert any(r.startswith("image_coverage=") for r in reasons)


def test_rule_2_needs_a_dominant_image() -> None:
    """A nearly empty page with no scan behind it (a blank separator) stays NATIVE."""
    assert classify_page(_signals(char_count=0))[0] == NATIVE


def test_rule_2_char_limit_is_strict() -> None:
    limit = DetectionThresholds().min_chars_for_native
    signals = _signals(char_count=limit, image_coverage=0.97, largest_image_coverage=0.97)
    assert classify_page(signals)[0] != OCR


def test_rule_3_hidden_text_over_a_scan_is_ocr() -> None:
    """A scanner's invisible OCR layer: plenty of chars, all hidden, over a full-page image."""
    method, reasons = classify_page(
        _signals(hidden_text_ratio=1.0, image_coverage=1.0, largest_image_coverage=1.0)
    )
    assert method == OCR
    assert any(r.startswith("hidden_text_ratio=") for r in reasons)


def test_rule_3_hidden_text_without_a_scan_is_not_ocr() -> None:
    """White template text on a born-digital page is not a reason to OCR it."""
    assert classify_page(_signals(hidden_text_ratio=0.9))[0] == NATIVE


def test_rule_4_good_text_with_a_large_image_is_hybrid() -> None:
    method, reasons = classify_page(_signals(image_coverage=0.3, largest_image_coverage=0.3))
    assert method == HYBRID
    assert any(r.startswith("largest_image_coverage=") for r in reasons)


def test_rule_4_many_small_icons_do_not_make_a_page_hybrid() -> None:
    """Twenty logos add up to 20% coverage, but no single image is large."""
    assert classify_page(_signals(image_coverage=0.2, largest_image_coverage=0.01))[0] == NATIVE


def test_custom_thresholds_are_respected() -> None:
    strict = DetectionThresholds(max_garbage_ratio=0.001, hybrid_image_coverage=0.05)
    assert classify_page(_signals(garbage_ratio=0.01), strict)[0] == OCR
    assert classify_page(_signals(largest_image_coverage=0.1), strict)[0] == HYBRID
    assert classify_page(_signals(garbage_ratio=0.01))[0] == NATIVE


_REASON_RE = re.compile(r"^[a-z_]+=-?\d+(\.\d{1,2})?( [<>]=? -?\d+(\.\d+)?)?$")


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"garbage_ratio": 0.987654}, id="rule-1"),
        pytest.param(
            {"char_count": 3, "image_coverage": 0.976543, "largest_image_coverage": 0.976543},
            id="rule-2",
        ),
        pytest.param(
            {
                "hidden_text_ratio": 0.876543,
                "image_coverage": 0.987654,
                "largest_image_coverage": 1.0,
            },
            id="rule-3",
        ),
        pytest.param({"largest_image_coverage": 0.234567, "image_coverage": 0.3}, id="rule-4"),
    ],
)
def test_reasons_are_readable_name_value_pairs(overrides: dict[str, float]) -> None:
    """Reasons read like 'char_count=3 < 50' or 'image_coverage=0.97'.

    Catches a forgotten f-string prefix ('{signals...}' in the text), unrounded floats
    ('0.9876543210') and comparison operators that contradict the rule.
    """
    _, reasons = classify_page(_signals(**overrides))
    assert reasons, "every non-NATIVE decision must explain itself"
    for reason in reasons:
        assert _REASON_RE.match(reason), f"unreadable reason: {reason!r}"


def test_rule_4_reason_states_the_comparison_that_fired() -> None:
    _, reasons = classify_page(_signals(largest_image_coverage=0.3, image_coverage=0.3))
    assert all("<" not in r for r in reasons), reasons


# --------------------------------------------------------------------------- fixture PDFs


def test_native_page_is_classified_native(native_pdf: Path) -> None:
    """Signals from native_pdf page 1 -> NATIVE, with no OCR reasons."""
    signals = _signals_of(native_pdf)
    assert signals.char_count > 200
    assert signals.garbage_ratio == 0.0
    assert signals.image_coverage == 0.0
    assert signals.words_per_1000_sq_pt > 0.05
    assert classify_page(signals) == (NATIVE, [])


def test_every_native_and_two_column_page_is_native(native_pdf: Path, two_column_pdf: Path) -> None:
    for path in (native_pdf, two_column_pdf):
        methods = [m for m, _ in _classify_pdf(path.read_bytes())]
        assert methods, path
        assert all(m == NATIVE for m in methods), (path.name, methods)


def test_scanned_page_is_classified_ocr(scanned_pdf: Path) -> None:
    """Signals from scanned_pdf page 1 -> OCR; reasons mention char_count and image_coverage."""
    signals = _signals_of(scanned_pdf)
    assert signals.char_count == 0
    assert signals.image_coverage == pytest.approx(1.0, abs=0.01)
    method, reasons = classify_page(signals)
    assert method == OCR
    assert any("char_count" in r for r in reasons)
    assert any("image_coverage" in r for r in reasons)


def test_garbled_text_layer_is_classified_ocr(garbled_pdf: Path) -> None:
    """garbled_pdf has plenty of characters but they are junk -> OCR."""
    signals = _signals_of(garbled_pdf)
    assert signals.char_count > 200
    assert signals.garbage_ratio > 0.9
    assert signals.printable_ratio < 0.1
    method, reasons = classify_page(signals)
    assert method == OCR
    assert any("garbage_ratio" in r for r in reasons)


def test_mixed_pdf_is_decided_per_page(mixed_pdf: Path) -> None:
    """mixed_pdf -> [NATIVE, NATIVE, OCR]."""
    assert [m for m, _ in _classify_pdf(mixed_pdf.read_bytes())] == [NATIVE, NATIVE, OCR]


def test_scan_with_an_invisible_ocr_layer_is_classified_ocr(scanned_pdf: Path) -> None:
    """End to end through the backend: render mode 3 text over a scan -> rule 3."""
    doc = pymupdf.open(scanned_pdf)
    page = doc[0]
    for i in range(30):
        page.insert_text(
            (72, 72 + i * 20), "This Agreement is made between the parties.", render_mode=3
        )
    data = doc.tobytes()
    doc.close()

    method, reasons = _classify_pdf(data)[0]
    assert method == OCR
    assert any(r.startswith("hidden_text_ratio=") for r in reasons)


def test_native_page_with_a_pasted_screenshot_is_hybrid(native_pdf: Path) -> None:
    """End to end: good text plus an image over ~20% of the page -> HYBRID."""
    doc = pymupdf.open(native_pdf)
    page = doc[0]
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pixmap.clear_with(200)
    page.insert_image(pymupdf.Rect(72, 450, 540, 650), pixmap=pixmap)
    data = doc.tobytes()
    doc.close()

    method, _ = _classify_pdf(data)[0]
    assert method == HYBRID
