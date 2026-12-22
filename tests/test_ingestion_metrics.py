"""Tests for CER, WER and reading-order agreement."""

from __future__ import annotations

import random

import pytest
from rapidfuzz.distance import Levenshtein

from lexguard.ingestion.metrics import (
    TextQuality,
    character_error_rate,
    edit_distance,
    normalize_for_eval,
    reading_order_agreement,
    text_quality,
    word_error_rate,
)

# --------------------------------------------------------------------------- normalisation


def test_normalize_collapses_whitespace_and_strips() -> None:
    assert normalize_for_eval("  Section\t12.3(b)\n\n  applies.  ") == "Section 12.3(b) applies."


def test_normalize_expands_ligatures_and_applies_nfkc() -> None:
    # U+FB01 LATIN SMALL LIGATURE FI, U+FF21 FULLWIDTH A, U+00A0 NO-BREAK SPACE.
    assert normalize_for_eval("\ufb01nal \uff21\u00a0B") == "final A B"


def test_normalize_keeps_case_and_punctuation() -> None:
    assert normalize_for_eval("Section 12.3(b); NOT section 12.3b") == (
        "Section 12.3(b); NOT section 12.3b"
    )


def test_normalize_drops_invisible_characters() -> None:
    # Soft hyphen and zero-width space are invisible on the page: OCR never sees them.
    assert normalize_for_eval("indem\u00adnifi\u200bcation") == "indemnification"


# --------------------------------------------------------------------------- edit distance


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        ("kitten", "sitting", 3),
        ("", "", 0),
        ("abc", "", 3),
        ("", "abc", 3),
        ("abc", "abc", 0),
        ("flaw", "lawn", 2),
    ],
)
def test_edit_distance_known_values(ref: str, hyp: str, expected: int) -> None:
    assert edit_distance(list(ref), list(hyp)) == expected


def test_edit_distance_on_words() -> None:
    ref = ["the", "parties", "agree", "as", "follows"]
    hyp = ["the", "party", "agree", "follows"]
    assert edit_distance(ref, hyp) == 2  # parties->party, delete "as"


def test_edit_distance_matches_rapidfuzz() -> None:
    """Your edit_distance equals rapidfuzz's Levenshtein distance on random strings."""
    rng = random.Random(1234)
    alphabet = "ab cde"  # small alphabet -> many partial matches, the interesting case
    for _ in range(300):
        ref = "".join(rng.choices(alphabet, k=rng.randint(0, 25)))
        hyp = "".join(rng.choices(alphabet, k=rng.randint(0, 25)))
        expected = Levenshtein.distance(ref, hyp)
        assert edit_distance(list(ref), list(hyp)) == expected, (ref, hyp)
        assert edit_distance(list(hyp), list(ref)) == expected, (hyp, ref)


# --------------------------------------------------------------------------- CER / WER


def test_identical_text_has_zero_error() -> None:
    """CER and WER are 0.0 for identical strings, also after whitespace differences."""
    text = "This Agreement is governed by the laws of the State of Delaware."
    assert character_error_rate(text, text) == 0.0
    assert word_error_rate(text, text) == 0.0
    reflowed = "This Agreement is governed\nby the laws of the\n\nState of   Delaware."
    assert character_error_rate(text, reflowed) == 0.0
    assert word_error_rate(text, reflowed) == 0.0


def test_known_cer() -> None:
    """'Delaware' vs 'Delavvare': 1 substitution + 1 insertion over 8 chars -> 0.25."""
    assert character_error_rate("Delaware", "Delavvare") == pytest.approx(0.25)


def test_known_wer() -> None:
    # 1 substitution (parties->party) + 1 deletion ("as") over 5 reference words.
    assert word_error_rate(
        "the parties agree as follows", "the party agree follows"
    ) == pytest.approx(0.4)


def test_cer_is_case_sensitive() -> None:
    assert character_error_rate("Section", "section") == pytest.approx(1 / 7)


def test_cer_can_exceed_one() -> None:
    """A short reference with a long junk hypothesis gives CER above 1.0."""
    assert character_error_rate("Page 3", "Page 3 ~~~ ||| ### @@@ %%% &&&") > 1.0
    assert word_error_rate("Page 3", "Page 3 ~~~ ||| ### @@@") > 1.0


@pytest.mark.parametrize("func", [character_error_rate, word_error_rate])
def test_empty_reference(func: object) -> None:
    assert callable(func)
    assert func("", "") == 0.0
    assert func("   \n ", "") == 0.0  # whitespace-only normalises to empty
    assert func("", "junk") == 1.0


@pytest.mark.parametrize("func", [character_error_rate, word_error_rate])
def test_empty_hypothesis_is_total_error(func: object) -> None:
    assert callable(func)
    assert func("governing law", "") == 1.0


def test_text_quality_agrees_with_individual_metrics() -> None:
    ref = "4. GOVERNING LAW.  This Agreement is governed by Delaware law."
    hyp = "4. G0VERNING LAW. This Agreernent is governed by Delavvare law"
    quality = text_quality(ref, hyp)
    assert isinstance(quality, TextQuality)
    assert quality.cer == pytest.approx(character_error_rate(ref, hyp))
    assert quality.wer == pytest.approx(word_error_rate(ref, hyp))
    assert quality.reference_chars == len(normalize_for_eval(ref))
    assert quality.hypothesis_chars == len(normalize_for_eval(hyp))


# --------------------------------------------------------------------------- reading order

TITLE = "MASTER SERVICES AGREEMENT"
LEFT = [
    "1. DEFINITIONS. Capitalized terms have the meanings given in this Section 1.",
    "2. TERM. This Agreement begins on the Effective Date and lasts three years.",
]
RIGHT = [
    "3. ASSIGNMENT. Neither party may assign this Agreement without prior written consent.",
    "4. GOVERNING LAW. This Agreement is governed by the laws of the State of Delaware.",
]
CORRECT = [TITLE, *LEFT, *RIGHT]


def test_reading_order_agreement_extremes() -> None:
    """Same order -> 1.0; fully reversed -> -1.0."""
    assert reading_order_agreement(CORRECT, CORRECT) == pytest.approx(1.0)
    assert reading_order_agreement(CORRECT, CORRECT[::-1]) == pytest.approx(-1.0)


def test_reading_order_penalises_column_interleaving() -> None:
    """Naive top-to-bottom sorting reads across the columns: title, L1, R1, L2, R2."""
    interleaved = [TITLE, LEFT[0], RIGHT[0], LEFT[1], RIGHT[1]]
    score = reading_order_agreement(CORRECT, interleaved)
    # One swapped pair (L2 vs R1) out of 10 pairs -> (9 - 1) / 10.
    assert score == pytest.approx(0.8)
    assert score < reading_order_agreement(CORRECT, CORRECT)


def test_reading_order_tolerates_ocr_noise() -> None:
    noisy = [
        "MASTER SERV1CES AGREEMENT",
        "1. DEF1NITIONS. Capita1ized terms have the meanings given in this Secti0n 1.",
        "2. TERM. This Agreernent begins on the Effective Date and lasts three years",
        "3. ASSIGNMENT. Neither party rnay assign this Agreement without prior written consent.",
        "4. GOVERNING LAW. This Agreement is governed by the laws of the State of Delavvare.",
    ]
    assert reading_order_agreement(CORRECT, noisy) == pytest.approx(1.0)


def test_reading_order_ignores_whitespace_differences() -> None:
    reflowed = [b.replace(" ", "\n", 3) for b in CORRECT]
    assert reading_order_agreement(CORRECT, reflowed) == pytest.approx(1.0)


def test_reading_order_skips_missing_and_extra_blocks() -> None:
    """A dropped block or an extra header does not change the order of the rest."""
    predicted = ["CONFIDENTIAL", TITLE, LEFT[0], RIGHT[0], RIGHT[1], "Page 1 of 2"]
    assert reading_order_agreement(CORRECT, predicted) == pytest.approx(1.0)


def test_reading_order_matches_duplicates_one_to_one() -> None:
    """Repeated text is matched to distinct predicted blocks, never twice to the same one."""
    ref = ["Signature:", "Name: Alice", "Signature:", "Name: Bob"]
    assert reading_order_agreement(ref, ref) == pytest.approx(1.0)
    # Only one predicted "Signature:" exists, so only one reference copy can match it:
    # one matched block leaves no pair to compare -> 0.0. Double-matching would give 1.0.
    assert reading_order_agreement(["Signature:", "Signature:"], ["Signature:"]) == 0.0


def test_reading_order_unrelated_text_is_not_matched() -> None:
    assert reading_order_agreement(CORRECT, ["lorem ipsum", "dolor sit amet"]) == 0.0


@pytest.mark.parametrize(
    ("ref", "pred", "expected"),
    [
        ([], [], 1.0),
        ([TITLE], [TITLE], 1.0),
        ([TITLE], [], 1.0),
        (CORRECT, [], 0.0),
    ],
)
def test_reading_order_degenerate_inputs(ref: list[str], pred: list[str], expected: float) -> None:
    assert reading_order_agreement(ref, pred) == expected


def test_reading_order_score_is_bounded() -> None:
    rng = random.Random(7)
    for _ in range(50):
        shuffled = CORRECT[:]
        rng.shuffle(shuffled)
        assert -1.0 <= reading_order_agreement(CORRECT, shuffled) <= 1.0
