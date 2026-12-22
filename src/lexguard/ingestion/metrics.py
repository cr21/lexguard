"""Measure parsing quality: character and word error rates, and reading-order agreement.

Day 2 records CER per scan level (light, medium, heavy) in the journal. Day 10 reuses
these functions in the evaluation harness.

    CER = (substitutions + deletions + insertions) / characters in the reference
    WER = the same, counted over words

CER can exceed 1.0 when the output has lots of inserted junk; do not clip it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from rapidfuzz.distance import Levenshtein

_INVISIBLE_CHARS = str.maketrans(
    {
        "\u00ad": None,  # Soft hyphen (SHY)
        "\u200b": None,  # Zero-width space (ZWSP)
        "\u200c": None,  # Zero-width non-joiner (ZWNJ)
        "\u200d": None,  # Zero-width joiner (ZWJ)
        "\ufeff": None,  # Zero-width no-break space / BOM
    }
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class TextQuality:
    """Error rates for one page or document."""

    cer: float
    wer: float
    reference_chars: int
    hypothesis_chars: int


def normalize_for_eval(text: str) -> str:
    """Normalise both texts the same way before comparing them.

    Collapse all whitespace (including newlines) to single spaces, strip, expand
    ligatures, apply NFKC. Keep case and punctuation: "Section 12.3(b)" must still be
    scored exactly. State this choice in your report, because it changes the numbers.
    """

    cleaned = text.translate(_INVISIBLE_CHARS)
    normalized = unicodedata.normalize("NFKC", cleaned)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance between two token sequences (chars or words).

    Write it yourself once (dynamic programming, O(n*m) time, O(min(n, m)) memory) so you
    can explain it in an interview, then compare against ``rapidfuzz`` in a test.
    """
    return Levenshtein.distance(reference, hypothesis)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER after ``normalize_for_eval``. Empty reference: 0.0 if hypothesis empty, else 1.0."""
    reference_normalize = normalize_for_eval(reference)
    hypothesis_normalize = normalize_for_eval(hypothesis)
    if not reference_normalize:
        return 0.0 if not hypothesis_normalize else 1.0
    return edit_distance(list(reference_normalize), list(hypothesis_normalize)) / len(
        reference_normalize
    )


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER after ``normalize_for_eval``, splitting on whitespace."""
    ref_words = normalize_for_eval(reference).split()
    hyp_words = normalize_for_eval(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return edit_distance(ref_words, hyp_words) / len(ref_words)


def text_quality(reference: str, hypothesis: str) -> TextQuality:
    """Compute CER and WER together."""
    reference_normalzie = normalize_for_eval(reference)
    hypothesis_normalzie = normalize_for_eval(hypothesis)
    if not reference_normalzie:
        cer = 0.0 if not hypothesis_normalzie else 1.0
    else:
        cer = edit_distance(list(reference_normalzie), list(hypothesis_normalzie)) / len(
            reference_normalzie
        )

    ref_words = reference_normalzie.split()
    hyp_words = hypothesis_normalzie.split()
    if not ref_words:
        wer = 0.0 if not hyp_words else 1.0
    else:
        wer = edit_distance(ref_words, hyp_words) / len(ref_words)

    return TextQuality(
        cer=cer,
        wer=wer,
        reference_chars=len(reference_normalzie),
        hypothesis_chars=len(hypothesis_normalzie),
    )


def reading_order_agreement(reference_blocks: list[str], predicted_blocks: list[str]) -> float:
    """How well predicted block order matches the true order, in [-1, 1].

    Match each reference block to its predicted position (fuzzy text match), then return
    Kendall's tau between the two orders. 1.0 means identical order. Used by the
    two-column test, where plain top-to-bottom sorting scores poorly.

    Matching is one-to-one and greedy: the most similar (reference, predicted) pairs are
    paired first, and a pair is only accepted when its similarity reaches
    ``_MATCH_THRESHOLD``. Reference blocks with no acceptable partner are left out of the
    tau, so this measures ORDER only; missing text is CER's job, not this function's.

    Edge cases: with fewer than two matched blocks there is no pair to compare. That is
    a perfect 1.0 when the reference itself has at most one block, and 0.0 (no evidence
    either way) when blocks exist but could not be matched.
    """
    refs = [normalize_for_eval(b) for b in reference_blocks]
    preds = [normalize_for_eval(b) for b in predicted_blocks]

    # Score every candidate pair, best first. Ties break on positions, so the result is
    # deterministic when the same text appears twice (e.g. repeated clause headings).
    candidates: list[tuple[float, int, int]] = []
    for i, ref in enumerate(refs):
        for j, pred in enumerate(preds):
            score = _similarity(ref, pred)
            if score >= _MATCH_THRESHOLD:
                candidates.append((score, i, j))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

    predicted_position: dict[int, int] = {}
    used_predictions: set[int] = set()
    for _, i, j in candidates:
        if i not in predicted_position and j not in used_predictions:
            predicted_position[i] = j
            used_predictions.add(j)

    # Predicted positions listed in reference order; a perfect parser gives a rising list.
    positions = [predicted_position[i] for i in sorted(predicted_position)]
    if len(positions) < 2:
        return 1.0 if len(refs) <= 1 else 0.0
    return _kendall_tau(positions)


_MATCH_THRESHOLD = 0.6
"""Minimum similarity for two blocks to count as the same text. OCR noise on a whole
block rarely drops it below ~0.8; unrelated clauses of similar length sit near 0.3-0.5."""


def _similarity(a: str, b: str) -> float:
    """Similarity in [0, 1]; 1.0 for identical text (two empty strings included)."""
    if a == b:
        return 1.0
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    # quick_ratio is a cheap upper bound on ratio: skip the full comparison when it
    # cannot reach the threshold anyway.
    if matcher.quick_ratio() < _MATCH_THRESHOLD:
        return 0.0
    return matcher.ratio()


def _kendall_tau(positions: list[int]) -> float:
    """Kendall's tau between ``positions`` and its own index order.

    ``positions`` holds distinct values (matching is one-to-one), so there are no ties
    and tau-a is exact: (concordant - discordant) / total pairs. O(n^2) is fine for the
    tens of blocks on a page.
    """
    n = len(positions)
    concordant = discordant = 0
    for a in range(n):
        for b in range(a + 1, n):
            if positions[a] < positions[b]:
                concordant += 1
            else:
                discordant += 1
    return (concordant - discordant) / (n * (n - 1) / 2)
