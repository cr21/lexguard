"""Measure parsing quality: character and word error rates, and reading-order agreement.

Day 2 records CER per scan level (light, medium, heavy) in the journal. Day 10 reuses
these functions in the evaluation harness.

    CER = (substitutions + deletions + insertions) / characters in the reference
    WER = the same, counted over words

CER can exceed 1.0 when the output has lots of inserted junk; do not clip it.
"""

from __future__ import annotations

from dataclasses import dataclass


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
    raise NotImplementedError


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance between two token sequences (chars or words).

    Write it yourself once (dynamic programming, O(n*m) time, O(min(n, m)) memory) so you
    can explain it in an interview, then compare against ``rapidfuzz`` in a test.
    """
    raise NotImplementedError


def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER after ``normalize_for_eval``. Empty reference: 0.0 if hypothesis empty, else 1.0."""
    raise NotImplementedError


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER after ``normalize_for_eval``, splitting on whitespace."""
    raise NotImplementedError


def text_quality(reference: str, hypothesis: str) -> TextQuality:
    """Compute CER and WER together."""
    raise NotImplementedError


def reading_order_agreement(reference_blocks: list[str], predicted_blocks: list[str]) -> float:
    """How well predicted block order matches the true order, in [-1, 1].

    Match each reference block to its predicted position (fuzzy text match), then return
    Kendall's tau between the two orders. 1.0 means identical order. Used by the
    two-column test, where plain top-to-bottom sorting scores poorly.
    """
    raise NotImplementedError
