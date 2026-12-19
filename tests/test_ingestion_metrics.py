"""Tests for CER, WER and reading-order agreement."""

import pytest

pytestmark = pytest.mark.skip(reason="Day 2: implement lexguard.ingestion.metrics first")


def test_identical_text_has_zero_error() -> None:
    """CER and WER are 0.0 for identical strings, also after whitespace differences."""


def test_known_cer() -> None:
    """'Delaware' vs 'Delavvare': 1 substitution + 1 insertion over 8 chars -> 0.25."""


def test_edit_distance_matches_rapidfuzz() -> None:
    """Your edit_distance equals rapidfuzz's Levenshtein distance on random strings."""


def test_cer_can_exceed_one() -> None:
    """A short reference with a long junk hypothesis gives CER above 1.0."""


def test_reading_order_agreement_extremes() -> None:
    """Same order -> 1.0; fully reversed -> -1.0."""
