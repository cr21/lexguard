"""Tests for chunking. These encode the invariants listed in Chunker.chunk."""

import pytest

pytestmark = pytest.mark.skip(reason="Day 3: implement chunking.chunker")


def test_approx_token_counter() -> None:
    """'' -> 0, 'abcd' -> 1, 'abcde' -> 2."""


def test_split_sentences_handles_legal_abbreviations() -> None:
    """'Acme Inc. shall pay per Sec. 3.2 of the Agreement. Payment is due.' -> 2 sentences."""


def test_every_chunk_has_citations_inside_its_pages() -> None:
    """For nested_clauses_pdf, every chunk has >= 1 citation, each within page bounds."""


def test_clause_crossing_pages_has_two_citation_spans() -> None:
    """The 3.2(b) chunk cites page 1 and page 2."""


def test_every_body_block_in_exactly_one_chunk() -> None:
    """Union of block_ids over non-table chunks == all non-table body blocks, no repeats."""


def test_lead_in_is_prepended_to_children() -> None:
    """The (a) and (b) chunks of 3.2 both contain 3.2's lead-in sentence."""


def test_contextual_text_starts_with_breadcrumb() -> None:
    """The (ii) chunk's contextual_text starts with '3 Termination > 3.2 ...'."""


def test_long_clause_is_split_at_sentences() -> None:
    """A 1,500-token clause splits into parts under max_tokens, no part ends mid-sentence,
    parts share parent_chunk_id and have part = 1, 2, ..."""


def test_short_siblings_are_merged() -> None:
    """Two 10-token siblings under one parent become one chunk; across parents they don't."""


def test_definitions_become_definition_chunks() -> None:
    """'Affiliate' gets its own DEFINITION chunk with defined_term='Affiliate'."""


def test_table_becomes_one_chunk_with_caption() -> None:
    """fee_schedule_pdf: one TABLE chunk per stitched table, caption on top, Markdown body."""


def test_large_table_parts_repeat_header() -> None:
    """With table_rows_per_chunk=3, every part starts with the header row."""


def test_chunk_ids_are_stable() -> None:
    """Two runs on the same Document give identical chunk ids; editing one clause changes
    only that chunk's id."""
