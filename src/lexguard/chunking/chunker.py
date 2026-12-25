"""Turn a clause tree into citation-ready chunks.

Strategy (structure-aware, not fixed-size):
    * One chunk per leaf clause by default; a clause is the unit lawyers cite.
    * A clause with children: the parent's own text (its lead-in, e.g. "Either party may
      terminate this Agreement if:") is prepended to each child chunk, so a child never
      loses the condition it completes.
    * Too long (> max_tokens): split at child clauses first, then at sentence boundaries,
      never inside a sentence; parts share ``parent_chunk_id``.
    * Too short (< min_tokens): merge with the next sibling under the same parent; never
      merge across parents.
    * Each definition becomes its own DEFINITION chunk (Day 4 looks terms up directly).
    * Each table becomes one TABLE chunk (Markdown); a large table is split by rows with
      the header rows repeated in every part.
    * ``contextual_text`` = breadcrumb header + text; that is what gets embedded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from lexguard.chunking.models import Chunk, CitationSpan, SectionNode
from lexguard.ingestion.schema import Block, Document, Table


class TokenCounter(Protocol):
    """Counts tokens. Swap in the embedding model's real tokenizer on Day 6."""

    def count(self, text: str) -> int:
        """Number of tokens in ``text``."""
        ...


class ApproxTokenCounter:
    """Cheap approximation: about 4 characters per token for English legal text.

    Good enough for chunk sizing today. Day 6 replaces it with the embedding model's
    tokenizer and a test that the approximation stays within ~15% on CUAD text.
    """

    def count(self, text: str) -> int:
        """Return ceil(len(text) / 4), or 0 for empty text."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Chunk sizes. Start here, then tune on Day 7 with retrieval metrics, not by feel."""

    max_tokens: int = 400
    min_tokens: int = 40
    table_rows_per_chunk: int = 25
    include_lead_in: bool = True


def chunk_id(doc_id: str, ordinal: int, text: str) -> str:
    """'<doc_id>-c<ordinal>-<first 8 hex of sha256(text)>': stable and content-aware.

    The hash means an edited clause gets a new id, so stale embeddings can be detected.
    """
    raise NotImplementedError


def merge_citations(blocks: list[Block]) -> list[CitationSpan]:
    """Union block boxes per page into one span per page, in page order.

    A clause that runs from the bottom of page 4 to the top of page 5 gets two spans.
    In a two-column layout, blocks of one clause in two columns on the same page give two
    spans for that page (do not union across columns: that box would cover the other
    column's text).
    """
    raise NotImplementedError


def split_sentences(text: str) -> list[str]:
    """Split legal text into sentences without breaking on 'Inc.', 'U.S.', 'No. 5',
    'Sec. 3', '12.3', 'e.g.', 'i.e.' or decimals. Keep a small abbreviation list; test it."""
    raise NotImplementedError


def table_chunks(
    table: Table,
    *,
    doc_id: str,
    start_ordinal: int,
    section_path: str,
    section_titles: list[str],
    counter: TokenCounter,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """One TABLE chunk per table (Markdown with the caption on top), or several when the
    table has more than ``table_rows_per_chunk`` body rows: every part repeats the header
    rows. A table that ``continues_from`` another is chunked together with it.
    Citations: the table bbox on each page it spans."""
    raise NotImplementedError


class Chunker:
    """Builds chunks for one document."""

    def __init__(
        self, config: ChunkingConfig | None = None, counter: TokenCounter | None = None
    ) -> None:
        """Store config and counter (``ApproxTokenCounter`` by default)."""
        raise NotImplementedError

    def chunk(self, document: Document, root: SectionNode) -> list[Chunk]:
        """Return all chunks in document order with ordinals 0..n-1.

        Invariants (each has a test):
            * every chunk has at least one citation, inside its page bounds;
            * every body block appears in exactly one non-table chunk, except blocks
              linked to a table, which appear only in that table's chunk;
            * no chunk's contextual_text exceeds ``max_tokens`` (except a single sentence
              longer than the limit, which is kept whole and gets a warning);
            * ids are identical across two runs on the same input.
        """
        raise NotImplementedError

    def _chunk_node(self, node: SectionNode, *, lead_in: str, titles: list[str]) -> list[Chunk]:
        """Recursive worker: emit chunks for ``node`` and its descendants."""
        raise NotImplementedError

    def _split_long(self, text: str, blocks: list[Block]) -> list[tuple[str, list[Block]]]:
        """Split an over-long clause at sentence boundaries, keeping each part's blocks so
        its citations stay precise. Parts are as even as possible under ``max_tokens``."""
        raise NotImplementedError

    def _merge_short(self, chunks: list[Chunk]) -> list[Chunk]:
        """Merge chunks under ``min_tokens`` into the following sibling with the same parent
        path. Never merge a chunk of one type into another type."""
        raise NotImplementedError
