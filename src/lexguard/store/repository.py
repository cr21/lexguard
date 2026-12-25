"""Read and write documents, tables and chunks.

Writes are idempotent per (doc_id, parser_version): re-processing a contract replaces its
tables and chunks in ONE transaction, so readers never see a half-written document.
"""

from __future__ import annotations

from typing import Any

import psycopg

from lexguard.chunking.models import Chunk, ChunkType
from lexguard.chunking.sections import TreeQuality
from lexguard.ingestion.schema import Document, Table


class ChunkRepository:
    """All SQL for documents, tables and chunks lives here."""

    def __init__(self, conn: psycopg.Connection[tuple[object, ...]]) -> None:
        """Keep the connection; the caller owns its lifetime (see ``store.db.connect``)."""
        raise NotImplementedError

    def save_document(
        self,
        document: Document,
        tables: list[Table],
        chunks: list[Chunk],
        *,
        tree_quality: TreeQuality | None = None,
        raw_gcs_uri: str | None = None,
        parsed_gcs_uri: str | None = None,
    ) -> None:
        """Upsert the document row, then delete and re-insert its tables and chunks, all in
        one transaction. Insert tables before chunks (chunks reference tables). Use
        ``executemany`` (or COPY) rather than one INSERT round trip per chunk."""
        raise NotImplementedError

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """The documents row as a dict, or None."""
        raise NotImplementedError

    def get_chunks(self, doc_id: str, *, chunk_type: ChunkType | None = None) -> list[Chunk]:
        """All chunks of a document in ordinal order, rebuilt as ``Chunk`` models."""
        raise NotImplementedError

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        """One chunk by id, or None."""
        raise NotImplementedError

    def get_by_section(self, doc_id: str, section_path: str) -> list[Chunk]:
        """Chunks whose section_path equals ``section_path`` or starts with it as a parent
        ('12.3' matches '12.3', '12.3(a)', '12.3(b)(ii)' but not '12.30')."""
        raise NotImplementedError

    def neighbours(self, chunk_id: str, *, before: int = 1, after: int = 1) -> list[Chunk]:
        """The chunks around one chunk by ordinal, for showing context in the reviewer UI."""
        raise NotImplementedError

    def keyword_search(self, doc_id: str, query: str, *, limit: int = 10) -> list[Chunk]:
        """Full-text search over chunk text with ``websearch_to_tsquery``, ranked by
        ``ts_rank``. The keyword half of Day 6's hybrid search, usable today."""
        raise NotImplementedError

    def delete_document(self, doc_id: str) -> None:
        """Delete a document; its tables and chunks go with it (ON DELETE CASCADE)."""
        raise NotImplementedError
