"""Tests for the Postgres store. They need the local Postgres from docker-compose.

Once implemented, replace the module skip with
``pytest.mark.skipif(not postgres_available(), reason="no postgres")`` so they run
locally with ``make up`` and in CI (which gets a Postgres service container on Day 3),
and skip cleanly anywhere else. Use a throwaway schema or database per test session.
"""

import pytest

pytestmark = pytest.mark.skip(reason="Day 3: implement lexguard.store")


def test_migrations_apply_once() -> None:
    """apply_migrations returns ['001_documents_tables_chunks'] then [] on a second run."""


def test_save_and_load_round_trip() -> None:
    """save_document then get_chunks returns equal Chunk models in ordinal order."""


def test_resave_replaces_chunks_atomically() -> None:
    """Saving a document again with fewer chunks leaves exactly the new set."""


def test_failed_save_leaves_previous_version() -> None:
    """If inserting chunks fails halfway, the previous chunks are still there (rollback)."""


def test_get_by_section_matches_children_not_lookalikes() -> None:
    """'12.3' matches '12.3(a)' but not '12.30'."""


def test_keyword_search_finds_clause() -> None:
    """Searching 'terminate convenience' returns the 3.2 chunk first."""


def test_delete_cascades() -> None:
    """delete_document removes its tables and chunks."""
