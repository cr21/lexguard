"""Postgres connections and a tiny migration runner (psycopg 3, no ORM).

Why no ORM: the queries are few and specific (upserts, jsonb, arrays, later pgvector),
and plain SQL keeps them visible and easy to explain. Revisit if the schema grows.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"


def conninfo() -> str:
    """Build a psycopg connection string from ``config.get_settings().postgres``.

    Note: ``PostgresSettings.database_url`` is SQLAlchemy-style ('postgresql+psycopg://');
    psycopg itself wants 'postgresql://'. Build it here rather than string-replacing.
    """
    raise NotImplementedError


def connect() -> AbstractContextManager[psycopg.Connection[tuple[object, ...]]]:
    """Return a context manager that yields a connection, commits on success, rolls back on
    error and always closes.

    Implement it as a generator decorated with ``@contextlib.contextmanager``.
    ``psycopg.connect(conninfo())`` used in a ``with`` block already commits on a clean exit
    and rolls back on an exception, so the body can be very short.
    """
    raise NotImplementedError


def postgres_available() -> bool:
    """True if a connection can be opened within ~2 seconds. Used to skip DB tests."""
    raise NotImplementedError


def list_migrations(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """All ``*.sql`` files in the directory, sorted by name ('001_...', '002_...')."""
    raise NotImplementedError


def apply_migrations(
    conn: psycopg.Connection[tuple[object, ...]], directory: Path = MIGRATIONS_DIR
) -> list[str]:
    """Apply migrations not yet recorded in ``schema_migrations``, in order, each in its own
    transaction. Create ``schema_migrations`` first if missing. Return the versions applied.

    Safe to run on every start-up: already-applied versions are skipped.
    """
    raise NotImplementedError
