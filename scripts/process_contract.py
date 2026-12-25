"""Run the full Day 1-3 pipeline on contracts and print a structure report.

Usage (once implemented):
    uv run python scripts/process_contract.py data/raw/cuad/full_contracts_pdf/<file>.pdf
    uv run python scripts/process_contract.py --sample 20 --save   # 20 random CUAD PDFs

Pipeline per file: ingest (Day 2) -> tables (+ Docling fallback when available)
-> section tree -> chunks -> Postgres (with --save).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ContractReport:
    """One row of the structure report."""

    name: str
    pages: int
    tables: int
    docling_pages: int
    sections: int
    max_depth: int
    numbered_coverage: float
    chunks: int
    mean_chunk_tokens: float
    max_chunk_tokens: int
    chunks_without_citation: int  # Must be 0.
    seconds: float
    warnings: list[str]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Arguments: paths (zero or more PDFs), --sample N (random CUAD PDFs, fixed seed),
    --save (write to Postgres), --docling (allow the Docling fallback), --out (CSV path)."""
    raise NotImplementedError


def process_one(path: Path, *, save: bool, allow_docling: bool) -> ContractReport:
    """Run the pipeline on one PDF and measure it. Never let one bad file stop the batch:
    catch ``IngestionError``, record it in ``warnings`` and return a partial report."""
    raise NotImplementedError


def print_tree(path: Path, max_depth: int = 3) -> None:
    """Print a file's section tree as an indented outline with page numbers. Eyeballing
    this on 5 real contracts finds more bugs than any metric."""
    raise NotImplementedError


def summarize(reports: list[ContractReport]) -> str:
    """Markdown summary for the journal: medians of coverage, depth, chunk tokens; total
    tables and Docling pages; any file with chunks_without_citation > 0 called out."""
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    """Run, write the CSV, print the summary and return an exit code."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
