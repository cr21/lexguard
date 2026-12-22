"""Measure OCR quality on the Day 1 synthetic scans and print a table for the journal.

Usage (once implemented):
    uv run python scripts/eval_ocr.py --scans data/synthetic/scans --out evals/reports/ocr_day02.csv

Expected input layout (from Day 1):
    data/synthetic/scans/<level>/<name>.pdf   image-only scan, level in light|medium|heavy
    data/synthetic/scans/<level>/<name>.txt   clean ground-truth text of the same pages
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ScanResult:
    """One row of the report."""

    level: str
    name: str
    pages: int
    cer: float
    wer: float
    mean_confidence: float | None
    seconds: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Arguments: --scans (folder), --out (CSV path), --dpi (default 300), --psm (default 3)."""
    raise NotImplementedError


def find_scan_pairs(scans_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return ``(level, pdf_path, txt_path)`` for every scan that has ground truth.

    Warn about (and skip) PDFs without a matching .txt.
    """
    raise NotImplementedError


def evaluate_scan(level: str, pdf_path: Path, txt_path: Path, dpi: int, psm: int) -> ScanResult:
    """Ingest one scan with OCR forced on, then score its text against the ground truth.

    Compare against body text only (``include_furniture=False``) if your ground truth
    has no headers and footers; say which you did in the report.
    """
    raise NotImplementedError


def summarize(results: list[ScanResult]) -> str:
    """Return a Markdown table: one row per level with mean CER, WER, confidence, s/page.

    Paste this into JOURNAL.md.
    """
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation, write the CSV, print the summary, return an exit code."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
