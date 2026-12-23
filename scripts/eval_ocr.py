"""Measure OCR quality on the Day 1 synthetic scans and print a table for the journal.

Usage:
    uv run python scripts/eval_ocr.py --scans data/synthetic/scans --out evals/reports/ocr_day02.csv
    uv run python scripts/eval_ocr.py --scans ... --levels light --limit 2   # quick check
    uv run python scripts/eval_ocr.py --scans ... --out ... --hypotheses-dir evals/reports/ocr_text

Expected input layout (from Day 1):
    data/synthetic/scans/<level>/<name>.pdf   image-only scan, level in light|medium|heavy
    data/synthetic/scans/<level>/<name>.txt   clean ground-truth text of the same pages

Scoring: the ground truth is the source PDF's native text, page numbers and running
headers included, with a form feed between pages. So the OCR text is compared WITH
furniture (``include_furniture=True``), pages joined by newlines, after
``normalize_for_eval`` (whitespace collapsed, case and punctuation kept).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from statistics import fmean

from lexguard.ingestion.metrics import character_error_rate, word_error_rate
from lexguard.ingestion.schema import Document, ExtractionMethod
from lexguard.ingestion.service import IngestionConfig, IngestionLimits, IngestionService

logger = logging.getLogger("eval_ocr")

LEVELS = ("light", "medium", "heavy")  # Report order: least to most degraded.
PAGE_TIMEOUT_SECONDS = 300.0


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
    parser = argparse.ArgumentParser(description="Measure OCR quality on synthetic scans.")
    parser.add_argument("--scans", type=Path, required=True, help="folder with <level>/ subfolders")
    parser.add_argument("--out", type=Path, required=True, help="CSV report to write")
    parser.add_argument("--dpi", type=int, default=300, help="render DPI for OCR (default 300)")
    parser.add_argument("--psm", type=int, default=3, help="Tesseract page segmentation mode")
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=LEVELS,
        default=list(LEVELS),
        help="degradation levels to run (default: all)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="at most this many scans per level (quick runs)"
    )
    parser.add_argument(
        "--hypotheses-dir",
        type=Path,
        default=None,
        help="also write each scan's OCR text to <name>_<level>_hypothesis.txt here",
    )
    args = parser.parse_args(argv)
    if args.dpi < 72 or args.dpi > 600:
        parser.error("--dpi must be between 72 and 600")
    if not 0 <= args.psm <= 13:
        parser.error("--psm must be between 0 and 13")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not args.scans.is_dir():
        parser.error(f"--scans {args.scans} is not a folder")
    return args


def find_scan_pairs(scans_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return ``(level, pdf_path, txt_path)`` for every scan that has ground truth.

    Warn about (and skip) PDFs without a matching .txt.
    """
    pairs: list[tuple[str, Path, Path]] = []
    for level_dir in sorted(p for p in scans_dir.iterdir() if p.is_dir()):
        for pdf_path in sorted(level_dir.glob("*.pdf")):
            txt_path = pdf_path.with_suffix(".txt")
            if txt_path.is_file():
                pairs.append((level_dir.name, pdf_path, txt_path))
            else:
                logger.warning("skipping %s: no ground truth %s", pdf_path, txt_path.name)
    # Known levels first in degradation order, any others after, alphabetically.
    rank = {level: i for i, level in enumerate(LEVELS)}
    pairs.sort(key=lambda p: (rank.get(p[0], len(LEVELS)), p[0], p[1].name))
    return pairs


def document_text(document: Document) -> str:
    """All page text with headers and footers, pages separated by a newline."""
    return "\n".join(page.text(include_furniture=True) for page in document.pages)


def hypothesis_path(hypotheses_dir: Path, level: str, pdf_path: Path) -> Path:
    """Where one scan's OCR text goes: ``<dir>/<name>_<level>_hypothesis.txt``."""
    return hypotheses_dir / f"{pdf_path.stem}_{level}_hypothesis.txt"


def write_hypothesis(document: Document, path: Path) -> None:
    """Save the OCR text in the ground truth's format: pages separated by a form feed.

    Same text that was scored (furniture included), so ``diff`` against the .txt shows
    exactly what CER counted.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pages = [page.text(include_furniture=True) for page in document.pages]
    path.write_text("\f".join(pages) + "\n", encoding="utf-8")


def evaluate_scan(
    level: str,
    pdf_path: Path,
    txt_path: Path,
    dpi: int,
    psm: int,
    hypotheses_dir: Path | None = None,
) -> ScanResult:
    """Ingest one scan with OCR forced on, then score its text against the ground truth.

    Compare against body text only (``include_furniture=False``) if your ground truth
    has no headers and footers; say which you did in the report.
    """
    config = IngestionConfig(force_method=ExtractionMethod.OCR, output_dir=None)
    config = replace(
        config,
        # Noisy scans can be slow; a page timeout would skew the score. The service uses
        # min(ocr.timeout_seconds, limits.max_seconds_per_page), so raise both.
        ocr=replace(config.ocr, dpi=dpi, psm=psm, timeout_seconds=PAGE_TIMEOUT_SECONDS),
        limits=IngestionLimits(max_seconds_per_page=PAGE_TIMEOUT_SECONDS),
    )
    service = IngestionService(config)  # New service: no memory cache between runs.

    start = time.perf_counter()
    document = service.ingest_path(pdf_path)
    seconds = time.perf_counter() - start

    reference = txt_path.read_text(encoding="utf-8").replace("\f", "\n")
    hypothesis = document_text(document)
    if hypotheses_dir is not None:
        write_hypothesis(document, hypothesis_path(hypotheses_dir, level, pdf_path))
    confidences = [
        p.ocr_mean_confidence for p in document.pages if p.ocr_mean_confidence is not None
    ]
    for page in document.pages:
        for warning in page.warnings:
            if "failed" in warning or "no text" in warning:
                logger.warning("%s/%s p%d: %s", level, pdf_path.stem, page.page_number, warning)
    return ScanResult(
        level=level,
        name=pdf_path.stem,
        pages=len(document.pages),
        cer=character_error_rate(reference, hypothesis),
        wer=word_error_rate(reference, hypothesis),
        mean_confidence=fmean(confidences) if confidences else None,
        seconds=seconds,
    )


def summarize(results: list[ScanResult]) -> str:
    """Return a Markdown table: one row per level with mean CER, WER, confidence, s/page.

    Paste this into JOURNAL.md.
    """
    by_level: dict[str, list[ScanResult]] = defaultdict(list)
    for result in results:
        by_level[result.level].append(result)
    rank = {level: i for i, level in enumerate(LEVELS)}

    lines = [
        "| level | scans | pages | mean CER | mean WER | worst CER | mean confidence | s/page |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in sorted(by_level, key=lambda lv: (rank.get(lv, len(LEVELS)), lv)):
        rows = by_level[level]
        pages = sum(r.pages for r in rows)
        confidences = [r.mean_confidence for r in rows if r.mean_confidence is not None]
        worst = max(rows, key=lambda r: r.cer)
        confidence = f"{fmean(confidences):.3f}" if confidences else "n/a"
        seconds_per_page = sum(r.seconds for r in rows) / pages if pages else 0.0
        lines.append(
            f"| {level} | {len(rows)} | {pages} "
            f"| {fmean(r.cer for r in rows):.2%} | {fmean(r.wer for r in rows):.2%} "
            f"| {worst.cer:.2%} ({worst.name}) | {confidence} | {seconds_per_page:.2f} |"
        )
    lines.append("")
    lines.append(
        "CER/WER are unweighted means over scans, after normalize_for_eval; "
        "OCR text includes headers and footers, because the ground truth does."
    )
    return "\n".join(lines)


def write_csv(results: list[ScanResult], out: Path) -> None:
    """One row per scan, in the ScanResult field order."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(ScanResult)])
        writer.writeheader()
        for result in results:
            row = asdict(result)
            row["cer"] = f"{result.cer:.5f}"
            row["wer"] = f"{result.wer:.5f}"
            conf = result.mean_confidence
            row["mean_confidence"] = "" if conf is None else f"{conf:.4f}"
            row["seconds"] = f"{result.seconds:.2f}"
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation, write the CSV, print the summary, return an exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    pairs = [p for p in find_scan_pairs(args.scans) if p[0] in args.levels]
    if args.limit is not None:
        kept: dict[str, int] = defaultdict(int)
        limited = []
        for pair in pairs:
            if kept[pair[0]] < args.limit:
                kept[pair[0]] += 1
                limited.append(pair)
        pairs = limited
    if not pairs:
        print(f"no scans with ground truth found under {args.scans}", file=sys.stderr)
        return 1

    results: list[ScanResult] = []
    failures = 0
    for i, (level, pdf_path, txt_path) in enumerate(pairs, start=1):
        label = f"[{i}/{len(pairs)}] {level}/{pdf_path.stem}"
        try:
            result = evaluate_scan(
                level, pdf_path, txt_path, args.dpi, args.psm, args.hypotheses_dir
            )
        except Exception as exc:  # One bad scan must not lose the whole run.
            failures += 1
            print(f"{label}: FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        results.append(result)
        print(
            f"{label}: {result.pages} pages, CER {result.cer:.2%}, WER {result.wer:.2%}, "
            f"{result.seconds / max(result.pages, 1):.2f} s/page",
            file=sys.stderr,
        )

    if not results:
        print("every scan failed; no report written", file=sys.stderr)
        return 1
    write_csv(results, args.out)
    print(f"dpi={args.dpi} psm={args.psm}  ->  {args.out}\n")
    print(summarize(results))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
