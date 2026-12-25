"""Tests for scripts/eval_ocr.py: discovery, scoring, report and CLI."""

from __future__ import annotations

import csv
import importlib.util
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pymupdf
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_ocr.py"
needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Tesseract is not installed"
)
GROUND_TRUTH = [
    "SUPPLY AGREEMENT\nThe Supplier shall deliver the Products on time.\n1",
    "Payment is due within thirty days of the invoice date.\n2",
]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eval_ocr", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_ocr"] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


E = _load()


def _scan(path: Path, pages: list[str]) -> None:
    """An image-only PDF: each page is rendered text pasted back as a picture."""
    out = pymupdf.open()
    for text in pages:
        src = pymupdf.open()
        page = src.new_page(width=612, height=792)
        for i, line in enumerate(text.split("\n")):
            page.insert_text((72, 100 + 24 * i), line, fontsize=13)
        png = page.get_pixmap(dpi=200).tobytes("png")
        out.new_page(width=612, height=792).insert_image(pymupdf.Rect(0, 0, 612, 792), stream=png)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)


def _result(level: str, name: str, cer: float, conf: float | None = 0.9) -> object:
    return E.ScanResult(level, name, 2, cer, cer * 2, conf, 4.0)


# --- find_scan_pairs -------------------------------------------------------------------


def test_find_scan_pairs_orders_levels_and_skips_missing_truth(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for level in ("heavy", "light", "medium"):
        (tmp_path / level).mkdir()
        (tmp_path / level / "a.pdf").write_bytes(b"%PDF-")
        (tmp_path / level / "a.txt").write_text("x")
    (tmp_path / "light" / "b.pdf").write_bytes(b"%PDF-")  # no b.txt
    (tmp_path / "manifest.csv").write_text("not a level folder")

    pairs = E.find_scan_pairs(tmp_path)

    assert [(lv, pdf.name) for lv, pdf, _ in pairs] == [
        ("light", "a.pdf"),
        ("medium", "a.pdf"),
        ("heavy", "a.pdf"),
    ]
    assert all(txt == pdf.with_suffix(".txt") for _, pdf, txt in pairs)
    assert "b.pdf" in caplog.text


# --- summarize -------------------------------------------------------------------------


def test_summarize_one_row_per_level_in_degradation_order() -> None:
    table = E.summarize(
        [
            _result("heavy", "x", 0.40, None),
            _result("light", "x", 0.01),
            _result("light", "y", 0.03),
        ]
    )
    rows = [line for line in table.splitlines() if line.startswith("| ") and "level" not in line]
    assert [r.split("|")[1].strip() for r in rows] == ["light", "heavy"]
    light = rows[0]
    assert "| 2 | 4 |" in light  # 2 scans, 4 pages
    assert "2.00%" in light  # mean CER of 1% and 3%
    assert "3.00% (y)" in light  # worst scan named
    assert "2.00 |" in light  # 8 s over 4 pages
    assert "n/a" in rows[1]  # no confidence at all
    assert "headers and footers" in table


def test_write_csv_round_trips(tmp_path: Path) -> None:
    out = tmp_path / "reports" / "ocr.csv"
    E.write_csv([_result("light", "x", 0.0123456, None)], out)
    (row,) = csv.DictReader(out.open())
    assert row["level"] == "light" and row["cer"] == "0.01235"
    assert row["mean_confidence"] == ""


# --- parse_args and main ---------------------------------------------------------------


def test_parse_args_defaults_and_validation(tmp_path: Path) -> None:
    args = E.parse_args(["--scans", str(tmp_path), "--out", "r.csv"])
    assert args.hypotheses_dir is None  # off unless asked for
    assert (args.dpi, args.psm, args.levels, args.limit) == (300, 3, list(E.LEVELS), None)
    for bad in (["--dpi", "20"], ["--psm", "14"], ["--limit", "0"], ["--levels", "extreme"]):
        with pytest.raises(SystemExit):
            E.parse_args(["--scans", str(tmp_path), "--out", "r.csv", *bad])
    with pytest.raises(SystemExit):
        E.parse_args(["--scans", str(tmp_path / "missing"), "--out", "r.csv"])


def test_main_without_scans_fails(tmp_path: Path) -> None:
    assert E.main(["--scans", str(tmp_path), "--out", str(tmp_path / "r.csv")]) == 1
    assert not (tmp_path / "r.csv").exists()


@needs_tesseract
def test_evaluate_scan_scores_a_clean_scan(tmp_path: Path) -> None:
    pdf = tmp_path / "light" / "deal.pdf"
    _scan(pdf, GROUND_TRUTH)
    txt = pdf.with_suffix(".txt")
    txt.write_text("\f".join(GROUND_TRUTH))

    result = E.evaluate_scan("light", pdf, txt, 300, 3, tmp_path / "hyp")

    assert (result.level, result.name, result.pages) == ("light", "deal", 2)
    assert result.cer < 0.03 and result.wer < 0.1
    assert result.mean_confidence is not None and result.mean_confidence > 0.8
    assert result.seconds > 0
    written = (tmp_path / "hyp" / "deal_light_hypothesis.txt").read_text()
    pages = written.rstrip("\n").split("\f")
    assert len(pages) == 2  # form feed between pages, like the ground truth
    assert E.character_error_rate("\n".join(GROUND_TRUTH), "\n".join(pages)) == result.cer


@needs_tesseract
def test_main_writes_report_and_honours_levels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for level in ("light", "heavy"):
        pdf = tmp_path / "scans" / level / "deal.pdf"
        _scan(pdf, GROUND_TRUTH[:1])
        pdf.with_suffix(".txt").write_text(GROUND_TRUTH[0])
    out = tmp_path / "ocr.csv"

    hyp = tmp_path / "hyp"
    code = E.main(
        [
            "--scans",
            str(tmp_path / "scans"),
            "--out",
            str(out),
            "--levels",
            "light",
            "--hypotheses-dir",
            str(hyp),
        ]
    )

    assert code == 0
    assert [r["level"] for r in csv.DictReader(out.open())] == ["light"]
    assert "| light | 1 | 1 |" in capsys.readouterr().out
    assert [f.name for f in hyp.iterdir()] == ["deal_light_hypothesis.txt"]  # heavy not run


def test_main_survives_a_broken_scan(tmp_path: Path) -> None:
    (tmp_path / "light").mkdir()
    (tmp_path / "light" / "bad.pdf").write_bytes(b"not a pdf")
    (tmp_path / "light" / "bad.txt").write_text("x")
    assert E.main(["--scans", str(tmp_path), "--out", str(tmp_path / "r.csv")]) == 1


def test_evaluate_scan_raises_both_ocr_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service uses min(ocr.timeout_seconds, limits.max_seconds_per_page)."""
    seen: list[object] = []

    class Stop(Exception):
        pass

    def fake_init(self: object, config: object) -> None:
        seen.append(config)
        raise Stop

    monkeypatch.setattr(E.IngestionService, "__init__", fake_init)
    with pytest.raises(Stop):
        E.evaluate_scan("light", tmp_path / "a.pdf", tmp_path / "a.txt", 200, 6)
    (config,) = seen
    assert config.ocr.timeout_seconds == E.PAGE_TIMEOUT_SECONDS  # type: ignore[attr-defined]
    assert config.limits.max_seconds_per_page == E.PAGE_TIMEOUT_SECONDS  # type: ignore[attr-defined]
    assert (config.ocr.dpi, config.ocr.psm) == (200, 6)  # type: ignore[attr-defined]
    assert config.force_method == E.ExtractionMethod.OCR  # type: ignore[attr-defined]
