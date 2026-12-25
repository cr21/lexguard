#https://claude.ai/artifact/Y7cG8y3aCzKGxDuF1eWD2D
Day 1 — 12 Dec 2026
Data: CUAD 510 / LEDGAR 80000 / ContractNLI 607 / EDGAR 30 / scans 30
Rarest CUAD categories: Source Code Escrow (13), Price Restrictions (15), Unlimited/All-You-Can-Eat-License (17), Affiliate License-Licensor (23), Most Favored Nation (28)


Day 2 - 20 Dec 2026


  ┌─────────────────────────────┬────────────────────────────────────────────────────────┐
  │          Threshold          │                  Question it answers                   │
  ├─────────────────────────────┼────────────────────────────────────────────────────────┤
  │ scan_image_coverage = 0.80  │ Is this page a picture? (a scan)                       │
  ├─────────────────────────────┼────────────────────────────────────────────────────────┤
  │ hybrid_image_coverage =     │ Does this page contain a picture large enough to hold  │
  │ 0.15                        │ text?                                                  │
  └─────────────────────────────┴────────────────────────────────────────────────────────┘

   scan_image_coverage = 0.80

  - Why not 1.0: a scanned page is one image, but it rarely covers exactly 100%. Scanners
    crop or add white borders, deskewing shifts it, and an A4 scan placed on a Letter page
    leaves gaps. Real scans land somewhere around 0.85–1.0, so 0.80 leaves headroom.
  - Why not 0.5: a page with a large chart covering 50–70% is a page with a picture, not a
    picture of a page. That page should go to HYBRID, not have everything re-OCR'd.
  - Why it's paired with char_count < 50: coverage alone isn't enough. A born-digital page
    can have a full-page background image (letterhead, watermark) under a perfectly good text
    layer. The character count is what separates "scan" from "decorated native page".

hybrid_image_coverage = 0.15

  - Size intuition: 15% of a Letter page is about 73,000 sq pt, roughly a 3.5″ × 3″ box.
    That's big enough to hold several lines of text: a pasted table, a stamped signature
    block, a screenshot of a clause.
  - What stays below it: logos, seals, signature scribbles and icons are typically 1–5% of
    the page and contain nothing worth OCR'ing. OCR costs roughly a second or more per page.
  - Why the largest image, not the total: twenty small icons can add up to 20% without any of
    them holding text.
  - Why lean low: a false HYBRID wastes some OCR time. A false NATIVE silently drops text in
    an image, and for contracts that could be a missed clause. The cheaper mistake is the
    extra OCR, so the threshold errs that way.

OCR evaluation (scripts/eval_ocr.py) - 22 Dec 2026

Command:
    uv run python scripts/eval_ocr.py --scans ../lexguard_data/data/synthetic/scans --out evals/reports/ocr_day02.csv

Setup: 30 synthetic scans (10 contracts x light/medium/heavy, 109 pages per level, 327 in all),
OCR forced on, 300 dpi, Tesseract --oem 1 --psm 3. CER/WER after normalize_for_eval
(whitespace collapsed, case and punctuation kept). OCR text includes headers and footers,
because the ground truth (the source PDF's native text) includes them. Confidence = mean
Tesseract word confidence, 0-1. Per-scan rows: evals/reports/ocr_day02.csv.

Summary by level

| level  | scans | pages | mean CER | mean WER | worst CER                        | mean confidence | s/page |
|--------|------:|------:|---------:|---------:|----------------------------------|----------------:|-------:|
| light  |    10 |   109 |    1.84% |    2.85% | 4.81% (cuad_service_paxmedica)   |           0.939 |   2.44 |
| medium |    10 |   109 |   18.85% |   62.65% | 33.59% (cuad_license_euromedia)  |           0.711 |   4.54 |
| heavy  |    10 |   109 |   43.23% |   63.23% | 68.81% (cuad_service_paxmedica)  |           0.583 |   2.52 |

All 30 scans (CER / WER / confidence)

| contract                           | pages | light                  | medium                  | heavy                   |
|------------------------------------|------:|------------------------|-------------------------|-------------------------|
| cuad_distributor_netgear           |     8 | 0.75% / 1.46% / 0.948  | 17.62% / 57.69% / 0.735 | 59.57% / 79.42% / 0.543 |
| cuad_license_euromedia             |    12 | 0.54% / 1.40% / 0.949  | 33.59% / 106.97% / 0.639 | 66.02% / 83.60% / 0.504 |
| cuad_reseller_healthcareintegrated |     5 | 4.22% / 6.66% / 0.939  | 14.34% / 49.50% / 0.734 | 32.26% / 55.07% / 0.539 |
| cuad_service_paxmedica             |     7 | 4.81% / 6.76% / 0.934  | 28.97% / 92.06% / 0.660 | 68.82% / 86.64% / 0.387 |
| cuad_supply_flotek                 |     6 | 0.39% / 1.12% / 0.945  | 23.43% / 75.44% / 0.652 | 49.59% / 80.08% / 0.455 |
| edgar_consulting_kimberlyclark     |    16 | 0.63% / 1.27% / 0.950  | 10.60% / 41.83% / 0.756 | 21.83% / 35.82% / 0.747 |
| edgar_credit_barneys               |    16 | 2.77% / 2.69% / 0.951  | 14.42% / 48.62% / 0.740 | 32.32% / 54.17% / 0.680 |
| edgar_employment_garan             |    11 | 2.51% / 3.34% / 0.954  | 11.82% / 42.81% / 0.772 | 34.85% / 52.48% / 0.709 |
| edgar_license_onconova             |    10 | 1.48% / 2.63% / 0.874  | 13.45% / 44.92% / 0.717 | 35.07% / 53.02% / 0.614 |
| edgar_supply_bakerhughes           |    18 | 0.33% / 1.21% / 0.945  | 20.24% / 66.64% / 0.708 | 31.97% / 52.00% / 0.652 |

What the numbers say

  1. Light scans are production-quality. CER is below 1% on 6 of the 10 contracts, and every
     one is under 5%. The slight blur, JPEG compression and rotations of up to about 0.8° that
     the light level adds are handled well; the deskew is working.
  2. Medium is limited by speckle noise, not blur. The degradation log shows the medium level
     adds about 2,300 dark specks per page plus reduced contrast (0.6x). The clue is WER being
     3-4 times CER, and above 100% on euromedia. That pattern means extra junk words rather
     than misread ones. Page 1 of netgear confirms it: the OCR output is full of tokens like
     "oe ° . .". The median-3 blur in preprocess is too weak to remove specks of that size.
  3. Heavy uses photocopy-style noise, and the CUAD contracts suffer most: 50-69% CER, against
     22-35% for EDGAR. A likely reason is that the CUAD source PDFs are already faxed or
     scanned copies, so this degradation compounds an existing one. Not verified yet.
  4. Confidence tracks quality, so it could decide which pages to send elsewhere.
     - Every scan with confidence >= 0.87 has CER under 5%.
     - Every scan with confidence below 0.66 has CER above 23%.
     - The page warning threshold LOW_OCR_CONFIDENCE = 0.6 only catches the very worst pages.
       A threshold of about 0.75 would also catch most of medium. The exceptions are the two
       EDGAR scans with confidence just over 0.75 (kimberlyclark heavy, garan medium), which
       still have 11-22% CER.





---
Questions

1. how to detect table which strategy works for what and which is not working
