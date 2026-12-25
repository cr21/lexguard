# Test fixtures that are committed (not generated)

## docling_fee_schedule.json

Docling needs PyTorch, which has no wheels for Intel Macs, so the adapter's conversion
code is tested against Docling's exported JSON instead of running Docling in every test.

Create it once on Colab:

1. Run the test suite locally once so the `fee_schedule_pdf` fixture is generated, or
   build it with the same helper from `tests/conftest.py` in a notebook cell. Upload the
   PDF to Colab.
2. Install `docling` on Colab and convert the PDF with table structure on (TableFormer
   "accurate") and OCR off.
3. Save `result.document.export_to_dict()` as JSON with `indent=1`.
4. Keep only what the tests need (the `pages`, `tables` and caption `texts` entries) so the
   file stays small, and commit it here.
5. Record the Docling version you used at the top of `test_docling_adapter.py`; regenerate
   the fixture when you upgrade Docling.
