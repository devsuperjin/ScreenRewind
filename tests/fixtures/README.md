# Test fixtures

Fixtures are **generated at test time** (PIL-rendered synthetic screens) so the
repository contains no screenshots of a real desktop and no personal data:

- `tests/conftest.py` — deterministic mock embedding server and vector helper.
- `tests/e2e/test_real_ocr.py` — renders high-contrast text that real RapidOCR
  must read.
- `benchmarks/retrieval_accuracy.py` — renders terminal/code/CI/browser/PDF/
  diagram/file-manager style screens for retrieval-quality measurements.

If you add binary fixtures, they must be synthetic or fully anonymised, and must
not contain credentials, customer data or personal information.
