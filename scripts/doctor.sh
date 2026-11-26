#!/usr/bin/env bash
# One-shot diagnostics: environment + ROCm + embedding server + database.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== recall doctor =="
uv run recall doctor || true

echo
echo "== rocm / gpu =="
if [[ -x server/check_rocm.sh ]]; then
  bash server/check_rocm.sh || true
fi

echo
echo "== embedding server smoke test =="
BASE_URL="${RECALL_EMBEDDING_BASE_URL:-http://127.0.0.1:8000/v1}"
if curl -fsS --max-time 3 "${BASE_URL%/v1}/health" >/dev/null 2>&1; then
  uv run python server/smoke_test.py --base-url "$BASE_URL" || true
else
  echo "NOT RUN: no embedding server at $BASE_URL"
fi

echo
echo "== service status =="
uv run recall service status || true
