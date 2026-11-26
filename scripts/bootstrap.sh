#!/usr/bin/env bash
# Install/refresh Recall's Python environment and CLI entry point.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null 2>&1 || {
  echo "error: uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
}
[[ -f pyproject.toml ]] || { echo "error: run from the repository root" >&2; exit 1; }

echo "== syncing dependencies =="
uv sync --extra dev

echo "== initialising config and data directory =="
uv run recall init || echo "existing config kept (use 'recall init --force' to overwrite)"

echo "== environment check =="
uv run recall doctor || true

cat <<'EOF'

Installed. Next steps:
  1. review ~/.config/recall/config.yaml
  2. start the embedding server (server/launch.sh or server/compose.yaml)
  3. recall consent        # explicit screen-capture consent
  4. recall service start
  5. recall ui
EOF
