#!/usr/bin/env bash
# Everything CI runs, locally.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "── ruff ────────────────────────────────────────────"
ruff check glaze tests || true

echo "── mypy ────────────────────────────────────────────"
mypy glaze || true

echo "── pytest ──────────────────────────────────────────"
pytest -q

echo "── import cost ─────────────────────────────────────"
python3 -X importtime -c "import glaze" 2>&1 | tail -3
