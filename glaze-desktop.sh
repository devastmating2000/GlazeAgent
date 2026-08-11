#!/usr/bin/env bash
# Glaze Desktop — the agent in a window.
#
#     ./glaze-desktop.sh
#     ./glaze-desktop.sh ~/code/my-project
#
# Needs Node.js as well as Python: the window is an Electron shell that spawns
# the same agent the CLI runs. First run installs both sides and takes a few
# minutes; after that it opens.
set -euo pipefail

cd "$(dirname "$0")"

PYTHON=$(command -v python3 || command -v python || true)
if [[ -z "$PYTHON" ]]; then
  echo "✕ No Python found. Glaze needs Python 3.11 or newer." >&2
  exit 1
fi

exec "$PYTHON" scripts/launch.py desktop "$@"
