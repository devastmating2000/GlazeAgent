#!/usr/bin/env bash
# Glaze in the terminal.
#
#     ./glaze-cli.sh            chat
#     ./glaze-cli.sh doctor     see what works on this machine
#     ./glaze-cli.sh tools      list every tool
#
# First run makes a .venv and installs Glaze into it. After that it just starts.
set -euo pipefail

cd "$(dirname "$0")"

# python3 on macOS and most Linux; python where that is the only name.
PYTHON=$(command -v python3 || command -v python || true)
if [[ -z "$PYTHON" ]]; then
  echo "✕ No Python found. Glaze needs Python 3.11 or newer." >&2
  exit 1
fi

exec "$PYTHON" scripts/launch.py cli "$@"
