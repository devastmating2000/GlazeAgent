#!/usr/bin/env bash
# Set up a development environment for Glaze.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ ! -d .venv ]]; then
  echo "→ creating .venv"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "→ installing glaze with dev extras"
pip install --upgrade pip >/dev/null
pip install -e '.[dev,cli,http]'

echo "→ running the test suite"
pytest -q

cat <<'MSG'

Ready. Next:

  source .venv/bin/activate
  glaze doctor                       # see what works on this machine
  glaze --provider scripted          # chat with the offline backend

Optional capabilities:
  pip install -e '.[voice,stt,tts]'  # speech in and out
  pip install -e '.[vision]'         # screenshots and OCR
  pip install -e '.[desktop]'        # mouse and keyboard
  pip install -e '.[system]'         # richer system telemetry
MSG
