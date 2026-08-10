#!/usr/bin/env bash
# Show Glaze working with no API key, no model download and no audio stack.
set -euo pipefail

cd "$(dirname "$0")/.."
GLAZE=(python3 -m glaze --provider scripted --yes)

echo "══ what is installed ═══════════════════════════════"
"${GLAZE[@]}" skills

echo
echo "══ what it can do ══════════════════════════════════"
"${GLAZE[@]}" tools | head -25

echo
echo "══ a real task, offline ════════════════════════════"
"${GLAZE[@]}" run "what time is it?"

echo
echo "══ memory ══════════════════════════════════════════"
# The offline backend files this as a note rather than a keyed preference —
# picking the right memory kind is a judgement a real model makes.
"${GLAZE[@]}" run "remember that I prefer Firefox"
"${GLAZE[@]}" memory search "Firefox"

echo
echo "Configure a real model (glaze config init) to go further."
