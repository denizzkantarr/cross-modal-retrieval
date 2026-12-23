#!/bin/bash
# CENG 596 demo: one-time setup (needs internet, ~10 min). Creates .venv, installs packages,
# downloads the 1,000 images and both models, and pre-computes all embeddings.
cd "$(dirname "$0")" || exit 1
set -e
echo "=== CENG 596 demo setup ==="
if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then UV="$HOME/.local/bin/uv"
else
  echo "Installing uv (Python package manager) ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi
"$UV" venv --python 3.11 .venv
"$UV" pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python prepare.py
echo ""
echo "=== Setup finished. Close this window and double-click 2_Demoyu_Baslat.command ==="
read -r -p "Press Enter to close..."
