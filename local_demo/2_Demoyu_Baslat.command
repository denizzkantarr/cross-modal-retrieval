#!/bin/bash
# CENG 596 demo: starts the app offline and opens it in the browser (http://127.0.0.1:7860).
# Keep this window open during the presentation; close it to stop the app.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then echo "Run 1_Kurulum.command first."; read -r; exit 1; fi
.venv/bin/python app.py
