#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export PICKS_DEMO=0
if [ ! -f private/serving/vectors.npz ]; then
  echo 'Dados locais ausentes. Consulte README.md antes de iniciar.'
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  for py in python3.11 "$HOME/.local/share/uv/python/cpython-3.11-macos-aarch64-none/bin/python3.11" python3.12; do
    if command -v "$py" >/dev/null; then
      "$py" -m venv .venv
      break
    fi
  done
fi
if [ ! -x .venv/bin/python ]; then
  echo 'Instale o Python 3.11 ou 3.12 para continuar.'
  exit 1
fi
if ! .venv/bin/python -c 'import streamlit, uvicorn, qdrant_client, jsonschema, httpx, fastapi, numpy' 2>/dev/null; then
  .venv/bin/python -m pip install -r requirements-ui.txt
fi
exec .venv/bin/python run_review.py
