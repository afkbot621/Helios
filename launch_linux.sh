#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -x "$ROOT_DIR/dist/helios/helios" ]; then
  exec "$ROOT_DIR/dist/helios/helios" "$@"
fi

VENV_DIR="$ROOT_DIR/.venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[Helios] Creating isolated Python virtual environment..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install -r requirements.txt
  "$VENV_DIR/bin/pip" install --no-deps -e .
fi

if [ ! -f "$ROOT_DIR/src/helios/engine/_fast_kernels.so" ] && command -v cc >/dev/null 2>&1; then
  echo "[Helios] Building optional C acceleration kernel..."
  cc -O3 -shared -fPIC "$ROOT_DIR/src/helios/engine/_fast_kernels.c" -o "$ROOT_DIR/src/helios/engine/_fast_kernels.so" -lm || true
fi

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$VENV_DIR/bin/python" -m helios.app "$@"
