#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/.venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[Helios] Creating isolated Python virtual environment..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install -e ".[raw,dev]"
fi

if command -v cc >/dev/null 2>&1; then
  echo "[Helios] Compiling native C acceleration kernel (_fast_kernels.so)..."
  cc -O3 -shared -fPIC src/helios/engine/_fast_kernels.c -o src/helios/engine/_fast_kernels.so -lm
fi

echo "[Helios] Running tests..."
QT_QPA_PLATFORM=offscreen "$VENV_DIR/bin/pytest" -q

echo "[Helios] Building standalone Linux bundle..."
"$VENV_DIR/bin/pyinstaller" --clean --noconfirm HeliosAstro_Linux.spec
echo "[Helios] Done! Output: dist/helios/helios"
