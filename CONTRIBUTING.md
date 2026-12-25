# Contributing to Helios

Thanks for contributing!

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[raw,dev]"
```

## Running Tests

```bash
QT_QPA_PLATFORM=offscreen pytest -v
```

## Guidelines

- Keep `DarkroomSettings.wavelet_mode` defaulting to `"gaussian"` so classic 3-tap parity tests remain exact.
- Keep zero horizontal overflow (`horizontalScrollBar().maximum() == 0`) across both `Std` and `Pro` inspector modes on Stages 1–4.
- Never commit sample `.ser`, `.fits`, or `.tiff` captures (excluded in `.gitignore`).
- Include focused unit or UI tests for any engine or widget changes.
