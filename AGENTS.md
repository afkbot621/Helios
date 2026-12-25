# AGENTS.md — Quick Guide for GitHub Copilot & Coding Agents

Read [`.github/copilot-instructions.md`](.github/copilot-instructions.md) for the full architecture map, invariants, and build commands.

## Repository Goal
This folder is the clean, publish-ready **`helios`** (`v0.2.0`, MIT) open-source repository — a native Linux, macOS, and Windows planetary, lunar, and solar lucky-imaging studio in 32-bit float.

## What Every Key Folder Contains
| Path | Purpose |
| :--- | :--- |
| `src/helios/engine/` | Pure NumPy/SciPy/OpenCV/C 32-bit float processing core |
| `src/helios/io/` | `SER v3`, `MP4/MOV/AVI`, `FITS`, `TIFF`, `RAW/DNG`, synthetic test data |
| `src/helios/ui/` | PySide6 darkroom UI, Observatory Slate theme, custom widgets & transparent SVG/PNG logo |
| `tests/` | 35 unit + offscreen UI tests (`test_engine.py`, `test_ui.py`) |
| `packaging/linux/` | `.deb`, `.rpm`, `AppImage`, and Arch `PKGBUILD` builders |
| `docs/images/` | GitHub banner (`github_banner.png`), transparent logos, and 10 cropped macOS screenshots |
| `build/` | Tracked transparent app icons only (`Helios.icns`, `Helios.ico`) |
| `.github/` | Copilot instructions, issue/PR templates, and cross-platform CI (`build.yml`) |

## Non-Negotiables
- Keep the name **`Helios`** everywhere (never `"Helios Astro Studio"`).
- Keep zero third-party copyrighted/trademarked software names in UI, docs, and screenshots.
- Keep `Auto-Analyze` **OFF by default** on capture load, no prebuilt look recipes, and transparent logo everywhere.
- Keep `horizontalScrollBar().maximum() == 0` across all 8 views (`Std`/`Pro`, Stages 1–4) and `35/35` tests green (`QT_QPA_PLATFORM=offscreen pytest -v`).
- Never commit `samples/`, `.ser`, `.avi`, `.fits`, `.tif`/`.tiff`, `dist/`, `dist_win/`, `.venv/`, or compiled binaries (`*.so`, `*.dll`, `*.dylib`, `*.lib`, `*.pdb`).

## Publishing Workflow
Follow [`GITHUB_PUBLISH_KIT.md`](GITHUB_PUBLISH_KIT.md) for the exact repo name (`helios`), description, topics, social preview image (`docs/images/github_banner.png`), `v0.2.0` release notes, SHA-256 checksums, and `git` / `gh` commands.
