# Changelog

All notable changes to **Helios** are documented in this file.

## [0.2.0] — 2026-12-25

### Added
- **Unified `Helios` Branding:** Renamed from earlier beta naming across UI, metadata, FITS/TIFF `CREATOR`, launchers, packaging specs, license, and documentation.
- **Transparent Brand Emblem:** Refined continuous tapered-ribbon blue planet logo (`docs/images/helios_logo.svg`, `helios_logo.png`, `build/Helios.icns`, 7-size `build/Helios.ico`) with full transparency in both open and closed app states.
- **No Drizzle (`Off`) Option:** Explicit `Off | 1.5× | 2.0× | 3.0×` Drizzle selector in Stage 2 (`Off` defaults to `drizzle_scale=1.0`).
- **Upgraded Color Balance Wheel:** Anti-aliased HSV/sRGB disc, recessed bezel, 6 colored `R/Y/G/C/B/M` micro-ticks, concentric saturation rings, hover/drag glow halo, live drag readout pill, `Shift`-drag `0.25×` fine control, and double-click / right-click reset.
- **Research-Backed Engine Upgrades:**
  - Parallel `ThreadPoolExecutor` quality scoring with optional brightness normalization (passing clouds).
  - `Lucky Weight Power` exponent for lucky-imaging frame weighting.
  - Range-weighted `Edge-Aware` BayesShrink 6-layer wavelets (suppresses bright limb halos).
  - `Auto PSF` limb seeing width estimator and Total Variation regularized `RL-TV` deconvolution.
  - 5 compiled `-O3` native C kernels (`atrous_3tap_f32`, `atrous_5tap_f32`, `drizzle_splat_f32`, `eaw_b3_f32`, `winsorized_stack_f32`) with automatic NumPy fallback.
- **Linux Distro Packaging & CI:** Added `packaging/linux/` (`make_deb_py.py`, `build_deb.sh`, `build_rpm.sh`, `build_appimage.sh`, `PKGBUILD`) and expanded `.github/workflows/build.yml` to build and test standalone macOS, Windows, and Linux packages (`.deb`, `.rpm`, `AppImage`, `.tar.gz`).
- **GitHub Visual Showcase & Copilot Setup:** Added `docs/images/github_banner.png` (`1280×640`), 10 top-bar-free native macOS screenshots covering Saturn, Jupiter (`ZWO ASI385MC`), and Lunar Surface (Aristarchus & Vallis Schröteri), `.github/copilot-instructions.md`, `AGENTS.md`, issue templates, PR template, and `GITHUB_PUBLISH_KIT.md`.

### Changed
- **Instant Manual-First Loading:** Auto-analysis and automatic target ID are disabled by default when dropping or opening captures so large clips load immediately.
- **Seamless Observatory Slate UI:** Scoped window background fills to top-level windows and set card labels/checkboxes to transparent, eliminating dark rectangular boxes behind text.
- **Zero Horizontal Overflow:** Tuned inspector spacing and responsive policies for `horizontalScrollBar().maximum() == 0` across `Std` and `Pro` modes (Stages 1–4) under both native and fallback OS fonts.
- **Removed Prebuilt Look Recipes & Third-Party Product Names:** Cleaned UI labels, tooltips, and documentation to descriptive, original terminology.

### Verified
- `35/35` automated tests passing on macOS and Windows Python 3.11 / PySide6 6.8.3 (Wine `11.21`).
- Windows `Helios.exe` PE32+ bundle + 5-kernel `_fast_kernels.dll` verified under Wine `11.21`.
- Debian/Ubuntu `helios_0.2.0_amd64.deb` verified structurally (`ar`, `DEBIAN/control`, 73/73 MD5 checksums, ELF64 x86-64 5-kernel `_fast_kernels.so`) and booted cleanly from extracted payload (`STAGE_1..4_HSCROLL=0`).
