# GitHub Copilot Instructions — Helios

Helios (`v0.2.0`, MIT License) is a cross-platform, 32-bit float **planetary, lunar, and solar lucky-imaging studio** built with Python, NumPy, SciPy, OpenCV, scikit-image, Astropy, PySide6, and 5 optional `-O3` native C acceleration kernels (`src/helios/engine/_fast_kernels.c`).

## Quick Architecture Map

- `src/helios/app.py` — Application entry point (`QApplication` setup, icon loading, main window launch; CLI script `helios`).
- `src/helios/engine/` — Pure 32-bit float mathematical core (no Qt imports):
  - `calibration.py` — Dark, Bias, Flat master frame calibration.
  - `detect.py` — Threshold detection, crescent limb fitting, stabilization, auto-frame & sky-margin crop.
  - `identify.py` — Target classification (`Jupiter`, `Saturn`, `Mars`, `Venus / Mercury`, `Lunar Surface`).
  - `quality.py` — Parallel sharpness scoring (`Modified Laplacian`, `Tenengrad`, `Brenner`, `FFT`) + optional brightness normalization.
  - `align_stack.py` — Multi-AP grid generation (adaptive multi-scale, close-to-edge), Winsorized sigma clipping, `Lucky Weight Power`, CMOS de-banding, Drizzle (`Off=1.0`, `1.5×`, `2.0×`, `3.0×`).
  - `postprocess.py` — `Octave` / `Edge-Aware` BayesShrink / `Gauss` / `Box` 6-layer wavelets, `Auto PSF` seeing estimator, `RL-TV` & `Wiener FFT` deconvolution, `JPEG/MP4` de-blocking, chroma/multi-scale/bilateral denoise, sub-pixel `RGB Align`, `SCNR`, `GHS / MTF / LHE`, PCHIP tone curve.
  - `channels.py` — `LRGB` / `IR-SynG-B` filter channel combiner.
  - `_fast_kernels.c` + `fast_kernels.py` — 5 native `-O3` C kernels (`atrous_3tap_f32`, `atrous_5tap_f32`, `drizzle_splat_f32`, `eaw_b3_f32`, `winsorized_stack_f32`) with automatic NumPy fallback.
- `src/helios/io/` — Capture and export I/O:
  - `ser.py` — Memory-mapped `SER v3` reader/writer (`MONO`, `BAYER_*`, `RGB`, `BGR`, 8/16-bit).
  - `media.py` — Streaming `MP4/MOV/AVI`, `FITS`, `16-bit TIFF`, `PNG/JPG`, DSLR `RAW/DNG` (`rawpy`).
  - `synthetic.py` — Deterministic test-frame generator for unit tests.
- `src/helios/ui/` — PySide6 darkroom UI ("Observatory Slate" theme):
  - `main_window.py` — 4-stage non-destructive workflow (`Ingest`, `Stack`, `Process`, `Color`) in `Std` and `Pro` modes.
  - `theme.py` — Centralized dark slate palette & QSS stylesheet (transparent `QWidget`/`QLabel`/`QCheckBox` inside cards).
  - `icons.py` & `assets/` — Transparent Helios blue-ringed planet emblem (`helios-astro.svg`, `helios-astro.png`) and UI chevrons.
  - `widgets/` — Custom high-precision widgets (`color_wheel.py`, `controls.py`, `histogram.py`, `quality_graph.py`, `sliders.py`, `stage_stepper.py`, `timeline.py`, `toggle.py`, `tone_curve.py`, `viewport.py`, `wavelet_eq.py`).
- `packaging/linux/` — Distro packagers (`make_deb_py.py`, `build_deb.sh`, `build_rpm.sh`, `build_appimage.sh`, `PKGBUILD`).
- `hooks/hook-astropy.py` — PyInstaller hook.
- `build/` — Tracked transparent release icons only (`Helios.icns`, `Helios.ico`); all other `build/*` artifacts are gitignored.
- `docs/images/` — GitHub banner (`github_banner.png`), transparent logos (`helios_logo.png`, `helios_logo.svg`), and 10 top-bar-free native macOS showcase screenshots (`01`–`10`).
- `tests/` — `test_engine.py` (34 math/pipeline/parity/packaging tests) and `test_ui.py` (PySide6 offscreen integration & overflow tests).
- `.github/workflows/build.yml` — Matrix CI building and testing macOS (`.app`), Windows (`.exe`), and Linux (`.tar.gz`, `.deb`, `.rpm`, `AppImage` with `xvfb-run`).

## Standing Rules & Invariants (Do Not Break)

1. **Product name is `Helios` everywhere** (UI titles, tooltips, metadata, FITS/TIFF `CREATOR`, specs, docs). Do not reintroduce `"Helios Astro Studio"`.
2. **Zero third-party copyrighted/trademarked astrophotography or photo-editor names** in UI labels, tooltips, menus, docs, banner, or screenshots. Keep feature naming descriptive and original.
3. **No prebuilt look recipes / baked-in presets.** Auto-prepare is measurement-based only.
4. **Instant manual-first loading:** Auto-analysis (`_chk_auto_quality` and target ID on drop) stays **OFF by default** so large captures open instantly.
5. **UI hygiene:**
   - Keep `horizontalScrollBar().maximum() == 0` across all 8 views (`Std` and `Pro`, Stages 1–4) under both native and fallback fonts.
   - Keep transparent backgrounds on `QWidget`, `QLabel`, `QCheckBox`, and `QRadioButton` so no dark boxes appear behind text inside cards.
   - Keep the transparent blue-ringed planet logo across open and closed app states (`Helios.icns`, `Helios.ico`, `helios-astro.svg`, `helios-astro.png`).
   - Keep `DarkroomSettings.wavelet_mode` defaulting to `"gaussian"` so classic 3-tap parity tests remain exact.
   - Keep Stage 2 Drizzle defaulting to `"Off"` (`drizzle_scale=1.0`), with `"1.5×"`, `"2.0×"`, `"3.0×"` options.
6. **Clean repository:** Never commit `samples/`, `.ser`, `.avi`, `.fits`, `.tif`/`.tiff`, `.venv/`, `dist/`, `dist_win/`, or compiled binaries (`*.so`, `*.dll`, `*.dylib`, `*.lib`, `*.pdb`). Keep `build/Helios.icns` and `build/Helios.ico` tracked.

## Common Commands

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[raw,dev]"

# Compile optional native -O3 C kernel (macOS / Linux)
cc -O3 -shared -fPIC src/helios/engine/_fast_kernels.c -o src/helios/engine/_fast_kernels.so -lm

# Run full test suite (35 tests)
QT_QPA_PLATFORM=offscreen pytest -v

# Launch from source
helios

# Standalone builds
pyinstaller --clean --noconfirm HeliosAstro.spec          # macOS -> dist/Helios.app
pyinstaller --clean --noconfirm HeliosAstro_Windows.spec  # Windows -> dist/Helios/Helios.exe
./build_linux.sh                                          # Linux -> dist/helios/helios
bash packaging/linux/build_deb.sh dist/helios dist_linux_pkgs
bash packaging/linux/build_rpm.sh dist/helios dist_linux_pkgs
bash packaging/linux/build_appimage.sh dist/helios dist_linux_pkgs
```

## GitHub Repository Setup Checklist

When helping initialize or configure this GitHub repository, use `GITHUB_PUBLISH_KIT.md`:
- Repo name: `helios` (public, MIT License)
- Social preview image: `docs/images/github_banner.png` (`1280×640`)
- Topics and exact `v0.2.0` release notes + SHA-256 checksums: see `GITHUB_PUBLISH_KIT.md`
- Attach the 4 release binaries from `~/Desktop/Helios-Builds/` to Release `v0.2.0`
- Tagging `v0.2.0` triggers `.github/workflows/build.yml` across macOS, Windows, and Linux.

## Known Minor Edge Cases (Good First Fixes)

- `src/helios/engine/identify.py`: A monochrome full-disc Moon (`full_moon_2010.jpg`) can trigger `Jupiter` because lunar maria produce directional anisotropy (`~4.75×`). Adding a `chroma < 0.03 && crater_tex > 0.25` guard fixes full-disc monochrome Moon detection without affecting Jupiter.
- `src/helios/ui/widgets/color_wheel.py`: Displayed wheel readout can differ by `±0.01` from the R/G/B gain sliders directly below it due to inverse-projection rounding.
