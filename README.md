<p align="center">
  <img src="docs/images/github_banner.png" alt="Helios — Planetary, Lunar & Solar Lucky-Imaging Studio" width="100%" />
</p>

<div align="center">
  <img src="docs/images/helios_logo.png" alt="Helios" width="64" height="64" />
  <h1>Helios</h1>
  <p><strong>Modern, cross-platform planetary, lunar, and solar lucky-imaging studio for Linux, macOS, and Windows.</strong></p>
  <p>
    <img alt="Platform: Linux | macOS | Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-5288DF?style=flat-square" />
    <img alt="Version: 0.2.0" src="https://img.shields.io/badge/version-0.2.0-3B82F6?style=flat-square" />
    <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22C55E?style=flat-square" />
    <img alt="Python: 3.9+" src="https://img.shields.io/badge/python-3.9%2B-64748B?style=flat-square" />
  </p>
</div>

<p align="center">
  <img src="docs/images/01_hero_split.png" alt="Helios — Real ASI120MC Saturn Split Comparison" width="100%" />
</p>

Helios replaces fragmented, Windows-only lucky-imaging chains with **one cohesive, non-destructive darkroom** designed from the ground up to run **natively on Linux and macOS** as well as Windows — with zero compatibility layers, zero telemetry, and full `32-bit float` internal precision from raw frames through 16-bit export.

Powered by Python, NumPy, SciPy, OpenCV, scikit-image, Astropy, PySide6, and optional `-O3` **native C acceleration kernels** (`_fast_kernels.c`) for Linux, macOS, and Windows.

---

## Feature Showcase

| Stacking & Seeing Quality Analysis | Side-by-Side 2-Up Detail Recovery |
| :---: | :---: |
| ![Stage 2 — Quality curve and multi-scale AP mesh on Saturn](docs/images/02_stacking_ap_mesh.png) | ![Side-by-side 2-Up raw vs processed Saturn comparison](docs/images/05_compare_2up.png) |
| Real-time frame sharpness ranking (`Modified Laplacian`, `Tenengrad`, `Brenner`, `FFT`) with interactive cutoff, adaptive multi-scale Alignment Points, and explicit **No Drizzle (`Off`)** or `1.5× / 2.0× / 3.0×` Drizzle. | Dramatic real-data recovery on `ZWO ASI120MC` Saturn: atmospheric dispersion aligned, golden globe banding restored, Cassini division crisp, `0.00%` highlight clipping, balanced with the precision Color Balance Wheel. |

| Multi-Octave & Edge-Aware Wavelets + Cleanup | Sub-Pixel RGB Align & Color Balance |
| :---: | :---: |
| ![Stage 3 — Wavelet EQ, L1-L6 cards, and Noise & Compression Cleanup](docs/images/03_wavelets_cleanup.png) | ![Stage 4 — RGB Align directional nudge pads and Color Balance wheel](docs/images/04_color_rgb_align.png) |
| 6-layer `Octave`, range-weighted `Edge-Aware` BayesShrink (suppresses limb halos), `Gauss`, and `Box` modes plus `JPEG / MP4` de-blocking & denoise. | `±12 px` sub-pixel atmospheric dispersion correction with precision directional pads, upgraded HSV Color Balance Wheel (`Shift` = `0.25×` fine control, axis micro-ticks, live readout), `SCNR`, `GHS / MTF`, and PCHIP tone curve. |

### Jupiter & Lunar Showcases

| Real `ZWO ASI385MC` Jupiter — Split Recovery | Real `ZWO ASI385MC` Jupiter — AP Mesh & Seeing |
| :---: | :---: |
| ![Real ASI385MC Jupiter Before/After Split](docs/images/08_jupiter_split.png) | ![Real ASI385MC Jupiter Quality Curve and 315 APs](docs/images/07_jupiter_ap_mesh.png) |
| 27 raw `448×448` (`92 fps`) Jupiter frames stacked (`No Drizzle`), denoised at `L1 = 0.00 / Dn = 0.95` with mid-band Edge-Aware wavelets & gentle RL-TV — clean cream/ochre belts from raw green cast (`0.00%` clip). | Automatic `Jupiter • 96%` target ID, seeing quality curve (`Best frame #11`), and `315` adaptive multi-scale Alignment Points. |

| Lunar Surface — Anchor FFT & 992 APs | Lunar Terminator — Edge-Aware Wavelets |
| :---: | :---: |
| ![Lunar Terminator Surface Anchor FFT and 992 APs](docs/images/09_lunar_ap_mesh.png) | ![Lunar Terminator Edge-Aware Wavelets Split](docs/images/10_lunar_wavelets_split.png) |
| Real `2592×2048` lunar terminator capture (Aristarchus & Vallis Schröteri): automatic `Lunar Surface • 94%` ID, `Anchor [01]` FFT tracking box, and `992` local APs. | Side-by-side split sharpening highlighting crater rims, terraces, and rilles with `L1–L6` Edge-Aware BayesShrink wavelets (`0.26%` clip). |

<p align="center">
  <img src="docs/images/06_empty_welcome.png" alt="Helios Observatory Slate Workspace" width="90%" />
</p>

---

## Why Helios?

- **Built natively for Linux & macOS (plus Windows):** No virtualization or compatibility layers needed. Ships with 5 native `-O3` C kernels for macOS (`Mach-O`), Linux (`ELF x86-64`, `glibc 2.17+`), and Windows (`PE32+ DLL`), with automatic bit-exact pure-Python/NumPy fallback.
- **Complete 4-stage non-destructive workflow:**
  1. **Ingest & Pre-Process (Instant Load — No Forced Auto-Analysis):** Memory-mapped `SER v3` (`MONO`, `BAYER_*`, `RGB`, `BGR`), `MP4/MOV/AVI`, `FITS`, `16-bit TIFF`, `PNG/JPG`, and DSLR `RAW/DNG` (via `rawpy`). Auto-analysis is **off by default** so huge clips load instantaneously — run target ID, quality scoring, or stabilization only when you click. Includes `Dark`/`Bias`/`Flat` masters, `Auto-Frame & Crop`, color interpolation, mono conversion, clip joining, target threshold preview, and `LRGB / IR-SynG-B` filter combiner.
  2. **Quality & Multi-AP Stacking:** Multi-core parallel `Modified Laplacian`, `Tenengrad`, `Brenner`, and `FFT` sharpness ranking with optional brightness normalization (for passing clouds), interactive seeing cutoff, adaptive multi-scale & close-to-edge AP placement, manual AP editing, `Lucky Weight Power`, Winsorized sigma clipping, CMOS banding filter, tear-artifact rejection, and **`Off` (No Drizzle) / `1.5×` / `2.0×` / `3.0×` Drizzle**.
  3. **Wavelets, Deconvolution & Cleanup:** One-click measurement-based **Auto Prepare** (no baked-in look presets), 4 wavelet modes (**`Octave`**, range-weighted **`Edge-Aware`** BayesShrink, **`Gauss`**, **`Box`**), interactive 6-band Wavelet EQ synced with `L1–L6` cards, `Save / Load Scheme` JSON roundtrip, **`Auto PSF`** limb seeing estimator, **Total Variation regularized `RL-TV`** & `Wiener FFT` deconvolution, `De-Block (JPEG / MP4)`, `Chroma Denoise`, `Multi-Scale Denoise`, `Unsharp Mask`, and `Highlight Compression`.
  4. **Color, Tone & Inspection:** Sub-pixel `RGB Align` (`±12 px`), upgraded anti-aliased **`Color Balance Wheel`** (colored `R/Y/G/C/B/M` micro-ticks, concentric saturation rings, `Shift`-drag `0.25×` fine control, live drag readout, double-click / right-click reset), `SCNR`, `Color Mixing`, `GHS / MTF / LHE`, PCHIP tone curve, resize, `16-bit TIFF / PNG / FITS` export, **`Split` curtain**, **`2-Up`**, **Flash Before (`\`)**, **`3.5×` optical pixel Loupe (`L`)**, clipping blinkies, and live RGB/Log/Parade histogram scope.
- **Standard & Pro Modes:** Start calm in `Std` mode; switch to `Pro` to expose deconvolution, masks, background modeling, highlight compression, and deep stacking parameters — all with zero horizontal scrollbar overflow across OS font metrics.

---

## Measured Real-Data Benchmarks

Tested on real 8-bit Bayer `ZWO ASI120MC` Saturn capture (`640×480`, **600 frames**, `10.2 px` atmospheric RGB dispersion):

| Benchmark | Result |
| :--- | :--- |
| 120-frame stack (`keep 40%`, `40 px` AP, `Drizzle 1.5×` → `720×960`) | **11.38 s** total (`read 4.13 s`, `quality 1.06 s`, `stack 6.20 s`) |
| 6-layer `Octave` starlet (`720×816`, native C vs Python) | **374.6 ms** vs `445.7 ms` (`max_diff = 3.46e-06`) |
| 6-layer `Edge-Aware` BayesShrink (`720×816`, native C vs Python) | **430.3 ms** vs `578.3 ms` (`max_diff = 4.66e-05`) |
| Real Saturn dispersion correction (`Auto Prepare` → `RGB Align`) | `R(-0.85, -4.50) px`, `B(+1.10, +5.70) px` (`10.2 px` fixed) |
| Processed highlight clipping | **`0.00%`** (`max = 0.8707`) |

---

## Quickstart & Native Builds

### Run from Source (Linux / macOS / Windows)

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[raw,dev]"
helios
```

### Platform Launchers & Standalone Builds

| Platform | Run Directly | Build Standalone Bundle |
| :--- | :--- | :--- |
| **Linux** (`amd64` / `x86_64`) | `sudo apt install ./helios_0.2.0_amd64.deb && helios` or `./launch_linux.sh` | `./build_linux.sh` + `packaging/linux/` (`.deb`, `.rpm`, `AppImage`, `PKGBUILD`) |
| **macOS** (`x86_64`, Rosetta 2 on Apple Silicon) | `open "/Applications/Helios.app"` | `pyinstaller --clean --noconfirm HeliosAstro.spec` |
| **Windows** (`x64`) | `launch_windows.bat` | `build_windows.bat` → `dist\Helios\Helios.exe` |

Linux desktop integration is included via `helios-astro.desktop` and transparent vector/PNG icons (`docs/images/helios_logo.svg`, `src/helios/ui/assets/helios-astro.svg` & `.png`).

To compile the optional native C `-O3` acceleration kernel manually on Linux or macOS:

```bash
cc -O3 -shared -fPIC src/helios/engine/_fast_kernels.c -o src/helios/engine/_fast_kernels.so -lm
```

Automated cross-platform builds for **Linux, macOS, and Windows** run via GitHub Actions in [.github/workflows/build.yml](.github/workflows/build.yml).

---

## Verification & Tests

```bash
QT_QPA_PLATFORM=offscreen pytest -v
```

35 automated tests covering `SER v3` I/O, calibration masters, crescent limb fitting, target classification, parallel sharpness metrics, brightness-normalized ranking, multi-AP stacking, `Lucky Weight Power`, Drizzle (`Off` / `1.5×` / `2.0×` / `3.0×`), Winsorized sigma clipping, `JPEG/MP4` de-blocking, `Octave` / `Edge-Aware` BayesShrink / `Gauss` / `Box` wavelets, `Auto PSF`, `RL-TV` deconvolution, `RGB Align`, cross-platform fallback parity, and full PySide6 UI integration (verified with zero auto-analysis on load and zero horizontal overflow across all 8 views).

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause capture playback |
| `S` | Toggle Before / After split curtain |
| `L` | Toggle 3.5× optical inspection loupe |
| `\` | Flash raw Before image |
| `G` | Toggle Alignment Point grid |
| `F` / `1` | Fit viewport / Zoom 100% |
| `⌘1–4` / `Ctrl+1–4` | Switch Stages 1–4 |
| `⌘Z` / `⌘⇧Z` | Undo / Redo darkroom edit |
| `⌘S` / `⌘E` | Save project / Export 16-bit master |

---

## Contributing & License

Contributions, bug reports, and test captures across different cameras/optics/Linux distros are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

Released under the [MIT License](LICENSE).
