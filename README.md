<p align="center">
  <img src="docs/images/github_banner.png" alt="Helios — Planetary, Lunar & Solar Lucky-Imaging Studio" width="100%" />
</p>

<div align="center">
  <p><strong>One calm, non-destructive darkroom for planetary, lunar, and solar lucky imaging — native on Linux, macOS, and Windows.</strong></p>
  <p>
    <a href="https://github.com/afkbot621/Helios/releases/tag/v0.2.0"><img alt="Release: v0.2.0" src="https://img.shields.io/badge/release-v0.2.0-3B82F6?style=flat-square" /></a>
    <img alt="Platform: Linux | macOS | Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-5288DF?style=flat-square" />
    <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22C55E?style=flat-square" />
    <img alt="Python: 3.9+" src="https://img.shields.io/badge/python-3.9%2B-64748B?style=flat-square" />
  </p>
  <p>
    <a href="https://github.com/afkbot621/Helios/releases/tag/v0.2.0"><strong>Download v0.2.0</strong></a>
    &nbsp;·&nbsp; <a href="#real-data-results">Results</a>
    &nbsp;·&nbsp; <a href="#the-darkroom">Workspace</a>
    &nbsp;·&nbsp; <a href="#quickstart">Quickstart</a>
    &nbsp;·&nbsp; <a href="#benchmarks">Benchmarks</a>
  </p>
</div>

Helios replaces fragmented lucky-imaging chains with a single `32-bit float` pipeline — from raw captures through 16-bit export. Zero compatibility layers, zero telemetry, and optional `-O3` native C kernels for Linux, macOS, and Windows.

---

## Real-Data Results

| ![Saturn Before and After](docs/images/showcase_saturn.png) | ![Jupiter Before and After](docs/images/showcase_jupiter.png) | ![Lunar Terminator Before and After](docs/images/showcase_lunar.png) |
| :---: | :---: | :---: |
| **Saturn** · `ZWO ASI120MC`<br/><sub>600 frames · `10.2 px` dispersion aligned · `0.00%` clip</sub> | **Jupiter** · `ZWO ASI385MC`<br/><sub>27 frames · green cast removed · clean belts</sub> | **Lunar Terminator** · `2592×2048`<br/><sub>Edge-Aware wavelets on crater rims & rilles</sub> |

---

## The Darkroom

<p align="center">
  <img src="docs/images/showcase_app.png" alt="Helios native darkroom workspace showing Stage 3 Process with split comparison" width="100%" />
</p>

Start calm in **`Std`** mode, or flip to **`Pro`** to unlock deconvolution, masks, and deep stacking controls. Large clips open instantly with no forced auto-analysis.

<details>
<summary><strong>More screenshots</strong> — Stacking AP mesh, Wavelets, RGB Align, Color Wheel &amp; Welcome</summary>

<br/>

| Quality & Multi-AP Stacking (Saturn) | Wavelet EQ & Cleanup |
| :---: | :---: |
| ![Stage 2 — Quality curve and multi-scale AP mesh on Saturn](docs/images/02_stacking_ap_mesh.png) | ![Stage 3 — Wavelet EQ, L1-L6 cards, and Noise & Compression Cleanup](docs/images/03_wavelets_cleanup.png) |

| Sub-Pixel RGB Align | 2-Up Compare & Color Balance Wheel |
| :---: | :---: |
| ![Stage 4 — RGB Align directional nudge pads](docs/images/04_color_rgb_align.png) | ![Side-by-side 2-Up comparison and Color Balance Wheel](docs/images/05_compare_2up.png) |

| Jupiter AP Mesh (`315 APs`) | Lunar Anchor FFT (`992 APs`) |
| :---: | :---: |
| ![Real ASI385MC Jupiter Quality Curve and 315 APs](docs/images/07_jupiter_ap_mesh.png) | ![Lunar Terminator Surface Anchor FFT and 992 APs](docs/images/09_lunar_ap_mesh.png) |

<p align="center">
  <img src="docs/images/06_empty_welcome.png" alt="Helios Empty Welcome Workspace" width="90%" />
</p>

</details>

---

## 4-Stage Pipeline

| Stage | Key Capabilities |
| :--- | :--- |
| **1 · Ingest** | Memory-mapped `SER v3`, `MP4/MOV/AVI`, `FITS`, `16-bit TIFF`, `PNG/JPG`, camera `RAW/DNG`; Dark/Bias/Flat masters; Auto-Frame & Crop; clip join & `LRGB` combiner |
| **2 · Stack** | Parallel `Modified Laplacian`, `Tenengrad`, `Brenner` & `FFT` scoring; adaptive multi-scale APs; Winsorized sigma clipping; tear rejection; **`Off` / `1.5×` / `2.0×` / `3.0×` Drizzle** |
| **3 · Process** | Measurement-based Auto Prepare; 4 wavelet modes (`Octave`, `Edge-Aware` BayesShrink, `Gauss`, `Box`); `Auto PSF`; `RL-TV` & `Wiener FFT` deconvolution; `JPEG/MP4` de-blocking & chroma denoise |
| **4 · Color** | Sub-pixel `RGB Align` (`±12 px`); HSV **Color Balance Wheel** (`Shift` = `0.25×` fine control, live readout); `SCNR`; `GHS / MTF / LHE`; PCHIP tone curve; `16-bit TIFF / PNG / FITS` export |

---

## Downloads

Pre-built binaries are available on the [**v0.2.0 Release page**](https://github.com/afkbot621/Helios/releases/tag/v0.2.0):

| Platform | Download | Notes |
| :--- | :--- | :--- |
| **Linux** (`amd64` / `x86_64`) | `helios_0.2.0_amd64.deb` · `Helios-0.2.0-Linux-x86_64.tar.gz` | `sudo apt install ./helios_0.2.0_amd64.deb && helios` (or `./launch_linux.sh`) |
| **macOS** (`x86_64`, Rosetta 2) | `Helios-0.2.0-macOS-x86_64.dmg` | Ad-hoc signed — right-click → Open on first launch |
| **Windows** (`x64`) | `Helios-0.2.0-Windows-x64.zip` | Extract folder and run `Helios.exe` (keep `_internal/` alongside) |

Arch Linux `PKGBUILD` and distro packaging scripts (`deb`, `rpm`, `AppImage`) are included in [`packaging/linux/`](packaging/linux/).

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[raw,dev]"
helios
```

Optional `-O3` native C acceleration kernel (Linux / macOS; automatic NumPy fallback if skipped):

```bash
cc -O3 -shared -fPIC src/helios/engine/_fast_kernels.c -o src/helios/engine/_fast_kernels.so -lm
```

Cross-platform builds for Linux, macOS, and Windows run in [`.github/workflows/build.yml`](.github/workflows/build.yml).

---

## Benchmarks

Measured on real 8-bit Bayer `ZWO ASI120MC` Saturn capture (`640×480`, **600 frames**, `10.2 px` dispersion):

| Benchmark | Result |
| :--- | :--- |
| 120-frame stack (`keep 40%`, `40 px` AP, `Drizzle 1.5×` → `720×960`) | **11.38 s** (`read 4.13 s` · `quality 1.06 s` · `stack 6.20 s`) |
| 6-layer `Octave` starlet (`720×816`, native C vs Python) | **374.6 ms** vs `445.7 ms` (`max_diff = 3.46e-06`) |
| 6-layer `Edge-Aware` BayesShrink (`720×816`, native C vs Python) | **430.3 ms** vs `578.3 ms` (`max_diff = 4.66e-05`) |
| RGB dispersion correction & highlight clipping | `R(-0.85, -4.50)` `B(+1.10, +5.70)` px · **`0.00%`** clip |

Run the test suite (**35 tests** passing on macOS & Windows):

```bash
QT_QPA_PLATFORM=offscreen pytest -v
```

---

## Keyboard Shortcuts

| Key | Action | Key | Action |
| :--- | :--- | :--- | :--- |
| `Space` | Play / Pause capture | `F` / `1` | Fit viewport / 100% |
| `S` | Toggle Before / After split | `⌘1–4` / `Ctrl+1–4` | Switch Stages 1–4 |
| `L` | Toggle 3.5× pixel loupe | `⌘Z` / `⌘⇧Z` | Undo / Redo edit |
| `\` | Flash raw Before image | `⌘S` / `⌘E` | Save / Export 16-bit |
| `G` | Toggle AP grid | | |

---

## Contributing & License

Contributions, bug reports, and test captures are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

Released under the [MIT License](LICENSE).
