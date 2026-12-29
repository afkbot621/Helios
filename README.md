<p align="center">
  <img src="docs/images/github_banner.png" alt="Helios — Planetary, Lunar & Solar Lucky-Imaging Studio" width="100%" />
</p>

<div align="center">
  <p><strong>A clean, native astrophotography studio for Linux, macOS, and Windows.</strong></p>
  <p>
    <a href="https://github.com/afkbot621/Helios/releases/tag/v0.2.0"><img alt="Release: v0.2.0" src="https://img.shields.io/badge/release-v0.2.0-3B82F6?style=flat-square" /></a>
    <img alt="Platform: Linux | macOS | Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-5288DF?style=flat-square" />
    <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22C55E?style=flat-square" />
    <img alt="Python: 3.9+" src="https://img.shields.io/badge/python-3.9%2B-64748B?style=flat-square" />
  </p>
  <p>
    <a href="https://github.com/afkbot621/Helios/releases/tag/v0.2.0"><strong>Download v0.2.0</strong></a>
    &nbsp;·&nbsp; <a href="#showcase">Showcase</a>
    &nbsp;·&nbsp; <a href="#how-it-works">How It Works</a>
    &nbsp;·&nbsp; <a href="#quickstart">Quickstart</a>
  </p>
</div>

<br/>

Helios brings planetary, lunar, and solar stacking, sharpening, and color editing together into **one calm, non-destructive workspace**. Everything runs natively on your desktop in full `32-bit float` quality — no extra apps, no compatibility layers, no telemetry.

<p align="center">
  <img src="docs/images/01_hero_split.png" alt="Helios — Real Saturn Before and After Split" width="100%" />
  <br/>
  <sub>Real <em>ZWO ASI120MC</em> Saturn capture — raw stack on the left, finished edit on the right.</sub>
</p>

---

## Showcase

### Stack & Compare

| ![Quality curve and multi-scale AP mesh on Saturn](docs/images/02_stacking_ap_mesh.png) | ![Side-by-side raw vs processed Saturn comparison](docs/images/05_compare_2up.png) |
| :---: | :---: |
| **Quality & Alignment Points**<br/><sub>Rank every frame and pick only the sharpest moments.</sub> | **Side-by-Side Comparison**<br/><sub>Review your raw stack right next to the finished planet.</sub> |

### Sharpen & Color

| ![Wavelet EQ and noise cleanup panel](docs/images/03_wavelets_cleanup.png) | ![RGB Align and Color Balance panel](docs/images/04_color_rgb_align.png) |
| :---: | :---: |
| **Wavelets & Cleanup**<br/><sub>Bring out fine surface detail while keeping noise and halos down.</sub> | **RGB Align & Color Balance**<br/><sub>Remove color fringing and fine-tune natural tones.</sub> |

### Jupiter & the Moon

| ![Real ASI385MC Jupiter Before and After Split](docs/images/08_jupiter_split.png) | ![Lunar Terminator Edge-Aware Wavelets Split](docs/images/10_lunar_wavelets_split.png) |
| :---: | :---: |
| **Jupiter**<br/><sub>Clean cloud belts recovered from a noisy, green-tinted clip.</sub> | **Lunar Terminator**<br/><sub>Crisp crater rims and rilles without blown-out highlights.</sub> |

<details>
<summary><strong>More screenshots</strong> — Jupiter &amp; Lunar tracking grids, plus the start screen</summary>

<br/>

| ![Jupiter Quality Curve and 315 APs](docs/images/07_jupiter_ap_mesh.png) | ![Lunar Surface Anchor FFT and 992 APs](docs/images/09_lunar_ap_mesh.png) |
| :---: | :---: |
| **Jupiter AP Mesh**<br/><sub>Automatic target detection with 315 local alignment points.</sub> | **Lunar Anchor Tracking**<br/><sub>Wide surface capture tracked cleanly with 992 alignment points.</sub> |

<p align="center">
  <img src="docs/images/06_empty_welcome.png" alt="Helios Welcome Screen" width="90%" />
  <br/>
  <sub>Drop in a video, image sequence, or photo to start right away.</sub>
</p>

</details>

---

## How It Works

Four clear steps from raw capture to final export — start simple in **`Std`** mode, or switch to **`Pro`** whenever you want deeper control.

| Step | What you do |
| :--- | :--- |
| **1 · Ingest** | Open `SER`, `MP4/MOV/AVI`, `FITS`, `TIFF`, `PNG/JPG`, or camera `RAW`. Apply dark/bias/flat frames, crop, join clips, or combine `LRGB` channels. |
| **2 · Stack** | Score frame sharpness automatically, adjust your cutoff, place alignment points, and stack with optional `1.5×–3×` Drizzle. |
| **3 · Process** | Sharpen with 6-layer wavelets (including edge-aware mode to avoid limb halos), deconvolution, and noise/compression cleanup. |
| **4 · Color** | Align red and blue dispersion, balance color with the interactive wheel, adjust curves, inspect at `3.5×` zoom, and export 16-bit files. |

---

## Download

Get the latest builds from the [**v0.2.0 Release page**](https://github.com/afkbot621/Helios/releases/tag/v0.2.0):

| Platform | File | Install |
| :--- | :--- | :--- |
| **Linux** | `helios_0.2.0_amd64.deb` · `.tar.gz` | `sudo apt install ./helios_0.2.0_amd64.deb && helios` |
| **macOS** | `Helios-0.2.0-macOS-x86_64.dmg` | Drag to Applications · right-click → Open on first launch |
| **Windows** | `Helios-0.2.0-Windows-x64.zip` | Extract the folder and run `Helios.exe` |

---

## Quickstart

Run from source on Linux, macOS, or Windows:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[raw,dev]"
helios
```

---

## Keyboard Shortcuts

| Key | Action | Key | Action |
| :--- | :--- | :--- | :--- |
| `Space` | Play / Pause | `F` / `1` | Fit / 100% zoom |
| `S` | Before / After split | `⌘1–4` / `Ctrl+1–4` | Switch steps 1–4 |
| `L` | 3.5× inspection loupe | `⌘Z` / `⌘⇧Z` | Undo / Redo |
| `\` | Flash original image | `⌘S` / `⌘E` | Save / Export |
| `G` | Toggle alignment grid | | |

---

<details>
<summary><strong>Benchmarks, native C speedup &amp; developer notes</strong></summary>

<br/>

**Measured on real `ZWO ASI120MC` Saturn (`640×480`, 600 frames, `10.2 px` dispersion):**

| Benchmark | Result |
| :--- | :--- |
| 120-frame stack (`keep 40%`, `40 px` AP, `1.5×` Drizzle → `720×960`) | **11.38 s** total |
| 6-layer `Octave` wavelets (`720×816`, C vs Python) | **374.6 ms** vs `445.7 ms` |
| 6-layer `Edge-Aware` wavelets (`720×816`, C vs Python) | **430.3 ms** vs `578.3 ms` |
| Highlight clipping after processing | **`0.00%`** |

**Optional native `-O3` C acceleration kernel** (automatic NumPy fallback if skipped):

```bash
cc -O3 -shared -fPIC src/helios/engine/_fast_kernels.c -o src/helios/engine/_fast_kernels.so -lm
```

**Run tests** (35 passing on macOS & Windows) and view automated builds in [`.github/workflows/build.yml`](.github/workflows/build.yml):

```bash
QT_QPA_PLATFORM=offscreen pytest -v
```

Arch Linux `PKGBUILD` and distro packaging scripts live in [`packaging/linux/`](packaging/linux/).

</details>

---

<p align="center">
  Contributions and bug reports are welcome — see <a href="CONTRIBUTING.md">CONTRIBUTING.md</a>.<br/>
  Released under the <a href="LICENSE">MIT License</a>.
</p>
