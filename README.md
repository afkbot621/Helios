<p align="center">
  <img src="docs/images/github_banner.png" alt="Helios — Planetary, Lunar & Solar Lucky-Imaging Studio" width="100%" />
</p>

<div align="center">
  <img src="docs/images/helios_logo.png" alt="Helios" width="56" height="56" />
  <h1>Helios</h1>
  <p><strong>Native planetary, lunar, and solar lucky-imaging studio for Linux, macOS, and Windows.</strong></p>
  <p>
    <a href="https://github.com/afkbot621/Helios/releases/tag/v0.2.0"><img alt="Release: v0.2.0" src="https://img.shields.io/badge/release-v0.2.0-3B82F6?style=flat-square" /></a>
    <img alt="Platform: Linux | macOS | Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-5288DF?style=flat-square" />
    <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22C55E?style=flat-square" />
    <img alt="Python: 3.9+" src="https://img.shields.io/badge/python-3.9%2B-64748B?style=flat-square" />
  </p>
  <p>
    <a href="https://github.com/afkbot621/Helios/releases/tag/v0.2.0"><strong>Download v0.2.0</strong></a>
    &nbsp;·&nbsp; <a href="#feature-showcase">Showcase</a>
    &nbsp;·&nbsp; <a href="#pipeline--settings">Pipeline &amp; Settings</a>
    &nbsp;·&nbsp; <a href="#benchmarks">Benchmarks</a>
    &nbsp;·&nbsp; <a href="#quickstart">Quickstart</a>
  </p>
</div>

<br/>

One cohesive, non-destructive `32-bit float` darkroom — native on Linux, macOS, and Windows, with optional `-O3` **native C kernels** (`_fast_kernels.c`), zero compatibility layers, and zero telemetry.

<p align="center">
  <img src="docs/images/01_hero_split.png" alt="Helios — Real ZWO ASI120MC Saturn Split Comparison" width="100%" />
  <br/>
  <sub>Real <em>ZWO ASI120MC</em> Saturn (600f) · <code>10.2 px</code> RGB dispersion aligned · <code>0.00%</code> highlight clipping</sub>
</p>

---

## Feature Showcase

### Stacking & Comparison

<table>
  <tr>
    <th width="50%">Quality Ranking &amp; Multi-AP Mesh</th>
    <th width="50%">2-Up Raw vs. Processed</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/02_stacking_ap_mesh.png" alt="Stage 2 — Quality curve and multi-scale AP mesh on Saturn" /></td>
    <td align="center"><img src="docs/images/05_compare_2up.png" alt="Side-by-side 2-Up raw vs processed Saturn comparison" /></td>
  </tr>
  <tr>
    <td valign="top">
      • <strong>Sharpness:</strong> <code>Modified Laplacian</code> · <code>Tenengrad</code> · <code>Brenner</code> · <code>FFT</code><br/>
      • <strong>Alignment:</strong> Interactive cutoff · adaptive multi-scale APs<br/>
      • <strong>Drizzle:</strong> Explicit <code>Off</code> (No Drizzle) or <code>1.5× / 2.0× / 3.0×</code>
    </td>
    <td valign="top">
      • <strong>Capture:</strong> Real <code>ZWO ASI120MC</code> Saturn (<code>640×480</code>, 600f)<br/>
      • <strong>Recovery:</strong> Dispersion fixed · Cassini division crisp · <code>0.00%</code> clip<br/>
      • <strong>Inspect:</strong> <code>Split</code> · <code>2-Up</code> · <code>3.5×</code> Loupe · Color Balance Wheel
    </td>
  </tr>
</table>

### Wavelets, Cleanup & Color

<table>
  <tr>
    <th width="50%">Wavelet EQ &amp; Compression Cleanup</th>
    <th width="50%">Sub-Pixel RGB Align &amp; Color Balance</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/03_wavelets_cleanup.png" alt="Stage 3 — Wavelet EQ, L1-L6 cards, and Noise & Compression Cleanup" /></td>
    <td align="center"><img src="docs/images/04_color_rgb_align.png" alt="Stage 4 — RGB Align directional nudge pads and Color Balance wheel" /></td>
  </tr>
  <tr>
    <td valign="top">
      • <strong>Modes:</strong> <code>Octave</code> · <code>Edge-Aware</code> BayesShrink · <code>Gauss</code> · <code>Box</code><br/>
      • <strong>Controls:</strong> 6-band EQ · per-layer <code>L1–L6</code> cards · JSON schemes<br/>
      • <strong>Cleanup:</strong> <code>JPEG/MP4</code> de-block · chroma &amp; multi-scale denoise
    </td>
    <td valign="top">
      • <strong>RGB Align:</strong> <code>±12 px</code> sub-pixel nudge pads &amp; auto-estimate<br/>
      • <strong>Wheel:</strong> HSV Color Balance (<code>Shift</code> = <code>0.25×</code> · live readout)<br/>
      • <strong>Tone:</strong> <code>SCNR</code> · <code>GHS / MTF / LHE</code> · PCHIP curve
    </td>
  </tr>
</table>

### Jupiter & Lunar Targets

<table>
  <tr>
    <th width="50%">Jupiter · <code>ZWO ASI385MC</code> Split</th>
    <th width="50%">Lunar Terminator · Edge-Aware Split</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/08_jupiter_split.png" alt="Real ASI385MC Jupiter Before/After Split" /></td>
    <td align="center"><img src="docs/images/10_lunar_wavelets_split.png" alt="Lunar Terminator Edge-Aware Wavelets Split" /></td>
  </tr>
  <tr>
    <td valign="top">
      • <strong>Input:</strong> 27 raw <code>448×448</code> (<code>92 fps</code>) frames · <code>No Drizzle</code><br/>
      • <strong>Recipe:</strong> <code>L1 = 0.00 / Dn = 0.95</code> · mid-band Edge-Aware · gentle <code>RL-TV</code><br/>
      • <strong>Result:</strong> Raw green cast balanced to clean cream/ochre belts (<code>0.00%</code> clip)
    </td>
    <td valign="top">
      • <strong>Target:</strong> <code>2592×2048</code> Aristarchus &amp; Vallis Schröteri<br/>
      • <strong>Wavelets:</strong> <code>L1–L6</code> Edge-Aware BayesShrink (low limb halos)<br/>
      • <strong>Result:</strong> Crisp crater rims, terraces &amp; rilles (<code>0.26%</code> clip)
    </td>
  </tr>
</table>

<details>
<summary><strong>More screenshots</strong> — Jupiter &amp; Lunar AP meshes, Anchor FFT tracking &amp; welcome screen</summary>

<br/>

<table>
  <tr>
    <th width="50%">Jupiter · <code>315</code> Adaptive APs</th>
    <th width="50%">Lunar Surface · Anchor FFT &amp; <code>992</code> APs</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/07_jupiter_ap_mesh.png" alt="Real ASI385MC Jupiter Quality Curve and 315 APs" /></td>
    <td align="center"><img src="docs/images/09_lunar_ap_mesh.png" alt="Lunar Terminator Surface Anchor FFT and 992 APs" /></td>
  </tr>
  <tr>
    <td align="center"><sub>Auto ID <code>Jupiter • 96%</code> · Best frame <code>#11</code> · multi-scale AP mesh</sub></td>
    <td align="center"><sub>Auto ID <code>Lunar Surface • 94%</code> · <code>Anchor [01]</code> FFT box · <code>992</code> APs</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/images/06_empty_welcome.png" alt="Helios Observatory Slate Welcome Workspace" width="90%" />
  <br/>
  <sub>Manual-first loading: drop a clip and open instantly — run ID, quality, or stabilization only when you click.</sub>
</p>

</details>

---

## Pipeline & Settings

Start calm in **`Std`** mode, or toggle **`Pro`** to expose deconvolution, masks, background modeling, highlight compression, and deep stacking settings — with zero horizontal overflow.

| Stage | Included Settings &amp; Algorithms |
| :--- | :--- |
| **1 · Ingest & Pre-Process** | `SER v3` (`MONO`, `BAYER_*`, `RGB`, `BGR`), `MP4/MOV/AVI`, `FITS`, `16-bit TIFF`, `PNG/JPG`, `RAW/DNG` · `Dark / Bias / Flat` masters · `Auto-Frame & Crop` · debayer & mono conversion · clip joining · target threshold preview · `LRGB / IR-SynG-B` combiner |
| **2 · Quality & Stacking** | Parallel `Modified Laplacian`, `Tenengrad`, `Brenner`, `FFT` · brightness normalization · interactive seeing cutoff · adaptive multi-scale & close-to-edge APs · manual AP edit · `Lucky Weight Power` · Winsorized sigma clipping · CMOS de-banding · tear rejection · `Off / 1.5× / 2.0× / 3.0×` Drizzle |
| **3 · Wavelets & Cleanup** | Measurement-based `Auto Prepare` · `Octave`, `Edge-Aware` BayesShrink, `Gauss`, `Box` · 6-band EQ + `L1–L6` cards · `Save / Load Scheme` (JSON) · `Auto PSF` limb estimator · `RL-TV` & `Wiener FFT` deconvolution · `De-Block (JPEG/MP4)` · chroma & multi-scale denoise · unsharp mask · highlight compression |
| **4 · Color, Tone & Export** | `±12 px` sub-pixel `RGB Align` · HSV `Color Balance Wheel` (`R/Y/G/C/B/M` ticks, `Shift` `0.25×` fine drag, live readout, dbl-click reset) · `SCNR` · color mixing · `GHS / MTF / LHE` · PCHIP curve · resize · `Split` / `2-Up` / Flash (`\`) / `3.5×` Loupe · clipping blinkies · RGB/Log/Parade scope · `16-bit TIFF / PNG / FITS` |

**5 Native `-O3` C Kernels** (`atrous_3tap`, `atrous_5tap`, `eaw_b3`, `drizzle_splat`, `winsorized_stack`) ship for macOS (`Mach-O`), Linux (`ELF x86-64`, `glibc 2.17+`), and Windows (`PE32+ DLL`), with bit-exact NumPy fallback.

---

## Benchmarks

Real 8-bit Bayer `ZWO ASI120MC` Saturn capture (`640×480`, **600 frames**, `10.2 px` dispersion):

| Benchmark | Result |
| :--- | :--- |
| 120-frame stack (`keep 40%`, `40 px` AP, `Drizzle 1.5×` → `720×960`) | **11.38 s** (`read 4.13 s` · `quality 1.06 s` · `stack 6.20 s`) |
| 6-layer `Octave` starlet (`720×816`, native C vs Python) | **374.6 ms** vs `445.7 ms` (`max_diff = 3.46e-06`) |
| 6-layer `Edge-Aware` BayesShrink (`720×816`, native C vs Python) | **430.3 ms** vs `578.3 ms` (`max_diff = 4.66e-05`) |
| Dispersion correction & highlight clipping | `R(-0.85, -4.50)` `B(+1.10, +5.70)` px · **`0.00%`** clip |

---

## Downloads

Pre-built binaries are on the [**v0.2.0 Release page**](https://github.com/afkbot621/Helios/releases/tag/v0.2.0):

| Platform | File | Notes |
| :--- | :--- | :--- |
| **Linux** (`amd64` / `x86_64`) | `helios_0.2.0_amd64.deb` · `Helios-0.2.0-Linux-x86_64.tar.gz` | `sudo apt install ./helios_0.2.0_amd64.deb && helios` or `./launch_linux.sh` |
| **macOS** (`x86_64`, Rosetta 2) | `Helios-0.2.0-macOS-x86_64.dmg` | Ad-hoc signed — right-click → Open on first launch |
| **Windows** (`x64`) | `Helios-0.2.0-Windows-x64.zip` | Extract full folder and launch `Helios.exe` (keep `_internal/` alongside) |

Arch Linux `PKGBUILD` and distro packaging scripts (`.deb`, `.rpm`, `AppImage`) live in [`packaging/linux/`](packaging/linux/).

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[raw,dev]"
helios
```

Optional `-O3` native C kernel (Linux / macOS):

```bash
cc -O3 -shared -fPIC src/helios/engine/_fast_kernels.c -o src/helios/engine/_fast_kernels.so -lm
```

Tests (**35 passing** on macOS & Windows) and automated builds in [`.github/workflows/build.yml`](.github/workflows/build.yml):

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
| `G` | Toggle Alignment Point grid | | |

---

<p align="center">
  Contributions, bug reports, and test captures are welcome — see <a href="CONTRIBUTING.md">CONTRIBUTING.md</a>.<br/>
  Released under the <a href="LICENSE">MIT License</a>.
</p>
