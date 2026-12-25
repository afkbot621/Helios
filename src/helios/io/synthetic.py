"""High-realism synthetic planetary & lunar lucky-imaging capture generator.

Generates high-resolution telescope-grade planetary discs and lunar terrain using
multi-octave turbulent noise, fine filament belts, festoons, ring shadows,
and realistic Kolmogorov seeing + atmospheric dispersion.
"""

from __future__ import annotations

from typing import Literal, Tuple

import cv2
import numpy as np

from helios.io.media import CaptureMetadata, MemorySequence

TargetPreset = Literal["jupiter", "saturn", "mars", "venus", "lunar"]


def _fbm(size: int, octaves: list[tuple[int, float]], seed: int = 1) -> np.ndarray:
    """Fast multi-octave 2D fractional Brownian motion noise in [-1, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    norm = 0.0
    for grid_n, amp in octaves:
        n = max(4, grid_n)
        patch = rng.normal(0.0, 1.0, (n, n)).astype(np.float32)
        up = cv2.resize(patch, (size, size), interpolation=cv2.INTER_CUBIC)
        acc += up * amp
        norm += amp
    return acc / max(1e-5, norm)


def _render_jupiter(size: int = 448) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    rx = size * 0.285
    ry = rx * 0.935  # 6.5% Jovian oblateness

    ang = np.deg2rad(11.0)
    dx = (x - cx) * np.cos(ang) + (y - cy) * np.sin(ang)
    dy = -(x - cx) * np.sin(ang) + (y - cy) * np.cos(ang)
    r2 = (dx / rx) ** 2 + (dy / ry) ** 2
    mask = r2 <= 1.0

    lat = np.clip(dy / ry, -1.0, 1.0)
    lon = np.clip(dx / (rx * np.sqrt(np.maximum(1e-3, 1.0 - lat * lat))), -1.6, 1.6)

    # Multi-scale turbulent domain warping (stretched horizontally along longitude)
    turb_coarse = _fbm(size, [(10, 0.6), (22, 0.3), (48, 0.15)], seed=101)
    turb_fine = _fbm(size, [(36, 0.5), (72, 0.35), (140, 0.2)], seed=102)
    # Stretch turbulence zonally by 2.5x via horizontal blur
    turb_zonal = cv2.GaussianBlur(turb_coarse, (29, 3), 0)
    turb_micro = cv2.GaussianBlur(turb_fine, (15, 3), 0)

    l_w = lat + 0.042 * turb_zonal + 0.016 * turb_micro

    # Fine multi-belt structure (NPR, NTB, NEB, EZ, SEB, STB, SPR)
    belt_base = (
        0.74
        - 0.26 * np.exp(-((l_w + 0.17) / 0.068) ** 2)   # NEB (dark rust-brown)
        - 0.23 * np.exp(-((l_w - 0.19) / 0.078) ** 2)   # SEB (warm ochre-brown)
        + 0.14 * np.exp(-((l_w - 0.00) / 0.065) ** 2)   # EZ (bright cream)
        - 0.12 * np.exp(-((l_w + 0.36) / 0.036) ** 2)   # NTB
        - 0.13 * np.exp(-((l_w - 0.39) / 0.038) ** 2)   # STB
        - 0.09 * np.exp(-((l_w + 0.54) / 0.042) ** 2)   # NNTB
        - 0.09 * np.exp(-((l_w - 0.55) / 0.042) ** 2)   # SSTB
        + 0.045 * np.sin(l_w * 42.0 + turb_zonal * 3.0) # fine zonal striations
        + 0.055 * turb_micro
    )

    # Blue-grey Equatorial Festoons along southern edge of NEB
    festoon = np.exp(-((l_w + 0.09 - 0.025 * np.sin(lon * 8.0)) / 0.028) ** 2) * np.maximum(
        0.0, np.sin(lon * 9.0 + 0.6)
    )

    # Great Red Spot (swirling oval + dark hollow collar in SEB)
    gx = (lon - 0.26) / 0.23
    gy = (l_w - 0.21) / 0.085
    grs_r2 = gx * gx + gy * gy
    grs_core = np.exp(-grs_r2 * 1.9)
    grs_swirl = grs_core * (0.85 + 0.15 * np.sin(np.sqrt(grs_r2 + 1e-4) * 18.0 + np.arctan2(gy, gx)))
    grs_collar = np.exp(-((np.sqrt(grs_r2 + 1e-4) - 1.05) / 0.22) ** 2) * 0.10

    # Small white ovals in STB
    ovals = np.zeros_like(lat)
    for ox in [-0.45, -0.05, 0.42]:
        ovals += 0.15 * np.exp(-(((lon - ox) / 0.08) ** 2 + ((l_w - 0.39) / 0.038) ** 2) * 2.2)

    # Realistic limb darkening
    mu = np.sqrt(np.maximum(0.0, 1.0 - r2))
    limb = np.where(mask, 0.24 + 0.76 * (mu ** 0.52), 0.0)

    albedo = np.clip(belt_base - grs_collar + ovals, 0.15, 1.0)
    r = np.clip((albedo * 1.04 + 0.24 * grs_swirl - 0.14 * festoon) * limb, 0.0, 1.0)
    g = np.clip((albedo * 0.93 - 0.02 * grs_swirl - 0.04 * festoon) * limb, 0.0, 1.0)
    b = np.clip((albedo * 0.78 - 0.20 * grs_swirl + 0.06 * festoon) * limb, 0.0, 1.0)

    # Polar bluish-grey hoods
    polar = np.clip((np.abs(lat) - 0.62) / 0.38, 0.0, 1.0) ** 1.6
    r = np.where(mask, np.clip(r * (1.0 - 0.28 * polar), 0.0, 1.0), 0.0)
    g = np.where(mask, np.clip(g * (1.0 - 0.20 * polar), 0.0, 1.0), 0.0)
    b = np.where(mask, np.clip(b * (1.0 - 0.08 * polar), 0.0, 1.0), 0.0)

    edge = np.clip((1.0 - r2) * 32.0, 0.0, 1.0)[..., None]
    return (np.stack([r, g, b], axis=-1) * edge * 0.94).astype(np.float32)


def _render_saturn(size: int = 448) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    ang = np.deg2rad(-16.0)
    dx = (x - cx) * np.cos(ang) + (y - cy) * np.sin(ang)
    dy = -(x - cx) * np.sin(ang) + (y - cy) * np.cos(ang)

    rx_g = size * 0.158
    ry_g = rx_g * 0.902
    r2_g = (dx / rx_g) ** 2 + (dy / ry_g) ** 2
    globe_mask = r2_g <= 1.0
    lat = np.clip(dy / ry_g, -1.0, 1.0)
    mu = np.sqrt(np.maximum(0.0, 1.0 - r2_g))

    turb = _fbm(size, [(16, 0.6), (48, 0.3)], seed=201)
    globe_band = 0.78 + 0.09 * np.sin(lat * 18.0 + turb * 0.6) - 0.10 * (np.abs(lat) ** 1.8)

    # Ring shadow cast on upper-right globe
    shadow = 1.0 - 0.45 * np.exp(-((lat + 0.38 - 0.06 * dx / rx_g) / 0.10) ** 2) * (dx > -0.6 * rx_g)
    limb = np.where(globe_mask, (0.28 + 0.72 * (mu ** 0.5)) * globe_band * shadow, 0.0)
    globe = np.stack([limb * 1.0, limb * 0.89, limb * 0.68], axis=-1)

    tilt_y = 0.33
    rr = np.sqrt((dx / rx_g) ** 2 + (dy / (rx_g * tilt_y)) ** 2)
    ring_bright = np.zeros_like(rr)
    # C ring
    c_mask = (rr >= 1.24) & (rr < 1.52)
    ring_bright[c_mask] = 0.24 + 0.04 * np.sin(rr[c_mask] * 50.0)
    # B ring (brightest, subtle ringlets)
    b_mask = (rr >= 1.52) & (rr < 1.945)
    ring_bright[b_mask] = 0.85 + 0.08 * np.sin(rr[b_mask] * 62.0) + 0.04 * np.cos(rr[b_mask] * 130.0)
    # Cassini Division
    cas_mask = (rr >= 1.945) & (rr < 2.04)
    ring_bright[cas_mask] = 0.03
    # A ring + Encke gap
    a_mask = (rr >= 2.04) & (rr <= 2.32)
    ring_bright[a_mask] = 0.65 + 0.04 * np.sin(rr[a_mask] * 55.0)
    encke = (rr >= 2.245) & (rr < 2.268)
    ring_bright[encke] = 0.12

    ring_mask = (rr >= 1.24) & (rr <= 2.32)
    # Smooth cylindrical globe shadow cast diagonally across back-right rings
    sx = dx - 0.35 * (-dy)
    shadow_edge = np.clip((np.abs(sx) - rx_g * 0.92) / (0.14 * rx_g), 0.0, 1.0)
    in_shadow_half = (dy < 0) & (sx > -0.25 * rx_g)
    behind_shadow = np.where(in_shadow_half, 0.10 + 0.90 * shadow_edge, 1.0)
    ring_bright *= behind_shadow

    rings = np.stack([ring_bright * 0.95, ring_bright * 0.90, ring_bright * 0.81], axis=-1)
    front_ring = ring_mask & ((dy > 0) | (~globe_mask))
    img = np.where(front_ring[..., None], rings, globe)
    return np.clip(img * 0.94, 0.0, 1.0).astype(np.float32)


def _render_mars(size: int = 448) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    r = size * 0.22
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / (r * r)
    mask = r2 <= 1.0
    nx = (x - cx) / r
    ny = (y - cy) / r
    mu = np.sqrt(np.maximum(0.0, 1.0 - r2))

    # Realistic multi-scale Martian terrain & dark basalt regions (Syrtis Major / Mare Erythraeum)
    terrain = _fbm(size, [(6, 0.5), (14, 0.35), (36, 0.25), (84, 0.15)], seed=303)
    dark_basalt = 0.38 * np.exp(-((nx - 0.10 - 0.12 * terrain) / 0.26) ** 2 - ((ny - 0.05) / 0.38) ** 2)
    dark_mare = 0.24 * np.exp(-((nx + 0.35 + 0.1 * terrain) / 0.34) ** 2 - ((ny + 0.18) / 0.24) ** 2)
    albedo = np.clip(0.82 + 0.14 * terrain - dark_basalt - dark_mare, 0.22, 1.0)

    ice_cap = np.exp(-((nx / 0.24) ** 2 + ((ny + 0.80 + 0.04 * terrain) / 0.11) ** 2) * 1.4)
    limb = np.where(mask, 0.25 + 0.75 * (mu ** 0.52), 0.0)

    red = np.clip((albedo * 1.04 + ice_cap * 0.48) * limb, 0.0, 1.0)
    grn = np.clip((albedo * 0.55 + ice_cap * 0.72) * limb, 0.0, 1.0)
    blu = np.clip((albedo * 0.31 + ice_cap * 0.84) * limb, 0.0, 1.0)
    edge = np.clip((1.0 - r2) * 30.0, 0.0, 1.0)[..., None]
    return (np.stack([red, grn, blu], axis=-1) * edge * 0.94).astype(np.float32)


def _render_venus(size: int = 448) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    r = size * 0.24
    dx = (x - cx) / r
    dy = (y - cy) / r
    r2 = dx * dx + dy * dy
    in_disk = r2 <= 1.0

    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
    sun_dot = 0.88 * dx - 0.20 * dy - 0.43 * nz
    # Subtle sulfuric acid V-shaped cloud chevron
    cloud = 0.045 * _fbm(size, [(10, 0.6), (24, 0.3)], seed=404)
    lit = np.clip(sun_dot * 2.3 + cloud * (sun_dot > 0.05), 0.0, 1.0)
    edge = np.clip((1.0 - r2) * 30.0, 0.0, 1.0)
    val = np.where(in_disk, lit * edge * 0.92, 0.0)
    return np.stack([val * 1.0, val * 0.97, val * 0.88], axis=-1).astype(np.float32)


def _render_lunar(size: int = 448) -> np.ndarray:
    rng = np.random.default_rng(19)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    height_map = 0.40 + 0.16 * _fbm(size, [(8, 0.5), (20, 0.3), (52, 0.2), (110, 0.12)], seed=505)

    # Hero Copernicus-style terraced crater + 45 secondary craters
    craters = [(size * 0.50, size * 0.50, size * 0.19, 0.36)]
    for _ in range(45):
        craters.append((
            float(rng.uniform(18, size - 18)),
            float(rng.uniform(18, size - 18)),
            float(rng.uniform(4.5, 24.0)),
            float(rng.uniform(0.08, 0.24)),
        ))

    for cx, cy, rad, depth in craters:
        rr = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / rad
        bowl = -depth * np.exp(-((rr * 1.15) ** 4))
        rim = depth * 0.58 * np.exp(-((rr - 1.0) / 0.14) ** 2)
        terrace = (depth * 0.14 * np.sin(rr * 24.0) * np.exp(-((rr - 0.82) / 0.14) ** 2)) if rad > 35 else 0.0
        peak = (depth * 0.42 * np.exp(-(rr / 0.16) ** 2)) if rad > 35 else 0.0
        height_map += bowl + rim + terrace + peak

    # Bright ejecta rays around hero crater
    rr0 = np.sqrt((x - size * 0.5) ** 2 + (y - size * 0.5) ** 2) / (size * 0.19)
    ang0 = np.arctan2(y - size * 0.5, x - size * 0.5)
    rays = 0.07 * np.maximum(0.0, np.sin(ang0 * 11.0 + 0.4) * np.cos(ang0 * 5.0)) * np.exp(-((rr0 - 1.4) / 1.1) ** 2) * (rr0 > 1.05)

    gx = cv2.Sobel(height_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(height_map, cv2.CV_32F, 0, 1, ksize=3)
    shaded = np.clip(0.46 + gx * 1.05 + gy * 0.30 + (height_map - 0.40) * 0.55 + rays, 0.04, 0.96)
    return np.repeat(shaded[..., None], 3, axis=-1).astype(np.float32)


def generate_synthetic_capture(
    preset: TargetPreset = "jupiter",
    frame_count: int = 80,
    size: int = 448,
    seed: int = 42,
) -> Tuple[MemorySequence, np.ndarray]:
    """Generate a realistic multi-frame capture + return (MemorySequence, ground_truth_rgb)."""
    rng = np.random.default_rng(seed)
    renderers = {
        "jupiter": _render_jupiter,
        "saturn": _render_saturn,
        "mars": _render_mars,
        "venus": _render_venus,
        "lunar": _render_lunar,
    }
    truth = renderers[preset](size)
    frames = np.empty((frame_count, size, size, 3), dtype=np.float32)
    grid_y, grid_x = np.mgrid[0:size, 0:size].astype(np.float32)

    for i in range(frame_count):
        drift_x = 12.0 * np.sin(i / max(1.0, frame_count) * np.pi * 1.4) + rng.normal(0.0, 0.9)
        drift_y = 9.0 * np.cos(i / max(1.0, frame_count) * np.pi * 1.1) + rng.normal(0.0, 0.9)

        wx_small = rng.normal(0.0, 1.3, (8, 8)).astype(np.float32)
        wy_small = rng.normal(0.0, 1.3, (8, 8)).astype(np.float32)
        wx = cv2.resize(wx_small, (size, size), interpolation=cv2.INTER_CUBIC)
        wy = cv2.resize(wy_small, (size, size), interpolation=cv2.INTER_CUBIC)

        map_x = (grid_x - drift_x + wx).astype(np.float32)
        map_y = (grid_y - drift_y + wy).astype(np.float32)
        warped = cv2.remap(truth, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        # Realistic seeing curve: smooth jet-stream gusts + crisp lucky frames
        seeing_wave = 0.5 + 0.5 * np.sin(i * 0.27)
        if rng.random() < 0.35 or seeing_wave < 0.25:
            blur_sigma = float(rng.uniform(0.45, 0.95))
        else:
            blur_sigma = float(rng.uniform(1.4, 3.0))

        blurred = cv2.GaussianBlur(warped, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

        if preset != "lunar":
            m_r = np.float32([[1, 0, 0.25], [0, 1, -1.25]])
            m_b = np.float32([[1, 0, -0.25], [0, 1, 1.35]])
            blurred[..., 0] = cv2.warpAffine(blurred[..., 0], m_r, (size, size))
            blurred[..., 2] = cv2.warpAffine(blurred[..., 2], m_b, (size, size))

        sky_bg = 0.012 if preset != "lunar" else 0.0
        noisy = blurred + sky_bg + rng.normal(0.0, 0.014, blurred.shape).astype(np.float32)
        if rng.random() < 0.20:
            hy, hx = int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10))
            noisy[hy, hx] = 0.96

        frames[i] = np.clip(noisy, 0.0, 1.0)

    meta = CaptureMetadata(
        name=f"Synth_{preset.title()}_{frame_count}f.ser",
        format_label="SER (16-bit Synthetic)",
        width=size,
        height=size,
        frame_count=frame_count,
        bit_depth=16,
        color_mode="RGB" if preset != "lunar" else "MONO",
        fps=120.0,
        object_name=preset.title(),
        sensor="IMX462 (Sim)",
        telescope="C11 EdgeHD (Sim)",
        file_size_bytes=frame_count * size * size * 6,
    )
    return MemorySequence(frames, meta), truth


def generate_synthetic_calibration_frames(
    size: int = 448,
    count: int = 8,
    seed: int = 77,
) -> Tuple[MemorySequence, MemorySequence, MemorySequence]:
    """Generate matching synthetic Bias, Dark (with hot pixels), and Flat (with vignetting + dust) sequences."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / ((size * 0.65) ** 2)

    # Bias pattern (subtle fixed readout column bias + noise)
    col_pattern = rng.normal(0.012, 0.002, (1, size, 1)).astype(np.float32)
    bias_frames = np.clip(
        col_pattern + rng.normal(0.0, 0.002, (count, size, size, 3)).astype(np.float32),
        0.0,
        1.0,
    )

    # Dark pattern (bias + thermal amp glow + fixed hot pixels)
    glow = 0.018 * np.exp(-((x - size * 0.92) ** 2 + (y - size * 0.08) ** 2) / ((size * 0.25) ** 2))
    hot_map = np.zeros((size, size, 3), dtype=np.float32)
    for _ in range(35):
        hy, hx = int(rng.integers(5, size - 5)), int(rng.integers(5, size - 5))
        hot_map[hy, hx] = float(rng.uniform(0.65, 0.95))
    dark_frames = np.clip(
        bias_frames + glow[None, ..., None] + hot_map[None, ...] + rng.normal(0.0, 0.003, (count, size, size, 3)).astype(np.float32),
        0.0,
        1.0,
    )

    # Flat field (optical vignetting + 2 dust donuts)
    vignette = np.clip(1.0 - 0.28 * r2, 0.55, 1.0)
    dust1 = 1.0 - 0.18 * np.exp(-((x - size * 0.35) ** 2 + (y - size * 0.42) ** 2) / (18.0 ** 2))
    dust2 = 1.0 - 0.14 * np.exp(-((x - size * 0.68) ** 2 + (y - size * 0.60) ** 2) / (14.0 ** 2))
    flat_base = 0.55 * vignette * dust1 * dust2
    flat_frames = np.clip(
        flat_base[None, ..., None] + bias_frames + rng.normal(0.0, 0.004, (count, size, size, 3)).astype(np.float32),
        0.0,
        1.0,
    )

    def _seq(arr: np.ndarray, kind: str) -> MemorySequence:
        return MemorySequence(
            arr,
            CaptureMetadata(
                name=f"Master_{kind}_{count}f.ser",
                format_label="SER (16-bit Calibration)",
                width=size,
                height=size,
                frame_count=count,
                bit_depth=16,
                color_mode="RGB",
                fps=60.0,
                object_name=kind,
                sensor="IMX462 (Sim)",
                telescope="C11 EdgeHD (Sim)",
            ),
        )

    return _seq(bias_frames, "Bias"), _seq(dark_frames, "Dark"), _seq(flat_frames, "Flat")
