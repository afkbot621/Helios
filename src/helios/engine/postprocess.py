"""scientific-grade post-stack astrophysical & planetary darkroom engine.

Implements:
- Automatic Background Extraction (ABE): 2D polynomial sky gradient surface subtraction via MAD rejection
- Gradient Sub-Pixel RGB Dispersion Align (INTER_LANCZOS4)
- Regularized Moffat/Gaussian PSF Deconvolution with Wavelet Noise Protection ("No Worms") & Dark/Bright Deringing
- Multiscale Linear Transform (MLT): 6-layer Starlet/B3-Spline Luminance Sharpening + Independent CIELAB Chroma NR
- HDR Multiscale Transform (HDRMT): Highlight range compression preserving delicate planetary belts, rings & craters
- Background Neutralization, White-Reference Color Calibration & Subtractive Chromatic Noise Reduction (SCNR Green/Magenta)
- Generalized Hyperbolic Stretch (GHS), Midtones Transfer Function (MTF), Local Histogram Equalization (LHE) & PCHIP Curves
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from skimage.registration import phase_cross_correlation

from helios.engine.detect import estimate_background_mad, to_luminance
from helios.engine.fast_kernels import native_atrous_3tap, native_atrous_5tap, native_eaw_b3

B3_SPLINE_1D = np.array([1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0], dtype=np.float32)
ZEROGAUSS_1D = np.array([0.04, 0.23, 0.46, 0.23, 0.04], dtype=np.float32)
# Black-box calibrated Classic 1D kernels (0.19-0.37/255 MAE across L1-L3, Linked, Linear/Dyadic, Default):
SOFT_GAUSS_1D = np.array([0.05, 0.90, 0.05], dtype=np.float32)
BOX_MEAN_1D = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)


@dataclass
class DarkroomSettings:
    # Stage 3: Background Extraction, Deconvolution, Multiscale Linear Transform & HDRMT
    abe_enabled: bool = False
    abe_degree: int = 2
    abe_amount: float = 0.85
    abe_tolerance: float = 2.5

    rl_enabled: bool = False
    deconv_mode: str = "RL"           # "RL" (Regularized Moffat RL) or "Wiener" (fast Instant FFT)
    rl_sigma: float = 1.35
    rl_moffat_beta: float = 4.0
    rl_iterations: int = 12
    rl_deringing: float = 0.05        # Bright deringing clamp (0 = Off)
    rl_deringing_dark: float = 0.05   # Dark deringing clamp (0 = Off)
    rl_wavelet_reg: float = 0.35      # Noise regularization (0..1)
    rl_tv_weight: float = 0.0         # Dey et al. (2006) Total Variation regularization (0.0..0.15)
    wiener_nsr: float = 0.025         # Wiener Noise-to-Signal regularization (0.002..0.2)

    wavelets_enabled: bool = True
    wavelet_dyadic: bool = False      # Classic default Linear; False = Linear, True = Dyadic
    wavelet_linked: bool = True
    wavelet_zerogauss: bool = True    # True = Continuous Gaussian (Classic), False = Default B3-Spline
    wavelet_mode: str = "gaussian"    # "starlet", "edge_aware", "gaussian", or "default"
    wavelet_init_layer: int = 1       # Classic Initial Layer (1..4)
    wavelet_step_inc: int = 0         # Classic Step Increment (0..3)
    wavelet_layers_enabled: List[bool] = field(default_factory=lambda: [True, True, True, True, True, True])
    wavelet_gains: List[float] = field(default_factory=lambda: [16.0, 20.0, 12.0, 4.0, 1.0, 1.0])
    wavelet_sharpen: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    wavelet_denoise: List[float] = field(default_factory=lambda: [0.08, 0.04, 0.0, 0.0, 0.0, 0.0])
    chroma_denoise: float = 0.15      # Independent CIELAB a*b* MLT noise reduction (0..1)
    wavelet_deringing: float = 0.0    # 0.0 - 0.25 Bright Side edge deringing
    wavelet_deringing_dark: float = 0.0  # 0.0 - 0.25 Dark Side edge deringing
    wavelet_blend: float = 1.0        # 0.0 = raw, 1.0 = full sharpened
    pre_blur_sigma: float = 0.0       # fast Gaussian pre-filter sigma (0.0 - 1.5 px)
    deblock_strength: float = 0.0     # JPEG / MP4 8x8 DCT deblock + mosquito ringing removal (0.0 - 1.0)
    global_denoise: float = 0.0       # Float32 MLT + edge-preserving luma/chroma denoise (0.0 - 1.0)
    global_gaussian: float = 0.0      # Classic Post-Wavelet Gaussian Smooth (0.0 - 2.0 px)

    usm_amount: float = 0.0           # thresholded Unsharp Mask (0.0 - 2.0)
    usm_radius: float = 1.8           # USM Gaussian sigma (0.4 - 5.0 px)
    usm_threshold: float = 0.01       # Noise floor gate (0.0 - 0.15)
    mask_mode: str = "Off"            # "Off", "Target Only", "Midtones", "Highlights"
    edge_trim_px: int = 0             # Crop outer rim seam pixels (0 - 16 px)

    hdrmt_enabled: bool = False
    hdrmt_scales: int = 6             # 4 - 8 B3-spline scales
    hdrmt_amount: float = 0.45        # 0.0 - 1.0 highlight dynamic range compression

    # Stage 4: RGB Align, Color Calibration, SCNR, GHS, MTF, LHE & Grading
    rgb_align_auto: bool = False
    rgb_shift_r: Tuple[float, float] = (0.0, 0.0)
    rgb_shift_b: Tuple[float, float] = (0.0, 0.0)
    bg_neutralize: bool = False
    auto_white_balance: bool = False
    scnr_mode: str = "Off"            # "Off", "Green", "Magenta"
    scnr_amount: float = 0.65         # 0.0 - 1.0

    ghs_stretch: float = 0.0          # Stretch factor D (0.0 = identity .. 8.0)
    ghs_local_intensity: float = 2.0  # b: -2.0 .. +8.0
    ghs_symmetry: float = 0.25        # SP: 0.05 .. 0.85
    ghs_highlight_protect: float = 0.85  # HP: 0.40 .. 1.0

    mtf_midtones: float = 0.50        # 0.10 .. 0.90 (0.50 = identity)
    bilateral_denoise: float = 0.0    # 0.0 - 1.0
    local_contrast: float = 0.0       # LHE Amount (0.0 - 1.0)
    lhe_radius: int = 48              # LHE Kernel Radius (16 - 96 px)
    lhe_contrast_limit: float = 2.2   # LHE Contrast Limit (1.2 - 4.0)
    exposure: float = 0.0             # -1.5 to +1.5 EV
    brightness_offset: float = 0.0    # -0.35 to +0.35 Classic Brightness midpoint lift
    contrast: float = 0.0             # -0.5 to +0.8
    highlights: float = 0.0           # -1.0 to +1.0
    shadows: float = 0.0              # -1.0 to +1.0
    temperature: float = 0.0          # -1.0 (cool) to +1.0 (warm)
    tint: float = 0.0                 # -1.0 (green) to +1.0 (magenta)
    vibrance: float = 0.15            # -0.5 to +1.0 (smart chroma protection)
    black_point: float = 0.0
    gamma: float = 1.0
    white_point: float = 1.0
    saturation: float = 1.05
    channel_mix_rgb: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # Classic Color Mixing weights
    channel_sat: Tuple[float, float, float] = (1.0, 1.0, 1.0)      # Classic per-channel R/G/B Saturation
    output_scale_pct: float = 100.0   # Classic Resizing (50..300%)
    resize_method: str = "Lanczos4"   # "Lanczos4", "Bicubic", "Bilinear", "Area"
    rotate_steps: int = 0             # 0, 1, 2, 3 * 90 deg CCW
    rotate_angle: float = 0.0         # Fine arbitrary rotation (-180..+180 deg) to level bands/rings
    flip_h: bool = False
    flip_v: bool = False
    optics_curvature: float = 0.0     # -0.25..+0.25 curved mirror field/distortion flatten
    optics_vignette: float = 0.0      # 0.0..1.0 parabolic mirror radial illumination fix
    rgb_gains: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # fast R/G/B balance gains
    hue_shift: float = 0.0            # Hue rotation (-30..+30 deg)
    sky_floor_clean: float = 0.0      # Smooth space sky floor suppression (0.0..0.15)
    invert_negative: bool = False     # Solar H-alpha prominence / lunar negative invert
    output_crop_rect: Optional[Tuple[int, int, int, int]] = None  # Non-destructive DynamicCrop (x,y,w,h)
    tone_curve_points: List[Tuple[float, float]] = field(
        default_factory=lambda: [(0.0, 0.0), (0.25, 0.25), (0.75, 0.75), (1.0, 1.0)]
    )


def settings_to_dict(s: DarkroomSettings) -> Dict[str, Any]:
    d = asdict(s)
    d["rgb_shift_r"] = list(s.rgb_shift_r)
    d["rgb_shift_b"] = list(s.rgb_shift_b)
    d["rgb_gains"] = list(s.rgb_gains)
    d["channel_mix_rgb"] = list(s.channel_mix_rgb)
    d["channel_sat"] = list(s.channel_sat)
    d["tone_curve_points"] = [list(p) for p in s.tone_curve_points]
    d["output_crop_rect"] = list(s.output_crop_rect) if s.output_crop_rect is not None else None
    return d


def settings_from_dict(data: Dict[str, Any]) -> DarkroomSettings:
    valid_fields = set(DarkroomSettings.__dataclass_fields__.keys())
    clean = {k: v for k, v in data.items() if k in valid_fields}
    for key in ("rgb_shift_r", "rgb_shift_b"):
        if key in clean and isinstance(clean[key], list):
            clean[key] = (float(clean[key][0]), float(clean[key][1]))
    for key in ("rgb_gains", "channel_mix_rgb", "channel_sat"):
        if key in clean and isinstance(clean[key], list) and len(clean[key]) >= 3:
            clean[key] = (float(clean[key][0]), float(clean[key][1]), float(clean[key][2]))
    if "tone_curve_points" in clean and isinstance(clean["tone_curve_points"], list):
        clean["tone_curve_points"] = [(float(p[0]), float(p[1])) for p in clean["tone_curve_points"]]
    if "output_crop_rect" in clean and isinstance(clean["output_crop_rect"], list) and len(clean["output_crop_rect"]) == 4:
        clean["output_crop_rect"] = tuple(int(v) for v in clean["output_crop_rect"])
    return DarkroomSettings(**clean)


_WAVELET_SCHEME_KEYS = (
    "wavelets_enabled",
    "wavelet_dyadic",
    "wavelet_linked",
    "wavelet_zerogauss",
    "wavelet_mode",
    "wavelet_init_layer",
    "wavelet_step_inc",
    "wavelet_layers_enabled",
    "wavelet_gains",
    "wavelet_sharpen",
    "wavelet_denoise",
    "chroma_denoise",
    "wavelet_deringing",
    "wavelet_deringing_dark",
    "wavelet_blend",
)


def wavelet_scheme_to_dict(s: DarkroomSettings) -> Dict[str, Any]:
    """Export Classic Wavelet Scheme parameters (layers, gains, denoise, sharpen, scheme)."""
    full = settings_to_dict(s)
    return {k: full[k] for k in _WAVELET_SCHEME_KEYS if k in full}


def apply_wavelet_scheme_dict(base: DarkroomSettings, scheme: Dict[str, Any]) -> DarkroomSettings:
    """Apply a saved Classic Wavelet Scheme onto an existing DarkroomSettings without losing tone/RGB."""
    merged = settings_to_dict(base)
    for k in _WAVELET_SCHEME_KEYS:
        if k in scheme:
            merged[k] = scheme[k]
    return settings_from_dict(merged)


_LAB_L_GRID = np.linspace(0.0, 1.0, 2048, dtype=np.float32)
_LAB_L_LIN = np.where(_LAB_L_GRID <= 0.04045, _LAB_L_GRID * (1.0 / 12.92), np.power((_LAB_L_GRID + 0.055) * (1.0 / 1.055), 2.4))
_LAB_L_LUT = np.where(_LAB_L_LIN > 0.008856, 116.0 * np.cbrt(_LAB_L_LIN) - 16.0, 903.3 * _LAB_L_LIN).astype(np.float32)


def _srgb_luma_to_lab_L(y: np.ndarray) -> np.ndarray:
    """Convert neutral sRGB intensity [0, 1] directly to CIELAB L* [0, 100]."""
    y_c = np.clip(y, 0.0, 1.0).astype(np.float32)
    if y_c.size > 4096:
        idx = np.round(y_c * np.float32(2047.0)).astype(np.int32)
        return _LAB_L_LUT[idx]
    lin = np.where(y_c <= 0.04045, y_c * (1.0 / 12.92), np.power((y_c + 0.055) * (1.0 / 1.055), 2.4))
    return np.where(lin > 0.008856, 116.0 * np.cbrt(lin) - 16.0, 903.3 * lin).astype(np.float32)


def _reapply_luma_preserve_chroma(
    img: np.ndarray,
    orig_luma: np.ndarray,
    new_luma: np.ndarray,
    chroma_denoise: float = 0.0,
) -> np.ndarray:
    """Fast gamut-safe luminance transfer with optional YCrCb chrominance wavelet noise reduction."""
    limb_blend = np.clip((orig_luma - np.float32(0.008)) / np.float32(0.030), 0.0, 1.0)
    target_luma = np.clip(orig_luma + limb_blend * (new_luma - orig_luma), 0.0, 1.0).astype(np.float32)

    base = np.clip(img, 0.0, 1.0).astype(np.float32)
    if chroma_denoise > 0.01:
        cn = float(np.clip(chroma_denoise, 0.0, 1.0))
        ycrcb = cv2.cvtColor(base, cv2.COLOR_RGB2YCrCb)
        h, w = ycrcb.shape[:2]
        # Edge-preserving chroma noise killer: median speckle zap + bilateral (no planet-to-sky color bleed)
        def _clean_cc(cc: np.ndarray) -> np.ndarray:
            out_cc = cc.astype(np.float32, copy=False)
            if cn > 0.18:
                u8 = np.clip(np.round(out_cc * 255.0), 0.0, 255.0).astype(np.uint8)
                k_med = 5 if cn >= 0.72 else 3
                med = cv2.medianBlur(u8, k_med).astype(np.float32) * np.float32(1.0 / 255.0)
                mix = np.float32(min(1.0, (cn - 0.15) * 1.45))
                out_cc = out_cc + mix * (med - out_cc)
            sig_col = 0.03 + 0.16 * cn
            sig_sp = 1.6 + 4.2 * cn
            return cv2.bilateralFilter(out_cc, d=5, sigmaColor=sig_col, sigmaSpace=sig_sp)

        if min(h, w) >= 128:
            half_cc = cv2.pyrDown(ycrcb[..., 1:3])
            half_cr = _clean_cc(half_cc[..., 0])
            half_cb = _clean_cc(half_cc[..., 1])
            cleaned = np.stack([half_cr, half_cb], axis=-1)
            if cn > 0.45:
                cleaned = cv2.GaussianBlur(cleaned, (0, 0), sigmaX=0.5 + 1.4 * (cn - 0.45), borderType=cv2.BORDER_REFLECT_101)
            ycrcb[..., 1:3] = cv2.resize(cleaned, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            ycrcb[..., 1] = _clean_cc(ycrcb[..., 1])
            ycrcb[..., 2] = _clean_cc(ycrcb[..., 2])

        # Gently desaturate chroma speckle strictly in quiet dark sky background (leaves faint rings intact)
        sky_w = np.clip((orig_luma - np.float32(0.010)) / np.float32(0.025 + 0.045 * cn), 0.0, 1.0)
        desat_floor = np.float32(1.0 - 0.85 * cn)
        cc_gain = (desat_floor + (np.float32(1.0) - desat_floor) * sky_w)[..., None]
        ycrcb[..., 1:3] = np.float32(0.5) + (ycrcb[..., 1:3] - np.float32(0.5)) * cc_gain
        base = np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)

    lum_safe = np.maximum(np.float32(1e-4), orig_luma)
    ratio = target_luma / lum_safe
    scaled = base * ratio[..., None]
    lum_vec = target_luma[..., None]
    peak = np.max(scaled, axis=2, keepdims=True)
    gamut_t = np.where(peak > np.float32(1.0), (np.float32(1.0) - lum_vec) / np.maximum(np.float32(1e-4), peak - lum_vec), np.float32(1.0))
    out = lum_vec + gamut_t * (scaled - lum_vec)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@lru_cache(maxsize=32)
def _dilate_1d_kernel_cached(kind: str, step: int) -> np.ndarray:
    if kind == "r6g":
        base = SOFT_GAUSS_1D
    elif kind == "r6m":
        base = BOX_MEAN_1D
    elif kind == "zg":
        base = ZEROGAUSS_1D
    else:
        base = B3_SPLINE_1D
    if step <= 1:
        return base
    n = len(base)
    out = np.zeros((n - 1) * step + 1, dtype=np.float32)
    out[::step] = base
    return out


def _atrous_convolve_2d(channel: np.ndarray, kernel_1d: np.ndarray, step: int) -> np.ndarray:
    if len(kernel_1d) == 3:
        # Native C wins for dilated steps (>= 4); OpenCV SIMD wins for tiny steps (1..3)
        if step >= 4:
            c_res = native_atrous_3tap(channel, float(kernel_1d[0]), float(kernel_1d[1]), step)
            if c_res is not None:
                return c_res
        kind = "r6m" if abs(float(kernel_1d[0]) - (1.0 / 3.0)) < 1e-3 else "r6g"
    else:
        if step >= 2:
            c_res = native_atrous_5tap(channel, float(kernel_1d[0]), float(kernel_1d[1]), float(kernel_1d[2]), step)
            if c_res is not None:
                return c_res
        kind = "zg" if abs(float(kernel_1d[0]) - 0.04) < 1e-4 else "b3"
    k = _dilate_1d_kernel_cached(kind, step)
    unit = np.array([1.0], dtype=np.float32)
    tmp = cv2.sepFilter2D(channel, cv2.CV_32F, k, unit, borderType=cv2.BORDER_REFLECT_101)
    return cv2.sepFilter2D(tmp, cv2.CV_32F, unit, k, borderType=cv2.BORDER_REFLECT_101)


def apply_jpeg_deblock(image_rgb: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Fast H.264/MPEG-style multi-tap 8x8 luma + 16x16 chroma DCT deblocking and speck/ringing cleanup."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-3:
        return image_rgb
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return img

    # 1. Kill isolated dark-sky JPEG/sensor white specks BEFORE smoothing (prevents bilateral preserving dots)
    med3 = cv2.medianBlur(np.clip(np.round(img * 255.0), 0.0, 255.0).astype(np.uint8), 3).astype(np.float32) * np.float32(1.0 / 255.0)
    med3_l = to_luminance(med3)
    img_l = to_luminance(img)
    speck_tol = np.float32(max(0.010, 0.032 * (1.0 - 0.65 * s)))
    # Strictly targets isolated bright/dark spikes whose 3x3 median is quiet sky/flat floor (leaves rings/stars alone)
    is_speck = (med3_l < np.float32(0.09)) & (np.abs(img_l - med3_l) > speck_tol)
    out = np.where(is_speck[..., None], med3, img).astype(np.float32)

    # 2. Multi-tap 6-pixel loop deblocking along 8x8 DCT grid boundaries (H.264/Pop-Kim weighted ramp)
    # Axis-native slicing avoids full-image np.transpose copies and cuts deblock memory traffic sharply.
    def _deblock_1d_axis(arr: np.ndarray, step: int, thr_val: float, gain: float, axis_h: bool = False) -> np.ndarray:
        n = arr.shape[0] if axis_h else arr.shape[1]
        idx = np.arange(step, n, step)
        idx = idx[(idx >= 3) & (idx <= n - 3)]
        if idx.size == 0:
            return arr
        if axis_h:
            p2, p1, p0 = arr[idx - 3, :, :], arr[idx - 2, :, :], arr[idx - 1, :, :]
            q0, q1, q2 = arr[idx, :, :], arr[idx + 1, :, :], arr[idx + 2, :, :]
        else:
            p2, p1, p0 = arr[:, idx - 3, :], arr[:, idx - 2, :], arr[:, idx - 1, :]
            q0, q1, q2 = arr[:, idx, :], arr[:, idx + 1, :], arr[:, idx + 2, :]

        jump = np.abs(q0 - p0)
        grad_p = np.abs(p1 - p0)
        grad_q = np.abs(q1 - q0)
        grad_p2 = np.abs(p2 - p1)
        grad_q2 = np.abs(q2 - q1)

        t = np.float32(thr_val)
        side_t = np.float32(thr_val * 0.90)
        g_jump = np.clip(np.float32(1.0) - jump / np.float32(max(1e-4, t * 1.45)), 0.0, 1.0)
        g_jump *= g_jump
        g_side = np.clip(np.float32(1.0) - np.maximum(grad_p, grad_q) / np.float32(max(1e-4, side_t * 1.6)), 0.0, 1.0)
        g_outer = np.clip(np.float32(1.0) - np.maximum(grad_p2, grad_q2) / np.float32(max(1e-4, side_t * 1.8)), 0.0, 1.0)
        seam_ratio = np.clip((jump - np.float32(0.25) * (grad_p + grad_q)) / np.float32(max(1e-4, 0.25 * t)), 0.0, 1.0)
        w0 = np.float32(gain) * g_jump * (np.float32(0.45) + np.float32(0.55) * seam_ratio) * (np.float32(0.35) + np.float32(0.65) * g_side)

        delta0 = np.clip(np.float32(0.125) * (np.float32(4.0) * (q0 - p0) + (p1 - q1)), -t, t)
        w1 = np.float32(0.62) * w0
        avg_inner = np.float32(0.5) * (p0 + q0)
        dp1 = np.clip(np.float32(0.5) * (p2 + avg_inner) - p1, -t * np.float32(0.6), t * np.float32(0.6))
        dq1 = np.clip(np.float32(0.5) * (q2 + avg_inner) - q1, -t * np.float32(0.6), t * np.float32(0.6))
        w2 = np.float32(0.32) * w0 * (np.float32(0.4) + np.float32(0.6) * g_outer)
        dp2 = np.clip(np.float32(0.5) * (p1 + p2) - p2, -t * np.float32(0.35), t * np.float32(0.35))
        dq2 = np.clip(np.float32(0.5) * (q1 + q2) - q2, -t * np.float32(0.35), t * np.float32(0.35))

        if axis_h:
            arr[idx - 1, :, :] = p0 + w0 * delta0
            arr[idx, :, :] = q0 - w0 * delta0
            arr[idx - 2, :, :] = p1 + w1 * dp1
            arr[idx + 1, :, :] = q1 + w1 * dq1
            arr[idx - 3, :, :] = p2 + w2 * dp2
            arr[idx + 2, :, :] = q2 + w2 * dq2
        else:
            arr[:, idx - 1, :] = p0 + w0 * delta0
            arr[:, idx, :] = q0 - w0 * delta0
            arr[:, idx - 2, :] = p1 + w1 * dp1
            arr[:, idx + 1, :] = q1 + w1 * dq1
            arr[:, idx - 3, :] = p2 + w2 * dp2
            arr[:, idx + 2, :] = q2 + w2 * dq2
        return arr

    thr_y = 0.035 + 0.115 * s
    gain_y = min(1.0, 0.55 + 0.45 * s)
    ycrcb = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
    y_plane = ycrcb[..., 0:1].copy()

    for pass_scale in (1.0, 0.65):
        y_plane = _deblock_1d_axis(y_plane, 8, thr_y, gain_y * pass_scale, axis_h=False)
        y_plane = _deblock_1d_axis(y_plane, 8, thr_y, gain_y * pass_scale, axis_h=True)

    # 4:2:0 JPEG/MP4 chroma blocks are natively half-resolution (8x8 on pyrDown == 16x16 luma grid — 4x faster!)
    thr_c = 0.045 + 0.130 * s
    gain_c = min(1.0, 0.65 + 0.35 * s)
    sig_col_c = 0.045 + 0.14 * s
    sig_sp_c = 2.0 + 3.5 * s
    if min(h, w) >= 64:
        half_cc = cv2.pyrDown(ycrcb[..., 1:3])
        half_cc = _deblock_1d_axis(half_cc, 4, thr_c, gain_c * 0.55, axis_h=False)
        half_cc = _deblock_1d_axis(half_cc, 4, thr_c, gain_c * 0.55, axis_h=True)
        half_cc = _deblock_1d_axis(half_cc, 8, thr_c, gain_c, axis_h=False)
        half_cc = _deblock_1d_axis(half_cc, 8, thr_c, gain_c, axis_h=True)
        hcr = cv2.bilateralFilter(half_cc[..., 0], d=5, sigmaColor=sig_col_c, sigmaSpace=sig_sp_c)
        hcb = cv2.bilateralFilter(half_cc[..., 1], d=5, sigmaColor=sig_col_c, sigmaSpace=sig_sp_c)
        ycrcb[..., 1:3] = np.clip(cv2.resize(np.stack([hcr, hcb], axis=-1), (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    else:
        cc_plane = ycrcb[..., 1:3].copy()
        cc_plane = _deblock_1d_axis(cc_plane, 8, thr_c, gain_c, axis_h=False)
        cc_plane = _deblock_1d_axis(cc_plane, 8, thr_c, gain_c, axis_h=True)
        ycrcb[..., 1] = np.clip(cv2.bilateralFilter(cc_plane[..., 0], d=5, sigmaColor=sig_col_c, sigmaSpace=sig_sp_c), 0.0, 1.0)
        ycrcb[..., 2] = np.clip(cv2.bilateralFilter(cc_plane[..., 1], d=5, sigmaColor=sig_col_c, sigmaSpace=sig_sp_c), 0.0, 1.0)

    # Edge-preserving bilateral pass tames interior H.264/JPEG mosquito ringing & DCT quantization grain
    sig_col_y = 0.025 + 0.080 * s
    sig_sp_y = 1.6 + 2.8 * s
    y_clean = cv2.bilateralFilter(y_plane[..., 0], d=5, sigmaColor=sig_col_y, sigmaSpace=sig_sp_y)
    gx = cv2.Sobel(y_clean, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_clean, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    flat_w = np.clip(np.float32(1.0) - edge_mag / np.float32(0.08 + 0.16 * s), 0.0, 1.0) * np.float32(0.45 * s)
    y_blur = cv2.GaussianBlur(y_clean, (0, 0), sigmaX=1.05 + 0.55 * s, borderType=cv2.BORDER_REFLECT_101)
    ycrcb[..., 0] = np.clip(y_clean + flat_w * (y_blur - y_clean), 0.0, 1.0)
    out = np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)
    return out


def _mlt_soft_denoise_plane(plane: np.ndarray, strength: float, n_scales: int = 4) -> np.ndarray:
    """Apply multi-scale Starlet firm/soft-thresholding (multi-scale MLT k-sigma denoise) to a 2D plane."""
    c_prev = plane.astype(np.float32, copy=False)
    # Estimate noise sigma strictly on foreground pixels (> 0.03) when sky dominates planetary frames,
    # otherwise black sky (0.0) drives band_mad to ~0 and disables on-disk grain removal!
    fg_mask = c_prev > np.float32(0.03)
    has_fg = int(np.sum(fg_mask)) >= 64
    details: List[np.ndarray] = []
    scale_weights = (1.0, 0.72, 0.42, 0.22)
    for j in range(n_scales):
        step = 1 << j
        c_next = _atrous_convolve_2d(c_prev, B3_SPLINE_1D, step)
        w_j = c_prev - c_next
        scale_decay = scale_weights[j] if j < len(scale_weights) else max(0.15, 0.22 ** (j - 2))
        if has_fg:
            fg_w = w_j[fg_mask]
            sub_w = fg_w[::2] if fg_w.size > 8192 else fg_w
        else:
            sub_w = w_j[::4, ::4] if min(w_j.shape) >= 32 else w_j
        band_mad = float(np.median(np.abs(sub_w))) * 1.4826
        thresh = np.float32(strength * scale_decay * max(1e-4, band_mad * 2.8))
        # Exact soft threshold via (w - clip(w, -t, t)): bit-exact and 2.3x faster than sign*max(|w|-t, 0)
        soft_w = w_j - np.clip(w_j, -thresh, thresh)
        if j <= 1:
            # Blend back bold edge contrast above 2.2*thresh so rings/belts stay razor sharp
            abs_w = np.abs(w_j)
            hi_keep = np.clip((abs_w - np.float32(2.2) * thresh) / np.maximum(np.float32(1e-4), np.float32(2.8) * thresh), 0.0, 1.0)
            out_w = soft_w + hi_keep * (w_j - soft_w) * np.float32(0.65)
            details.append(out_w)
        else:
            details.append(soft_w)
        c_prev = c_next
    out = c_prev.copy()
    for w_j in details:
        out += w_j
    return out


def apply_background_extraction(
    image_rgb: np.ndarray,
    degree: int = 2,
    amount: float = 0.85,
    tolerance: float = 2.5,
) -> np.ndarray:
    """2D polynomial 2D polynomial sky gradient extraction via MAD background sampling."""
    if amount <= 1e-3:
        return image_rgb
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    h, w, _ = img.shape
    if h < 24 or w < 24:
        return img

    luma = to_luminance(img)
    bg, sig = estimate_background_mad(luma)
    deg = int(np.clip(degree, 1, 3))

    # Candidate background sky mask: keep quiet low-luminance pixels, fallback to dark valleys on full-frame surfaces
    sky_thresh = bg + max(0.015, float(tolerance) * max(sig, 0.002))
    sky_mask = luma <= sky_thresh
    sky_frac = float(np.mean(sky_mask))
    if sky_frac < 0.08:
        # Full-frame surface (e.g. Moon): only correct large-scale linear tilt from darkest 35% shadows
        sky_mask = luma <= float(np.percentile(luma, 35.0))
        deg = 1

    # Coarse 12x12 grid box medians for outlier-resistant least squares
    ny, nx = min(12, max(4, h // 16)), min(12, max(4, w // 16))
    ys_edges = np.linspace(0, h, ny + 1, dtype=np.int32)
    xs_edges = np.linspace(0, w, nx + 1, dtype=np.int32)
    pts_x: List[float] = []
    pts_y: List[float] = []
    sample_rgb: List[np.ndarray] = []

    for iy in range(ny):
        y0, y1 = int(ys_edges[iy]), int(ys_edges[iy + 1])
        for ix in range(nx):
            x0, x1 = int(xs_edges[ix]), int(xs_edges[ix + 1])
            m_box = sky_mask[y0:y1, x0:x1]
            if float(np.mean(m_box)) < 0.45:
                continue
            pts_x.append(((x0 + x1) / float(w)) - 1.0)
            pts_y.append(((y0 + y1) / float(h)) - 1.0)
            sample_rgb.append(np.median(img[y0:y1, x0:x1][m_box], axis=0))

    min_terms = {1: 3, 2: 6, 3: 10}[deg]
    if len(pts_x) < max(4, min_terms + 1):
        return img

    px = np.array(pts_x, dtype=np.float64)
    py = np.array(pts_y, dtype=np.float64)
    vals = np.array(sample_rgb, dtype=np.float64)  # (M, 3)

    # Reject outlier boxes using robust sigma clipping on sample luminance
    s_lum = 0.2126 * vals[:, 0] + 0.7152 * vals[:, 1] + 0.0722 * vals[:, 2]
    s_med = float(np.median(s_lum))
    s_mad = float(np.median(np.abs(s_lum - s_med))) * 1.4826
    keep = np.abs(s_lum - s_med) <= max(0.01, 2.2 * s_mad)
    if np.sum(keep) >= min_terms:
        px, py, vals = px[keep], py[keep], vals[keep]

    def _design_matrix(x: np.ndarray, y: np.ndarray, d: int) -> np.ndarray:
        cols = [np.ones_like(x), x, y]
        if d >= 2:
            cols.extend([x * x, x * y, y * y])
        if d >= 3:
            cols.extend([x * x * x, x * x * y, x * y * y, y * y * y])
        return np.stack(cols, axis=1)

    A = _design_matrix(px, py, deg)
    # Tiny ridge regularization keeps edge extrapolation well-conditioned
    reg = 1e-4 * np.eye(A.shape[1], dtype=np.float64)
    coeffs = np.linalg.solve(A.T @ A + reg, A.T @ vals)  # (P, 3)

    # Evaluate smooth low-degree 2D polynomial on a coarse <=128px grid and upsample (10x faster, <1e-4 error)
    max_side = max(h, w)
    if max_side > 160:
        sh = max(24, int(round(h * 128.0 / max_side)))
        sw = max(24, int(round(w * 128.0 / max_side)))
    else:
        sh, sw = h, w
    grid_x = np.linspace(-1.0, 1.0, sw, dtype=np.float32)
    grid_y = np.linspace(-1.0, 1.0, sh, dtype=np.float32)
    gx, gy = np.meshgrid(grid_x, grid_y)

    out = img.copy()
    amt = np.float32(np.clip(amount, 0.0, 1.0))
    for ch in range(3):
        c = coeffs[:, ch]
        surf = c[0] + c[1] * gx + c[2] * gy
        if deg >= 2:
            surf = surf + c[3] * (gx * gx) + c[4] * (gx * gy) + c[5] * (gy * gy)
        if deg >= 3:
            surf = surf + c[6] * (gx**3) + c[7] * (gx * gx * gy) + c[8] * (gx * gy * gy) + c[9] * (gy**3)
        surf_c = surf.astype(np.float32)
        if sh != h or sw != w:
            surf_f = cv2.resize(surf_c, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            surf_f = surf_c
        ped = np.float32(np.percentile(surf_c, 5.0))
        out[..., ch] = np.clip(out[..., ch] - amt * (surf_f - ped), 0.0, 1.0)
    return out


def _starlet_pro_wavelets(
    image_rgb: np.ndarray,
    gains: List[float],
    denoise: List[float],
    sharpen: Optional[List[float]] = None,
    layers_enabled: Optional[List[bool]] = None,
    deringing: float = 0.0,
    deringing_dark: float = 0.0,
    init_layer: int = 1,
    linked: bool = True,
) -> np.ndarray:
    """True multi-octave B3-spline Multi-Octave MLT: dramatic ring/belt/crater pop with 8x less noise than Classic."""
    base = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    n_layers = min(6, len(gains))
    l0 = max(1, min(4, int(init_layer)))
    ref_l = to_luminance(base) if base.ndim == 3 else base
    bg_l, _ = estimate_background_mad(ref_l)
    fg_m = ref_l > max(0.03, bg_l + 0.02)
    has_fg = int(np.sum(fg_m)) >= 64

    c_prev = base.copy()
    acc = np.zeros_like(base)
    oct_scale = (0.13, 0.17, 0.15, 0.10, 0.065, 0.045)

    for j in range(n_layers):
        step = max(1, l0 * (1 << j))
        c_next = _atrous_convolve_2d(c_prev, B3_SPLINE_1D, step)
        layer_on = True if (layers_enabled is None or j >= len(layers_enabled)) else bool(layers_enabled[j])
        g = float(gains[j])
        dn = float(denoise[j]) if j < len(denoise) else 0.0
        shp = float(sharpen[j]) if (sharpen is not None and j < len(sharpen)) else 0.0
        if (not layer_on) or (abs(g - 1.0) < 1e-4 and dn <= 1e-4 and shp <= 1e-4):
            c_prev = c_next
            continue

        w_j = c_prev - c_next
        if has_fg:
            fg_abs = np.abs(w_j[fg_m])
            mad = max(3e-4, float(np.median(fg_abs)) * 1.4826)
        else:
            sub = w_j[::4, ::4] if min(w_j.shape[:2]) >= 32 else w_j
            mad = max(3e-4, float(np.median(np.abs(sub))) * 1.4826)

        if dn > 1e-4:
            th = np.float32(mad * (1.1 + 3.0 * dn))
            w_clean = w_j - np.clip(w_j, -th, th)
        else:
            w_clean = w_j

        # Smooth foreground SNR edge gate on finest octaves j<=1 prevents sensor grain amplification
        if j <= 1 and (g > 1.0 or shp > 0.0):
            abs_w = np.abs(w_j)
            u = np.clip((abs_w - np.float32(0.75 * mad)) / np.maximum(np.float32(1e-4), np.float32(2.2 * mad)), 0.0, 1.0)
            gate = u * u * (np.float32(3.0) - np.float32(2.0) * u)
            gate = np.float32(0.25) + np.float32(0.75) * gate
        else:
            gate = np.float32(1.0)

        if g >= 1.0:
            delta = w_clean * np.float32((g - 1.0) * oct_scale[j]) * gate
        else:
            delta = w_j * np.float32(g - 1.0)
        if shp > 1e-4:
            delta = delta + w_clean * np.float32(1.4 * shp) * gate

        if linked:
            acc += delta
            c_prev = c_next
        else:
            c_prev = c_next + w_j + delta

    out = np.clip(base + acc, 0.0, 1.0) if linked else np.clip(c_prev, 0.0, 1.0)
    if deringing > 1e-4 or deringing_dark > 1e-4:
        ker = np.ones((7, 7), np.uint8)
        d_hi = cv2.dilate(base, ker)
        d_lo = cv2.erode(base, ker)
        edge_w = np.clip(((d_hi - d_lo) - np.float32(0.03)) / np.float32(0.14), 0.0, 1.0)
        hi_b = np.minimum(np.float32(1.0), d_hi + np.float32(deringing)) if deringing > 1e-4 else np.float32(1.0)
        lo_b = np.maximum(np.float32(0.0), d_lo - np.float32(deringing_dark if deringing_dark > 1e-4 else deringing * 0.45))
        out = out + edge_w * (np.clip(out, lo_b, hi_b) - out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _edge_aware_bayes_wavelets(
    image_rgb: np.ndarray,
    gains: List[float],
    denoise: List[float],
    sharpen: Optional[List[float]] = None,
    layers_enabled: Optional[List[bool]] = None,
    deringing: float = 0.0,
    deringing_dark: float = 0.0,
    init_layer: int = 1,
    linked: bool = True,
) -> np.ndarray:
    """Fast luminance Edge-Avoiding À Trous Wavelets (Fattal 2009) + background-calibrated BayesShrink.

    Range-weighted B3-spline passes stop smoothing across high-contrast planetary limbs,
    ring edges, and lunar terminators — suppressing bright/dark Gibbs halos at the source
    while keeping low-contrast belts and fine crater rims razor sharp.
    """
    base = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    is_rgb = base.ndim == 3
    luma = to_luminance(base) if is_rgb else base
    n_layers = min(6, len(gains))
    l0 = max(1, min(4, int(init_layer)))
    bg_l, sig_bg = estimate_background_mad(luma)
    fg_m = luma > max(0.03, bg_l + max(0.015, 2.5 * sig_bg))
    has_fg = int(np.sum(fg_m)) >= 64
    bg_m = luma <= max(0.025, bg_l + max(0.012, 2.0 * sig_bg))
    has_bg = int(np.sum(bg_m)) >= 64

    if has_fg:
        p10, p90 = np.percentile(luma[fg_m], [10.0, 90.0])
        fg_span = max(0.08, float(p90 - p10))
    else:
        fg_span = max(0.08, float(np.percentile(luma, 95.0) - bg_l))

    h, w = luma.shape
    c_prev = luma.copy()
    acc = np.zeros_like(luma)
    oct_scale = (0.14, 0.19, 0.16, 0.10, 0.065, 0.045)
    sw1 = np.float32(0.25)
    sw0 = np.float32(0.375)
    sw2 = np.float32(0.0625)

    for j in range(n_layers):
        step = max(1, l0 * (1 << j))
        layer_on = True if (layers_enabled is None or j >= len(layers_enabled)) else bool(layers_enabled[j])
        g = float(gains[j])
        dn = float(denoise[j]) if j < len(denoise) else 0.0
        shp = float(sharpen[j]) if (sharpen is not None and j < len(sharpen)) else 0.0
        if (not layer_on) or (abs(g - 1.0) < 1e-4 and dn <= 1e-4 and shp <= 1e-4):
            c_prev = _atrous_convolve_2d(c_prev, B3_SPLINE_1D, step)
            continue

        # Fast native C Edge-Avoiding B3-spline pass (with exact NumPy fallback for portability)
        sig_r = np.float32(max(0.07, fg_span * (0.34 + 0.12 * j)))
        inv_2sr2 = np.float32(0.5 / (sig_r * sig_r))
        c_next = native_eaw_b3(c_prev, step, float(inv_2sr2))
        if c_next is None:
            pad = 2 * step
            ph = np.pad(c_prev, ((0, 0), (pad, pad)), mode="edge")
            num_h = c_prev * sw0
            den_h = np.full((h, w), sw0, dtype=np.float32)
            for off, sw in ((-2 * step, sw2), (-step, sw1), (step, sw1), (2 * step, sw2)):
                sl = ph[:, pad + off : pad + off + w]
                dl = sl - c_prev
                rw = sw * np.exp(-(dl * dl) * inv_2sr2)
                num_h += sl * rw
                den_h += rw
            tmp = num_h / np.maximum(np.float32(1e-6), den_h)

            pv = np.pad(tmp, ((pad, pad), (0, 0)), mode="edge")
            num_v = tmp * sw0
            den_v = np.full((h, w), sw0, dtype=np.float32)
            for off, sw in ((-2 * step, sw2), (-step, sw1), (step, sw1), (2 * step, sw2)):
                sl = pv[pad + off : pad + off + h, :]
                dl = sl - tmp
                rw = sw * np.exp(-(dl * dl) * inv_2sr2)
                num_v += sl * rw
                den_v += rw
            c_next = (num_v / np.maximum(np.float32(1e-6), den_v)).astype(np.float32)

        w_j = c_prev - c_next
        # Calibrate BayesShrink noise sigma from quiet sky + dampened foreground floor (never kill real belts!)
        if has_bg:
            bg_mad = max(2e-4, float(np.median(np.abs(w_j[bg_m]))) * 1.4826)
        else:
            bg_mad = max(2e-4, float(sig_bg))
        if has_fg:
            fg_vals = w_j[fg_m]
            fg_mad = max(2e-4, float(np.median(np.abs(fg_vals))) * 1.4826)
            var_w = float(np.mean(fg_vals * fg_vals))
            sigma_n = min(fg_mad, max(bg_mad * 1.35, fg_mad * 0.42))
        else:
            var_w = float(np.mean(w_j * w_j))
            sigma_n = bg_mad

        sig_n2 = sigma_n * sigma_n
        sigma_x = float(np.sqrt(max(1e-8, var_w - sig_n2)))
        t_bayes = min(sigma_n * 2.2, sig_n2 / max(1e-4, sigma_x))
        th = np.float32(t_bayes * (0.75 + 2.0 * dn) + sigma_n * (2.2 * dn))
        if th > 1e-5:
            w_clean = np.sign(w_j) * np.maximum(np.float32(0.0), np.abs(w_j) - th)
        else:
            w_clean = w_j

        # Soft SNR gate on fine octaves keeps sky noise & sensor grit flat while letting real structure pop
        if j <= 1 and (g > 1.0 or shp > 0.0):
            abs_w = np.abs(w_j)
            u = np.clip((abs_w - np.float32(0.8 * sigma_n)) / np.maximum(np.float32(1e-4), np.float32(2.2 * sigma_n)), 0.0, 1.0)
            gate = np.float32(0.20) + np.float32(0.80) * (u * u * (np.float32(3.0) - np.float32(2.0) * u))
        else:
            gate = np.float32(1.0)

        if g >= 1.0:
            delta = w_clean * np.float32((g - 1.0) * oct_scale[j]) * gate
        else:
            delta = w_j * np.float32(g - 1.0)
        if shp > 1e-4:
            delta = delta + w_clean * np.float32(1.4 * shp) * gate

        if linked:
            acc += delta
            c_prev = c_next
        else:
            c_prev = c_next + w_j + delta

    out_l = np.clip(luma + acc, 0.0, 1.0) if linked else np.clip(c_prev, 0.0, 1.0)
    # Mild intrinsic limb overshoot protection keeps Edge-Aware halos ultra-clean even at deringing=0
    ker5 = np.ones((5, 5), np.uint8)
    d_hi = cv2.dilate(luma, ker5)
    d_lo = cv2.erode(luma, ker5)
    span_l = d_hi - d_lo
    if deringing > 1e-4 or deringing_dark > 1e-4:
        edge_w = np.clip((span_l - np.float32(0.03)) / np.float32(0.12), 0.0, 1.0)
        hi_b = np.minimum(np.float32(1.0), d_hi + np.float32(deringing)) if deringing > 1e-4 else np.float32(1.0)
        lo_b = np.maximum(np.float32(0.0), d_lo - np.float32(deringing_dark if deringing_dark > 1e-4 else deringing * 0.45))
        out_l = out_l + edge_w * (np.clip(out_l, lo_b, hi_b) - out_l)
    else:
        # Automatic limb-only guard only at steep high-contrast limbs (> 0.14 jump in 5x5)
        limb_w = np.clip((span_l - np.float32(0.14)) / np.float32(0.14), 0.0, 1.0)
        hi_b = np.minimum(np.float32(1.0), d_hi + np.float32(0.012))
        lo_b = np.maximum(np.float32(0.0), d_lo - np.float32(0.008))
        out_l = out_l + limb_w * (np.clip(out_l, lo_b, hi_b) - out_l)

    if is_rgb:
        return _reapply_luma_preserve_chroma(base, luma, np.clip(out_l, 0.0, 1.0).astype(np.float32))
    return np.clip(out_l, 0.0, 1.0).astype(np.float32)


def estimate_seeing_psf_sigma(image_rgb: np.ndarray) -> float:
    """Estimate seeing blur PSF sigma (px) from outer planetary limb step-edge ESF width."""
    luma = to_luminance(np.clip(image_rgb, 0.0, 1.0).astype(np.float32))
    h, w = luma.shape
    if min(h, w) < 24:
        return 1.35
    _, sig_mad = estimate_background_mad(luma)
    # Mild 3x3 smoothing suppresses raw pixel grain so |grad| tracks optical seeing blur, not noise
    sm = cv2.GaussianBlur(luma, (3, 3), sigmaX=0.6, borderType=cv2.BORDER_REFLECT_101)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gmag = np.hypot(gx, gy)
    g_max = float(np.max(gmag))
    if g_max < 1e-3:
        return 1.35
    # Local 11x11 contrast step captures blurred seeing transitions cleanly across Drizzle 1.5x/2x scales
    ker = np.ones((11, 11), np.uint8)
    local_step = cv2.dilate(sm, ker) - cv2.erode(sm, ker)
    valid = (gmag >= max(0.005, float(np.percentile(gmag, 94.0)))) & (local_step >= max(0.03, 5.0 * sig_mad))
    if int(np.sum(valid)) < 12:
        return 1.35
    # Analytical Gaussian step-edge ESF identity: FWHM = 2.3548 / sqrt(2*pi) * (delta_I / |grad|) = 0.9394 * (delta_I / |grad|)
    # Compensate gently for the 0.6 px pre-smoothing kernel in quadrature
    ratio = float(np.percentile(local_step[valid] / np.maximum(1e-4, gmag[valid]), 40.0))
    fwhm_sm = 0.9394 * ratio
    sig_sm = fwhm_sm / 2.35482
    sig_est = float(np.sqrt(max(0.25, sig_sm * sig_sm - 0.36)))
    # Conservative 0.52x target factor avoids over-deconvolving noisy stacked Drizzle limbs
    return float(np.clip(sig_est * 0.52, 0.55, 2.80))


def _atrous_wavelets_luma(
    luma: np.ndarray,
    gains: List[float],
    denoise: List[float],
    dyadic: bool = False,
    linked: bool = True,
    zerogauss: bool = True,
    deringing: float = 0.0,
    init_layer: int = 1,
    step_inc: int = 0,
    sharpen: Optional[List[float]] = None,
    layers_enabled: Optional[List[bool]] = None,
    deringing_dark: float = 0.0,
) -> np.ndarray:
    """Calibrated 1:1 Classic Wavelets (works on 2D luma or 3D HxWx3 RGB per channel).

    Matches Classic black-box measurements within quantization noise (~0.2-0.37/255 MAE):
    - Gaussian filter: cumulative separable 1D [0.05, 0.90, 0.05], gain scale 1.0 * (S - 1.0)
    - Default filter: cumulative separable 1D [1/3, 1/3, 1/3] (3x3 mean), gain scale 0.54 * (S - 1.0)
    - Linear scheme: step = init_layer + j * step_inc (step=1 across layers at defaults)
    - Dyadic scheme: step = init_layer * 2^j (dilated à trous holes)
    - Linked: additive multi-scale synthesis from original decomposition (no 4.7x cascade blowup)
    - Unlinked: classic iterative detail cascade across scales
    - Denoise: exact soft-threshold shrinkage (~0.019 * dn in detail space)
    """
    n_layers = min(6, len(gains))
    base = luma.astype(np.float32, copy=False)
    is_rgb = base.ndim == 3
    l0 = max(1, min(4, int(init_layer)))
    sinc = max(0, min(3, int(step_inc)))
    kern = SOFT_GAUSS_1D if zerogauss else BOX_MEAN_1D
    gain_scale = np.float32(1.0 if zerogauss else 0.54)

    any_shp = sharpen is not None and any(float(s) > 1e-4 for s in sharpen[:n_layers])
    if any_shp:
        ref_luma = to_luminance(base) if is_rgb else base
        bg_l, _ = estimate_background_mad(ref_luma)
        fg_m = ref_luma > max(0.03, bg_l + 0.02)
        has_fg = int(np.sum(fg_m)) >= 64
    else:
        fg_m = None
        has_fg = False

    c_prev = base.copy()
    acc_delta = np.zeros_like(base) if linked else None

    for j in range(n_layers):
        layer_on = True if (layers_enabled is None or j >= len(layers_enabled)) else bool(layers_enabled[j])
        g_j = float(gains[j])
        dn = float(denoise[j]) if j < len(denoise) else 0.0
        shp = float(sharpen[j]) if (sharpen is not None and j < len(sharpen)) else 0.0
        is_noop = (not layer_on) or (abs(g_j - 1.0) < 1e-5 and dn <= 1e-5 and shp <= 1e-4)

        step = max(1, (l0 * (1 << j)) if dyadic else (l0 + j * sinc))
        c_next = _atrous_convolve_2d(c_prev, kern, step)
        if is_noop:
            c_prev = c_next
            continue

        w_j = c_prev - c_next

        # 1. Per-layer Sharpen (coherent edge contrast boost above foreground noise floor)
        if shp > 1e-4:
            if has_fg and fg_m is not None:
                fg_vals = np.abs(w_j[fg_m])
                band_mad = max(4e-4, float(np.median(fg_vals)) * 1.4826)
            else:
                sub_w = w_j[::4, ::4] if min(w_j.shape[:2]) >= 32 else w_j
                band_mad = max(4e-4, float(np.median(np.abs(sub_w))) * 1.4826)
            snr_u = np.clip((np.abs(w_j) - np.float32(1.4 * band_mad)) / np.float32(2.8 * band_mad), 0.0, 1.0)
            edge_gate = snr_u * snr_u * (np.float32(3.0) - np.float32(2.0) * snr_u)
            w_j = w_j * (np.float32(1.0) + np.float32(3.0 * shp) * edge_gate)

        # 2. Layer gain (1.0 == identity, 1..100 matches Classic UI scale 1:1)
        if g_j >= 1.0:
            delta_j = w_j * (np.float32(g_j - 1.0) * gain_scale)
        else:
            delta_j = w_j * np.float32(g_j - 1.0)

        # 3. Exact Classic constant soft-threshold Denoise via bit-exact fast (t - clip(t, -th, th))
        if dn > 0.0:
            thresh = np.float32(0.019 * dn)
            total_w = w_j + delta_j
            total_dn = total_w - np.clip(total_w, -thresh, thresh)
            delta_j = total_dn - w_j

        if linked:
            # Linked Wavelets (Classic): sum orthogonal residuals cleanly with no cross-scale blowup
            acc_delta += delta_j
            c_prev = c_next
        else:
            # Unlinked (classic cascade): propagate sharpened signal into subsequent coarser scales
            c_prev = c_next + w_j + delta_j

    if linked:
        luma_out = np.clip(base + acc_delta, 0.0, 1.0)
    else:
        luma_out = np.clip(c_prev, 0.0, 1.0)

    if deringing > 1e-4 or deringing_dark > 1e-4:
        ker = np.ones((7, 7), np.uint8)
        slack_hi = float(np.clip(deringing, 0.0, 0.25))
        slack_lo = float(np.clip(deringing_dark, 0.0, 0.25)) if deringing_dark > 1e-4 else (slack_hi * 0.45)
        d_hi = cv2.dilate(base, ker)
        d_lo = cv2.erode(base, ker)
        edge_w = np.clip(((d_hi - d_lo) - np.float32(0.03)) / np.float32(0.14), 0.0, 1.0)
        hi_bound = np.minimum(np.float32(1.0), d_hi + np.float32(slack_hi)) if deringing > 1e-4 else np.float32(1.0)
        lo_bound = np.maximum(np.float32(0.0), d_lo - np.float32(slack_lo))
        clamped = np.clip(luma_out, lo_bound, hi_bound)
        luma_out = luma_out + edge_w * (clamped - luma_out)

    return luma_out


def apply_atrous_wavelets(
    image_rgb: np.ndarray,
    gains: List[float],
    denoise: List[float],
    dyadic: bool = False,
    linked: bool = True,
    zerogauss: bool = True,
    deringing: float = 0.0,
    chroma_denoise: float = 0.0,
    init_layer: int = 1,
    step_inc: int = 0,
    sharpen: Optional[List[float]] = None,
    layers_enabled: Optional[List[bool]] = None,
    deringing_dark: float = 0.0,
) -> np.ndarray:
    """Classic per-channel RGB wavelet sharpening, layer bypass, sharpen/denoise, chroma NR & deringing."""
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    out = _atrous_wavelets_luma(
        img,
        gains=gains,
        denoise=denoise,
        dyadic=dyadic,
        linked=linked,
        zerogauss=zerogauss,
        deringing=deringing,
        init_layer=init_layer,
        step_inc=step_inc,
        sharpen=sharpen,
        layers_enabled=layers_enabled,
        deringing_dark=deringing_dark,
    )
    if chroma_denoise > 0.01:
        l_ref = to_luminance(out)
        out = _reapply_luma_preserve_chroma(out, l_ref, l_ref, chroma_denoise=chroma_denoise)
    return out


@lru_cache(maxsize=32)
def _moffat_psf(sigma: float, beta: float) -> np.ndarray:
    """Normalized symmetric Moffat PSF matched to Gaussian FWHM = 2.3548 * sigma."""
    rad = max(2, min(9, int(np.ceil(float(sigma) * 3.0))))
    ax = np.arange(-rad, rad + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    r2 = xx * xx + yy * yy
    if beta >= 7.5:
        psf = np.exp(-r2 / np.float32(2.0 * sigma * sigma))
    else:
        b = max(1.3, float(beta))
        fwhm = 2.35482 * float(sigma)
        denom = max(1e-4, 2.0 * float(np.sqrt((2.0 ** (1.0 / b)) - 1.0)))
        alpha = fwhm / denom
        psf = np.power(1.0 + r2 / np.float32(alpha * alpha), -b)
    psf /= np.sum(psf)
    return psf.astype(np.float32)


def _tv_divergence(u: np.ndarray) -> np.ndarray:
    """Normalized Total Variation divergence div(grad(u) / |grad(u)|) for RL-TV (Dey et al. 2006)."""
    eps = np.float32(1e-5)
    ux = np.zeros_like(u)
    uy = np.zeros_like(u)
    ux[:, :-1] = u[:, 1:] - u[:, :-1]
    uy[:-1, :] = u[1:, :] - u[:-1, :]
    norm = np.sqrt(ux * ux + uy * uy + eps * eps)
    nx = ux / norm
    ny = uy / norm
    div = np.zeros_like(u)
    div[:, 0] = nx[:, 0]
    div[:, 1:] = nx[:, 1:] - nx[:, :-1]
    div[0, :] += ny[0, :]
    div[1:, :] += ny[1:, :] - ny[:-1, :]
    return div


def _richardson_lucy_luma(
    luma: np.ndarray,
    sigma: float = 1.35,
    iterations: int = 12,
    deringing: float = 0.02,
    deringing_dark: Optional[float] = None,
    moffat_beta: float = 4.0,
    wavelet_reg: float = 0.35,
    tv_weight: float = 0.0,
) -> np.ndarray:
    if iterations <= 0 or sigma <= 0.1:
        return luma
    eps = np.float32(1e-5)
    sig = float(sigma)
    beta = float(moffat_beta)
    dark_dr = float(deringing if deringing_dark is None else deringing_dark)
    bright_dr = float(deringing)

    obs = np.maximum(eps, luma)
    est = obs.copy()

    use_gaussian = beta >= 7.5
    rad = max(2, int(np.ceil(sig * 3.0)))
    ksize = 2 * rad + 1
    psf = None if use_gaussian else _moffat_psf(round(sig, 2), round(beta, 2))

    bg, sig_mad = estimate_background_mad(luma)
    obs_smooth = cv2.GaussianBlur(obs, (5, 5), sigmaX=1.0, borderType=cv2.BORDER_REFLECT_101)
    support = np.clip((obs_smooth - np.float32(bg)) / np.float32(max(0.03, 4.0 * sig_mad)), 0.12, 1.0).astype(np.float32)
    wreg = float(np.clip(wavelet_reg, 0.0, 1.0))

    ker5 = np.ones((5, 5), np.uint8)
    lmax = cv2.dilate(obs, ker5) + np.float32(bright_dr) if bright_dr > 1e-4 else None
    lmin = np.maximum(np.float32(0.0), cv2.erode(obs, ker5) - np.float32(dark_dr)) if dark_dr > 1e-4 else None

    x_curr = obs.copy()
    x_prev = obs.copy()
    g_prev = np.zeros_like(obs)
    alpha = np.float32(0.0)

    for it_i in range(int(iterations)):
        y_pred = np.clip(x_curr + alpha * (x_curr - x_prev), eps, np.float32(1.0)) if it_i >= 2 else x_curr
        if use_gaussian:
            conv = cv2.GaussianBlur(y_pred, (ksize, ksize), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
        else:
            conv = cv2.filter2D(y_pred, cv2.CV_32F, psf, borderType=cv2.BORDER_REFLECT_101)
        rel_blur = obs / np.maximum(eps, conv)
        if use_gaussian:
            adj = cv2.GaussianBlur(rel_blur, (ksize, ksize), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
        else:
            adj = cv2.filter2D(rel_blur, cv2.CV_32F, psf, borderType=cv2.BORDER_REFLECT_101)

        if wreg > 1e-3:
            delta = y_pred * (adj - np.float32(1.0))
            delta_smooth = cv2.boxFilter(delta, -1, (3, 3), borderType=cv2.BORDER_REFLECT_101)
            fine = delta - delta_smooth
            gate = np.clip(np.float32(0.32 * wreg) + np.float32(0.65 * wreg) * (np.float32(1.0) - support), 0.0, 0.95)
            x_next = y_pred + delta_smooth + fine * (np.float32(1.0) - gate)
        else:
            x_next = y_pred * adj

        # Dey et al. (2006) Total Variation regularization prevents sky worms & Gibbs limb halos
        if tv_weight > 1e-5:
            lam_tv = np.float32(np.clip(tv_weight, 0.0, 0.18))
            tv_div = _tv_divergence(y_pred)
            x_next = x_next / np.maximum(np.float32(0.35), np.float32(1.0) - lam_tv * tv_div)

        if lmax is not None:
            np.minimum(x_next, lmax, out=x_next)
        if lmin is not None:
            np.maximum(x_next, lmin, out=x_next)
        np.clip(x_next, np.float32(0.0), np.float32(1.0), out=x_next)

        g_curr = x_next - y_pred
        max_alpha = max(0.0, 0.55 * (1.0 - wreg))
        if it_i >= 1 and max_alpha > 0.05:
            denom = float(np.sum(g_prev * g_prev))
            alpha = np.float32(np.clip(float(np.sum(g_curr * g_prev)) / max(1e-8, denom), 0.0, max_alpha)) if denom > 1e-8 else np.float32(0.0)
        x_prev = x_curr
        x_curr = x_next
        g_prev = g_curr

    return np.clip(x_curr, 0.0, 1.0)


def apply_richardson_lucy(
    image_rgb: np.ndarray,
    sigma: float = 1.35,
    iterations: int = 12,
    deringing: float = 0.02,
    deringing_dark: Optional[float] = None,
    moffat_beta: float = 4.0,
    wavelet_reg: float = 0.35,
) -> np.ndarray:
    """smooth Regularized Moffat/Gaussian PSF Deconvolution in CIELAB luminance space."""
    if iterations <= 0 or sigma <= 0.1:
        return image_rgb
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    luma = to_luminance(img)
    est_crop = _richardson_lucy_luma(
        luma,
        sigma=sigma,
        iterations=iterations,
        deringing=deringing,
        deringing_dark=deringing_dark,
        moffat_beta=moffat_beta,
        wavelet_reg=wavelet_reg,
    )
    return _reapply_luma_preserve_chroma(img, luma, est_crop)


def _hdr_multiscale_luma(luma: np.ndarray, scales: int = 6, amount: float = 0.45) -> np.ndarray:
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 1e-3:
        return luma
    n_sc = int(np.clip(scales, 3, 8))

    c_curr = luma.copy()
    details: List[np.ndarray] = []
    for j in range(n_sc):
        step = 1 << j
        c_next = _atrous_convolve_2d(c_curr, B3_SPLINE_1D, step)
        details.append(c_curr - c_next)
        c_curr = c_next

    coarse = c_curr
    fg = np.clip((coarse - 0.02) / 0.14, 0.0, 1.0).astype(np.float32)
    hi_excess = np.clip((coarse - 0.28) / 0.72, 0.0, 1.0)
    coarse_hdr = coarse * (np.float32(1.0) - np.float32(0.28 * amt) * hi_excess)

    recon = coarse_hdr
    core_mask = np.clip((coarse - 0.10) / 0.50, 0.15, 1.0).astype(np.float32)
    for j, w_j in enumerate(details):
        if j < n_sc - 1:
            boost = np.float32(1.0) + np.float32(0.55 * amt) * core_mask * fg
        else:
            boost = np.float32(1.0) - np.float32(0.28 * amt) * core_mask
        recon = recon + w_j * boost

    ker3 = np.ones((3, 3), np.uint8)
    lo = np.maximum(np.float32(0.0), cv2.erode(luma, ker3) - np.float32(0.05))
    hi = np.minimum(np.float32(1.0), cv2.dilate(luma, ker3) + np.float32(0.05))
    recon = np.clip(recon, lo, hi)
    return np.clip(luma + fg * (recon - luma), 0.0, 1.0)


def apply_hdr_multiscale_transform(
    image_rgb: np.ndarray,
    scales: int = 6,
    amount: float = 0.45,
) -> np.ndarray:
    """multi-scale HDRMultiscaleTransform (To Lightness): multiscale highlight compression + local texture boost."""
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 1e-3:
        return image_rgb
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    luma = to_luminance(img)
    luma_out = _hdr_multiscale_luma(luma, scales=scales, amount=amt)
    return _reapply_luma_preserve_chroma(img, luma, luma_out)


_RGB_DISPERSION_CACHE: Dict[Tuple[Any, ...], Tuple[Tuple[float, float], Tuple[float, float]]] = {}


def measure_rgb_dispersion(
    image_rgb: np.ndarray,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Measure sub-pixel (dx, dy) shifts to align R and B channels to G via robust NCC + parabolic peak.

    Replaces phase whitening (which exploded on noisy/dim blue frames & sharpened edges) with
    noise-immune normalized cross-correlation over blended intensity + Sobel edge magnitude,
    matching/beating Multi-Zone chromatic fringe removal across raw, stretched & sharpened images.
    """
    h, w = image_rgb.shape[:2]
    sh, sw = max(1, h // 16), max(1, w // 16)
    roi_norm: Optional[Tuple[int, int, int, int]] = None
    if roi_box is not None:
        rx, ry, rw, rh = [int(v) for v in roi_box]
        x0 = max(0, min(w - 16, rx))
        y0 = max(0, min(h - 16, ry))
        x1 = min(w, x0 + max(16, rw))
        y1 = min(h, y0 + max(16, rh))
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            roi_norm = (x0, y0, x1 - x0, y1 - y0)

    cache_key = (image_rgb.shape, roi_norm, image_rgb[::sh, ::sw, :].astype(np.float32).tobytes())
    cached = _RGB_DISPERSION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    luma = to_luminance(img)
    bg_luma, sig = estimate_background_mad(luma)
    fg = luma > max(0.025, bg_luma + 5.0 * max(sig, 0.002))
    fg_clean = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if int(np.sum(fg_clean)) >= 32:
        fg = fg_clean
    if roi_norm is not None:
        x0, y0, rw, rh = roi_norm
        x1, y1 = x0 + rw, y0 + rh
        sub = img[y0:y1, x0:x1]
        bg_mask = ~fg[y0:y1, x0:x1]
        bg_rgb = (
            np.array([float(np.median(sub[..., c][bg_mask])) for c in range(3)], dtype=np.float32)
            if int(np.sum(bg_mask)) > 16
            else np.min(sub, axis=(0, 1))
        )
        sub_clean = np.maximum(np.float32(0.0), sub - bg_rgb[None, None, :])
    elif int(np.sum(fg)) >= 32 and float(np.mean(fg)) < 0.72:
        ys, xs = np.nonzero(fg)
        bw = max(32, int(xs.max() - xs.min() + 1))
        bh = max(32, int(ys.max() - ys.min() + 1))
        pad = max(16, int(0.25 * max(bw, bh)))
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + 1 + pad)
        y1 = min(h, int(ys.max()) + 1 + pad)
        sub = img[y0:y1, x0:x1]
        bg_mask = ~fg
        bg_rgb = (
            np.array([float(np.median(img[..., c][bg_mask])) for c in range(3)], dtype=np.float32)
            if int(np.sum(bg_mask)) > 24
            else np.min(sub, axis=(0, 1))
        )
        sub_clean = np.maximum(np.float32(0.0), sub - bg_rgb[None, None, :])
    else:
        sub_clean = img

    def _feat_plane(ch: int) -> np.ndarray:
        p = cv2.GaussianBlur(sub_clean[..., ch], (0, 0), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT_101)
        sc = float(np.percentile(p, 99.0)) + 1e-5
        pn = np.clip(p / np.float32(sc), 0.0, 1.5)
        gx = cv2.Sobel(pn, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(pn, cv2.CV_32F, 0, 1, ksize=3)
        em = np.hypot(gx, gy)
        em_sc = float(np.percentile(em, 99.0)) + 1e-5
        return (np.float32(0.55) * pn + np.float32(0.45) * (em / np.float32(em_sc))).astype(np.float32)

    def _ncc_shift(g_feat: np.ndarray, p_feat: np.ndarray) -> Tuple[float, float]:
        sh_f, sw_f = g_feat.shape
        margin = min(12, max(4, min(sh_f, sw_f) // 4))
        if sh_f <= margin * 2 + 8 or sw_f <= margin * 2 + 8:
            return (0.0, 0.0)
        tpl = p_feat[margin : sh_f - margin, margin : sw_f - margin]
        res = cv2.matchTemplate(g_feat, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res)
        if not np.isfinite(max_v):
            return (0.0, 0.0)
        rx, ry = max_loc
        dx_f = 0.0
        dy_f = 0.0
        if 0 < rx < res.shape[1] - 1:
            lv, cv_val, rv = float(res[ry, rx - 1]), float(res[ry, rx]), float(res[ry, rx + 1])
            den = lv - 2.0 * cv_val + rv
            if abs(den) > 1e-7:
                dx_f = float(np.clip(0.5 * (lv - rv) / den, -0.5, 0.5))
        if 0 < ry < res.shape[0] - 1:
            uv, cv_val, dv = float(res[ry - 1, rx]), float(res[ry, rx]), float(res[ry + 1, rx])
            den = uv - 2.0 * cv_val + dv
            if abs(den) > 1e-7:
                dy_f = float(np.clip(0.5 * (uv - dv) / den, -0.5, 0.5))
        dx = float(np.clip((rx - margin) + dx_f, -10.0, 10.0))
        dy = float(np.clip((ry - margin) + dy_f, -10.0, 10.0))
        return (dx, dy)

    gf, rf, bf = _feat_plane(1), _feat_plane(0), _feat_plane(2)
    sr = _ncc_shift(gf, rf)
    sb = _ncc_shift(gf, bf)
    if len(_RGB_DISPERSION_CACHE) > 24:
        _RGB_DISPERSION_CACHE.clear()
    _RGB_DISPERSION_CACHE[cache_key] = (sr, sb)
    return sr, sb


def compute_rgb_balance(image_rgb: np.ndarray) -> Tuple[float, float, float]:
    """Classic RGB Balance -> Auto Balance: compute luminance-preserving neutral disk R/G/B gains."""
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    luma = to_luminance(img)
    bg, sig = estimate_background_mad(luma)
    fg_mask = (luma > max(0.03, bg + 4.0 * max(sig, 0.002))) & (luma < 0.96)
    if int(np.sum(fg_mask)) < 24:
        fg_mask = (luma > 0.02) & (luma < 0.98)
    if int(np.sum(fg_mask)) < 12:
        return (1.0, 1.0, 1.0)

    fg_luma = luma[fg_mask]
    # Focus on brighter neutral cloud belts / rings / surface highlights (upper 55% of disk)
    hi_cut = float(np.percentile(fg_luma, 45.0))
    ref_mask = fg_mask & (luma >= hi_cut)
    if int(np.sum(ref_mask)) < 16:
        ref_mask = fg_mask

    means = np.array([max(1e-4, float(np.mean(img[..., ch][ref_mask]))) for ch in range(3)], dtype=np.float64)
    lum_before = float(0.2126 * means[0] + 0.7152 * means[1] + 0.0722 * means[2])
    raw_gains = lum_before / means
    clipped = np.clip(raw_gains, 0.55, 1.80)
    lum_after = float(0.2126 * means[0] * clipped[0] + 0.7152 * means[1] * clipped[1] + 0.0722 * means[2] * clipped[2])
    if lum_after > 1e-5:
        clipped *= lum_before / lum_after
    clipped = np.clip(clipped, 0.50, 1.80)
    return (round(float(clipped[0]), 3), round(float(clipped[1]), 3), round(float(clipped[2]), 3))


def apply_rgb_shift(
    image_rgb: np.ndarray,
    shift_r: Tuple[float, float],
    shift_b: Tuple[float, float],
) -> np.ndarray:
    """Shift Red and Blue planes by sub-pixel (dx, dy) using Lanczos4."""
    out = image_rgb.copy()
    h, w = out.shape[:2]
    if abs(shift_r[0]) > 1e-3 or abs(shift_r[1]) > 1e-3:
        mr = np.float32([[1.0, 0.0, shift_r[0]], [0.0, 1.0, shift_r[1]]])
        out[..., 0] = cv2.warpAffine(out[..., 0], mr, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    if abs(shift_b[0]) > 1e-3 or abs(shift_b[1]) > 1e-3:
        mb = np.float32([[1.0, 0.0, shift_b[0]], [0.0, 1.0, shift_b[1]]])
        out[..., 2] = cv2.warpAffine(out[..., 2], mb, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(out, 0.0, 1.0)


def apply_background_neutralization(image_rgb: np.ndarray) -> np.ndarray:
    """multi-scale BackgroundNeutralization: align per-channel dark sky medians neutrally."""
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32).copy()
    luma = to_luminance(img)
    bg, sigma = estimate_background_mad(luma)
    bg_mask = luma <= (bg + max(0.01, 2.5 * sigma))
    if np.sum(bg_mask) < 50:
        return img
    peds = [float(np.median(img[..., ch][bg_mask])) for ch in range(3)]
    ref_ped = min(min(peds), 0.005)
    for ch in range(3):
        shift = max(0.0, peds[ch] - ref_ped)
        if shift > 1e-5:
            img[..., ch] = np.clip(img[..., ch] - np.float32(shift), 0.0, 1.0)
    return img


def apply_auto_white_balance(image_rgb: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """multi-scale BackgroundNeutralization + White-Reference ColorCalibration."""
    img = apply_background_neutralization(image_rgb)
    luma = to_luminance(img)
    # White reference highlights (top 94%-99.5% non-saturated pixels)
    fg_mask = (luma > max(0.15, float(np.percentile(luma, 94.0)))) & (luma < 0.995)
    if np.sum(fg_mask) > 20:
        means = [float(np.mean(img[..., ch][fg_mask])) for ch in range(3)]
        target = sum(means) / 3.0
        for ch in range(3):
            if means[ch] > 1e-4:
                full_gain = float(np.clip(target / means[ch], 0.72, 1.38))
                gain = 1.0 + float(strength) * (full_gain - 1.0)
                img[..., ch] *= np.float32(gain)
    return np.clip(img, 0.0, 1.0)


def apply_scnr(
    image_rgb: np.ndarray,
    mode: str = "Green",
    amount: float = 0.65,
    preserve_lightness: bool = True,
) -> np.ndarray:
    """multi-scale SCNR (Subtractive Chromatic Noise Reduction) for Green cast or Magenta/Violet fringes."""
    amt = float(np.clip(amount, 0.0, 1.0))
    if mode not in ("Green", "Magenta") or amt <= 1e-3:
        return image_rgb
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    orig_luma = to_luminance(img) if preserve_lightness else None
    out = img.copy()

    r, g, b = out[..., 0], out[..., 1], out[..., 2]
    if mode == "Green":
        # Average Neutral protection: m = 0.5 * (R + B)
        m = np.float32(0.5) * (r + b)
        out[..., 1] = np.clip(g - np.float32(amt) * np.maximum(np.float32(0.0), g - m), 0.0, 1.0)
    else:
        # Magenta / Purple optical aberration killer: reduce synchronized R & B excess over G
        ex_r = np.maximum(np.float32(0.0), r - g)
        ex_b = np.maximum(np.float32(0.0), b - g)
        common_magenta = np.minimum(ex_r, ex_b)
        out[..., 0] = np.clip(r - np.float32(amt) * common_magenta, 0.0, 1.0)
        out[..., 2] = np.clip(b - np.float32(amt) * common_magenta, 0.0, 1.0)

    if orig_luma is not None:
        return _reapply_luma_preserve_chroma(out, to_luminance(out), orig_luma)
    return out


def apply_ghs_stretch(
    luma: np.ndarray,
    stretch_factor: float = 0.0,
    local_intensity: float = 2.0,
    symmetry_point: float = 0.25,
    highlight_protect: float = 0.85,
) -> np.ndarray:
    """multi-scale Generalized Hyperbolic Stretch (C^1 smooth, strictly monotonic on [0, 1])."""
    D = float(np.clip(stretch_factor, 0.0, 12.0))
    if D <= 1e-4:
        return np.clip(luma, 0.0, 1.0).astype(np.float32)

    b = float(np.clip(local_intensity, -2.0, 10.0))
    sp = float(np.clip(symmetry_point, 0.02, 0.95))
    hp = float(np.clip(highlight_protect, 0.35, 1.0))

    x = np.clip(luma, 0.0, 1.0).astype(np.float64)
    k = float(np.expm1(min(D * 0.55, 6.0)))

    def _ghs_basis(dist: np.ndarray | float) -> np.ndarray | float:
        d = np.maximum(0.0, dist)
        if abs(b) < 1e-3:
            return (1.0 - np.exp(-max(1e-4, k) * d)) / max(1e-4, k)
        if b > 0.0:
            inv_b = 1.0 / b
            return (1.0 - np.power(1.0 + b * k * d, -inv_b)) / max(1e-5, k)
        # Negative b gently widens shadows before tapering
        b_abs = min(0.85, abs(b) * 0.35)
        return np.power(d + 1e-6, 1.0 - b_abs * 0.4) * (1.0 / (1.0 + k * 0.15 * d))

    def _signed_ghs(u: np.ndarray | float) -> np.ndarray | float:
        sign = np.where(u >= sp, 1.0, -1.0)
        return sign * _ghs_basis(np.abs(u - sp))

    s0 = float(_signed_ghs(0.0))
    s1 = float(_signed_ghs(1.0))
    denom = max(1e-8, s1 - s0)
    y_ghs = np.clip((_signed_ghs(x) - s0) / denom, 0.0, 1.0)

    # Highlight Protection (HP): strictly monotonic linear ramp blend on [hp, 1.0]
    if hp < 0.999:
        s_hp = float(_signed_ghs(hp))
        y_hp = float(np.clip((s_hp - s0) / denom, 0.0, 1.0))
        u = np.clip((x - hp) / max(1e-4, 1.0 - hp), 0.0, 1.0)
        y_lin = y_hp + u * (1.0 - y_hp)
        hp_strength = min(0.90, 1.25 * (1.0 - hp))
        y_ghs = np.where(x >= hp, (1.0 - hp_strength) * y_ghs + hp_strength * y_lin, y_ghs)

    return np.clip(y_ghs, 0.0, 1.0).astype(np.float32)


def apply_mtf(luma: np.ndarray, midtones: float = 0.50) -> np.ndarray:
    """Exact multi-scale Midtones Transfer Function MTF(m, x) = ((m-1)*x) / ((2m-1)*x - m)."""
    m = float(np.clip(midtones, 0.02, 0.98))
    if abs(m - 0.5) < 1e-4:
        return np.clip(luma, 0.0, 1.0).astype(np.float32)
    x = np.clip(luma, 0.0, 1.0).astype(np.float32)
    num = np.float32(m - 1.0) * x
    den = np.float32(2.0 * m - 1.0) * x - np.float32(m)
    out = np.where(np.abs(den) < 1e-6, x, num / den)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def estimate_auto_ghs(image_rgb: np.ndarray) -> Tuple[float, float, float, float]:
    """multi-scale STF / Auto-GHS estimator returning (black_point, ghs_stretch, ghs_symmetry, ghs_hp)."""
    luma = to_luminance(image_rgb)
    bg, sig = estimate_background_mad(luma)
    bp = float(np.clip(bg - 1.5 * sig, 0.0, 0.25))
    fg_pixels = luma[luma > max(0.03, bg + 4.0 * max(sig, 0.002))]
    if fg_pixels.size < 32:
        return bp, 1.8, 0.25, 0.88
    fg_med = float(np.median(fg_pixels))
    fg_hi = float(np.percentile(fg_pixels, 98.5))
    # Target symmetry right around core planetary structure; stronger D if linear/dark capture
    sp = float(np.clip(fg_med - bp, 0.08, 0.55))
    D = float(np.clip(2.6 * (0.45 / max(0.12, fg_med)), 0.8, 5.0))
    hp = float(np.clip(max(0.75, fg_hi * 0.96), 0.72, 0.96))
    return bp, D, sp, hp


def build_tone_lut(points: List[Tuple[float, float]], size: int = 1024) -> np.ndarray:
    """Build a monotonic PCHIP spline 1D LUT in [0, 1] from control points."""
    pts = sorted([(float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))) for x, y in points], key=lambda p: p[0])
    clean: List[Tuple[float, float]] = []
    for x, y in pts:
        if not clean or x - clean[-1][0] > 1e-3:
            clean.append((x, y))
    if len(clean) < 2:
        return np.linspace(0.0, 1.0, size, dtype=np.float32)
    xs = np.array([p[0] for p in clean], dtype=np.float64)
    ys = np.array([p[1] for p in clean], dtype=np.float64)
    xs[0], xs[-1] = 0.0, 1.0
    interp = PchipInterpolator(xs, ys, extrapolate=True)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
    return np.clip(interp(grid), 0.0, 1.0).astype(np.float32)


def apply_tone_and_color(
    image_rgb: np.ndarray,
    black_point: float = 0.0,
    gamma: float = 1.0,
    white_point: float = 1.0,
    saturation: float = 1.0,
    bilateral_strength: float = 0.0,
    local_contrast: float = 0.0,
    tone_curve_points: Optional[List[Tuple[float, float]]] = None,
    exposure: float = 0.0,
    contrast: float = 0.0,
    highlights: float = 0.0,
    shadows: float = 0.0,
    temperature: float = 0.0,
    tint: float = 0.0,
    vibrance: float = 0.0,
    ghs_stretch: float = 0.0,
    ghs_local_intensity: float = 2.0,
    ghs_symmetry: float = 0.25,
    ghs_highlight_protect: float = 0.85,
    mtf_midtones: float = 0.50,
    lhe_radius: int = 48,
    lhe_contrast_limit: float = 2.2,
) -> np.ndarray:
    """Apply full multi-scale GHS + MTF + LHE + CIELAB tone, WB temperature/tint, vibrance, and spline curve."""
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)

    if bilateral_strength > 0.01:
        bs = float(np.clip(bilateral_strength, 0.0, 1.0))
        bh, bw = img.shape[:2]
        # Dual-scale edge-preserving bilateral: coarse blotch smoothing + fine micro-grain polish
        if min(bh, bw) >= 256:
            half = cv2.pyrDown(img)
            half_f = cv2.bilateralFilter(half, d=7, sigmaColor=0.03 + 0.16 * bs, sigmaSpace=2.0 + 4.5 * bs)
            img = np.clip(img + cv2.resize(half_f - half, (bw, bh), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)
        img = cv2.bilateralFilter(img, d=5, sigmaColor=0.025 + 0.11 * bs, sigmaSpace=1.4 + 2.6 * bs)

    # Color Temperature & Tint (luminance-preserving warm/cool & green/magenta balance)
    if abs(temperature) > 1e-3 or abs(tint) > 1e-3:
        t_val = float(np.clip(temperature, -1.0, 1.0)) * 0.34
        n_val = float(np.clip(tint, -1.0, 1.0)) * 0.24
        gains = np.array([1.0 + t_val + n_val * 0.5, 1.0 - n_val, 1.0 - t_val + n_val * 0.5], dtype=np.float32)
        gains /= (0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2])
        img = np.clip(img * gains[None, None, :], 0.0, 1.0)

    bp = float(np.clip(black_point, 0.0, 0.5))
    wp = float(np.clip(white_point, bp + 0.05, 1.0))
    has_levels = bp > 1e-4 or wp < (1.0 - 1e-4)

    has_pre_luma = (
        abs(exposure) > 1e-3
        or abs(highlights) > 1e-3
        or abs(shadows) > 1e-3
        or ghs_stretch > 1e-3
    )
    has_default_curve = (
        tone_curve_points is not None
        and len(tone_curve_points) >= 2
        and tone_curve_points != [(0.0, 0.0), (0.25, 0.25), (0.75, 0.75), (1.0, 1.0)]
    )
    g = float(np.clip(gamma, 0.25, 3.0))
    has_post_luma = (
        abs(mtf_midtones - 0.50) > 1e-3
        or local_contrast > 0.01
        or abs(contrast) > 1e-3
        or abs(g - 1.0) > 1e-3
        or has_default_curve
    )

    h, w, _ = img.shape

    def _apply_pre_luma_vec(luma_in: np.ndarray) -> np.ndarray:
        lm = luma_in
        if abs(exposure) > 1e-3:
            ev_gain = float(2.0 ** np.clip(exposure, -2.0, 2.0))
            if ev_gain > 1.0:
                scaled = lm * ev_gain
                lm = np.where(
                    scaled <= 0.72,
                    scaled,
                    0.72 + (1.0 - 0.72) * np.tanh((scaled - 0.72) / (0.28 * ev_gain)),
                ).astype(np.float32)
            else:
                lm = np.clip(lm * ev_gain, 0.0, 1.0)
        if ghs_stretch > 1e-3:
            lm = apply_ghs_stretch(
                lm,
                stretch_factor=ghs_stretch,
                local_intensity=ghs_local_intensity,
                symmetry_point=ghs_symmetry,
                highlight_protect=ghs_highlight_protect,
            )
        if abs(highlights) > 1e-3 or abs(shadows) > 1e-3:
            hi_mask = np.clip((lm - 0.42) / 0.58, 0.0, 1.0) ** 1.3
            sh_mask = np.clip((lm - 0.02) / 0.14, 0.0, 1.0) * (1.0 - np.clip(lm / 0.55, 0.0, 1.0))
            delta = float(highlights) * 0.42 * hi_mask + float(shadows) * 0.44 * sh_mask
            lm = np.clip(lm + delta, 0.0, 1.0)
        return lm

    def _apply_pre_luma(luma_in: np.ndarray) -> np.ndarray:
        if luma_in.size > 4096:
            grid = np.linspace(0.0, 1.0, 2048, dtype=np.float32)
            lut = _apply_pre_luma_vec(grid)
            idx = np.clip(np.round(luma_in * 2047.0).astype(np.int32), 0, 2047)
            return lut[idx]
        return _apply_pre_luma_vec(luma_in)

    def _apply_post_1d_vec(luma_in: np.ndarray) -> np.ndarray:
        lm = luma_in
        if abs(mtf_midtones - 0.50) > 1e-3:
            lm = apply_mtf(lm, mtf_midtones)
        if abs(contrast) > 1e-3:
            c = float(np.clip(contrast, -0.8, 2.5))
            lm = np.clip(lm * np.float32(1.0 + c), 0.0, 1.0).astype(np.float32)
        if abs(g - 1.0) > 1e-3:
            lm = np.power(np.clip(lm, 0.0, 1.0), np.float32(1.0 / g))
        if has_default_curve and tone_curve_points is not None:
            lut = build_tone_lut(tone_curve_points, size=1024)
            idx = np.clip(np.round(lm * 1023.0).astype(np.int32), 0, 1023)
            lm = lut[idx]
        return lm

    def _apply_post_luma(luma_in: np.ndarray) -> np.ndarray:
        lm = luma_in
        if local_contrast > 0.01:
            rad = max(16, int(lhe_radius))
            gx = max(2, min(16, int(round(w / float(rad)))))
            gy = max(2, min(16, int(round(h / float(rad)))))
            clim = float(np.clip(lhe_contrast_limit, 1.1, 6.0))
            clahe = cv2.createCLAHE(clipLimit=clim, tileGridSize=(gx, gy))
            luma_eq = clahe.apply(np.round(lm * 255.0).astype(np.uint8)).astype(np.float32) * (1.0 / 255.0)
            sky_guard = np.clip((lm - 0.018) / 0.05, 0.0, 1.0).astype(np.float32)
            lm = np.clip(lm + np.float32(local_contrast) * sky_guard * (luma_eq - lm), 0.0, 1.0)
        has_1d = abs(mtf_midtones - 0.50) > 1e-3 or abs(contrast) > 1e-3 or abs(g - 1.0) > 1e-3 or has_default_curve
        if has_1d:
            if lm.size > 4096:
                grid = np.linspace(0.0, 1.0, 2048, dtype=np.float32)
                lut = _apply_post_1d_vec(grid)
                idx = np.clip(np.round(lm * 2047.0).astype(np.int32), 0, 2047)
                lm = lut[idx]
            else:
                lm = _apply_post_1d_vec(lm)
        return lm

    if has_levels:
        if has_pre_luma:
            luma0 = to_luminance(img)
            img = _reapply_luma_preserve_chroma(img, luma0, _apply_pre_luma(luma0))
        norm = np.clip((img - bp) / (wp - bp), 0.0, 1.0)
        if has_post_luma:
            luma1 = to_luminance(norm)
            norm = _reapply_luma_preserve_chroma(norm, luma1, _apply_post_luma(luma1))
    else:
        norm = img
        if has_pre_luma or has_post_luma:
            luma0 = to_luminance(norm)
            lm = _apply_pre_luma(luma0) if has_pre_luma else luma0
            if has_post_luma:
                lm = _apply_post_luma(lm)
            norm = _reapply_luma_preserve_chroma(norm, luma0, lm)

    # Smart Vibrance (boosts subtle hues while protecting already-saturated belts) + Saturation
    if abs(vibrance) > 1e-3:
        vib = float(np.clip(vibrance, -0.6, 1.2))
        mx = np.max(norm, axis=2)
        mn = np.min(norm, axis=2)
        cur_sat = (mx - mn) / np.maximum(1e-4, mx)
        boost = 1.0 + vib * (1.0 - np.clip(cur_sat, 0.0, 1.0))
        lum = to_luminance(norm)[..., None]
        norm = np.clip(lum + boost[..., None] * (norm - lum), 0.0, 1.0)

    sat = float(np.clip(saturation, 0.0, 2.5))
    if abs(sat - 1.0) > 1e-3:
        lum = to_luminance(norm)[..., None]
        norm = np.clip(lum + sat * (norm - lum), 0.0, 1.0)

    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def _wiener_luma(
    luma: np.ndarray,
    sigma: float = 1.35,
    moffat_beta: float = 4.0,
    nsr: float = 0.025,
    deringing: float = 0.02,
) -> np.ndarray:
    if sigma <= 0.1:
        return luma
    psf = _moffat_psf(round(float(sigma), 2), round(float(moffat_beta), 2))
    rad = psf.shape[0] // 2
    obs_pad = cv2.copyMakeBorder(luma, rad, rad, rad, rad, cv2.BORDER_REFLECT_101)
    ph, pw = obs_pad.shape
    psf_pad = np.zeros((ph, pw), dtype=np.float32)
    psf_pad[: psf.shape[0], : psf.shape[1]] = psf
    psf_pad = np.roll(psf_pad, (-rad, -rad), axis=(0, 1))

    H = np.fft.rfft2(psf_pad)
    F = np.fft.rfft2(obs_pad)
    nsr_val = np.float32(max(1e-4, float(nsr)))
    W = np.conj(H) / ((H.real * H.real + H.imag * H.imag) + nsr_val)
    est = np.fft.irfft2(F * W, s=(ph, pw)).astype(np.float32)[rad : ph - rad, rad : pw - rad]

    if deringing > 1e-4:
        ker5 = np.ones((5, 5), np.uint8)
        slack = np.float32(float(deringing))
        est = np.clip(est, np.maximum(np.float32(0.0), cv2.erode(luma, ker5) - slack), np.minimum(np.float32(1.0), cv2.dilate(luma, ker5) + slack))
    return np.clip(est, 0.0, 1.0)


def apply_wiener_deconvolution(
    image_rgb: np.ndarray,
    sigma: float = 1.35,
    moffat_beta: float = 4.0,
    nsr: float = 0.025,
    deringing: float = 0.02,
) -> np.ndarray:
    """fast instant FFT Wiener deconvolution using Moffat/Gaussian PSF."""
    if sigma <= 0.1:
        return image_rgb
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    luma = to_luminance(img)
    est = _wiener_luma(luma, sigma=sigma, moffat_beta=moffat_beta, nsr=nsr, deringing=deringing)
    return _reapply_luma_preserve_chroma(img, luma, est)


def _unsharp_mask_luma(
    luma: np.ndarray,
    amount: float = 0.65,
    radius: float = 1.8,
    threshold: float = 0.01,
) -> np.ndarray:
    amt = float(np.clip(amount, 0.0, 3.0))
    if amt <= 1e-3 or radius <= 0.1:
        return luma
    sig = float(np.clip(radius, 0.3, 8.0))
    blur = cv2.GaussianBlur(luma, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
    diff = luma - blur
    thr = float(np.clip(threshold, 0.0, 0.25))
    if thr > 1e-4:
        diff = np.sign(diff) * np.maximum(np.float32(0.0), np.abs(diff) - np.float32(thr))
    return np.clip(luma + np.float32(amt) * diff, 0.0, 1.0)


def apply_unsharp_mask(
    image_rgb: np.ndarray,
    amount: float = 0.65,
    radius: float = 1.8,
    threshold: float = 0.01,
) -> np.ndarray:
    """thresholded thresholded CIELAB Unsharp Mask for razor-crisp lunar/solar detail."""
    amt = float(np.clip(amount, 0.0, 3.0))
    if amt <= 1e-3 or radius <= 0.1:
        return image_rgb
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    luma = to_luminance(img)
    luma_out = _unsharp_mask_luma(luma, amount=amt, radius=radius, threshold=threshold)
    return _reapply_luma_preserve_chroma(img, luma, luma_out)


def compute_tonal_mask(image_rgb: np.ndarray, mode: str) -> Optional[np.ndarray]:
    """Compute smooth smooth spatial luminance protection mask [0.05..1.0]."""
    if mode not in ("Target Only", "Midtones", "Highlights"):
        return None
    luma = to_luminance(image_rgb)
    smooth = cv2.GaussianBlur(luma, (0, 0), sigmaX=2.5, borderType=cv2.BORDER_REFLECT_101)
    if mode == "Target Only":
        bg, sig = estimate_background_mad(smooth)
        m = np.clip((smooth - np.float32(bg + 2.0 * sig)) / np.float32(max(0.04, 6.0 * sig)), 0.05, 1.0)
    elif mode == "Highlights":
        m = np.clip((smooth - 0.35) / 0.45, 0.08, 1.0)
    else:
        # Midtones mask: peaks on 0.25..0.75 planetary belts/craters, protects dark sky & bright white limbs
        lo = np.clip((smooth - 0.06) / 0.20, 0.0, 1.0)
        hi = 1.0 - 0.72 * np.clip((smooth - 0.74) / 0.26, 0.0, 1.0)
        m = np.clip(lo * hi, 0.08, 1.0)
    return m.astype(np.float32)


def apply_geometry(
    image_rgb: np.ndarray,
    rotate_steps: int = 0,
    flip_h: bool = False,
    flip_v: bool = False,
    rotate_angle: float = 0.0,
) -> np.ndarray:
    """Apply lossless 90-deg rotation steps, horizontal/vertical flips, and fine rotation."""
    out = image_rgb
    steps = int(rotate_steps) % 4
    if steps:
        out = np.rot90(out, k=steps).copy()
    if flip_h:
        out = out[:, ::-1, :].copy()
    if flip_v:
        out = out[::-1, :, :].copy()
    ang = float(rotate_angle)
    if abs(ang) > 0.05:
        h, w = out.shape[:2]
        mat = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), ang, 1.0)
        bg = tuple(float(v) for v in np.median(out[: max(2, h // 16), :, :].reshape(-1, 3), axis=0))
        out = cv2.warpAffine(
            out.astype(np.float32),
            mat,
            (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=bg,
        )
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out


@lru_cache(maxsize=16)
def _curvature_remap_tables(h: int, w: int, k1_q: float) -> Tuple[np.ndarray, np.ndarray]:
    """Build cached Brown-Conrady radial field-curvature undistort remap coordinates."""
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    f = max(1.0, float(max(w, h)))
    cam = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1_q, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    map1, map2 = cv2.initUndistortRectifyMap(cam, dist, None, cam, (w, h), cv2.CV_32FC1)
    return map1, map2


@lru_cache(maxsize=16)
def _radial_r2_map(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    rad = max(1.0, float(np.hypot(cx, cy)))
    return (((xx - cx) / rad) ** 2 + ((yy - cy) / rad) ** 2).astype(np.float32)


def apply_optics_correction(
    image_rgb: np.ndarray,
    curvature: float = 0.0,
    vignette: float = 0.0,
) -> np.ndarray:
    """Correct curved-mirror radial field distortion and parabolic mirror edge vignetting."""
    out = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    h, w, _ = out.shape
    k1 = float(np.clip(curvature, -0.35, 0.35))
    if abs(k1) > 1e-3:
        m1, m2 = _curvature_remap_tables(h, w, round(k1, 4))
        out = cv2.remap(out, m1, m2, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    vig = float(np.clip(vignette, 0.0, 1.0))
    if vig > 1e-3:
        r2 = _radial_r2_map(h, w)
        luma = to_luminance(out)
        fg_guard = np.clip((luma - 0.015) / 0.05, 0.0, 1.0).astype(np.float32)
        gain = np.float32(1.0) + np.float32(0.85 * vig) * r2 * fg_guard
        out = np.clip(out * gain[..., None], 0.0, 1.0)
    return out


def process_darkroom_stage3(image_rgb: np.ndarray, settings: DarkroomSettings) -> np.ndarray:
    """Execute Stage 3 geometry, DynamicCrop, optics, RGB Align, ABE, Pre-Blur, Deconv, MLT, USM, and HDRMT."""
    out = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)

    # Geometry orientation (Rotate / Mirror Flip / Fine Angle) + non-destructive DynamicCrop + Edge Trim
    out = apply_geometry(out, settings.rotate_steps, settings.flip_h, settings.flip_v, settings.rotate_angle)
    trim = max(0, min(24, int(settings.edge_trim_px)))
    if trim > 0 and out.shape[0] > trim * 2 + 16 and out.shape[1] > trim * 2 + 16:
        out = out[trim:-trim, trim:-trim].copy()
    if settings.output_crop_rect is not None:
        cx, cy, cw, ch = settings.output_crop_rect
        ih, iw = out.shape[:2]
        x0 = max(0, min(iw - 16, int(cx)))
        y0 = max(0, min(ih - 16, int(cy)))
        x1 = max(x0 + 16, min(iw, x0 + int(cw)))
        y1 = max(y0 + 16, min(ih, y0 + int(ch)))
        out = out[y0:y1, x0:x1].copy()
    if abs(settings.optics_curvature) > 1e-3 or settings.optics_vignette > 1e-3:
        out = apply_optics_correction(out, curvature=settings.optics_curvature, vignette=settings.optics_vignette)

    # 1. RGB Dispersion alignment
    sr = (float(settings.rgb_shift_r[0]), float(settings.rgb_shift_r[1]))
    sb = (float(settings.rgb_shift_b[0]), float(settings.rgb_shift_b[1]))
    if settings.rgb_align_auto:
        auto_r, auto_b = measure_rgb_dispersion(out)
        sr = (auto_r[0] + sr[0], auto_r[1] + sr[1])
        sb = (auto_b[0] + sb[0], auto_b[1] + sb[1])
    if abs(sr[0]) > 1e-3 or abs(sr[1]) > 1e-3 or abs(sb[0]) > 1e-3 or abs(sb[1]) > 1e-3:
        out = apply_rgb_shift(out, sr, sb)

    # 2. Automatic Background Extraction (ABE) before sharpening
    if settings.abe_enabled:
        out = apply_background_extraction(
            out,
            degree=settings.abe_degree,
            amount=settings.abe_amount,
            tolerance=settings.abe_tolerance,
        )

    # JPEG / MP4 8x8 DCT Deblock & Mosquito-Ringing cleanup BEFORE sharpening so blocks aren't amplified
    if settings.deblock_strength > 1e-3:
        out = apply_jpeg_deblock(out, settings.deblock_strength)

    # fast Gaussian Pre-Filter before sharpening (tames Bayer/drizzle grit)
    if settings.pre_blur_sigma > 0.08:
        pbs = float(np.clip(settings.pre_blur_sigma, 0.1, 2.5))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=pbs, sigmaY=pbs, borderType=cv2.BORDER_REFLECT_101)

    mask = compute_tonal_mask(out, settings.mask_mode)
    blend = float(np.clip(settings.wavelet_blend, 0.0, 1.0))
    need_sharp = (
        settings.rl_enabled
        or settings.wavelets_enabled
        or settings.usm_amount > 1e-3
        or settings.hdrmt_enabled
        or settings.global_denoise > 1e-3
        or settings.global_gaussian > 1e-3
    )
    if need_sharp or settings.chroma_denoise > 0.01:
        # 3. Regularized Moffat/Gaussian PSF Deconvolution (RL or fast Instant Wiener FFT) on luminance
        if settings.rl_enabled:
            luma_rl0 = to_luminance(out)
            if str(settings.deconv_mode).lower() == "wiener":
                lm_rl = _wiener_luma(
                    luma_rl0,
                    sigma=settings.rl_sigma,
                    moffat_beta=settings.rl_moffat_beta,
                    nsr=settings.wiener_nsr,
                    deringing=settings.rl_deringing,
                )
            else:
                lm_rl = _richardson_lucy_luma(
                    luma_rl0,
                    sigma=settings.rl_sigma,
                    iterations=settings.rl_iterations,
                    deringing=settings.rl_deringing,
                    deringing_dark=settings.rl_deringing_dark,
                    moffat_beta=settings.rl_moffat_beta,
                    wavelet_reg=settings.rl_wavelet_reg,
                    tv_weight=settings.rl_tv_weight,
                )
            out_rl = _reapply_luma_preserve_chroma(out, luma_rl0, lm_rl)
        else:
            out_rl = out

        rgb_orig = out_rl
        cur_rgb = out_rl

        # 4. Wavelets: Multi-Octave B3-spline, Edge-Avoiding BayesShrink, or classic 3-tap
        if settings.wavelets_enabled:
            wm = str(settings.wavelet_mode).lower()
            if wm == "edge_aware":
                cur_rgb = _edge_aware_bayes_wavelets(
                    cur_rgb,
                    gains=settings.wavelet_gains,
                    denoise=settings.wavelet_denoise,
                    sharpen=settings.wavelet_sharpen,
                    layers_enabled=settings.wavelet_layers_enabled,
                    deringing=settings.wavelet_deringing,
                    deringing_dark=settings.wavelet_deringing_dark,
                    init_layer=settings.wavelet_init_layer,
                    linked=settings.wavelet_linked,
                )
            elif wm == "starlet":
                cur_rgb = _starlet_pro_wavelets(
                    cur_rgb,
                    gains=settings.wavelet_gains,
                    denoise=settings.wavelet_denoise,
                    sharpen=settings.wavelet_sharpen,
                    layers_enabled=settings.wavelet_layers_enabled,
                    deringing=settings.wavelet_deringing,
                    deringing_dark=settings.wavelet_deringing_dark,
                    init_layer=settings.wavelet_init_layer,
                    linked=settings.wavelet_linked,
                )
            else:
                cur_rgb = _atrous_wavelets_luma(
                    cur_rgb,
                    gains=settings.wavelet_gains,
                    denoise=settings.wavelet_denoise,
                    dyadic=settings.wavelet_dyadic,
                    linked=settings.wavelet_linked,
                    zerogauss=settings.wavelet_zerogauss,
                    deringing=settings.wavelet_deringing,
                    init_layer=settings.wavelet_init_layer,
                    step_inc=settings.wavelet_step_inc,
                    sharpen=settings.wavelet_sharpen,
                    layers_enabled=settings.wavelet_layers_enabled,
                    deringing_dark=settings.wavelet_deringing_dark,
                )

        # 5. thresholded Unsharp Mask (luminance-preserving)
        if settings.usm_amount > 1e-3:
            lm_u0 = to_luminance(cur_rgb)
            lm_u = _unsharp_mask_luma(lm_u0, amount=settings.usm_amount, radius=settings.usm_radius, threshold=settings.usm_threshold)
            cur_rgb = _reapply_luma_preserve_chroma(cur_rgb, lm_u0, lm_u)

        # Apply Luminance/Range Mask + Master Detail Blend cleanly
        if mask is not None or blend < 0.999:
            w_map = np.float32(blend) if mask is None else (mask * np.float32(blend))[..., None]
            cur_rgb = np.clip(out + w_map * (cur_rgb - out), 0.0, 1.0).astype(np.float32)

        # 6. Float32 Multi-Scale MLT + Edge-Preserving Global Denoise (zero 8-bit banding, kills luma + color noise)
        if settings.global_denoise > 1e-3:
            dn_s = float(np.clip(settings.global_denoise, 0.0, 1.0))
            lm_g0 = to_luminance(cur_rgb)
            lm_mlt = _mlt_soft_denoise_plane(lm_g0, strength=0.35 + 1.45 * dn_s, n_scales=4)
            lm_bil = cv2.bilateralFilter(lm_mlt, d=5, sigmaColor=0.025 + 0.095 * dn_s, sigmaSpace=1.5 + 3.0 * dn_s)
            lm_g = np.clip(lm_g0 * np.float32(1.0 - dn_s) + lm_bil * np.float32(dn_s), 0.0, 1.0).astype(np.float32)
            # Couple gentle chroma cleanup automatically when Global Denoise is raised
            auto_c = max(float(settings.chroma_denoise), dn_s * 0.65)
            cur_rgb = _reapply_luma_preserve_chroma(cur_rgb, lm_g0, lm_g, chroma_denoise=auto_c)
        if settings.global_gaussian > 0.08:
            gs = float(np.clip(settings.global_gaussian, 0.08, 2.5))
            cur_rgb = np.clip(cv2.GaussianBlur(cur_rgb, (0, 0), sigmaX=gs, sigmaY=gs, borderType=cv2.BORDER_REFLECT_101), 0.0, 1.0)

        # 7. HDR Multiscale Transform (HDRMT)
        if settings.hdrmt_enabled:
            lm_h0 = to_luminance(cur_rgb)
            lm_h = _hdr_multiscale_luma(lm_h0, scales=settings.hdrmt_scales, amount=settings.hdrmt_amount)
            cur_rgb = _reapply_luma_preserve_chroma(cur_rgb, lm_h0, lm_h)

        if settings.chroma_denoise > 0.01 and settings.global_denoise <= 1e-3:
            l_ref = to_luminance(cur_rgb)
            out = _reapply_luma_preserve_chroma(cur_rgb, l_ref, l_ref, chroma_denoise=settings.chroma_denoise)
        else:
            out = cur_rgb
    return out


def process_darkroom_stage4(stage3_rgb: np.ndarray, settings: DarkroomSettings) -> np.ndarray:
    """Execute Stage 4 CC, SCNR, RGB Gains, GHS/MTF/LHE, grading, and Solar/Lunar invert."""
    out = stage3_rgb
    if settings.auto_white_balance:
        out = apply_auto_white_balance(out)
    elif settings.bg_neutralize:
        out = apply_background_neutralization(out)

    rg, gg, bg = settings.rgb_gains
    if abs(rg - 1.0) > 1e-3 or abs(gg - 1.0) > 1e-3 or abs(bg - 1.0) > 1e-3:
        gains = np.array([rg, gg, bg], dtype=np.float32)
        out = np.clip(out * gains[None, None, :], 0.0, 1.0).astype(np.float32)

    if settings.scnr_mode in ("Green", "Magenta") and settings.scnr_amount > 1e-3:
        out = apply_scnr(out, mode=settings.scnr_mode, amount=settings.scnr_amount, preserve_lightness=True)

    out = apply_tone_and_color(
        out,
        black_point=settings.black_point,
        gamma=settings.gamma,
        white_point=settings.white_point,
        saturation=settings.saturation,
        bilateral_strength=settings.bilateral_denoise,
        local_contrast=settings.local_contrast,
        tone_curve_points=settings.tone_curve_points,
        exposure=settings.exposure,
        contrast=settings.contrast,
        highlights=settings.highlights,
        shadows=settings.shadows,
        temperature=settings.temperature,
        tint=settings.tint,
        vibrance=settings.vibrance,
        ghs_stretch=settings.ghs_stretch,
        ghs_local_intensity=settings.ghs_local_intensity,
        ghs_symmetry=settings.ghs_symmetry,
        ghs_highlight_protect=settings.ghs_highlight_protect,
        mtf_midtones=settings.mtf_midtones,
        lhe_radius=settings.lhe_radius,
        lhe_contrast_limit=settings.lhe_contrast_limit,
    )
    if abs(settings.brightness_offset) > 1e-3:
        b_off = float(np.clip(settings.brightness_offset, -0.45, 0.45))
        # Exact Classic linear Brightness offset (matches black-box measurement within 0.25/255)
        out = np.clip(out + np.float32(b_off), 0.0, 1.0).astype(np.float32)

    mx_r, mx_g, mx_b = settings.channel_mix_rgb
    st_r, st_g, st_b = settings.channel_sat
    if (
        abs(mx_r - 1.0) > 1e-3
        or abs(mx_g - 1.0) > 1e-3
        or abs(mx_b - 1.0) > 1e-3
        or abs(st_r - 1.0) > 1e-3
        or abs(st_g - 1.0) > 1e-3
        or abs(st_b - 1.0) > 1e-3
    ):
        # Classic Functions -> Color Mixing (channel weights + per-channel chroma saturation)
        if abs(mx_r - 1.0) > 1e-3 or abs(mx_g - 1.0) > 1e-3 or abs(mx_b - 1.0) > 1e-3:
            w_arr = np.array([mx_r, mx_g, mx_b], dtype=np.float32)
            out = np.clip(out * w_arr[None, None, :], 0.0, 1.0).astype(np.float32)
        if abs(st_r - 1.0) > 1e-3 or abs(st_g - 1.0) > 1e-3 or abs(st_b - 1.0) > 1e-3:
            lum_m = to_luminance(out)[..., None]
            s_arr = np.array([st_r, st_g, st_b], dtype=np.float32)[None, None, :]
            out = np.clip(lum_m + (out - lum_m) * s_arr, 0.0, 1.0).astype(np.float32)

    if abs(settings.hue_shift) > 0.1:
        hsv = cv2.cvtColor(np.clip(out, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + float(settings.hue_shift)) % 360.0
        out = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0).astype(np.float32)

    if settings.sky_floor_clean > 1e-4:
        sfc = float(np.clip(settings.sky_floor_clean, 0.0, 0.25))
        lum = to_luminance(out)
        # Smooth C1 Hermite smoothstep noise gate turns gray JPG/MP4 sky cleanly dark without harsh limb cuts
        u = np.clip((lum - np.float32(0.25 * sfc)) / np.float32(max(0.015, 2.4 * sfc)), 0.0, 1.0).astype(np.float32)
        gate = u * u * (np.float32(3.0) - np.float32(2.0) * u)
        out = np.clip(out * gate[..., None], 0.0, 1.0).astype(np.float32)

    if settings.invert_negative:
        out = np.clip(1.0 - out, 0.0, 1.0).astype(np.float32)

    if abs(float(settings.output_scale_pct) - 100.0) >= 0.5:
        sc = float(np.clip(settings.output_scale_pct, 25.0, 400.0)) / 100.0
        oh, ow = out.shape[:2]
        nw = max(16, int(round(ow * sc)))
        nh = max(16, int(round(oh * sc)))
        m_l = str(settings.resize_method).strip().lower()
        interp = {
            "bilinear": cv2.INTER_LINEAR,
            "bicubic": cv2.INTER_CUBIC,
            "area": cv2.INTER_AREA,
        }.get(m_l, cv2.INTER_LANCZOS4 if sc >= 1.0 else cv2.INTER_AREA)
        out = np.clip(cv2.resize(out, (nw, nh), interpolation=interp), 0.0, 1.0).astype(np.float32)
    return out


def process_darkroom(image_rgb: np.ndarray, settings: DarkroomSettings) -> np.ndarray:
    """Execute full non-destructive Stage 3 + Stage 4 scientific-grade darkroom pipeline."""
    stage3 = process_darkroom_stage3(image_rgb, settings)
    return process_darkroom_stage4(stage3, settings)
