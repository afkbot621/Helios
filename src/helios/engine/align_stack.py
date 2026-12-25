"""Multi-point local alignment, Winsorized sigma clipping, and Drizzle stacking engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
import os
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from helios.engine.detect import to_luminance
from helios.engine.fast_kernels import native_drizzle_splat, native_winsorized_stack
from helios.engine.quality import (
    QualityMetric,
    QualityReport,
    compute_quality_energy_map,
    score_energy_integral_box,
    score_patch_quality,
)
from helios.io.media import CaptureSequence


class CombineMethod(str, Enum):
    WEIGHTED_MEAN = "Quality-Weighted Mean"
    WINSORIZED_SIGMA = "Winsorized Sigma Clip"


@dataclass
class AlignmentPoint:
    x: int
    y: int
    size: int
    local_mean: float
    local_grad: float


@dataclass
class StackConfig:
    keep_percent: float = 25.0
    ap_size: int = 48
    min_brightness: float = 0.06
    quality_metric: QualityMetric = QualityMetric.MODIFIED_LAPLACIAN
    noise_robust: int = 4
    combine_method: CombineMethod = CombineMethod.WINSORIZED_SIGMA
    sigma_low: float = 2.5
    sigma_high: float = 2.5
    double_stack_ref: bool = True
    drizzle_scale: float = 1.0  # 1.0, 1.5, 2.0, 3.0
    pixfrac: float = 0.90
    max_ap_shift: float = 6.0
    normalize_stack: bool = False
    normalize_percent: float = 75.0
    multiscale_ap: bool = False
    close_to_edge: bool = False
    max_frames: int = 0  # 0 = use keep_percent, >0 = Multi-Zone "Best N Frames" cap
    force_global_quality: bool = False  # Multi-Zone Global Frame vs Local AP quality sorting
    ref_frame_count: int = 0            # 0 = Auto (15% of frames), >0 = Manual ref frame count
    sharpen_stack: bool = False         # Multi-Zone "Sharpened" preview stack (_conv)
    sharpen_blend_raw_pct: float = 0.0  # Multi-Zone "Blend RAW in for X%" (0..90)
    rgb_align_on_stack: bool = False    # Multi-Zone "RGB Align" auto dispersion fix during stack
    multi_cutoffs: Optional[List[float]] = None  # Multi-Zone Stack 1..4 batch percentages
    detect_abrupt_artifacts: bool = True  # Multi-Zone Detect abrupt H/V torn scanline artifacts
    deband_mode: str = "Off"            # Multi-Zone Experimental CMOS H/V banding fix ("Off","Horizontal","Vertical","Both")
    quality_weight_exp: float = 1.0     # Lucky-frame sharpness weighting power (1.0=linear, 2.0-3.0=sharper priority)


@dataclass
class StackResult:
    raw_stack: np.ndarray              # HxWx3 float32 linear stack [0..1]
    reference_frame: np.ndarray        # HxWx3 float32 reference used for APs
    frames_used: int = 0
    drizzle_scale: float = 1.0
    alignment_points: List[AlignmentPoint] = field(default_factory=list)
    sharpened_stack: Optional[np.ndarray] = None
    extra_stacks: Dict[float, np.ndarray] = field(default_factory=dict)


def _winsorized_stack_patch(
    patches: np.ndarray, weights: np.ndarray, sig_low: float, sig_high: float
) -> np.ndarray:
    """Stack (K, H, W, C) patches via native C quickselect Winsorized sigma-clipped mean (Python fallback)."""
    c_out = native_winsorized_stack(patches, weights, sig_low, sig_high)
    if c_out is not None:
        return c_out
    k = patches.shape[0]
    w_arr = np.asarray(weights, dtype=np.float32)
    if k < 5:
        w_exp = w_arr[:, None, None, None]
        return (np.sum(patches * w_exp, axis=0) / np.maximum(np.float32(1e-8), np.sum(w_exp))).astype(np.float32)

    med = np.median(patches, axis=0)
    sigma0 = np.float32(1.4826) * np.median(np.abs(patches - med[None, ...]), axis=0)
    lo_c = med - np.float32(1.5) * sigma0
    hi_c = med + np.float32(1.5) * sigma0
    clipped = np.clip(patches, lo_c[None, ...], hi_c[None, ...])
    w_mean = np.mean(clipped, axis=0)
    diff = clipped - w_mean[None, ...]
    w_std = np.sqrt(np.sum(diff * diff, axis=0) / np.float32(max(1, k - 1))) * np.float32(1.134)
    w_std = np.where(w_std < 1e-6, sigma0, w_std)

    lo_rej = w_mean - np.float32(sig_low) * w_std
    hi_rej = w_mean + np.float32(sig_high) * w_std
    keep = (patches >= lo_rej[None, ...]) & (patches <= hi_rej[None, ...])
    w_masked = w_arr[:, None, None, None] * keep
    w_sum = np.sum(w_masked, axis=0)
    val_sum = np.sum(patches * w_masked, axis=0)
    flat_fallback = w_mean
    # When variance is nearly zero (constant pixels), preserve weighted mean cleanly
    near_zero = sigma0 < 1e-6
    if np.any(near_zero):
        w_exp = w_arr[:, None, None, None]
        wmean_all = np.sum(patches * w_exp, axis=0) / np.maximum(np.float32(1e-8), np.sum(w_exp))
        flat_fallback = np.where(near_zero, wmean_all, w_mean)
    return np.where(w_sum > 0.0, val_sum / np.maximum(np.float32(1e-8), w_sum), flat_fallback).astype(np.float32)


def _drizzle_splat_patch(
    patch: np.ndarray,
    dx: float,
    dy: float,
    scale: float,
    pixfrac: float,
    weight: float,
    accum: np.ndarray,
    w_accum: np.ndarray,
    ox0: int,
    oy0: int,
) -> None:
    """Exact Fruchter & Hook variable-pixel linear reconstruction (native C fast path + BLAS fallback)."""
    if native_drizzle_splat(patch, dx, dy, scale, pixfrac, weight, accum, w_accum, ox0, oy0):
        return
    ph, pw, c = patch.shape
    ah, aw, _ = accum.shape
    half_drop = 0.5 * scale * pixfrac
    drop_area = max(1e-6, (2.0 * half_drop) ** 2)
    inv_area_w = np.float32(weight / drop_area)

    py = np.arange(ph, dtype=np.float32)
    px = np.arange(pw, dtype=np.float32)
    cy = (py + np.float32(dy + 0.5)) * np.float32(scale) + np.float32(oy0)
    cx = (px + np.float32(dx + 0.5)) * np.float32(scale) + np.float32(ox0)
    y_min = cy - np.float32(half_drop)
    y_max = cy + np.float32(half_drop)
    x_min = cx - np.float32(half_drop)
    x_max = cx + np.float32(half_drop)
    iy0 = np.floor(y_min).astype(np.int32)
    ix0 = np.floor(x_min).astype(np.int32)
    max_span = int(np.ceil(2.0 * half_drop)) + 2

    My = np.zeros((ah, ph), dtype=np.float32)
    Mx = np.zeros((pw, aw), dtype=np.float32)
    p_idx = np.arange(ph, dtype=np.int32)
    q_idx = np.arange(pw, dtype=np.int32)
    for ky in range(max_span):
        iy = iy0 + ky
        ovy = np.minimum(y_max, (iy + 1).astype(np.float32)) - np.maximum(y_min, iy.astype(np.float32))
        vy = (iy >= 0) & (iy < ah) & (ovy > 0.0)
        if np.any(vy):
            My[iy[vy], p_idx[vy]] += ovy[vy]
    for kx in range(max_span):
        ix = ix0 + kx
        ovx = np.minimum(x_max, (ix + 1).astype(np.float32)) - np.maximum(x_min, ix.astype(np.float32))
        vx = (ix >= 0) & (ix < aw) & (ovx > 0.0)
        if np.any(vx):
            Mx[q_idx[vx], ix[vx]] += ovx[vx]

    for ch in range(c):
        accum[..., ch] += ((My @ patch[..., ch]) @ Mx) * inv_area_w
    w_accum += (My.sum(axis=1)[:, None] * Mx.sum(axis=0)[None, :]) * inv_area_w


def _raised_cosine_window(size: int) -> np.ndarray:
    """2D raised-cosine feathering mask (smooth transition across 84% of patch width)."""
    ramp = max(4, min(size // 2, int(round(size * 0.42))))
    axis = np.ones(size, dtype=np.float32)
    t = np.linspace(0.0, np.pi, ramp, endpoint=False, dtype=np.float32)
    edge = 0.5 * (1.0 - np.cos(t))
    axis[:ramp] = edge
    axis[-ramp:] = edge[::-1]
    return np.outer(axis, axis).astype(np.float32)


def generate_ap_grid(
    reference_rgb: np.ndarray,
    ap_size: int = 40,
    min_brightness: float = 0.08,
    min_grad: float = 0.0004,
    spacing_ratio: float = 0.65,
    close_to_edge: bool = False,
    multiscale: bool = False,
) -> List[AlignmentPoint]:
    """Generate an overlapping mesh of Alignment Points (supports multi-zone Close-to-Edge & Multi-Scale)."""
    luma = to_luminance(reference_rgb)
    h, w = luma.shape
    ap = int(max(16, min(min(h, w) // 2, ap_size)))
    half = ap // 2
    inner = max(8, ap // 2)
    in_half = inner // 2
    step = max(8, int(round(ap * spacing_ratio)))

    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    edge_gate = min_brightness * (0.65 if close_to_edge else 1.0)
    center_gate = min_brightness * (0.50 if close_to_edge else 0.75)

    aps: List[AlignmentPoint] = []
    for cy in range(half, h - half + 1, step):
        for cx in range(half, w - half + 1, step):
            y0, y1 = cy - half, cy - half + ap
            x0, x1 = cx - half, cx - half + ap
            core = luma[cy - in_half : cy + in_half, cx - in_half : cx + in_half]
            p_mean = float(np.mean(core))
            p_center = float(luma[cy, cx])
            p_grad = float(np.mean(grad[y0:y1, x0:x1]))
            if p_mean < edge_gate or p_center < center_gate:
                continue
            if p_grad < min_grad:
                continue
            aps.append(AlignmentPoint(x=cx, y=cy, size=ap, local_mean=p_mean, local_grad=p_grad))

    if multiscale and aps and ap >= 24:
        fine_ap = max(16, int(round((ap * 0.60) / 8.0) * 8))
        if fine_ap < ap:
            fine_half = fine_ap // 2
            fine_step = max(8, int(round(fine_ap * 0.70)))
            med_g = float(np.median([a.local_grad for a in aps]))
            for cy in range(fine_half, h - fine_half + 1, fine_step):
                for cx in range(fine_half, w - fine_half + 1, fine_step):
                    y0, y1 = cy - fine_half, cy - fine_half + fine_ap
                    x0, x1 = cx - fine_half, cx - fine_half + fine_ap
                    p_mean = float(np.mean(luma[y0:y1, x0:x1]))
                    p_grad = float(np.mean(grad[y0:y1, x0:x1]))
                    if p_mean >= min_brightness * 1.15 and p_grad >= max(min_grad, med_g * 0.95):
                        aps.append(AlignmentPoint(x=cx, y=cy, size=fine_ap, local_mean=p_mean, local_grad=p_grad))
    return aps


def _extract_shifted_patch(
    frame_rgb: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    dx: float,
    dy: float,
    pad: int = 8,
) -> np.ndarray:
    """Warp a padded region from the full frame so AP edges pull real neighbors instead of reflected seams."""
    fh, fw = frame_rgb.shape[:2]
    py0 = max(0, y0 - pad)
    py1 = min(fh, y1 + pad)
    px0 = max(0, x0 - pad)
    px1 = min(fw, x1 + pad)
    region = frame_rgb[py0:py1, px0:px1]
    warped = _shift_patch_subpixel(region, dx, dy)
    oy0 = y0 - py0
    ox0 = x0 - px0
    return warped[oy0 : oy0 + (y1 - y0), ox0 : ox0 + (x1 - x0)]


def _shift_patch_subpixel(patch: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift an HxWxC patch by sub-pixel (dx, dy) using fast high-quality Bicubic interpolation."""
    h, w = patch.shape[:2]
    mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        patch, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
    )


@lru_cache(maxsize=32)
def _phase_corr_tables(h: int, w: int, upsample_factor: int = 20) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cache Hann window and Guizar-Sicairos DFT frequency grids per patch shape."""
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    ky = (np.fft.ifftshift(np.arange(h)) - h // 2) / float(h * upsample_factor)
    kx = (np.fft.ifftshift(np.arange(w)) - w // 2) / float(w * upsample_factor)
    urs = int(np.ceil(upsample_factor * 1.5))
    offs = np.arange(urs, dtype=np.float64) - (urs // 2)
    return win, ky, kx, offs


def _measure_patch_shifts_batch(
    ref_patch: np.ndarray,
    fr_patches: np.ndarray,
    max_shift: float,
    clamp_shift: bool = False,
    upsample_factor: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched sub-pixel shifts via Hann-windowed rfft2 Guizar-Sicairos phase correlation."""
    k, h, w = fr_patches.shape
    if k == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    win, ky, kx, offs = _phase_corr_tables(h, w, upsample_factor)
    urs = len(offs)
    dftshift = urs // 2
    half_w = w // 2 + 1
    kx_r = kx[:half_w]

    r = ref_patch * win
    r = r - float(np.mean(r))
    f = fr_patches * win[None, :, :]
    f = f - np.mean(f, axis=(-2, -1), keepdims=True)

    r_fft = np.fft.rfft2(r).astype(np.complex64, copy=False)
    f_fft = np.fft.rfft2(f, axes=(-2, -1)).astype(np.complex64, copy=False)
    cc_conj = np.conj(r_fft)[None, :, :] * f_fft
    cc = np.fft.irfft2(r_fft[None, :, :] * np.conj(f_fft), s=(h, w), axes=(-2, -1))

    flat_idx = np.argmax(cc.reshape(k, -1), axis=1)
    max_y = flat_idx // w
    max_x = flat_idx % w
    dy = np.where(max_y > h // 2, max_y - h, max_y).astype(np.float64)
    dx = np.where(max_x > w // 2, max_x - w, max_x).astype(np.float64)

    y_offs = np.round(dy * upsample_factor)[:, None] + offs[None, :]
    x_offs = np.round(dx * upsample_factor)[:, None] + offs[None, :]
    row_kern = np.exp((-1j * 2.0 * np.pi) * y_offs[:, :, None] * ky[None, None, :]).astype(np.complex64)
    # Hermitian symmetry of rfft2: weight interior frequencies 2x for exact real DFT upsampling
    w_herm = np.full(half_w, 2.0, dtype=np.float32)
    w_herm[0] = 1.0
    if w % 2 == 0:
        w_herm[-1] = 1.0
    col_kern = (np.exp((-1j * 2.0 * np.pi) * kx_r[None, :, None] * x_offs[:, None, :]).astype(np.complex64)) * w_herm[None, :, None]
    sub_cc = ((row_kern @ cc_conj) @ col_kern).real
    s_idx = np.argmax(sub_cc.reshape(k, -1), axis=1)
    sy = (s_idx // urs) - dftshift
    sx = (s_idx % urs) - dftshift

    dx_out = np.round(dx * upsample_factor) / float(upsample_factor) + sx / float(upsample_factor)
    dy_out = np.round(dy * upsample_factor) / float(upsample_factor) + sy / float(upsample_factor)

    too_far = (np.abs(dx_out) > max_shift) | (np.abs(dy_out) > max_shift)
    if np.any(too_far):
        if clamp_shift:
            recoverable = too_far & (np.abs(dx_out) <= max_shift * 2.0) & (np.abs(dy_out) <= max_shift * 2.0)
            dx_out = np.where(recoverable, np.clip(dx_out, -max_shift, max_shift), np.where(too_far, 0.0, dx_out))
            dy_out = np.where(recoverable, np.clip(dy_out, -max_shift, max_shift), np.where(too_far, 0.0, dy_out))
        else:
            dx_out = np.where(too_far, 0.0, dx_out)
            dy_out = np.where(too_far, 0.0, dy_out)
    return dx_out, dy_out


def _shift_2d_integer(arr: np.ndarray, dx: int, dy: int, fill_val: float = 0.0) -> np.ndarray:
    """Fast integer-pixel shift of a 2D or 3D image without interpolation or warpAffine overhead."""
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape[:2]
    out = np.full_like(arr, fill_val)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    dy0, dy1 = max(0, dy), min(h, h + dy)
    dx0, dx1 = max(0, dx), min(w, w + dx)
    if sy1 > sy0 and sx1 > sx0:
        out[dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1]
    return out


def _measure_global_shifts_fast(
    ref_luma: np.ndarray,
    fr_luma: np.ndarray,
    max_shift: float,
    upsample_factor: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """~20x faster global frame registration: 2x downsampled rfft2 coarse + cropped ROI fine subpixel."""
    k, h, w = fr_luma.shape
    if k == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if max(h, w) <= 192:
        return _measure_patch_shifts_batch(ref_luma, fr_luma, max_shift, upsample_factor=upsample_factor)

    # 1. Coarse shift on 4x downsampled frames when large (256x fewer FFT ops than full frame)
    ds = 4 if min(h, w) >= 320 else 2
    r_ds = ref_luma[::ds, ::ds]
    f_ds = fr_luma[:, ::ds, ::ds]
    dh, dw = r_ds.shape
    win_ds = np.outer(np.hanning(dh), np.hanning(dw)).astype(np.float32)
    r_z = (r_ds - float(np.mean(r_ds))) * win_ds
    r_f = np.fft.rfft2(r_z)
    f_z = (f_ds - np.mean(f_ds, axis=(-2, -1), keepdims=True)) * win_ds[None, :, :]
    cc_ds = np.fft.irfft2(r_f[None, :, :] * np.conj(np.fft.rfft2(f_z, axes=(-2, -1))), s=(dh, dw), axes=(-2, -1))
    flat_ds = np.argmax(cc_ds.reshape(k, -1), axis=1)
    cy_ds = flat_ds // dw
    cx_ds = flat_ds % dw
    dy_c = np.where(cy_ds > dh // 2, cy_ds - dh, cy_ds).astype(np.int32) * ds
    dx_c = np.where(cx_ds > dw // 2, cx_ds - dw, cx_ds).astype(np.int32) * ds

    # 2. Pick tight active planet/feature crop (up to 160x160) on reference frame for subpixel refinement
    bg_med = float(np.percentile(ref_luma, 25))
    pk = float(np.max(ref_luma))
    fg_mask = ref_luma > max(bg_med + 0.03, bg_med + 0.12 * (pk - bg_med))
    if np.any(fg_mask) and float(np.mean(fg_mask)) < 0.65:
        ys, xs = np.nonzero(fg_mask)
        cy_ref = int(round(0.5 * (int(ys.min()) + int(ys.max()))))
        cx_ref = int(round(0.5 * (int(xs.min()) + int(xs.max()))))
        box = int(max(96, min(192, max(int(ys.max() - ys.min()), int(xs.max() - xs.min())) + 40)))
    else:
        cy_ref, cx_ref = h // 2, w // 2
        box = min(160, h, w)
    half = box // 2
    y0 = max(0, min(h - box, cy_ref - half))
    x0 = max(0, min(w - box, cx_ref - half))
    y1, x1 = y0 + box, x0 + box
    ref_crop = ref_luma[y0:y1, x0:x1]

    fr_crops = np.empty((k, box, box), dtype=np.float32)
    for j in range(k):
        ix = int(dx_c[j])
        iy = int(dy_c[j])
        if abs(ix) > max_shift + 4 or abs(iy) > max_shift + 4:
            ix = 0
            iy = 0
            dx_c[j] = 0
            dy_c[j] = 0
        sy0, sy1 = y0 - iy, y1 - iy
        sx0, sx1 = x0 - ix, x1 - ix
        if sy0 >= 0 and sy1 <= h and sx0 >= 0 and sx1 <= w:
            fr_crops[j] = fr_luma[j, sy0:sy1, sx0:sx1]
        else:
            pt, pb = max(0, -sy0), max(0, sy1 - h)
            pl, pr = max(0, -sx0), max(0, sx1 - w)
            sub = fr_luma[j, max(0, sy0) : min(h, sy1), max(0, sx0) : min(w, sx1)]
            if sub.size == 0:
                fr_crops[j] = fr_luma[j, y0:y1, x0:x1]
                dx_c[j] = 0
                dy_c[j] = 0
            else:
                fr_crops[j] = cv2.copyMakeBorder(sub, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)

    rdx, rdy = _measure_patch_shifts_batch(ref_crop, fr_crops, max_shift=max(12.0, max_shift), upsample_factor=upsample_factor)
    dx_out = dx_c.astype(np.float64) + rdx
    dy_out = dy_c.astype(np.float64) + rdy
    too_far = (np.abs(dx_out) > max_shift) | (np.abs(dy_out) > max_shift)
    dx_out = np.where(too_far, 0.0, dx_out)
    dy_out = np.where(too_far, 0.0, dy_out)
    return dx_out, dy_out


def _measure_patch_shift(
    ref_patch: np.ndarray,
    fr_patch: np.ndarray,
    max_shift: float,
    clamp_shift: bool = False,
) -> Tuple[float, float]:
    """Sub-pixel shift via Hann-windowed Guizar-Sicairos phase correlation."""
    dx_b, dy_b = _measure_patch_shifts_batch(ref_patch, fr_patch[None, ...], max_shift, clamp_shift=clamp_shift)
    return float(dx_b[0]), float(dy_b[0])


def _extract_raw_crop_with_integer_shift(
    frame_rgb: np.ndarray, y0: int, y1: int, x0: int, x1: int, total_dx: float, total_dy: float
) -> Tuple[np.ndarray, float, float]:
    """Slice un-interpolated raw pixels shifted by integer offset, leaving pure subpixel fractional residual."""
    h, w = frame_rgb.shape[:2]
    idx_x = int(round(total_dx))
    idx_y = int(round(total_dy))
    frac_x = float(total_dx - idx_x)
    frac_y = float(total_dy - idx_y)

    sy0, sy1 = y0 - idx_y, y1 - idx_y
    sx0, sx1 = x0 - idx_x, x1 - idx_x
    if sy0 >= 0 and sy1 <= h and sx0 >= 0 and sx1 <= w:
        return frame_rgb[sy0:sy1, sx0:sx1], frac_x, frac_y

    # Safe border clamp/reflect pad only if integer shift reaches frame edge
    pad_t = max(0, -sy0)
    pad_b = max(0, sy1 - h)
    pad_l = max(0, -sx0)
    pad_r = max(0, sx1 - w)
    crop = frame_rgb[max(0, sy0) : min(h, sy1), max(0, sx0) : min(w, sx1)]
    if crop.size == 0:
        return frame_rgb[y0:y1, x0:x1], 0.0, 0.0
    padded = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
    return padded, frac_x, frac_y


_AS4_K10 = np.array(
    [
        [-0.2, -0.3, -0.3, -0.3, -0.2],
        [-0.3, -0.1, -0.2, -0.1, -0.3],
        [-0.3, -0.2, 6.5, -0.2, -0.3],
        [-0.3, -0.1, -0.2, -0.1, -0.3],
        [-0.2, -0.3, -0.3, -0.3, -0.2],
    ],
    dtype=np.float32,
)
_DELTA_5 = np.zeros((5, 5), dtype=np.float32)
_DELTA_5[2, 2] = 1.0
_AS4_PURE = (_AS4_K10 - np.float32(0.10) * _DELTA_5) / np.float32(0.90)


def _as4_sharpen_and_blend(raw_stack: np.ndarray, blend_raw_pct: float) -> np.ndarray:
    """Exact black-box calibrated Multi-Zone 5x5 per-channel 'Sharpened' + 'Blend RAW in for X%' kernel."""
    img = np.clip(raw_stack, 0.0, 1.0).astype(np.float32)
    alpha = float(np.clip(blend_raw_pct / 100.0, 0.0, 0.95))
    if abs(alpha - 0.10) < 1e-4:
        k_eff = _AS4_K10
    else:
        k_eff = np.float32(alpha) * _DELTA_5 + np.float32(1.0 - alpha) * _AS4_PURE
    return np.clip(cv2.filter2D(img, cv2.CV_32F, k_eff, borderType=cv2.BORDER_REFLECT_101), 0.0, 1.0).astype(np.float32)


def _assemble_stack_for_k(
    keep_k: int,
    cand_indices: np.ndarray,
    cand_rgb: np.ndarray,
    global_int_shifts: List[Tuple[int, int]],
    global_luma_arr: np.ndarray,
    global_shifts: List[Tuple[float, float]],
    ref_luma: np.ndarray,
    aps: List[AlignmentPoint],
    sat_stack: Optional[np.ndarray],
    quality_report: QualityReport,
    config: StackConfig,
    scale: float,
    h: int,
    w: int,
    c: int,
    out_h: int,
    out_w: int,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> np.ndarray:
    """Assemble stacked master for a given frame count keep_k using precomputed integer-shifted buffers."""
    n_cand = len(cand_indices)
    top_indices = cand_indices[:keep_k]
    w_exp_p = float(np.clip(config.quality_weight_exp, 0.5, 4.0))
    bg_weights = np.power(np.clip(quality_report.raw_scores[top_indices], 0.05, 1.0), w_exp_p).astype(np.float32)

    if scale > 1.0 and not aps:
        eff_pixfrac = max(float(config.pixfrac), 0.92) if keep_k < 50 else float(config.pixfrac)
        bg_accum = np.zeros((out_h, out_w, c), dtype=np.float32)
        bg_w_accum = np.zeros((out_h, out_w), dtype=np.float32)
        for j in range(keep_k):
            gdx, gdy = global_shifts[j]
            _drizzle_splat_patch(
                cand_rgb[j], gdx, gdy, scale, eff_pixfrac, float(bg_weights[j]), bg_accum, bg_w_accum, 0, 0
            )
        bg_stack = np.divide(bg_accum, np.maximum(1e-6, bg_w_accum[..., None])).astype(np.float32)
    elif scale > 1.0:
        # Sky-only 0.05 safety cushion under real Drizzle AP patches (8-10x faster, identical planet pixels!)
        w_sum_bg = float(np.sum(bg_weights))
        bg_1x = np.zeros((h, w, c), dtype=np.float32)
        for j in range(keep_k):
            igx, igy = global_int_shifts[j]
            bg_1x += _shift_2d_integer(cand_rgb[j], igx, igy, 0.0) * bg_weights[j]
        bg_1x = (bg_1x / max(1e-8, w_sum_bg)).astype(np.float32)
        bg_stack = cv2.resize(bg_1x, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    else:
        w_sum_bg = float(np.sum(bg_weights))
        if not aps:
            aligned_bg = np.empty((keep_k, h, w, c), dtype=np.float32)
            for j in range(keep_k):
                gdx, gdy = global_shifts[j]
                aligned_bg[j] = _shift_patch_subpixel(cand_rgb[j], gdx, gdy)
            if config.combine_method == CombineMethod.WINSORIZED_SIGMA and keep_k >= 5:
                bg_stack = _winsorized_stack_patch(aligned_bg, bg_weights, config.sigma_low, config.sigma_high)
            else:
                w_exp = bg_weights[:, None, None, None]
                bg_stack = (np.sum(aligned_bg * w_exp, axis=0) / max(1e-8, w_sum_bg)).astype(np.float32)
        else:
            bg_accum = np.zeros((h, w, c), dtype=np.float32)
            for j in range(keep_k):
                igx, igy = global_int_shifts[j]
                bg_accum += _shift_2d_integer(cand_rgb[j], igx, igy, 0.0) * bg_weights[j]
            bg_stack = (bg_accum / max(1e-8, w_sum_bg)).astype(np.float32)

    if not aps:
        out_stack = np.clip(bg_stack, 0.0, 1.0).astype(np.float32)
    else:
        local_max_shift = min(4.0, max(1.8, config.max_ap_shift * 0.30))
        blend_accum = bg_stack * 0.05
        weight_accum = np.full((out_h, out_w), 0.05, dtype=np.float32)
        feather_cache: dict[int, np.ndarray] = {}
        nr_s = 1 if int(np.clip(config.noise_robust, 1, 8)) <= 4 else 2

        def _process_one_ap(ap: AlignmentPoint):
            half = ap.size // 2
            y0, y1 = max(0, ap.y - half), min(h, ap.y - half + ap.size)
            x0, x1 = max(0, ap.x - half), min(w, ap.x - half + ap.size)
            ph, pw = y1 - y0, x1 - x0
            if ph < 12 or pw < 12:
                return None

            ref_p_luma = ref_luma[y0:y1, x0:x1]
            if config.force_global_quality:
                local_order = np.arange(keep_k, dtype=np.int32)
                sel_w = bg_weights
            else:
                if sat_stack is not None:
                    if config.quality_metric == QualityMetric.MODIFIED_LAPLACIAN:
                        iy0, iy1, ix0, ix1 = y0 + nr_s, y1 - nr_s, x0 + nr_s, x1 - nr_s
                    elif config.quality_metric == QualityMetric.BRENNER:
                        iy0, iy1, ix0, ix1 = y0, y1, x0 + 2, x1
                    else:
                        iy0, iy1, ix0, ix1 = y0, y1, x0, x1
                    if iy1 > iy0 and ix1 > ix0:
                        local_q = (
                            sat_stack[:, iy1, ix1]
                            - sat_stack[:, iy0, ix1]
                            - sat_stack[:, iy1, ix0]
                            + sat_stack[:, iy0, ix0]
                        ) / float((iy1 - iy0) * (ix1 - ix0))
                    else:
                        local_q = np.zeros(n_cand, dtype=np.float32)
                else:
                    local_q = np.array(
                        [
                            score_patch_quality(
                                global_luma_arr[j, y0:y1, x0:x1],
                                metric=config.quality_metric,
                                noise_robust=config.noise_robust,
                            )
                            for j in range(n_cand)
                        ],
                        dtype=np.float32,
                    )
                local_order = np.argsort(-local_q)[:keep_k]
                sel_q = local_q[local_order]
                q_min, q_max = float(np.min(sel_q)), float(np.max(sel_q))
                if q_max - q_min > 1e-8:
                    q_lin = (0.2 + 0.8 * (sel_q - q_min) / (q_max - q_min)).astype(np.float32)
                    sel_w = np.power(q_lin, w_exp_p).astype(np.float32)
                else:
                    sel_w = np.ones(keep_k, dtype=np.float32)

            ap_dx, ap_dy = _measure_patch_shifts_batch(
                ref_p_luma, global_luma_arr[local_order, y0:y1, x0:x1], local_max_shift, clamp_shift=True
            )

            if scale > 1.0:
                eff_pixfrac = max(float(config.pixfrac), 0.92) if keep_k < 50 else float(config.pixfrac)
                oy0 = int(round(y0 * scale))
                ox0 = int(round(x0 * scale))
                oh = int(round(ph * scale))
                ow = int(round(pw * scale))
                p_acc = np.zeros((oh, ow, c), dtype=np.float32)
                p_wacc = np.zeros((oh, ow), dtype=np.float32)
                for j, cand_pos in enumerate(local_order):
                    ci = int(cand_pos)
                    igx, igy = global_int_shifts[ci]
                    raw_patch, frac_x, frac_y = _extract_raw_crop_with_integer_shift(
                        cand_rgb[ci], y0, y1, x0, x1, float(igx) + float(ap_dx[j]), float(igy) + float(ap_dy[j])
                    )
                    _drizzle_splat_patch(
                        raw_patch, frac_x, frac_y, scale, eff_pixfrac, float(sel_w[j]), p_acc, p_wacc, 0, 0
                    )
                valid = p_wacc > 1e-6
                patch_stack = bg_stack[oy0 : oy0 + oh, ox0 : ox0 + ow].copy()
                for ch_i in range(c):
                    patch_stack[..., ch_i] = np.where(
                        valid, p_acc[..., ch_i] / np.maximum(1e-6, p_wacc), patch_stack[..., ch_i]
                    )
                return (oy0, oy0 + oh, ox0, ox0 + ow, oh, ow, patch_stack)
            else:
                aligned_patches = np.empty((keep_k, ph, pw, c), dtype=np.float32)
                shift_pad = 6
                for j, cand_pos in enumerate(local_order):
                    ci = int(cand_pos)
                    igx, igy = global_int_shifts[ci]
                    tot_dx = float(igx) + float(ap_dx[j])
                    tot_dy = float(igy) + float(ap_dy[j])
                    idx_x, idx_y = int(round(tot_dx)), int(round(tot_dy))
                    frac_x, frac_y = float(tot_dx - idx_x), float(tot_dy - idx_y)
                    if (y0 - idx_y) >= 0 and (y1 - idx_y) <= h and (x0 - idx_x) >= 0 and (x1 - idx_x) <= w:
                        aligned_patches[j] = _extract_shifted_patch(
                            cand_rgb[ci], y0 - idx_y, y1 - idx_y, x0 - idx_x, x1 - idx_x, frac_x, frac_y, pad=shift_pad
                        )
                    else:
                        raw_crop, fx, fy = _extract_raw_crop_with_integer_shift(
                            cand_rgb[ci], y0, y1, x0, x1, tot_dx, tot_dy
                        )
                        aligned_patches[j] = _shift_patch_subpixel(raw_crop, fx, fy)

                if config.combine_method == CombineMethod.WINSORIZED_SIGMA and keep_k >= 5:
                    patch_stack = _winsorized_stack_patch(aligned_patches, sel_w, config.sigma_low, config.sigma_high)
                else:
                    w_exp = sel_w[:, None, None, None]
                    patch_stack = (np.sum(aligned_patches * w_exp, axis=0) / np.sum(w_exp)).astype(np.float32)
                return (y0, y1, x0, x1, ph, pw, patch_stack)

        # OpenCV warpAffine & NumPy FFT/median release the GIL -> multi-core AP stacking is 2-4x faster
        n_workers = min(len(aps), max(1, min(6, os.cpu_count() or 2)))
        if n_workers >= 2 and len(aps) >= 6:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                ap_results = list(pool.map(_process_one_ap, aps))
        else:
            ap_results = [_process_one_ap(ap) for ap in aps]

        for ap_idx, item in enumerate(ap_results):
            if item is None:
                continue
            by0, by1, bx0, bx1, bh, bw, patch_stack = item
            if (bh, bw) not in feather_cache:
                if bh == bw:
                    feather_cache[(bh, bw)] = _raised_cosine_window(bh)
                else:
                    feather_cache[(bh, bw)] = cv2.resize(
                        _raised_cosine_window(max(16, max(bh, bw))), (bw, bh), interpolation=cv2.INTER_LINEAR
                    )
            feather = feather_cache[(bh, bw)]
            blend_accum[by0:by1, bx0:bx1] += patch_stack * feather[..., None]
            weight_accum[by0:by1, bx0:bx1] += feather
            if progress_cb and (ap_idx % 8 == 0 or ap_idx == len(aps) - 1):
                progress_cb(3, 5, f"Aligned AP {ap_idx + 1}/{len(aps)}...")

        out_stack = np.clip(blend_accum / np.maximum(1e-6, weight_accum[..., None]), 0.0, 1.0).astype(np.float32)

    if config.rgb_align_on_stack:
        from helios.engine.postprocess import apply_rgb_shift, measure_rgb_dispersion

        sr, sb = measure_rgb_dispersion(out_stack)
        out_stack = apply_rgb_shift(out_stack, sr, sb)

    if config.normalize_stack:
        # Exact Multi-Zone Normalize Stack scaling against global peak max (verified vs norm70 TIF)
        peak = float(np.max(out_stack))
        target_peak = float(np.clip(config.normalize_percent, 40.0, 98.0)) / 100.0
        if peak > 0.05:
            out_stack = np.clip(out_stack * (target_peak / peak), 0.0, 1.0).astype(np.float32)

    return out_stack


def _has_abrupt_line_artifact(luma: np.ndarray) -> bool:
    """Detect torn/dropped horizontal or vertical camera scanline jumps (Multi-Zone Abrupt Artifact Filter)."""
    if min(luma.shape) < 24:
        return False
    row_diff = np.mean(np.abs(np.diff(luma, axis=0)), axis=1).astype(np.float32)
    col_diff = np.mean(np.abs(np.diff(luma, axis=1)), axis=0).astype(np.float32)
    for prof in (row_diff, col_diff):
        if len(prof) < 9:
            continue
        # Compare each row/col jump against local 5-tap median so smooth limb/ring edges don't trigger
        padded = np.pad(prof, 2, mode="edge")
        med5 = np.median(
            np.stack([padded[0:-4], padded[1:-3], padded[2:-2], padded[3:-1], padded[4:]], axis=0),
            axis=0,
        )
        hp = np.abs(prof - med5)
        hp_med = float(np.median(hp))
        hp_mad = float(np.median(np.abs(hp - hp_med))) * 1.4826
        if float(np.max(hp)) > max(0.11, hp_med + 18.0 * max(1e-4, hp_mad)):
            return True
    return False


def _deband_frame(rgb: np.ndarray, mode: str) -> np.ndarray:
    """Multi-Zone Experimental Horizontal/Vertical CMOS sensor banding correction."""
    m = mode.strip().lower()
    if m == "off":
        return rgb
    out = rgb.copy()
    luma = to_luminance(out)
    bg_level = float(np.percentile(luma, 30))
    bg_mask = luma <= (bg_level + 0.06)
    min_bg_frac = 0.25

    def _fix_axis(img: np.ndarray, axis_row: bool) -> np.ndarray:
        n_lines = img.shape[0] if axis_row else img.shape[1]
        for ch in range(img.shape[2]):
            plane = img[..., ch]
            global_med = float(np.median(plane[bg_mask])) if np.mean(bg_mask) >= min_bg_frac else float(np.median(plane))
            bias = np.zeros(n_lines, dtype=np.float32)
            for idx in range(n_lines):
                line = plane[idx, :] if axis_row else plane[:, idx]
                mask_line = bg_mask[idx, :] if axis_row else bg_mask[:, idx]
                if np.mean(mask_line) >= min_bg_frac:
                    bias[idx] = float(np.median(line[mask_line])) - global_med
            if np.max(np.abs(bias)) < 1e-4 and np.mean(bg_mask) < min_bg_frac:
                # Surface close-up fallback: strip only narrow 1D high-frequency line offset relative to smooth 9-tap mean
                raw_means = np.mean(plane, axis=1 if axis_row else 0).astype(np.float32)
                sm = cv2.GaussianBlur(raw_means.reshape(-1, 1), (1, 9), sigmaX=2.2).ravel()
                bias = np.clip(raw_means - sm, -0.02, 0.02)
            else:
                bias = np.clip(bias, -0.05, 0.05)
            if axis_row:
                plane[:] = np.clip(plane - bias[:, None], 0.0, 1.0)
            else:
                plane[:] = np.clip(plane - bias[None, :], 0.0, 1.0)
        return img

    if m in ("horizontal", "both"):
        out = _fix_axis(out, axis_row=True)
    if m in ("vertical", "both"):
        out = _fix_axis(out, axis_row=False)
    return out


def stack_sequence(
    sequence: CaptureSequence,
    quality_report: QualityReport,
    config: StackConfig,
    custom_aps: Optional[List[AlignmentPoint]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> StackResult:
    """Run full multi-AP lucky-imaging stacking + optional raw-phase Drizzle & Multi-Zone multi-cutoffs."""
    n_total = len(sequence)
    if config.max_frames > 0:
        keep_k = max(1, min(n_total, int(config.max_frames)))
    else:
        keep_k = max(1, min(n_total, int(np.ceil(n_total * (config.keep_percent / 100.0)))))

    extra_cutoffs = [float(p) for p in (config.multi_cutoffs or []) if p > 0.0]
    extra_ks = {p: max(1, min(n_total, int(np.ceil(n_total * (p / 100.0))))) for p in extra_cutoffs}
    max_k = max([keep_k] + list(extra_ks.values()))

    cand_limit = min(n_total, max(max_k, int(max_k * 1.25) + 6)) if config.detect_abrupt_artifacts else max_k
    deband_active = str(config.deband_mode).strip().lower() != "off"
    # Read candidate frames in ascending temporal order to prevent catastrophic random H.264/MP4 GOP seeks!
    ranked_indices = [int(i) for i in quality_report.sorted_indices]
    fetch_count = min(n_total, max(cand_limit, cand_limit + (16 if config.detect_abrupt_artifacts else 0)))
    rank_pos_map = {src_idx: r_pos for r_pos, src_idx in enumerate(ranked_indices[:fetch_count])}
    fetched_frames: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for src_idx in sorted(rank_pos_map.keys()):
        fr = sequence.get_frame(src_idx)
        if deband_active:
            fr = _deband_frame(fr, config.deband_mode)
        lu = to_luminance(fr)
        fetched_frames[src_idx] = (fr, lu)

    cand_rgb_list: List[np.ndarray] = []
    cand_luma_list: List[np.ndarray] = []
    kept_cand_indices: List[int] = []
    for src_idx in ranked_indices[:fetch_count]:
        fr, lu = fetched_frames[src_idx]
        if config.detect_abrupt_artifacts and _has_abrupt_line_artifact(lu):
            continue
        cand_rgb_list.append(fr)
        cand_luma_list.append(lu)
        kept_cand_indices.append(src_idx)
        if len(cand_rgb_list) >= cand_limit:
            break

    # Safety fallback if every frame triggered artifact detector (never crash)
    if not cand_rgb_list:
        for src_idx in ranked_indices[: min(fetch_count, cand_limit)]:
            fr, lu = fetched_frames[src_idx]
            cand_rgb_list.append(fr)
            cand_luma_list.append(lu)
            kept_cand_indices.append(src_idx)
    fetched_frames.clear()

    cand_indices = np.asarray(kept_cand_indices, dtype=np.int32)
    n_cand = len(cand_indices)
    keep_k = min(keep_k, n_cand)
    extra_ks = {p: min(ek, n_cand) for p, ek in extra_ks.items()}

    cand_rgb = np.stack(cand_rgb_list, axis=0).astype(np.float32)
    cand_luma = np.stack(cand_luma_list, axis=0).astype(np.float32)
    _, h, w, c = cand_rgb.shape

    if progress_cb:
        progress_cb(1, 5, "Building clean reference frame...")

    max_global_shift = max(float(config.max_ap_shift), float(min(h, w)) * 0.25)

    auto_ref_n = max(1, min(keep_k, max(5, int(n_total * 0.15))))
    ref_n = max(1, min(n_cand, int(config.ref_frame_count))) if config.ref_frame_count > 0 else auto_ref_n
    anchor_luma = cand_luma[0]
    p1_dx, p1_dy = _measure_global_shifts_fast(anchor_luma, cand_luma[:ref_n], max_shift=max_global_shift)
    ref_accum = np.zeros((h, w, c), dtype=np.float32)
    for j in range(ref_n):
        mat = np.float32([[1.0, 0.0, float(p1_dx[j])], [0.0, 1.0, float(p1_dy[j])]])
        ref_accum += cv2.warpAffine(cand_rgb[j], mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    ref_rgb = (ref_accum / float(ref_n)).astype(np.float32)

    if config.double_stack_ref and ref_n >= 3:
        ref_luma1 = to_luminance(ref_rgb)
        p2_dx, p2_dy = _measure_global_shifts_fast(ref_luma1, cand_luma[:ref_n], max_shift=max_global_shift)
        ref_accum = np.zeros((h, w, c), dtype=np.float32)
        for j in range(ref_n):
            mat = np.float32([[1.0, 0.0, float(p2_dx[j])], [0.0, 1.0, float(p2_dy[j])]])
            ref_accum += cv2.warpAffine(cand_rgb[j], mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        ref_rgb = (ref_accum / float(ref_n)).astype(np.float32)

    ref_luma = to_luminance(ref_rgb)
    aps = custom_aps if custom_aps is not None else generate_ap_grid(
        ref_rgb,
        ap_size=config.ap_size,
        min_brightness=config.min_brightness,
        close_to_edge=config.close_to_edge,
        multiscale=config.multiscale_ap,
    )

    scale = float(config.drizzle_scale)
    out_h = int(round(h * scale))
    out_w = int(round(w * scale))

    g_dx, g_dy = _measure_global_shifts_fast(ref_luma, cand_luma, max_shift=max_global_shift)
    global_int_shifts: List[Tuple[int, int]] = [(int(round(float(g_dx[j]))), int(round(float(g_dy[j])))) for j in range(n_cand)]
    global_shifts: List[Tuple[float, float]] = [(float(g_dx[j]), float(g_dy[j])) for j in range(n_cand)]
    global_luma_arr = np.empty((n_cand, h, w), dtype=np.float32)
    for j in range(n_cand):
        igx, igy = global_int_shifts[j]
        global_luma_arr[j] = _shift_2d_integer(cand_luma[j], igx, igy, 0.0)

    if progress_cb:
        progress_cb(2, 5, f"Stacking {keep_k} frames across {len(aps)} APs...")

    sat_stack: Optional[np.ndarray] = None
    if aps and not config.force_global_quality:
        sample_emap = compute_quality_energy_map(global_luma_arr[0], config.quality_metric, config.noise_robust)
        if sample_emap is not None:
            sat_stack = np.empty((n_cand, h + 1, w + 1), dtype=np.float64)
            sat_stack[0] = cv2.integral(sample_emap)
            for j in range(1, n_cand):
                em = compute_quality_energy_map(global_luma_arr[j], config.quality_metric, config.noise_robust)
                sat_stack[j] = cv2.integral(em)

    out_stack = _assemble_stack_for_k(
        keep_k,
        cand_indices,
        cand_rgb,
        global_int_shifts,
        global_luma_arr,
        global_shifts,
        ref_luma,
        aps,
        sat_stack,
        quality_report,
        config,
        scale,
        h,
        w,
        c,
        out_h,
        out_w,
        progress_cb=progress_cb,
    )

    extra_stacks: Dict[float, np.ndarray] = {}
    for pct, ek in extra_ks.items():
        if ek == keep_k:
            extra_stacks[pct] = out_stack.copy()
        else:
            extra_stacks[pct] = _assemble_stack_for_k(
                ek,
                cand_indices,
                cand_rgb,
                global_int_shifts,
                global_luma_arr,
                global_shifts,
                ref_luma,
                aps,
                sat_stack,
                quality_report,
                config,
                scale,
                h,
                w,
                c,
                out_h,
                out_w,
                progress_cb=None,
            )

    sharpened = (
        _as4_sharpen_and_blend(out_stack, config.sharpen_blend_raw_pct) if config.sharpen_stack else None
    )

    if progress_cb:
        progress_cb(5, 5, "Finalizing stacked master...")

    return StackResult(
        raw_stack=out_stack,
        reference_frame=ref_rgb,
        alignment_points=aps,
        frames_used=keep_k,
        drizzle_scale=scale,
        sharpened_stack=sharpened,
        extra_stacks=extra_stacks,
    )
