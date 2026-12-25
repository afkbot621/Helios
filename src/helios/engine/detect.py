"""Auto-find, segmentation, centering, and stabilization algorithms.

Implements:
- MAD sky background & noise-floor estimation
- Automatic Planet vs. Surface mode classification
- Hot-pixel-safe binary masking with morphological closing (bridges ring gaps)
- Four centering algorithms: Dynamic COG, Fitzgibbon Ellipse Fit,
  RANSAC Crescent Limb Circle Fit, and Surface Anchor FFT Phase Correlation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
from skimage.registration import phase_cross_correlation

from helios.io.media import CaptureMetadata, CaptureSequence, MemorySequence


class StabilizeMode(str, Enum):
    AUTO = "Auto"
    PLANET = "Planet (COG)"
    SURFACE = "Surface (Anchor)"


class CenterMethod(str, Enum):
    AUTO = "Auto"
    COG = "Dynamic COG"
    ELLIPSE = "Ellipse Fit"
    CRESCENT_RANSAC = "RANSAC Crescent Limb"
    SURFACE_FFT = "Surface Anchor FFT"


class CropPreset(str, Enum):
    AUTO_AOI_TIGHT = "Auto AOI Tight (+35% Sky)"
    AUTO_AOI = "Auto AOI (+75% Sky)"
    AUTO_AOI_WIDE = "Auto AOI Wide (+140% Sky)"
    AUTO_AOI_ULTRA = "Auto AOI Minimal (+220% Sky)"
    CENTER_ONLY = "Center Only (No Crop)"
    BOX_256 = "256 × 256 px"
    BOX_320 = "320 × 320 px"
    BOX_384 = "384 × 384 px"
    BOX_512 = "512 × 512 px"
    BOX_640 = "640 × 640 px"
    BOX_768 = "768 × 768 px"
    BOX_1024 = "1024 × 1024 px"


@dataclass
class DetectionResult:
    mode: StabilizeMode
    method_used: CenterMethod
    center_x: float
    center_y: float
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    ellipse: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]  # ((cx,cy),(w,h),angle)
    bg_median: float
    noise_sigma: float
    fill_ratio: float
    convexity: float
    mask: np.ndarray


def to_luminance(rgb: np.ndarray) -> np.ndarray:
    """Convert HxWx3 float32 RGB to Rec.709 luminance float32 HxW."""
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def estimate_background_mad(luma: np.ndarray) -> Tuple[float, float]:
    """Estimate sky background level and robust Gaussian-equivalent noise sigma via MAD."""
    h, w = luma.shape
    border = np.concatenate([
        luma[: max(4, h // 12), :].ravel(),
        luma[-max(4, h // 12) :, :].ravel(),
        luma[:, : max(4, w // 12)].ravel(),
        luma[:, -max(4, w // 12) :].ravel(),
    ])
    b_med = float(np.median(border))
    b_mad = float(np.median(np.abs(border - b_med)))
    sigma = max(1e-5, 1.4826 * b_mad)
    return b_med, sigma


def _fit_circle_3pts(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Optional[Tuple[float, float, float]]:
    ax, ay = float(p1[0]), float(p1[1])
    bx, by = float(p2[0]), float(p2[1])
    cx, cy = float(p3[0]), float(p3[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = float(np.hypot(ax - ux, ay - uy))
    return ux, uy, r


def _ransac_crescent_center(
    luma_clean: np.ndarray,
    mask: np.ndarray,
    fallback_xy: Tuple[float, float],
    seed: int = 17,
) -> Tuple[float, float, float]:
    """Recover true geometric center of a crescent planet using outer bright-limb RANSAC circle fit."""
    # Extract outer boundary edges of the mask where intensity gradient is strongest
    edges = cv2.Canny((mask.astype(np.uint8) * 255), 50, 150)
    ys, xs = np.nonzero(edges)
    if len(xs) < 20:
        return fallback_xy[0], fallback_xy[1], 0.0

    # Keep top 55% sharpest gradient edge points (rejects soft interior terminator)
    gx = cv2.Sobel(luma_clean, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma_clean, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx[ys, xs], gy[ys, xs])
    thresh = np.percentile(gmag, 45.0)
    keep = gmag >= thresh
    pts = np.stack([xs[keep], ys[keep]], axis=1).astype(np.float32)
    if len(pts) < 12:
        return fallback_xy[0], fallback_xy[1], 0.0

    rng = np.random.default_rng(seed)
    h, w = mask.shape
    max_r = max(h, w) * 0.65
    best_inliers = 0
    best_model: Optional[Tuple[float, float, float]] = None

    for _ in range(180):
        idx = rng.choice(len(pts), size=3, replace=False)
        circle = _fit_circle_3pts(pts[idx[0]], pts[idx[1]], pts[idx[2]])
        if circle is None:
            continue
        cx, cy, r = circle
        if r < 6.0 or r > max_r:
            continue
        dists = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inliers = int(np.sum(dists < 2.2))
        if inliers > best_inliers:
            best_inliers = inliers
            best_model = (cx, cy, r)

    if best_model is None or best_inliers < max(8, int(len(pts) * 0.22)):
        return fallback_xy[0], fallback_xy[1], 0.0
    return best_model


def detect_target(
    frame_rgb: np.ndarray,
    mode: StabilizeMode = StabilizeMode.AUTO,
    method: CenterMethod = CenterMethod.AUTO,
    sigma_k: float = 6.0,
    detect_threshold_u8: Optional[int] = None,
) -> DetectionResult:
    """Locate target, classify Planet vs Surface, and compute sub-pixel center."""
    luma = to_luminance(frame_rgb)
    h, w = luma.shape
    bg, sigma = estimate_background_mad(luma)

    # Distinguish extended Surface (Moon/Sun filling frame) from isolated Planet against sky:
    # For an isolated planet, the outer border is dark/flat sky (border median << 95th pct).
    p05 = float(np.percentile(luma, 5.0))
    p95 = float(np.percentile(luma, 95.0))
    border_vals = np.concatenate([
        luma[: max(4, h // 14), :].ravel(),
        luma[-max(4, h // 14) :, :].ravel(),
        luma[:, : max(4, w // 14)].ravel(),
        luma[:, -max(4, w // 14) :].ravel(),
    ])
    border_active = float(np.mean(border_vals > max(0.10, p05 + 0.15 * (p95 - p05))))
    luma_clean = np.maximum(0.0, luma - bg)

    # Median filter ONLY on detection copy to eliminate hot pixels / cosmic rays
    med_filtered = cv2.medianBlur((np.clip(luma_clean, 0.0, 1.0) * 255.0).astype(np.uint8), 5)
    med_clean = med_filtered.astype(np.float32) / 255.0

    # Adaptive threshold: max(k * sigma, 10% of peak clean signal) or manual pre-process 1..255 threshold
    peak = float(np.percentile(med_clean, 99.7))
    if detect_threshold_u8 is not None:
        thresh = float(np.clip(int(detect_threshold_u8) / 255.0, 0.002, 0.98))
    else:
        thresh = max(sigma_k * sigma, peak * 0.10, 0.015)
    binary = (med_clean > thresh).astype(np.uint8)

    # Morphological closing bridges Saturn's Cassini division & small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    fill_ratio = float(np.mean(closed))
    border_contact = int(
        np.any(closed[0, :]) + np.any(closed[-1, :]) + np.any(closed[:, 0]) + np.any(closed[:, -1])
    )

    resolved_mode = mode
    if resolved_mode == StabilizeMode.AUTO:
        if border_active > 0.40 or border_contact >= 3:
            resolved_mode = StabilizeMode.SURFACE
        else:
            resolved_mode = StabilizeMode.PLANET

    if resolved_mode == StabilizeMode.SURFACE:
        return DetectionResult(
            mode=StabilizeMode.SURFACE,
            method_used=CenterMethod.SURFACE_FFT,
            center_x=w / 2.0,
            center_y=h / 2.0,
            bbox=(0, 0, w, h),
            ellipse=None,
            bg_median=bg,
            noise_sigma=sigma,
            fill_ratio=fill_ratio,
            convexity=1.0,
            mask=np.ones((h, w), dtype=bool),
        )

    # Select connected component maximizing total integrated flux
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    best_label = 0
    best_flux = -1.0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        comp_mask = labels == lbl
        flux = float(np.sum(luma_clean[comp_mask]))
        if flux > best_flux:
            best_flux = flux
            best_label = lbl

    if best_label == 0:
        return DetectionResult(
            mode=StabilizeMode.PLANET,
            method_used=CenterMethod.COG,
            center_x=w / 2.0,
            center_y=h / 2.0,
            bbox=(0, 0, w, h),
            ellipse=None,
            bg_median=bg,
            noise_sigma=sigma,
            fill_ratio=0.0,
            convexity=1.0,
            mask=np.zeros((h, w), dtype=bool),
        )

    target_mask = labels == best_label
    bx = int(stats[best_label, cv2.CC_STAT_LEFT])
    by = int(stats[best_label, cv2.CC_STAT_TOP])
    bw = int(stats[best_label, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_label, cv2.CC_STAT_HEIGHT])

    # Compute Dynamic COG
    ys, xs = np.nonzero(target_mask)
    weights = luma_clean[ys, xs]
    w_sum = float(np.sum(weights)) + 1e-8
    cog_x = float(np.sum(xs * weights) / w_sum)
    cog_y = float(np.sum(ys * weights) / w_sum)

    # Contour, Convexity & Fitzgibbon Ellipse Fit
    contours, _ = cv2.findContours(target_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ellipse = None
    convexity = 1.0
    ransac_radius = 0.0
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt))) + 1e-6
        convexity = min(1.0, area / hull_area)
        if len(cnt) >= 5:
            ellipse = cv2.fitEllipse(cnt)

    chosen_method = method
    cx, cy = cog_x, cog_y

    if chosen_method == CenterMethod.AUTO:
        # Check if object looks crescent-shaped (low fill vs circumscribed circle AND asymmetric under 180° flip)
        # Symmetric ringed planets like low-tilt Saturn also have low area_ratio, so guard with centrosymmetry.
        if ellipse is not None and len(ys) > 0:
            (_, _), (ew, eh), _ = ellipse
            major = max(ew, eh)
            minor = min(ew, eh)
            aspect = major / max(1.0, minor)
            circle_area = np.pi * (major * 0.5) ** 2
            area_ratio = float(np.sum(target_mask)) / max(1.0, circle_area)
            tcrop = target_mask[by : by + bh, bx : bx + bw]
            csym = float(np.sum(tcrop & tcrop[::-1, ::-1])) / max(1.0, float(np.sum(tcrop | tcrop[::-1, ::-1])))
            if area_ratio < 0.72 and aspect < 1.85 and csym < 0.76:
                chosen_method = CenterMethod.CRESCENT_RANSAC
            else:
                chosen_method = CenterMethod.COG
        else:
            chosen_method = CenterMethod.COG

    if chosen_method == CenterMethod.ELLIPSE and ellipse is not None:
        cx, cy = float(ellipse[0][0]), float(ellipse[0][1])
    elif chosen_method == CenterMethod.CRESCENT_RANSAC:
        rcx, rcy, rr = _ransac_crescent_center(luma_clean, target_mask, (cog_x, cog_y))
        if rr > 0:
            cx, cy = rcx, rcy
            ransac_radius = rr
        else:
            chosen_method = CenterMethod.COG

    # Expand bounding box if RANSAC recovered a larger full disk around a thin crescent
    if ransac_radius > 6.0:
        bx = max(0, int(round(cx - ransac_radius)))
        by = max(0, int(round(cy - ransac_radius)))
        bw = min(w - bx, int(round(2.0 * ransac_radius)))
        bh = min(h - by, int(round(2.0 * ransac_radius)))

    return DetectionResult(
        mode=StabilizeMode.PLANET,
        method_used=chosen_method,
        center_x=cx,
        center_y=cy,
        bbox=(bx, by, bw, bh),
        ellipse=ellipse,
        bg_median=bg,
        noise_sigma=sigma,
        fill_ratio=fill_ratio,
        convexity=convexity,
        mask=target_mask,
    )


@lru_cache(maxsize=16)
def _hann2d(h: int, w: int) -> np.ndarray:
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)


def _fast_planet_cog(frame_rgb: np.ndarray, bg_median: float, thresh: float) -> Optional[Tuple[float, float]]:
    """Fast vectorized intensity-weighted COG via OpenCV image moments."""
    luma = to_luminance(frame_rgb)
    luma_clean = np.maximum(np.float32(0.0), luma - np.float32(bg_median))
    local_mean = cv2.blur(luma_clean, (3, 3))
    masked = np.where((luma_clean > thresh) & (local_mean > thresh * 0.35), luma_clean, np.float32(0.0))
    m = cv2.moments(masked)
    if m["m00"] <= 2.0:
        return None
    return float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])


def compute_surface_shift(
    ref_luma: np.ndarray,
    frame_luma: np.ndarray,
    anchor_box: Optional[Tuple[int, int, int, int]] = None,
    upsample_factor: int = 20,
) -> Tuple[float, float]:
    """Compute sub-pixel (dx, dy) shift via Hann-windowed Guizar-Sicairos phase correlation."""
    h, w = ref_luma.shape
    if anchor_box is None:
        # Auto-pick central 45% high-contrast anchor box
        bw, bh = max(64, int(w * 0.45)), max(64, int(h * 0.45))
        ax, ay = (w - bw) // 2, (h - bh) // 2
    else:
        ax, ay, bw, bh = anchor_box

    ax = max(0, min(w - 16, ax))
    ay = max(0, min(h - 16, ay))
    bw = min(bw, w - ax)
    bh = min(bh, h - ay)

    win = _hann2d(bh, bw)
    r_patch = (ref_luma[ay : ay + bh, ax : ax + bw] - np.mean(ref_luma[ay : ay + bh, ax : ax + bw])) * win
    f_patch = (frame_luma[ay : ay + bh, ax : ax + bw] - np.mean(frame_luma[ay : ay + bh, ax : ax + bw])) * win

    shift_yx, _, _ = phase_cross_correlation(
        r_patch, f_patch, upsample_factor=upsample_factor, normalization=None
    )
    return float(shift_yx[1]), float(shift_yx[0])


def _preorient_frame(
    frame: np.ndarray,
    flip_h: bool = False,
    flip_v: bool = False,
    rotate_steps: int = 0,
) -> np.ndarray:
    out = frame
    k = int(rotate_steps) % 4
    if k:
        out = np.rot90(out, k=k, axes=(0, 1))
    if flip_h:
        out = out[:, ::-1, :]
    if flip_v:
        out = out[::-1, :, :]
    return np.ascontiguousarray(out) if (k or flip_h or flip_v) else out


def stabilize_sequence(
    capture: CaptureSequence,
    mode: StabilizeMode = StabilizeMode.AUTO,
    method: CenterMethod = CenterMethod.AUTO,
    roi_padding: float = 1.75,
    crop_preset: CropPreset = CropPreset.AUTO_AOI,
    anchor_box: Optional[Tuple[int, int, int, int]] = None,
    equalize_brightness: bool = False,
    keep_best_pct: float = 100.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    frame_range: Optional[Tuple[int, int]] = None,
    reject_bad_frames: bool = False,
    convert_to_mono: bool = False,
    mono_channel: str = "Luminance",
    pre_median_filter: bool = False,
    pre_gamma: float = 1.0,
    stretch_white_pct: float = 0.0,
    detect_threshold_u8: Optional[int] = None,
    min_cloud_flux_pct: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
    rotate_steps: int = 0,
) -> Tuple[MemorySequence, DetectionResult, np.ndarray]:
    """Auto-center and crop/stabilize all frames into a centered MemorySequence.

    Supports built-in frame range trim, blank/overexposed rejection, cloud-flux drop filter,
    pre-orientation flip/rotate, mono channel conversion, salt-and-pepper median noise filter,
    histogram stretch/gamma, fixed square AOIs, generous sky margins, and quality pre-filtering.
    """
    n_orig = len(capture)
    if frame_range is not None:
        f_start = max(0, min(n_orig - 1, int(frame_range[0])))
        f_end = max(f_start + 1, min(n_orig, int(frame_range[1]) + 1))
        selected_indices = list(range(f_start, f_end))
    else:
        selected_indices = list(range(n_orig))

    def _get_preoriented(idx: int) -> np.ndarray:
        return _preorient_frame(capture.get_frame(idx), flip_h=flip_h, flip_v=flip_v, rotate_steps=rotate_steps)

    # Single-pass lightweight stats cache avoids re-reading disk/MP4 frames across multiple pre-process pre-filters
    stats_needed = (
        (reject_bad_frames and len(selected_indices) >= 3)
        or (min_cloud_flux_pct > 1.0 and len(selected_indices) >= 3)
        or (keep_best_pct < 99.5 and len(selected_indices) >= 4)
    )
    frame_cache: dict[int, np.ndarray] = {}
    first_frame = _get_preoriented(selected_indices[0])
    det0 = detect_target(first_frame, mode=mode, method=method, detect_threshold_u8=detect_threshold_u8)

    if stats_needed:
        n_sel = len(selected_indices)
        pks = np.empty(n_sel, dtype=np.float32)
        clips = np.empty(n_sel, dtype=np.float32)
        flux_vals = np.empty(n_sel, dtype=np.float32)
        lap_scores = np.empty(n_sel, dtype=np.float32)
        need_flux = min_cloud_flux_pct > 1.0 and n_sel >= 3
        need_lap = keep_best_pct < 99.5 and n_sel >= 4
        need_bad = reject_bad_frames and n_sel >= 3 and det0.mode != StabilizeMode.SURFACE
        # Only keep RAM cache for small sequences (< 128 frames) to stay memory-safe on long 4K captures
        cache_ok = n_sel <= 128 and (first_frame.nbytes * n_sel) <= 512 * 1024 * 1024
        if cache_ok:
            frame_cache[selected_indices[0]] = first_frame
        for j, idx in enumerate(selected_indices):
            fr_j = first_frame if j == 0 else _get_preoriented(idx)
            if cache_ok and j > 0:
                frame_cache[idx] = fr_j
            lu = to_luminance(fr_j)
            if need_bad:
                pks[j] = float(np.percentile(lu, 99.5))
                clips[j] = float(np.mean(lu >= 0.996))
            if need_flux:
                bg = float(np.percentile(lu, 25))
                flux_vals[j] = float(np.mean(np.maximum(0.0, lu - bg)))
            if need_lap:
                lap_scores[j] = float(np.mean(np.abs(cv2.Laplacian(lu, cv2.CV_32F, ksize=3))))

        keep_mask = np.ones(n_sel, dtype=bool)
        if need_bad:
            ref_pk = max(0.05, float(pks[0]))
            bad_ok = (pks >= max(0.03, ref_pk * 0.25)) & (clips <= 0.25)
            if int(np.sum(bad_ok)) >= 2:
                keep_mask &= bad_ok
        if need_flux:
            active_flux = flux_vals[keep_mask]
            med_flux = float(np.median(active_flux)) if active_flux.size else 0.0
            if med_flux > 1e-5:
                min_req = med_flux * (float(np.clip(min_cloud_flux_pct, 1.0, 98.0)) / 100.0)
                cloud_ok = keep_mask & (flux_vals >= min_req)
                if int(np.sum(cloud_ok)) >= 2:
                    keep_mask = cloud_ok
        kept_pos = np.nonzero(keep_mask)[0]
        if need_lap and len(kept_pos) >= 4:
            keep_n = max(2, min(len(kept_pos), int(np.ceil(len(kept_pos) * (float(keep_best_pct) / 100.0)))))
            top_local = np.argsort(-lap_scores[kept_pos])[:keep_n]
            kept_pos = kept_pos[top_local]
        old_first = selected_indices[0]
        selected_indices = [selected_indices[int(p)] for p in kept_pos]
        if selected_indices[0] != old_first:
            first_frame = frame_cache.get(selected_indices[0])
            if first_frame is None:
                first_frame = _get_preoriented(selected_indices[0])
            det0 = detect_target(first_frame, mode=mode, method=method, detect_threshold_u8=detect_threshold_u8)

    def _get_cached_frame(idx: int) -> np.ndarray:
        fr_c = frame_cache.pop(idx, None)
        return fr_c if fr_c is not None else _get_preoriented(idx)

    n = len(selected_indices)
    h, w, _ = first_frame.shape
    shifts = np.zeros((n, 2), dtype=np.float32)
    ref_peak = float(np.percentile(to_luminance(first_frame), 99.5))

    if det0.mode == StabilizeMode.SURFACE:
        out_w, out_h = w, h
        ref_luma = to_luminance(_get_preoriented(selected_indices[0]))
        stabilized = np.empty((n, out_h, out_w, 3), dtype=np.float32)
        stabilized[0] = _get_preoriented(selected_indices[0])
        for j in range(1, n):
            fr = _get_preoriented(selected_indices[j])
            dx, dy = compute_surface_shift(ref_luma, to_luminance(fr), anchor_box=anchor_box)
            shifts[j] = (dx, dy)
            mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            stabilized[j] = cv2.warpAffine(
                fr, mat, (out_w, out_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101
            )
            if progress_cb:
                progress_cb(j + 1, n)
    else:
        _, _, bw, bh = det0.bbox
        span = max(bw, bh)
        if crop_preset == CropPreset.CENTER_ONLY:
            out_w, out_h = w, h
        elif crop_preset in (
            CropPreset.BOX_256,
            CropPreset.BOX_320,
            CropPreset.BOX_384,
            CropPreset.BOX_512,
            CropPreset.BOX_640,
            CropPreset.BOX_768,
            CropPreset.BOX_1024,
        ):
            box_map = {
                CropPreset.BOX_256: 256,
                CropPreset.BOX_320: 320,
                CropPreset.BOX_384: 384,
                CropPreset.BOX_512: 512,
                CropPreset.BOX_640: 640,
                CropPreset.BOX_768: 768,
                CropPreset.BOX_1024: 1024,
            }
            req = box_map[crop_preset]
            out_w = min(w, req)
            out_h = min(h, req)
        else:
            pad_map = {
                CropPreset.AUTO_AOI_TIGHT: 1.35,
                CropPreset.AUTO_AOI: float(roi_padding),
                CropPreset.AUTO_AOI_WIDE: max(float(roi_padding), 2.40),
                CropPreset.AUTO_AOI_ULTRA: max(float(roi_padding), 3.20),
            }
            pad_mult = max(1.10, pad_map.get(crop_preset, float(roi_padding)))
            side = int(max(240, min(max(w, h), np.ceil((span * pad_mult) / 16.0) * 16)))
            out_w = min(w, side)
            out_h = min(h, side)
        target_cx, target_cy = out_w / 2.0, out_h / 2.0
        fast_thresh = (
            float(np.clip(int(detect_threshold_u8) / 255.0, 0.002, 0.98))
            if detect_threshold_u8 is not None
            else max(6.0 * det0.noise_sigma, ref_peak * 0.10, 0.015)
        )

        stabilized = np.empty((n, out_h, out_w, 3), dtype=np.float32)
        for j, src_idx in enumerate(selected_indices):
            fr = first_frame if j == 0 else _get_cached_frame(src_idx)
            if j == 0:
                cx, cy, bg_val = det0.center_x, det0.center_y, det0.bg_median
            elif det0.method_used == CenterMethod.COG:
                cog_xy = _fast_planet_cog(fr, det0.bg_median, fast_thresh)
                if cog_xy is not None:
                    cx, cy, bg_val = cog_xy[0], cog_xy[1], det0.bg_median
                else:
                    det = detect_target(
                        fr, mode=StabilizeMode.PLANET, method=det0.method_used, detect_threshold_u8=detect_threshold_u8
                    )
                    cx, cy, bg_val = det.center_x, det.center_y, det.bg_median
            else:
                det = detect_target(
                    fr, mode=StabilizeMode.PLANET, method=det0.method_used, detect_threshold_u8=detect_threshold_u8
                )
                cx, cy, bg_val = det.center_x, det.center_y, det.bg_median
            idx_dx = int(round(target_cx - cx))
            idx_dy = int(round(target_cy - cy))
            shifts[j] = (float(idx_dx), float(idx_dy))
            # Direct integer-pixel slice copy (lossless & 4-5x faster than cv2.warpAffine INTER_NEAREST)
            dst = np.full((out_h, out_w, 3), np.float32(bg_val), dtype=np.float32)
            sy0 = max(0, -idx_dy)
            sy1 = min(h, out_h - idx_dy)
            sx0 = max(0, -idx_dx)
            sx1 = min(w, out_w - idx_dx)
            if sy1 > sy0 and sx1 > sx0:
                dst[sy0 + idx_dy : sy1 + idx_dy, sx0 + idx_dx : sx1 + idx_dx] = fr[sy0:sy1, sx0:sx1]
            if equalize_brightness and ref_peak > 0.05:
                cur_pk = float(np.percentile(to_luminance(dst), 99.5))
                if cur_pk > 0.04:
                    gain = float(np.clip(ref_peak / cur_pk, 0.5, 2.0))
                    np.clip(dst * np.float32(gain), 0.0, 1.0, out=dst)
            stabilized[j] = dst
            if progress_cb:
                progress_cb(j + 1, n)

    if pre_median_filter or stretch_white_pct > 1.0 or abs(pre_gamma - 1.0) > 1e-2 or convert_to_mono:
        for j in range(n):
            fr = stabilized[j]
            if pre_median_filter:
                u16 = np.round(np.clip(fr, 0.0, 1.0) * 65535.0).astype(np.uint16)
                fr = cv2.medianBlur(u16, 3).astype(np.float32) / np.float32(65535.0)
            if stretch_white_pct > 1.0:
                pk = max(0.05, float(np.percentile(to_luminance(fr), 99.7)))
                tgt = float(np.clip(stretch_white_pct, 10.0, 100.0)) / 100.0
                fr = np.clip(fr * np.float32(tgt / pk), 0.0, 1.0)
            if abs(pre_gamma - 1.0) > 1e-2:
                g_inv = 1.0 / float(np.clip(pre_gamma, 0.25, 4.0))
                fr = np.power(np.clip(fr, 0.0, 1.0), np.float32(g_inv)).astype(np.float32)
            if convert_to_mono:
                ch_l = mono_channel.strip().lower()
                if ch_l == "red":
                    m_plane = fr[..., 0]
                elif ch_l == "green":
                    m_plane = fr[..., 1]
                elif ch_l == "blue":
                    m_plane = fr[..., 2]
                else:
                    m_plane = to_luminance(fr)
                fr = np.repeat(m_plane[..., None], 3, axis=2)
            stabilized[j] = np.clip(fr, 0.0, 1.0)

    meta = CaptureMetadata(
        name=f"{capture.metadata.name} [Stabilized]",
        format_label=capture.metadata.format_label,
        width=out_w,
        height=out_h,
        frame_count=n,
        bit_depth=capture.metadata.bit_depth,
        color_mode="MONO" if convert_to_mono else capture.metadata.color_mode,
        fps=capture.metadata.fps,
        object_name=capture.metadata.object_name,
        sensor=capture.metadata.sensor,
        telescope=capture.metadata.telescope,
        file_size_bytes=capture.metadata.file_size_bytes,
    )
    seq = MemorySequence(stabilized, meta)
    det_after = detect_target(seq.get_frame(0), mode=det0.mode, method=det0.method_used)
    return seq, det_after, shifts
