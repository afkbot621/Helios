"""AI Target Analyzer Box — automatic planetary, lunar & solar target identification.

Combines sky-subtracted RGB photometry, radial limb-darkening residuals,
inscribed-globe vs ring-ansae distance transform geometry, rotational-band
projection across 18 angles, crescent phase-defect analysis, and multi-scale
crater/umbra morphology to identify Jupiter, Saturn, Mars, Venus/Mercury,
Uranus/Neptune, Full Moon, Lunar Surface, or Solar Surface / Disk offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from helios.engine.detect import CenterMethod, DetectionResult, StabilizeMode, detect_target, to_luminance


@dataclass
class TargetIdentification:
    target_name: str
    confidence: float  # 0.0 - 1.0
    stabilize_mode: StabilizeMode
    recommended_center_method: CenterMethod
    recommended_ap_size: int
    recommended_noise_robust: int
    ring_aware: bool
    limb_deringing: bool
    max_rotation_seconds: Optional[float]
    features: Dict[str, float]
    notes: List[str]


def _estimate_border_rgb(frame_rgb: np.ndarray) -> np.ndarray:
    """Estimate per-channel sky background color from outer border pixels."""
    h, w = frame_rgb.shape[:2]
    bh = max(4, h // 14)
    bw = max(4, w // 14)
    border = np.concatenate(
        [
            frame_rgb[:bh, :, :].reshape(-1, 3),
            frame_rgb[-bh:, :, :].reshape(-1, 3),
            frame_rgb[:, :bw, :].reshape(-1, 3),
            frame_rgb[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(border, axis=0).astype(np.float32)


def _subtract_radial_limb(luma: np.ndarray, mask: np.ndarray, cx: float, cy: float) -> Tuple[np.ndarray, float]:
    """Fit & remove circularly-symmetric limb darkening I(r) = c0 + c1*r^2 + c2*r^4; return (residual, r2)."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 60:
        return np.zeros_like(luma), 0.0
    r2 = (xs.astype(np.float32) - cx) ** 2 + (ys.astype(np.float32) - cy) ** 2
    max_r2 = max(1.0, float(np.percentile(r2, 95.0)))
    rn = np.clip(r2 / max_r2, 0.0, 1.5)
    vals = luma[ys, xs].astype(np.float32)

    design = np.column_stack([np.ones_like(rn), rn, rn * rn])
    coeffs, *_ = np.linalg.lstsq(design, vals, rcond=None)
    pred = design @ coeffs
    ss_res = float(np.sum((vals - pred) ** 2))
    ss_tot = float(np.sum((vals - float(np.mean(vals))) ** 2)) + 1e-7
    r_squared = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))

    h, w = luma.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rn_full = np.clip(((xx - cx) ** 2 + (yy - cy) ** 2) / max_r2, 0.0, 1.5)
    model_img = coeffs[0] + coeffs[1] * rn_full + coeffs[2] * (rn_full * rn_full)
    resid = np.where(mask, luma - model_img, 0.0).astype(np.float32)
    return resid, r_squared


def _banding_anisotropy(
    resid_luma: np.ndarray, mask: np.ndarray, cx: float, cy: float
) -> Tuple[float, float, int]:
    """Search 0°–170° for strongest multi-belt 1D cloud banding vs orthogonal structure.

    Returns (best_anisotropy_ratio, best_angle_deg, zero_crossings_count).
    """
    h, w = resid_luma.shape
    # Erode 12% of minor span so limb rings never pollute interior band variance
    ys0, xs0 = np.nonzero(mask)
    if len(ys0) < 100:
        return 1.0, 0.0, 0
    span = min(int(ys0.max() - ys0.min() + 1), int(xs0.max() - xs0.min() + 1))
    er_k = max(3, min(15, int(span * 0.14) | 1))
    inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_k, er_k))) > 0
    if int(np.sum(inner)) < 64:
        inner = mask

    best_ratio = 1.0
    best_angle = 0.0
    best_cross = 0
    for ang in range(0, 180, 10):
        rot = cv2.getRotationMatrix2D((cx, cy), float(ang), 1.0)
        rot_img = cv2.warpAffine(resid_luma, rot, (w, h), flags=cv2.INTER_LINEAR)
        rot_mask = cv2.warpAffine(inner.astype(np.float32), rot, (w, h), flags=cv2.INTER_NEAREST) > 0.5
        rys, rxs = np.nonzero(rot_mask)
        if len(rys) < 60:
            continue
        y0, y1 = int(rys.min()), int(rys.max())
        x0, x1 = int(rxs.min()), int(rxs.max())
        sub = rot_img[y0 : y1 + 1, x0 : x1 + 1]
        sub_m = rot_mask[y0 : y1 + 1, x0 : x1 + 1]
        if sub.shape[0] < 16 or sub.shape[1] < 16:
            continue

        row_counts = np.sum(sub_m, axis=1)
        col_counts = np.sum(sub_m, axis=0)
        valid_r = row_counts >= max(4, sub.shape[1] // 4)
        valid_c = col_counts >= max(4, sub.shape[0] // 4)
        if int(np.sum(valid_r)) < 8 or int(np.sum(valid_c)) < 8:
            continue

        row_prof = (np.sum(sub * sub_m, axis=1)[valid_r] / row_counts[valid_r]).astype(np.float32)
        col_prof = (np.sum(sub * sub_m, axis=0)[valid_c] / col_counts[valid_c]).astype(np.float32)
        row_prof = row_prof - float(np.mean(row_prof))
        col_prof = col_prof - float(np.mean(col_prof))

        row_energy = float(np.var(row_prof))
        col_energy = float(np.var(col_prof)) + 1e-7
        ratio = row_energy / col_energy
        if ratio > best_ratio:
            best_ratio = ratio
            best_angle = float(ang)
            sig = np.sign(row_prof)
            best_cross = int(np.sum(np.abs(np.diff(sig)) > 0))
    return best_ratio, best_angle, best_cross


def _interior_crater_texture(luma: np.ndarray, mask: np.ndarray) -> float:
    """Measure isotropic 2D fine crater/roughness variance inside eroded core."""
    k = max(5, min(11, (min(luma.shape) // 32) | 1))
    eroded = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if int(np.sum(eroded)) < 100:
        return 0.0
    lap = cv2.Laplacian(luma.astype(np.float32), cv2.CV_32F, ksize=3)
    return float(np.std(lap[eroded]))


def _ring_geometry_and_ansa_score(
    luma_clean: np.ndarray, det: DetectionResult
) -> Tuple[float, float, float, float, float]:
    """Build low-threshold outer envelope so dimmer rings are retained; compute Saturn ring metrics.

    Returns (ring_ansa_score, protrusion_ratio, symmetric_protrusion, envelope_aspect, centrosym_iou).
    """
    h, w = luma_clean.shape
    peak = float(np.percentile(luma_clean, 99.5))
    low_thresh = max(3.5 * det.noise_sigma, peak * 0.032, 0.008)
    env_bin = (luma_clean > low_thresh).astype(np.uint8)
    env_bin = cv2.morphologyEx(env_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(env_bin, connectivity=8)
    best_lbl = 0
    best_flux = -1.0
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) < 30:
            continue
        m = labels == lbl
        if not np.any(m & det.mask):
            continue
        fl = float(np.sum(luma_clean[m]))
        if fl > best_flux:
            best_flux = fl
            best_lbl = lbl

    env_mask = (labels == best_lbl) if best_lbl > 0 else det.mask
    if not np.any(env_mask):
        return 0.0, 1.0, 1.0, 1.0, 1.0

    ys0, xs0 = np.nonzero(env_mask)
    ecrop = env_mask[int(ys0.min()) : int(ys0.max()) + 1, int(xs0.min()) : int(xs0.max()) + 1]
    centrosym_iou = float(np.sum(ecrop & ecrop[::-1, ::-1])) / max(1.0, float(np.sum(ecrop | ecrop[::-1, ::-1])))

    # Distance transform gives inscribed circular planet globe radius even when rings protrude far out
    dist = cv2.distanceTransform(env_mask.astype(np.uint8), cv2.DIST_L2, 5)
    _, max_dist, _, max_loc = cv2.minMaxLoc(dist)
    r_globe = max(3.0, float(max_dist))
    gx, gy = float(max_loc[0]), float(max_loc[1])

    ys, xs = np.nonzero(env_mask)
    dists_from_globe = np.hypot(xs.astype(np.float32) - gx, ys.astype(np.float32) - gy)
    r_max = float(np.percentile(dists_from_globe, 98.5))
    protrusion = r_max / r_globe

    # Fit ellipse on full ring envelope & check opposite-side tip symmetry along major axis
    env_aspect = 1.0
    major_angle = 0.0
    contours, _ = cv2.findContours(env_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        if len(main_cnt) >= 6:
            _, (ew, eh), eang = cv2.fitEllipse(main_cnt)
            if ew < eh:
                env_aspect = eh / max(1.0, ew)
                major_angle = eang - 90.0
            else:
                env_aspect = ew / max(1.0, eh)
                major_angle = eang

    rad = np.deg2rad(major_angle)
    dx = (xs.astype(np.float32) - gx) * np.cos(rad) + (ys.astype(np.float32) - gy) * np.sin(rad)
    pos_ext = float(np.percentile(dx[dx > 0], 97.0)) if np.any(dx > 0) else 0.0
    neg_ext = float(np.percentile(-dx[dx < 0], 97.0)) if np.any(dx < 0) else 0.0
    sym_protrusion = min(pos_ext, neg_ext) / r_globe

    # Also measure center-globe / ring-gap / outer-ansa contrast along major axis
    rot = cv2.getRotationMatrix2D((gx, gy), major_angle, 1.0)
    rot_img = cv2.warpAffine(luma_clean, rot, (w, h), flags=cv2.INTER_LINEAR)
    rot_mask = cv2.warpAffine(env_mask.astype(np.float32), rot, (w, h), flags=cv2.INTER_NEAREST) > 0.5
    rys, rxs = np.nonzero(rot_mask)
    dip_contrast = 0.0
    if len(rxs) >= 60:
        y0, y1 = int(rys.min()), int(rys.max())
        x0, x1 = int(rxs.min()), int(rxs.max())
        if x1 - x0 >= 30 and y1 - y0 >= 12:
            sub_m = rot_mask[y0 : y1 + 1, x0 : x1 + 1]
            half_h = max(1, sub_m.shape[0] // 2)
            half_w = max(1, sub_m.shape[1] // 2)
            vert_sym = min(np.sum(sub_m[:half_h, :]), np.sum(sub_m[-half_h:, :])) / max(
                1.0, max(np.sum(sub_m[:half_h, :]), np.sum(sub_m[-half_h:, :]))
            )
            horiz_sym = min(np.sum(sub_m[:, :half_w]), np.sum(sub_m[:, -half_w:])) / max(
                1.0, max(np.sum(sub_m[:, :half_w]), np.sum(sub_m[:, -half_w:]))
            )
            if vert_sym >= 0.70 and horiz_sym >= 0.65:
                y_mid = (y0 + y1) // 2
                strip = np.mean(rot_img[max(0, y_mid - 2) : min(h, y_mid + 3), x0 : x1 + 1], axis=0)
                n = len(strip)
                center_peak = float(np.max(strip[int(n * 0.35) : int(n * 0.65)]))
                left_dip = float(np.min(strip[int(n * 0.14) : int(n * 0.36)]))
                right_dip = float(np.min(strip[int(n * 0.64) : int(n * 0.86)]))
                left_wing = float(np.max(strip[: int(n * 0.25)]))
                right_wing = float(np.max(strip[int(n * 0.75) :]))
                if center_peak > 1e-5:
                    dip_contrast = float(
                        np.clip(((left_wing - left_dip) + (right_wing - right_dip)) / (2.0 * center_peak), 0.0, 1.5)
                    )
    return dip_contrast, protrusion, sym_protrusion, env_aspect, centrosym_iou


def identify_target(frame_rgb: np.ndarray, detection: Optional[DetectionResult] = None) -> TargetIdentification:
    """Classify the astronomical target and generate optimal pipeline recommendations."""
    det = detection if detection is not None else detect_target(frame_rgb)
    luma = to_luminance(frame_rgb)

    if det.mode == StabilizeMode.SURFACE:
        mean_r = float(np.mean(frame_rgb[..., 0]))
        mean_g = float(np.mean(frame_rgb[..., 1]))
        mean_b = float(np.mean(frame_rgb[..., 2]))
        chroma = abs(mean_r - mean_b) / (mean_g + 1e-5)
        crater_tex = float(np.std(cv2.Laplacian(luma, cv2.CV_32F, ksize=3)))
        # Solar H-alpha / continuum has strong amber/red chromaticity or low-crater photosphere
        is_solar = (chroma > 0.22 and mean_r > mean_b) or (chroma > 0.18 and crater_tex < 0.04)
        name = "Solar Surface" if is_solar else "Lunar Surface"
        conf = 0.94 if not is_solar else 0.89
        return TargetIdentification(
            target_name=name,
            confidence=conf,
            stabilize_mode=StabilizeMode.SURFACE,
            recommended_center_method=CenterMethod.SURFACE_FFT,
            recommended_ap_size=32,
            recommended_noise_robust=4,
            ring_aware=False,
            limb_deringing=False,
            max_rotation_seconds=None,
            features={"fill_ratio": det.fill_ratio, "chroma": round(chroma, 3), "crater_tex": round(crater_tex, 4)},
            notes=[
                f"{name} detected (chroma={chroma:.2f}, texture={crater_tex:.3f}).",
                "Using FFT anchor tracking and dense 32px local alignment mesh.",
            ],
        )

    mask = det.mask
    if not np.any(mask):
        return TargetIdentification(
            target_name="Unknown Target",
            confidence=0.0,
            stabilize_mode=StabilizeMode.PLANET,
            recommended_center_method=CenterMethod.COG,
            recommended_ap_size=48,
            recommended_noise_robust=4,
            ring_aware=False,
            limb_deringing=False,
            max_rotation_seconds=None,
            features={},
            notes=["No bright planetary object detected above sky noise floor."],
        )

    # Sky-subtracted photometry removes backyard light pollution & sensor offset bias
    bg_rgb = _estimate_border_rgb(frame_rgb)
    rgb_clean = np.maximum(0.0, frame_rgb.astype(np.float32) - bg_rgb[None, None, :])
    luma_clean = np.maximum(0.0, luma - det.bg_median)

    masked_luma = luma_clean[mask]
    bright_gate = mask & (luma_clean >= np.percentile(masked_luma, 35.0))
    r_mean = float(np.mean(rgb_clean[..., 0][bright_gate])) + 1e-5
    g_mean = float(np.mean(rgb_clean[..., 1][bright_gate])) + 1e-5
    b_mean = float(np.mean(rgb_clean[..., 2][bright_gate])) + 1e-5

    rb_ratio = r_mean / b_mean
    rg_ratio = r_mean / g_mean
    cyan_ratio = (g_mean + b_mean) / (2.0 * r_mean)
    color_spread = (max(r_mean, g_mean, b_mean) - min(r_mean, g_mean, b_mean)) / max(r_mean, g_mean, b_mean)
    is_mono = color_spread < 0.08
    # Unbalanced raw OSC green bias check (G substantially exceeds R and B)
    raw_green_cast = g_mean > max(r_mean, b_mean) * 1.15

    # Geometry features on core & low-threshold envelope
    aspect = 1.0
    area_circle_ratio = 1.0
    major = float(max(det.bbox[2], det.bbox[3]))
    if det.ellipse is not None:
        (ecx, ecy), (ew, eh), _ = det.ellipse
        major_ax, minor_ax = (eh, ew) if ew < eh else (ew, eh)
        aspect = major_ax / max(1.0, minor_ax)
        major = major_ax
        area_circle_ratio = float(np.sum(mask)) / max(1.0, np.pi * (major_ax * 0.5) ** 2)
    else:
        ecx, ecy = det.center_x, det.center_y

    resid_luma, limb_r2 = _subtract_radial_limb(luma_clean, mask, ecx, ecy)
    banding, band_angle, band_crossings = _banding_anisotropy(resid_luma, mask, ecx, ecy)
    ring_score, protrusion, sym_protrusion, env_aspect, centrosym_iou = _ring_geometry_and_ansa_score(luma_clean, det)
    crater_tex = _interior_crater_texture(luma_clean, mask)

    # Photometric dynamic range (e.g. Mars polar cap / albedo dark markings vs uniform featureless disk)
    p95_disk = float(np.percentile(masked_luma, 95.0))
    p25_disk = float(np.percentile(masked_luma, 25.0))
    albedo_span = (p95_disk - p25_disk) / max(1e-5, p95_disk)

    scores: Dict[str, float] = {
        "Saturn": 0.0,
        "Jupiter": 0.0,
        "Mars": 0.0,
        "Venus / Mercury": 0.0,
        "Uranus / Neptune": 0.0,
        "Full Moon": 0.0,
        "Solar Disk": 0.0,
    }

    # 1. Saturn: 180°-centrosymmetric body (or high convexity) with symmetric protruding rings or high aspect
    # Crucial for 2024-2026 nearly edge-on rings where 4 ring necks drop convexity to 0.72-0.84.
    is_symmetric_body = (centrosym_iou >= 0.76) or (det.convexity >= 0.88)
    eff_aspect = max(aspect, env_aspect)
    if is_symmetric_body:
        if sym_protrusion > 1.32:
            scores["Saturn"] += 2.8 + min(3.0, (sym_protrusion - 1.32) * 3.8)
        if eff_aspect > 1.28:
            scores["Saturn"] += 2.0 + min(2.6, (eff_aspect - 1.28) * 3.2)
        scores["Saturn"] += min(2.8, ring_score * 3.6)
        if not is_mono and 0.95 <= rb_ratio <= 1.95 and (sym_protrusion > 1.32 or eff_aspect > 1.28):
            scores["Saturn"] += 0.5

    # 2. Venus / Mercury: genuinely asymmetric crescent or partial phase (never symmetric Saturn with rings!)
    if centrosym_iou < 0.76:
        if (area_circle_ratio < 0.76 and det.convexity < 0.92) or (
            area_circle_ratio < 0.68 and aspect > 1.32 and det.convexity < 0.90
        ):
            scores["Venus / Mercury"] += 3.8 + max(0.0, (0.78 - area_circle_ratio) * 4.5)
        if det.convexity < 0.90:
            scores["Venus / Mercury"] += 2.4
        if area_circle_ratio < 0.82 and crater_tex < 0.040:
            scores["Venus / Mercury"] += 1.4
    elif det.convexity < 0.82 and eff_aspect < 1.25 and sym_protrusion < 1.25:
        scores["Venus / Mercury"] += 2.2

    # 3. Mars: strong ochre/red chromaticity (R > G > B) OR compact textured disk with low periodic banding
    if not is_mono and not raw_green_cast:
        if rb_ratio > 1.48 and rg_ratio > 1.15 and aspect < 1.35 and sym_protrusion < 1.38:
            scores["Mars"] += 2.8 + min(3.4, (rb_ratio - 1.48) * 2.4)
        if 0.70 <= area_circle_ratio <= 1.05 and rb_ratio > 1.45 and band_crossings <= 3:
            scores["Mars"] += 1.0
    elif aspect < 1.20 and area_circle_ratio >= 0.75 and banding < 1.8 and crater_tex < 0.045 and sym_protrusion < 1.30:
        scores["Mars"] += 1.4

    # 4. Jupiter: radial-detrended equatorial belts (high anisotropy & multiple belts) + cream/tan palette
    jup_color_ok = is_mono or raw_green_cast or (0.85 <= rb_ratio <= 1.85)
    if 0.95 <= aspect <= 1.28 and area_circle_ratio >= 0.72 and det.convexity >= 0.88 and sym_protrusion < 1.42 and jup_color_ok:
        if banding > 3.2:
            scores["Jupiter"] += 2.8 + min(2.8, (banding - 3.2) * 0.45)
        elif banding > 1.6:
            scores["Jupiter"] += 1.4 + min(1.5, (banding - 1.6) * 0.6)
        if band_crossings >= 4 and banding > 2.0:
            scores["Jupiter"] += 1.0

    # 5. Uranus / Neptune: small cool cyan-blue smooth disk (skip if raw Bayer green tint only)
    if not is_mono and not raw_green_cast and cyan_ratio > 1.15 and aspect < 1.20 and area_circle_ratio >= 0.74:
        scores["Uranus / Neptune"] += 2.8 + min(1.8, (cyan_ratio - 1.15) * 3.0)
    elif major < 45 and crater_tex < 0.025 and banding < 1.4 and area_circle_ratio >= 0.75 and cyan_ratio > 1.05:
        scores["Uranus / Neptune"] += 1.6

    # 6. Full / Gibbous Moon: low chroma + strong 2D crater texture across whole interior
    if color_spread < 0.22 and banding < 2.2 and crater_tex > 0.040 and major > 65 and ring_score < 0.22 and sym_protrusion < 1.30:
        scores["Full Moon"] += 2.8 + min(2.6, (crater_tex - 0.040) * 45.0)

    # 7. Whole-Disk Sun (H-alpha / Ca-K / White Light): large smooth round disk with strong radial limb darkening
    if (
        major > 80
        and aspect < 1.12
        and area_circle_ratio >= 0.85
        and limb_r2 > 0.78
        and crater_tex < 0.030
        and banding < 1.7
        and sym_protrusion < 1.25
        and (rb_ratio > 1.65 or is_mono)
        and albedo_span < 0.55
    ):
        scores["Solar Disk"] += 2.4 + (limb_r2 - 0.78) * 6.0

    best_name = max(scores, key=lambda k: scores[k])
    vals = np.array(list(scores.values()), dtype=np.float64)
    exp_vals = np.exp(vals - np.max(vals))
    probs = exp_vals / np.sum(exp_vals)
    best_idx = list(scores.keys()).index(best_name)
    conf = float(np.clip(probs[best_idx], 0.45, 0.99))

    features = {
        "aspect_ratio": round(aspect, 3),
        "env_aspect": round(env_aspect, 3),
        "ring_protrusion": round(sym_protrusion, 3),
        "sym_180": round(centrosym_iou, 3),
        "area_circle_ratio": round(area_circle_ratio, 3),
        "convexity": round(det.convexity, 3),
        "rb_ratio": round(rb_ratio, 3),
        "banding_anisotropy": round(banding, 3),
        "band_angle": round(band_angle, 1),
        "ring_ansa_score": round(ring_score, 3),
        "crater_tex": round(crater_tex, 4),
        "major_px": round(major, 1),
    }

    if best_name == "Saturn":
        return TargetIdentification(
            target_name="Saturn",
            confidence=conf,
            stabilize_mode=StabilizeMode.PLANET,
            recommended_center_method=CenterMethod.COG,
            recommended_ap_size=max(32, min(64, int(major * 0.20) // 8 * 8)),
            recommended_noise_robust=5,
            ring_aware=True,
            limb_deringing=False,
            max_rotation_seconds=240.0,
            features=features,
            notes=[
                f"Detected ring profile (protrusion {sym_protrusion:.2f}×, aspect {max(aspect, env_aspect):.2f}, dip {ring_score:.2f}).",
                "Enabled Ring-Aware AP mask & Noise Robust=5 for dimmer ring/Cassini contrast.",
            ],
        )

    if best_name == "Jupiter":
        return TargetIdentification(
            target_name="Jupiter",
            confidence=conf,
            stabilize_mode=StabilizeMode.PLANET,
            recommended_center_method=CenterMethod.COG,
            recommended_ap_size=max(32, min(64, int(major * 0.22) // 8 * 8)),
            recommended_noise_robust=4,
            ring_aware=False,
            limb_deringing=False,
            max_rotation_seconds=90.0,
            features=features,
            notes=[
                f"Detected equatorial cloud belts ({banding:.2f}× anisotropy, {band_crossings} transitions at {band_angle:.0f}°).",
                "Fast ~9h55m rotation: keep single stack ≤90s to avoid motion blur.",
            ],
        )

    if best_name == "Mars":
        return TargetIdentification(
            target_name="Mars",
            confidence=conf,
            stabilize_mode=StabilizeMode.PLANET,
            recommended_center_method=CenterMethod.COG,
            recommended_ap_size=max(24, min(48, int(major * 0.24) // 8 * 8)),
            recommended_noise_robust=4,
            ring_aware=False,
            limb_deringing=True,
            max_rotation_seconds=180.0,
            features=features,
            notes=[
                f"Detected ochre/rust spectral signature (R/B={rb_ratio:.2f}).",
                "Limb deringing recommended during sharpening to avoid bright edge halos.",
            ],
        )

    if best_name == "Venus / Mercury":
        return TargetIdentification(
            target_name="Venus / Mercury",
            confidence=conf,
            stabilize_mode=StabilizeMode.PLANET,
            recommended_center_method=CenterMethod.CRESCENT_RANSAC,
            recommended_ap_size=max(24, min(48, int(major * 0.25) // 8 * 8)),
            recommended_noise_robust=5,
            ring_aware=False,
            limb_deringing=True,
            max_rotation_seconds=None,
            features=features,
            notes=[
                f"Crescent / partial phase detected (area/circle={area_circle_ratio:.2f}).",
                "Switched centering to RANSAC Limb Circle Fit so COG doesn't drift off disk center.",
            ],
        )

    if best_name in ("Full Moon", "Solar Disk"):
        label = "Solar Surface" if best_name == "Solar Disk" else "Lunar Surface"
        return TargetIdentification(
            target_name=label,
            confidence=conf,
            stabilize_mode=StabilizeMode.PLANET,
            recommended_center_method=CenterMethod.COG,
            recommended_ap_size=max(24, min(48, int(major * 0.16) // 8 * 8)),
            recommended_noise_robust=4,
            ring_aware=False,
            limb_deringing=True,
            max_rotation_seconds=None,
            features=features,
            notes=[
                f"Whole-disk {label.lower()} capture detected (limb R²={limb_r2:.2f}, texture={crater_tex:.3f}).",
                "Using dense local AP grid with limb deringing.",
            ],
        )

    return TargetIdentification(
        target_name="Uranus / Neptune",
        confidence=conf,
        stabilize_mode=StabilizeMode.PLANET,
        recommended_center_method=CenterMethod.COG,
        recommended_ap_size=24,
        recommended_noise_robust=6,
        ring_aware=False,
        limb_deringing=False,
        max_rotation_seconds=300.0,
        features=features,
        notes=[
            f"Small cyan-tinted planetary disk (C/R={cyan_ratio:.2f}).",
            "Higher Noise Robust=6 recommended due to low surface brightness.",
        ],
    )
