"""Frame & patch sharpness metrics with Noise-Robust pre-filtering.

Implements:
- Nayar Modified Laplacian (LAPM)
- Thresholded Tenengrad (Sobel gradient energy)
- Brenner Gradient
- 2D Hann-windowed FFT High-Frequency Power Ratio
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
import os
from typing import Callable, Optional

import cv2
import numpy as np

from helios.engine.detect import estimate_background_mad, to_luminance
from helios.io.media import CaptureSequence


class QualityMetric(str, Enum):
    MODIFIED_LAPLACIAN = "Modified Laplacian"
    TENENGRAD = "Tenengrad (Sobel)"
    BRENNER = "Brenner Gradient"
    FFT_POWER = "FFT High-Freq Ratio"


@dataclass
class QualityReport:
    raw_scores: np.ndarray        # Chronological quality [0..1 normalized]
    absolute_scores: np.ndarray   # Unnormalized raw estimator scores
    flux_scores: np.ndarray       # Integrated normalized brightness (cloud check)
    sorted_indices: np.ndarray    # Frame indices sorted best -> worst
    sorted_scores: np.ndarray     # Sorted normalized scores


def compute_quality_energy_map(
    luma: np.ndarray,
    metric: QualityMetric = QualityMetric.MODIFIED_LAPLACIAN,
    noise_robust: int = 4,
) -> Optional[np.ndarray]:
    """Precompute a spatial sharpness energy map for O(1) integral AP box scoring."""
    if metric == QualityMetric.FFT_POWER:
        return None
    img = luma.astype(np.float32, copy=False)
    nr = int(np.clip(noise_robust, 1, 8))
    if nr >= 2:
        sigma = 0.45 * (nr - 1)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    h, w = img.shape
    energy = np.zeros((h, w), dtype=np.float32)
    if metric == QualityMetric.MODIFIED_LAPLACIAN:
        s = 1 if nr <= 4 else 2
        if h > 2 * s + 2 and w > 2 * s + 2:
            center = img[s:-s, s:-s]
            lx = np.abs(2.0 * center - img[s:-s, : -2 * s] - img[s:-s, 2 * s :])
            ly = np.abs(2.0 * center - img[: -2 * s, s:-s] - img[2 * s :, s:-s])
            energy[s:-s, s:-s] = (lx + ly) ** 2
    elif metric == QualityMetric.TENENGRAD:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        energy = gx * gx + gy * gy
    elif metric == QualityMetric.BRENNER:
        if w > 4:
            energy[:, 2:] = (img[:, 2:] - img[:, :-2]) ** 2
    return energy


def score_energy_integral_box(
    integral_map: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    metric: QualityMetric,
    noise_robust: int,
) -> float:
    """Evaluate exact interior patch mean energy in O(1) from cv2.integral(energy_map)."""
    if metric == QualityMetric.MODIFIED_LAPLACIAN:
        s = 1 if int(np.clip(noise_robust, 1, 8)) <= 4 else 2
        iy0, iy1 = y0 + s, y1 - s
        ix0, ix1 = x0 + s, x1 - s
    elif metric == QualityMetric.BRENNER:
        iy0, iy1 = y0, y1
        ix0, ix1 = x0 + 2, x1
    else:
        iy0, iy1 = y0, y1
        ix0, ix1 = x0, x1
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0
    total = float(
        integral_map[iy1, ix1]
        - integral_map[iy0, ix1]
        - integral_map[iy1, ix0]
        + integral_map[iy0, ix0]
    )
    return total / float((iy1 - iy0) * (ix1 - ix0))


def score_patch_quality(
    luma: np.ndarray,
    metric: QualityMetric = QualityMetric.MODIFIED_LAPLACIAN,
    noise_robust: int = 4,
    active_mask: Optional[np.ndarray] = None,
) -> float:
    """Compute a noise-robust sharpness score on a 2D float32 luminance image/patch."""
    img = luma.astype(np.float32, copy=False)
    # Noise Robust pre-smoothing (1 = almost raw, 8 = strong noise suppression)
    nr = int(np.clip(noise_robust, 1, 8))
    if nr >= 2:
        sigma = 0.45 * (nr - 1)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if metric == QualityMetric.MODIFIED_LAPLACIAN:
        # Nayar Modified Laplacian energy: (|I_xx| + |I_yy|)^2 suppresses linear noise floor
        s = 1 if nr <= 4 else 2
        if img.shape[0] <= 2 * s + 2 or img.shape[1] <= 2 * s + 2:
            return 0.0
        center = img[s:-s, s:-s]
        lx = np.abs(2.0 * center - img[s:-s, : -2 * s] - img[s:-s, 2 * s :])
        ly = np.abs(2.0 * center - img[: -2 * s, s:-s] - img[2 * s :, s:-s])
        lapm_e = (lx + ly) ** 2
        if active_mask is not None:
            sub_m = active_mask[s:-s, s:-s]
            if np.any(sub_m):
                return float(np.mean(lapm_e[sub_m]))
        return float(np.mean(lapm_e))

    if metric == QualityMetric.TENENGRAD:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        g2 = gx * gx + gy * gy
        if active_mask is not None and np.any(active_mask):
            vals = g2[active_mask]
        else:
            vals = g2.ravel()
        # Suppress low-level background floor (bottom 25% of gradients)
        floor = float(np.percentile(vals, 25.0))
        above = vals[vals > floor]
        return float(np.mean(above)) if above.size else 0.0

    if metric == QualityMetric.BRENNER:
        if img.shape[1] <= 4:
            return 0.0
        diff = (img[:, 2:] - img[:, :-2]) ** 2
        if active_mask is not None:
            sub_m = active_mask[:, 2:]
            if np.any(sub_m):
                return float(np.mean(diff[sub_m]))
        return float(np.mean(diff))

    # QualityMetric.FFT_POWER: ratio of mid-high spatial frequency power to low frequency
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    centered = (img - float(np.mean(img))) * win
    f = np.fft.rfft2(centered)
    power = (f.real * f.real + f.imag * f.imag)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    freq = np.hypot(fx, fy)
    hf_mask = (freq >= 0.06) & (freq <= 0.36)
    lf_mask = (freq > 0.0) & (freq < 0.06)
    hf = float(np.sum(power[hf_mask]))
    lf = float(np.sum(power[lf_mask])) + 1e-8
    return hf / lf


def analyze_sequence_quality(
    sequence: CaptureSequence,
    metric: QualityMetric = QualityMetric.MODIFIED_LAPLACIAN,
    noise_robust: int = 4,
    active_mask: Optional[np.ndarray] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    normalize_brightness: bool = False,
) -> QualityReport:
    """Score every frame in a CaptureSequence in parallel and return sorted rankings."""
    n = len(sequence)
    abs_scores = np.zeros(n, dtype=np.float32)
    flux_scores = np.zeros(n, dtype=np.float32)

    def _score_one(item: tuple[int, np.ndarray]) -> tuple[int, float, float]:
        idx, luma = item
        if active_mask is not None and np.any(active_mask):
            flx = float(np.mean(luma[active_mask]))
            score_luma = luma
        else:
            flx = float(np.mean(luma))
            score_luma = luma
            while max(score_luma.shape[:2]) > 960:
                score_luma = cv2.pyrDown(score_luma)
        if normalize_brightness and flx > 1e-4:
            # Brightness-normalized contrast prevents passing clouds from falsely skewing sharpness rank
            score_luma = np.clip(score_luma * (0.25 / flx), 0.0, 4.0).astype(np.float32)
        sc = score_patch_quality(
            score_luma, metric=metric, noise_robust=noise_robust, active_mask=active_mask
        )
        return idx, sc, flx

    # Read frames sequentially (prevents random H.264/MP4 GOP seeks), score in bounded parallel batches
    n_workers = max(1, min(6, os.cpu_count() or 2))
    batch_sz = max(16, n_workers * 8)
    done = 0
    if n_workers >= 2 and n >= 24:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for start in range(0, n, batch_sz):
                end = min(n, start + batch_sz)
                batch = [(i, to_luminance(sequence.get_frame(i))) for i in range(start, end)]
                for idx, sc, flx in pool.map(_score_one, batch):
                    abs_scores[idx] = sc
                    flux_scores[idx] = flx
                done = end
                if progress_cb:
                    progress_cb(done, n)
    else:
        for i in range(n):
            idx, sc, flx = _score_one((i, to_luminance(sequence.get_frame(i))))
            abs_scores[idx] = sc
            flux_scores[idx] = flx
            if progress_cb:
                progress_cb(i + 1, n)

    s_min = float(np.min(abs_scores))
    s_max = float(np.max(abs_scores))
    if s_max - s_min > 1e-9:
        norm = (abs_scores - s_min) / (s_max - s_min)
    else:
        norm = np.ones_like(abs_scores)

    sorted_idx = np.argsort(-abs_scores)
    sorted_scores = norm[sorted_idx]
    return QualityReport(
        raw_scores=norm,
        absolute_scores=abs_scores,
        flux_scores=flux_scores,
        sorted_indices=sorted_idx,
        sorted_scores=sorted_scores,
    )


def estimate_fwhm_and_snr(image_rgb: np.ndarray) -> tuple[float, float]:
    """Estimate seeing-limited PSF FWHM (pixels) from step edges and SNR (dB) from sky MAD."""
    luma = to_luminance(image_rgb)
    bg, sigma = estimate_background_mad(luma)
    peak = max(1e-4, float(np.percentile(luma, 99.5)) - bg)
    snr_db = float(np.clip(20.0 * np.log10(peak / max(1e-5, sigma)), 0.0, 72.0))

    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gmag = np.hypot(gx, gy)
    ker = np.ones((7, 7), np.uint8)
    local_step = cv2.dilate(luma, ker) - cv2.erode(luma, ker)
    valid = (gmag > float(np.percentile(gmag, 90.0))) & (local_step > max(0.03, 4.0 * sigma))
    if np.sum(valid) >= 12:
        # Step-edge ESF width: FWHM = 2.3548 / sqrt(2*pi) * (delta_I / |grad|) ~= 0.9394 * (delta_I / |grad|)
        ratio = np.median(local_step[valid] / np.maximum(1e-4, gmag[valid]))
        fwhm = float(np.clip(0.9394 * ratio, 1.3, 12.0))
    else:
        fwhm = 3.2
    return fwhm, snr_db
