"""Mono Filter-Channel Pipeline (L + R + G + B + IR + CH4) combining & subpixel alignment."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from helios.engine.detect import to_luminance
from helios.engine.postprocess import _reapply_luma_preserve_chroma


def _align_plane_ncc(ref_luma: np.ndarray, plane: np.ndarray, max_shift: float = 18.0) -> Tuple[float, float]:
    """Find sub-pixel (dx, dy) shift moving `plane` onto `ref_luma` via Sobel+intensity NCC."""
    def _feat(a: np.ndarray) -> np.ndarray:
        s = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigmaX=1.0, borderType=cv2.BORDER_REFLECT_101)
        sc = float(np.percentile(s, 99.0)) + 1e-5
        sn = np.clip(s / np.float32(sc), 0.0, 1.5)
        gx = cv2.Sobel(sn, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sn, cv2.CV_32F, 0, 1, ksize=3)
        em = np.hypot(gx, gy)
        em_sc = float(np.percentile(em, 99.0)) + 1e-5
        return (np.float32(0.50) * sn + np.float32(0.50) * (em / np.float32(em_sc))).astype(np.float32)

    rf, pf = _feat(ref_luma), _feat(plane)
    h, w = rf.shape
    margin = min(20, max(6, min(h, w) // 5))
    if h <= margin * 2 + 12 or w <= margin * 2 + 12:
        return (0.0, 0.0)
    tpl = pf[margin : h - margin, margin : w - margin]
    res = cv2.matchTemplate(rf, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_v, _, (rx, ry) = cv2.minMaxLoc(res)
    if not np.isfinite(max_v):
        return (0.0, 0.0)

    dx_f, dy_f = 0.0, 0.0
    if 0 < rx < res.shape[1] - 1:
        lv, cv_v, rv = float(res[ry, rx - 1]), float(res[ry, rx]), float(res[ry, rx + 1])
        den = lv - 2.0 * cv_v + rv
        if abs(den) > 1e-7:
            dx_f = float(np.clip(0.5 * (lv - rv) / den, -0.5, 0.5))
    if 0 < ry < res.shape[0] - 1:
        uv, cv_v, dv = float(res[ry - 1, rx]), float(res[ry, rx]), float(res[ry + 1, rx])
        den = uv - 2.0 * cv_v + dv
        if abs(den) > 1e-7:
            dy_f = float(np.clip(0.5 * (uv - dv) / den, -0.5, 0.5))

    dx = float(np.clip((rx - margin) + dx_f, -max_shift, max_shift))
    dy = float(np.clip((ry - margin) + dy_f, -max_shift, max_shift))
    return (dx, dy)


def _shift_plane(plane: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return plane
    h, w = plane.shape[:2]
    mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(plane, mat, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)


def _to_2d(arr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    p = to_luminance(np.clip(arr, 0.0, 1.0).astype(np.float32)) if arr.ndim == 3 else np.clip(arr, 0.0, 1.0).astype(np.float32)
    th, tw = target_hw
    if p.shape[:2] != (th, tw):
        p = cv2.resize(p, (tw, th), interpolation=cv2.INTER_CUBIC)
    return p


def compose_lrgb(
    red: np.ndarray,
    green: Optional[np.ndarray] = None,
    blue: Optional[np.ndarray] = None,
    luminance: Optional[np.ndarray] = None,
    synth_green: bool = False,
    auto_align: bool = True,
    rgb_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    l_mix: float = 0.85,
) -> Tuple[np.ndarray, dict[str, Tuple[float, float]]]:
    """Combine monochrome filter stacks into a registered RGB, LRGB, or IR-SynG-B composite."""
    th, tw = red.shape[:2]
    r_p = _to_2d(red, (th, tw))
    b_p = _to_2d(blue, (th, tw)) if blue is not None else r_p.copy()
    if green is not None and not synth_green:
        g_p = _to_2d(green, (th, tw))
    else:
        g_p = None

    l_p = _to_2d(luminance, (th, tw)) if luminance is not None else None
    ref = l_p if l_p is not None else (g_p if g_p is not None else r_p)

    shifts: dict[str, Tuple[float, float]] = {}
    if auto_align:
        sr = _align_plane_ncc(ref, r_p)
        sb = _align_plane_ncc(ref, b_p)
        r_p = _shift_plane(r_p, *sr)
        b_p = _shift_plane(b_p, *sb)
        shifts["R"] = sr
        shifts["B"] = sb
        if g_p is not None:
            sg = _align_plane_ncc(ref, g_p)
            g_p = _shift_plane(g_p, *sg)
            shifts["G"] = sg
        if l_p is not None:
            shifts["L"] = (0.0, 0.0)

    if g_p is None:
        # Synthetic Green (popular planetary R-SynG-B / IR-SynG-B imaging!)
        g_p = np.float32(0.5) * (r_p + b_p)

    wr, wg, wb = (float(rgb_weights[0]), float(rgb_weights[1]), float(rgb_weights[2]))
    rgb = np.stack([r_p * np.float32(wr), g_p * np.float32(wg), b_p * np.float32(wb)], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    if l_p is not None and l_mix > 1e-3:
        mix = float(np.clip(l_mix, 0.0, 1.0))
        cur_l = to_luminance(rgb)
        target_l = cur_l * np.float32(1.0 - mix) + l_p * np.float32(mix)
        rgb = _reapply_luma_preserve_chroma(rgb, cur_l, target_l)

    return np.clip(rgb, 0.0, 1.0).astype(np.float32), shifts
