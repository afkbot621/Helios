"""Master Calibration Engine for Light, Dark, Bias, and Flat frames.

Implements standard astronomical CCD/CMOS calibration:
1. Master Bias = median(bias_frames)
2. Master Dark = median(dark_frames - master_bias_if_present)
3. Master Flat = normalized_median(flat_frames - master_bias - master_dark)
4. Calibrated Light = clip((light - master_bias - master_dark) / master_flat_norm, 0, 1)
5. Optional Hot-Pixel replacement from Master Dark sigma-outlier map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from helios.io.media import CaptureMetadata, CaptureSequence
from helios.io.ser import SerColorID, debayer_frame


@dataclass
class CalibrationMasters:
    master_bias: Optional[np.ndarray] = None
    master_dark: Optional[np.ndarray] = None
    master_flat_norm: Optional[np.ndarray] = None
    hot_pixel_mask: Optional[np.ndarray] = None
    bias_count: int = 0
    dark_count: int = 0
    flat_count: int = 0
    enabled: bool = True

    @property
    def has_any(self) -> bool:
        return (
            self.master_bias is not None
            or self.master_dark is not None
            or self.master_flat_norm is not None
        )


def _read_sequence_stack(seq: CaptureSequence, max_frames: int = 64, prefer_raw: bool = True) -> np.ndarray:
    n = min(len(seq), max_frames)
    frames = []
    for i in range(n):
        if prefer_raw:
            raw, bayer = seq.get_raw_calibration_frame(i)
            fr = raw.astype(np.float32) if bayer is not None and raw.ndim == 2 else seq.get_frame(i).astype(np.float32)
        else:
            fr = seq.get_frame(i).astype(np.float32)
        frames.append(fr)
    return np.stack(frames, axis=0)


def _repair_bayer_hot_pixels(mosaic: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Repair hot pixels within each same-color 2x2 Bayer sub-lattice so no false color smear occurs."""
    out = mosaic.copy()
    for oy in (0, 1):
        for ox in (0, 1):
            sub = out[oy::2, ox::2]
            sub_m = mask[oy::2, ox::2]
            if np.any(sub_m):
                med = cv2.medianBlur(sub, 3)
                sub[sub_m] = med[sub_m]
    return out


def build_master_bias(seq: CaptureSequence) -> Tuple[np.ndarray, int]:
    """Compute Master Bias via pixelwise median across bias frames."""
    stack = _read_sequence_stack(seq)
    master = np.median(stack, axis=0).astype(np.float32)
    return master, stack.shape[0]


def build_master_dark(
    seq: CaptureSequence,
    master_bias: Optional[np.ndarray] = None,
    hot_sigma: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute Master Dark (bias-subtracted if provided) and a boolean hot-pixel map."""
    stack = _read_sequence_stack(seq)
    master = np.median(stack, axis=0).astype(np.float32)
    if master_bias is not None and master_bias.shape == master.shape:
        master = np.maximum(0.0, master - master_bias)

    # Detect isolated hot pixels relative to a 5x5 local median so smooth amp glow is preserved
    luma = (np.mean(master, axis=2) if master.ndim == 3 else master).astype(np.float32)
    local_bg = cv2.medianBlur(luma, 5)
    residual = luma - local_bg
    med = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med)))
    sigma = max(1e-3, 1.4826 * mad)
    hot_mask = residual > (med + max(hot_sigma * sigma, 0.05))
    return master, hot_mask, stack.shape[0]


def build_master_flat(
    seq: CaptureSequence,
    master_bias: Optional[np.ndarray] = None,
    master_dark: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Compute normalized Master Flat (dividing each channel by its median so brightness stays preserved)."""
    stack = _read_sequence_stack(seq)
    master = np.median(stack, axis=0).astype(np.float32)
    if master_bias is not None and master_bias.shape == master.shape:
        master = master - master_bias
    if master_dark is not None and master_dark.shape == master.shape:
        master = master - master_dark
    master = np.maximum(1e-4, master)

    norm = master.copy()
    if norm.ndim == 3:
        for ch in range(norm.shape[2]):
            med = float(np.median(norm[..., ch]))
            norm[..., ch] = norm[..., ch] / max(1e-4, med)
    else:
        med = float(np.median(norm))
        norm = norm / max(1e-4, med)

    # Clamp extreme dark corners to prevent noise blow-up
    norm = np.clip(norm, 0.20, 4.0).astype(np.float32)
    return norm, stack.shape[0]


def apply_calibration(frame_rgb: np.ndarray, masters: CalibrationMasters) -> np.ndarray:
    """Apply Bias, Dark, Flat, and Hot-Pixel repair to a single float32 [0, 1] RGB frame."""
    if not masters.enabled or not masters.has_any:
        return frame_rgb

    out = frame_rgb.astype(np.float32, copy=True)
    if masters.master_bias is not None and masters.master_bias.shape == out.shape:
        out -= masters.master_bias
    if masters.master_dark is not None and masters.master_dark.shape == out.shape:
        out -= masters.master_dark
    out = np.maximum(0.0, out)

    if masters.master_flat_norm is not None and masters.master_flat_norm.shape == out.shape:
        out = out / masters.master_flat_norm

    if masters.hot_pixel_mask is not None and masters.hot_pixel_mask.shape == out.shape[:2]:
        if np.any(masters.hot_pixel_mask):
            if out.ndim == 2:
                out = _repair_bayer_hot_pixels(out, masters.hot_pixel_mask)
            else:
                med = cv2.medianBlur(out, 3)
                out[masters.hot_pixel_mask] = med[masters.hot_pixel_mask]

    return np.clip(out, 0.0, 1.0).astype(np.float32)


class CalibratedCaptureSequence(CaptureSequence):
    """Non-destructive wrapper applying CalibrationMasters (or ROI crop) on frame access."""

    def __init__(
        self,
        source: CaptureSequence,
        masters: Optional[CalibrationMasters] = None,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        self._source = source
        self.masters = masters or CalibrationMasters()
        self.roi_box = roi_box

        src_m = source.metadata
        w, h = (roi_box[2], roi_box[3]) if roi_box is not None else (src_m.width, src_m.height)
        meta = CaptureMetadata(
            name=src_m.name,
            format_label=src_m.format_label,
            width=w,
            height=h,
            frame_count=src_m.frame_count,
            bit_depth=src_m.bit_depth,
            color_mode=src_m.color_mode,
            fps=src_m.fps,
            object_name=src_m.object_name,
            sensor=src_m.sensor,
            telescope=src_m.telescope,
            bayer_pattern=src_m.bayer_pattern,
            file_size_bytes=src_m.file_size_bytes,
        )
        super().__init__(meta)

    def get_frame(self, index: int) -> np.ndarray:
        raw, bayer = self._source.get_raw_calibration_frame(index)
        # Pre-debayer calibration when capture & available masters are raw 2D Bayer planes
        if bayer is not None and raw.ndim == 2 and self.masters.enabled and self.masters.has_any:
            masters_match = all(
                m is None or m.shape == raw.shape
                for m in (self.masters.master_bias, self.masters.master_dark, self.masters.master_flat_norm)
            )
            if masters_match:
                cal_raw = apply_calibration(raw, self.masters)
                fr = debayer_frame(cal_raw, bayer)
            else:
                fr = apply_calibration(self._source.get_frame(index), self.masters)
        else:
            fr = apply_calibration(self._source.get_frame(index), self.masters)

        if self.roi_box is not None:
            rx, ry, rw, rh = self.roi_box
            x0 = max(0, min(fr.shape[1] - 1, rx))
            y0 = max(0, min(fr.shape[0] - 1, ry))
            x1 = max(x0 + 1, min(fr.shape[1], x0 + rw))
            y1 = max(y0 + 1, min(fr.shape[0], y0 + rh))
            fr = fr[y0:y1, x0:x1]
        return fr

    def close(self) -> None:
        self._source.close()
