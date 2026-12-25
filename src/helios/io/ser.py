"""SER v3 binary format memory-mapped reader and writer.

Implements the standard 178-byte LUCAM-RECORDER SER specification used by
standard planetary capture recorders.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

HEADER_SIZE = 178
FILE_ID = b"LUCAM-RECORDER"
HEADER_STRUCT = struct.Struct("<14sIIIIIII40s40s40sQQ")


class SerColorID(IntEnum):
    MONO = 0
    BAYER_RGGB = 8
    BAYER_GRBG = 9
    BAYER_GBRG = 10
    BAYER_BGGR = 11
    BAYER_CYYM = 16
    BAYER_YCMY = 17
    BAYER_YMCY = 18
    BAYER_MYYC = 19
    RGB = 100
    BGR = 101

    @property
    def planes(self) -> int:
        return 3 if self in (SerColorID.RGB, SerColorID.BGR) else 1

    @property
    def is_bayer(self) -> bool:
        return self in (
            SerColorID.BAYER_RGGB,
            SerColorID.BAYER_GRBG,
            SerColorID.BAYER_GBRG,
            SerColorID.BAYER_BGGR,
        )


_OPENCV_BAYER_MAP = {
    SerColorID.BAYER_RGGB: cv2.COLOR_BayerBG2RGB_EA,
    SerColorID.BAYER_GRBG: cv2.COLOR_BayerGB2RGB_EA,
    SerColorID.BAYER_GBRG: cv2.COLOR_BayerGR2RGB_EA,
    SerColorID.BAYER_BGGR: cv2.COLOR_BayerRG2RGB_EA,
}


class DebayerAlgorithm(str, Enum):
    EDGE_AWARE = "Edge-Aware (EA)"
    BILINEAR = "Bilinear"
    VNG = "VNG"
    SUPERPIXEL = "SuperPixel 2×2"


_OPENCV_BAYER_BILINEAR = {
    SerColorID.BAYER_RGGB: cv2.COLOR_BayerBG2RGB,
    SerColorID.BAYER_GRBG: cv2.COLOR_BayerGB2RGB,
    SerColorID.BAYER_GBRG: cv2.COLOR_BayerGR2RGB,
    SerColorID.BAYER_BGGR: cv2.COLOR_BayerRG2RGB,
}

_OPENCV_BAYER_VNG = {
    SerColorID.BAYER_RGGB: cv2.COLOR_BayerBG2RGB_VNG,
    SerColorID.BAYER_GRBG: cv2.COLOR_BayerGB2RGB_VNG,
    SerColorID.BAYER_GBRG: cv2.COLOR_BayerGR2RGB_VNG,
    SerColorID.BAYER_BGGR: cv2.COLOR_BayerRG2RGB_VNG,
}


@dataclass
class SerHeader:
    file_id: str
    lu_id: int
    color_id: SerColorID
    little_endian: bool
    width: int
    height: int
    pixel_depth: int
    frame_count: int
    observer: str = ""
    instrument: str = ""
    telescope: str = ""
    date_time: int = 0
    date_time_utc: int = 0

    @property
    def bytes_per_sample(self) -> int:
        return 1 if self.pixel_depth <= 8 else 2

    @property
    def frame_bytes(self) -> int:
        return self.width * self.height * self.color_id.planes * self.bytes_per_sample

    @property
    def bit_scale(self) -> float:
        return float((1 << self.pixel_depth) - 1)


def _decode_str(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()


def _encode_str(text: str, length: int = 40) -> bytes:
    encoded = text.encode("ascii", errors="replace")[:length]
    return encoded.ljust(length, b"\x00")


def _superpixel_2x2(raw: np.ndarray, color_id: SerColorID) -> np.ndarray:
    """SuperPixel 2×2 debayering: zero color-maze quad sampling upscaled to original geometry."""
    h, w = raw.shape[:2]
    eh, ew = h - (h % 2), w - (w % 2)
    f = raw[:eh, :ew].astype(np.float32)
    q00, q01 = f[0::2, 0::2], f[0::2, 1::2]
    q10, q11 = f[1::2, 0::2], f[1::2, 1::2]
    if color_id == SerColorID.BAYER_RGGB:
        r, g, b = q00, 0.5 * (q01 + q10), q11
    elif color_id == SerColorID.BAYER_GRBG:
        r, g, b = q01, 0.5 * (q00 + q11), q10
    elif color_id == SerColorID.BAYER_GBRG:
        r, g, b = q10, 0.5 * (q00 + q11), q01
    else:  # BAYER_BGGR
        r, g, b = q11, 0.5 * (q01 + q10), q00
    sp = np.stack([r, g, b], axis=2)
    up = cv2.resize(sp, (w, h), interpolation=cv2.INTER_NEAREST)
    if raw.dtype == np.uint8:
        return np.round(np.clip(up, 0, 255)).astype(np.uint8)
    if raw.dtype == np.uint16:
        return np.round(np.clip(up, 0, 65535)).astype(np.uint16)
    return up.astype(np.float32)


def debayer_frame(
    raw: np.ndarray,
    color_id: SerColorID,
    algorithm: DebayerAlgorithm = DebayerAlgorithm.EDGE_AWARE,
) -> np.ndarray:
    """Convert a single-plane Bayer frame into an HxWx3 RGB array via selected pre-process algorithm."""
    if color_id not in _OPENCV_BAYER_MAP:
        if raw.ndim == 2:
            return np.repeat(raw[..., None], 3, axis=2)
        return raw

    if algorithm == DebayerAlgorithm.SUPERPIXEL:
        return _superpixel_2x2(raw, color_id)

    if algorithm == DebayerAlgorithm.VNG:
        code = _OPENCV_BAYER_VNG[color_id]
        if raw.dtype == np.uint8:
            return cv2.cvtColor(raw, code)
        if raw.dtype == np.uint16:
            u8 = np.right_shift(raw, 8).astype(np.uint8)
            return cv2.cvtColor(u8, code).astype(np.uint16) * np.uint16(257)
        u8 = np.round(np.clip(raw, 0.0, 1.0) * 255.0).astype(np.uint8)
        return cv2.cvtColor(u8, code).astype(np.float32) / np.float32(255.0)

    cmap = _OPENCV_BAYER_BILINEAR if algorithm == DebayerAlgorithm.BILINEAR else _OPENCV_BAYER_MAP
    code = cmap[color_id]
    if raw.dtype == np.float32 or raw.dtype == np.float64:
        u16 = np.round(np.clip(raw, 0.0, 1.0) * 65535.0).astype(np.uint16)
        return cv2.cvtColor(u16, code).astype(np.float32) / np.float32(65535.0)
    return cv2.cvtColor(raw, code)


def ser_ticks_to_iso_utc(ticks: int) -> str:
    """Convert SER v3 .NET DateTime ticks (100ns since 0001-01-01) to ISO-8601 UTC string."""
    if ticks <= 621355968000000000:
        return ""
    try:
        from datetime import datetime, timezone

        unix_sec = (int(ticks) - 621355968000000000) / 10_000_000.0
        return datetime.fromtimestamp(unix_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    except (OverflowError, OSError, ValueError):
        return ""


class SerReader:
    """Zero-copy memory-mapped reader for SER v3 files."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        with open(self.path, "rb") as fh:
            raw_hdr = fh.read(HEADER_SIZE)
        if len(raw_hdr) < HEADER_SIZE:
            raise ValueError(f"Invalid SER header size ({len(raw_hdr)} bytes): {self.path}")

        (
            file_id,
            lu_id,
            color_id_val,
            little_endian,
            width,
            height,
            pixel_depth,
            frame_count,
            observer,
            instrument,
            telescope,
            date_time,
            date_time_utc,
        ) = HEADER_STRUCT.unpack(raw_hdr)

        if not file_id.startswith(FILE_ID):
            raise ValueError(f"Not a valid SER file (magic={file_id!r}): {self.path}")

        self.header = SerHeader(
            file_id=_decode_str(file_id),
            lu_id=lu_id,
            color_id=SerColorID(color_id_val),
            little_endian=bool(little_endian),
            width=width,
            height=height,
            pixel_depth=pixel_depth,
            frame_count=frame_count,
            observer=_decode_str(observer),
            instrument=_decode_str(instrument),
            telescope=_decode_str(telescope),
            date_time=date_time,
            date_time_utc=date_time_utc,
        )

        file_size = self.path.stat().st_size
        planes = self.header.color_id.planes
        if self.header.bytes_per_sample == 1:
            dtype = np.dtype("uint8")
        else:
            dtype = np.dtype("<u2" if self.header.little_endian else ">u2")

        shape = (
            (self.header.frame_count, self.header.height, self.header.width)
            if planes == 1
            else (self.header.frame_count, self.header.height, self.header.width, planes)
        )
        expected_data_bytes = self.header.frame_count * self.header.frame_bytes
        if file_size < HEADER_SIZE + expected_data_bytes:
            raise ValueError(
                f"Truncated SER file: expected {HEADER_SIZE + expected_data_bytes} bytes, got {file_size}"
            )

        self._mmap = np.memmap(
            self.path, dtype=dtype, mode="r", offset=HEADER_SIZE, shape=shape
        )

        trailer_offset = HEADER_SIZE + expected_data_bytes
        self.timestamps: Optional[np.ndarray] = None
        if file_size >= trailer_offset + self.header.frame_count * 8:
            self.timestamps = np.fromfile(
                self.path,
                dtype="<u8",
                count=self.header.frame_count,
                offset=trailer_offset,
            )

    def __len__(self) -> int:
        return self.header.frame_count

    def get_raw_frame(self, index: int) -> np.ndarray:
        """Return raw frame array (uint8 or uint16) via memmap."""
        return np.array(self._mmap[index], copy=True)

    def get_raw_float_frame(self, index: int) -> np.ndarray:
        """Return normalized float32 raw sensor plane (HxW for Bayer/Mono, HxWx3 for RGB/BGR) before debayer."""
        raw = self.get_raw_frame(index)
        if self.header.color_id == SerColorID.BGR:
            raw = raw[..., ::-1]
        scale = self.header.bit_scale if self.header.bit_scale > 0 else 255.0
        if raw.dtype == np.uint16 and raw.max() > self.header.bit_scale:
            scale = 65535.0
        return np.clip(raw.astype(np.float32) / np.float32(scale), 0.0, 1.0)

    def get_float_frame(
        self,
        index: int,
        debayer: bool = True,
        bayer_override: Optional[SerColorID] = None,
        debayer_algo: DebayerAlgorithm = DebayerAlgorithm.EDGE_AWARE,
    ) -> np.ndarray:
        """Return normalized float32 frame in [0.0, 1.0] as HxWx3 RGB (or HxW if mono/raw)."""
        raw = self.get_raw_frame(index)
        cid = bayer_override if bayer_override is not None else self.header.color_id

        if cid.is_bayer and debayer:
            raw = debayer_frame(raw, cid, algorithm=debayer_algo)
        elif cid == SerColorID.BGR:
            raw = raw[..., ::-1]

        scale = self.header.bit_scale if self.header.bit_scale > 0 else 255.0
        # Handle MSB-aligned 10/12/14-bit values stored in 16-bit container if max exceeds bit_scale
        if raw.dtype == np.uint16 and raw.max() > self.header.bit_scale:
            scale = 65535.0
        arr = raw.astype(np.float32) / np.float32(scale)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        return np.clip(arr, 0.0, 1.0)

    def close(self) -> None:
        if hasattr(self, "_mmap") and self._mmap is not None:
            del self._mmap
            self._mmap = None


def write_ser(
    path: str | os.PathLike[str],
    frames: np.ndarray,
    color_id: SerColorID = SerColorID.RGB,
    pixel_depth: int = 8,
    observer: str = "Helios",
    instrument: str = "SyntheticCam",
    telescope: str = "C11",
    timestamps: Optional[np.ndarray] = None,
) -> Path:
    """Write an array of frames (N, H, W) or (N, H, W, 3) to a valid SER v3 file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frames)
    if arr.ndim == 3:
        n, h, w = arr.shape
    elif arr.ndim == 4 and arr.shape[3] == 3:
        n, h, w, _ = arr.shape
    else:
        raise ValueError(f"Expected (N,H,W) or (N,H,W,3) frames, got {arr.shape}")

    if pixel_depth <= 8:
        out_arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        out_arr = np.clip(arr, 0, 65535).astype("<u2")

    if color_id == SerColorID.BGR and out_arr.ndim == 4:
        out_arr = out_arr[..., ::-1]

    header_bytes = HEADER_STRUCT.pack(
        FILE_ID,
        0,
        int(color_id),
        1,
        w,
        h,
        pixel_depth,
        n,
        _encode_str(observer),
        _encode_str(instrument),
        _encode_str(telescope),
        0,
        0,
    )

    with open(out_path, "wb") as fh:
        fh.write(header_bytes)
        fh.write(np.ascontiguousarray(out_arr).tobytes())
        if timestamps is not None and len(timestamps) == n:
            fh.write(np.asarray(timestamps, dtype="<u8").tobytes())

    return out_path
