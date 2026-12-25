"""Unified media loader and exporter for SER, AVI/MP4/MOV, FITS, TIFF, and PNG sequences."""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tifffile
from astropy.io import fits

from helios.io.ser import DebayerAlgorithm, SerColorID, SerReader, ser_ticks_to_iso_utc, write_ser

RAW_EXTENSIONS = {".raw", ".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".sr2", ".srf", ".orf", ".rw2", ".raf", ".pef", ".srw", ".iiq", ".rwl"}
IMAGE_EXTENSIONS = {".png", ".tif", ".tiff", ".fits", ".fit", ".jpg", ".jpeg", ".bmp", ".webp", ".heic", ".heif"} | RAW_EXTENSIONS
VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass
class CaptureMetadata:
    name: str
    format_label: str
    width: int
    height: int
    frame_count: int
    bit_depth: int
    color_mode: str
    fps: float = 60.0
    object_name: str = "Unknown"
    sensor: str = "Unknown"
    telescope: str = "Unknown"
    bayer_pattern: Optional[SerColorID] = None
    file_size_bytes: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


class CaptureSequence:
    """Unified random-access float32 RGB [0, 1] capture source."""

    def __init__(self, metadata: CaptureMetadata) -> None:
        self.metadata = metadata
        self._bayer_override: Optional[SerColorID] = None
        self._debayer_algo: DebayerAlgorithm = DebayerAlgorithm.EDGE_AWARE
        self._ram_frames: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return self.metadata.frame_count

    def set_bayer_override(self, color_id: Optional[SerColorID]) -> None:
        self._bayer_override = color_id

    def set_debayer_algorithm(self, algo: DebayerAlgorithm) -> None:
        self._debayer_algo = algo

    def get_frame(self, index: int) -> np.ndarray:
        raise NotImplementedError

    def get_raw_calibration_frame(self, index: int) -> Tuple[np.ndarray, Optional[SerColorID]]:
        """Return un-debayered raw sensor plane + Bayer pattern when available, else RGB + None."""
        return self.get_frame(index), None

    def close(self) -> None:
        pass


class MemorySequence(CaptureSequence):
    """In-memory float32 (N, H, W, 3) capture sequence (used by synthetic generator & stabilized buffers)."""

    def __init__(self, frames: np.ndarray, metadata: CaptureMetadata) -> None:
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 3:
            arr = np.repeat(arr[..., None], 3, axis=3)
        if metadata.frame_count != arr.shape[0] or metadata.height != arr.shape[1] or metadata.width != arr.shape[2]:
            from dataclasses import replace

            metadata = replace(metadata, frame_count=int(arr.shape[0]), height=int(arr.shape[1]), width=int(arr.shape[2]))
        super().__init__(metadata)
        self._ram_frames = np.clip(arr, 0.0, 1.0)

    def get_frame(self, index: int) -> np.ndarray:
        assert self._ram_frames is not None
        return self._ram_frames[index]


class ConcatenatedCaptureSequence(CaptureSequence):
    """Clip Concatenation: seamlessly combine multiple capture clips into one virtual stream."""

    def __init__(self, sequences: Sequence[CaptureSequence], name: Optional[str] = None) -> None:
        seqs = [s for s in sequences if len(s) > 0]
        if not seqs:
            raise ValueError("Cannot join empty capture sequences.")
        self._sequences: List[CaptureSequence] = seqs
        self._offsets: List[int] = []
        total = 0
        for s in seqs:
            self._offsets.append(total)
            total += len(s)

        m0 = seqs[0].metadata
        joined_name = name or f"Joined ({len(seqs)} clips: {m0.name})"
        meta = CaptureMetadata(
            name=joined_name,
            format_label=f"Joined ({m0.format_label})",
            width=m0.width,
            height=m0.height,
            frame_count=total,
            bit_depth=m0.bit_depth,
            color_mode=m0.color_mode,
            fps=m0.fps,
            object_name=m0.object_name,
            sensor=m0.sensor,
            telescope=m0.telescope,
            file_size_bytes=sum(s.metadata.file_size_bytes for s in seqs),
        )
        super().__init__(meta)

    def _resolve_clip(self, index: int) -> Tuple[CaptureSequence, int]:
        n = self.metadata.frame_count
        idx = index + n if index < 0 else index
        if idx < 0 or idx >= n:
            raise IndexError(f"Joined frame index {index} out of range (0..{n - 1})")
        lo, hi = 0, len(self._sequences) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            start = self._offsets[mid]
            end = self._offsets[mid + 1] if (mid + 1) < len(self._offsets) else n
            if idx < start:
                hi = mid - 1
            elif idx >= end:
                lo = mid + 1
            else:
                return self._sequences[mid], idx - start
        return self._sequences[-1], idx - self._offsets[-1]

    @staticmethod
    def _match_canvas(fr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        fh, fw = fr.shape[:2]
        if fh == target_h and fw == target_w:
            return fr
        out = np.zeros((target_h, target_w, fr.shape[2]), dtype=fr.dtype)
        copy_w = min(fw, target_w)
        copy_h = min(fh, target_h)
        sx0 = (fw - copy_w) // 2
        sy0 = (fh - copy_h) // 2
        dx0 = (target_w - copy_w) // 2
        dy0 = (target_h - copy_h) // 2
        out[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = fr[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
        return out

    def set_bayer_override(self, color_id: Optional[SerColorID]) -> None:
        super().set_bayer_override(color_id)
        for s in self._sequences:
            s.set_bayer_override(color_id)

    def set_debayer_algorithm(self, algo: DebayerAlgorithm) -> None:
        super().set_debayer_algorithm(algo)
        for s in self._sequences:
            s.set_debayer_algorithm(algo)

    def get_frame(self, index: int) -> np.ndarray:
        seq, local_idx = self._resolve_clip(index)
        return self._match_canvas(seq.get_frame(local_idx), self.metadata.width, self.metadata.height)

    def get_raw_calibration_frame(self, index: int) -> Tuple[np.ndarray, Optional[SerColorID]]:
        seq, local_idx = self._resolve_clip(index)
        raw, pat = seq.get_raw_calibration_frame(local_idx)
        return raw, pat

    def close(self) -> None:
        for s in self._sequences:
            s.close()


class SerCaptureSequence(CaptureSequence):
    """Streaming SER v3 capture sequence."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._reader = SerReader(path)
        hdr = self._reader.header
        fps = 60.0
        if self._reader.timestamps is not None and len(self._reader.timestamps) > 1:
            dt_ticks = int(self._reader.timestamps[-1]) - int(self._reader.timestamps[0])
            if dt_ticks > 0:
                dt_sec = dt_ticks / 10_000_000.0
                fps = max(1.0, (len(self._reader.timestamps) - 1) / dt_sec)

        date_obs = ser_ticks_to_iso_utc(hdr.date_time_utc or hdr.date_time)
        meta = CaptureMetadata(
            name=Path(path).name,
            format_label=f"SER ({hdr.pixel_depth}-bit {'Bayer' if hdr.color_id.is_bayer else hdr.color_id.name})",
            width=hdr.width,
            height=hdr.height,
            frame_count=hdr.frame_count,
            bit_depth=hdr.pixel_depth,
            color_mode=hdr.color_id.name,
            fps=fps,
            object_name=hdr.telescope or "Target",
            sensor=hdr.instrument or "SER Camera",
            telescope=hdr.telescope or "Optics",
            bayer_pattern=hdr.color_id if hdr.color_id.is_bayer else None,
            file_size_bytes=Path(path).stat().st_size,
            extra={"date_obs": date_obs, "path": str(Path(path).resolve())},
        )
        super().__init__(meta)

    def get_frame(self, index: int) -> np.ndarray:
        return self._reader.get_float_frame(
            index, debayer=True, bayer_override=self._bayer_override, debayer_algo=self._debayer_algo
        )

    def get_raw_calibration_frame(self, index: int) -> Tuple[np.ndarray, Optional[SerColorID]]:
        raw = self._reader.get_raw_float_frame(index)
        cid = self._bayer_override if self._bayer_override is not None else self._reader.header.color_id
        if raw.ndim == 2 and cid.is_bayer:
            return raw, cid
        if raw.ndim == 2:
            return np.repeat(raw[..., None], 3, axis=2), None
        return raw, None

    def close(self) -> None:
        self._reader.close()


class VideoCaptureSequence(CaptureSequence):
    """Streaming AVI/MP4/MOV capture sequence backed by OpenCV VideoCapture + bounded LRU cache."""

    def __init__(self, path: str | os.PathLike[str], cache_size: int = 64) -> None:
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise ValueError(f"Unable to open video: {self.path}")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported_n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Read frame 0 to verify readable stream & exact dimensions; count robustly if metadata is missing
        ok0, bgr0 = self._cap.read()
        if not ok0 or bgr0 is None:
            self._cap.release()
            raise ValueError(f"Video has zero readable frames: {self.path}")
        rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255.0)
        h, w, _ = rgb0.shape
        if reported_n <= 0:
            cnt = 1
            while self._cap.grab():
                cnt += 1
            reported_n = cnt
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._last_read_idx = -1
        else:
            self._last_read_idx = 0

        self._cache: OrderedDict[int, np.ndarray] = OrderedDict({0: rgb0})
        self._cache_size = max(8, int(cache_size))

        meta = CaptureMetadata(
            name=self.path.name,
            format_label=f"{self.path.suffix.upper().lstrip('.')} (8-bit Stream)",
            width=w,
            height=h,
            frame_count=reported_n,
            bit_depth=8,
            color_mode="RGB",
            fps=fps,
            sensor="Video Stream",
            file_size_bytes=self.path.stat().st_size,
            extra={"path": str(self.path.resolve())},
        )
        super().__init__(meta)

    def get_frame(self, index: int) -> np.ndarray:
        idx = max(0, min(self.metadata.frame_count - 1, int(index)))
        cached = self._cache.get(idx)
        if cached is not None:
            self._cache.move_to_end(idx)
            return cached

        if idx != self._last_read_idx + 1:
            gap = idx - self._last_read_idx
            # Fast forward skip avoids costly H.264/HEVC GOP keyframe seeks on MP4/MOV
            if 0 < gap <= 120:
                skipped_ok = True
                for _ in range(gap - 1):
                    if not self._cap.grab():
                        skipped_ok = False
                        break
                if not skipped_ok:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            else:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            # Fallback seek retry
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = self._cap.read()
        if not ok or bgr is None:
            # Clamp near tail if container header overestimated trailing frames
            for prev_arr in reversed(self._cache.values()):
                return prev_arr
            return np.zeros((self.metadata.height, self.metadata.width, 3), dtype=np.float32)

        self._last_read_idx = idx
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255.0)
        self._cache[idx] = rgb
        self._cache.move_to_end(idx)
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return rgb

    def close(self) -> None:
        if hasattr(self, "_cap") and self._cap is not None:
            self._cap.release()


def _read_camera_raw_float(path: Path) -> tuple[np.ndarray, int]:
    """Decode DSLR/mirrorless RAW/DNG/CR2/CR3/NEF/ARW/RAF/RW2/ORF/RAW to 16-bit linear float32 RGB."""
    try:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            rgb16 = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                gamma=(1, 1),  # linear 16-bit astro data (no baked-in S-curve!)
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                output_color=rawpy.ColorSpace.sRGB,
            )
            return np.clip(rgb16.astype(np.float32) / np.float32(65535.0), 0.0, 1.0), 16
    except Exception as raw_exc:
        # macOS CoreImage fallback via built-in `sips` for formats like HEIC/CR3/DNG if rawpy is unavailable
        import subprocess
        import tempfile

        if os.uname().sysname == "Darwin":
            with tempfile.NamedTemporaryFile(suffix=".tiff", delete=False) as tf:
                tmp_tif = Path(tf.name)
            try:
                res = subprocess.run(
                    ["sips", "-s", "format", "tiff", str(path), "--out", str(tmp_tif)],
                    capture_output=True,
                    timeout=30,
                )
                if res.returncode == 0 and tmp_tif.exists() and tmp_tif.stat().st_size > 0:
                    arr = tifffile.imread(tmp_tif)
                    bits = 16 if arr.dtype == np.uint16 else 8
                    scale = 65535.0 if bits == 16 else 255.0
                    f = arr.astype(np.float32) / np.float32(scale)
                    if f.ndim == 2:
                        f = np.repeat(f[..., None], 3, axis=2)
                    elif f.shape[2] > 3:
                        f = f[..., :3]
                    return np.clip(f, 0.0, 1.0), bits
            finally:
                try:
                    tmp_tif.unlink(missing_ok=True)
                except OSError:
                    pass
        # Raw headerless grayscale/RGB binary check or clear error
        raise ValueError(f"Cannot decode RAW image '{path.name}': {raw_exc}") from raw_exc


def _read_single_image_float(path: Path) -> tuple[np.ndarray, int]:
    ext = path.suffix.lower()
    if ext in RAW_EXTENSIONS:
        return _read_camera_raw_float(path)

    if ext in {".heic", ".heif"}:
        try:
            import imageio.v3 as iio

            arr = iio.imread(path)
            bits = 16 if arr.dtype == np.uint16 else 8
            f = arr.astype(np.float32) / np.float32(65535.0 if bits == 16 else 255.0)
            if f.ndim == 2:
                f = np.repeat(f[..., None], 3, axis=2)
            elif f.shape[2] > 3:
                f = f[..., :3]
            return np.clip(f, 0.0, 1.0), bits
        except Exception:
            return _read_camera_raw_float(path)

    if ext in {".fits", ".fit"}:
        with fits.open(path) as hdul:
            data = hdul[0].data
            if data is None:
                for hdu in hdul[1:]:
                    if hdu.data is not None:
                        data = hdu.data
                        break
            if data is None:
                raise ValueError(f"No image data in FITS file: {path}")
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
                arr = np.moveaxis(arr, 0, -1)
            mx = float(np.max(arr)) if arr.size else 1.0
            if mx > 1.0:
                scale = 65535.0 if mx > 255.0 else 255.0
                arr = arr / scale
                bits = 16 if mx > 255.0 else 8
            else:
                bits = 32
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=2)
            return np.clip(arr, 0.0, 1.0), bits

    if ext in {".tif", ".tiff"}:
        arr = tifffile.imread(path)
        bits = 16 if arr.dtype == np.uint16 else (32 if np.issubdtype(arr.dtype, np.floating) else 8)
        f = arr.astype(np.float32)
        if arr.dtype == np.uint16:
            f /= 65535.0
        elif arr.dtype == np.uint8:
            f /= 255.0
        if f.ndim == 2:
            f = np.repeat(f[..., None], 3, axis=2)
        elif f.shape[2] > 3:
            f = f[..., :3]
        return np.clip(f, 0.0, 1.0), bits

    # Use IMREAD_COLOR for JPEG/WebP so phone EXIF orientation flags are respected automatically
    read_flag = cv2.IMREAD_COLOR if ext in {".jpg", ".jpeg", ".webp"} else cv2.IMREAD_UNCHANGED
    img = cv2.imread(str(path), read_flag)
    if img is None:
        raise ValueError(f"Cannot decode image: {path}")
    bits = 16 if img.dtype == np.uint16 else 8
    scale = 65535.0 if bits == 16 else 255.0
    if img.ndim == 2:
        f = np.repeat((img.astype(np.float32) / scale)[..., None], 3, axis=2)
    else:
        if img.shape[2] == 4:
            img = img[..., :3]
        f = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / scale
    return np.clip(f, 0.0, 1.0), bits


class ImageSequenceCapture(CaptureSequence):
    """Directory or list of FITS/TIFF/PNG images treated as a capture sequence."""

    def __init__(self, paths: Sequence[Path], label: str) -> None:
        self._paths = sorted(paths)
        first, bits = _read_single_image_float(self._paths[0])
        h, w, _ = first.shape
        total_bytes = sum(p.stat().st_size for p in self._paths)
        meta = CaptureMetadata(
            name=label,
            format_label=f"{self._paths[0].suffix.upper().lstrip('.')} Sequence ({bits}-bit)",
            width=w,
            height=h,
            frame_count=len(self._paths),
            bit_depth=bits,
            color_mode="RGB",
            fps=30.0,
            file_size_bytes=total_bytes,
            extra={"path": str(self._paths[0].resolve())},
        )
        super().__init__(meta)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict({0: first})
        self._cache_size = 32

    def get_frame(self, index: int) -> np.ndarray:
        idx = max(0, min(len(self._paths) - 1, int(index)))
        cached = self._cache.get(idx)
        if cached is not None:
            self._cache.move_to_end(idx)
            return cached
        arr, _ = _read_single_image_float(self._paths[idx])
        self._cache[idx] = arr
        self._cache.move_to_end(idx)
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return arr


def open_capture(path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> CaptureSequence:
    """Open a SER file, video file, single FITS/TIFF/PNG, list of images, or folder of images."""
    if isinstance(path, (list, tuple)):
        if len(path) == 1:
            return open_capture(path[0])
        files = sorted(Path(x) for x in path if Path(x).suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise ValueError("No supported image files selected.")
        return ImageSequenceCapture(files, f"{len(files)} selected images")

    p = Path(path)
    if p.is_dir():
        files = [f for f in sorted(p.iterdir()) if f.suffix.lower() in IMAGE_EXTENSIONS]
        if not files:
            raise ValueError(f"No supported images found in {p}")
        return ImageSequenceCapture(files, p.name)

    ext = p.suffix.lower()
    if ext == ".ser":
        return SerCaptureSequence(p)
    if ext in VIDEO_EXTENSIONS:
        return VideoCaptureSequence(p)
    if ext in IMAGE_EXTENSIONS:
        return ImageSequenceCapture([p], p.name)
    raise ValueError(f"Unsupported capture format: {p}")


def join_captures(
    paths: Sequence[str | os.PathLike[str]],
    name: Optional[str] = None,
) -> ConcatenatedCaptureSequence:
    """Clip Concatenation: open multiple capture files/folders and concatenate them into one stream."""
    seqs = [open_capture(p) for p in paths]
    return ConcatenatedCaptureSequence(seqs, name=name)


def export_image(
    path: str | os.PathLike[str],
    image_rgb: np.ndarray,
    bit_depth: int = 16,
    metadata: Optional[CaptureMetadata] = None,
) -> Path:
    """Export an HxWx3 float32 [0, 1] RGB image to 16/32-bit TIFF, PNG, or FITS with astro headers."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    ext = out.suffix.lower()

    if ext in {".tif", ".tiff"}:
        desc = ""
        if metadata is not None:
            desc = f"Helios | {metadata.object_name} | {metadata.sensor} | {metadata.telescope}"
        if bit_depth == 32:
            tifffile.imwrite(out, img, photometric="rgb", description=desc or None)
        elif bit_depth == 16:
            tifffile.imwrite(out, np.round(img * 65535.0).astype(np.uint16), photometric="rgb", description=desc or None)
        else:
            tifffile.imwrite(out, np.round(img * 255.0).astype(np.uint8), photometric="rgb", description=desc or None)
        return out

    if ext in {".fits", ".fit"}:
        if bit_depth == 16:
            data = np.round(np.moveaxis(img, -1, 0) * 65535.0).astype(np.uint16)
        else:
            data = np.moveaxis(img, -1, 0).astype(np.float32)
        hdu = fits.PrimaryHDU(data)
        hdu.header["CREATOR"] = "Helios"
        if metadata is not None:
            if metadata.object_name:
                hdu.header["OBJECT"] = metadata.object_name[:68]
            if metadata.sensor:
                hdu.header["INSTRUME"] = metadata.sensor[:68]
            if metadata.telescope:
                hdu.header["TELESCOP"] = metadata.telescope[:68]
            date_obs = metadata.extra.get("date_obs") if metadata.extra else None
            if date_obs:
                hdu.header["DATE-OBS"] = str(date_obs)[:68]
        hdu.writeto(out, overwrite=True)
        return out

    # PNG / JPEG / WebP export via OpenCV BGR (high-quality Q96 for JPG/JPEG)
    bgr = img[..., ::-1]
    if bit_depth == 16 and ext == ".png":
        cv2.imwrite(str(out), np.round(bgr * 65535.0).astype(np.uint16))
    elif ext in {".jpg", ".jpeg"}:
        cv2.imwrite(str(out), np.round(bgr * 255.0).astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    else:
        cv2.imwrite(str(out), np.round(bgr * 255.0).astype(np.uint8))
    return out


def export_preprocessed_sequence(
    seq: CaptureSequence,
    output_path: str | os.PathLike[str],
    fmt: str = "SER",
    boomerang: bool = False,
    fps: Optional[float] = None,
    order: str = "Forward",
    timestamp_overlay: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Sequence & Animation Export: export sequence to SER v3, AVI, or TIFF/PNG/FITS folder.

    Supports Forward, Reverse, Boomerang (forward then reverse), and Loop 2x play orders,
    plus optional frame/timecode overlay burned into exported frames.
    """
    n = len(seq)
    if n == 0:
        raise ValueError("Cannot export empty capture sequence")
    ord_norm = order.strip().lower()
    if boomerang and ord_norm == "forward":
        ord_norm = "boomerang"

    if ord_norm == "reverse":
        indices = list(range(n - 1, -1, -1))
    elif ord_norm == "boomerang":
        indices = list(range(n))
        if n >= 3:
            indices.extend(range(n - 2, 0, -1))
    elif ord_norm == "loop 2x":
        indices = list(range(n)) + list(range(n))
    else:
        indices = list(range(n))
    tot = len(indices)

    out = Path(output_path)
    kind = fmt.strip().upper()
    rate = float(fps if (fps is not None and fps > 0) else (seq.metadata.fps or 25.0))

    def _stamp_frame(fr: np.ndarray, k_out: int, src_idx: int) -> np.ndarray:
        if not timestamp_overlay:
            return fr
        img_u8 = np.round(np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8)
        t_sec = src_idx / max(1.0, rate)
        txt = f"F{src_idx + 1:04d}/{n:04d}  +{t_sec:05.2f}s"
        h_img = img_u8.shape[0]
        cv2.putText(
            img_u8,
            txt,
            (10, max(18, h_img - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.38, min(0.65, img_u8.shape[1] / 900.0)),
            (235, 240, 250),
            1,
            cv2.LINE_AA,
        )
        return (img_u8.astype(np.float32) / np.float32(255.0))

    if kind == "SER":
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = np.empty((tot, seq.metadata.height, seq.metadata.width, 3), dtype=np.uint16)
        for k, idx in enumerate(indices):
            fr = _stamp_frame(seq.get_frame(idx), k, idx)
            frames[k] = np.round(np.clip(fr, 0.0, 1.0) * 65535.0).astype(np.uint16)
            if progress_cb:
                progress_cb(k + 1, tot)
        return write_ser(
            out,
            frames,
            color_id=SerColorID.RGB,
            pixel_depth=16,
            instrument=seq.metadata.sensor,
            telescope=seq.metadata.telescope,
        )

    if kind in ("AVI", "AVI_RAW"):
        out.parent.mkdir(parents=True, exist_ok=True)
        fourcc = 0 if kind == "AVI_RAW" else cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(out), fourcc, rate, (seq.metadata.width, seq.metadata.height), True)
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open AVI writer for {out}")
        try:
            for k, idx in enumerate(indices):
                fr = _stamp_frame(seq.get_frame(idx), k, idx)
                bgr = np.round(np.clip(fr[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
                writer.write(bgr)
                if progress_cb:
                    progress_cb(k + 1, tot)
        finally:
            writer.release()
        return out

    # Folder image sequence (TIFF / PNG / FITS)
    out.mkdir(parents=True, exist_ok=True)
    ext = {"PNG": ".png", "FITS": ".fits", "FIT": ".fits"}.get(kind, ".tiff")
    stem = Path(seq.metadata.name).stem or "frame"
    for k, idx in enumerate(indices):
        fr = _stamp_frame(seq.get_frame(idx), k, idx)
        export_image(out / f"{stem}_{k:05d}{ext}", fr, bit_depth=16, metadata=seq.metadata)
        if progress_cb:
            progress_cb(k + 1, tot)
    return out
