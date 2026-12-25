"""Optional native C acceleration loader (ctypes) with automatic pure-Python fallback."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import numpy as np

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    here = Path(__file__).resolve().parent
    for cand in (here / "_fast_kernels.so", here / "_fast_kernels.dylib", here / "_fast_kernels.dll"):
        if cand.exists():
            try:
                lib = ctypes.CDLL(str(cand))
                f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
                lib.atrous_3tap_f32.argtypes = [
                    f32p, f32p, f32p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_float, ctypes.c_float, ctypes.c_int,
                ]
                lib.atrous_3tap_f32.restype = None

                lib.drizzle_splat_f32.argtypes = [
                    f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ]
                lib.drizzle_splat_f32.restype = None

                lib.winsorized_stack_f32.argtypes = [
                    f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p,
                    ctypes.c_float, ctypes.c_float, f32p,
                ]
                lib.winsorized_stack_f32.restype = None

                if hasattr(lib, "atrous_5tap_f32"):
                    lib.atrous_5tap_f32.argtypes = [
                        f32p, f32p, f32p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                    ]
                    lib.atrous_5tap_f32.restype = None

                if hasattr(lib, "eaw_b3_f32"):
                    lib.eaw_b3_f32.argtypes = [
                        f32p, f32p, f32p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                    ]
                    lib.eaw_b3_f32.restype = None
                _LIB = lib
                break
            except OSError:
                _LIB = None
    return _LIB


def has_native_kernels() -> bool:
    return _load_lib() is not None


def native_atrous_3tap(src: np.ndarray, a: float, b: float, step: int) -> Optional[np.ndarray]:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32:
        return None
    arr = np.ascontiguousarray(src)
    if arr.ndim == 2:
        h, w = arr.shape
        ch = 1
    elif arr.ndim == 3:
        h, w, ch = arr.shape
    else:
        return None
    tmp = np.empty_like(arr)
    dst = np.empty_like(arr)
    lib.atrous_3tap_f32(arr, tmp, dst, int(h), int(w), int(ch), float(a), float(b), int(max(1, step)))
    return dst


def native_atrous_5tap(src: np.ndarray, k0: float, k1: float, k2: float, step: int) -> Optional[np.ndarray]:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not hasattr(lib, "atrous_5tap_f32"):
        return None
    arr = np.ascontiguousarray(src)
    if arr.ndim == 2:
        h, w = arr.shape
        ch = 1
    elif arr.ndim == 3:
        h, w, ch = arr.shape
    else:
        return None
    tmp = np.empty_like(arr)
    dst = np.empty_like(arr)
    lib.atrous_5tap_f32(
        arr, tmp, dst, int(h), int(w), int(ch),
        float(k0), float(k1), float(k2), int(max(1, step)),
    )
    return dst


def native_eaw_b3(src_luma: np.ndarray, step: int, inv_2sr2: float) -> Optional[np.ndarray]:
    lib = _load_lib()
    if lib is None or src_luma.dtype != np.float32 or src_luma.ndim != 2 or not hasattr(lib, "eaw_b3_f32"):
        return None
    arr = np.ascontiguousarray(src_luma)
    h, w = arr.shape
    tmp = np.empty_like(arr)
    dst = np.empty_like(arr)
    lib.eaw_b3_f32(arr, tmp, dst, int(h), int(w), int(max(1, step)), float(inv_2sr2))
    return dst


def native_drizzle_splat(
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
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    p = np.ascontiguousarray(patch, dtype=np.float32)
    if not accum.flags["C_CONTIGUOUS"] or not w_accum.flags["C_CONTIGUOUS"]:
        return False
    ph, pw, ch = p.shape
    ah, aw, _ = accum.shape
    lib.drizzle_splat_f32(
        p, int(ph), int(pw), int(ch),
        float(dx), float(dy), float(scale), float(pixfrac), float(weight),
        accum, w_accum, int(ah), int(aw), int(ox0), int(oy0),
    )
    return True


def native_winsorized_stack(
    patches: np.ndarray,
    weights: np.ndarray,
    sig_low: float,
    sig_high: float,
) -> Optional[np.ndarray]:
    lib = _load_lib()
    if lib is None or patches.ndim != 4:
        return None
    p = np.ascontiguousarray(patches, dtype=np.float32)
    w = np.ascontiguousarray(weights, dtype=np.float32)
    k, h, w_dim, ch = p.shape
    out = np.empty((h, w_dim, ch), dtype=np.float32)
    lib.winsorized_stack_f32(p, int(k), int(h * w_dim), int(ch), w, float(sig_low), float(sig_high), out)
    return out
