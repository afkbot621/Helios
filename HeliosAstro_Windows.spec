# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building standalone Windows Helios executable."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "src" / "helios" / "ui" / "assets"), "helios/ui/assets"),
]
fast_dll = ROOT / "src" / "helios" / "engine" / "_fast_kernels.dll"
binaries = [(str(fast_dll), "helios/engine")] if fast_dll.exists() else []
try:
    binaries += collect_dynamic_libs("rawpy")
except Exception:
    pass
datas += collect_data_files("skimage")
datas += copy_metadata("scikit-image")

hiddenimports = (
    collect_submodules("skimage.registration", on_error="ignore")
    + [
        "scipy.interpolate",
        "scipy.signal",
        "scipy.ndimage",
        "scipy.fft",
        "scipy.spatial",
        "tifffile",
        "cv2",
        "rawpy",
        "imageio",
        "PySide6.QtSvg",
    ]
)

excludes = [
    "numba",
    "llvmlite",
    "matplotlib",
    "tkinter",
    "pytest",
    "IPython",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "astropy.visualization",
]

ico = ROOT / "build" / "Helios.ico"
a = Analysis(
    [str(ROOT / "src" / "helios" / "app.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(ROOT / "hooks")],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Helios",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ico) if ico.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Helios",
)
