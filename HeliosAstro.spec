# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building standalone macOS Helios.app."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "src" / "helios" / "ui" / "assets"), "helios/ui/assets"),
]
fast_so = ROOT / "src" / "helios" / "engine" / "_fast_kernels.so"
binaries = [(str(fast_so), "helios/engine")] if fast_so.exists() else []
binaries += collect_dynamic_libs("rawpy")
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
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "build" / "Helios.icns"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Helios",
)

app = BUNDLE(
    coll,
    name="Helios.app",
    icon=str(ROOT / "build" / "Helios.icns"),
    bundle_identifier="com.heliosastro.studio",
    info_plist={
        "CFBundleName": "Helios",
        "CFBundleDisplayName": "Helios",
        "CFBundleShortVersionString": "0.2.0",
        "CFBundleVersion": "0.2.0",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "11.0",
        "LSApplicationCategoryType": "public.app-category.photography",
        "NSPrincipalClass": "NSApplication",
    },
)
