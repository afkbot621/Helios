"""Pure-Python Debian (.deb) packager producing strict `man 5 deb` archives on any OS.

Produces a byte-exact Debian archive (`!<arch>\\n` with `debian-binary`,
`control.tar.gz`, and `data.tar.gz`, root:root ownership, MD5 checksums,
freedesktop `.desktop` entry, and hicolor icons) compatible with `dpkg` / `apt`.

When given a frozen PyInstaller directory (`dist/helios`), it builds a 100%
self-contained `.deb`. When given the portable source tree + compiled ELF
`_fast_kernels.so`, it installs `/opt/helios` plus a `/usr/bin/helios` launcher
that creates an isolated `~/.local/share/helios/venv` automatically on first run.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import tarfile
import time
from pathlib import Path

DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=Helios
GenericName=Planetary Astrophotography Studio
Comment=Planetary, lunar, and solar lucky-imaging studio
Exec=/usr/bin/helios %F
Icon=helios
Categories=Graphics;Science;Astronomy;Photography;
Terminal=false
StartupWMClass=Helios
"""

POSTINST = """#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
exit 0
"""

POSTRM = POSTINST

VENV_LAUNCHER = """#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/helios"
VENV_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/helios/venv"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[Helios] First launch: creating isolated Python environment at $VENV_DIR ..."
  mkdir -p "$(dirname "$VENV_DIR")"
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install -r "$APP_DIR/requirements.txt"
fi

export PYTHONPATH="$APP_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$VENV_DIR/bin/python" -m helios.app "$@"
"""


def _ar_entry(name: str, data: bytes, mtime: int) -> bytes:
    """Encode a single GNU/Debian `ar` archive member with 2-byte alignment."""
    if len(name) > 16:
        raise ValueError(f"ar member name too long: {name}")
    header = (
        f"{name:<16}"
        f"{mtime:<12}"
        f"{0:<6}"
        f"{0:<6}"
        f"{'100644':<8}"
        f"{len(data):<10}"
        "`\n"
    ).encode("ascii")
    assert len(header) == 60
    pad = b"\n" if len(data) % 2 == 1 else b""
    return header + data + pad


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int, mtime: int) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mtime = mtime
    tf.addfile(info, io.BytesIO(data))


def _add_dir(tf: tarfile.TarFile, arcname: str, mtime: int, mode: int = 0o755) -> None:
    info = tarfile.TarInfo(name=arcname.rstrip("/") + "/")
    info.type = tarfile.DIRTYPE
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mtime = mtime
    tf.addfile(info)


def _add_symlink(tf: tarfile.TarFile, arcname: str, target: str, mtime: int) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.type = tarfile.SYMTYPE
    info.linkname = target
    info.mode = 0o777
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mtime = mtime
    tf.addfile(info)


def _gz_bytes(raw: bytes, mtime: int) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=mtime) as gz:
        gz.write(raw)
    return buf.getvalue()


def build_deb(src_dir: Path, out_deb: Path, version: str, arch: str, repo_root: Path) -> None:
    mtime = int(time.time())
    frozen = (src_dir / "helios").is_file()
    data_raw = io.BytesIO()
    md5_lines: list[str] = []
    total_bytes = 0
    seen_dirs: set[str] = set()

    def ensure_dirs(tf: tarfile.TarFile, rel_path: str) -> None:
        parts = rel_path.strip("./").split("/")[:-1]
        cur = "."
        for part in parts:
            cur = f"{cur}/{part}"
            if cur not in seen_dirs:
                seen_dirs.add(cur)
                _add_dir(tf, cur, mtime)

    with tarfile.open(fileobj=data_raw, mode="w", format=tarfile.USTAR_FORMAT) as dtf:
        for base in ("./opt", "./opt/helios", "./usr", "./usr/bin", "./usr/share",
                     "./usr/share/applications", "./usr/share/icons", "./usr/share/icons/hicolor",
                     "./usr/share/icons/hicolor/scalable", "./usr/share/icons/hicolor/scalable/apps",
                     "./usr/share/icons/hicolor/256x256", "./usr/share/icons/hicolor/256x256/apps",
                     "./usr/share/icons/hicolor/512x512", "./usr/share/icons/hicolor/512x512/apps"):
            seen_dirs.add(base)
            _add_dir(dtf, base, mtime)

        # Copy payload tree into /opt/helios
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git", ".pytest_cache", ".venv"))
            rel_dir = Path(root).relative_to(src_dir)
            for fname in sorted(files):
                if fname.endswith((".pyc", ".pyo", ".DS_Store")):
                    continue
                fpath = Path(root) / fname
                rel = (rel_dir / fname).as_posix()
                arc = f"./opt/helios/{rel}"
                ensure_dirs(dtf, arc)
                raw = fpath.read_bytes()
                is_exec = os.access(fpath, os.X_OK) or fname in ("helios", "launch_linux.sh", "build_linux.sh") or fname.endswith(".so")
                mode = 0o755 if is_exec else 0o644
                _add_bytes(dtf, arc, raw, mode, mtime)
                md5 = hashlib.md5(raw).hexdigest()
                md5_lines.append(f"{md5}  opt/helios/{rel}")
                total_bytes += len(raw)

        # /usr/bin/helios
        if frozen:
            _add_symlink(dtf, "./usr/bin/helios", "/opt/helios/helios", mtime)
        else:
            launcher_bytes = VENV_LAUNCHER.encode("utf-8")
            _add_bytes(dtf, "./usr/bin/helios", launcher_bytes, 0o755, mtime)
            md5_lines.append(f"{hashlib.md5(launcher_bytes).hexdigest()}  usr/bin/helios")
            total_bytes += len(launcher_bytes)

        # Desktop entry + icons
        desk = DESKTOP_ENTRY.encode("utf-8")
        _add_bytes(dtf, "./usr/share/applications/helios.desktop", desk, 0o644, mtime)
        md5_lines.append(f"{hashlib.md5(desk).hexdigest()}  usr/share/applications/helios.desktop")

        icon_map = [
            (repo_root / "src/helios/ui/assets/helios-astro.svg", "./usr/share/icons/hicolor/scalable/apps/helios.svg"),
            (repo_root / "src/helios/ui/assets/helios-astro.png", "./usr/share/icons/hicolor/256x256/apps/helios.png"),
            (repo_root / "docs/images/helios_logo.png", "./usr/share/icons/hicolor/512x512/apps/helios.png"),
        ]
        for src_icon, arc_icon in icon_map:
            if src_icon.exists():
                ib = src_icon.read_bytes()
                _add_bytes(dtf, arc_icon, ib, 0o644, mtime)
                md5_lines.append(f"{hashlib.md5(ib).hexdigest()}  {arc_icon.lstrip('./')}")
                total_bytes += len(ib)

    installed_kb = max(1, (total_bytes + 1023) // 1024)
    deps = (
        "libgl1, libegl1, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, "
        "libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, "
        "libxcb-render-util0, libxcb-shape0, libxcb-xfixes0, libxcb-xinerama0, "
        "libdbus-1-3, libglib2.0-0t64 | libglib2.0-0, libfontconfig1, libx11-6, libsm6, libice6"
    )
    if not frozen:
        deps = "python3 (>= 3.9), python3-venv, python3-pip, " + deps

    control_txt = (
        f"Package: helios\n"
        f"Version: {version}\n"
        f"Section: science\n"
        f"Priority: optional\n"
        f"Architecture: {arch}\n"
        f"Installed-Size: {installed_kb}\n"
        f"Maintainer: Helios Contributors <noreply@example.com>\n"
        f"Homepage: https://github.com/afkbot621/helios\n"
        f"Depends: {deps}\n"
        f"Description: Planetary, lunar, and solar lucky-imaging studio\n"
        f" Helios is a 32-bit float astrophotography darkroom featuring multi-AP\n"
        f" stacking, Drizzle, edge-aware BayesShrink wavelets, RL-TV deconvolution,\n"
        f" sub-pixel RGB alignment, and 5 compiled -O3 native C kernels.\n"
        f" .\n"
        + (
            " This package contains the standalone frozen binary bundle.\n"
            if frozen
            else " On first launch /usr/bin/helios creates an isolated Python venv under\n"
                 " ~/.local/share/helios/venv automatically (no sudo needed at runtime).\n"
        )
    )

    ctrl_raw = io.BytesIO()
    with tarfile.open(fileobj=ctrl_raw, mode="w", format=tarfile.USTAR_FORMAT) as ctf:
        _add_dir(ctf, ".", mtime)
        _add_bytes(ctf, "./control", control_txt.encode("utf-8"), 0o644, mtime)
        _add_bytes(ctf, "./md5sums", ("\n".join(md5_lines) + "\n").encode("utf-8"), 0o644, mtime)
        _add_bytes(ctf, "./postinst", POSTINST.encode("utf-8"), 0o755, mtime)
        _add_bytes(ctf, "./postrm", POSTRM.encode("utf-8"), 0o755, mtime)

    deb_bin = b"2.0\n"
    ctrl_gz = _gz_bytes(ctrl_raw.getvalue(), mtime)
    data_gz = _gz_bytes(data_raw.getvalue(), mtime)

    out_deb.parent.mkdir(parents=True, exist_ok=True)
    archive = (
        b"!<arch>\n"
        + _ar_entry("debian-binary", deb_bin, mtime)
        + _ar_entry("control.tar.gz", ctrl_gz, mtime)
        + _ar_entry("data.tar.gz", data_gz, mtime)
    )
    out_deb.write_bytes(archive)
    print(f"DEB_BUILT {out_deb} bytes={len(archive)} mode={'frozen' if frozen else 'venv-launcher'} files={len(md5_lines)} installed_kb={installed_kb}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--version", default="0.2.0")
    ap.add_argument("--arch", default="amd64")
    args = ap.parse_args()
    build_deb(args.src, args.out, args.version, args.arch, args.repo)


if __name__ == "__main__":
    main()
