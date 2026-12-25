#!/usr/bin/env bash
# Build a real standalone Debian/Ubuntu/Mint/Pop!_OS .deb package from dist/helios/
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${1:-$ROOT_DIR/dist/helios}"
OUT_DIR="${2:-$ROOT_DIR/dist_linux_pkgs}"
VERSION="${VERSION:-0.2.0}"
ARCH="${DEB_ARCH:-amd64}"

if [ ! -x "$DIST_DIR/helios" ]; then
  echo "ERROR: Standalone binary not found at $DIST_DIR/helios" >&2
  exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

PKG_ROOT="$STAGE/helios_${VERSION}_${ARCH}"
mkdir -p \
  "$PKG_ROOT/DEBIAN" \
  "$PKG_ROOT/opt/helios" \
  "$PKG_ROOT/usr/bin" \
  "$PKG_ROOT/usr/share/applications" \
  "$PKG_ROOT/usr/share/icons/hicolor/scalable/apps" \
  "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps" \
  "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps" \
  "$OUT_DIR"

cp -a "$DIST_DIR/." "$PKG_ROOT/opt/helios/"
chmod 0755 "$PKG_ROOT/opt/helios/helios"
ln -s /opt/helios/helios "$PKG_ROOT/usr/bin/helios"

cat > "$PKG_ROOT/usr/share/applications/helios.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Helios
GenericName=Planetary Astrophotography Studio
Comment=Planetary, lunar, and solar lucky-imaging studio
Exec=/usr/bin/helios %F
Icon=helios
Categories=Graphics;Science;Astronomy;Photography;
Terminal=false
StartupWMClass=Helios
EOF
chmod 0644 "$PKG_ROOT/usr/share/applications/helios.desktop"

cp "$ROOT_DIR/src/helios/ui/assets/helios-astro.svg" "$PKG_ROOT/usr/share/icons/hicolor/scalable/apps/helios.svg"
cp "$ROOT_DIR/src/helios/ui/assets/helios-astro.png" "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps/helios.png"
if [ -f "$ROOT_DIR/docs/images/helios_logo.png" ]; then
  cp "$ROOT_DIR/docs/images/helios_logo.png" "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps/helios.png"
fi
chmod 0644 \
  "$PKG_ROOT/usr/share/icons/hicolor/scalable/apps/helios.svg" \
  "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps/helios.png"
[ -f "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps/helios.png" ] && chmod 0644 "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps/helios.png"

INSTALLED_KB="$(du -sk "$PKG_ROOT/opt/helios" | awk '{print $1}')"

cat > "$PKG_ROOT/DEBIAN/control" <<EOF
Package: helios
Version: ${VERSION}
Section: science
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: Helios Contributors <noreply@example.com>
Homepage: https://github.com/afkbot621/helios
Depends: libgl1, libegl1, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0, libxcb-shape0, libxcb-xfixes0, libxcb-xinerama0, libdbus-1-3, libglib2.0-0t64 | libglib2.0-0, libfontconfig1, libx11-6, libsm6, libice6
Description: Planetary, lunar, and solar lucky-imaging studio
 Helios is a standalone 32-bit float astrophotography darkroom featuring
 multi-AP stacking, Drizzle, edge-aware BayesShrink wavelets, RL-TV
 deconvolution, sub-pixel RGB alignment, and native -O3 C kernels.
EOF

cat > "$PKG_ROOT/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postinst"

cat > "$PKG_ROOT/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postrm"

OUT_DEB="$OUT_DIR/helios_${VERSION}_${ARCH}.deb"
rm -f "$OUT_DEB"
dpkg-deb --build --root-owner-group -Zxz "$PKG_ROOT" "$OUT_DEB"
echo "[DEB] Built $OUT_DEB ($(du -h "$OUT_DEB" | awk '{print $1}'))"
