#!/usr/bin/env bash
# Build a single-file portable AppImage from dist/helios/ (works across nearly all Linux distros)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${1:-$ROOT_DIR/dist/helios}"
OUT_DIR="${2:-$ROOT_DIR/dist_linux_pkgs}"
VERSION="${VERSION:-0.2.0}"
ARCH="x86_64"

if [ ! -x "$DIST_DIR/helios" ]; then
  echo "ERROR: Standalone binary not found at $DIST_DIR/helios" >&2
  exit 1
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
APPDIR="$WORK/Helios.AppDir"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/icons/hicolor/256x256/apps" "$OUT_DIR"

cp -a "$DIST_DIR/." "$APPDIR/usr/bin/"
chmod 0755 "$APPDIR/usr/bin/helios"

cp "$ROOT_DIR/src/helios/ui/assets/helios-astro.png" "$APPDIR/helios.png"
cp "$ROOT_DIR/src/helios/ui/assets/helios-astro.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/helios.png"
ln -s helios.png "$APPDIR/.DirIcon"

cat > "$APPDIR/helios.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Helios
Comment=Planetary, lunar, and solar lucky-imaging studio
Exec=helios %F
Icon=helios
Categories=Graphics;Science;Astronomy;Photography;
Terminal=false
EOF

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/helios" "$@"
EOF
chmod 0755 "$APPDIR/AppRun"

APPIMAGETOOL="${APPIMAGETOOL:-$WORK/appimagetool}"
if [ ! -x "$APPIMAGETOOL" ]; then
  curl -fL --retry 3 -o "$APPIMAGETOOL" \
    "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
  chmod +x "$APPIMAGETOOL"
fi

OUT_AI="$OUT_DIR/Helios-${VERSION}-${ARCH}.AppImage"
rm -f "$OUT_AI"
ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$OUT_AI"
chmod +x "$OUT_AI"
echo "[AppImage] Built $OUT_AI ($(du -h "$OUT_AI" | awk '{print $1}'))"
