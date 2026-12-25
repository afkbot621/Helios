#!/usr/bin/env bash
# Build a real standalone Fedora / RHEL / openSUSE / AlmaLinux .rpm package from dist/helios/
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${1:-$ROOT_DIR/dist/helios}"
OUT_DIR="${2:-$ROOT_DIR/dist_linux_pkgs}"
VERSION="${VERSION:-0.2.0}"
RELEASE="${RELEASE:-1}"
RPM_ARCH="${RPM_ARCH:-x86_64}"

if [ ! -x "$DIST_DIR/helios" ]; then
  echo "ERROR: Standalone binary not found at $DIST_DIR/helios" >&2
  exit 1
fi

RPMTOP="$(mktemp -d)"
trap 'rm -rf "$RPMTOP"' EXIT
mkdir -p "$RPMTOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS} "$OUT_DIR"

# Stage tarball for clean rpmbuild %setup
STAGE_APP="$(mktemp -d)"
trap 'rm -rf "$RPMTOP" "$STAGE_APP"' EXIT
mkdir -p "$STAGE_APP/helios-${VERSION}"
cp -a "$DIST_DIR/." "$STAGE_APP/helios-${VERSION}/"
tar -C "$STAGE_APP" -czf "$RPMTOP/SOURCES/helios-${VERSION}.tar.gz" "helios-${VERSION}"

cp "$ROOT_DIR/src/helios/ui/assets/helios-astro.svg" "$RPMTOP/SOURCES/helios.svg"
cp "$ROOT_DIR/src/helios/ui/assets/helios-astro.png" "$RPMTOP/SOURCES/helios-256.png"
[ -f "$ROOT_DIR/docs/images/helios_logo.png" ] && cp "$ROOT_DIR/docs/images/helios_logo.png" "$RPMTOP/SOURCES/helios-512.png" || true

cat > "$RPMTOP/SOURCES/helios.desktop" <<'EOF'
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

cat > "$RPMTOP/SPECS/helios.spec" <<EOF
%global __brp_check_rpaths %{nil}
%global __brp_strip %{nil}
%global __brp_strip_comment_note %{nil}
%global __brp_strip_static_archive %{nil}
%global _build_id_links none
%global debug_package %{nil}

Name:           helios
Version:        ${VERSION}
Release:        ${RELEASE}
Summary:        Planetary, lunar, and solar lucky-imaging studio
License:        MIT
Source0:        helios-${VERSION}.tar.gz
Source1:        helios.desktop
Source2:        helios.svg
Source3:        helios-256.png
BuildArch:      ${RPM_ARCH}
AutoReqProv:    no
Requires:       mesa-libGL, mesa-libEGL, libxkbcommon, libxkbcommon-x11, xcb-util-cursor, dbus-libs, glib2, fontconfig, libX11

%description
Helios is a standalone 32-bit float astrophotography darkroom featuring
multi-AP stacking, Drizzle, edge-aware BayesShrink wavelets, RL-TV
deconvolution, sub-pixel RGB alignment, and native -O3 C kernels.

%prep
%setup -q

%build

%install
rm -rf %{buildroot}
mkdir -p %{buildroot}/opt/helios
mkdir -p %{buildroot}/usr/bin
mkdir -p %{buildroot}/usr/share/applications
mkdir -p %{buildroot}/usr/share/icons/hicolor/scalable/apps
mkdir -p %{buildroot}/usr/share/icons/hicolor/256x256/apps
cp -a ./* %{buildroot}/opt/helios/
chmod 0755 %{buildroot}/opt/helios/helios
ln -s /opt/helios/helios %{buildroot}/usr/bin/helios
install -m 0644 %{SOURCE1} %{buildroot}/usr/share/applications/helios.desktop
install -m 0644 %{SOURCE2} %{buildroot}/usr/share/icons/hicolor/scalable/apps/helios.svg
install -m 0644 %{SOURCE3} %{buildroot}/usr/share/icons/hicolor/256x256/apps/helios.png

%post
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q /usr/share/applications || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true

%postun
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q /usr/share/applications || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true

%files
/opt/helios
/usr/bin/helios
/usr/share/applications/helios.desktop
/usr/share/icons/hicolor/scalable/apps/helios.svg
/usr/share/icons/hicolor/256x256/apps/helios.png
EOF

rpmbuild --define "_topdir $RPMTOP" --define "_binary_payload w2.xzdio" -bb "$RPMTOP/SPECS/helios.spec"
BUILT="$(find "$RPMTOP/RPMS" -name '*.rpm' | head -n 1)"
OUT_RPM="$OUT_DIR/helios-${VERSION}-${RELEASE}.${RPM_ARCH}.rpm"
cp "$BUILT" "$OUT_RPM"
echo "[RPM] Built $OUT_RPM ($(du -h "$OUT_RPM" | awk '{print $1}'))"
