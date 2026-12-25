"""Crisp vector SVG icon factory and pure transparent Blue Planet brand emblem."""

from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

_SVGS = {
    "pan": '<path d="M12 3v18M3 12h18M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3" stroke="{c}" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
    "roi": '<path d="M6 3v15h15M3 6h15v15" stroke="{c}" stroke-width="1.6" fill="none" stroke-linecap="round"/>',
    "anchor": '<rect x="5" y="5" width="14" height="14" rx="1.5" stroke="{c}" stroke-width="1.6" fill="none"/><circle cx="12" cy="12" r="2" fill="{c}"/>',
    "ap_edit": '<rect x="4.5" y="4.5" width="15" height="15" rx="2" stroke="{c}" stroke-width="1.5" fill="none"/><path d="M12 8.5v7M8.5 12h7" stroke="{c}" stroke-width="1.7" stroke-linecap="round"/>',
    "grid": '<path d="M4 9h16M4 15h16M9 4v16M15 4v16" stroke="{c}" stroke-width="1.5" fill="none" stroke-linecap="round"/><rect x="4" y="4" width="16" height="16" rx="1.5" stroke="{c}" stroke-width="1.5" fill="none"/>',
    "measure": '<path d="M4 17L17 4l3 3L7 20zM10 11l2 2M13 8l2 2M7 14l2 2" stroke="{c}" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
    "split": '<rect x="3.5" y="4.5" width="17" height="15" rx="2" stroke="{c}" stroke-width="1.5" fill="none"/><path d="M12 3v18M8 10l-2 2 2 2M16 10l2 2-2 2" stroke="{c}" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
    "zoom_fit": '<path d="M4 9V5a1 1 0 011-1h4M15 4h4a1 1 0 011 1v4M20 15v4a1 1 0 01-1 1h-4M9 20H5a1 1 0 01-1-1v-4" stroke="{c}" stroke-width="1.6" fill="none" stroke-linecap="round"/>',
    "zoom_100": '<rect x="3.5" y="5.5" width="17" height="13" rx="2" stroke="{c}" stroke-width="1.5" fill="none"/><path d="M8.5 9.5v5M12 10.5v.01M12 13.5v.01M15.5 9.5v5" stroke="{c}" stroke-width="1.7" stroke-linecap="round"/>',
    "clear": '<path d="M5 5l14 14M19 5L5 19" stroke="{c}" stroke-width="1.7" fill="none" stroke-linecap="round"/>',
    "open": '<path d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V7z" stroke="{c}" stroke-width="1.6" fill="none"/>',
    "export": '<path d="M12 15V4M8 8l4-4 4 4M4 15v3a2 2 0 002 2h12a2 2 0 002-2v-3" stroke="{c}" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
    "play": '<path d="M7.5 5.2l11.5 6.8-11.5 6.8V5.2z" stroke="{c}" stroke-width="1.2" stroke-linejoin="round" fill="{c}"/>',
    "pause": '<rect x="6.5" y="5.5" width="3.8" height="13" rx="1.2" fill="{c}"/><rect x="13.7" y="5.5" width="3.8" height="13" rx="1.2" fill="{c}"/>',
    "prev": '<path d="M17.5 6.2L10 12l7.5 5.8V6.2z" stroke="{c}" stroke-width="1.2" stroke-linejoin="round" fill="{c}"/><rect x="6" y="6" width="2.2" height="12" rx="1" fill="{c}"/>',
    "next": '<path d="M6.5 6.2L14 12l-7.5 5.8V6.2z" stroke="{c}" stroke-width="1.2" stroke-linejoin="round" fill="{c}"/><rect x="15.8" y="6" width="2.2" height="12" rx="1" fill="{c}"/>',
    "ai": '<circle cx="12" cy="12" r="7.5" stroke="{c}" stroke-width="1.5" fill="none"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3" stroke="{c}" stroke-width="1.5" stroke-linecap="round"/><circle cx="12" cy="12" r="2.2" fill="{c}"/>',
    "snapshot": '<path d="M4 7a2 2 0 012-2h3l1.5-2h3L15 5h3a2 2 0 012 2v11a2 2 0 01-2 2H6a2 2 0 01-2-2V7z" stroke="{c}" stroke-width="1.5" fill="none"/><circle cx="12" cy="12.5" r="3.2" stroke="{c}" stroke-width="1.5" fill="none"/>',
    "reset": '<path d="M4 12a8 8 0 102.3-5.6L4 8.5M4 4v4.5h4.5" stroke="{c}" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
    "sidebar": '<rect x="3.5" y="4.5" width="17" height="15" rx="2" stroke="{c}" stroke-width="1.5" fill="none"/><path d="M15 4.5v15" stroke="{c}" stroke-width="1.5"/>',
    "undo": '<path d="M9.5 13.5L4.5 8.5l5-5" stroke="{c}" stroke-width="1.75" fill="none" stroke-linecap="round" stroke-linejoin="round"/><path d="M5 8.5h9.5a5.5 5.5 0 010 11H11" stroke="{c}" stroke-width="1.7" fill="none" stroke-linecap="round"/>',
    "redo": '<path d="M14.5 13.5l5-5-5-5" stroke="{c}" stroke-width="1.75" fill="none" stroke-linecap="round" stroke-linejoin="round"/><path d="M19 8.5H9.5a5.5 5.5 0 000 11H13" stroke="{c}" stroke-width="1.7" fill="none" stroke-linecap="round"/>',
    "chevron_down": '<path d="M6.5 9.2L12 14.8l5.5-5.6" stroke="{c}" stroke-width="2.0" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
    "chevron_right": '<path d="M9.2 6.5L14.8 12l-5.6 5.5" stroke="{c}" stroke-width="2.0" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
}

# Minimalist geometric Saturn (smooth steel-blue sphere + crisp single ring with clean negative-space gap)
_PLANET_BRAND_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="sphereGrad" x1="18%" y1="16%" x2="84%" y2="86%">
      <stop offset="0%" stop-color="#9AC1F7"/>
      <stop offset="48%" stop-color="#5382C7"/>
      <stop offset="100%" stop-color="#28467A"/>
    </linearGradient>
    <linearGradient id="ringFrontGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#5E89C8"/>
      <stop offset="50%" stop-color="#CFE2FF"/>
      <stop offset="100%" stop-color="#5E89C8"/>
    </linearGradient>
    <mask id="sphereGapMask">
      <rect width="64" height="64" fill="#FFFFFF"/>
      <g transform="rotate(-24 32 32)">
        <path d="M 5.5 32 A 26.5 7.4 0 0 0 58.5 32" fill="none" stroke="#000000" stroke-width="6.4" stroke-linecap="round"/>
      </g>
    </mask>
  </defs>
  <!-- Back half of single ring behind sphere -->
  <g transform="rotate(-24 32 32)">
    <path d="M 5.5 32 A 26.5 7.4 0 0 1 58.5 32" fill="none" stroke="#4D74B0" stroke-opacity="0.72" stroke-width="3.2" stroke-linecap="round"/>
  </g>
  <!-- Smooth matte-satin sphere with clean front-ring knockout gap -->
  <circle cx="32" cy="32" r="14.6" fill="url(#sphereGrad)" mask="url(#sphereGapMask)"/>
  <!-- Front half of single ring sweeping across sphere -->
  <g transform="rotate(-24 32 32)">
    <path d="M 5.5 32 A 26.5 7.4 0 0 0 58.5 32" fill="none" stroke="url(#ringFrontGrad)" stroke-width="3.3" stroke-linecap="round"/>
  </g>
</svg>"""


def ensure_chevron_asset() -> str:
    """Write crisp vector chevron SVG to disk for QComboBox & menu QSS styling."""
    stroke = "#C6CDD9"
    fname = "chevron_down.svg"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
        f'<path d="M4.2 6.0L8 9.8l3.8-3.8" stroke="{stroke}" stroke-width="1.85" fill="none" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    p = _ASSETS_DIR / fname
    try:
        if p.exists() and p.read_text(encoding="utf-8") == svg:
            return p.as_posix()
        _ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        p.write_text(svg, encoding="utf-8")
        return p.as_posix()
    except OSError:
        if p.exists():
            return p.as_posix()
        fb = Path(tempfile.gettempdir()) / f"helios_{fname}"
        if not fb.exists() or fb.read_text(encoding="utf-8") != svg:
            fb.write_text(svg, encoding="utf-8")
        return fb.as_posix()


def make_brand_pixmap(size: int = 30) -> QPixmap:
    """Render the transparent Blue Planet brand emblem at 2x HiDPI."""
    renderer = QSvgRenderer(QByteArray(_PLANET_BRAND_SVG.encode("utf-8")))
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    pm.setDevicePixelRatio(2.0)
    return pm


def make_icon(name: str, color: str = "#CBD5E1", size: int = 20) -> QIcon:
    """Render a crisp HiDPI vector icon from inline SVG."""
    body = _SVGS.get(name, _SVGS["ai"]).format(c=color)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)
