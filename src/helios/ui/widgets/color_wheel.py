"""Studio-grade interactive luminance-neutral RGB Color Balance Wheel."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QWidget


def _build_wheel_pixmap(size_px: int) -> QPixmap:
    """Build a smooth anti-aliased HSV/sRGB color wheel with rich studio saturation."""
    yy, xx = np.mgrid[0:size_px, 0:size_px].astype(np.float32)
    c = (size_px - 1) * 0.5
    rad = c - 6.0
    dx = (xx - c) / max(1.0, rad)
    dy = (yy - c) / max(1.0, rad)
    r = np.hypot(dx, dy)
    ang = np.arctan2(-dy, dx)  # 0=right(R), 120°=G, 240°=B
    hue = (ang / (2.0 * math.pi)) % 1.0
    sat = np.clip(r, 0.0, 1.0) ** 0.88

    h6 = hue * 6.0
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    v = 0.28 + 0.62 * (np.clip(r, 0.0, 1.0) ** 0.72)
    p = v * (1.0 - sat * 0.90)
    q = v * (1.0 - f * sat * 0.90)
    t = v * (1.0 - (1.0 - f) * sat * 0.90)

    rgb = np.zeros((size_px, size_px, 3), dtype=np.float32)
    for k, (rc, gc, bc) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = hi == k
        rgb[m, 0] = rc[m]
        rgb[m, 1] = gc[m]
        rgb[m, 2] = bc[m]

    # Smooth subtle neutral center glow
    center_blend = np.exp(-(r * r) * 9.5)[..., None]
    rgb = rgb * (1.0 - 0.55 * center_blend) + 0.19 * (0.55 * center_blend)

    # Anti-aliased outer circular edge (1.5 px feather)
    aa = np.clip((1.0 - r) * rad / 1.5, 0.0, 1.0)
    rgba = np.empty((size_px, size_px, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = np.clip(aa * 255.0, 0.0, 255.0).astype(np.uint8)
    qimg = QImage(rgba.data, size_px, size_px, size_px * 4, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimg)


def _sample_puck_color(ux: float, uy: float) -> QColor:
    """Return a clean tinted sRGB QColor corresponding to wheel coordinate (ux, uy)."""
    r = min(1.0, math.hypot(ux, uy))
    if r < 0.04:
        return QColor("#EEF2F8")
    ang = math.atan2(uy, ux)
    hue = (ang / (2.0 * math.pi)) % 1.0
    col = QColor.fromHsvF(hue, min(1.0, r * 0.85), 0.98)
    return col


class ColorBalanceWheel(QWidget):
    """Interactive luminance-neutral RGB color wheel synced bidirectionally with R/G/B gains."""

    gainsChanged = Signal(float, float, float)

    def __init__(self, diameter: int = 122, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._diam = int(diameter)
        self.setFixedSize(self._diam + 10, self._diam + 10)
        self._wheel_pm = _build_wheel_pixmap(self._diam * 2)
        self._wheel_pm.setDevicePixelRatio(2.0)
        self._ux = 0.0
        self._uy = 0.0
        self._dragging = False
        self._hovering = False
        self._last_anchor_pos: QPointF | None = None
        self._last_anchor_u: tuple[float, float] = (0.0, 0.0)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip(
            "Drag puck to balance RGB tint • Hold Shift for 0.25× fine control\n"
            "Double-click or right-click to reset neutral"
        )

    def set_gains(self, rg: float, gg: float, bg: float) -> None:
        # Inverse projection of luminance-neutral RGB gains onto unit wheel (R at 0°, G at 120°, B at 240°)
        dr = float(rg) - 1.0
        dg = float(gg) - 1.0
        db = float(bg) - 1.0
        ux = (dr - 0.5 * dg - 0.5 * db) * 2.1
        uy = (0.866 * dg - 0.866 * db) * 2.1
        mag = math.hypot(ux, uy)
        if mag > 0.94:
            ux *= 0.94 / mag
            uy *= 0.94 / mag
        self._ux = ux
        self._uy = uy
        self.update()

    def _to_gains(self) -> tuple[float, float, float]:
        dr = 0.36 * self._ux
        dg = 0.36 * (-0.5 * self._ux + 0.866 * self._uy)
        db = 0.36 * (-0.5 * self._ux - 0.866 * self._uy)
        rg = float(np.clip(1.0 + dr, 0.50, 1.80))
        gg = float(np.clip(1.0 + dg, 0.50, 1.80))
        bg = float(np.clip(1.0 + db, 0.50, 1.80))
        lum = 0.2126 * rg + 0.7152 * gg + 0.0722 * bg
        if lum > 1e-4:
            rg = float(np.clip(rg / lum, 0.50, 1.80))
            gg = float(np.clip(gg / lum, 0.50, 1.80))
            bg = float(np.clip(bg / lum, 0.50, 1.80))
        return round(rg, 3), round(gg, 3), round(bg, 3)

    def _clamp_emit(self, ux: float, uy: float) -> None:
        mag = math.hypot(ux, uy)
        if mag > 0.94:
            ux *= 0.94 / mag
            uy *= 0.94 / mag
        self._ux = ux
        self._uy = uy
        self.update()
        self.gainsChanged.emit(*self._to_gains())

    def _update_pos(self, pos: QPointF, fine: bool = False) -> None:
        cx, cy = self.width() * 0.5, self.height() * 0.5
        rad = (self._diam * 0.5) - 6.0
        if fine and self._last_anchor_pos is not None:
            dux = ((pos.x() - self._last_anchor_pos.x()) / max(1.0, rad)) * 0.25
            duy = (-(pos.y() - self._last_anchor_pos.y()) / max(1.0, rad)) * 0.25
            self._clamp_emit(self._last_anchor_u[0] + dux, self._last_anchor_u[1] + duy)
            return
        ux = (pos.x() - cx) / max(1.0, rad)
        uy = -(pos.y() - cy) / max(1.0, rad)
        self._last_anchor_pos = pos
        self._last_anchor_u = (ux, uy)
        self._clamp_emit(ux, uy)

    def enterEvent(self, event) -> None:
        self._hovering = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hovering = False
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self._clamp_emit(0.0, 0.0)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_anchor_pos = event.position()
            self._last_anchor_u = (self._ux, self._uy)
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._update_pos(event.position(), fine=fine)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._update_pos(event.position(), fine=fine)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False
        self._last_anchor_pos = None
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self._clamp_emit(0.0, 0.0)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() * 0.5, self.height() * 0.5
        r = self._diam * 0.5
        pr = r - 6.0

        # Outer recessed bezel ring
        p.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        p.setBrush(QColor("#10141D"))
        p.drawEllipse(QPointF(cx, cy), r + 1.5, r + 1.5)

        # Color disc
        p.drawPixmap(QRectF(cx - r, cy - r, self._diam, self._diam), self._wheel_pm, QRectF(self._wheel_pm.rect()))

        # Subtle concentric saturation guide rings (25%, 50%, 75%)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for frac in (0.28, 0.56, 0.84):
            p.setPen(QPen(QColor(255, 255, 255, 22 if frac != 0.56 else 32), 0.9))
            p.drawEllipse(QPointF(cx, cy), pr * frac, pr * frac)

        # Subtle 3-axis hairline crosshairs (R/G/B)
        p.setPen(QPen(QColor(255, 255, 255, 26), 0.9))
        for deg in (0, 60, 120):
            a = math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            p.drawLine(QPointF(cx - ca * pr, cy + sa * pr), QPointF(cx + ca * pr, cy - sa * pr))

        # Colored micro-ticks around bezel (R, Y, G, C, B, M)
        ticks = (
            (0, "#F87171"), (60, "#FBBF24"), (120, "#4ADE80"),
            (180, "#38BDF8"), (240, "#60A5FA"), (300, "#E879F9"),
        )
        for deg, hex_c in ticks:
            a = math.radians(deg)
            tx = cx + math.cos(a) * (r + 1.5)
            ty = cy - math.sin(a) * (r + 1.5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(hex_c))
            p.drawEllipse(QPointF(tx, ty), 2.1, 2.1)

        # Neutral inner crosshair dot
        p.setPen(QPen(QColor(255, 255, 255, 85), 1.0))
        p.drawLine(QPointF(cx - 4.5, cy), QPointF(cx + 4.5, cy))
        p.drawLine(QPointF(cx, cy - 4.5), QPointF(cx, cy + 4.5))

        # Live tinted vector line & glowing draggable puck
        px = cx + self._ux * pr
        py = cy - self._uy * pr
        puck_col = _sample_puck_color(self._ux, self._uy)
        if math.hypot(self._ux, self._uy) > 0.03:
            vec_col = QColor(puck_col)
            vec_col.setAlpha(155)
            p.setPen(QPen(vec_col, 1.4))
            p.drawLine(QPointF(cx, cy), QPointF(px, py))

        # Hover / active halo glow
        if self._dragging or self._hovering:
            halo = QRadialGradient(QPointF(px, py), 12.0 if self._dragging else 9.5)
            hc = QColor(puck_col)
            hc.setAlpha(120 if self._dragging else 75)
            halo.setColorAt(0.0, hc)
            halo.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo)
            p.drawEllipse(QPointF(px, py), 12.0 if self._dragging else 9.5, 12.0 if self._dragging else 9.5)

        p.setPen(QPen(QColor("#0B0E15"), 1.8))
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(px, py), 5.8, 5.8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(puck_col)
        p.drawEllipse(QPointF(px, py), 3.4, 3.4)

        # Subtle numeric readout pill while dragging
        if self._dragging:
            rg, gg, bg = self._to_gains()
            txt = f"R{rg:.2f} G{gg:.2f} B{bg:.2f}"
            p.setFont(QFont("Menlo", 8))
            pill_w = min(self.width() - 4, 102)
            pill_r = QRectF(cx - pill_w * 0.5, 4.0, pill_w, 15.0)
            p.setPen(QPen(QColor(255, 255, 255, 36), 0.8))
            p.setBrush(QColor(11, 15, 22, 215))
            p.drawRoundedRect(pill_r, 4.5, 4.5)
            p.setPen(QColor("#EEF1F6"))
            p.drawText(pill_r, Qt.AlignmentFlag.AlignCenter, txt)
