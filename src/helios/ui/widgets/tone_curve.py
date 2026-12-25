"""Interactive monotonic cubic-spline (PCHIP) Tone Curve editor widget."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from helios.engine.detect import to_luminance
from helios.engine.postprocess import apply_ghs_stretch, apply_mtf, build_tone_lut
from helios.ui.icons import make_icon
from helios.ui.theme import PALETTE

DEFAULT_CURVE_POINTS: List[Tuple[float, float]] = [(0.0, 0.0), (0.25, 0.25), (0.75, 0.75), (1.0, 1.0)]


class _ToneCurveCanvas(QWidget):
    curveChanged = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(152)
        self.setMouseTracking(True)
        self._points: List[Tuple[float, float]] = list(DEFAULT_CURVE_POINTS)
        self._ghost_luma: Optional[np.ndarray] = None
        self._drag_idx: Optional[int] = None
        self._hover_idx: Optional[int] = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def points(self) -> List[Tuple[float, float]]:
        return list(self._points)

    def set_points(self, pts: List[Tuple[float, float]]) -> None:
        self._points = list(pts)
        self.update()

    def set_ghost_histogram(self, rgb: Optional[np.ndarray]) -> None:
        if rgb is not None and rgb.size > 0:
            step = max(1, min(rgb.shape[0], rgb.shape[1]) // 104)
            lum = to_luminance(rgb[::step, ::step])
            idx = np.clip((lum * np.float32(63.999)).astype(np.int32), 0, 63).ravel()
            hist = np.bincount(idx, minlength=64)
            f = np.log1p(hist.astype(np.float32))
            self._ghost_luma = f / max(1e-5, float(np.max(f)))
        else:
            self._ghost_luma = None
        self.update()

    def _rect(self) -> Tuple[float, float, float, float]:
        return 6.0, 6.0, max(10.0, self.width() - 12.0), max(10.0, self.height() - 12.0)

    def _to_norm(self, pos: QPointF) -> Tuple[float, float]:
        x0, y0, gw, gh = self._rect()
        nx = float(np.clip((pos.x() - x0) / gw, 0.0, 1.0))
        ny = float(np.clip(1.0 - (pos.y() - y0) / gh, 0.0, 1.0))
        return nx, ny

    def _to_px(self, nx: float, ny: float) -> QPointF:
        x0, y0, gw, gh = self._rect()
        return QPointF(x0 + nx * gw, y0 + (1.0 - ny) * gh)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        best_i = None
        best_d = 12.0
        for i, (px, py) in enumerate(self._points):
            wp = self._to_px(px, py)
            d = float(np.hypot(pos.x() - wp.x(), pos.y() - wp.y()))
            if d < best_d:
                best_d = d
                best_i = i

        if event.button() == Qt.MouseButton.RightButton:
            if best_i is not None and 0 < best_i < len(self._points) - 1:
                self._points.pop(best_i)
                self.update()
                self.curveChanged.emit(list(self._points))
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if best_i is not None:
                self._drag_idx = best_i
            else:
                nx, ny = self._to_norm(pos)
                self._points.append((nx, ny))
                self._points.sort(key=lambda p: p[0])
                self._drag_idx = min(
                    range(len(self._points)),
                    key=lambda idx: abs(self._points[idx][0] - nx),
                )
                self.update()
                self.curveChanged.emit(list(self._points))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._drag_idx is None:
            best_i = None
            best_d = 12.0
            for i, (px, py) in enumerate(self._points):
                wp = self._to_px(px, py)
                d = float(np.hypot(pos.x() - wp.x(), pos.y() - wp.y()))
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i != self._hover_idx:
                self._hover_idx = best_i
                self.update()
            return
        nx, ny = self._to_norm(pos)
        idx = self._drag_idx
        if idx == 0:
            nx = 0.0
        elif idx == len(self._points) - 1:
            nx = 1.0
        else:
            lo = self._points[idx - 1][0] + 0.02
            hi = self._points[idx + 1][0] - 0.02
            nx = float(np.clip(nx, lo, hi))
        self._points[idx] = (nx, ny)
        self.update()
        self.curveChanged.emit(list(self._points))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_idx = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        for i in range(1, len(self._points) - 1):
            wp = self._to_px(self._points[i][0], self._points[i][1])
            if np.hypot(pos.x() - wp.x(), pos.y() - wp.y()) < 12.0:
                self._points.pop(i)
                self.update()
                self.curveChanged.emit(list(self._points))
                return

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x0, y0, gw, gh = self._rect()

        p.fillRect(int(x0), int(y0), int(gw), int(gh), QColor(PALETTE["plot_bg"]))

        # Subtle 4x4 grid + identity diagonal
        p.setPen(QPen(QColor(PALETTE["plot_grid"]), 1))
        for i in range(1, 4):
            gx = x0 + (gw * i) / 4.0
            gy = y0 + (gh * i) / 4.0
            p.drawLine(QPointF(gx, y0), QPointF(gx, y0 + gh))
            p.drawLine(QPointF(x0, gy), QPointF(x0 + gw, gy))

        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(x0, y0 + gh), QPointF(x0 + gw, y0))

        # Ghost luminance histogram behind curve
        if self._ghost_luma is not None:
            gpath = QPainterPath()
            gpath.moveTo(x0, y0 + gh)
            n = len(self._ghost_luma)
            for i, v in enumerate(self._ghost_luma):
                px = x0 + (i / max(1, n - 1)) * gw
                py = y0 + gh - float(v) * (gh * 0.72)
                gpath.lineTo(px, py)
            gpath.lineTo(x0 + gw, y0 + gh)
            gpath.closeSubpath()
            p.setPen(Qt.PenStyle.NoPen)
            c_gh = QColor(PALETTE["text_secondary"])
            c_gh.setAlpha(30)
            p.setBrush(c_gh)
            p.drawPath(gpath)

        # PCHIP Spline LUT Curve
        lut = build_tone_lut(self._points, size=128)
        curve_path = QPainterPath()
        fill_path = QPainterPath()
        fill_path.moveTo(x0, y0 + gh)
        for i, yv in enumerate(lut):
            pt = self._to_px(i / 127.0, float(yv))
            if i == 0:
                curve_path.moveTo(pt)
            else:
                curve_path.lineTo(pt)
            fill_path.lineTo(pt)
        fill_path.lineTo(x0 + gw, y0 + gh)
        fill_path.closeSubpath()

        c_fill = QColor(PALETTE["accent_blue"])
        grad = QLinearGradient(x0, y0, x0, y0 + gh)
        c_fill.setAlpha(40)
        grad.setColorAt(0.0, c_fill)
        c_fill.setAlpha(4)
        grad.setColorAt(1.0, c_fill)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(fill_path)

        p.setPen(QPen(QColor(PALETTE["text_primary"]), 1.7))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(curve_path)

        # Control nodes
        for i, (px, py) in enumerate(self._points):
            wp = self._to_px(px, py)
            active = i == self._drag_idx or i == self._hover_idx
            p.setPen(QPen(QColor(PALETTE["plot_bg"]), 1.5))
            p.setBrush(QColor(PALETTE["accent_blue"] if active else PALETTE["text_primary"]))
            p.drawEllipse(wp, 4.5 if active else 3.5, 4.5 if active else 3.5)

        active_i = self._drag_idx if self._drag_idx is not None else self._hover_idx
        if active_i is not None and 0 <= active_i < len(self._points):
            ax, ay = self._points[active_i]
            p.setPen(QColor(PALETTE["accent_blue_hi"]))
            p.drawText(int(x0 + 6), int(y0 + 13), f"In {ax:.2f} → Out {ay:.2f}")

        p.setPen(QPen(QColor(PALETTE["border"]), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(int(x0), int(y0), int(gw), int(gh))


class ToneCurveWidget(QWidget):
    """Tone Curve container with header and reset action."""

    curveChanged = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 2)
        root.setSpacing(3)

        hdr = QHBoxLayout()
        hdr.setSpacing(3)
        lbl = QLabel("CURVE")
        lbl.setObjectName("SectionTitle")
        lbl.setMinimumWidth(0)

        btn_lin = QPushButton("Lin")
        btn_s1 = QPushButton("S-Soft")
        btn_s2 = QPushButton("Crisp")
        btn_sol = QPushButton("Solar")
        for b in (btn_lin, btn_s1, btn_s2, btn_sol):
            b.setObjectName("MiniPill")
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        btn_lin.clicked.connect(lambda: self._apply_preset([(0.0, 0.0), (0.25, 0.25), (0.75, 0.75), (1.0, 1.0)]))
        btn_s1.clicked.connect(lambda: self._apply_preset([(0.0, 0.0), (0.25, 0.21), (0.75, 0.80), (1.0, 1.0)]))
        btn_s2.clicked.connect(lambda: self._apply_preset([(0.0, 0.0), (0.22, 0.16), (0.72, 0.84), (1.0, 1.0)]))
        btn_sol.clicked.connect(lambda: self._apply_preset([(0.0, 0.0), (0.14, 0.36), (0.55, 0.72), (1.0, 0.98)]))

        self._btn_rst = QToolButton()
        self._btn_rst.setIcon(make_icon("reset", PALETTE["text_muted"], 13))
        self._btn_rst.setToolTip("Reset Tone Curve (Double-click nodes to remove)")
        self._btn_rst.setFixedSize(18, 18)
        self._btn_rst.clicked.connect(self.reset_curve)
        hdr.addWidget(lbl)
        hdr.addStretch(1)
        hdr.addWidget(btn_lin)
        hdr.addWidget(btn_s1)
        hdr.addWidget(btn_s2)
        hdr.addWidget(btn_sol)
        hdr.addWidget(self._btn_rst)

        self._canvas = _ToneCurveCanvas()
        self._canvas.curveChanged.connect(self.curveChanged.emit)

        root.addLayout(hdr)
        root.addWidget(self._canvas)

    def _apply_preset(self, pts: List[Tuple[float, float]]) -> None:
        self._canvas.set_points(pts)
        self.curveChanged.emit(list(pts))

    def points(self) -> List[Tuple[float, float]]:
        return self._canvas.points()

    def set_points(self, pts: List[Tuple[float, float]]) -> None:
        self._canvas.set_points(pts)

    def update_histogram(self, rgb: Optional[np.ndarray]) -> None:
        self._canvas.set_ghost_histogram(rgb)

    def reset_curve(self) -> None:
        self._canvas.set_points(list(DEFAULT_CURVE_POINTS))
        self.curveChanged.emit(list(DEFAULT_CURVE_POINTS))

    def apply_theme(self) -> None:
        self._btn_rst.setIcon(make_icon("reset", PALETTE["text_muted"], 13))
        self._canvas.update()


class GhsCurvePreview(QWidget):
    """Compact live Generalized Hyperbolic Stretch + MTF transfer curve preview."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(74)
        self._d = 0.0
        self._b = 2.0
        self._sp = 0.25
        self._hp = 0.85
        self._mtf = 0.50

    def set_params(self, d: float, b: float, sp: float, hp: float, mtf: float) -> None:
        self._d = float(d)
        self._b = float(b)
        self._sp = float(sp)
        self._hp = float(hp)
        self._mtf = float(mtf)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x0, y0 = 6.0, 4.0
        gw = max(10.0, self.width() - 12.0)
        gh = max(10.0, self.height() - 8.0)

        p.fillRect(int(x0), int(y0), int(gw), int(gh), QColor(PALETTE["plot_bg"]))
        p.setPen(QPen(QColor(PALETTE["plot_grid"]), 1))
        for frac in (0.25, 0.5, 0.75):
            p.drawLine(QPointF(x0 + gw * frac, y0), QPointF(x0 + gw * frac, y0 + gh))
            p.drawLine(QPointF(x0, y0 + gh * frac), QPointF(x0 + gw, y0 + gh * frac))

        # Diagonal + Symmetry Point SP vertical marker
        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(x0, y0 + gh), QPointF(x0 + gw, y0))
        sp_x = x0 + self._sp * gw
        p.setPen(QPen(QColor(PALETTE["accent_ice"]), 1, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(sp_x, y0), QPointF(sp_x, y0 + gh))

        ramp = np.linspace(0.0, 1.0, 96, dtype=np.float32)
        y = apply_ghs_stretch(ramp, self._d, self._b, self._sp, self._hp)
        y = apply_mtf(y, self._mtf)
        path = QPainterPath()
        for i, yv in enumerate(y):
            px = x0 + (i / 95.0) * gw
            py = y0 + gh - float(yv) * gh
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        p.setPen(QPen(QColor(PALETTE["accent_blue_hi"]), 1.8))
        p.drawPath(path)

        p.setPen(QPen(QColor(PALETTE["border"]), 1))
        p.drawRect(int(x0), int(y0), int(gw), int(gh))
