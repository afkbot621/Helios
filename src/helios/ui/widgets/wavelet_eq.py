"""Interactive 6-Band Wavelet Frequency Equalizer curve (1px Fine -> 32px Coarse)."""

from __future__ import annotations

from typing import List

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from helios.ui.theme import PALETTE

_BAND_LABELS = ["1px", "2px", "4px", "8px", "16px", "32px"]


class WaveletEqWidget(QWidget):
    """Sculpt L1–L6 wavelet gains directly by dragging EQ nodes (nonlinear curve matches WaveletLayerControl)."""

    bandChanged = Signal(int, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(74)
        self.setMouseTracking(True)
        self._gains: List[float] = [16.0, 20.0, 12.0, 4.0, 1.0, 1.0]
        self._sharpen: List[float] = [0.0] * 6
        self._denoise: List[float] = [0.0] * 6
        self._enabled: List[bool] = [True] * 6
        self._drag_idx: int = -1
        self._hover_idx: int = -1
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Drag nodes up/down to sculpt all 6 wavelet frequency bands like an equalizer")

    def set_state(
        self,
        gains: List[float],
        sharpen: List[float],
        denoise: List[float],
        enabled: List[bool],
    ) -> None:
        self._gains = list(gains[:6]) + [1.0] * max(0, 6 - len(gains))
        self._sharpen = list(sharpen[:6]) + [0.0] * max(0, 6 - len(sharpen))
        self._denoise = list(denoise[:6]) + [0.0] * max(0, 6 - len(denoise))
        self._enabled = list(enabled[:6]) + [True] * max(0, 6 - len(enabled))
        self.update()

    def _rect(self) -> tuple[float, float, float, float]:
        return 14.0, 6.0, max(20.0, self.width() - 28.0), max(20.0, self.height() - 22.0)

    def _val_to_y(self, gain: float) -> float:
        _, y0, _, gh = self._rect()
        frac = (max(0.0, min(100.0, gain)) / 100.0) ** (1.0 / 2.15)
        return y0 + gh - frac * (gh - 8.0) - 4.0

    def _y_to_val(self, y: float) -> float:
        _, y0, _, gh = self._rect()
        frac = max(0.0, min(1.0, (y0 + gh - 4.0 - y) / max(1.0, gh - 8.0)))
        val = (frac ** 2.15) * 100.0
        return round(max(0.0, min(100.0, val)) * 2.0) / 2.0

    def _node_pos(self, i: int) -> QPointF:
        x0, _, gw, _ = self._rect()
        return QPointF(x0 + (i / 5.0) * gw, self._val_to_y(self._gains[i]))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        best_i = min(range(6), key=lambda i: abs(pos.x() - self._node_pos(i).x()))
        self._drag_idx = best_i
        nv = self._y_to_val(pos.y())
        self._gains[best_i] = nv
        self.update()
        self.bandChanged.emit(best_i, nv)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._drag_idx >= 0:
            nv = self._y_to_val(pos.y())
            if abs(nv - self._gains[self._drag_idx]) > 1e-4:
                self._gains[self._drag_idx] = nv
                self.update()
                self.bandChanged.emit(self._drag_idx, nv)
            return
        best_i = -1
        best_d = 18.0
        for i in range(6):
            np_i = self._node_pos(i)
            d = float(np.hypot(pos.x() - np_i.x(), pos.y() - np_i.y()))
            if d < best_d:
                best_d = d
                best_i = i
        if best_i != self._hover_idx:
            self._hover_idx = best_i
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_idx = -1

    def leaveEvent(self, event) -> None:
        self._hover_idx = -1
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x0, y0, gw, gh = self._rect()
        plot_r = QRectF(x0 - 4.0, y0 - 2.0, gw + 8.0, gh + 4.0)

        bg = QPainterPath()
        bg.addRoundedRect(plot_r, 6.0, 6.0)
        p.fillPath(bg, QColor(PALETTE["plot_bg"]))

        # Horizontal grid + neutral 1.0 line
        p.setPen(QPen(QColor(PALETTE["plot_grid"]), 1.0))
        for frac in (0.25, 0.50, 0.75):
            gy = y0 + gh * frac
            p.drawLine(QPointF(x0, gy), QPointF(x0 + gw, gy))

        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.0, Qt.PenStyle.DotLine))
        y_id = self._val_to_y(1.0)
        p.drawLine(QPointF(x0, y_id), QPointF(x0 + gw, y_id))

        # Smooth EQ curve across L1..L6 nodes
        pts = [self._node_pos(i) for i in range(6)]
        line = QPainterPath()
        fill = QPainterPath()
        fill.moveTo(pts[0].x(), y0 + gh)
        fill.lineTo(pts[0])
        line.moveTo(pts[0])
        for i in range(5):
            mx = (pts[i].x() + pts[i + 1].x()) * 0.5
            c1 = QPointF(mx, pts[i].y())
            c2 = QPointF(mx, pts[i + 1].y())
            line.cubicTo(c1, c2, pts[i + 1])
            fill.cubicTo(c1, c2, pts[i + 1])
        fill.lineTo(pts[-1].x(), y0 + gh)
        fill.closeSubpath()

        fg = QLinearGradient(x0, y0, x0, y0 + gh)
        fg.setColorAt(0.0, QColor(90, 132, 202, 110))
        fg.setColorAt(0.65, QColor(77, 181, 160, 32))
        fg.setColorAt(1.0, QColor(10, 12, 18, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fg)
        p.drawPath(fill)

        lg = QLinearGradient(x0, y0, x0 + gw, y0)
        lg.setColorAt(0.0, QColor("#88AEEC"))
        lg.setColorAt(0.5, QColor("#6EB0D8"))
        lg.setColorAt(1.0, QColor("#4DB5A0"))
        p.setPen(QPen(lg, 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(line)

        # Frequency labels + vertical band stems + interactive nodes
        f_lbl = QFont(p.font())
        f_lbl.setPointSize(8)
        p.setFont(f_lbl)
        for i, pt in enumerate(pts):
            on = self._enabled[i]
            active = i == self._drag_idx or i == self._hover_idx
            # Denoise teal base dot tick if active
            if on and self._denoise[i] > 0.01:
                p.setPen(QPen(QColor(PALETTE["accent_teal"]), 2.2))
                dw = min(14.0, self._denoise[i] * 26.0)
                p.drawLine(QPointF(pt.x(), y0 + gh - 2.0), QPointF(pt.x(), y0 + gh - 2.0 - dw))
            p.setPen(QPen(QColor(PALETTE["plot_grid"] if not on else "#34445F"), 1.0))
            p.drawLine(QPointF(pt.x(), pt.y()), QPointF(pt.x(), y0 + gh))

            rad = 5.2 if active else 3.9
            p.setPen(QPen(QColor("#0B0E14"), 1.3))
            if not on:
                p.setBrush(QColor(PALETTE["border_strong"]))
            elif self._sharpen[i] > 0.01:
                p.setBrush(QColor("#9AC5FF"))
            else:
                p.setBrush(QColor(PALETTE["accent_blue_hi"] if active else "#DCE8FC"))
            p.drawEllipse(pt, rad, rad)

            p.setPen(QColor(PALETTE["text_primary"] if active else PALETTE["text_muted"]))
            p.drawText(QRectF(pt.x() - 16, y0 + gh + 3.0, 32, 12), Qt.AlignmentFlag.AlignCenter, _BAND_LABELS[i])

        if self._drag_idx >= 0 or self._hover_idx >= 0:
            idx = self._drag_idx if self._drag_idx >= 0 else self._hover_idx
            p.setPen(QColor(PALETTE["accent_blue_hi"]))
            p.drawText(QRectF(x0, y0, gw, 12), Qt.AlignmentFlag.AlignRight, f"L{idx+1} ({_BAND_LABELS[idx]}): {self._gains[idx]:.1f}")

        p.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(plot_r, 6.0, 6.0)
