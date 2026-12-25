"""Custom darkroom playback scrubber timeline with neutral frame ticks and clean playhead."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

from helios.ui.theme import PALETTE


class TimelineScrubber(QWidget):
    """Precision frame scrubber with neutral slate-silver groove."""

    valueChanged = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._min = 0
        self._max = 0
        self._val = 0
        self._dragging = False
        self.setFixedHeight(22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def setRange(self, minimum: int, maximum: int) -> None:
        self._min = int(minimum)
        self._max = max(int(minimum), int(maximum))
        self._val = max(self._min, min(self._max, self._val))
        self.update()

    def value(self) -> int:
        return self._val

    def setValue(self, val: int) -> None:
        v = max(self._min, min(self._max, int(val)))
        if v != self._val:
            self._val = v
            self.update()

    def _x_to_frame(self, x: float) -> int:
        pad = 8.0
        usable = max(1.0, self.width() - 2.0 * pad)
        frac = float(np.clip((x - pad) / usable, 0.0, 1.0))
        return int(round(self._min + frac * (self._max - self._min)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._max > self._min:
            self._dragging = True
            nv = self._x_to_frame(event.position().x())
            if nv != self._val:
                self._val = nv
                self.update()
                self.valueChanged.emit(self._val)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._max > self._min:
            nv = self._x_to_frame(event.position().x())
            if nv != self._val:
                self._val = nv
                self.update()
                self.valueChanged.emit(self._val)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pad = 8.0
        cy = self.height() / 2.0
        usable = max(1.0, self.width() - 2.0 * pad)

        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1))
        for i in range(21):
            tx = pad + (usable * i) / 20.0
            tick_h = 4.5 if i % 5 == 0 else 2.0
            p.drawLine(QPointF(tx, cy - tick_h), QPointF(tx, cy + tick_h))

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["groove"]))
        p.drawRoundedRect(int(pad), int(cy - 2.0), int(usable), 4, 2.0, 2.0)

        span = max(1, self._max - self._min)
        frac = (self._val - self._min) / float(span) if self._max > self._min else 0.0
        px = pad + frac * usable

        fg = QLinearGradient(pad, cy, px, cy)
        fg.setColorAt(0.0, QColor(PALETTE["accent_blue"]))
        fg.setColorAt(1.0, QColor(PALETTE["accent_blue_hi"]))
        p.setBrush(fg)
        p.drawRoundedRect(int(pad), int(cy - 1.5), max(2, int(px - pad)), 3, 1.5, 1.5)

        kg = QLinearGradient(px, cy - 6.5, px, cy + 6.5)
        kg.setColorAt(0.0, QColor("#FFFFFF"))
        kg.setColorAt(1.0, QColor("#BAC2D0"))
        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.15))
        p.setBrush(kg)
        p.drawRoundedRect(int(px - 4), int(cy - 6.5), 8, 13, 3.0, 3.0)
        p.setPen(QPen(QColor(PALETTE["text_muted"]), 1.0))
        p.drawLine(QPointF(px, cy - 3.0), QPointF(px, cy + 3.0))
