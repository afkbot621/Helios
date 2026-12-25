"""Minimal elevated Stage Stepper widget with clean active underline."""

from __future__ import annotations

from typing import List

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from helios.ui.theme import PALETTE


class StageStepperWidget(QWidget):
    """Refined matte stage switcher with quiet elevation and single focal accent underline."""

    stageChanged = Signal(int)

    def __init__(self, stages: List[str] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._stages = stages or ["Ingest", "Stack", "Process", "Color"]
        self._current = 0
        self._completed = [False] * len(self._stages)
        self._hover = -1
        self.setFixedHeight(30)
        self.setFixedWidth(506)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def currentIndex(self) -> int:
        return self._current

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._stages) and idx != self._current:
            self._current = idx
            self.update()

    def setCompleted(self, idx: int, done: bool = True) -> None:
        if 0 <= idx < len(self._completed):
            self._completed[idx] = done
            self.update()

    def resetCompleted(self) -> None:
        self._completed = [False] * len(self._stages)
        self.update()

    def _pill_rects(self) -> List[QRectF]:
        n = len(self._stages)
        pad = 3.0
        gap = 3.0
        avail = max(120.0, self.width() - 2 * pad - gap * (n - 1))
        pw = avail / n
        return [QRectF(pad + i * (pw + gap), 3.0, pw, self.height() - 6.0) for i in range(n)]

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        hov = -1
        for i, r in enumerate(self._pill_rects()):
            if r.contains(pos):
                hov = i
                break
        if hov != self._hover:
            self._hover = hov
            self.update()

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        for i, r in enumerate(self._pill_rects()):
            if r.contains(pos):
                if i != self._current:
                    self._current = i
                    self.update()
                self.stageChanged.emit(i)
                break

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        outer = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        p.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
        p.setBrush(QColor(PALETTE["bg_input"]))
        p.drawRoundedRect(outer, 8, 8)

        rects = self._pill_rects()
        lbl_font = QFont(p.font())
        num_font = QFont(p.font())
        num_font.setPointSize(9)
        num_font.setWeight(QFont.Weight.DemiBold)

        for i, (r, title) in enumerate(zip(rects, self._stages)):
            active = i == self._current
            hovered = i == self._hover
            done = self._completed[i]

            if active:
                p.setBrush(QColor(PALETTE["bg_elevated"]))
                p.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
                p.drawRoundedRect(r, 5.5, 5.5)
                p.setPen(QPen(QColor(PALETTE["accent_blue_hi"]), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(r.left() + 14.0, r.bottom() - 1.0), QPointF(r.right() - 14.0, r.bottom() - 1.0))
            elif hovered:
                p.setBrush(QColor(255, 255, 255, 12))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(r, 5.5, 5.5)

            rad = 7.0
            cx = r.left() + 14.0
            cy = r.center().y()

            if active:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(PALETTE["accent_blue"]))
                p.drawEllipse(QPointF(cx, cy), rad, rad)
                p.setFont(num_font)
                p.setPen(QColor("#FFFFFF"))
                p.drawText(QRectF(cx - rad, cy - rad - 0.5, rad * 2, rad * 2), Qt.AlignmentFlag.AlignCenter, str(i + 1))
            elif done:
                p.setPen(Qt.PenStyle.NoPen)
                c_done = QColor(PALETTE["accent_teal"])
                c_done.setAlpha(45)
                p.setBrush(c_done)
                p.drawEllipse(QPointF(cx, cy), rad, rad)
                chk = QPainterPath()
                chk.moveTo(cx - 3.0, cy + 0.1)
                chk.lineTo(cx - 0.8, cy + 2.3)
                chk.lineTo(cx + 3.2, cy - 2.1)
                p.setPen(QPen(QColor(PALETTE["accent_teal"]), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(chk)
            else:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#232833"))
                p.drawEllipse(QPointF(cx, cy), rad, rad)
                p.setFont(num_font)
                p.setPen(QColor(PALETTE["text_muted"]))
                p.drawText(QRectF(cx - rad, cy - rad - 0.5, rad * 2, rad * 2), Qt.AlignmentFlag.AlignCenter, str(i + 1))

            lbl_font.setPointSize(11)
            lbl_font.setWeight(QFont.Weight.DemiBold if active else QFont.Weight.Medium)
            p.setFont(lbl_font)
            p.setPen(QColor("#FFFFFF" if active else (PALETTE["text_primary"] if (hovered or done) else PALETTE["text_secondary"])))
            text_rect = QRectF(cx + rad + 6.0, r.top(), r.right() - (cx + rad + 8.0), r.height())
            p.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, title)
