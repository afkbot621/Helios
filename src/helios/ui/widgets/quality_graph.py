"""Interactive Frame Quality Graph with cool cobalt-ice blue gradient and draggable cutoff."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from helios.engine.quality import QualityReport
from helios.ui.theme import PALETTE
from helios.ui.widgets.controls import SegmentedControl


class _QualityPlotCanvas(QWidget):
    cutoffChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(92)
        self.setMouseTracking(True)
        self._report: Optional[QualityReport] = None
        self._sorted_mode = True
        self._cutoff_pct = 30.0
        self._dragging = False
        self._hover_idx: Optional[int] = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_report(self, report: Optional[QualityReport], cutoff_pct: float, sorted_mode: bool) -> None:
        self._report = report
        self._cutoff_pct = float(np.clip(cutoff_pct, 5.0, 100.0))
        self._sorted_mode = sorted_mode
        self.update()

    def set_cutoff(self, cutoff_pct: float) -> None:
        self._cutoff_pct = float(np.clip(cutoff_pct, 5.0, 100.0))
        self.update()

    def _plot_rect(self) -> tuple[float, float, float, float]:
        return 42.0, 6.0, max(20.0, float(self.width() - 52)), max(20.0, float(self.height() - 26))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._sorted_mode:
            self._dragging = True
            self._apply_x(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x0, _, gw, _ = self._plot_rect()
        if self._dragging and self._sorted_mode:
            self._apply_x(event.position().x())
        if self._report is not None and len(self._report.sorted_scores) > 0:
            frac = float(np.clip((event.position().x() - x0) / gw, 0.0, 1.0))
            n = len(self._report.sorted_scores)
            self._hover_idx = min(n - 1, max(0, int(round(frac * (n - 1)))))
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False

    def leaveEvent(self, event) -> None:
        self._hover_idx = None
        self.update()

    def _apply_x(self, x: float) -> None:
        x0, _, gw, _ = self._plot_rect()
        pct = float(np.clip(((x - x0) / gw) * 100.0, 5.0, 100.0))
        self._cutoff_pct = round(pct)
        self.update()
        self.cutoffChanged.emit(self._cutoff_pct)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x0, y0, gw, gh = self._plot_rect()

        plot_r = QRectF(x0, y0, gw, gh)
        clip_p = QPainterPath()
        clip_p.addRoundedRect(plot_r, 5.0, 5.0)
        p.fillPath(clip_p, QColor(PALETTE["plot_bg"]))

        p.setPen(QPen(QColor(PALETTE["plot_grid"]), 1))
        for frac, lbl in [(0.0, "100%"), (0.25, "75%"), (0.5, "50%"), (0.75, "25%"), (1.0, "0%")]:
            gy = y0 + frac * gh
            p.drawLine(QPointF(x0 + 1, gy), QPointF(x0 + gw - 1, gy))
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(QRectF(0, gy - 7, x0 - 6, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lbl)
            p.setPen(QPen(QColor(PALETTE["plot_grid"]), 1))

        p.setPen(QPen(QColor(255, 255, 255, 18), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(plot_r, 6.0, 6.0)

        if self._report is None or len(self._report.sorted_scores) == 0:
            # Subtle faint guide wave so empty panel feels intentional, never a dead black box
            guide = QPainterPath()
            for i in range(48):
                fx = i / 47.0
                px = x0 + fx * gw
                py = y0 + gh * (0.28 + 0.44 * (fx ** 1.35) + 0.03 * np.sin(fx * 11.0))
                if i == 0:
                    guide.moveTo(px, py)
                else:
                    guide.lineTo(px, py)
            p.setPen(QPen(QColor(107, 176, 223, 52), 1.4, Qt.PenStyle.DashLine))
            p.drawPath(guide)
            pill = QRectF(x0 + gw * 0.5 - 150.0, y0 + gh * 0.5 - 13.0, 300.0, 26.0)
            p.setPen(QPen(QColor(255, 255, 255, 20), 1.0))
            p.setBrush(QColor(29, 35, 47, 210))
            p.drawRoundedRect(pill, 6.0, 6.0)
            p.setPen(QColor(PALETTE["text_secondary"]))
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, "Load a capture to inspect seeing quality curve")
            return

        scores = self._report.sorted_scores if self._sorted_mode else self._report.raw_scores
        n = len(scores)
        # Subtle X-axis frame index ticks along bottom
        p.setPen(QColor(PALETTE["text_muted"]))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            tx = x0 + frac * gw
            idx_lbl = str(max(1, int(round(frac * (n - 1) + 1))))
            p.drawText(QRectF(tx - 16, y0 + gh + 2, 32, 14), Qt.AlignmentFlag.AlignCenter, idx_lbl)
        cutoff_x = x0 + (self._cutoff_pct / 100.0) * gw

        if self._sorted_mode:
            grad = QLinearGradient(x0, y0, cutoff_x, y0)
            grad.setColorAt(0.0, QColor(120, 145, 185, 38))
            grad.setColorAt(1.0, QColor(120, 145, 185, 10))
            p.fillRect(int(x0), int(y0), max(1, int(cutoff_x - x0)), int(gh), grad)

        curve = QPainterPath()
        fill = QPainterPath()
        fill.moveTo(x0, y0 + gh)
        for i, s in enumerate(scores):
            px = x0 + (i / max(1, n - 1)) * gw
            py = y0 + gh - float(s) * (gh - 6.0) - 3.0
            if i == 0:
                curve.moveTo(px, py)
            else:
                curve.lineTo(px, py)
            fill.lineTo(px, py)
        fill.lineTo(x0 + gw, y0 + gh)
        fill.closeSubpath()

        fgrad = QLinearGradient(x0, y0, x0, y0 + gh)
        fgrad.setColorAt(0.0, QColor(148, 172, 210, 34))
        fgrad.setColorAt(1.0, QColor(148, 172, 210, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fgrad)
        p.drawPath(fill)

        lgrad = QLinearGradient(x0, y0, x0 + gw, y0)
        lgrad.setColorAt(0.0, QColor(PALETTE["accent_blue_hi"]))
        lgrad.setColorAt(1.0, QColor(PALETTE["accent_blue"]))
        p.setPen(QPen(lgrad, 1.7))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(curve)

        if self._sorted_mode:
            p.setPen(QPen(QColor(PALETTE["accent_ice"]), 1.3, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(cutoff_x, y0 + 1), QPointF(cutoff_x, y0 + gh - 1))
            kept_n = max(1, int(np.ceil(n * (self._cutoff_pct / 100.0))))
            badge_txt = f"{int(self._cutoff_pct)}% ({kept_n}/{n})"
            tx = min(x0 + gw - 86, max(x0 + 4, cutoff_x + 5))
            pill_r = QRectF(tx, y0 + 4, 80, 16)
            p.setPen(QPen(QColor(PALETTE["accent_ice"]), 0.9))
            p.setBrush(QColor(14, 22, 34, 220))
            p.drawRoundedRect(pill_r, 4, 4)
            p.setPen(QColor(PALETTE["text_primary"]))
            f = p.font()
            f.setPointSize(9)
            p.setFont(f)
            p.drawText(pill_r, Qt.AlignmentFlag.AlignCenter, badge_txt)

        if self._hover_idx is not None:
            hx = x0 + (self._hover_idx / max(1, n - 1)) * gw
            hs = float(scores[self._hover_idx])
            hy = y0 + gh - hs * (gh - 6.0) - 3.0
            p.setPen(QPen(QColor(226, 232, 240, 90), 1))
            p.drawLine(QPointF(hx, y0), QPointF(hx, y0 + gh))
            p.setBrush(QColor(PALETTE["accent_ice"]))
            p.drawEllipse(QPointF(hx, hy), 3.4, 3.4)
            frame_id = int(self._report.sorted_indices[self._hover_idx]) if self._sorted_mode else self._hover_idx
            p.setPen(QColor(PALETTE["text_primary"]))
            p.drawText(int(x0 + 8), int(y0 + gh - 6), f"Frame #{frame_id}  •  Quality {hs * 100:.1f}%")


class QualityGraphWidget(QWidget):
    """Bottom Frame Quality panel with Segmented View Switch and draggable cutoff."""

    cutoffChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(4)

        top = QHBoxLayout()
        title = QLabel("FRAME QUALITY")
        title.setObjectName("SectionTitle")
        self._summary = QLabel("Not analyzed")
        self._summary.setObjectName("MutedLabel")

        self._sort_seg = SegmentedControl(["Sorted", "Seeing"], default_index=0)
        self._sort_seg.setFixedWidth(138)
        self._sort_seg.currentIndexChanged.connect(self._on_sort_changed)

        top.addWidget(title)
        top.addSpacing(10)
        top.addWidget(self._summary)
        top.addStretch(1)
        top.addWidget(self._sort_seg)

        self._canvas = _QualityPlotCanvas()
        self._canvas.cutoffChanged.connect(self.cutoffChanged.emit)

        root.addLayout(top)
        root.addWidget(self._canvas)
        self._report: Optional[QualityReport] = None
        self._cutoff = 30.0

    def _on_sort_changed(self, idx: int) -> None:
        self._canvas.set_report(self._report, self._cutoff, idx == 0)

    def set_report(self, report: Optional[QualityReport], cutoff_pct: float) -> None:
        self._report = report
        self._cutoff = cutoff_pct
        if report is not None:
            n = len(report.sorted_scores)
            kept = max(1, int(np.ceil(n * (cutoff_pct / 100.0))))
            self._summary.setText(
                f"{n} frames  •  Keep {kept} ({cutoff_pct:.0f}%)  •  Median {float(np.median(report.raw_scores))*100:.0f}%"
            )
        else:
            self._summary.setText("Not analyzed")
        self._canvas.set_report(report, cutoff_pct, self._sort_seg.currentIndex() == 0)

    def set_cutoff(self, cutoff_pct: float) -> None:
        self._cutoff = cutoff_pct
        self._canvas.set_cutoff(cutoff_pct)
        if self._report is not None:
            n = len(self._report.sorted_scores)
            kept = max(1, int(np.ceil(n * (cutoff_pct / 100.0))))
            self._summary.setText(
                f"{n} frames  •  Keep {kept} ({cutoff_pct:.0f}%)  •  Median {float(np.median(self._report.raw_scores))*100:.0f}%"
            )
