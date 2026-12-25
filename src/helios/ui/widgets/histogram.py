"""Multi-channel anti-aliased RGB & Luminance Histogram and Waveform Parade scope."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from helios.engine.detect import to_luminance
from helios.ui.theme import PALETTE


def _smooth_1d(arr: np.ndarray) -> np.ndarray:
    k = np.array([0.15, 0.25, 0.40, 0.25, 0.15], dtype=np.float32)
    k /= np.sum(k)
    return np.convolve(np.pad(arr, 2, mode="edge"), k, mode="valid")


class _HistogramCanvas(QWidget):
    levelsChanged = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(104)
        self._bins = 96
        self._after_rgb: Optional[np.ndarray] = None
        self._after_luma: Optional[np.ndarray] = None
        self._before_luma: Optional[np.ndarray] = None
        self._black_pt = 0.0
        self._white_pt = 1.0
        self._show_rgb = True
        self._parade_mode = False
        self._log_scale = True
        self._parade_cols: Optional[np.ndarray] = None  # (3, W_bins, H_bins)
        self._clip_pct = 0.0
        self._drag_target: Optional[str] = None
        self._last_after: Optional[np.ndarray] = None
        self._last_before: Optional[np.ndarray] = None
        self._last_before_sig: Optional[tuple] = None
        self._last_log_scale: bool = True
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_options(self, show_rgb: bool, log_scale: bool, parade_mode: bool = False) -> None:
        self._show_rgb = show_rgb
        self._log_scale = log_scale
        self._parade_mode = parade_mode
        self.set_data(self._last_after, self._last_before, self._black_pt, self._white_pt)

    def set_data(
        self,
        after_rgb: Optional[np.ndarray],
        before_rgb: Optional[np.ndarray] = None,
        black_point: float = 0.0,
        white_point: float = 1.0,
    ) -> None:
        self._last_after = after_rgb
        self._last_before = before_rgb
        self._black_pt = float(np.clip(black_point, 0.0, 0.5))
        self._white_pt = float(np.clip(white_point, self._black_pt + 0.05, 1.0))

        def _fast_hist(plane: np.ndarray) -> np.ndarray:
            idx = np.clip((plane * np.float32(self._bins - 0.001)).astype(np.int32), 0, self._bins - 1).ravel()
            counts = np.bincount(idx, minlength=self._bins).astype(np.float32)
            f = _smooth_1d(counts)
            return np.log1p(f) if self._log_scale else f

        if after_rgb is not None and after_rgb.size > 0:
            step = max(1, min(after_rgb.shape[0], after_rgb.shape[1]) // 128)
            sub = after_rgb[::step, ::step]
            rgb_h = np.zeros((3, self._bins), dtype=np.float32)
            for ch in range(3):
                rgb_h[ch] = _fast_hist(sub[..., ch])
            lum = to_luminance(sub)
            lum_f = _fast_hist(lum)
            self._clip_pct = float(np.mean(np.max(sub, axis=2) >= 0.995)) * 100.0

            if self._parade_mode:
                # Three-channel RGB Waveform Parade: spatial X -> intensity Y heatmaps
                pw, ph = 64, 40
                small = sub if (sub.shape[1] == pw and sub.shape[0] <= 128) else sub[:, :: max(1, sub.shape[1] // pw)]
                sw = min(pw, small.shape[1])
                parade = np.zeros((3, sw, ph), dtype=np.float32)
                cols_idx = np.linspace(0, small.shape[1] - 1, sw).astype(np.int32)
                for ch in range(3):
                    for xi, src_x in enumerate(cols_idx):
                        col = small[:, src_x, ch]
                        bi = np.clip((col * np.float32(ph - 0.001)).astype(np.int32), 0, ph - 1)
                        parade[ch, xi] = np.log1p(np.bincount(bi, minlength=ph).astype(np.float32))
                mx_p = max(1e-5, float(np.max(parade)))
                self._parade_cols = parade / mx_p
            else:
                self._parade_cols = None

            sig_peak = max(1e-5, float(np.max(rgb_h[:, 4:])), float(np.max(lum_f[4:])))
            self._after_rgb = np.clip(rgb_h / sig_peak, 0.0, 0.92)
            self._after_rgb[:, :3] = np.minimum(self._after_rgb[:, :3], 0.45)
            self._after_luma = np.clip(lum_f / sig_peak, 0.0, 0.92)
            self._after_luma[:3] = np.minimum(self._after_luma[:3], 0.45)
        else:
            self._after_rgb = None
            self._after_luma = None

        if before_rgb is not None and before_rgb.size > 0:
            b_sig = (int(before_rgb.ctypes.data), before_rgb.shape, bool(self._log_scale))
            if b_sig != self._last_before_sig:
                step = max(1, min(before_rgb.shape[0], before_rgb.shape[1]) // 128)
                bl = to_luminance(before_rgb[::step, ::step])
                bh_f = _fast_hist(bl)
                sig_p = max(1e-5, float(np.max(bh_f[4:])))
                self._before_luma = np.clip(bh_f / sig_p, 0.0, 0.92)
                self._before_luma[:3] = np.minimum(self._before_luma[:3], 0.45)
                self._last_before_sig = b_sig
        else:
            self._before_luma = None
            self._last_before_sig = None

        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            x = event.position().x()
            w = max(1.0, float(self.width() - 12))
            bx = 6.0 + self._black_pt * w
            wx = 6.0 + self._white_pt * w
            self._drag_target = "black" if abs(x - bx) <= abs(x - wx) else "white"
            self._update_drag(x)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_target is not None:
            self._update_drag(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_target = None

    def _update_drag(self, x: float) -> None:
        w = max(1.0, float(self.width() - 12))
        val = float(np.clip((x - 6.0) / w, 0.0, 1.0))
        if self._drag_target == "black":
            self._black_pt = min(0.5, min(val, self._white_pt - 0.08))
        elif self._drag_target == "white":
            self._white_pt = max(self._black_pt + 0.08, val)
        self.update()
        self.levelsChanged.emit(self._black_pt, self._white_pt)

    def _build_smooth_path(self, vals: np.ndarray, x0: float, y0: float, gw: float, gh: float, closed: bool) -> QPainterPath:
        pts = [QPointF(x0 + (i / max(1, len(vals) - 1)) * gw, y0 + gh - float(v) * (gh - 6.0)) for i, v in enumerate(vals)]
        path = QPainterPath()
        if closed:
            path.moveTo(x0, y0 + gh)
            path.lineTo(pts[0])
        else:
            path.moveTo(pts[0])
        for i in range(len(pts) - 1):
            mid = QPointF((pts[i].x() + pts[i + 1].x()) * 0.5, (pts[i].y() + pts[i + 1].y()) * 0.5)
            path.quadTo(pts[i], mid)
        path.lineTo(pts[-1])
        if closed:
            path.lineTo(x0 + gw, y0 + gh)
            path.closeSubpath()
        return path

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x0, y0 = 6.0, 4.0
        gw = max(10.0, float(self.width() - 12))
        gh = max(10.0, float(self.height() - 18))

        from PySide6.QtCore import QRectF
        plot_rect = QRectF(x0, y0, gw, gh)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(plot_rect, 5.0, 5.0)
        p.save()
        p.setClipPath(clip_path)
        p.fillRect(plot_rect, QColor(PALETTE["plot_bg"]))
        p.setPen(QPen(QColor(PALETTE["plot_grid"]), 1))
        for i in range(1, 4):
            gx = x0 + (gw * i) / 4.0
            gy = y0 + (gh * i) / 4.0
            p.drawLine(QPointF(gx, y0), QPointF(gx, y0 + gh))
            p.drawLine(QPointF(x0, gy), QPointF(x0 + gw, gy))

        if self._parade_mode and self._parade_cols is not None:
            pw_c = self._parade_cols.shape[1]
            ph_c = self._parade_cols.shape[2]
            seg_w = gw / 3.0
            base_cols = [(248, 113, 113), (74, 222, 128), (96, 165, 250)]
            for ch in range(3):
                sx0 = x0 + ch * seg_w
                if ch > 0:
                    p.setPen(QPen(QColor(PALETTE["border"]), 1))
                    p.drawLine(QPointF(sx0, y0), QPointF(sx0, y0 + gh))
                r_c, g_c, b_c = base_cols[ch]
                cw_px = max(1.0, (seg_w - 2.0) / max(1, pw_c))
                ch_px = max(1.0, gh / max(1, ph_c))
                mat = self._parade_cols[ch]
                p.setPen(Qt.PenStyle.NoPen)
                for xi in range(pw_c):
                    px_x = sx0 + 1.0 + xi * cw_px
                    col = mat[xi]
                    nz = np.nonzero(col > 0.08)[0]
                    for yi in nz:
                        alpha = int(min(235, 35 + col[yi] * 205))
                        p.fillRect(QRectF(px_x, y0 + gh - (yi + 1) * ch_px, cw_px + 0.5, ch_px + 0.5), QColor(r_c, g_c, b_c, alpha))
            p.restore()
            p.setPen(QPen(QColor(PALETTE["border_strong"]), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(plot_rect, 5.0, 5.0)
            return

        if self._before_luma is not None:
            b_path = self._build_smooth_path(self._before_luma, x0, y0, gw, gh, closed=False)
            c_ref = QColor(PALETTE["text_secondary"])
            c_ref.setAlpha(110)
            p.setPen(QPen(c_ref, 1.0, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(b_path)

        if self._show_rgb and self._after_rgb is not None:
            channels = [
                (QColor(PALETTE["accent_red"]), QColor(248, 113, 113, 72)),
                (QColor(PALETTE["accent_green"]), QColor(74, 222, 128, 64)),
                (QColor(PALETTE["accent_blue_hi"]), QColor(96, 165, 250, 78)),
            ]
            p.save()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
            for ch, (stroke, top_fill) in enumerate(channels):
                fill_path = self._build_smooth_path(self._after_rgb[ch], x0, y0, gw, gh, closed=True)
                g = QLinearGradient(x0, y0, x0, y0 + gh)
                g.setColorAt(0.0, top_fill)
                g.setColorAt(1.0, QColor(top_fill.red(), top_fill.green(), top_fill.blue(), 8))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(g)
                p.drawPath(fill_path)

                line_path = self._build_smooth_path(self._after_rgb[ch], x0, y0, gw, gh, closed=False)
                p.setPen(QPen(stroke, 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(line_path)
            p.restore()

        if self._after_luma is not None:
            if not self._show_rgb:
                lf = self._build_smooth_path(self._after_luma, x0, y0, gw, gh, closed=True)
                c_lf = QColor(PALETTE["accent_blue"])
                c_lf.setAlpha(45)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(c_lf)
                p.drawPath(lf)
            l_path = self._build_smooth_path(self._after_luma, x0, y0, gw, gh, closed=False)
            c_lp = QColor(PALETTE["text_primary"])
            c_lp.setAlpha(185)
            p.setPen(QPen(c_lp, 1.3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(l_path)
        else:
            # Soft ambient empty-state wave so histogram is never an empty black void
            for ph, col in ((0.0, QColor(242, 116, 116, 36)), (0.9, QColor(74, 222, 128, 30)), (1.8, QColor(128, 174, 245, 38))):
                gp = QPainterPath()
                for i in range(44):
                    fx = i / 43.0
                    yv = 0.14 + 0.28 * np.exp(-((fx - (0.38 + 0.08 * np.sin(ph))) ** 2) / 0.045)
                    pt = QPointF(x0 + fx * gw, y0 + gh - yv * gh)
                    if i == 0:
                        gp.moveTo(pt)
                    else:
                        gp.lineTo(pt)
                p.setPen(QPen(col, 1.2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(gp)
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(plot_rect, Qt.AlignmentFlag.AlignCenter, "Awaiting image signal")

        p.restore()
        p.setPen(QPen(QColor(255, 255, 255, 16), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(plot_rect, 5.0, 5.0)

        base_y = y0 + gh + 2.0
        for val, color in [(self._black_pt, QColor(PALETTE["text_secondary"])), (self._white_pt, QColor(PALETTE["text_primary"]))]:
            mx = x0 + val * gw
            p.setPen(QPen(color, 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(mx, y0), QPointF(mx, y0 + gh))
            tri = QPainterPath()
            tri.moveTo(mx, base_y)
            tri.lineTo(mx - 4.5, base_y + 8.0)
            tri.lineTo(mx + 4.5, base_y + 8.0)
            tri.closeSubpath()
            p.setPen(QPen(QColor(PALETTE["border_strong"]), 1))
            p.setBrush(color)
            p.drawPath(tri)


class HistogramWidget(QWidget):
    """Vibrant multi-color RGB/Luma Histogram with Auto Stretch and Black/Mid/White telemetry."""

    levelsChanged = Signal(float, float)
    autoStretchRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(4)

        hdr = QHBoxLayout()
        title = QLabel("HISTOGRAM")
        title.setObjectName("SectionTitle")

        # Color-coded channel legend
        leg = QLabel(
            '<span style="color:#F87171;font-weight:700;">R</span> '
            '<span style="color:#4ADE80;font-weight:700;">G</span> '
            '<span style="color:#60A5FA;font-weight:700;">B</span> '
            '<span style="color:#94A3B8;">L</span>'
        )
        leg.setStyleSheet("font-size: 10px;")

        self._btn_rgb = QPushButton("RGB")
        self._btn_rgb.setObjectName("MiniPill")
        self._btn_rgb.setCheckable(True)
        self._btn_rgb.setChecked(True)
        self._btn_rgb.toggled.connect(self._sync_opts)

        self._btn_log = QPushButton("Log")
        self._btn_log.setObjectName("MiniPill")
        self._btn_log.setCheckable(True)
        self._btn_log.setChecked(True)
        self._btn_log.toggled.connect(self._sync_opts)

        self._btn_parade = QPushButton("Parade")
        self._btn_parade.setObjectName("MiniPill")
        self._btn_parade.setCheckable(True)
        self._btn_parade.setToolTip("Toggle RGB Waveform Parade scope")
        self._btn_parade.toggled.connect(self._sync_opts)

        self._btn_auto = QPushButton("Stretch")
        self._btn_auto.setObjectName("MiniPill")
        self._btn_auto.setToolTip("Auto-stretch Black & White levels to full signal range")
        self._btn_auto.clicked.connect(self.autoStretchRequested.emit)

        hdr.addWidget(title)
        hdr.addSpacing(4)
        hdr.addWidget(leg)
        hdr.addStretch(1)
        hdr.addWidget(self._btn_rgb)
        hdr.addWidget(self._btn_log)
        hdr.addWidget(self._btn_parade)
        hdr.addWidget(self._btn_auto)

        self._canvas = _HistogramCanvas()
        self._canvas.levelsChanged.connect(self.levelsChanged.emit)

        stats_row = QHBoxLayout()
        stats_row.setSpacing(4)
        self._bp_lbl = QLabel("Black 0.000")
        self._mid_lbl = QLabel("Mean 0.000")
        self._wp_lbl = QLabel("Peak 0.000")
        for lbl in (self._bp_lbl, self._mid_lbl, self._wp_lbl):
            lbl.setObjectName("MutedLabel")
            lbl.setStyleSheet("font-family: Menlo, 'SF Mono', monospace; font-size: 9.5px;")
        self._bp_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._mid_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._wp_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        stats_row.addWidget(self._bp_lbl, 1)
        stats_row.addWidget(self._mid_lbl, 1)
        stats_row.addWidget(self._wp_lbl, 1)

        root.addLayout(hdr)
        root.addWidget(self._canvas)
        root.addLayout(stats_row)

    def _sync_opts(self) -> None:
        self._canvas.set_options(self._btn_rgb.isChecked(), self._btn_log.isChecked(), self._btn_parade.isChecked())

    def update_histogram(
        self,
        after_rgb: Optional[np.ndarray],
        before_rgb: Optional[np.ndarray] = None,
        black_point: float = 0.0,
        white_point: float = 1.0,
    ) -> None:
        self._canvas.set_data(after_rgb, before_rgb, black_point=black_point, white_point=white_point)
        if after_rgb is not None and after_rgb.size > 0:
            step = max(1, min(after_rgb.shape[0], after_rgb.shape[1]) // 160)
            lum = to_luminance(after_rgb[::step, ::step])
            bp_u8 = int(round(black_point * 255.0))
            wp_u8 = int(round(white_point * 255.0))
            self._bp_lbl.setText(f"BP {bp_u8} ({black_point:.2f})")
            self._mid_lbl.setText(f"Mean {float(np.mean(lum)):.3f}")
            clip = self._canvas._clip_pct
            if clip >= 0.35:
                self._wp_lbl.setText(f"Pk {float(np.max(lum)):.2f} • ⚠ {clip:.1f}%")
                self._wp_lbl.setStyleSheet(f"font-family: Menlo, 'SF Mono', monospace; font-size: 9.5px; color: {PALETTE['accent_red']}; font-weight: 600;")
            else:
                self._wp_lbl.setText(f"Peak {float(np.max(lum)):.2f} • WP {wp_u8}")
                self._wp_lbl.setStyleSheet("font-family: Menlo, 'SF Mono', monospace; font-size: 9.5px;")
        else:
            self._bp_lbl.setText("Black —")
            self._mid_lbl.setText("Mean —")
            self._wp_lbl.setText("Peak —")
