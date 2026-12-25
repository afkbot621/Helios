"""Hardware-crisp obsidian darkroom viewport with cobalt-ice accents, A/B snapshot indicator, split curtain, AP mesh, anchor box, and ruler."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QWidget

from helios.engine.align_stack import AlignmentPoint
from helios.engine.detect import DetectionResult
from helios.engine.identify import TargetIdentification
from helios.ui.theme import PALETTE


class ViewportTool(str, Enum):
    PAN = "pan"
    ROI = "roi"
    ANCHOR = "anchor"
    AP_EDIT = "ap_edit"
    MEASURE = "measure"


def _numpy_to_qpixmap(img_rgb: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(np.clip(img_rgb * 255.0, 0.0, 255.0).astype(np.uint8))
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class DarkroomViewport(QWidget):
    """Interactive planetary/lunar darkroom canvas."""

    cursorMoved = Signal(int, int, float, float, float)
    zoomChanged = Signal(float)
    anchorChanged = Signal(tuple)
    roiChanged = Signal(tuple)
    apPointAdded = Signal(int, int)
    apPointRemoved = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(400, 320)

        self._after_arr: Optional[np.ndarray] = None
        self._before_arr: Optional[np.ndarray] = None
        self._after_pm: Optional[QPixmap] = None
        self._before_pm: Optional[QPixmap] = None
        self._before_pm_key: Optional[tuple] = None
        self._before_label = "Before • Raw"
        self._source_depth_label = "32f Stack"
        self._show_clipping = False
        self._clip_pm: Optional[QPixmap] = None
        self._clip_pm_key: Optional[tuple] = None

        self._zoom = 1.0
        self._fit_mode = True
        self._pan = QPointF(0.0, 0.0)
        self._last_mouse = QPointF(0.0, 0.0)
        self._drag_mode: Optional[str] = None

        self._split_enabled = False
        self._split_ratio = 0.5
        self._side_by_side = False
        self._flash_before = False
        self._show_loupe = False
        self._loupe_pos: Optional[QPointF] = None

        self._tool = ViewportTool.PAN
        self._show_ap_grid = True
        self._show_measure_grid = False
        self._show_detection = True
        self._aps: List[AlignmentPoint] = []
        self._detection: Optional[DetectionResult] = None
        self._target_id: Optional[TargetIdentification] = None
        self._anchor_box: Optional[Tuple[int, int, int, int]] = None
        self._roi_box: Optional[Tuple[int, int, int, int]] = None
        self._measure_pts: Optional[Tuple[QPointF, QPointF]] = None

    def set_images(
        self,
        after_rgb: Optional[np.ndarray],
        before_rgb: Optional[np.ndarray] = None,
        before_label: str = "Before • Raw",
        reset_fit: bool = False,
    ) -> None:
        self._after_arr = after_rgb
        b_arr = before_rgb if before_rgb is not None else after_rgb
        self._before_arr = b_arr
        self._before_label = before_label
        self._after_pm = _numpy_to_qpixmap(self._after_arr) if self._after_arr is not None else None
        if b_arr is not None:
            b_key = (int(b_arr.ctypes.data), b_arr.shape)
            if b_key != self._before_pm_key or self._before_pm is None:
                self._before_pm = _numpy_to_qpixmap(b_arr)
                self._before_pm_key = b_key
        else:
            self._before_pm = None
            self._before_pm_key = None
        if reset_fit:
            self._fit_mode = True
            self._pan = QPointF(0.0, 0.0)
        self.update()

    def set_overlays(
        self,
        aps: Optional[List[AlignmentPoint]] = None,
        detection: Optional[DetectionResult] = None,
        target_id: Optional[TargetIdentification] = None,
        anchor_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        if aps is not None:
            self._aps = aps
        if detection is not None:
            self._detection = detection
        if target_id is not None:
            self._target_id = target_id
        if anchor_box is not None or (target_id is not None and anchor_box is None):
            self._anchor_box = anchor_box
        self.update()

    def set_source_depth_label(self, label: str) -> None:
        self._source_depth_label = label
        self.update()

    def set_show_clipping(self, show: bool) -> None:
        self._show_clipping = bool(show)
        self._clip_pm = None
        self._clip_pm_key = None
        self.update()

    def zoom_by(self, factor: float) -> None:
        if self._after_pm is None:
            return
        new_z = float(np.clip(self.effective_zoom() * factor, 0.15, 12.0))
        self._fit_mode = False
        self._zoom = new_z
        self.update()
        self.zoomChanged.emit(new_z)

    def _refresh_clip_pixmap(self) -> None:
        if not self._show_clipping or self._after_arr is None:
            self._clip_pm = None
            self._clip_pm_key = None
            return
        key = (int(self._after_arr.ctypes.data), self._after_arr.shape)
        if key == self._clip_pm_key and self._clip_pm is not None:
            return
        arr = self._after_arr
        h, w = arr.shape[:2]
        hi = np.max(arr, axis=2) >= 0.995
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[hi] = (248, 65, 85, 185)
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self._clip_pm = QPixmap.fromImage(qimg)
        self._clip_pm_key = key

    def set_split_enabled(self, enabled: bool) -> None:
        self._split_enabled = bool(enabled)
        if self._split_enabled:
            self._side_by_side = False
        self.update()

    def set_side_by_side(self, enabled: bool) -> None:
        self._side_by_side = bool(enabled)
        if self._side_by_side:
            self._split_enabled = False
        self.update()

    def set_flash_before(self, enabled: bool) -> None:
        self._flash_before = bool(enabled)
        self.update()

    def set_show_loupe(self, enabled: bool) -> None:
        self._show_loupe = bool(enabled)
        self.setCursor(Qt.CursorShape.BlankCursor if self._show_loupe else Qt.CursorShape.OpenHandCursor)
        self.update()

    def leaveEvent(self, event) -> None:
        if self._loupe_pos is not None:
            self._loupe_pos = None
            if self._show_loupe:
                self.update()

    def set_show_ap_grid(self, enabled: bool) -> None:
        self._show_ap_grid = enabled
        self.update()

    def set_show_detection(self, enabled: bool) -> None:
        self._show_detection = enabled
        self.update()

    def set_show_measure_grid(self, enabled: bool) -> None:
        self._show_measure_grid = enabled
        self.update()

    def set_tool(self, tool: ViewportTool) -> None:
        self._tool = tool
        self.setCursor(
            Qt.CursorShape.CrossCursor
            if tool in (ViewportTool.ANCHOR, ViewportTool.AP_EDIT, ViewportTool.MEASURE, ViewportTool.ROI)
            else Qt.CursorShape.OpenHandCursor
        )

    def clear_interactive_overlays(self) -> None:
        self._measure_pts = None
        self._roi_box = None
        self.update()

    def fit_to_view(self) -> None:
        self._fit_mode = True
        self._pan = QPointF(0.0, 0.0)
        self.update()
        self.zoomChanged.emit(self.effective_zoom())

    def set_zoom_100(self) -> None:
        self._fit_mode = False
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()
        self.zoomChanged.emit(1.0)

    def effective_zoom(self) -> float:
        if self._after_pm is None or self._after_pm.isNull():
            return 1.0
        if self._fit_mode:
            zw = (self.width() - 36.0) / max(1, self._after_pm.width())
            zh = (self.height() - 36.0) / max(1, self._after_pm.height())
            return max(0.1, min(zw, zh))
        return self._zoom

    def _image_rect(self) -> QRectF:
        if self._after_pm is None or self._after_pm.isNull():
            return QRectF()
        z = self.effective_zoom()
        dw = self._after_pm.width() * z
        dh = self._after_pm.height() * z
        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        return QRectF(cx - dw / 2.0, cy - dh / 2.0, dw, dh)

    def _widget_to_image(self, pt: QPointF) -> QPointF:
        rect = self._image_rect()
        z = self.effective_zoom()
        if rect.isEmpty() or z <= 0:
            return QPointF(0.0, 0.0)
        return QPointF((pt.x() - rect.left()) / z, (pt.y() - rect.top()) / z)

    def _image_to_widget(self, pt: QPointF) -> QPointF:
        rect = self._image_rect()
        z = self.effective_zoom()
        return QPointF(rect.left() + pt.x() * z, rect.top() + pt.y() * z)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._after_pm is None:
            return
        cur_z = self.effective_zoom()
        factor = 1.15 if event.angleDelta().y() > 0 else (1.0 / 1.15)
        new_z = float(np.clip(cur_z * factor, 0.15, 12.0))
        self._fit_mode = False
        self._zoom = new_z
        self.update()
        self.zoomChanged.emit(new_z)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._tool == ViewportTool.AP_EDIT and self._after_pm is not None:
            img_pt = self._widget_to_image(pos)
            ix, iy = int(round(img_pt.x())), int(round(img_pt.y()))
            if event.button() == Qt.MouseButton.LeftButton:
                self.apPointAdded.emit(ix, iy)
            elif event.button() == Qt.MouseButton.RightButton:
                self.apPointRemoved.emit(ix, iy)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._last_mouse = pos

        if self._split_enabled:
            sx = self._split_ratio * self.width()
            if abs(pos.x() - sx) < 12.0:
                self._drag_mode = "split"
                return

        if self._tool == ViewportTool.MEASURE and self._after_pm is not None:
            img_pt = self._widget_to_image(pos)
            self._measure_pts = (img_pt, img_pt)
            self._drag_mode = "measure"
            self.update()
        elif self._tool == ViewportTool.ROI and self._after_pm is not None:
            img_pt = self._widget_to_image(pos)
            self._drag_mode = "roi"
            self._roi_start = img_pt
        elif self._tool == ViewportTool.ANCHOR and self._after_pm is not None:
            img_pt = self._widget_to_image(pos)
            self._drag_mode = "anchor"
            self._anchor_start = img_pt
        else:
            self._drag_mode = "pan"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._loupe_pos = pos

        if self._after_arr is not None:
            ip = self._widget_to_image(pos)
            ix, iy = int(ip.x()), int(ip.y())
            h, w, _ = self._after_arr.shape
            if 0 <= ix < w and 0 <= iy < h:
                px = self._after_arr[iy, ix]
                self.cursorMoved.emit(ix, iy, float(px[0]), float(px[1]), float(px[2]))
        if self._show_loupe and self._drag_mode is None:
            self.update()

        if self._drag_mode == "split":
            self._split_ratio = float(np.clip(pos.x() / max(1, self.width()), 0.05, 0.95))
            self.update()
            return

        if self._drag_mode == "pan":
            delta = pos - self._last_mouse
            self._pan += delta
            self._last_mouse = pos
            self.update()
            return

        if self._drag_mode == "measure" and self._measure_pts is not None:
            self._measure_pts = (self._measure_pts[0], self._widget_to_image(pos))
            self.update()
            return

        if self._drag_mode == "anchor":
            p0 = self._anchor_start
            p1 = self._widget_to_image(pos)
            x0, y0 = int(min(p0.x(), p1.x())), int(min(p0.y(), p1.y()))
            bw, bh = max(32, int(abs(p1.x() - p0.x()))), max(32, int(abs(p1.y() - p0.y())))
            self._anchor_box = (x0, y0, bw, bh)
            self.update()

        if self._drag_mode == "roi":
            p0 = self._roi_start
            p1 = self._widget_to_image(pos)
            x0, y0 = int(min(p0.x(), p1.x())), int(min(p0.y(), p1.y()))
            bw, bh = max(48, int(abs(p1.x() - p0.x()))), max(48, int(abs(p1.y() - p0.y())))
            self._roi_box = (x0, y0, bw, bh)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "anchor" and self._anchor_box is not None:
            self.anchorChanged.emit(self._anchor_box)
        if self._drag_mode == "roi" and self._roi_box is not None:
            self.roiChanged.emit(self._roi_box)
        self._drag_mode = None
        if self._tool == ViewportTool.PAN:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.fit_to_view()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.effective_zoom() < 2.0)

        p.fillRect(self.rect(), QColor(PALETTE["bg_canvas"]))

        if self._after_pm is None:
            # Sleek observatory welcome card with minimalist Blue Planet emblem, corner reticles & format badges
            from helios.ui.icons import make_brand_pixmap
            cx_w, cy_w = self.width() / 2.0, self.height() / 2.0
            card_w, card_h = min(460.0, self.width() - 48.0), 232.0
            card = QRectF(cx_w - card_w / 2.0, cy_w - card_h / 2.0, card_w, card_h)

            # Subtle ambient radial glow behind emblem (lifts empty canvas cleanly off flat black)
            from PySide6.QtGui import QRadialGradient
            glow = QRadialGradient(cx_w, cy_w - 28.0, max(240.0, self.width() * 0.42))
            glow.setColorAt(0.0, QColor(82, 136, 223, 44))
            glow.setColorAt(0.55, QColor(34, 46, 68, 22))
            glow.setColorAt(1.0, QColor(14, 18, 25, 0))
            p.fillRect(self.rect(), glow)

            # Astronomical reticle corner brackets inside viewport
            p.setPen(QPen(QColor(107, 176, 223, 82), 1.25))
            bl = 18.0
            for sx, sy, dx, dy in (
                (22, 22, 1, 1),
                (self.width() - 22, 22, -1, 1),
                (22, self.height() - 22, 1, -1),
                (self.width() - 22, self.height() - 22, -1, -1),
            ):
                p.drawLine(QPointF(sx, sy), QPointF(sx + dx * bl, sy))
                p.drawLine(QPointF(sx, sy), QPointF(sx, sy + dy * bl))

            p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
            p.setBrush(QColor(25, 31, 43, 228))
            p.drawRoundedRect(card, 14, 14)

            pm_logo = make_brand_pixmap(54)
            p.drawPixmap(int(cx_w - 27), int(card.top() + 26), pm_logo)

            ft = QFont(p.font())
            ft.setPointSize(15)
            ft.setWeight(QFont.Weight.DemiBold)
            p.setFont(ft)
            p.setPen(QColor(PALETTE["text_primary"]))
            p.drawText(QRectF(card.left(), card.top() + 92, card.width(), 24), Qt.AlignmentFlag.AlignCenter, "Drop a Capture to Begin")

            fs = QFont(p.font())
            fs.setPointSize(11)
            fs.setWeight(QFont.Weight.Normal)
            p.setFont(fs)
            p.setPen(QColor(PALETTE["text_secondary"]))
            p.drawText(
                QRectF(card.left() + 18, card.top() + 119, card.width() - 36, 20),
                Qt.AlignmentFlag.AlignCenter,
                "Planetary stacking, Wavelets, Deblock & Color Calibration",
            )

            # Format pills
            chips = ["SER v3", "MP4 / MOV / AVI", "FITS", "RAW / DNG", "TIFF / PNG / JPG"]
            fc = QFont(p.font())
            fc.setPointSize(9)
            fc.setBold(True)
            p.setFont(fc)
            fm_c = QFontMetrics(fc)
            chip_ws = [fm_c.horizontalAdvance(c) + 18.0 for c in chips]
            tot_w = sum(chip_ws) + 6.0 * (len(chips) - 1)
            cx_cur = cx_w - tot_w / 2.0
            for ch_txt, cw_i in zip(chips, chip_ws):
                cr = QRectF(cx_cur, card.top() + 152, cw_i, 21)
                p.setPen(QPen(QColor("#364A6E"), 1.0))
                p.setBrush(QColor(28, 36, 52, 220))
                p.drawRoundedRect(cr, 5, 5)
                p.setPen(QColor("#BBD3F8"))
                p.drawText(cr, Qt.AlignmentFlag.AlignCenter, ch_txt)
                cx_cur += cw_i + 6.0

            fh = QFont(p.font())
            fh.setPointSize(9)
            fh.setBold(False)
            p.setFont(fh)
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(
                QRectF(card.left(), card.bottom() - 36, card.width(), 18),
                Qt.AlignmentFlag.AlignCenter,
                "⌘O Open   •   Space Play   •   S Split   •   L Loupe   •   \\ Before   •   G AP Grid",
            )
            return

        rect = self._image_rect()
        split_x = self._split_ratio * self.width()

        if self._flash_before and self._before_pm is not None:
            p.drawPixmap(rect, self._before_pm, QRectF(self._before_pm.rect()))
            p.save()
            pill_fb = QRectF(self.width() / 2.0 - 94.0, 14.0, 188.0, 24.0)
            p.setPen(QPen(QColor("#88AEEC"), 1.2))
            p.setBrush(QColor(14, 18, 28, 232))
            p.drawRoundedRect(pill_fb, 6.0, 6.0)
            p.setPen(QColor("#EAECEF"))
            p.drawText(pill_fb, Qt.AlignmentFlag.AlignCenter, f"{self._before_label} (\\)")
            p.restore()
        elif self._side_by_side and self._before_pm is not None:
            half_w = self.width() * 0.5
            iw, ih = max(1, self._after_pm.width()), max(1, self._after_pm.height())
            zw = max(0.1, (half_w - 28.0) / iw)
            zh = max(0.1, (self.height() - 64.0) / ih)
            sz = min(zw, zh)
            dw, dh = iw * sz, ih * sz
            left_r = QRectF(half_w * 0.5 - dw * 0.5, self.height() * 0.5 - dh * 0.5, dw, dh)
            right_r = QRectF(half_w + half_w * 0.5 - dw * 0.5, self.height() * 0.5 - dh * 0.5, dw, dh)
            p.save()
            p.setClipRect(QRectF(0, 0, half_w, self.height()))
            p.drawPixmap(left_r, self._before_pm, QRectF(self._before_pm.rect()))
            p.restore()

            p.save()
            p.setClipRect(QRectF(half_w, 0, half_w, self.height()))
            p.drawPixmap(right_r, self._after_pm, QRectF(self._after_pm.rect()))
            if self._show_clipping:
                self._refresh_clip_pixmap()
                if self._clip_pm is not None:
                    p.drawPixmap(right_r, self._clip_pm, QRectF(self._clip_pm.rect()))
            p.restore()

            p.save()
            p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.2))
            p.drawLine(QPointF(half_w, 0), QPointF(half_w, self.height()))
            lb = QRectF(max(12.0, half_w - 126.0), 14.0, 116.0, 22.0)
            la = QRectF(half_w + 10.0, 14.0, 124.0, 22.0)
            p.setBrush(QColor(14, 15, 18, 215))
            p.drawRoundedRect(lb, 4, 4)
            p.drawRoundedRect(la, 4, 4)
            p.setPen(QColor(PALETTE["text_secondary"]))
            p.drawText(lb, Qt.AlignmentFlag.AlignCenter, self._before_label)
            p.setPen(QColor("#EAECEF"))
            p.drawText(la, Qt.AlignmentFlag.AlignCenter, "After • Processed")
            p.restore()
        elif self._split_enabled and self._before_pm is not None:
            p.save()
            p.setClipRect(QRectF(0, 0, split_x, self.height()))
            p.drawPixmap(rect, self._before_pm, QRectF(self._before_pm.rect()))
            p.restore()

            p.save()
            p.setClipRect(QRectF(split_x, 0, self.width() - split_x, self.height()))
            p.drawPixmap(rect, self._after_pm, QRectF(self._after_pm.rect()))
            p.restore()
        else:
            p.drawPixmap(rect, self._after_pm, QRectF(self._after_pm.rect()))

        if self._show_clipping and not self._side_by_side and not self._flash_before:
            self._refresh_clip_pixmap()
            if self._clip_pm is not None:
                p.drawPixmap(rect, self._clip_pm, QRectF(self._clip_pm.rect()))

        if self._show_measure_grid:
            p.save()
            p.setPen(QPen(QColor(79, 134, 247, 75), 1, Qt.PenStyle.DotLine))
            for frac in [0.25, 0.5, 0.75]:
                gx = rect.left() + rect.width() * frac
                gy = rect.top() + rect.height() * frac
                p.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))
                p.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))
            p.restore()

        if self._show_ap_grid and self._aps:
            z = self.effective_zoom()
            scale = 1.0
            if self._after_arr is not None and self._detection is not None:
                det_w = self._detection.mask.shape[1] if self._detection.mask.ndim == 2 else self._after_arr.shape[1]
                if det_w > 0 and self._after_arr.shape[1] != det_w:
                    scale = self._after_arr.shape[1] / float(det_w)
            p.save()
            for ap in self._aps:
                half = (ap.size * scale) / 2.0
                tl = self._image_to_widget(QPointF(ap.x * scale - half, ap.y * scale - half))
                side = ap.size * scale * z
                p.setPen(QPen(QColor(52, 211, 153, 105), 0.85))
                p.setBrush(QColor(52, 211, 153, 6))
                p.drawRect(QRectF(tl.x(), tl.y(), side, side))
                ctr = self._image_to_widget(QPointF(ap.x * scale, ap.y * scale))
                p.setBrush(QColor(52, 211, 153, 195))
                p.drawEllipse(ctr, 1.4, 1.4)
            p.restore()

        if self._roi_box is not None:
            rx, ry, rw, rh = self._roi_box
            tl = self._image_to_widget(QPointF(rx, ry))
            br = self._image_to_widget(QPointF(rx + rw, ry + rh))
            rbox = QRectF(tl, br)
            p.save()
            # Dim region outside crop ROI while keeping the selected crop bright
            from PySide6.QtGui import QPainterPath
            dim = QPainterPath()
            dim.addRect(QRectF(self.rect()))
            dim.addRect(rbox)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(5, 6, 9, 95))
            p.drawPath(dim)

            p.setPen(QPen(QColor(132, 174, 240, 225), 1.35, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(rbox)
            # Tactile 4-corner handles
            p.setPen(QPen(QColor("#111317"), 1.0))
            p.setBrush(QColor("#EAECEF"))
            for corner in (rbox.topLeft(), rbox.topRight(), rbox.bottomLeft(), rbox.bottomRight()):
                p.drawRect(QRectF(corner.x() - 3.0, corner.y() - 3.0, 6.0, 6.0))
            p.fillRect(QRectF(rbox.left(), max(4.0, rbox.top() - 19), 96, 17), QColor(14, 16, 22, 230))
            p.setPen(QColor("#BFDBFE"))
            p.drawText(int(rbox.left() + 6), int(max(16.0, rbox.top() - 6)), f"ROI {rw}×{rh}")
            p.restore()

        if self._show_detection and self._detection is not None and self._detection.mode.value != "Surface (Anchor)":
            det = self._detection
            if self._after_arr is not None and det.mask.shape[1] > 0:
                s = self._after_arr.shape[1] / float(det.mask.shape[1])
            else:
                s = 1.0
            ctr = self._image_to_widget(QPointF(det.center_x * s, det.center_y * s))
            p.save()
            p.setPen(QPen(QColor(PALETTE["accent_blue_hi"]), 1.2))
            p.drawLine(QPointF(ctr.x() - 8, ctr.y()), QPointF(ctr.x() + 8, ctr.y()))
            p.drawLine(QPointF(ctr.x(), ctr.y() - 8), QPointF(ctr.x(), ctr.y() + 8))
            if det.ellipse is not None and not self._aps:
                (ecx, ecy), (ew, eh), eang = det.ellipse
                w_ctr = self._image_to_widget(QPointF(ecx * s, ecy * s))
                z = self.effective_zoom()
                p.translate(w_ctr)
                p.rotate(eang)
                p.setPen(QPen(QColor(96, 165, 250, 155), 1.1, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(0, 0), (ew * s * z) / 2.0, (eh * s * z) / 2.0)
            p.restore()

        # Surface Anchor Box (Ice Blue with corner grips)
        if self._anchor_box is not None:
            ax, ay, aw, ah = self._anchor_box
            tl = self._image_to_widget(QPointF(ax, ay))
            br = self._image_to_widget(QPointF(ax + aw, ay + ah))
            box = QRectF(tl, br)
            p.save()
            p.setPen(QPen(QColor(PALETTE["accent_ice"]), 1.5))
            p.setBrush(QColor(56, 189, 248, 16))
            p.drawRect(box)
            p.setPen(QPen(QColor("#111317"), 1.0))
            p.setBrush(QColor(PALETTE["accent_ice"]))
            for corner in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
                p.drawRect(QRectF(corner.x() - 2.6, corner.y() - 2.6, 5.2, 5.2))
            p.fillRect(QRectF(box.left(), max(4.0, box.top() - 18), 78, 17), QColor(11, 13, 17, 225))
            p.setPen(QColor(PALETTE["accent_ice"]))
            f = QFont(p.font())
            f.setPointSize(10)
            f.setBold(True)
            p.setFont(f)
            p.drawText(int(box.left() + 5), int(max(16.0, box.top() - 5)), "Anchor [01]")
            p.restore()

        # Measure Ruler Overlay (Sky Blue)
        if self._measure_pts is not None:
            p0_i, p1_i = self._measure_pts
            p0 = self._image_to_widget(p0_i)
            p1 = self._image_to_widget(p1_i)
            dist = float(np.hypot(p1_i.x() - p0_i.x(), p1_i.y() - p0_i.y()))
            ang = float(np.rad2deg(np.arctan2(p1_i.y() - p0_i.y(), p1_i.x() - p0_i.x())))
            p.save()
            p.setPen(QPen(QColor(PALETTE["accent_blue_hi"]), 1.6))
            p.drawLine(p0, p1)
            p.setBrush(QColor(PALETTE["accent_ice"]))
            p.drawEllipse(p0, 3.2, 3.2)
            p.drawEllipse(p1, 3.2, 3.2)
            mid = QPointF((p0.x() + p1.x()) / 2.0 + 8, (p0.y() + p1.y()) / 2.0 - 8)
            p.fillRect(QRectF(mid.x(), mid.y() - 14, 118, 18), QColor(11, 13, 17, 220))
            p.setPen(QColor("#E2E8F0"))
            p.drawText(int(mid.x() + 5), int(mid.y() - 1), f"{dist:.1f} px  ({ang:.1f}°)")
            p.restore()

        # Split Curtain Handle & Labels
        if self._split_enabled and not self._flash_before and not self._side_by_side:
            p.save()
            p.setPen(QPen(QColor(226, 232, 240, 185), 1.2))
            p.drawLine(QPointF(split_x, 0), QPointF(split_x, self.height()))
            cy = self.height() / 2.0
            p.setBrush(QColor("#151922"))
            p.setPen(QPen(QColor("#CBD5E1"), 1.4))
            p.drawEllipse(QPointF(split_x, cy), 12.5, 12.5)
            p.setPen(QPen(QColor("#EAECEF"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawLine(QPointF(split_x - 3.2, cy - 3.2), QPointF(split_x - 6.0, cy))
            p.drawLine(QPointF(split_x - 6.0, cy), QPointF(split_x - 3.2, cy + 3.2))
            p.drawLine(QPointF(split_x + 3.2, cy - 3.2), QPointF(split_x + 6.0, cy))
            p.drawLine(QPointF(split_x + 6.0, cy), QPointF(split_x + 3.2, cy + 3.2))

            p.setPen(QPen(QColor(PALETTE["border_strong"]), 1))
            p.setBrush(QColor(14, 15, 18, 210))
            b_rect = QRectF(max(12.0, split_x - 118), 14, 108, 22)
            a_rect = QRectF(min(self.width() - 125.0, split_x + 10), 14, 114, 22)
            p.drawRoundedRect(b_rect, 4, 4)
            p.drawRoundedRect(a_rect, 4, 4)
            p.setPen(QColor(PALETTE["text_secondary"]))
            p.drawText(b_rect, Qt.AlignmentFlag.AlignCenter, self._before_label)
            p.setPen(QColor("#EAECEF"))
            p.drawText(a_rect, Qt.AlignmentFlag.AlignCenter, "After • Processed")
            p.restore()

        # Floating AI Target Pill (top-left, tightly fitted with QFontMetrics)
        if self._target_id is not None:
            p.save()
            label_txt = f"{self._target_id.target_name}  •  {self._target_id.confidence * 100:.0f}%"
            fm = QFontMetrics(p.font())
            tw = fm.horizontalAdvance(label_txt)
            pill = QRectF(14, 14, tw + 34.0, 26)
            p.setPen(QPen(QColor(PALETTE["border_strong"]), 1))
            p.setBrush(QColor(18, 20, 25, 220))
            p.drawRoundedRect(pill, 6, 6)
            p.setBrush(QColor("#82A4DB"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(26, 27), 3.4, 3.4)
            p.setPen(QColor(PALETTE["text_primary"]))
            p.drawText(int(pill.left() + 22), int(pill.top() + 17), label_txt)
            p.restore()

        # Subtle bottom-left resolution + real bit-depth + live zoom badge (tightly fitted with QFontMetrics)
        if self._after_arr is not None:
            p.save()
            ah, aw, _ = self._after_arr.shape
            z_pct = int(round(self.effective_zoom() * 100.0))
            info = f"{aw}×{ah} px • {self._source_depth_label} • {z_pct}%"
            if self._show_ap_grid and self._aps:
                info += f" • {len(self._aps)} APs"
            fm = QFontMetrics(p.font())
            bw = fm.horizontalAdvance(info) + 18.0
            badge = QRectF(14, self.height() - 32, bw, 20)
            p.setPen(QPen(QColor(PALETTE["border_strong"]), 1))
            p.setBrush(QColor(11, 13, 17, 215))
            p.drawRoundedRect(badge, 5, 5)
            p.setPen(QColor(PALETTE["text_secondary"]))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, info)
            p.restore()

        # Optical 3.5x Glass Inspection Loupe
        if self._show_loupe and self._loupe_pos is not None and self._after_arr is not None:
            from PySide6.QtGui import QPainterPath
            lp = self._loupe_pos
            use_before = False
            src_pm = self._after_pm
            src_arr = self._after_arr
            img_pt = self._widget_to_image(lp)
            if self._flash_before and self._before_pm is not None and self._before_arr is not None:
                use_before = True
            elif self._side_by_side and self._before_pm is not None and self._before_arr is not None:
                half_w = self.width() * 0.5
                iw, ih = max(1, self._after_pm.width()), max(1, self._after_pm.height())
                sz = min(max(0.1, (half_w - 28.0) / iw), max(0.1, (self.height() - 64.0) / ih))
                dw, dh = iw * sz, ih * sz
                if lp.x() < half_w:
                    use_before = True
                    ox = half_w * 0.5 - dw * 0.5
                else:
                    ox = half_w + half_w * 0.5 - dw * 0.5
                oy = self.height() * 0.5 - dh * 0.5
                img_pt = QPointF((lp.x() - ox) / sz, (lp.y() - oy) / sz)
            elif self._split_enabled and self._before_pm is not None and self._before_arr is not None:
                if lp.x() < split_x:
                    use_before = True
            if use_before and self._before_pm is not None and self._before_arr is not None:
                src_pm = self._before_pm
                src_arr = self._before_arr

            ih, iw = src_arr.shape[:2]
            ix_f, iy_f = float(img_pt.x()), float(img_pt.y())
            if src_pm is not None and -8.0 <= ix_f <= iw + 8.0 and -8.0 <= iy_f <= ih + 8.0:
                rad = 74.0
                mag = 3.5
                src_half = rad / mag
                src_rect = QRectF(ix_f - src_half, iy_f - src_half, src_half * 2.0, src_half * 2.0)
                dst_rect = QRectF(lp.x() - rad, lp.y() - rad, rad * 2.0, rad * 2.0)

                p.save()
                clip = QPainterPath()
                clip.addEllipse(lp, rad, rad)
                p.setClipPath(clip)
                p.fillRect(dst_rect, QColor("#050608"))
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
                p.drawPixmap(dst_rect, src_pm, src_rect)
                # Fine crosshair reticle with center gap
                p.setPen(QPen(QColor(154, 197, 255, 165), 1.0))
                p.drawLine(QPointF(lp.x() - 16, lp.y()), QPointF(lp.x() - 4, lp.y()))
                p.drawLine(QPointF(lp.x() + 4, lp.y()), QPointF(lp.x() + 16, lp.y()))
                p.drawLine(QPointF(lp.x(), lp.y() - 16), QPointF(lp.x(), lp.y() - 4))
                p.drawLine(QPointF(lp.x(), lp.y() + 4), QPointF(lp.x(), lp.y() + 16))
                p.restore()

                # Machined metallic bezel
                p.save()
                p.setPen(QPen(QColor("#0B0D12"), 3.2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(lp, rad + 1.0, rad + 1.0)
                p.setPen(QPen(QColor("#88AEEC" if not use_before else "#94A3B8"), 1.6))
                p.drawEllipse(lp, rad, rad)
                # Readout pill beneath glass
                ix_c = max(0, min(iw - 1, int(round(ix_f))))
                iy_c = max(0, min(ih - 1, int(round(iy_f))))
                rgb = src_arr[iy_c, ix_c]
                tag = "RAW" if use_before else "OUT"
                l_txt = f"3.5× {tag}  ({ix_c},{iy_c})  R{int(round(rgb[0]*255))} G{int(round(rgb[1]*255))} B{int(round(rgb[2]*255))}"
                fl = QFont("Menlo", 8)
                p.setFont(fl)
                fml = QFontMetrics(fl)
                lw = fml.horizontalAdvance(l_txt) + 14.0
                ly = min(self.height() - 24.0, lp.y() + rad + 6.0)
                lx = max(6.0, min(self.width() - lw - 6.0, lp.x() - lw * 0.5))
                lr = QRectF(lx, ly, lw, 18.0)
                p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.0))
                p.setBrush(QColor(11, 14, 20, 232))
                p.drawRoundedRect(lr, 4.0, 4.0)
                p.setPen(QColor("#DCE8FC"))
                p.drawText(lr, Qt.AlignmentFlag.AlignCenter, l_txt)
                p.restore()
