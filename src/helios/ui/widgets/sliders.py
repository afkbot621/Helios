"""Precision darkroom sliders with ergonomic thumbs, nonlinear wavelet curves, bipolar fills & click-to-type."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QLinearGradient, QMouseEvent, QPainter, QPen, QRadialGradient, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from helios.ui.theme import PALETTE


class _SliderTrack(QWidget):
    valueChanged = Signal(float)
    dragFinished = Signal()

    def __init__(
        self,
        minimum: float,
        maximum: float,
        default: float,
        step: float,
        curve_gamma: float = 1.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._default = float(default)
        self._step = float(step)
        self._gamma = max(0.5, float(curve_gamma))
        self._value = float(default)
        self._dragging = False
        self._hovered = False
        self._drag_start_x = 0.0
        self._drag_start_frac = 0.0
        self.setFixedHeight(22)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def value(self) -> float:
        return self._value

    def _val_to_frac(self, val: float) -> float:
        lin = max(0.0, min(1.0, (val - self._min) / max(1e-8, self._max - self._min)))
        if abs(self._gamma - 1.0) < 1e-3:
            return lin
        return lin ** (1.0 / self._gamma)

    def _frac_to_val(self, frac: float) -> float:
        f = max(0.0, min(1.0, frac))
        lin = f if abs(self._gamma - 1.0) < 1e-3 else (f ** self._gamma)
        return self._min + lin * (self._max - self._min)

    def setValue(self, val: float, emit: bool = False) -> None:
        clamped = max(self._min, min(self._max, float(val)))
        if self._step > 0:
            clamped = round(clamped / self._step) * self._step
            clamped = max(self._min, min(self._max, clamped))
        if abs(clamped - self._value) > 1e-7:
            self._value = clamped
            self.update()
            if emit:
                self.valueChanged.emit(self._value)

    def _x_to_frac(self, x: float) -> float:
        pad = 9.0
        usable = max(1.0, self.width() - 2.0 * pad)
        return max(0.0, min(1.0, (x - pad) / usable))

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.setValue(self._default, emit=True)
            self.dragFinished.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus()
            self._dragging = True
            self._drag_start_x = event.position().x()
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._drag_start_frac = self._val_to_frac(self._value)
            else:
                f = self._x_to_frac(event.position().x())
                self._drag_start_frac = f
                self.setValue(self._frac_to_val(f), emit=True)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                dx = event.position().x() - self._drag_start_x
                usable = max(1.0, self.width() - 18.0)
                self.setValue(self._frac_to_val(self._drag_start_frac + (dx / usable) * 0.14), emit=True)
            else:
                self.setValue(self._frac_to_val(self._x_to_frac(event.position().x())), emit=True)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.update()
            self.dragFinished.emit()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(self._default, emit=True)
            self.dragFinished.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Ignore wheel when unfocused so scrolling the inspector panel NEVER accidentally bumps sliders!
        if not self.hasFocus():
            event.ignore()
            return
        d = 1 if event.angleDelta().y() > 0 else -1
        step = max(self._step, (self._max - self._min) * 0.01)
        if abs(self._gamma - 1.0) > 1e-3:
            nf = self._val_to_frac(self._value) + d * 0.015
            self.setValue(self._frac_to_val(nf), emit=True)
        else:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                step = max(self._step, step * 0.25)
            self.setValue(self._value + d * step, emit=True)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        step = max(self._step, (self._max - self._min) * 0.01)
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            step = max(self._step, step * 0.25)
        if event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Up):
            if abs(self._gamma - 1.0) > 1e-3:
                self.setValue(self._frac_to_val(self._val_to_frac(self._value) + 0.015), emit=True)
            else:
                self.setValue(self._value + step, emit=True)
            return
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Down):
            if abs(self._gamma - 1.0) > 1e-3:
                self.setValue(self._frac_to_val(self._val_to_frac(self._value) - 0.015), emit=True)
            else:
                self.setValue(self._value - step, emit=True)
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pad = 9.0
        cy = self.height() / 2.0
        usable = max(1.0, self.width() - 2.0 * pad)
        frac = self._val_to_frac(self._value)
        hx = pad + frac * usable

        # Recessed machined groove (wider & clearer hit target)
        p.setPen(QPen(QColor(PALETTE["border"]), 0.7))
        p.setBrush(QColor(PALETTE["groove"]))
        p.drawRoundedRect(int(pad), int(cy - 2.5), int(usable), 5, 2.5, 2.5)

        # Bipolar fill from 0.0 for negative-to-positive sliders, standard fill otherwise
        is_bipolar = self._min < -1e-6 and self._max > 1e-6
        if is_bipolar:
            zx = pad + self._val_to_frac(0.0) * usable
            left_x = min(zx, hx)
            fill_w = abs(hx - zx)
            if fill_w > 1.0:
                grad = QLinearGradient(left_x, cy, left_x + fill_w, cy)
                grad.setColorAt(0.0, QColor(PALETTE["accent_blue"]))
                grad.setColorAt(1.0, QColor(PALETTE["accent_blue_hi"] if (self._hovered or self._dragging) else PALETTE["accent_ice"]))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(grad)
                p.drawRoundedRect(int(round(left_x)), int(cy - 2.0), max(2, int(round(fill_w))), 4, 2.0, 2.0)
        else:
            fill_w = max(3.0, hx - pad)
            grad = QLinearGradient(pad, cy, hx, cy)
            grad.setColorAt(0.0, QColor(PALETTE["accent_blue"]))
            grad.setColorAt(1.0, QColor(PALETTE["accent_blue_hi"] if (self._hovered or self._dragging) else PALETTE["accent_ice"]))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(grad)
            p.drawRoundedRect(int(pad), int(cy - 2.0), int(round(fill_w)), 4, 2.0, 2.0)

        # Crisp default detent mark
        def_frac = self._val_to_frac(self._default)
        dx = pad + def_frac * usable
        p.setPen(QPen(QColor("#6E778B" if is_bipolar else PALETTE["border_strong"]), 1.2))
        p.drawLine(QPointF(dx, cy - 6.2), QPointF(dx, cy - 3.0))
        p.drawLine(QPointF(dx, cy + 3.0), QPointF(dx, cy + 6.2))

        # Bigger ergonomic spherical thumb with soft glow on hover/drag
        rad = 7.2 if (self._hovered or self._dragging) else 6.1
        if self._hovered or self._dragging:
            p.setPen(Qt.PenStyle.NoPen)
            c_glow = QColor(PALETTE["accent_blue_hi"])
            c_glow.setAlpha(68)
            p.setBrush(c_glow)
            p.drawEllipse(QPointF(hx, cy), rad + 3.4, rad + 3.4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 95))
        p.drawEllipse(QPointF(hx, cy + 1.0), rad + 0.7, rad + 0.7)

        knob = QRadialGradient(hx - rad * 0.28, cy - rad * 0.30, rad * 1.45)
        knob.setColorAt(0.0, QColor("#FFFFFF"))
        knob.setColorAt(0.58, QColor("#EAF0FA"))
        knob.setColorAt(1.0, QColor("#AEBACD"))
        p.setPen(QPen(QColor(PALETTE["accent_blue_hi"] if self._dragging else PALETTE["border_strong"]), 1.25))
        p.setBrush(knob)
        p.drawEllipse(QPointF(hx, cy), rad, rad)


class _ClickableValLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class DarkroomSlider(QWidget):
    """Precision slider with bipolar fill, modified badge highlight, Shift ultra-fine drag & right-click reset."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        default: float,
        step: float = 0.01,
        decimals: int = 2,
        suffix: str = "",
        curve_gamma: float = 1.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._decimals = decimals
        self._suffix = suffix
        self._default = float(default)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 2)
        root.setSpacing(1)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        self._lbl = QLabel(label)
        self._lbl.setMinimumWidth(0)
        self._lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._lbl.setToolTip("Double-click or right-click track to reset • Hold Shift while dragging for ultra-fine control")
        self._val_stack = QStackedWidget()
        self._val_stack.setFixedHeight(18)
        self._val_stack.setFixedWidth(62)

        self._val_lbl = _ClickableValLabel()
        self._val_lbl.setCursor(Qt.CursorShape.IBeamCursor)
        self._val_lbl.setToolTip("Click to type exact value • Double-click / right-click track to reset • Shift+drag for fine control")
        self._val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._val_lbl.clicked.connect(self._begin_inline_edit)

        self._edit = QLineEdit()
        self._edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._edit.setFixedWidth(60)
        self._edit.setStyleSheet(
            "padding: 0px 4px; font-family: 'SF Mono', 'Menlo', monospace; font-size: 10.5px; border-radius: 3px;"
        )
        self._edit.editingFinished.connect(self._commit_inline_edit)

        self._val_stack.addWidget(self._val_lbl)
        self._val_stack.addWidget(self._edit)

        top.addWidget(self._lbl, 1)
        top.addWidget(self._val_stack, 0)

        self._track = _SliderTrack(minimum, maximum, default, step, curve_gamma=curve_gamma)
        self._track.valueChanged.connect(self._on_changed)

        root.addLayout(top)
        root.addWidget(self._track)
        self._apply_val_theme()
        self._update_text(default)

    def _begin_inline_edit(self) -> None:
        v = self._track.value()
        self._edit.setText(f"{int(round(v))}" if self._decimals == 0 else f"{v:.{self._decimals}f}")
        self._val_stack.setCurrentIndex(1)
        self._edit.setFocus()
        self._edit.selectAll()

    def _commit_inline_edit(self) -> None:
        raw = self._edit.text().strip().rstrip(self._suffix.strip())
        try:
            val = float(raw)
            self._track.setValue(val, emit=True)
        except ValueError:
            pass
        self._val_stack.setCurrentIndex(0)

    def _update_text(self, val: float) -> None:
        if self._decimals == 0:
            txt = f"{int(round(val))}{self._suffix}"
        else:
            txt = f"{val:.{self._decimals}f}{self._suffix}"
        self._val_lbl.setText(txt)
        self._apply_val_theme()

    def _on_changed(self, val: float) -> None:
        self._update_text(val)
        self.valueChanged.emit(val)

    def value(self) -> float:
        return self._track.value()

    def _apply_val_theme(self) -> None:
        modified = abs(self._track.value() - self._default) > max(1e-4, self._track._step * 0.25)
        lbl_col = PALETTE["text_primary"] if modified else PALETTE["text_secondary"]
        self._lbl.setStyleSheet(f"color: {lbl_col}; font-size: 11px;")
        val_col = PALETTE["accent_blue_hi"] if modified else PALETTE["badge_text"]
        self._val_lbl.setStyleSheet(
            f"""
            _ClickableValLabel {{
                color: {val_col};
                font-family: 'SF Mono', 'Menlo', monospace;
                font-size: 10.5px;
                font-weight: {600 if modified else 500};
                padding: 0px 4px;
                border-radius: 3px;
                border: 1px solid transparent;
            }}
            _ClickableValLabel:hover {{
                background-color: {PALETTE['bg_elevated']};
                border: 1px solid {PALETTE['border_strong']};
                color: {PALETTE['text_primary']};
            }}
            """
        )

    def apply_theme(self) -> None:
        self._apply_val_theme()
        self._track.update()

    def setValue(self, val: float) -> None:
        self._track.setValue(val, emit=False)
        self._update_text(self._track.value())


class ArrowStepper(QWidget):
    """Ergonomic 18x18 −/+ stepper with click-to-type numeric pill (scroll-safe when unfocused)."""

    valueChanged = Signal(float)

    def __init__(
        self,
        minimum: float,
        maximum: float,
        default: float,
        step: float = 0.05,
        decimals: int = 2,
        tooltip: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._default = float(default)
        self._step = float(step)
        self._decimals = int(decimals)
        self._value = float(default)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        self._btn_down = QPushButton("‹")
        self._btn_down.setObjectName("StepArrow")
        self._btn_down.setToolTip(f"{tooltip} (Decrease)" if tooltip else "Decrease")
        self._btn_down.clicked.connect(lambda: self._step_by(-1))

        self._val_stack = QStackedWidget()
        self._val_stack.setFixedHeight(17)
        self._val_stack.setFixedWidth(32 if self._decimals > 0 else 22)

        self._val_lbl = _ClickableValLabel()
        self._val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._val_lbl.setCursor(Qt.CursorShape.IBeamCursor)
        self._val_lbl.setToolTip(tooltip or "Click to type exact value")
        self._val_lbl.clicked.connect(self._begin_edit)
        self._val_lbl.setStyleSheet(
            f"""
            _ClickableValLabel {{
                background-color: transparent;
                color: {PALETTE['text_secondary']};
                border: 1px solid transparent;
                border-radius: 3px;
                font-family: Menlo, 'SF Mono', monospace;
                font-size: 9.5px;
                padding: 0px 1px;
            }}
            _ClickableValLabel:hover {{
                background-color: {PALETTE['bg_input']};
                border-color: rgba(255,255,255,0.12);
                color: {PALETTE['text_primary']};
            }}
            """
        )

        self._edit = QLineEdit()
        self._edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._edit.setStyleSheet(
            "padding: 0px 1px; font-family: Menlo, 'SF Mono', monospace; font-size: 9.5px; border-radius: 3px;"
        )
        self._edit.editingFinished.connect(self._commit_edit)

        self._val_stack.addWidget(self._val_lbl)
        self._val_stack.addWidget(self._edit)

        self._btn_up = QPushButton("›")
        self._btn_up.setObjectName("StepArrow")
        self._btn_up.setToolTip(f"{tooltip} (Increase)" if tooltip else "Increase")
        self._btn_up.clicked.connect(lambda: self._step_by(1))

        lay.addWidget(self._btn_down)
        lay.addWidget(self._val_stack)
        lay.addWidget(self._btn_up)
        self._refresh_text()

    def _step_by(self, direction: int) -> None:
        self.setFocus()
        fine = 0.2 if (QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier and self._decimals > 0) else 1.0
        self._apply_val(self._value + direction * self._step * fine, emit=True)

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Never steal inspector scroll wheel unless the user explicitly focused this stepper
        if not self.isEnabled() or not self.hasFocus():
            event.ignore()
            return
        d = 1 if event.angleDelta().y() > 0 else -1
        self._step_by(d)
        event.accept()

    def _begin_edit(self) -> None:
        self._edit.setText(f"{int(round(self._value))}" if self._decimals == 0 else f"{self._value:.{self._decimals}f}")
        self._val_stack.setCurrentIndex(1)
        self._edit.setFocus()
        self._edit.selectAll()

    def _commit_edit(self) -> None:
        try:
            self._apply_val(float(self._edit.text().strip()), emit=True)
        except ValueError:
            pass
        self._val_stack.setCurrentIndex(0)

    def _apply_val(self, v: float, emit: bool) -> None:
        clamped = max(self._min, min(self._max, float(v)))
        if self._step > 0:
            clamped = round(clamped / self._step) * self._step
            clamped = max(self._min, min(self._max, clamped))
        if abs(clamped - self._value) > 1e-7:
            self._value = clamped
            self._refresh_text()
            if emit:
                self.valueChanged.emit(self._value)

    def _refresh_text(self) -> None:
        self._val_lbl.setText(f"{int(round(self._value))}" if self._decimals == 0 else f"{self._value:.{self._decimals}f}")

    def value(self) -> float:
        return self._value

    def setValue(self, val: float) -> None:
        self._apply_val(val, emit=False)

    def setRange(self, minimum: float, maximum: float) -> None:
        self._min = float(minimum)
        self._max = max(self._min, float(maximum))
        self._apply_val(self._value, emit=False)


class _LayerCheckBox(QPushButton):
    """Crisp tactile checkbox with custom painted cobalt checkmark indicator."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setChecked(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(20)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box_sz = 14.0
        y0 = (self.height() - box_sz) * 0.5
        p.setPen(QPen(QColor(PALETTE["accent_ice"] if self.isChecked() else PALETTE["border_strong"]), 1.15))
        p.setBrush(QColor(PALETTE["accent_blue"] if self.isChecked() else PALETTE["bg_input"]))
        p.drawRoundedRect(0, int(round(y0)), int(box_sz), int(box_sz), 3.0, 3.0)
        if self.isChecked():
            p.setPen(QPen(QColor("#FFFFFF"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawLine(QPointF(3.0, y0 + 7.2), QPointF(5.8, y0 + 10.2))
            p.drawLine(QPointF(5.8, y0 + 10.2), QPointF(10.8, y0 + 3.8))
        p.setPen(QColor(PALETTE["text_primary"] if self.isChecked() else PALETTE["text_muted"]))
        font = p.font()
        font.setPointSize(11)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.drawText(int(box_sz + 6), 0, max(10, self.width() - int(box_sz + 6)), self.height(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())


class WaveletLayerControl(QFrame):
    """Compact 6-layer wavelet card with nonlinear gain curve (wide 1..25 sweet spot), reset & smart nudge."""

    valueChanged = Signal(float)
    layerChanged = Signal()

    def __init__(
        self,
        title: str,
        default_gain: float = 1.0,
        default_denoise: float = 0.0,
        default_sharpen: float = 0.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("WaveletCard")
        root = QVBoxLayout(self)
        root.setContentsMargins(9, 4, 6, 3)
        root.setSpacing(1)

        # Compact Header Row: [Dot/Chk Label]   Dn ‹val›   Shp ‹val›   [↺]
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(2)

        self._chk = _LayerCheckBox(title)
        self._chk.setChecked(True)
        self._chk.setToolTip(f"Enable or bypass {title} without losing slider values")
        self._chk.toggled.connect(self._on_enable_toggled)

        lbl_dn = QLabel("Dn")
        lbl_dn.setStyleSheet(f"color: {PALETTE['text_muted']}; font-size: 9.5px; font-weight: 600;")
        lbl_dn.setToolTip("Layer Denoise threshold (soft grain reduction)")
        self._dn = ArrowStepper(0.0, 1.0, default_denoise, step=0.05, decimals=2, tooltip="Per-layer Denoise threshold (0.00–1.00)")
        self._dn.valueChanged.connect(lambda _v: (self.update(), self.layerChanged.emit()))

        lbl_shp = QLabel("Shp")
        lbl_shp.setStyleSheet(f"color: {PALETTE['text_muted']}; font-size: 9.5px; font-weight: 600;")
        lbl_shp.setToolTip("Layer Sharpness edge boost (0.00–2.50)")
        self._shp = ArrowStepper(0.0, 2.5, default_sharpen, step=0.05, decimals=2, tooltip="Per-layer Sharpness edge boost (0.00–2.50)")
        self._shp.valueChanged.connect(lambda _v: (self.update(), self.layerChanged.emit()))

        self._btn_rst_layer = QPushButton("↺")
        self._btn_rst_layer.setObjectName("StepArrow")
        self._btn_rst_layer.setToolTip(f"Reset {title} to neutral (Gain 1.00, Dn 0.00, Shp 0.00)")
        self._btn_rst_layer.clicked.connect(self._reset_this_layer)

        hdr.addWidget(self._chk, 1)
        hdr.addWidget(lbl_dn)
        hdr.addWidget(self._dn)
        hdr.addSpacing(3)
        hdr.addWidget(lbl_shp)
        hdr.addWidget(self._shp)
        hdr.addWidget(self._btn_rst_layer)
        root.addLayout(hdr)

        # Clean uncluttered Slider Row: [======●======] [val]  (double-click / right-click resets, Shift ultra-fine)
        srow = QHBoxLayout()
        srow.setContentsMargins(0, 0, 0, 0)
        srow.setSpacing(4)

        self._btn_dec = QPushButton("−")
        self._btn_dec.setObjectName("StepArrow")
        self._btn_dec.setToolTip("Nudge Gain down (Shift ±0.10)")
        self._btn_dec.clicked.connect(lambda: self._nudge_gain(-1))

        self._track = _SliderTrack(0.0, 100.0, default_gain, step=0.05, curve_gamma=2.15)
        self._track.setFixedHeight(18)
        self._track.setToolTip("Nonlinear curve: wide precision 1–25, full 0–100 range • Double-click/Right-click to reset")
        self._track.valueChanged.connect(self._on_gain_changed)

        self._btn_inc = QPushButton("+")
        self._btn_inc.setObjectName("StepArrow")
        self._btn_inc.setToolTip("Nudge Gain up (Shift ±0.10)")
        self._btn_inc.clicked.connect(lambda: self._nudge_gain(1))

        self._val_stack = QStackedWidget()
        self._val_stack.setFixedHeight(17)
        self._val_stack.setFixedWidth(40)
        self._val_lbl = _ClickableValLabel()
        self._val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._val_lbl.setCursor(Qt.CursorShape.IBeamCursor)
        self._val_lbl.setToolTip("Layer gain (1.00 = off, click to type exact value)")
        self._val_lbl.clicked.connect(self._begin_gain_edit)
        self._val_lbl.setStyleSheet(
            f"""
            _ClickableValLabel {{
                color: {PALETTE['badge_text']};
                font-family: Menlo, 'SF Mono', monospace;
                font-size: 10px;
                font-weight: 600;
                padding: 0px 2px;
                border-radius: 3px;
                border: 1px solid transparent;
            }}
            _ClickableValLabel:hover {{
                background-color: {PALETTE['bg_elevated']};
                color: #FFFFFF;
            }}
            """
        )
        self._edit = QLineEdit()
        self._edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._edit.setStyleSheet("padding: 0px 2px; font-family: Menlo, 'SF Mono', monospace; font-size: 10px;")
        self._edit.editingFinished.connect(self._commit_gain_edit)
        self._val_stack.addWidget(self._val_lbl)
        self._val_stack.addWidget(self._edit)

        srow.addWidget(self._track, 1)
        srow.addWidget(self._btn_dec)
        srow.addWidget(self._btn_inc)
        srow.addWidget(self._val_stack)
        root.addLayout(srow)

        self._row_widgets = (self._dn, self._shp, self._btn_dec, self._track, self._btn_inc, self._val_stack)
        self._refresh_gain_text(default_gain)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self._chk.isChecked():
            col = QColor(PALETTE["border"])
        elif self._track.value() > 1.05:
            col = QColor(PALETTE["accent_blue_hi"] if self._shp.value() > 0.01 else PALETTE["accent_blue"])
        elif self._shp.value() > 0.01:
            col = QColor(PALETTE["accent_ice"])
        elif self._dn.value() > 0.01:
            col = QColor(PALETTE["accent_teal"])
        else:
            col = QColor(PALETTE["border_strong"])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        p.drawRoundedRect(2, 5, 3, max(8, self.height() - 10), 1.5, 1.5)

    def _reset_this_layer(self) -> None:
        self._track.setValue(1.0, emit=False)
        self._dn.setValue(0.0)
        self._shp.setValue(0.0)
        self._refresh_gain_text(1.0)
        self.update()
        self.valueChanged.emit(1.0)
        self.layerChanged.emit()

    def _on_enable_toggled(self, checked: bool) -> None:
        for w in self._row_widgets:
            w.setEnabled(checked)
        self.update()
        self.layerChanged.emit()

    def _nudge_gain(self, direction: int) -> None:
        v = self._track.value()
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            step = 0.10
        elif v < 10.0:
            step = 0.50
        elif v < 30.0:
            step = 1.00
        else:
            step = 2.50
        self._track.setValue(v + direction * step, emit=True)

    def _begin_gain_edit(self) -> None:
        self._edit.setText(f"{self._track.value():.2f}")
        self._val_stack.setCurrentIndex(1)
        self._edit.setFocus()
        self._edit.selectAll()

    def _commit_gain_edit(self) -> None:
        try:
            self._track.setValue(float(self._edit.text().strip()), emit=True)
        except ValueError:
            pass
        self._val_stack.setCurrentIndex(0)

    def _refresh_gain_text(self, val: float) -> None:
        self._val_lbl.setText(f"{val:.2f}")

    def _on_gain_changed(self, val: float) -> None:
        self._refresh_gain_text(val)
        self.update()
        self.valueChanged.emit(val)
        self.layerChanged.emit()

    def value(self) -> float:
        return self._track.value()

    def setValue(self, val: float) -> None:
        self._track.setValue(val, emit=False)
        self._refresh_gain_text(self._track.value())
        self.update()

    def denoise(self) -> float:
        return self._dn.value()

    def setDenoise(self, val: float) -> None:
        self._dn.setValue(val)
        self.update()

    def sharpen(self) -> float:
        return self._shp.value()

    def setSharpen(self, val: float) -> None:
        self._shp.setValue(val)
        self.update()

    def isLayerEnabled(self) -> bool:
        return self._chk.isChecked()

    def setLayerEnabled(self, enabled: bool) -> None:
        self._chk.blockSignals(True)
        self._chk.setChecked(bool(enabled))
        self._chk.blockSignals(False)
        for w in self._row_widgets:
            w.setEnabled(bool(enabled))
        self.update()

    def apply_theme(self) -> None:
        self._track.update()
