"""Sleek macOS/darkroom pill toggle switch with restrained sage/steel tone."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget


from helios.ui.theme import PALETTE


class _SwitchPill(QWidget):
    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._checked = checked
        self.setFixedSize(32, 17)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, val: bool, emit: bool = False) -> None:
        b = bool(val)
        if b != self._checked:
            self._checked = b
            self.update()
            if emit:
                self.toggled.emit(self._checked)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self._checked, emit=True)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._checked:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(PALETTE["accent_blue"]))
            tx = self.width() - 8.5
        else:
            p.setPen(QPen(QColor(255, 255, 255, 18), 1))
            p.setBrush(QColor("#20252F"))
            tx = 8.5
        p.drawRoundedRect(1, 1, self.width() - 2, self.height() - 2, 7.5, 7.5)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFFFFF") if self._checked else QColor("#7E8899"))
        p.drawEllipse(QPointF(tx, self.height() / 2.0), 5.6, 5.6)


class ToggleSwitch(QWidget):
    """Labeled pill toggle switch matching neutral dark/light theme."""

    toggled = Signal(bool)

    def __init__(self, label: str, checked: bool = False, bold: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bold = bold
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(8)
        self._lbl = QLabel(label)
        self._lbl.setMinimumWidth(0)
        self._lbl.setWordWrap(True)
        self._lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.apply_theme()
        self._lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pill = _SwitchPill(checked=checked)
        self._pill.toggled.connect(self.toggled.emit)
        lay.addWidget(self._lbl, 1)
        lay.addWidget(self._pill)

    def apply_theme(self) -> None:
        if self._bold:
            self._lbl.setStyleSheet(f"font-weight: 600; color: {PALETTE['text_primary']};")
        else:
            self._lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 11px;")
        if hasattr(self, "_pill"):
            self._pill.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pill.setChecked(not self._pill.isChecked(), emit=True)

    def isChecked(self) -> bool:
        return self._pill.isChecked()

    def setChecked(self, val: bool, emit: bool = False) -> None:
        self._pill.setChecked(val, emit=emit)

    def click(self) -> None:
        self._pill.setChecked(not self._pill.isChecked(), emit=True)
