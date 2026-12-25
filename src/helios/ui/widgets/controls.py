"""Reusable matte darkroom controls: SegmentedControl and CollapsibleSection."""

from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from helios.ui.icons import make_icon
from helios.ui.theme import PALETTE


class SegmentedControl(QFrame):
    """Recessed borderless segmented pill control with subtle elevated active tab."""

    currentIndexChanged = Signal(int)
    currentTextChanged = Signal(str)

    def __init__(self, options: Sequence[str], default_index: int = 0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)

        self._options = list(options)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for idx, text in enumerate(self._options):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            if idx == default_index:
                btn.setChecked(True)
            btn.clicked.connect(lambda _=False, i=idx: self._on_clicked(i))
            self._group.addButton(btn, idx)
            lay.addWidget(btn, 1)
        self.apply_theme()

    def apply_theme(self) -> None:
        self.setStyleSheet(
            f"SegmentedControl {{ background-color: {PALETTE['bg_input']}; border: 1px solid rgba(255,255,255,0.055); border-radius: 7px; }}"
        )
        b_qss = (
            f"""
            QPushButton {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 5px;
                padding: 3px 4px;
                font-size: 10.5px;
                font-weight: 500;
                color: {PALETTE['text_secondary']};
            }}
            QPushButton:hover {{
                color: {PALETTE['text_primary']};
                background: {PALETTE['hover_overlay']};
            }}
            QPushButton:checked {{
                background-color: {PALETTE['bg_elevated']};
                border: 1px solid rgba(255, 255, 255, 0.085);
                color: #FFFFFF;
                font-weight: 600;
            }}
            QPushButton:checked:hover {{
                background-color: #2B3240;
            }}
            """
        )
        for btn in self._group.buttons():
            btn.setStyleSheet(b_qss)

    def _on_clicked(self, idx: int) -> None:
        self.currentIndexChanged.emit(idx)
        self.currentTextChanged.emit(self._options[idx])

    def currentIndex(self) -> int:
        return self._group.checkedId()

    def currentText(self) -> str:
        idx = self.currentIndex()
        return self._options[idx] if 0 <= idx < len(self._options) else ""

    def setCurrentIndex(self, idx: int) -> None:
        btn = self._group.button(idx)
        if btn is not None:
            btn.setChecked(True)


class CollapsibleSection(QFrame):
    """Clean collapsible inspector section with subtle hairline separator."""

    resetClicked = Signal()
    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        expanded: bool = True,
        show_reset: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PanelSection")

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 6, 12, 9)
        root.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(4)

        self._title = title.replace("&", "&&")
        self._expanded = expanded
        self._btn = QPushButton(f" {self._title}")
        self._btn.setObjectName("SectionHeaderBtn")
        self._btn.setMinimumWidth(0)
        self._btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._btn.setIcon(make_icon("chevron_down" if expanded else "chevron_right", PALETTE["text_muted"], 11))
        self._btn.setIconSize(QSize(11, 11))
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn.clicked.connect(self.toggle)
        hdr.addWidget(self._btn, 1)

        self._reset_btn: Optional[QToolButton] = None
        if show_reset:
            self._reset_btn = QToolButton()
            self._reset_btn.setIcon(make_icon("reset", PALETTE["text_muted"], 12))
            self._reset_btn.setToolTip(f"Reset {title}")
            self._reset_btn.setFixedSize(20, 20)
            self._reset_btn.clicked.connect(self.resetClicked.emit)
            hdr.addWidget(self._reset_btn)

        root.addLayout(hdr)

        self._body = QWidget()
        self._body_lay = QVBoxLayout(self._body)
        self._body_lay.setContentsMargins(0, 0, 0, 0)
        self._body_lay.setSpacing(5)
        self._body.setVisible(expanded)
        root.addWidget(self._body)

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._body.setVisible(self._expanded)
        self._btn.setIcon(make_icon("chevron_down" if self._expanded else "chevron_right", PALETTE["text_muted"], 11))
        self.updateGeometry()
        p = self.parentWidget()
        if p is not None:
            p.updateGeometry()
        self.toggled.emit(self._expanded)

    def apply_theme(self) -> None:
        self._btn.setIcon(make_icon("chevron_down" if self._expanded else "chevron_right", PALETTE["text_muted"], 11))
        if self._reset_btn is not None:
            self._reset_btn.setIcon(make_icon("reset", PALETTE["text_muted"], 12))

    def body_layout(self) -> QVBoxLayout:
        return self._body_lay
