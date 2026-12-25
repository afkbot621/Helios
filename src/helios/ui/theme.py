"""Velvety Observatory Slate dark studio theme with sapphire-ice focal accents and zero dead-black voids."""

from __future__ import annotations

from helios.ui.icons import ensure_chevron_asset

PALETTE = {
    "mode": "dark",
    "bg_canvas": "#0E1219",
    "bg_window": "#12161E",
    "bg_panel": "#171C26",
    "bg_card": "#1D232F",
    "bg_elevated": "#273041",
    "bg_input": "#141923",
    "border": "#242B38",
    "border_strong": "#323B4D",
    "text_primary": "#EEF1F6",
    "text_secondary": "#9BA5B6",
    "text_muted": "#677285",
    "accent_blue": "#5288DF",
    "accent_blue_hi": "#80AEF5",
    "accent_ice": "#6BB0DF",
    "accent_teal": "#42BEA6",
    "accent_green": "#4ADE80",
    "accent_amber": "#F5B84B",
    "accent_red": "#F27474",
    "groove": "#11151E",
    "plot_bg": "#121720",
    "plot_grid": "#1E2635",
    "menubar_bg": "#141821",
    "menu_bg": "#1C222D",
    "statusbar_bg": "#131720",
    "topbar_top": "#1A202B",
    "topbar_bot": "#151A23",
    "btn_top": "#262E3C",
    "btn_bot": "#1F2633",
    "btn_hover_top": "#30394A",
    "btn_hover_bot": "#262E3C",
    "btn_top_border": "#3A4456",
    "btn_checked_top": "#2D384D",
    "btn_checked_bot": "#242E40",
    "btn_checked_text": "#F5F7FB",
    "subtle_top": "#273040",
    "subtle_bot": "#202836",
    "subtle_text": "#E5EBF5",
    "ctrl_top": "#1E2430",
    "ctrl_bot": "#181D27",
    "ctrl_top_border": "#313B4D",
    "badge_text": "#D6DDEA",
    "scroll_handle": "#2F3849",
    "hover_overlay": "rgba(255, 255, 255, 0.06)",
    "sel_overlay": "rgba(82, 136, 223, 0.25)",
}


def build_qss() -> str:
    chevron_path = ensure_chevron_asset()
    p = PALETTE
    return f"""
QMainWindow, QDialog {{
    background-color: {p["bg_window"]};
    color: {p["text_primary"]};
    font-family: ".AppleSystemUIFont", "SF Pro Text", "Segoe UI", "Inter", "Noto Sans", "Helvetica Neue", Arial;
    font-size: 12px;
}}

QWidget {{
    background-color: transparent;
    color: {p["text_primary"]};
    font-family: ".AppleSystemUIFont", "SF Pro Text", "Segoe UI", "Inter", "Noto Sans", "Helvetica Neue", Arial;
    font-size: 12px;
}}

QLabel, QCheckBox, QRadioButton, QGroupBox {{
    background-color: transparent;
}}

QMenuBar {{
    background-color: {p["menubar_bg"]};
    color: {p["text_secondary"]};
    border-bottom: 1px solid {p["border"]};
    padding: 2px 8px;
    font-size: 11.5px;
}}

QMenuBar::item {{
    padding: 3px 9px;
    border-radius: 5px;
    background: transparent;
}}

QMenuBar::item:selected {{
    background-color: {p["bg_elevated"]};
    color: {p["text_primary"]};
}}

QMenu {{
    background-color: {p["menu_bg"]};
    color: {p["text_primary"]};
    border: 1px solid {p["border_strong"]};
    border-radius: 8px;
    padding: 4px;
}}

QMenu::item {{
    padding: 5px 22px 5px 12px;
    border-radius: 5px;
}}

QMenu::item:selected {{
    background-color: {p["sel_overlay"]};
    color: #FFFFFF;
}}

QMenu::separator {{
    height: 1px;
    background-color: {p["border"]};
    margin: 4px 8px;
}}

QFrame#TopBar {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p["topbar_top"]}, stop:1 {p["topbar_bot"]});
    border-bottom: 1px solid {p["border"]};
}}

QFrame#ToolRail {{
    background-color: {p["bg_panel"]};
    border-right: 1px solid {p["border"]};
}}

QFrame#DockPanel {{
    background-color: {p["bg_panel"]};
    border-right: 1px solid {p["border"]};
}}

QFrame#InspectorDock {{
    background-color: {p["bg_panel"]};
    border-left: 1px solid {p["border"]};
}}

QFrame#ViewportBay {{
    background-color: {p["bg_window"]};
}}

QFrame#ViewportWell {{
    background-color: {p["bg_canvas"]};
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 10px;
}}

QFrame#Card {{
    background-color: {p["bg_card"]};
    border: 1px solid rgba(255, 255, 255, 0.055);
    border-radius: 8px;
}}

QFrame#Card QLabel, QFrame#WaveletCard QLabel, QFrame#WaveletCard QCheckBox {{
    background-color: transparent;
}}

QFrame#StageFooter {{
    background-color: {p["menubar_bg"]};
    border-top: 1px solid {p["border"]};
}}

QToolTip {{
    background-color: #1D222C;
    color: {p["text_primary"]};
    border: 1px solid {p["border_strong"]};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
}}

QFrame#PanelSection {{
    background-color: transparent;
    border-bottom: 1px solid {p["border"]};
}}

QFrame#StatusBar {{
    background-color: {p["statusbar_bg"]};
    border-top: 1px solid {p["border"]};
}}

QLabel#SectionTitle {{
    color: {p["text_secondary"]};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.7px;
}}

QLabel#MutedLabel {{
    color: {p["text_secondary"]};
    font-size: 11px;
}}

QLabel#ValueBadge {{
    color: {p["badge_text"]};
    background-color: {p["bg_input"]};
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 5px;
    padding: 2px 7px;
    font-family: Menlo, "SF Mono", monospace;
    font-size: 10px;
    font-weight: 500;
}}

QPushButton {{
    background-color: {p["btn_bot"]};
    color: {p["text_primary"]};
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {p["btn_hover_top"]};
    border-color: rgba(255, 255, 255, 0.16);
}}

QPushButton:pressed {{
    background-color: {p["bg_elevated"]};
}}

QPushButton:checked {{
    background-color: {p["btn_checked_top"]};
    border: 1px solid rgba(120, 166, 240, 0.55);
    color: {p["btn_checked_text"]};
    font-weight: 600;
}}

QPushButton:checked:hover {{
    background-color: #323B4D;
    border-color: rgba(120, 166, 240, 0.75);
}}

QPushButton:disabled {{
    background-color: #161920;
    color: #4F5663;
    border: 1px solid rgba(255, 255, 255, 0.03);
}}

QPushButton#MiniPill {{
    background-color: transparent;
    border: 1px solid rgba(255, 255, 255, 0.07);
    padding: 3px 7px;
    font-size: 10px;
    font-weight: 500;
    color: {p["text_secondary"]};
    border-radius: 5px;
}}

QPushButton#MiniPill:hover {{
    background-color: {p["hover_overlay"]};
    color: {p["text_primary"]};
    border-color: rgba(255, 255, 255, 0.14);
}}

QPushButton#MiniPill:checked {{
    background-color: {p["bg_elevated"]};
    border-color: rgba(120, 166, 240, 0.48);
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton#StepArrow {{
    padding: 0px;
    font-size: 11px;
    font-weight: 600;
    border-radius: 4px;
    min-width: 16px;
    max-width: 16px;
    min-height: 16px;
    max-height: 16px;
    background-color: transparent;
    color: {p["text_muted"]};
    border: 1px solid transparent;
}}

QPushButton#StepArrow:hover {{
    background-color: {p["bg_elevated"]};
    color: {p["text_primary"]};
    border-color: rgba(255, 255, 255, 0.12);
}}

QPushButton#StepArrow:disabled {{
    color: #383E4A;
}}

QFrame#WaveletCard {{
    background-color: #1B212C;
    border: 1px solid rgba(255, 255, 255, 0.045);
    border-radius: 7px;
}}

QFrame#WaveletCard:hover {{
    background-color: #212836;
    border-color: rgba(128, 174, 245, 0.16);
}}

QCheckBox {{
    color: {p["text_primary"]};
    spacing: 5px;
    font-size: 11px;
    font-weight: 600;
}}

QCheckBox::indicator {{
    width: 13px;
    height: 13px;
    border-radius: 3px;
    border: 1px solid {p["border_strong"]};
    background-color: {p["bg_input"]};
}}

QCheckBox::indicator:checked {{
    background-color: {p["accent_blue"]};
    border-color: {p["accent_blue_hi"]};
}}

QPushButton#PrimaryAction {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #5489DC, stop:1 #3F71C2);
    color: #FFFFFF;
    border: 1px solid #3C6AB5;
    border-top-color: #74A3ED;
    font-weight: 600;
}}

QPushButton#PrimaryAction:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #6295E6, stop:1 #4B7DCE);
}}

QPushButton#SubtleAction {{
    background-color: {p["subtle_top"]};
    color: {p["subtle_text"]};
    border: 1px solid rgba(255, 255, 255, 0.08);
    font-weight: 600;
}}

QPushButton#SubtleAction:hover {{
    border-color: rgba(255, 255, 255, 0.18);
    background-color: #2E3543;
}}

QPushButton#SectionHeaderBtn {{
    background-color: transparent;
    border: none;
    padding: 4px 2px;
    text-align: left;
    color: {p["text_secondary"]};
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.4px;
}}

QPushButton#SectionHeaderBtn:hover {{
    color: {p["text_primary"]};
}}

QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px;
}}

QToolButton:hover {{
    background-color: {p["hover_overlay"]};
}}

QToolButton:checked {{
    background-color: {p["btn_checked_top"]};
    border: 1px solid rgba(120, 166, 240, 0.42);
}}

QToolButton:disabled {{
    color: #464C59;
}}

QToolButton#RailButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px;
}}

QToolButton#RailButton:hover {{
    background-color: {p["hover_overlay"]};
}}

QToolButton#RailButton:checked {{
    background-color: {p["bg_elevated"]};
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left: 2.5px solid {p["accent_blue_hi"]};
}}

QFrame#ViewportHud {{
    background-color: rgba(12, 14, 19, 210);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 7px;
}}

QPushButton#HudBtn {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 10px;
    font-weight: 500;
    color: {p["text_secondary"]};
}}

QPushButton#HudBtn:hover {{
    background-color: rgba(255, 255, 255, 0.08);
    color: {p["text_primary"]};
}}

QPushButton#HudBtn:checked {{
    background-color: {p["bg_elevated"]};
    border-color: rgba(120, 166, 240, 0.45);
    color: #FFFFFF;
    font-weight: 600;
}}

QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background-color: {p["ctrl_bot"]};
    color: {p["text_primary"]};
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 6px;
    padding: 5px 28px 5px 9px;
    font-size: 11px;
    font-weight: 500;
    selection-background-color: {p["accent_blue"]};
    selection-color: #FFFFFF;
}}

QComboBox:hover {{
    border-color: rgba(255, 255, 255, 0.20);
}}

QComboBox:on, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus {{
    border-color: {p["accent_blue"]};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border: none;
    background: transparent;
}}

QComboBox::down-arrow {{
    image: url({chevron_path});
    width: 11px;
    height: 11px;
}}

QComboBox QAbstractItemView {{
    background-color: {p["menu_bg"]};
    color: {p["text_primary"]};
    border: 1px solid {p["border_strong"]};
    border-radius: 7px;
    selection-background-color: {p["sel_overlay"]};
    selection-color: #FFFFFF;
    outline: none;
    padding: 4px;
}}

QComboBox QAbstractItemView::item {{
    padding: 5px 10px;
    border-radius: 4px;
    min-height: 20px;
}}

QComboBox QAbstractItemView::item:hover {{
    background-color: #263042;
    color: #FFFFFF;
}}

QListWidget {{
    background-color: {p["bg_input"]};
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 7px;
    outline: none;
    padding: 4px;
}}

QListWidget::item {{
    padding: 6px 8px;
    border-radius: 6px;
    margin-bottom: 3px;
    border: 1px solid transparent;
}}

QListWidget::item:hover {{
    background-color: {p["hover_overlay"]};
}}

QListWidget::item:selected {{
    background-color: {p["sel_overlay"]};
    border: 1px solid rgba(120, 166, 240, 0.45);
    color: {p["text_primary"]};
}}

QScrollArea {{
    border: none;
    background-color: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 5px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: {p["scroll_handle"]};
    border-radius: 2.5px;
    min-height: 24px;
}}

QScrollBar::handle:vertical:hover {{
    background: #3F485A;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QProgressBar {{
    background-color: {p["bg_input"]};
    border: none;
    border-radius: 3px;
    height: 5px;
    text-align: center;
}}

QProgressBar::chunk {{
    background-color: {p["accent_blue"]};
    border-radius: 2.5px;
}}

QSplitter::handle {{
    background-color: {p["border"]};
}}
"""


DARKROOM_QSS = build_qss()
