"""Application launcher for Helios."""

from __future__ import annotations

import sys

from PySide6.QtGui import QFontDatabase, QIcon
from PySide6.QtWidgets import QApplication

from helios import __version__
from helios.ui.icons import make_brand_pixmap
from helios.ui.main_window import HeliosMainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Helios")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Helios")
    sys_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    if sys_font.pointSize() > 0:
        sys_font.setPointSize(12)
    app.setFont(sys_font)
    app.setWindowIcon(QIcon(make_brand_pixmap(128)))
    win = HeliosMainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
