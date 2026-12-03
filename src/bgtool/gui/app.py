"""Application entry point for bgtool GUI."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from bgtool.gui.main_window import MainWindow


def main() -> int:
    """Launch the bgtool PySide6 desktop application."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    assert isinstance(app, QApplication)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
