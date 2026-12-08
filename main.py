from __future__ import annotations

import sys

from core.io_utils import ensure_local_yolo_config


def main() -> int:
    ensure_local_yolo_config()
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.theme import DARK_INDUSTRIAL_QSS

    app = QApplication(sys.argv)
    app.setApplicationName("VisionTrainDL Studio V2")
    app.setStyleSheet(DARK_INDUSTRIAL_QSS)

    win = MainWindow()
    win.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

