from __future__ import annotations

import sys

from core.io_utils import ensure_local_yolo_config


def main() -> int:
    ensure_local_yolo_config()
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication, QMessageBox

    from core.app_logging import get_logger, setup_logging
    from ui.main_window import MainWindow
    from ui.theme import DARK_INDUSTRIAL_QSS

    app = QApplication(sys.argv)
    app.setApplicationName("VisionTrainDL Studio V2")
    app.setStyleSheet(DARK_INDUSTRIAL_QSS)

    class _ErrorBridge(QObject):
        # Signals are queued across threads, so errors raised anywhere surface safely in the GUI thread
        error = Signal(str, str)

    bridge = _ErrorBridge()
    showing = {"on": False}

    def _show_error(summary: str, log_path: str) -> None:
        if showing["on"]:
            return
        showing["on"] = True
        try:
            QMessageBox.critical(
                None,
                "Lỗi không mong muốn",
                f"{summary}\n\nChi tiết đã được ghi vào:\n{log_path}\n\nỨng dụng vẫn tiếp tục chạy; nên lưu công việc.",
            )
        finally:
            showing["on"] = False

    bridge.error.connect(_show_error)
    log_path = setup_logging(on_unhandled=lambda summary, path: bridge.error.emit(summary, path))
    get_logger().info("Khởi động ứng dụng (log: %s)", log_path)

    win = MainWindow()
    win.showMaximized()
    code = app.exec()
    get_logger().info("Thoát ứng dụng (mã %s)", code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
