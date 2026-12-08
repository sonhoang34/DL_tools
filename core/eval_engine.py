from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QThread, Signal

import core.backends  # noqa: F401
from .backend_base import BackendRegistry, EvalResult, SampleEvalRecord  # re-export for UI
from .types import TaskType


class _StopRequested(Exception):
    pass


class EvalWorker(QThread):
    """Generic test-set evaluation worker delegating to any registered BaseModelBackend."""

    progress_signal = Signal(int, int, str)
    finished_signal = Signal(bool, str, object)  # ok, msg, EvalResult

    def __init__(
        self,
        task: TaskType,
        model_path: str,
        test_path: str,
        conf: float = 0.25,
        iou: float = 0.50,
        device: str = "cpu",
        backend_id: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.task = task
        self.model_path = model_path
        self.test_path = test_path
        self.conf = conf
        self.iou = iou
        self.device = device
        self.backend_id = backend_id
        self._stop_requested = False

    def request_stop(self) -> None:
        """Stop at the next progress report (works for every backend without API changes)."""
        self._stop_requested = True

    def _progress(self, cur: int, total: int, msg: str) -> None:
        if self._stop_requested:
            raise _StopRequested()
        self.progress_signal.emit(cur, total, msg)

    def run(self) -> None:
        try:
            backend = BackendRegistry.resolve_for_model(self.model_path, self.task, self.backend_id)
            res = backend.evaluate(
                task=self.task,
                model_path=self.model_path,
                test_path=self.test_path,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                progress_cb=self._progress,
            )
            self.finished_signal.emit(True, res.summary_text, res)
        except _StopRequested:
            self.finished_signal.emit(False, "Đã dừng đánh giá theo yêu cầu.", None)
        except Exception as ex:
            self.finished_signal.emit(False, f"Lỗi đánh giá: {ex}", None)
