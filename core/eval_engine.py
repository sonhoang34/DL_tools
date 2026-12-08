from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QThread, Signal

import core.backends  # noqa: F401
from .backend_base import BackendRegistry, EvalResult, SampleEvalRecord  # re-export for UI
from .types import TaskType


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
                progress_cb=lambda c, t, m: self.progress_signal.emit(c, t, m),
            )
            self.finished_signal.emit(True, res.summary_text, res)
        except Exception as ex:
            self.finished_signal.emit(False, f"Lỗi đánh giá: {ex}", None)
