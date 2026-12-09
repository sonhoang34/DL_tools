from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QThread, Signal

import core.backends  # noqa: F401
from .backend_base import BackendRegistry
from .io_utils import read_image_size
from .preprocess_link import map_annotations_to_raw, prepare_autolabel_input
from .types import TaskType


class AutoLabelWorker(QThread):
    """Generic Auto-Label worker delegating to any registered BaseModelBackend."""

    progress_signal = Signal(int, int, str)
    finished_signal = Signal(bool, str, dict, list, object)  # ok, msg, preds, class_names, detected_task

    def __init__(
        self,
        model_path: str,
        image_paths: List[Path],
        task: TaskType,
        conf: float = 0.35,
        iou: float = 0.50,
        device: str = "cpu",
        backend_id: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.image_paths = list(image_paths)
        self.task = task
        self.conf = conf
        self.iou = iou
        self.device = device
        self.backend_id = backend_id
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        prep = None
        try:
            backend = BackendRegistry.resolve_for_model(self.model_path, self.task, self.backend_id)
            paths, prep, inverse, note = prepare_autolabel_input(
                self.model_path, self.image_paths, lambda c, t, m: self.progress_signal.emit(c, t, m)
            )
            predictions, class_names, effective_task = backend.predict_batch(
                model_path=self.model_path,
                image_paths=paths,
                task=self.task,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                progress_cb=lambda c, t, m: self.progress_signal.emit(c, t, m),
                is_stop_requested=lambda: self._stop_requested,
            )
            if prep is not None:
                # Back to the original images: keys and geometry
                remapped = {}
                for key, anns in predictions.items():
                    orig = prep.original(key)
                    if orig in inverse:
                        anns = map_annotations_to_raw(anns, inverse[orig], read_image_size(orig))
                    remapped[orig] = anns
                predictions = remapped
            total_anns = sum(len(v) for v in predictions.values())
            msg = f"[{backend.display_name}] Auto-Label hoàn tất ({effective_task.short_name}): {len(predictions)} ảnh, tạo {total_anns} nhãn."
            if note:
                msg += f"\n{note}"
            self.finished_signal.emit(True, msg, predictions, class_names, effective_task)
        except Exception as ex:
            logging.getLogger("vtdl").exception("%s failed", type(self).__name__)
            self.finished_signal.emit(False, f"Lỗi Auto-Label: {ex}", {}, [], self.task)
        finally:
            if prep is not None:
                prep.cleanup()
