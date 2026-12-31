from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PySide6.QtCore import QThread, Signal

import core.backends  # noqa: F401  # ensure built-in backends are registered
from .backend_base import BackendRegistry, TrainCallbacks, TrainConfig
from .preprocess_link import attach_preprocess_to_model
from .types import TaskType


def get_available_devices() -> List[Tuple[str, str]]:
    """Return list of (device_value, display_label)."""
    devices: List[Tuple[str, str]] = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            devices.append((str(i), f"GPU {i}: {name}"))
    devices.append(("cpu", "CPU"))
    return devices


def list_backends_for_task(task: TaskType, trainable_only: bool = False) -> List[Tuple[str, str]]:
    return [
        (b.backend_id, b.display_name)
        for b in BackendRegistry.for_task(task)
        if not trainable_only or b.supports_training
    ]


def list_models_for_task(task: TaskType, backend_id: Optional[str] = None) -> List[Tuple[str, str]]:
    backends = [BackendRegistry.get(backend_id)] if backend_id else BackendRegistry.for_task(task)
    if not backends:
        return []
    return backends[0].list_models(task)


class TrainWorker(QThread):
    """Generic training worker delegating to any registered BaseModelBackend."""

    log_signal = Signal(str)
    epoch_metrics_signal = Signal(dict)
    finished_signal = Signal(bool, str, str)  # (ok, message, best_model_path)

    def __init__(self, cfg: TrainConfig, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self._stop_requested = False
        self._log_lines: List[str] = []
        self.log_signal.connect(self._log_lines.append)

    def request_stop(self) -> None:
        self._stop_requested = True
        self.log_signal.emit("Đang yêu cầu dừng train an toàn sau khi hoàn tất epoch hiện tại...")

    def _write_log(self, best_path: str) -> None:
        try:
            from .run_dirs import run_dir_of_model

            if best_path and Path(best_path).exists():
                (run_dir_of_model(best_path) / "train_log.txt").write_text("\n".join(self._log_lines), encoding="utf-8")
        except Exception:
            logging.getLogger("vtdl").exception("Could not write train_log.txt")

    def run(self) -> None:
        try:
            backend = BackendRegistry.resolve_for_model(self.cfg.model_path, self.cfg.task, self.cfg.backend_id)
            callbacks = TrainCallbacks(
                on_log=lambda m: self.log_signal.emit(m),
                on_epoch=lambda payload: self.epoch_metrics_signal.emit(payload),
                is_stop_requested=lambda: self._stop_requested,
            )
            best_path, msg = backend.train(self.cfg, callbacks)
            try:
                note = attach_preprocess_to_model(self.cfg.dataset_path, best_path)
                if note:
                    self.log_signal.emit(note)
            except Exception as ex:
                self.log_signal.emit(f"Cảnh báo: không ghi được thông tin tiền xử lý cho model: {ex}")
            self.log_signal.emit(msg)
            self._write_log(best_path)
            self.finished_signal.emit(True, msg, best_path)
        except Exception as ex:
            logging.getLogger("vtdl").exception("%s failed", type(self).__name__)
            self.log_signal.emit(f"LỖI TRAIN: {ex}")
            self.finished_signal.emit(False, f"Lỗi huấn luyện: {ex}", "")
