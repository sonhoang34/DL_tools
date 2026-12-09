from __future__ import annotations

import csv
import inspect
import logging
import shutil
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal

import core.backends  # noqa: F401
from .backend_base import BackendRegistry, EvalResult, SampleEvalRecord  # re-export for UI
from .preprocess_link import prepare_eval_input
from .run_dirs import model_label, new_run_dir
from .types import TaskType


class _StopRequested(Exception):
    pass


def format_metric(key: str, v: float) -> str:
    if any(x in key for x in ("Accuracy", "Precision", "Recall", "F1", "mAP", "AUROC", "Tỷ lệ")):
        return f"{v * 100:.2f}%"
    if key.startswith("Số "):
        return f"{int(round(v))}"
    if "Ngưỡng" in key:
        return f"{v:.4f}"
    return f"{v:.3f}"


def write_eval_csv(res: EvalResult, samples_csv: Path, model_path: str = "", test_path: str = "") -> Path:
    """Per-image results + a <name>_metrics.csv table (utf-8-sig so Excel shows Vietnamese)."""
    samples_csv = Path(samples_csv)
    samples_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics_csv = samples_csv.with_name(samples_csv.stem + "_metrics.csv")
    with open(samples_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["Ảnh", "Đường dẫn", "Thực tế", "Dự đoán", "Score", "Sai", "Ghi chú"])
        for smp in res.samples:
            w.writerow([Path(smp.image_path).name, smp.image_path, smp.true_label, smp.pred_label,
                        f"{smp.confidence:.6f}", int(smp.is_error), smp.note])
    with open(metrics_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["Chỉ số", "Giá trị", "Hiển thị"])
        for k, v in res.metrics.items():
            w.writerow([k, f"{v:.6f}", format_metric(k, v)])
        w.writerow([])
        w.writerow(["Bài toán", res.task.short_name])
        w.writerow(["Model", model_path])
        w.writerow(["Tập Test", test_path])
        w.writerow(["Tóm tắt", res.summary_text.replace("\n", " | ")])
    return metrics_csv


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
        prep = None
        out_dir: Optional[Path] = None
        ok = False
        try:
            backend = BackendRegistry.resolve_for_model(self.model_path, self.task, self.backend_id)
            # Every evaluation gets its own runs/eval/<time>_<task>_<model>/ folder
            out_dir = new_run_dir("eval", self.task, model_label(self.model_path))
            extra = {"out_dir": str(out_dir)} if "out_dir" in inspect.signature(backend.evaluate).parameters else {}
            # Same preprocessing as the training data (if the model recorded one and the test set is raw)
            test_path, prep, note = prepare_eval_input(self.task, self.model_path, self.test_path, self._progress)
            res = backend.evaluate(
                task=self.task,
                model_path=self.model_path,
                test_path=test_path,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                progress_cb=self._progress,
                **extra,
            )
            if not res.out_dir:
                res.out_dir = str(out_dir)
            if prep is not None:
                for smp in res.samples:
                    smp.image_path = prep.original(smp.image_path)
                    for obj in smp.objects:
                        pts = prep.to_raw_points(smp.image_path, obj.get("points", []))
                        if obj.get("shape") == "bbox" and len(pts) == 2:
                            # a box rotated back may no longer be axis aligned: keep its 4 corners
                            (x1, y1), (x2, y2) = obj["points"]
                            pts = prep.to_raw_points(smp.image_path, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                            obj["shape"] = "poly"
                        obj["points"] = pts
            if note:
                res.summary_text = f"{res.summary_text}\n{note}"
            try:
                write_eval_csv(res, Path(res.out_dir) / "results.csv", self.model_path, self.test_path)
            except Exception:
                logging.getLogger("vtdl").exception("Could not write eval CSV")
            ok = True
            self.finished_signal.emit(True, f"{res.summary_text}\nKết quả lưu tại: {res.out_dir}", res)
        except _StopRequested:
            self.finished_signal.emit(False, "Đã dừng đánh giá theo yêu cầu.", None)
        except Exception as ex:
            logging.getLogger("vtdl").exception("%s failed", type(self).__name__)
            self.finished_signal.emit(False, f"Lỗi đánh giá: {ex}", None)
        finally:
            if prep is not None:
                prep.cleanup()
            if not ok and out_dir is not None and out_dir.is_dir() and not any(out_dir.iterdir()):
                shutil.rmtree(out_dir, ignore_errors=True)  # failed / stopped run: leave no empty folder
