from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from core.anomaly_engine import AnomalyDetector, compute_auroc
from core.backend_base import BaseModelBackend, EvalResult, SampleEvalRecord
from core.io_utils import collect_images, get_app_dir, imread_unicode
from core.metrics_utils import compute_prf_from_cm, render_confusion_matrix_image
from core.types import TaskType


class ResNetAnomalyBackend(BaseModelBackend):
    backend_id = "resnet18_anomaly"
    display_name = "ResNet18 PatchCore-Lite (Anomaly)"
    supported_tasks = {TaskType.ANOMALY}
    model_extensions = (".npz",)

    def list_models(self, task: TaskType) -> List[Tuple[str, str]]:
        return [("resnet18_patchcore", "ResNet18 Memory-Bank Anomaly")]

    def evaluate(
        self,
        task: TaskType,
        model_path: str,
        test_path: str,
        conf: float,
        iou: float,
        device: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> EvalResult:
        root = Path(test_path).resolve()
        det = AnomalyDetector(device_str=device)
        det.load(model_path)

        ok_imgs, ng_imgs = [], []
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            if sub.name.lower() in ("ok", "good", "normal"):
                ok_imgs.extend(collect_images(sub, recursive=True))
            else:
                ng_imgs.extend(collect_images(sub, recursive=True))

        if not ok_imgs and not ng_imgs:
            raise ValueError("Thư mục Test Anomaly cần có thư mục con 'OK' (hoặc 'good') và thư mục lỗi 'NG'.")

        pairs = [(p, 0, "OK") for p in ok_imgs] + [(p, 1, "NG") for p in ng_imgs]
        labels, scores = [], []
        samples: List[SampleEvalRecord] = []
        cm = np.zeros((2, 2), dtype=np.int32)

        t0 = time.perf_counter()
        for idx, (img_p, y_true, true_str) in enumerate(pairs):
            img = imread_unicode(img_p)
            if img is None:
                continue
            score, overlay = det.predict(img)
            y_pred = 1 if score >= det.threshold else 0
            pred_str = "NG" if y_pred == 1 else "OK"
            labels.append(y_true)
            scores.append(score)
            cm[y_true, y_pred] += 1
            is_err = y_true != y_pred
            note = "Lọt lỗi (FN)" if (y_true == 1 and y_pred == 0) else ("Báo giả (FP)" if (y_true == 0 and y_pred == 1) else "Chính xác")
            samples.append(SampleEvalRecord(str(img_p), true_str, pred_str, score, is_err, note, overlay))
            if progress_cb:
                progress_cb(idx + 1, len(pairs), f"Đánh giá Anomaly {img_p.name}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
        auroc = compute_auroc(labels, scores)
        _, prec, rec, f1 = compute_prf_from_cm(cm)
        escape_rate = float(cm[1, 0] / max(1, cm[1, :].sum()))
        overkill_rate = float(cm[0, 1] / max(1, cm[0, :].sum()))
        cm_path = render_confusion_matrix_image(cm, ["OK", "NG"], get_app_dir() / "runs" / "eval" / "cm_anomaly.png")

        return EvalResult(
            task=TaskType.ANOMALY,
            metrics={
                "AUROC": auroc,
                "F1-Score": f1,
                "Precision": prec,
                "Recall": rec,
                "Ngưỡng (Threshold)": det.threshold,
                "Tỷ lệ lọt lỗi (FN)": escape_rate,
                "Tỷ lệ báo giả (FP)": overkill_rate,
                "Tốc độ (ms/ảnh)": elapsed_ms,
            },
            class_names=["OK", "NG"],
            confusion_matrix=cm,
            cm_image_path=cm_path,
            samples=samples,
            speed_ms=elapsed_ms,
            summary_text=f"[Anomaly] Đánh giá ({len(samples)} ảnh): AUROC={auroc*100:.2f}%, F1={f1*100:.2f}%, Lọt lỗi={escape_rate*100:.1f}%",
        )
