from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from core.anomaly_engine import AnomalyDetector, compute_auroc
from core.backend_base import BaseModelBackend, EvalResult, SampleEvalRecord
from core.io_utils import collect_images, get_app_dir, imread_unicode
from core.metrics_utils import compute_prf_from_cm, render_confusion_matrix_image
from core.run_dirs import model_label, new_run_dir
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
        out_dir: Optional[str] = None,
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

        t0 = time.perf_counter()
        for idx, (img_p, y_true, true_str) in enumerate(pairs):
            img = imread_unicode(img_p)
            if img is None:
                continue
            score, overlay = det.predict(img)
            labels.append(y_true)
            scores.append(score)
            # Decision fields are filled by apply_anomaly_threshold()
            samples.append(SampleEvalRecord(str(img_p), true_str, "", score, False, "", overlay))
            if progress_cb:
                progress_cb(idx + 1, len(pairs), f"Đánh giá Anomaly {img_p.name}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
        result = EvalResult(
            task=TaskType.ANOMALY,
            metrics={},
            class_names=["OK", "NG"],
            samples=samples,
            speed_ms=elapsed_ms,
            out_dir=str(out_dir or new_run_dir("eval", TaskType.ANOMALY, model_label(model_path))),
        )
        return apply_anomaly_threshold(result, det.threshold)


def anomaly_threshold_suggestions(result: EvalResult) -> dict:
    """Candidate thresholds from the scored test set: zero-escape and best-F1."""
    ok = np.array([s.confidence for s in result.samples if s.true_label == "OK"], dtype=np.float64)
    ng = np.array([s.confidence for s in result.samples if s.true_label == "NG"], dtype=np.float64)
    out: dict = {}
    if len(ng):
        # Largest threshold that still flags every NG image (score >= thr -> NG)
        out["zero_escape"] = float(ng.min())
    if len(ok) and len(ng):
        best_f1, best_thr = -1.0, float(ng.min())
        for thr in np.unique(np.concatenate([ok, ng])):
            tp = float((ng >= thr).sum())
            fp = float((ok >= thr).sum())
            fn = float((ng < thr).sum())
            f1 = 2 * tp / max(1e-9, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1, best_thr = f1, float(thr)
        out["best_f1"] = best_thr
    return out


def apply_anomaly_threshold(result: EvalResult, threshold: float) -> EvalResult:
    """
    Re-decide OK/NG for every scored sample at a new threshold and rebuild metrics + confusion
    matrix — instant what-if analysis without re-running the model.
    """
    cm = np.zeros((2, 2), dtype=np.int32)
    labels, scores = [], []
    for smp in result.samples:
        y_true = 1 if smp.true_label == "NG" else 0
        y_pred = 1 if smp.confidence >= threshold else 0
        cm[y_true, y_pred] += 1
        labels.append(y_true)
        scores.append(smp.confidence)
        smp.pred_label = "NG" if y_pred else "OK"
        smp.is_error = y_true != y_pred
        smp.note = (
            "Lọt lỗi (FN)" if (y_true == 1 and y_pred == 0) else ("Báo giả (FP)" if (y_true == 0 and y_pred == 1) else "Chính xác")
        )
    auroc = compute_auroc(labels, scores)
    _, prec, rec, f1 = compute_prf_from_cm(cm)
    escape_rate = float(cm[1, 0] / max(1, cm[1, :].sum()))
    overkill_rate = float(cm[0, 1] / max(1, cm[0, :].sum()))
    result.confusion_matrix = cm
    cm_dir = Path(result.out_dir) if result.out_dir else new_run_dir("eval", TaskType.ANOMALY, "anomaly")
    result.cm_image_path = render_confusion_matrix_image(cm, ["OK", "NG"], cm_dir / "confusion_matrix.png")
    result.metrics = {
        "AUROC": auroc,
        "F1-Score": f1,
        "Precision": prec,
        "Recall": rec,
        "Ngưỡng (Threshold)": float(threshold),
        "Tỷ lệ lọt lỗi (FN)": escape_rate,
        "Tỷ lệ báo giả (FP)": overkill_rate,
        "Số ảnh Test": float(len(result.samples)),
        "Tốc độ (ms/ảnh)": result.speed_ms,
    }
    result.summary_text = (
        f"[Anomaly] Đánh giá ({len(result.samples)} ảnh, ngưỡng {threshold:.4f}): AUROC={auroc*100:.2f}%, "
        f"F1={f1*100:.2f}%, Lọt lỗi={escape_rate*100:.1f}%, Báo giả={overkill_rate*100:.1f}%"
    )
    return result
