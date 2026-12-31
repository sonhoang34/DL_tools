from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from core.backend_base import BaseModelBackend, EvalResult, SampleEvalRecord
from core.fewshot_train import PROTO_EXT, PrototypeClassifier, ProtoEmbedder, list_fewshot_models
from core.io_utils import collect_images, imread_unicode, resolve_cls_eval_dir
from core.metrics_utils import compute_prf_from_cm, render_confusion_matrix_image
from core.run_dirs import model_label, new_run_dir
from core.types import Annotation, TaskType

INFER_BATCH = 32


class FewShotPrototypeBackend(BaseModelBackend):
    """Inference for few-shot Classification prototypes (trained from the Labeling tab)."""

    backend_id = "fewshot_proto_cls"
    display_name = "Few-shot Prototype (ResNet18)"
    supported_tasks = {TaskType.CLASSIFICATION}
    model_extensions = (PROTO_EXT,)
    supports_training = False  # trained via Labeling tab → "Train few-shot"

    def list_models(self, task: TaskType) -> List[Tuple[str, str]]:
        return [(p, lbl) for p, lbl, _ in list_fewshot_models(TaskType.CLASSIFICATION) if p.endswith(PROTO_EXT)]

    def model_class_names(self, model_path: str) -> Optional[List[str]]:
        return PrototypeClassifier.load(model_path).class_names

    def _infer(self, clf: PrototypeClassifier, emb_model: ProtoEmbedder, imgs: List[np.ndarray]):
        return clf.classify(emb_model.embed(imgs))

    def predict_batch(
        self,
        model_path: str,
        image_paths: List[Path],
        task: TaskType,
        conf: float,
        iou: float,
        device: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        is_stop_requested: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Dict[str, List[Annotation]], List[str], TaskType]:
        clf = PrototypeClassifier.load(model_path)
        emb_model = ProtoEmbedder.get(device, clf.imgsz)
        out: Dict[str, List[Annotation]] = {}
        total = len(image_paths)
        for start in range(0, total, INFER_BATCH):
            if is_stop_requested and is_stop_requested():
                break
            chunk = [Path(p) for p in image_paths[start : start + INFER_BATCH]]
            loaded = [(p, imread_unicode(p)) for p in chunk]
            loaded = [(p, im) for p, im in loaded if im is not None]
            if loaded:
                best, prob, cos = self._infer(clf, emb_model, [im for _, im in loaded])
                for (p, _), b, pr, cs in zip(loaded, best, prob, cos):
                    # Unsure (not similar enough to any class) or low confidence -> leave unlabeled
                    ok = cs >= clf.threshold and pr >= conf
                    out[str(p.resolve())] = [Annotation(int(b), "image", [], float(pr))] if ok else []
            if progress_cb:
                done = min(total, start + len(chunk))
                progress_cb(done, total, f"Few-shot ({done}/{total}): {chunk[-1].name}")
        return out, clf.class_names, TaskType.CLASSIFICATION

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
        od = Path(out_dir) if out_dir else new_run_dir("eval", task, model_label(model_path))
        clf = PrototypeClassifier.load(model_path)
        emb_model = ProtoEmbedder.get(device, clf.imgsz)
        test_dir = resolve_cls_eval_dir(test_path)
        class_dirs = [d for d in sorted(test_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        pairs = [(im, d.name) for d in class_dirs for im in collect_images(d)]
        if not pairs:
            raise ValueError(f"Không tìm thấy ảnh test trong: {test_dir}")
        unsure = "(không chắc)"
        all_names = sorted({d.name for d in class_dirs} | set(clf.class_names)) + [unsure]
        idx = {n: i for i, n in enumerate(all_names)}
        cm = np.zeros((len(all_names), len(all_names)), dtype=np.int32)
        samples: List[SampleEvalRecord] = []
        t0 = time.perf_counter()
        for start in range(0, len(pairs), INFER_BATCH):
            chunk = pairs[start : start + INFER_BATCH]
            loaded = [(p, t, imread_unicode(p)) for p, t in chunk]
            loaded = [(p, t, im) for p, t, im in loaded if im is not None]
            if loaded:
                best, prob, cos = self._infer(clf, emb_model, [im for _, _, im in loaded])
                for (p, true_name, _), b, pr, cs in zip(loaded, best, prob, cos):
                    pred = clf.class_names[int(b)] if cs >= clf.threshold else unsure
                    cm[idx[true_name], idx[pred]] += 1
                    err = pred != true_name
                    note = "Không chắc (dưới ngưỡng)" if pred == unsure else ("Đoán sai" if err else "Chính xác")
                    samples.append(SampleEvalRecord(str(p), true_name, pred, float(pr), err, note))
            if progress_cb:
                progress_cb(min(len(pairs), start + len(chunk)), len(pairs), f"Đánh giá {chunk[-1][0].name}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
        acc, prec, rec, f1 = compute_prf_from_cm(cm)
        cm_path = render_confusion_matrix_image(cm, all_names, od / "confusion_matrix.png")
        n_unsure = sum(1 for s in samples if s.pred_label == unsure)
        return EvalResult(
            task=TaskType.CLASSIFICATION,
            metrics={
                "Top-1 Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "Số ảnh Test": float(len(samples)),
                "Số ảnh sai": float(sum(1 for s in samples if s.is_error)),
                "Số ảnh không chắc": float(n_unsure),
                "Tốc độ (ms/ảnh)": elapsed_ms,
            },
            class_names=all_names,
            confusion_matrix=cm,
            cm_image_path=cm_path,
            samples=samples,
            speed_ms=elapsed_ms,
            out_dir=str(od),
            summary_text=f"[Few-shot] Đánh giá Classification ({len(samples)} ảnh): Top-1 Acc={acc*100:.2f}%, "
                         f"F1={f1*100:.2f}%, không chắc {n_unsure}",
        )
