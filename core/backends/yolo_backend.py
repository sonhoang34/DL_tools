from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml

from core.backend_base import BaseModelBackend, EvalResult, SampleEvalRecord, TrainCallbacks, TrainConfig
from core.io_utils import (
    collect_images,
    ensure_local_yolo_config,
    get_app_dir,
    imread_unicode,
    resolve_cls_eval_dir,
    resolve_cls_root,
)
from core.metrics_utils import compute_prf_from_cm, render_confusion_matrix_image
from core.run_dirs import kind_dir, model_label, new_run_dir, run_folder_name
from core.types import Annotation, TaskType

INFER_BATCH = 16
MATCH_IOU = 0.5  # IoU needed for a prediction to count as finding a ground-truth object

# Suggested pretrained weights (newest family first). Any other Ultralytics .pt placed in models/
# (YOLOv5u, v8, v9, v10, 11, 12, 26, RT-DETR, custom trained...) is listed automatically.
_YOLO_FAMILIES = ("yolo26", "yolo11")
_YOLO_SIZES = ("n", "s", "m")


def _catalog(suffix: str) -> List[str]:
    return [f"{fam}{size}{suffix}.pt" for fam in _YOLO_FAMILIES for size in _YOLO_SIZES] + [f"yolov8n{suffix}.pt"]


YOLO_PRETRAINED_CATALOG: Dict[TaskType, List[str]] = {
    TaskType.CLASSIFICATION: _catalog("-cls"),
    TaskType.DETECTION: _catalog(""),
    TaskType.OBB: _catalog("-obb"),
    TaskType.SEGMENTATION: _catalog("-seg"),
}


def resolve_yolo_dataset_source(dataset_path: str, task: TaskType) -> str:
    p = Path(dataset_path).resolve()
    if task == TaskType.CLASSIFICATION:
        return str(resolve_cls_root(p))
    if p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
        return str(p)
    for cand in (p / "data.yaml", p / "dataset.yaml"):
        if cand.is_file():
            return str(cand)
    if (p / "images" / "train").is_dir():
        val_rel = "images/val" if (p / "images" / "val").is_dir() else "images/train"
        max_cid = 0
        lbl_dir = p / "labels" / "train"
        if lbl_dir.is_dir():
            for lf in list(lbl_dir.glob("*.txt"))[:100]:
                for line in lf.read_text(encoding="utf-8").splitlines():
                    toks = line.strip().split()
                    if toks:
                        try:
                            max_cid = max(max_cid, int(float(toks[0])))
                        except ValueError:
                            pass
        known: List[str] = []
        for names_file in (p / "classes.txt", p / "labels" / "classes.txt"):
            if names_file.is_file():
                known = [x.strip() for x in names_file.read_text(encoding="utf-8").splitlines() if x.strip()]
                break
        n_cls = max(max_cid + 1, len(known))
        data = {
            "path": str(p),
            "train": "images/train",
            "val": val_rel,
            "names": {i: (known[i] if i < len(known) else f"class_{i}") for i in range(n_cls)},
        }
        if (p / "images" / "test").is_dir():
            data["test"] = "images/test"
        y_path = p / "data.yaml"
        y_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return str(y_path)
    raise FileNotFoundError(f"Không tìm thấy data.yaml hợp lệ tại: {dataset_path}")


def _resolve_split_dir(yaml_path: Path, ydata: dict, key: str) -> Optional[Path]:
    """Resolve a data.yaml split entry the way Ultralytics does (relative to the yaml 'path')."""
    val = ydata.get(key)
    if not val:
        return None
    if isinstance(val, (list, tuple)):
        val = val[0] if val else None
        if not val:
            return None
    base_raw = ydata.get("path")
    base = Path(str(base_raw)) if base_raw else yaml_path.parent
    if not base.is_absolute():
        base = (yaml_path.parent / base) if (yaml_path.parent / base).exists() else base.resolve()
    sp = Path(str(val))
    return sp if sp.is_absolute() else (base / sp)


def _label_path_for(img_p: Path) -> Path:
    parts = list(img_p.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            return Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
    return img_p.with_suffix(".txt")


def _read_gt_full(lbl_p: Path, task: TaskType, w: int, h: int) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """
    Ground truth as (class_id, match_geometry, draw_points) in pixels. Matching uses an xyxy box
    for detect/seg and the 4x2 polygon for OBB; draw_points keep the real shape (polygon for seg).
    """
    out: List[Tuple[int, np.ndarray, np.ndarray]] = []
    if not lbl_p.is_file():
        return out
    for line in lbl_p.read_text(encoding="utf-8").splitlines():
        toks = line.split()
        if len(toks) < 5:
            continue
        try:
            cid = int(float(toks[0]))
            vals = np.array([float(v) for v in toks[1:]], dtype=np.float64)
        except ValueError:
            continue
        if task == TaskType.OBB and len(vals) == 8:
            poly = vals.reshape(4, 2) * np.array([w, h])
            out.append((cid, poly, poly))
        elif len(vals) == 4:
            cx, cy, bw, bh = vals
            box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            out.append((cid, box, box.reshape(2, 2)))
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            pts = vals.reshape(-1, 2) * np.array([w, h])
            if task == TaskType.OBB:
                out.append((cid, pts, pts))
            else:
                out.append((cid, np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]), pts))
    return out


def _read_gt(lbl_p: Path, task: TaskType, w: int, h: int) -> List[Tuple[int, np.ndarray]]:
    """Ground truth as (class_id, geometry): xyxy box for detect/seg, 4x2 polygon for OBB (pixels)."""
    return [(c, g) for c, g, _ in _read_gt_full(lbl_p, task, w, h)]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.ndim == 1:  # xyxy boxes
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return float(inter / union) if union > 0 else 0.0
    pa = cv2.convexHull(a.astype(np.float32))
    pb = cv2.convexHull(b.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    union = cv2.contourArea(pa) + cv2.contourArea(pb) - inter
    return float(inter / union) if union > 0 else 0.0


def _match_details(
    gts: List[Tuple[int, np.ndarray]],
    preds: List[Tuple[int, np.ndarray, float]],
) -> Tuple[List[str], List[str]]:
    """
    Greedy IoU matching by confidence. Returns per-object status lists:
    gt: "match" | "wrong_cls" | "missed";  pred: "match" | "wrong_cls" | "false".
    """
    gt_status = ["missed"] * len(gts)
    pred_status = ["false"] * len(preds)
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][2]):
        pc, pg, _ = preds[pi]
        best, best_j = MATCH_IOU, -1
        for j, (gc, gg) in enumerate(gts):
            if gt_status[j] != "missed" or gc != pc:
                continue
            v = _iou(pg, gg)
            if v >= best:
                best, best_j = v, j
        if best_j >= 0:
            gt_status[best_j] = "match"
            pred_status[pi] = "match"
    # Right place, wrong class: pair leftovers so they are reported once as a class confusion
    for pi in range(len(preds)):
        if pred_status[pi] != "false":
            continue
        for j, (_, gg) in enumerate(gts):
            if gt_status[j] == "missed" and _iou(preds[pi][1], gg) >= MATCH_IOU:
                gt_status[j] = "wrong_cls"
                pred_status[pi] = "wrong_cls"
                break
    return gt_status, pred_status


def _match_objects(
    gts: List[Tuple[int, np.ndarray]],
    preds: List[Tuple[int, np.ndarray, float]],
) -> Tuple[int, int, int, int]:
    """Greedy IoU matching by confidence. Returns (true_pos, missed, false_alarm, wrong_class)."""
    gt_status, pred_status = _match_details(gts, preds)
    return (
        pred_status.count("match"),
        gt_status.count("missed"),
        pred_status.count("false"),
        pred_status.count("wrong_cls"),
    )


def _result_objects(r, task: TaskType) -> List[Tuple[int, np.ndarray, float]]:
    if task == TaskType.OBB:
        if r.obb is None or len(r.obb) == 0:
            return []
        return [
            (int(c), poly.astype(np.float64), float(cf))
            for poly, c, cf in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.cls.cpu().numpy(), r.obb.conf.cpu().numpy())
        ]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    return [
        (int(c), box.astype(np.float64), float(cf))
        for box, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
    ]


def _result_draw_points(r, task: TaskType, preds: List[Tuple[int, np.ndarray, float]]) -> List[np.ndarray]:
    """Shapes to draw for each prediction: mask polygon for seg, OBB corners, else the box."""
    if task == TaskType.SEGMENTATION and getattr(r, "masks", None) is not None and len(r.masks.xy) == len(preds):
        return [_simplify_polygon(poly) if len(poly) >= 3 else pg.reshape(2, 2) for poly, (_, pg, _) in zip(r.masks.xy, preds)]
    return [pg if pg.ndim == 2 else pg.reshape(2, 2) for _, pg, _ in preds]


def _shape_dict(src: str, name: str, pts: np.ndarray, conf: Optional[float], status: str, is_box: bool) -> dict:
    return {
        "src": src,
        "name": name,
        "shape": "bbox" if is_box else "poly",
        "points": [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(pts).reshape(-1, 2)],
        "conf": None if conf is None else round(float(conf), 4),
        "status": status,
    }


def _simplify_polygon(poly: np.ndarray, max_points: int = 64) -> np.ndarray:
    """Shape-preserving polygon simplification (Douglas-Peucker) instead of uniform point dropping."""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    eps = 0.002 * cv2.arcLength(pts, True)
    approx = cv2.approxPolyDP(pts, eps, True)
    while len(approx) > max_points:
        eps *= 1.5
        approx = cv2.approxPolyDP(pts, eps, True)
    return approx.reshape(-1, 2) if len(approx) >= 3 else pts.reshape(-1, 2)


class UltralyticsYOLOBackend(BaseModelBackend):
    backend_id = "ultralytics_yolo"
    display_name = "Ultralytics"
    supported_tasks = {
        TaskType.CLASSIFICATION,
        TaskType.DETECTION,
        TaskType.OBB,
        TaskType.SEGMENTATION,
    }
    model_extensions = (".pt",)

    def can_handle_model_file(self, model_path: str, task: TaskType) -> bool:
        low = str(model_path).lower()
        if low.endswith(".tvcls.pt"):
            return False
        return super().can_handle_model_file(model_path, task)

    def list_models(self, task: TaskType) -> List[Tuple[str, str]]:
        models_dir = get_app_dir() / "models"
        results: List[Tuple[str, str]] = []
        seen = set()
        for name in YOLO_PRETRAINED_CATALOG.get(task, []):
            local_p = models_dir / name
            if local_p.is_file():
                results.append((str(local_p), f"{name} [Local Offline]"))
            else:
                results.append((name, f"{name} [Pretrained]"))
            seen.add(name.lower())
        if models_dir.is_dir():
            task_suffix = {
                TaskType.CLASSIFICATION: "-cls",
                TaskType.OBB: "-obb",
                TaskType.SEGMENTATION: "-seg",
            }.get(task, "")
            other_suffixes = ("-cls", "-obb", "-seg", "-pose", "-sem")
            for p in sorted(models_dir.glob("*.pt")):
                low = p.stem.lower()
                if p.name.lower().endswith(".tvcls.pt"):
                    continue
                # Official weights name their task (yolo11n-seg.pt): hide the ones for other tasks
                tagged = next((sfx for sfx in other_suffixes if low.endswith(sfx)), "")
                if tagged and tagged != task_suffix:
                    continue
                if p.name.lower() not in seen:
                    results.append((str(p), f"{p.name} [Custom Local]"))
                    seen.add(p.name.lower())
        return results

    def model_class_names(self, model_path: str) -> Optional[List[str]]:
        return self.model_info(model_path)[0]

    def model_info(self, model_path: str) -> Tuple[Optional[List[str]], Optional[TaskType]]:
        ensure_local_yolo_config()
        from ultralytics import YOLO

        model = YOLO(model_path)
        names = model.names
        names_list = [str(names[k]) for k in sorted(names)] if isinstance(names, dict) else [str(n) for n in names]
        task_map = {
            "classify": TaskType.CLASSIFICATION,
            "detect": TaskType.DETECTION,
            "obb": TaskType.OBB,
            "segment": TaskType.SEGMENTATION,
        }
        return names_list, task_map.get(getattr(model, "task", ""))

    def train(self, cfg: TrainConfig, cb: TrainCallbacks) -> Tuple[str, str]:
        ensure_local_yolo_config()
        from ultralytics import YOLO

        data_src = resolve_yolo_dataset_source(cfg.dataset_path, cfg.task)
        if cfg.project_dir:
            project_dir, run_name = cfg.project_dir, cfg.run_name
        else:
            project_dir, run_name = str(kind_dir("train")), run_folder_name(cfg.task, cfg.run_name or "exp")

        device = cfg.device
        if device != "cpu" and not torch.cuda.is_available():
            cb.on_log("Cảnh báo: Không phát hiện GPU CUDA khả dụng, tự động chuyển sang CPU.")
            device = "cpu"

        cb.on_log(
            f"[{self.display_name}] Task={cfg.task.short_name} | Model={cfg.model_path} | Device={device} | Epochs={cfg.epochs}"
        )
        cb.on_log(f"Dataset: {data_src}")

        model = YOLO(cfg.model_path)
        best_score = -1.0
        best_epoch = 0
        last_train_epoch = {"idx": -1}

        def on_train_epoch_end(trainer) -> None:
            last_train_epoch["idx"] = int(getattr(trainer, "epoch", 0))

        def _extract_float(d: dict, keys: List[str], default: float = 0.0) -> float:
            for k in keys:
                if k in d and d[k] is not None:
                    try:
                        v = float(d[k])
                        if v == v:
                            return v
                    except Exception:
                        pass
            return default

        def on_fit_epoch_end(trainer) -> None:
            nonlocal best_score, best_epoch
            # Ultralytics' final_eval() re-validates best.pt and fires this callback again with
            # epoch temporarily +1. It is not a training epoch: log it, never plot it.
            is_final_eval = int(getattr(trainer, "epoch", 0)) != last_train_epoch["idx"]
            ep = int(getattr(trainer, "epoch", 0)) + 1
            total_ep = int(getattr(trainer, "epochs", cfg.epochs))

            tloss = 0.0
            if hasattr(trainer, "tloss") and trainer.tloss is not None:
                try:
                    t = trainer.tloss
                    tloss = float(t.sum().item() if hasattr(t, "sum") else sum(t))
                except Exception:
                    tloss = 0.0

            metrics_raw = dict(getattr(trainer, "metrics", {}) or {})
            val_loss_keys = [k for k in metrics_raw.keys() if "val/" in k and "loss" in k]
            val_loss = (
                sum(_extract_float(metrics_raw, [k], 0.0) for k in val_loss_keys)
                if val_loss_keys
                else _extract_float(metrics_raw, ["val/loss", "val_loss"], tloss)
            )

            task_metrics: Dict[str, float] = {}
            primary_score = 0.0
            if cfg.task == TaskType.CLASSIFICATION:
                top1 = _extract_float(metrics_raw, ["metrics/accuracy_top1", "top1"], 0.0)
                top5 = _extract_float(metrics_raw, ["metrics/accuracy_top5", "top5"], 0.0)
                task_metrics["Top-1 Acc"] = top1
                task_metrics["Top-5 Acc"] = top5
                primary_score = top1
            elif cfg.task in (TaskType.DETECTION, TaskType.OBB):
                p = _extract_float(metrics_raw, ["metrics/precision(B)", "precision"], 0.0)
                r = _extract_float(metrics_raw, ["metrics/recall(B)", "recall"], 0.0)
                m50 = _extract_float(metrics_raw, ["metrics/mAP50(B)", "mAP50"], 0.0)
                m95 = _extract_float(metrics_raw, ["metrics/mAP50-95(B)", "mAP50-95"], 0.0)
                f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                task_metrics.update({"mAP@50": m50, "mAP@50-95": m95, "Precision": p, "Recall": r, "F1-Score": f1})
                primary_score = m50
            elif cfg.task == TaskType.SEGMENTATION:
                mm50 = _extract_float(metrics_raw, ["metrics/mAP50(M)", "metrics/mAP50(B)"], 0.0)
                mm95 = _extract_float(metrics_raw, ["metrics/mAP50-95(M)", "metrics/mAP50-95(B)"], 0.0)
                p = _extract_float(metrics_raw, ["metrics/precision(M)", "metrics/precision(B)"], 0.0)
                r = _extract_float(metrics_raw, ["metrics/recall(M)", "metrics/recall(B)"], 0.0)
                f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                task_metrics.update({"Mask mAP@50": mm50, "Mask mAP@50-95": mm95, "Precision": p, "Recall": r, "F1-Score": f1})
                primary_score = mm50

            if is_final_eval:
                metrics_txt = " | ".join(f"{k}={v:.4f}" for k, v in task_metrics.items())
                cb.on_log(f"Đánh giá cuối với best.pt (epoch {best_epoch}): {metrics_txt}")
                return

            is_best = False
            if primary_score >= best_score:
                best_score = primary_score
                best_epoch = ep
                is_best = True

            speed_ms = 0.0
            if hasattr(trainer, "validator") and trainer.validator is not None:
                spd = getattr(trainer.validator, "speed", None)
                if isinstance(spd, dict):
                    speed_ms = float(spd.get("inference", 0.0))

            cb.on_epoch(
                {
                    "epoch": ep,
                    "total_epochs": total_ep,
                    "train_loss": tloss,
                    "val_loss": val_loss,
                    "metrics": task_metrics,
                    "primary_score": primary_score,
                    "best_epoch": best_epoch,
                    "is_best": is_best,
                    "speed_ms": speed_ms,
                }
            )
            metrics_txt = " | ".join(f"{k}={v:.4f}" for k, v in task_metrics.items())
            cb.on_log(f"Epoch {ep}/{total_ep} | TrainLoss={tloss:.4f} | ValLoss={val_loss:.4f} | {metrics_txt}")

            if cb.is_stop_requested():
                trainer.stop = True

        def on_train_batch_end(trainer) -> None:
            if cb.is_stop_requested():
                trainer.stop = True

        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_train_batch_end", on_train_batch_end)

        t0 = time.perf_counter()
        train_args = dict(
            data=data_src,
            epochs=int(cfg.epochs),
            imgsz=int(cfg.imgsz),
            batch=int(cfg.batch),
            lr0=float(cfg.lr0),
            patience=int(cfg.patience),
            device=device,
            project=project_dir,
            name=run_name,
            exist_ok=False,
            workers=max(0, int(cfg.workers)),
            cache=(cfg.cache if cfg.cache in ("ram", "disk") else False),
            verbose=False,
            plots=True,
        )
        train_args.update(cfg.extra or {})  # e.g. few-shot: freeze backbone, stronger augmentation
        model.train(**train_args)
        elapsed = time.perf_counter() - t0

        save_dir = Path(getattr(model.trainer, "save_dir", project_dir))
        best_pt = save_dir / "weights" / "best.pt"
        last_pt = save_dir / "weights" / "last.pt"
        final_pt = str(best_pt if best_pt.is_file() else last_pt)
        msg = (
            f"Đã dừng train an toàn ({elapsed:.1f}s). Model: {final_pt}"
            if cb.is_stop_requested()
            else f"Hoàn tất huấn luyện trong {elapsed:.1f}s! Best Epoch={best_epoch}. Model: {final_pt}"
        )
        return final_pt, msg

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
        ensure_local_yolo_config()
        dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        od = Path(out_dir) if out_dir else new_run_dir("eval", task, model_label(model_path))
        if task == TaskType.CLASSIFICATION:
            res = self._eval_cls(model_path, test_path, dev, progress_cb, od)
        else:
            res = self._eval_spatial(task, model_path, test_path, conf, iou, dev, progress_cb, od)
        res.out_dir = str(od)
        return res

    def _eval_cls(self, model_path: str, test_path: str, device: str, progress_cb, out_dir: Path) -> EvalResult:
        from ultralytics import YOLO

        test_dir = resolve_cls_eval_dir(test_path)
        class_dirs = [d for d in sorted(test_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        if not class_dirs:
            raise ValueError(f"Không tìm thấy thư mục con theo lớp trong tập Test: {test_dir}")

        model = YOLO(model_path)
        model_names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
        all_names = sorted({d.name for d in class_dirs} | {str(v) for v in model_names.values()})
        name_to_idx = {n: i for i, n in enumerate(all_names)}
        cm = np.zeros((len(all_names), len(all_names)), dtype=np.int32)

        pairs = [(im, d.name) for d in class_dirs for im in collect_images(d)]
        if not pairs:
            raise ValueError(f"Không có ảnh nào trong tập Test: {test_dir}")

        samples: List[SampleEvalRecord] = []
        t0 = time.perf_counter()
        for start in range(0, len(pairs), INFER_BATCH):
            chunk = pairs[start : start + INFER_BATCH]
            loaded = [(p, t, imread_unicode(p)) for p, t in chunk]
            loaded = [(p, t, img) for p, t, img in loaded if img is not None]
            if loaded:
                results = model.predict([img for _, _, img in loaded], device=device, verbose=False)
                for (img_p, true_name, _), r in zip(loaded, results):
                    pred_idx = int(r.probs.top1)
                    cf = float(r.probs.top1conf)
                    pred_name = str(model_names.get(pred_idx, str(pred_idx)))
                    cm[name_to_idx[true_name], name_to_idx[pred_name]] += 1
                    is_err = true_name != pred_name
                    samples.append(
                        SampleEvalRecord(str(img_p), true_name, pred_name, cf, is_err, "Đoán sai" if is_err else "Chính xác")
                    )
            if progress_cb:
                progress_cb(min(len(pairs), start + len(chunk)), len(pairs), f"Đánh giá {chunk[-1][0].name}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
        acc, prec, rec, f1 = compute_prf_from_cm(cm)
        cm_path = render_confusion_matrix_image(cm, all_names, out_dir / "confusion_matrix.png")
        metrics = {
            "Top-1 Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "Số ảnh Test": float(len(samples)),
            "Số ảnh sai": float(sum(1 for s in samples if s.is_error)),
            "Tốc độ (ms/ảnh)": elapsed_ms,
        }
        return EvalResult(
            task=TaskType.CLASSIFICATION,
            metrics=metrics,
            class_names=all_names,
            confusion_matrix=cm,
            cm_image_path=cm_path,
            samples=samples,
            speed_ms=elapsed_ms,
            summary_text=f"[YOLO] Đánh giá Classification ({len(samples)} ảnh): Top-1 Acc={acc*100:.2f}%, F1={f1*100:.2f}%",
        )

    def _eval_spatial(
        self, task: TaskType, model_path: str, test_path: str, conf: float, iou: float, device: str, progress_cb, out_dir: Path
    ) -> EvalResult:
        from ultralytics import YOLO

        p = Path(test_path).resolve()
        yaml_path = p if (p.is_file() and p.suffix.lower() in (".yaml", ".yml")) else None
        if yaml_path is None:
            for cand in (p / "data.yaml", p / "dataset.yaml"):
                if cand.is_file():
                    yaml_path = cand
                    break
        if yaml_path is None:
            raise FileNotFoundError(f"Cần chọn thư mục dataset có data.yaml (hoặc chọn trực tiếp data.yaml): {p}")

        ydata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        test_split_dir = _resolve_split_dir(yaml_path, ydata, "test")
        split_key = "test" if test_split_dir is not None and test_split_dir.exists() else "val"
        if progress_cb:
            progress_cb(1, 3, f"Chạy YOLO val trên tập '{split_key}'...")

        model = YOLO(model_path)
        val_res = model.val(
            data=str(yaml_path),
            split=split_key,
            conf=float(conf),
            iou=float(iou),
            device=device,
            project=str(out_dir.parent),
            name=out_dir.name,
            exist_ok=True,
            workers=0,
            plots=True,
            verbose=False,
        )

        metrics: Dict[str, float] = {}
        speed_ms = float(getattr(val_res, "speed", {}).get("inference", 0.0))
        if task == TaskType.SEGMENTATION and hasattr(val_res, "seg"):
            m50, m95, prec, rec = float(val_res.seg.map50), float(val_res.seg.map), float(val_res.seg.mp), float(val_res.seg.mr)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            metrics.update({"Mask mAP@50": m50, "Mask mAP@50-95": m95, "Box mAP@50": float(val_res.box.map50), "Precision": prec, "Recall": rec, "F1-Score": f1})
        else:
            m50, m95, prec, rec = float(val_res.box.map50), float(val_res.box.map), float(val_res.box.mp), float(val_res.box.mr)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            metrics.update({"mAP@50": m50, "mAP@50-95": m95, "Precision": prec, "Recall": rec, "F1-Score": f1})
        metrics["Tốc độ (ms/ảnh)"] = speed_ms

        save_dir = Path(getattr(val_res, "save_dir", out_dir))
        cm_img_path = str(save_dir / "confusion_matrix.png") if (save_dir / "confusion_matrix.png").is_file() else None
        names_raw = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
        class_names = [str(names_raw[k]) for k in sorted(names_raw.keys())]

        test_img_dir = _resolve_split_dir(yaml_path, ydata, split_key)
        test_imgs = collect_images(test_img_dir, recursive=True) if test_img_dir is not None and test_img_dir.is_dir() else []

        # Per-image error analysis with IoU matching (not just object counts)
        samples: List[SampleEvalRecord] = []
        total_missed = total_false = total_wrong = 0
        for start in range(0, len(test_imgs), INFER_BATCH):
            chunk = test_imgs[start : start + INFER_BATCH]
            loaded = [(ip, imread_unicode(ip)) for ip in chunk]
            loaded = [(ip, img) for ip, img in loaded if img is not None]
            if loaded:
                results = model.predict([img for _, img in loaded], conf=conf, iou=iou, device=device, verbose=False)
                for (img_p, img), r in zip(loaded, results):
                    h, w = img.shape[:2]
                    gts_full = _read_gt_full(_label_path_for(img_p), task, w, h)
                    gts = [(c, g) for c, g, _ in gts_full]
                    preds = _result_objects(r, task)
                    gt_status, pred_status = _match_details(gts, preds)
                    tp = pred_status.count("match")
                    missed = gt_status.count("missed")
                    false_alarm = pred_status.count("false")
                    wrong_cls = pred_status.count("wrong_cls")
                    objects = [
                        _shape_dict("gt", class_names[c] if 0 <= c < len(class_names) else str(c), dp, None, st, dp.shape[0] == 2 and task != TaskType.OBB)
                        for (c, _, dp), st in zip(gts_full, gt_status)
                    ] + [
                        _shape_dict("pred", class_names[c] if 0 <= c < len(class_names) else str(c), dp, cf, st, dp.shape[0] == 2 and task != TaskType.OBB)
                        for (c, _, cf), dp, st in zip(preds, _result_draw_points(r, task, preds), pred_status)
                    ]
                    total_missed += missed
                    total_false += false_alarm
                    total_wrong += wrong_cls
                    is_err = bool(missed or false_alarm or wrong_cls)
                    parts = []
                    if missed:
                        parts.append(f"Lọt lỗi {missed}")
                    if false_alarm:
                        parts.append(f"Báo giả {false_alarm}")
                    if wrong_cls:
                        parts.append(f"Sai lớp {wrong_cls}")
                    note = " | ".join(parts) if parts else f"Khớp ({tp} obj, IoU≥{MATCH_IOU})"
                    max_conf = max((c for _, _, c in preds), default=0.0)
                    samples.append(
                        SampleEvalRecord(
                            str(img_p), f"{len(gts)} obj", f"{len(preds)} obj", max_conf, is_err, note, None, objects
                        )
                    )
            if progress_cb:
                progress_cb(min(len(test_imgs), start + len(chunk)), max(1, len(test_imgs)), f"Phân tích {chunk[-1].name}")

        n_err_imgs = sum(1 for smp in samples if smp.is_error)
        metrics["Số ảnh Test"] = float(len(samples))
        metrics["Số ảnh có lỗi"] = float(n_err_imgs)
        metrics["Số vật thể lọt (FN)"] = float(total_missed)
        metrics["Số báo giả (FP)"] = float(total_false)
        metrics["Số sai lớp"] = float(total_wrong)

        return EvalResult(
            task=task,
            metrics=metrics,
            class_names=class_names,
            cm_image_path=cm_img_path,
            samples=samples,
            speed_ms=speed_ms,
            summary_text=(
                f"[YOLO] Đánh giá {task.short_name} trên '{split_key}' ({len(samples)} ảnh): "
                f"mAP@50={m50*100:.2f}%, F1={f1*100:.2f}%, {n_err_imgs} ảnh có lỗi"
            ),
        )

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
        ensure_local_yolo_config()
        from ultralytics import YOLO

        dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        model = YOLO(model_path)
        raw_names = model.names
        class_names = [str(raw_names[k]) for k in sorted(raw_names.keys())] if isinstance(raw_names, dict) else [str(n) for n in raw_names]

        model_task_map = {
            "classify": TaskType.CLASSIFICATION,
            "obb": TaskType.OBB,
            "segment": TaskType.SEGMENTATION,
            "detect": TaskType.DETECTION,
        }
        effective_task = model_task_map.get(getattr(model, "task", ""), task)

        predictions: Dict[str, List[Annotation]] = {}
        total = len(image_paths)
        for start in range(0, total, INFER_BATCH):
            if is_stop_requested and is_stop_requested():
                break
            chunk = [Path(ip) for ip in image_paths[start : start + INFER_BATCH]]
            loaded = [(ip, imread_unicode(ip)) for ip in chunk]
            loaded = [(ip, img) for ip, img in loaded if img is not None]
            results = (
                model.predict([img for _, img in loaded], conf=float(conf), iou=float(iou), device=dev, verbose=False)
                if loaded
                else []
            )
            for (img_p, _), res in zip(loaded, results):
                anns: List[Annotation] = []
                if effective_task == TaskType.CLASSIFICATION and res.probs is not None:
                    cid, cf = int(res.probs.top1), float(res.probs.top1conf)
                    if cf >= conf:
                        anns.append(Annotation(cid, "image", [], confidence=cf))
                elif effective_task == TaskType.OBB and res.obb is not None and len(res.obb) > 0:
                    for poly, c, cf in zip(res.obb.xyxyxyxy.cpu().numpy(), res.obb.cls.cpu().numpy(), res.obb.conf.cpu().numpy()):
                        anns.append(Annotation(int(c), "obb", [(float(pt[0]), float(pt[1])) for pt in poly], confidence=float(cf)))
                elif effective_task == TaskType.SEGMENTATION and res.masks is not None and res.boxes is not None:
                    for poly, c, cf in zip(res.masks.xy, res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        if len(poly) < 3:
                            continue
                        simp = _simplify_polygon(poly)
                        anns.append(Annotation(int(c), "polygon", [(float(pt[0]), float(pt[1])) for pt in simp], confidence=float(cf)))
                elif res.boxes is not None and len(res.boxes) > 0:
                    for box, c, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        anns.append(Annotation(int(c), "bbox", [(float(box[0]), float(box[1])), (float(box[2]), float(box[3]))], confidence=float(cf)))
                predictions[str(img_p.resolve())] = anns
            if progress_cb:
                done = min(total, start + len(chunk))
                progress_cb(done, total, f"Auto-label ({done}/{total}): {chunk[-1].name}")

        return predictions, class_names, effective_task
