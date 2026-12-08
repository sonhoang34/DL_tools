from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from core.backend_base import BaseModelBackend, EvalResult, SampleEvalRecord, TrainCallbacks, TrainConfig
from core.io_utils import collect_images, ensure_local_yolo_config, get_app_dir, imread_unicode
from core.metrics_utils import compute_prf_from_cm, render_confusion_matrix_image
from core.types import Annotation, TaskType

YOLO_PRETRAINED_CATALOG: Dict[TaskType, List[str]] = {
    TaskType.CLASSIFICATION: ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt", "yolov8n-cls.pt"],
    TaskType.DETECTION: ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8n.pt"],
    TaskType.OBB: ["yolo11n-obb.pt", "yolo11s-obb.pt", "yolo11m-obb.pt", "yolov8n-obb.pt"],
    TaskType.SEGMENTATION: ["yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt", "yolov8n-seg.pt"],
}


def resolve_yolo_dataset_source(dataset_path: str, task: TaskType) -> str:
    p = Path(dataset_path).resolve()
    if task == TaskType.CLASSIFICATION:
        return str(p.parent if p.is_file() else p)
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
        data = {
            "path": str(p),
            "train": "images/train",
            "val": val_rel,
            "names": {i: f"class_{i}" for i in range(max_cid + 1)},
        }
        if (p / "images" / "test").is_dir():
            data["test"] = "images/test"
        y_path = p / "data.yaml"
        y_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return str(y_path)
    raise FileNotFoundError(f"Không tìm thấy data.yaml hợp lệ tại: {dataset_path}")


class UltralyticsYOLOBackend(BaseModelBackend):
    backend_id = "ultralytics_yolo"
    display_name = "Ultralytics YOLO (v8 / v11)"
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
            for p in sorted(models_dir.glob("*.pt")):
                if p.name.lower().endswith(".tvcls.pt"):
                    continue
                if p.name.lower() not in seen:
                    results.append((str(p), f"{p.name} [Custom Local]"))
                    seen.add(p.name.lower())
        return results

    def train(self, cfg: TrainConfig, cb: TrainCallbacks) -> Tuple[str, str]:
        ensure_local_yolo_config()
        from ultralytics import YOLO

        data_src = resolve_yolo_dataset_source(cfg.dataset_path, cfg.task)
        project_dir = cfg.project_dir or str(get_app_dir() / "runs" / cfg.task.value)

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

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_train_batch_end", on_train_batch_end)

        t0 = time.perf_counter()
        model.train(
            data=data_src,
            epochs=int(cfg.epochs),
            imgsz=int(cfg.imgsz),
            batch=int(cfg.batch),
            lr0=float(cfg.lr0),
            patience=int(cfg.patience),
            device=device,
            project=project_dir,
            name=cfg.run_name,
            exist_ok=False,
            workers=0,
            verbose=False,
            plots=True,
        )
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
    ) -> EvalResult:
        ensure_local_yolo_config()
        dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        if task == TaskType.CLASSIFICATION:
            return self._eval_cls(model_path, test_path, dev, progress_cb)
        return self._eval_spatial(task, model_path, test_path, conf, iou, dev, progress_cb)

    def _eval_cls(self, model_path: str, test_path: str, device: str, progress_cb) -> EvalResult:
        from ultralytics import YOLO

        root = Path(test_path).resolve()
        if (root / "test").is_dir():
            test_dir = root / "test"
        elif (root / "val").is_dir() and not any(
            collect_images(sub) for sub in root.iterdir() if sub.is_dir() and sub.name not in ("train", "val", "test")
        ):
            test_dir = root / "val"
        else:
            test_dir = root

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
        for idx, (img_p, true_name) in enumerate(pairs):
            img = imread_unicode(img_p)
            if img is None:
                continue
            r = model.predict(img, device=device, verbose=False)[0]
            pred_idx = int(r.probs.top1)
            cf = float(r.probs.top1conf)
            pred_name = str(model_names.get(pred_idx, str(pred_idx)))
            cm[name_to_idx[true_name], name_to_idx[pred_name]] += 1
            is_err = true_name != pred_name
            samples.append(
                SampleEvalRecord(str(img_p), true_name, pred_name, cf, is_err, "Đoán sai" if is_err else "Chính xác")
            )
            if progress_cb:
                progress_cb(idx + 1, len(pairs), f"Đánh giá {img_p.name}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
        acc, prec, rec, f1 = compute_prf_from_cm(cm)
        cm_path = render_confusion_matrix_image(cm, all_names, get_app_dir() / "runs" / "eval" / "cm_yolo_cls.png")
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

    def _eval_spatial(self, task: TaskType, model_path: str, test_path: str, conf: float, iou: float, device: str, progress_cb) -> EvalResult:
        from ultralytics import YOLO

        p = Path(test_path).resolve()
        yaml_path = p if (p.is_file() and p.suffix.lower() in (".yaml", ".yml")) else None
        ds_root = p.parent if yaml_path else p
        if yaml_path is None:
            for cand in (p / "data.yaml", p / "dataset.yaml"):
                if cand.is_file():
                    yaml_path = cand
                    break
        if yaml_path is None:
            raise FileNotFoundError(f"Cần chọn thư mục dataset có data.yaml (hoặc chọn trực tiếp data.yaml): {p}")

        ydata = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        split_key = "test" if "test" in ydata and (ds_root / str(ydata["test"])).exists() else "val"
        if progress_cb:
            progress_cb(1, 3, f"Chạy YOLO val trên tập '{split_key}'...")

        model = YOLO(model_path)
        val_res = model.val(
            data=str(yaml_path),
            split=split_key,
            conf=float(conf),
            iou=float(iou),
            device=device,
            project=str(get_app_dir() / "runs" / "eval"),
            name=f"eval_{task.value}",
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

        save_dir = Path(getattr(val_res, "save_dir", get_app_dir() / "runs" / "eval"))
        cm_img_path = str(save_dir / "confusion_matrix.png") if (save_dir / "confusion_matrix.png").is_file() else None
        names_raw = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
        class_names = [str(names_raw[k]) for k in sorted(names_raw.keys())]

        test_img_dir = ds_root / str(ydata.get(split_key, "images/val"))
        if not test_img_dir.is_dir():
            test_img_dir = Path(str(ydata.get(split_key, "")))
        test_imgs = collect_images(test_img_dir, recursive=True) if test_img_dir.is_dir() else []

        samples: List[SampleEvalRecord] = []
        for idx, img_p in enumerate(test_imgs[:200]):
            img = imread_unicode(img_p)
            if img is None:
                continue
            r = model.predict(img, conf=conf, iou=iou, device=device, verbose=False)[0]
            lbl_p = Path(str(img_p).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
            gt_count = len([ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]) if lbl_p.is_file() else 0

            if task == TaskType.OBB and r.obb is not None:
                pred_count = len(r.obb)
                max_conf = float(r.obb.conf.max().item()) if pred_count > 0 else 0.0
            elif r.boxes is not None:
                pred_count = len(r.boxes)
                max_conf = float(r.boxes.conf.max().item()) if pred_count > 0 else 0.0
            else:
                pred_count, max_conf = 0, 0.0

            is_err = pred_count != gt_count
            note = "Khớp số lượng"
            if pred_count < gt_count:
                note = f"Nghi lọt lỗi (GT={gt_count}, Pred={pred_count})"
            elif pred_count > gt_count:
                note = f"Nghi báo giả (GT={gt_count}, Pred={pred_count})"
            samples.append(SampleEvalRecord(str(img_p), f"{gt_count} obj", f"{pred_count} obj", max_conf, is_err, note, r.plot()))
            if progress_cb:
                progress_cb(idx + 1, max(1, len(test_imgs)), f"Phân tích {img_p.name}")

        return EvalResult(
            task=task,
            metrics=metrics,
            class_names=class_names,
            cm_image_path=cm_img_path,
            samples=samples,
            speed_ms=speed_ms,
            summary_text=f"[YOLO] Đánh giá {task.short_name} trên '{split_key}': mAP@50={m50*100:.2f}%, F1={f1*100:.2f}%",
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
        for idx, img_p in enumerate(image_paths):
            if is_stop_requested and is_stop_requested():
                break
            img = imread_unicode(img_p)
            if img is None:
                continue
            res = model.predict(img, conf=float(conf), iou=float(iou), device=dev, verbose=False)[0]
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
                    pts_arr = np.array(poly, dtype=np.float32)
                    step = max(1, len(pts_arr) // 32)
                    anns.append(Annotation(int(c), "polygon", [(float(pt[0]), float(pt[1])) for pt in pts_arr[::step]], confidence=float(cf)))
            elif res.boxes is not None and len(res.boxes) > 0:
                for box, c, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                    anns.append(Annotation(int(c), "bbox", [(float(box[0]), float(box[1])), (float(box[2]), float(box[3]))], confidence=float(cf)))

            predictions[str(img_p.resolve())] = anns
            if progress_cb:
                progress_cb(idx + 1, total, f"Auto-label ({idx+1}/{total}): {img_p.name} -> {len(anns)} nhãn")

        return predictions, class_names, effective_task
