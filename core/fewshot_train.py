"""
Few-shot training from the labels of the current project (Labeling tab → "Train few-shot").

  Classification          Prototype network: frozen ResNet18 embeddings, one L2-normalized prototype
                          per class, cosine similarity with an "unsure" threshold calibrated by
                          leave-one-out. Trains in seconds, works from 3–10 images per class.
  Detection / OBB / Seg   Few-shot fine-tuning (TFA-style): a pretrained YOLO of the same task with the
                          backbone frozen, strong augmentation, epochs chosen from the data size.

Every model is saved under runs/fewshot/<time>_<task>_<name>/ with a fewshot.json describing it, and
shows up as the "Few-shot" source in the Auto-Label tab.
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QThread, Signal

from .io_utils import get_app_dir, imread_unicode
from .project_store import ProjectStore
from .run_dirs import kind_dir, new_run_dir, run_folder_name
from .types import TaskType

FEWSHOT_KIND = "fewshot"
META_FILE = "fewshot.json"
PROTO_FILE = "model.fscls.npz"
PROTO_EXT = ".fscls.npz"

# Minimums (hard) and recommendations (soft warnings)
MIN_CLS_IMAGES_PER_CLASS, REC_CLS_IMAGES_PER_CLASS = 1, 5
MIN_SPATIAL_IMAGES, REC_SPATIAL_IMAGES = 4, 10
REC_OBJECTS_PER_CLASS = 10
VAL_SPLIT_MIN_IMAGES = 12  # below this the model is checked on its own training images

ProgressCb = Optional[Callable[[int, int, str], None]]

_TASK_SUFFIX = {TaskType.DETECTION: "", TaskType.SEGMENTATION: "-seg", TaskType.OBB: "-obb", TaskType.CLASSIFICATION: "-cls"}


# ============================================================================ project analysis
@dataclass
class FewShotPlan:
    task: TaskType
    labeled_images: int = 0
    background_images: int = 0
    per_class_images: Dict[str, int] = field(default_factory=dict)
    per_class_objects: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def trained_classes(self) -> List[str]:
        return [n for n, k in self.per_class_objects.items() if k > 0]


def analyse_project(store: ProjectStore) -> FewShotPlan:
    """What the project offers for few-shot training, with blocking errors and soft warnings."""
    plan = FewShotPlan(store.task)
    id_to_name = {c.class_id: c.name for c in store.classes}
    for c in store.classes:
        plan.per_class_images[c.name] = 0
        plan.per_class_objects[c.name] = 0
    for p in store.image_paths:
        anns = store.annotations.get(store.image_key(p), [])
        if anns:
            plan.labeled_images += 1
            seen = set()
            for a in anns:
                name = id_to_name.get(a.class_id)
                if name is None:
                    continue
                plan.per_class_objects[name] += 1
                seen.add(name)
            for name in seen:
                plan.per_class_images[name] += 1
        elif store.task != TaskType.CLASSIFICATION and store.is_background(p):
            plan.background_images += 1

    used = plan.trained_classes()
    if store.task == TaskType.CLASSIFICATION:
        if len(used) < 2:
            plan.errors.append("Classification cần ít nhất 2 lớp có ảnh đã gán.")
        for n in used:
            if plan.per_class_images[n] < REC_CLS_IMAGES_PER_CLASS:
                plan.warnings.append(f"Lớp '{n}' mới có {plan.per_class_images[n]} ảnh (nên ≥{REC_CLS_IMAGES_PER_CLASS}).")
    else:
        if not used:
            plan.errors.append("Chưa có ảnh nào được gán nhãn.")
        elif plan.labeled_images < MIN_SPATIAL_IMAGES:
            plan.errors.append(
                f"Mới có {plan.labeled_images} ảnh có nhãn — cần ít nhất {MIN_SPATIAL_IMAGES} ảnh. "
                "Với ít mẫu hơn, hãy dùng Auto Label 'Theo mẫu — YOLOE'."
            )
        elif plan.labeled_images < REC_SPATIAL_IMAGES:
            plan.warnings.append(f"Mới có {plan.labeled_images} ảnh có nhãn (nên ≥{REC_SPATIAL_IMAGES}) — model dễ học thuộc.")
        for n in used:
            if plan.per_class_objects[n] < REC_OBJECTS_PER_CLASS:
                plan.warnings.append(f"Lớp '{n}' mới có {plan.per_class_objects[n]} đối tượng (nên ≥{REC_OBJECTS_PER_CLASS}).")
        if plan.background_images == 0:
            plan.warnings.append("Chưa có ảnh trống (∅) — đánh dấu vài ảnh không có đối tượng giúp model bớt báo giả.")
    return plan


# ============================================================================ model registry
def _read_meta(d: Path) -> Optional[dict]:
    try:
        return json.loads((d / META_FILE).read_text(encoding="utf-8"))
    except Exception:
        return None


def list_fewshot_models(task: Optional[TaskType] = None) -> List[Tuple[str, str, TaskType]]:
    """(model path, display label, task) of every few-shot model in runs/fewshot, newest first."""
    root = kind_dir(FEWSHOT_KIND)
    out: List[Tuple[str, str, TaskType]] = []
    if not root.is_dir():
        return out
    for d in sorted((x for x in root.iterdir() if x.is_dir()), key=lambda x: x.name, reverse=True):
        meta = _read_meta(d)
        if not meta:
            continue
        try:
            t = TaskType(meta["task"])
        except Exception:
            continue
        if task is not None and t != task:
            continue
        model = d / meta.get("model", "")
        if not model.is_file():
            continue
        q = meta.get("quality") or {}
        q_txt = f" · {q.get('metric')} {q['value']:.2f}" if isinstance(q.get("value"), (int, float)) else ""
        out.append((str(model), f"{d.name} · {len(meta.get('classes', []))} lớp{q_txt}", t))
    return out


def read_fewshot_meta(model_path: str | Path) -> Optional[dict]:
    """fewshot.json of a few-shot model (None for ordinary models)."""
    p = Path(model_path)
    for d in (p.parent, p.parent.parent):
        meta = _read_meta(d)
        if meta and (d / meta.get("model", "")).resolve() == p.resolve():
            return meta
    return None


def _write_meta(run_dir: Path, meta: dict) -> None:
    (run_dir / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


# ============================================================================ classification: prototypes
class ProtoEmbedder:
    """Frozen ResNet18 → 512-d L2-normalized embedding (horizontal-flip averaged)."""

    _cache: Dict[str, "ProtoEmbedder"] = {}

    def __init__(self, device: str = "cpu", imgsz: int = 224) -> None:
        import torch
        import torchvision.models as tv_models

        dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.device = torch.device(f"cuda:{dev}" if dev.isdigit() else ("cuda" if dev.startswith("cuda") else "cpu"))
        self.imgsz = imgsz
        local_w = get_app_dir() / "models" / "resnet18-f37072fd.pth"
        if local_w.is_file():
            m = tv_models.resnet18(weights=None)
            m.load_state_dict(torch.load(str(local_w), map_location="cpu", weights_only=True))
        else:
            m = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Identity()
        self.model = m.eval().to(self.device)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @classmethod
    def get(cls, device: str = "cpu", imgsz: int = 224) -> "ProtoEmbedder":
        key = f"{device}|{imgsz}"
        if key not in cls._cache:
            cls._cache[key] = cls(device, imgsz)
        return cls._cache[key]

    def embed(self, images_bgr: List[np.ndarray], batch: int = 32) -> np.ndarray:
        import cv2
        import torch

        out = []
        for start in range(0, len(images_bgr), batch):
            chunk = images_bgr[start : start + batch]
            arr = []
            for img in chunk:
                rgb = cv2.cvtColor(cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                arr.append(((rgb.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1))
            x = torch.from_numpy(np.stack(arr)).to(self.device)
            with torch.no_grad():
                f = self.model(x) + self.model(torch.flip(x, dims=[3]))
            f = torch.nn.functional.normalize(f, dim=1)
            out.append(f.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, 512), np.float32)


class PrototypeClassifier:
    SCALE = 20.0  # cosine → logits temperature

    def __init__(self, prototypes: np.ndarray, class_names: List[str], threshold: float, imgsz: int = 224) -> None:
        self.prototypes = prototypes.astype(np.float32)
        self.class_names = list(class_names)
        self.threshold = float(threshold)
        self.imgsz = int(imgsz)

    @classmethod
    def load(cls, path: str | Path) -> "PrototypeClassifier":
        d = np.load(str(path), allow_pickle=False)
        return cls(d["prototypes"], [str(x) for x in d["class_names"]], float(d["threshold"][0]), int(d["imgsz"][0]))

    def save(self, path: Path) -> None:
        np.savez_compressed(
            str(path),
            prototypes=self.prototypes,
            class_names=np.array(self.class_names, dtype=str),
            threshold=np.array([self.threshold], np.float32),
            imgsz=np.array([self.imgsz], np.int32),
            backbone=np.array(["resnet18"], dtype=str),
        )

    def classify(self, emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(best class index, softmax probability, cosine) per embedding row."""
        cos = emb @ self.prototypes.T
        logits = cos * self.SCALE
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        best = cos.argmax(axis=1)
        rows = np.arange(len(best))
        return best, prob[rows, best], cos[rows, best]


def _train_prototypes(store: ProjectStore, device: str, progress_cb: ProgressCb, log) -> Tuple[PrototypeClassifier, dict]:
    id_to_name = {c.class_id: c.name for c in store.classes}
    samples: List[Tuple[Path, str]] = []
    for p in store.image_paths:
        anns = store.annotations.get(store.image_key(p), [])
        name = next((id_to_name.get(a.class_id) for a in anns if a.shape_type == "image"), None)
        if name:
            samples.append((Path(p), name))
    names = sorted({n for _, n in samples}, key=lambda n: [c.name for c in store.classes].index(n))
    embedder = ProtoEmbedder.get(device)
    log(f"Trích đặc trưng {len(samples)} ảnh bằng ResNet18 (đóng băng)...")
    imgs, labels = [], []
    for i, (p, n) in enumerate(samples):
        im = imread_unicode(p)
        if im is not None:
            imgs.append(im)
            labels.append(names.index(n))
        if progress_cb:
            progress_cb(i + 1, len(samples), f"Đọc ảnh mẫu {i + 1}/{len(samples)}")
    emb = embedder.embed(imgs)
    labels_a = np.array(labels)
    sums = np.stack([emb[labels_a == c].sum(axis=0) for c in range(len(names))])
    counts = np.array([(labels_a == c).sum() for c in range(len(names))])
    protos = sums / np.linalg.norm(sums, axis=1, keepdims=True)

    # Leave-one-out: each image classified by prototypes built without it
    correct, evaluated, own_cos = 0, 0, []
    for i, (v, c) in enumerate(zip(emb, labels_a)):
        if counts[c] < 2:
            continue
        loo = protos.copy()
        rest = sums[c] - v
        loo[c] = rest / max(np.linalg.norm(rest), 1e-8)
        cos = loo @ v
        evaluated += 1
        correct += int(cos.argmax() == c)
        own_cos.append(float(cos[c]))
    acc = correct / evaluated if evaluated else None
    # "Unsure" threshold: a little below the 5th percentile of how similar real members are to their class
    thr = float(max(0.0, np.percentile(own_cos, 5) - 0.05)) if len(own_cos) >= 3 else 0.0
    clf = PrototypeClassifier(protos, names, thr)
    quality = {"metric": "Top-1 (leave-one-out)", "value": acc, "evaluated_images": evaluated}
    if acc is not None:
        log(f"Độ chính xác ước lượng (leave-one-out, {evaluated} ảnh): {acc * 100:.1f}% · ngưỡng 'không chắc' = {thr:.3f}")
    else:
        log("Chưa ước lượng được độ chính xác (mỗi lớp cần ≥2 ảnh).")
    return clf, quality


# ============================================================================ detection / OBB / segmentation
def default_base_model(task: TaskType) -> str:
    """Prefer a local pretrained YOLO of the right task (newest family first)."""
    models_dir = get_app_dir() / "models"
    sfx = _TASK_SUFFIX[task]
    for fam in ("yolo26n", "yolo11n", "yolo26s", "yolo11s", "yolov8n"):
        p = models_dir / f"{fam}{sfx}.pt"
        if p.is_file():
            return str(p)
    return f"yolo26n{sfx}.pt"  # downloaded by Ultralytics on first use


def fewshot_yolo_settings(task: TaskType, n_train_images: int, epochs: int = 0) -> Tuple[int, int, Dict]:
    """(epochs, batch, extra train args) tuned for very small datasets."""
    if epochs <= 0:
        epochs = int(np.clip(2400 / max(1, n_train_images), 60, 250))
    batch = int(np.clip(n_train_images, 2, 16))
    extra = {
        "freeze": 10,  # keep the pretrained backbone; learn neck + head only (TFA-style few-shot)
        "close_mosaic": min(10, max(1, epochs // 5)),
        "warmup_epochs": 1.0,
        "mosaic": 1.0,
        "fliplr": 0.5,
        "scale": 0.5,
        "patience": max(30, epochs // 3),
    }
    if task == TaskType.SEGMENTATION:
        extra["copy_paste"] = 0.3
    if task == TaskType.OBB:
        extra["degrees"] = 15.0
        extra["flipud"] = 0.5
    return epochs, batch, extra


def calibrate_confidence(
    model_path: str, data_yaml: str, task: TaskType, device: str, work_dir: Path, checked_on_train: bool = False
) -> dict:
    """
    A freshly fine-tuned few-shot head ranks objects well (high mAP) but its absolute scores are often
    low, so a fixed conf of 0.25 can return nothing. Pick the confidence with the best F1 on the
    check set and store it with the model; the Auto-Label tab uses it as the default.
    """
    from ultralytics import YOLO

    res = YOLO(model_path).val(
        data=data_yaml, split="val", conf=0.001, iou=0.6, device=device, plots=False, verbose=False,
        project=str(work_dir), name="calib", exist_ok=True, workers=0,
    )
    metric = res.seg if (task == TaskType.SEGMENTATION and hasattr(res, "seg")) else res.box
    f1 = np.asarray(metric.f1_curve, dtype=np.float64)
    px = np.asarray(metric.px, dtype=np.float64)
    if f1.size == 0 or px.size == 0:
        return {}
    f1_mean = f1.mean(axis=0) if f1.ndim == 2 else f1
    # Auto-label output is reviewed by a person, so stay recall-friendly: a confidence whose F1 is within
    # 2% of the best. Scores measured on the training images are optimistic, so cap harder then.
    near_best = np.where(f1_mean >= 0.98 * f1_mean.max())[0]
    # The middle of the near-best plateau: its lowest edge on training images can be ~0.01, which on
    # new images lets through near-random low-score boxes (e.g. a second class on the same object).
    i = int(near_best[len(near_best) // 2]) if len(near_best) else int(f1_mean.argmax())
    cap = 0.25 if checked_on_train else 0.5
    p = np.asarray(metric.p_curve, dtype=np.float64)
    r = np.asarray(metric.r_curve, dtype=np.float64)
    return {
        "recommended_conf": float(np.clip(px[i], 0.01, cap)),
        "f1": float(f1_mean[i]),
        "precision": float((p.mean(axis=0) if p.ndim == 2 else p)[i]),
        "recall": float((r.mean(axis=0) if r.ndim == 2 else r)[i]),
    }


# ============================================================================ worker
class FewShotTrainWorker(QThread):
    log_signal = Signal(str)
    progress_signal = Signal(int, int, str)
    finished_signal = Signal(bool, str, str, dict)  # ok, message, model_path, metadata

    def __init__(
        self,
        store: ProjectStore,
        name: str,
        device: str = "cpu",
        base_model: str = "",
        epochs: int = 0,
        imgsz: int = 640,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.store = store  # a snapshot: the user may keep labeling meanwhile
        self.name = name or "fewshot"
        self.device = device
        self.base_model = base_model
        self.epochs = int(epochs)
        self.imgsz = int(imgsz)
        self._stop = False

    def request_stop(self) -> None:
        self._stop = True
        self.log_signal.emit("Đang dừng an toàn...")

    def run(self) -> None:
        try:
            plan = analyse_project(self.store)
            if not plan.ok:
                raise ValueError("\n".join(plan.errors))
            for w in plan.warnings:
                self.log_signal.emit(f"Lưu ý: {w}")
            if self.store.task == TaskType.CLASSIFICATION:
                path, meta = self._run_classification(plan)
            else:
                path, meta = self._run_spatial(plan)
            try:
                from .preprocess_link import attach_preprocess_to_model

                note = attach_preprocess_to_model(self.store.root_dir, path) if self.store.root_dir else None
                if note:
                    self.log_signal.emit(note)
            except Exception:
                pass
            q = meta.get("quality") or {}
            q_txt = f"{q.get('metric')}: {q['value'] * 100:.1f}%" if isinstance(q.get("value"), (int, float)) else "chưa ước lượng"
            msg = f"Train few-shot hoàn tất ({self.store.task.short_name}) — {q_txt}\nModel: {path}"
            self.finished_signal.emit(True, msg, path, meta)
        except Exception as ex:
            logging.getLogger("vtdl").exception("FewShotTrainWorker failed")
            self.finished_signal.emit(False, f"Lỗi train few-shot: {ex}", "", {})

    def _base_meta(self, plan: FewShotPlan) -> dict:
        return {
            "task": self.store.task.value,
            "name": self.name,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source_folder": str(self.store.root_dir or ""),
            "classes": plan.trained_classes(),
            "labeled_images": plan.labeled_images,
            "background_images": plan.background_images,
            "per_class_objects": {k: v for k, v in plan.per_class_objects.items() if v},
        }

    def _run_classification(self, plan: FewShotPlan) -> Tuple[str, dict]:
        run_dir = new_run_dir(FEWSHOT_KIND, TaskType.CLASSIFICATION, self.name)
        clf, quality = _train_prototypes(
            self.store, self.device, lambda c, t, m: self.progress_signal.emit(c, t, m), self.log_signal.emit
        )
        path = run_dir / PROTO_FILE
        clf.save(path)
        meta = {**self._base_meta(plan), "type": "prototype", "model": PROTO_FILE, "backbone": "resnet18",
                "threshold": clf.threshold, "quality": quality, "classes": clf.class_names,
                # "unsure" images are rejected by the cosine threshold, so the probability filter stays low
                "recommended_conf": 0.05}
        _write_meta(run_dir, meta)
        return str(path), meta

    def _run_spatial(self, plan: FewShotPlan) -> Tuple[str, dict]:
        import core.backends  # noqa: F401  (register backends)
        from .backend_base import BackendRegistry, TrainCallbacks, TrainConfig
        from .dataset_io import ExportOptions, export_dataset

        task = self.store.task
        # Train only on classes that have examples; the temp dataset is rebuilt from the project each time
        st = self.store
        st.autosave = False
        keep = set(plan.trained_classes())
        st.classes = [c for c in st.classes if c.name in keep]
        tmp = Path(tempfile.mkdtemp(prefix="vtdl_fewshot_"))
        try:
            n_items = plan.labeled_images + plan.background_images
            use_val = plan.labeled_images >= VAL_SPLIT_MIN_IMAGES
            summary = export_dataset(
                st, ExportOptions(tmp / "ds", "yolo", 0.8 if use_val else 1.0, 0.2 if use_val else 0.0, 0.0, seed=42)
            )
            n_train = summary.train_count
            epochs, batch, extra = fewshot_yolo_settings(task, n_train, self.epochs)
            base = self.base_model or default_base_model(task)
            self.log_signal.emit(
                f"Fine-tune few-shot từ {Path(base).name}: {n_items} ảnh ({plan.background_images} ảnh trống), "
                f"train {summary.train_count} / kiểm tra {summary.val_count or summary.train_count}"
                f"{'' if use_val else ' (chính tập train — ước lượng lạc quan)'} · {epochs} epoch · backbone đóng băng"
            )
            run_name = run_folder_name(task, self.name)
            last = {"score": None, "metric": None, "best": None}

            def on_epoch(payload: dict) -> None:
                self.progress_signal.emit(payload["epoch"], payload["total_epochs"],
                                          f"Epoch {payload['epoch']}/{payload['total_epochs']}")
                metrics = payload.get("metrics") or {}
                if metrics:
                    key = next(iter(metrics))
                    val = float(metrics[key])
                    last["metric"] = key
                    last["score"] = val
                    last["best"] = val if last["best"] is None else max(last["best"], val)

            cfg = TrainConfig(
                task=task, dataset_path=str(summary.yaml_path), model_path=base, backend_id="ultralytics_yolo",
                device=self.device, epochs=epochs, imgsz=self.imgsz, batch=batch, lr0=0.01,
                patience=int(extra.pop("patience")), project_dir=str(kind_dir(FEWSHOT_KIND)), run_name=run_name,
                cache="ram", extra=extra,
            )
            backend = BackendRegistry.get("ultralytics_yolo")
            best_path, msg = backend.train(cfg, TrainCallbacks(self.log_signal.emit, on_epoch, lambda: self._stop))
            if not best_path or not Path(best_path).is_file():
                raise RuntimeError("Không tạo được model (train bị dừng quá sớm?).")
            run_dir = Path(best_path).parent.parent
            quality = {"metric": last["metric"], "value": last["best"], "checked_on_train": not use_val}
            calib = {}
            try:
                self.progress_signal.emit(0, 0, "Hiệu chỉnh ngưỡng conf...")
                calib = calibrate_confidence(best_path, str(summary.yaml_path), task, self.device, tmp, not use_val)
                if calib:
                    self.log_signal.emit(
                        f"Ngưỡng conf đề xuất cho Auto Label: {calib['recommended_conf']:.2f} "
                        f"(F1 {calib['f1']:.2f} · Precision {calib['precision']:.2f} · Recall {calib['recall']:.2f})"
                    )
            except Exception as ex:
                self.log_signal.emit(f"Không hiệu chỉnh được ngưỡng conf: {ex}")
            meta = {**self._base_meta(plan), "type": "yolo_finetune", "model": str(Path(best_path).relative_to(run_dir).as_posix()),
                    "base_model": Path(base).name, "epochs": epochs, "frozen_layers": extra.get("freeze"), "quality": quality,
                    "recommended_conf": calib.get("recommended_conf"), "calibration": calib,
                    "classes": [c.name for c in st.classes]}
            _write_meta(run_dir, meta)
            return best_path, meta
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
