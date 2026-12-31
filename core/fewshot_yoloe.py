"""
Few-shot Auto-Label with YOLOE visual prompts (Detection & Segmentation only).

The user labels a few examples per class in the Labeling tab. For every example image, YOLOE
turns the boxes of each class into a visual-prompt embedding (VPE). The embeddings of a class
from all example images are averaged into one prototype, and the model then runs as an
ordinary detector/segmenter whose classes are those prototypes — fast, batched, no training.

Only bounding boxes are used as prompts (segmentation polygons are converted to their box).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QThread, Signal

from .io_utils import ensure_local_yolo_config, get_app_dir, imread_unicode
from .project_store import ProjectStore
from .types import Annotation, TaskType

FEWSHOT_TASKS = (TaskType.DETECTION, TaskType.SEGMENTATION)
MAX_REFERENCE_IMAGES = 60  # enough to build stable prototypes; keeps the setup step fast
MIN_EXAMPLES_HINT = 3
INFER_BATCH = 8

ProgressCb = Optional[Callable[[int, int, str], None]]


def list_yoloe_models() -> List[Tuple[str, str]]:
    """YOLOE weights found in models/ (prompt-free '-pf' weights cannot take visual prompts)."""
    out = []
    models_dir = get_app_dir() / "models"
    if models_dir.is_dir():
        for p in sorted(models_dir.glob("yoloe*.pt")):
            if "-pf" in p.stem.lower():
                continue
            out.append((str(p), f"{p.name} [Local]"))
    return out


@dataclass
class ReferenceImage:
    path: Path
    boxes: np.ndarray  # (N, 4) xyxy pixels
    class_idx: np.ndarray  # (N,) index into the selected class list


@dataclass
class ReferenceSet:
    class_names: List[str]
    images: List[ReferenceImage] = field(default_factory=list)
    box_counts: Dict[str, int] = field(default_factory=dict)
    image_counts: Dict[str, int] = field(default_factory=dict)

    def usable_classes(self) -> List[str]:
        return [n for n in self.class_names if self.box_counts.get(n, 0) > 0]


def _ann_box(a: Annotation) -> Optional[Tuple[float, float, float, float]]:
    if a.shape_type not in ("bbox", "polygon", "obb") or len(a.points) < 2:
        return None
    xs = [p[0] for p in a.points]
    ys = [p[1] for p in a.points]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def example_counts(store: ProjectStore) -> Tuple[Dict[str, int], Dict[str, int]]:
    """(boxes per class name, images per class name) among the labeled images of a project."""
    id_to_name = {c.class_id: c.name for c in store.classes}
    boxes: Dict[str, int] = {}
    images: Dict[str, int] = {}
    for anns in store.annotations.values():
        seen = set()
        for a in anns:
            name = id_to_name.get(a.class_id)
            if name is None or _ann_box(a) is None:
                continue
            boxes[name] = boxes.get(name, 0) + 1
            seen.add(name)
        for name in seen:
            images[name] = images.get(name, 0) + 1
    return boxes, images


def collect_references(store: ProjectStore, class_names: Sequence[str], max_images: int = MAX_REFERENCE_IMAGES) -> ReferenceSet:
    """Labeled images of the project that contain at least one box of a selected class."""
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    cid_to_idx = {c.class_id: name_to_idx[c.name] for c in store.classes if c.name in name_to_idx}
    ref = ReferenceSet(list(class_names))
    candidates: List[ReferenceImage] = []
    for p in store.image_paths:
        boxes, idxs = [], []
        for a in store.annotations.get(store.image_key(p), []):
            if a.class_id not in cid_to_idx:
                continue
            b = _ann_box(a)
            if b is None:
                continue
            boxes.append(b)
            idxs.append(cid_to_idx[a.class_id])
        if boxes:
            candidates.append(ReferenceImage(Path(p), np.array(boxes, dtype=np.float32), np.array(idxs, dtype=np.int64)))
    # Keep every class represented when capping: round-robin over classes
    if len(candidates) > max_images:
        by_class: Dict[int, List[ReferenceImage]] = {}
        for r in candidates:
            for c in set(r.class_idx.tolist()):
                by_class.setdefault(c, []).append(r)
        chosen: List[ReferenceImage] = []
        seen_ids = set()
        while len(chosen) < max_images and any(by_class.values()):
            for c in sorted(by_class):
                if by_class[c] and len(chosen) < max_images:
                    r = by_class[c].pop(0)
                    if id(r) not in seen_ids:
                        seen_ids.add(id(r))
                        chosen.append(r)
        candidates = chosen
    ref.images = candidates
    for r in candidates:
        for c in r.class_idx.tolist():
            name = class_names[c]
            ref.box_counts[name] = ref.box_counts.get(name, 0) + 1
        for c in set(r.class_idx.tolist()):
            name = class_names[c]
            ref.image_counts[name] = ref.image_counts.get(name, 0) + 1
    return ref


class YoloeFewShot:
    """Build class prototypes from example boxes, then label images with them."""

    def __init__(self, model_path: str, device: str = "cpu", imgsz: int = 640) -> None:
        ensure_local_yolo_config()
        import torch
        from ultralytics import YOLOE

        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.imgsz = imgsz
        self.model = YOLOE(model_path)
        self.is_seg = "seg" in str(getattr(self.model, "task", "")) or "-seg" in Path(model_path).stem
        self.class_names: List[str] = []

    def build_prototypes(self, ref: ReferenceSet, progress_cb: ProgressCb = None, is_stop=None) -> List[str]:
        """Average the visual-prompt embedding of every class over all example images."""
        import torch
        from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor

        predictor_cls = YOLOEVPSegPredictor if self.is_seg else YOLOEVPDetectPredictor
        predictor = predictor_cls(
            overrides={"task": "segment" if self.is_seg else "detect", "mode": "predict", "save": False,
                       "verbose": False, "batch": 1, "device": self.device, "imgsz": self.imgsz},
        )
        predictor.setup_model(model=self.model.model, verbose=False)

        sums: Dict[int, torch.Tensor] = {}
        counts: Dict[int, int] = {}
        total = len(ref.images)
        for i, r in enumerate(ref.images):
            if is_stop and is_stop():
                break
            img = imread_unicode(r.path)
            if img is None:
                continue
            classes_here = sorted(set(r.class_idx.tolist()))
            local = np.array([classes_here.index(c) for c in r.class_idx.tolist()], dtype=np.int64)
            predictor.set_prompts({"bboxes": r.boxes.copy(), "cls": local})
            vpe = predictor.get_vpe(img)  # (1, len(classes_here), D), L2-normalized, sorted class order
            for j, c in enumerate(classes_here):
                v = vpe[0, j].detach().float()
                sums[c] = sums[c] + v if c in sums else v.clone()
                counts[c] = counts.get(c, 0) + 1
            if progress_cb:
                progress_cb(i + 1, total, f"Học mẫu từ ảnh {r.path.name} ({i + 1}/{total})")

        usable = [c for c in range(len(ref.class_names)) if c in sums]
        if not usable:
            raise ValueError("Không có mẫu hợp lệ nào cho các lớp đã chọn.")
        protos = torch.stack([torch.nn.functional.normalize(sums[c] / counts[c], dim=-1) for c in usable])
        self.class_names = [ref.class_names[c] for c in usable]
        self.model.set_classes(self.class_names, protos.unsqueeze(0))
        return self.class_names

    def predict(
        self,
        image_paths: Sequence[Path],
        task: TaskType,
        conf: float,
        iou: float,
        progress_cb: ProgressCb = None,
        is_stop=None,
    ) -> Dict[str, List[Annotation]]:
        """Run the prototype model; class ids in the result index self.class_names."""
        from .backends.yolo_backend import _simplify_polygon

        out: Dict[str, List[Annotation]] = {}
        total = len(image_paths)
        want_poly = task == TaskType.SEGMENTATION
        if want_poly and not self.is_seg:
            raise ValueError("Model YOLOE này không có nhánh segmentation — hãy chọn file *-seg.pt.")
        for start in range(0, total, INFER_BATCH):
            if is_stop and is_stop():
                break
            chunk = [Path(p) for p in image_paths[start : start + INFER_BATCH]]
            loaded = [(p, imread_unicode(p)) for p in chunk]
            loaded = [(p, im) for p, im in loaded if im is not None]
            if loaded:
                results = self.model.predict(
                    [im for _, im in loaded], conf=float(conf), iou=float(iou), device=self.device,
                    imgsz=self.imgsz, verbose=False,
                )
                for (p, _), r in zip(loaded, results):
                    anns: List[Annotation] = []
                    if r.boxes is not None and len(r.boxes):
                        boxes = r.boxes.xyxy.cpu().numpy()
                        cls = r.boxes.cls.cpu().numpy().astype(int)
                        confs = r.boxes.conf.cpu().numpy()
                        polys = r.masks.xy if (want_poly and r.masks is not None) else None
                        for k, (b, c, cf) in enumerate(zip(boxes, cls, confs)):
                            if want_poly and polys is not None and len(polys[k]) >= 3:
                                pts = _simplify_polygon(polys[k])
                                anns.append(Annotation(int(c), "polygon", [(float(x), float(y)) for x, y in pts], float(cf)))
                            elif not want_poly:
                                anns.append(Annotation(int(c), "bbox", [(float(b[0]), float(b[1])), (float(b[2]), float(b[3]))], float(cf)))
                    out[str(p.resolve())] = anns
            if progress_cb:
                done = min(total, start + len(chunk))
                progress_cb(done, total, f"YOLOE few-shot ({done}/{total}): {chunk[-1].name}")
        return out


class FewShotAutoLabelWorker(QThread):
    """Same signals as AutoLabelWorker, so the Auto-Label tab handles both identically."""

    progress_signal = Signal(int, int, str)
    finished_signal = Signal(bool, str, dict, list, object)  # ok, msg, preds, class_names, task

    def __init__(
        self,
        model_path: str,
        image_paths: List[Path],
        references: ReferenceSet,
        task: TaskType,
        conf: float = 0.25,
        iou: float = 0.5,
        device: str = "cpu",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.image_paths = list(image_paths)
        self.references = references
        self.task = task
        self.conf = conf
        self.iou = iou
        self.device = device
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            if self.task not in FEWSHOT_TASKS:
                raise ValueError("Auto Label theo mẫu (YOLOE) chỉ hỗ trợ Object Detection và Segmentation.")
            stop = lambda: self._stop_requested  # noqa: E731
            progress = lambda c, t, m: self.progress_signal.emit(c, t, m)  # noqa: E731
            fs = YoloeFewShot(self.model_path, self.device)
            names = fs.build_prototypes(self.references, progress, stop)
            preds = fs.predict(self.image_paths, self.task, self.conf, self.iou, progress, stop)
            n = sum(len(v) for v in preds.values())
            counts = ", ".join(f"{k}: {self.references.box_counts.get(k, 0)} mẫu" for k in names)
            msg = (
                f"[YOLOE few-shot] Auto-Label hoàn tất ({self.task.short_name}): {len(preds)} ảnh, tạo {n} nhãn.\n"
                f"Học từ {len(self.references.images)} ảnh mẫu — {counts}"
            )
            self.finished_signal.emit(True, msg, preds, names, self.task)
        except Exception as ex:
            logging.getLogger("vtdl").exception("FewShotAutoLabelWorker failed")
            self.finished_signal.emit(False, f"Lỗi Auto-Label theo mẫu: {ex}", {}, [], self.task)
