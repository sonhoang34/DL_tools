"""
Apply Auto-Label predictions to a project without destroying existing work.

- Class filter: only the classes the user selected are kept and added to the project.
- Merge mode per image:
    "unlabeled_only"  images that already have labels are left untouched (default, safest)
    "append"          keep existing labels, add new predictions (duplicates of an existing
                      same-class object are skipped)
    "replace"         replace only the labels of the selected classes; other classes are kept
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Collection, Dict, List, Optional, Set, Tuple

from .project_store import ProjectStore
from .types import Annotation

MERGE_MODES: List[Tuple[str, str]] = [
    ("unlabeled_only", "Chỉ ảnh chưa có nhãn"),
    ("append", "Thêm vào nhãn cũ"),
    ("replace", "Thay lớp đã chọn"),
    ("fresh", "Bỏ nhãn cũ, chỉ dùng kết quả mới"),
]
MERGE_MODES_HELP = (
    "Cách xử lý ảnh đã có nhãn:\n"
    "• Chỉ ảnh chưa có nhãn: ảnh đã gán giữ nguyên (an toàn nhất)\n"
    "• Thêm vào nhãn cũ: giữ nhãn vẽ tay, thêm dự đoán mới, bỏ nhãn trùng\n"
    "• Thay lớp đã chọn: chỉ thay nhãn của các lớp đã chọn, lớp khác giữ nguyên\n"
    "• Bỏ nhãn cũ: không dùng nhãn / lớp có sẵn trong thư mục — chỉ có lớp đã chọn và nhãn mới\n"
    "  (khi chuyển sang Tab Gán nhãn, dự án cũ được thay; bản cũ giữ ở .bak)"
)
FRESH_MODE = "fresh"
DUPLICATE_IOU = 0.7
# "One object = one label": boxes of ANY class overlapping more than this are the same object.
# (Model NMS only merges boxes of the SAME class, so one capsule could get pill_2 + pill_4.)
SAME_OBJECT_IOU = 0.5


@dataclass
class AutoLabelApplyStats:
    images_changed: int = 0
    images_skipped_labeled: int = 0
    labels_added: int = 0
    labels_removed: int = 0
    duplicates_skipped: int = 0
    overlaps_merged: int = 0
    changed_keys: Set[str] = field(default_factory=set)  # store.image_key of images that got new labels
    skipped_keys: Set[str] = field(default_factory=set)  # images left untouched because already labeled

    def summary(self) -> str:
        parts = [f"{self.images_changed} ảnh được cập nhật", f"+{self.labels_added} nhãn"]
        if self.labels_removed:
            parts.append(f"-{self.labels_removed} nhãn cũ được thay")
        if self.images_skipped_labeled:
            parts.append(f"bỏ qua {self.images_skipped_labeled} ảnh đã có nhãn")
        if self.duplicates_skipped:
            parts.append(f"bỏ {self.duplicates_skipped} nhãn trùng")
        if self.overlaps_merged:
            parts.append(f"gộp {self.overlaps_merged} khung chồng lên cùng vật")
        return ", ".join(parts)


def filter_predictions(
    predictions: Dict[str, List[Annotation]],
    class_names: List[str],
    selected: Optional[Collection[str]],
) -> Dict[str, List[Annotation]]:
    """Drop predictions whose model class is not selected (None = keep everything)."""
    if selected is None:
        return predictions
    keep = {i for i, n in enumerate(class_names) if n in set(selected)}
    return {k: [a for a in v if a.class_id in keep] for k, v in predictions.items()}


def _box(a: Annotation) -> Optional[Tuple[float, float, float, float]]:
    if not a.points:
        return None
    xs = [p[0] for p in a.points]
    ys = [p[1] for p in a.points]
    return min(xs), min(ys), max(xs), max(ys)


def _iou(a: Annotation, b: Annotation) -> float:
    ba, bb = _box(a), _box(b)
    if ba is None or bb is None:
        return 0.0
    ix = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
    iy = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
    inter = ix * iy
    union = (ba[2] - ba[0]) * (ba[3] - ba[1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter
    return inter / union if union > 0 else 0.0


def suppress_overlaps(anns: List[Annotation], iou_thr: float = SAME_OBJECT_IOU) -> Tuple[List[Annotation], int]:
    """
    Class-agnostic NMS: when shapes of any class overlap above iou_thr, keep only the most confident
    (manual labels without a confidence count as certain). Whole-image labels are left alone.
    """
    shapes = [a for a in anns if a.shape_type != "image" and a.points]
    others = [a for a in anns if not (a.shape_type != "image" and a.points)]
    order = sorted(shapes, key=lambda a: -(a.confidence if a.confidence is not None else 1.0))
    kept: List[Annotation] = []
    for a in order:
        if all(_iou(a, k) < iou_thr for k in kept):
            kept.append(a)
    return others + kept, len(shapes) - len(kept)


def apply_autolabel(
    store: ProjectStore,
    predictions: Dict[str, List[Annotation]],
    class_names: List[str],
    mode: str = "unlabeled_only",
    selected: Optional[Collection[str]] = None,
    record_undo: bool = True,
    one_label_per_object: bool = True,
) -> AutoLabelApplyStats:
    """
    Merge model predictions (class ids = model indices) into the store. Saves once.
    one_label_per_object: overlapping shapes of different classes are treated as the same object —
    among new predictions only the most confident survives, and a prediction on top of an existing
    label (any class) is not added.
    """
    stats = AutoLabelApplyStats()
    predictions = filter_predictions(predictions, class_names, selected)

    # Only add classes the user chose (or, without a filter, the ones actually predicted)
    if selected is not None:
        wanted = [n for n in class_names if n in set(selected)]
    else:
        used = sorted({a.class_id for anns in predictions.values() for a in anns})
        wanted = [class_names[i] for i in used if 0 <= i < len(class_names)]

    with store.batch():
        name_to_cid: Dict[str, int] = {}
        for name in wanted:
            existing = store.get_class_by_name(name)
            name_to_cid[name] = existing.class_id if existing is not None else store.add_class(name).class_id
        idx_to_cid = {i: name_to_cid[n] for i, n in enumerate(class_names) if n in name_to_cid}
        replace_cids = set(idx_to_cid.values())

        for img_key, anns in predictions.items():
            new = [
                Annotation(idx_to_cid[a.class_id], a.shape_type, list(a.points), a.confidence, dict(a.extra))
                for a in anns
                if a.class_id in idx_to_cid
            ]
            if one_label_per_object:
                new, merged_n = suppress_overlaps(new)
                stats.overlaps_merged += merged_n
            old = store.get_annotations(img_key)
            image_level = any(a.shape_type == "image" for a in old + new)

            key = store.image_key(img_key)
            if mode in ("unlabeled_only", FRESH_MODE):
                if old or store.is_background(img_key):
                    stats.images_skipped_labeled += 1
                    stats.skipped_keys.add(key)
                    continue
                merged, removed = new, 0
            elif mode == "append":
                if image_level and any(a.shape_type == "image" for a in old):
                    stats.images_skipped_labeled += 1  # one class per image: keep the manual one
                    stats.skipped_keys.add(key)
                    continue
                kept_new = []
                for a in new:
                    if one_label_per_object:
                        dup = any(o.shape_type != "image" and _iou(o, a) >= SAME_OBJECT_IOU for o in old)
                    else:
                        dup = any(o.class_id == a.class_id and _iou(o, a) >= DUPLICATE_IOU for o in old)
                    if dup:
                        stats.duplicates_skipped += 1
                    else:
                        kept_new.append(a)
                merged, removed, new = old + kept_new, 0, kept_new
            else:  # replace
                if image_level and not new:
                    continue  # nothing predicted for the selected classes: keep the manual class
                kept_old = [a for a in old if a.class_id not in replace_cids]
                if one_label_per_object:  # a kept manual label of another class wins over a new box on it
                    before = len(new)
                    new = [a for a in new if all(_iou(a, o) < SAME_OBJECT_IOU for o in kept_old if o.shape_type != "image")]
                    stats.duplicates_skipped += before - len(new)
                merged, removed = kept_old + new, len(old) - len(kept_old)

            if not new and not removed:
                continue
            store.set_annotations(img_key, merged, record_undo=record_undo)
            stats.images_changed += 1
            stats.changed_keys.add(key)
            stats.labels_added += len(new)
            stats.labels_removed += removed
    return stats


def existing_project_summary(folder: str | Path) -> Optional[Tuple[int, int]]:
    """(labeled images, classes) of the project file already in an image folder, or None."""
    from .project_store import PROJECT_FILENAME

    p = Path(folder) / PROJECT_FILENAME
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    labeled = sum(1 for v in (data.get("annotations") or {}).values() if v)
    return labeled, len(data.get("classes") or [])
