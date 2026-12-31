from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

from .augmentation import AugmentConfig, apply_augmentation
from .io_utils import IMAGE_EXTENSIONS, collect_images, imread_unicode, imwrite_unicode, read_image_size, resolve_cls_root
from .project_store import ProjectStore
from .types import Annotation, ClassConfig, DEFAULT_PALETTE, TaskType


@dataclass
class ExportOptions:
    output_dir: Path
    dataset_format: str  # "yolo", "coco", "cls_folder"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    include_unlabeled: bool = False
    seed: int = 42
    augment_config: Optional[AugmentConfig] = None
    # Split unit: "none" = each image independently, "parent_dir" = all images of one sub-folder
    # (track / video / production lot) stay in the same split, "name_prefix" = file-name part
    # before the last "_" is the group. Grouping prevents near-duplicate frames leaking into Test.
    group_by: str = "none"
    # Remove previously exported content (images/, labels/, train/, val/, test/, yaml/meta) first
    clear_output: bool = False


GROUP_MODES = ("none", "parent_dir", "name_prefix")
_EXPORT_OWNED_ENTRIES = (
    "images",
    "labels",
    "train",
    "val",
    "test",
    "data.yaml",
    "dataset_meta.json",
    "_vtdl_preprocess.json",
)


@dataclass
class ExportSummary:
    output_dir: Path
    dataset_format: str
    task: TaskType
    train_count: int
    val_count: int
    test_count: int
    augmented_train_added: int
    yaml_path: Optional[Path] = None
    num_groups: int = 0
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Import / Load existing dataset folder
# ---------------------------------------------------------------------------

def _parse_yaml_names(yaml_path: Path) -> List[str]:
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        names = data.get("names", [])
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
        if isinstance(names, list):
            return [str(x) for x in names]
    except Exception:
        pass
    return []


def _yaml_task_str(yaml_path: Path) -> str:
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        return str(data.get("task", "")).lower()
    except Exception:
        return ""


def _find_label_file_for_image(img_path: Path, dataset_root: Path) -> Optional[Path]:
    # Strategy 1: same directory .txt
    cand1 = img_path.with_suffix(".txt")
    if cand1.is_file():
        return cand1
    # Strategy 2: replace /images/ segment with /labels/
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            new_parts = parts[:i] + ["labels"] + parts[i + 1 :]
            cand2 = Path(*new_parts).with_suffix(".txt")
            if cand2.is_file():
                return cand2
            break
    # Strategy 3: dataset_root/labels/<stem>.txt
    cand3 = dataset_root / "labels" / f"{img_path.stem}.txt"
    if cand3.is_file():
        return cand3
    return None


def _detect_yolo_task_from_labels(label_files: List[Path], fallback: TaskType) -> TaskType:
    for lf in label_files[:50]:
        try:
            for line in lf.read_text(encoding="utf-8").splitlines():
                toks = line.strip().split()
                if not toks:
                    continue
                n = len(toks)
                if n == 5:
                    return TaskType.DETECTION
                if n == 9:
                    # 9 tokens = cls + 4 xy pairs -> OBB (or 4-point polygon)
                    if fallback == TaskType.SEGMENTATION:
                        return TaskType.SEGMENTATION
                    return TaskType.OBB
                if n > 9 and (n - 1) % 2 == 0:
                    return TaskType.SEGMENTATION
        except Exception:
            continue
    return fallback


def load_existing_dataset(
    folder: str | Path,
    preferred_task: Optional[TaskType] = None,
) -> Tuple[ProjectStore, str]:
    """
    Auto-detect and load an existing dataset folder into a ProjectStore:
      1) COCO JSON dataset (annotations.json / _annotations.coco.json)
      2) YOLO dataset (data.yaml or images/ + labels/)
      3) Classification folder dataset (train/<class>/*.jpg or <class>/*.jpg)
    Returns (store, summary_message).
    """
    root = resolve_cls_root(folder) if Path(folder).is_file() else Path(folder).resolve()
    store = ProjectStore()
    store.root_dir = root

    # --- Case 1: COCO JSON ---
    coco_jsons = [
        p for p in root.rglob("*.json")
        if p.name != "_vtdl_project.json"
    ]
    valid_coco_files: List[Path] = []
    for jf in coco_jsons:
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "images" in d and "annotations" in d and "categories" in d:
                valid_coco_files.append(jf)
        except Exception:
            continue

    if valid_coco_files:
        all_imgs: List[Path] = []
        seen_imgs = set()
        cat_name_to_cid: Dict[str, int] = {}
        store.classes = []
        has_seg = False
        has_obb = False

        for jf in valid_coco_files:
            d = json.loads(jf.read_text(encoding="utf-8"))
            cat_id_map: Dict[int, int] = {}
            for cat in sorted(d.get("categories", []), key=lambda x: x.get("id", 0)):
                cname = str(cat.get("name", f"class_{cat.get('id', 0)}"))
                if cname not in cat_name_to_cid:
                    cid = len(store.classes)
                    store.classes.append(
                        ClassConfig(cid, cname, DEFAULT_PALETTE[cid % len(DEFAULT_PALETTE)], 2, 0.25, True)
                    )
                    cat_name_to_cid[cname] = cid
                cat_id_map[int(cat["id"])] = cat_name_to_cid[cname]

            img_id_to_path: Dict[int, Path] = {}
            for im in d.get("images", []):
                fname = im.get("file_name", "")
                candidates = [
                    jf.parent / fname,
                    jf.parent / "images" / fname,
                    root / fname,
                    root / "images" / fname,
                ]
                found_p = next((c.resolve() for c in candidates if c.is_file()), None)
                if found_p is not None:
                    img_id_to_path[int(im["id"])] = found_p
                    if found_p not in seen_imgs:
                        seen_imgs.add(found_p)
                        all_imgs.append(found_p)

            anns_by_img: Dict[Path, List[Annotation]] = defaultdict(list)
            for a in d.get("annotations", []):
                im_p = img_id_to_path.get(int(a.get("image_id", -1)))
                if im_p is None:
                    continue
                cid = cat_id_map.get(int(a.get("category_id", 0)), 0)
                if "obb_points" in a and len(a["obb_points"]) == 4:
                    has_obb = True
                    pts = [(float(p[0]), float(p[1])) for p in a["obb_points"]]
                    anns_by_img[im_p].append(Annotation(cid, "obb", pts))
                elif a.get("segmentation") and isinstance(a["segmentation"], list) and len(a["segmentation"]) > 0 and isinstance(a["segmentation"][0], list) and len(a["segmentation"][0]) >= 6:
                    has_seg = True
                    flat = a["segmentation"][0]
                    pts = [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat) - 1, 2)]
                    anns_by_img[im_p].append(Annotation(cid, "polygon", pts))
                elif a.get("bbox") and len(a["bbox"]) == 4:
                    bx, by, bw, bh = [float(v) for v in a["bbox"]]
                    anns_by_img[im_p].append(Annotation(cid, "bbox", [(bx, by), (bx + bw, by + bh)]))

            for im_p, al in anns_by_img.items():
                key = store.image_key(im_p)
                store.annotations[key] = al

        all_imgs.sort(key=lambda x: str(x).lower())
        store.image_paths = all_imgs
        if has_obb:
            store.task = TaskType.OBB
        elif has_seg:
            store.task = TaskType.SEGMENTATION
        else:
            store.task = TaskType.DETECTION
        if not store.classes:
            store.classes = [ClassConfig(0, "object", DEFAULT_PALETTE[0], 2, 0.25, True)]
        return store, f"Đã nạp COCO dataset ({store.task.short_name}): {len(all_imgs)} ảnh, {len(store.classes)} lớp."

    # --- Case 2: YOLO dataset (data.yaml or labels/ folder) ---
    yaml_files = [p for p in root.glob("*.yaml")] + [p for p in root.glob("*.yml")]
    all_imgs = collect_images(root, recursive=True)
    is_cls_yaml = bool(yaml_files) and _yaml_task_str(yaml_files[0]) in ("classify", "classification")
    has_labels_dir = False
    matched_labels: List[Tuple[Path, Path]] = []
    if not is_cls_yaml:
        has_labels_dir = (root / "labels").is_dir() or any(p.is_dir() for p in root.rglob("labels"))
        # Check if there are matching .txt label files
        for im_p in all_imgs:
            lf = _find_label_file_for_image(im_p, root)
            if lf is not None:
                matched_labels.append((im_p, lf))

    if not is_cls_yaml and (yaml_files or has_labels_dir or matched_labels):
        names: List[str] = []
        yaml_task: Optional[TaskType] = None
        if yaml_files:
            names = _parse_yaml_names(yaml_files[0])
            try:
                yraw = yaml.safe_load(yaml_files[0].read_text(encoding="utf-8")) or {}
                tstr = str(yraw.get("task", "")).lower()
                yaml_task_map = {
                    "detect": TaskType.DETECTION,
                    "detection": TaskType.DETECTION,
                    "obb": TaskType.OBB,
                    "segment": TaskType.SEGMENTATION,
                    "segmentation": TaskType.SEGMENTATION,
                    "classify": TaskType.CLASSIFICATION,
                    "classification": TaskType.CLASSIFICATION,
                }
                yaml_task = yaml_task_map.get(tstr)
            except Exception:
                pass
        elif (root / "classes.txt").is_file():
            names = [x.strip() for x in (root / "classes.txt").read_text(encoding="utf-8").splitlines() if x.strip()]

        detected_task = _detect_yolo_task_from_labels(
            [lf for _, lf in matched_labels],
            yaml_task or preferred_task or TaskType.DETECTION,
        )
        if yaml_task is not None and detected_task == TaskType.OBB and yaml_task == TaskType.SEGMENTATION:
            detected_task = TaskType.SEGMENTATION
        elif yaml_task is not None and not matched_labels:
            detected_task = yaml_task
        store.task = detected_task
        store.image_paths = all_imgs

        max_cid = -1
        parsed_map: Dict[Path, List[Annotation]] = {}
        for im_p, lf in matched_labels:
            size = read_image_size(im_p)
            if size is None:
                continue
            w, h = size
            anns: List[Annotation] = []
            for line in lf.read_text(encoding="utf-8").splitlines():
                toks = line.strip().split()
                if not toks:
                    continue
                try:
                    cid = int(float(toks[0]))
                    vals = [float(v) for v in toks[1:]]
                except ValueError:
                    continue
                max_cid = max(max_cid, cid)
                if detected_task == TaskType.DETECTION and len(vals) == 4:
                    cx, cy, bw, bh = vals
                    x1 = (cx - bw / 2.0) * w
                    y1 = (cy - bh / 2.0) * h
                    x2 = (cx + bw / 2.0) * w
                    y2 = (cy + bh / 2.0) * h
                    anns.append(Annotation(cid, "bbox", [(x1, y1), (x2, y2)]))
                elif detected_task == TaskType.OBB and len(vals) == 8:
                    pts = [(vals[i] * w, vals[i + 1] * h) for i in range(0, 8, 2)]
                    anns.append(Annotation(cid, "obb", pts))
                elif detected_task == TaskType.SEGMENTATION and len(vals) >= 6 and len(vals) % 2 == 0:
                    pts = [(vals[i] * w, vals[i + 1] * h) for i in range(0, len(vals), 2)]
                    anns.append(Annotation(cid, "polygon", pts))
                elif len(vals) == 4:
                    cx, cy, bw, bh = vals
                    anns.append(Annotation(cid, "bbox", [((cx - bw / 2) * w, (cy - bh / 2) * h), ((cx + bw / 2) * w, (cy + bh / 2) * h)]))
            if anns:
                parsed_map[im_p] = anns

        num_classes = max(len(names), max_cid + 1, 1)
        store.classes = []
        for cid in range(num_classes):
            cname = names[cid] if cid < len(names) else f"class_{cid}"
            store.classes.append(ClassConfig(cid, cname, DEFAULT_PALETTE[cid % len(DEFAULT_PALETTE)], 2, 0.25, True))

        for im_p, anns in parsed_map.items():
            store.annotations[store.image_key(im_p)] = anns

        return store, f"Đã nạp YOLO dataset ({detected_task.short_name}): {len(all_imgs)} ảnh, {len(matched_labels)} file nhãn, {len(store.classes)} lớp."

    # --- Case 3: Classification folder dataset (train/<cls> or direct <cls> subfolders) ---
    split_dirs = [root / s for s in ("train", "val", "valid", "test") if (root / s).is_dir()]
    cls_dirs_parent = split_dirs if split_dirs else [root]
    class_names_set = set()
    img_class_pairs: List[Tuple[Path, str]] = []

    for parent in cls_dirs_parent:
        for sub in sorted(parent.iterdir()):
            if sub.is_dir() and not sub.name.startswith("."):
                imgs = collect_images(sub, recursive=False)
                if imgs:
                    class_names_set.add(sub.name)
                    for im_p in imgs:
                        img_class_pairs.append((im_p, sub.name))

    if img_class_pairs:
        sorted_names = sorted(class_names_set)
        store.task = TaskType.CLASSIFICATION
        store.classes = [
            ClassConfig(i, name, DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)], 2, 0.25, True)
            for i, name in enumerate(sorted_names)
        ]
        name_to_id = {c.name: c.class_id for c in store.classes}
        store.image_paths = [p for p, _ in img_class_pairs]
        for im_p, cname in img_class_pairs:
            store.annotations[store.image_key(im_p)] = [Annotation(name_to_id[cname], "image", [])]
        return store, f"Đã nạp Classification dataset: {len(img_class_pairs)} ảnh, {len(store.classes)} lớp ({', '.join(sorted_names)})."

    # Fallback: plain image folder
    store.load_from_folder(root, all_imgs, default_task=preferred_task or TaskType.DETECTION)
    return store, f"Đã nạp thư mục ảnh: {len(all_imgs)} ảnh."


# ---------------------------------------------------------------------------
# Export dataset (YOLO / COCO / Classification Folder) with Train/Val/Test split
# ---------------------------------------------------------------------------

def _group_key(img_path: Path, group_by: str) -> str:
    if group_by == "parent_dir":
        return str(img_path.parent.resolve()).lower()
    if group_by == "name_prefix":
        stem = img_path.stem
        prefix = stem.rsplit("_", 1)[0] if "_" in stem else stem
        return f"{str(img_path.parent.resolve()).lower()}|{prefix.lower()}"
    return str(img_path.resolve()).lower()


def _stratified_split(
    items: List[Tuple[Path, List[Annotation]]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
    group_by: str = "none",
) -> Tuple[List[Tuple[Path, List[Annotation]]], List[Tuple[Path, List[Annotation]]], List[Tuple[Path, List[Annotation]]]]:
    """
    Stratified (by primary class) split. With group_by != "none", whole groups (e.g. all
    frames of one track) are assigned to a single split, so near-duplicates cannot leak
    from Train into Val/Test. With group_by == "none" every image is its own group.
    """
    rng = np.random.default_rng(seed)
    total_r = max(1e-6, train_ratio + val_ratio + test_ratio)
    tr_r = train_ratio / total_r
    va_r = val_ratio / total_r

    # 1) Build groups (insertion-ordered for determinism)
    groups: Dict[str, List[Tuple[Path, List[Annotation]]]] = {}
    for item in items:
        groups.setdefault(_group_key(item[0], group_by), []).append(item)

    # 2) Stratify groups by their majority primary class_id (or -1 for background)
    strata: Dict[int, List[List[Tuple[Path, List[Annotation]]]]] = defaultdict(list)
    for grp in groups.values():
        counts: Dict[int, int] = defaultdict(int)
        for _, anns in grp:
            counts[anns[0].class_id if anns else -1] += 1
        majority = max(sorted(counts), key=lambda c: counts[c])
        strata[majority].append(grp)

    train_set, val_set, test_set = [], [], []
    for _, grp_list in strata.items():
        idxs = np.arange(len(grp_list))
        rng.shuffle(idxs)
        shuffled = [grp_list[i] for i in idxs]
        n = sum(len(g) for g in shuffled)
        if len(shuffled) == 1:
            train_set.extend(shuffled[0])
            continue
        n_train = max(1, int(round(n * tr_r)))
        n_val = int(round(n * va_r)) if va_r > 0 else 0
        if test_ratio <= 0:
            n_val = n - n_train
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        # 3) Fill Train, then Val, then Test with whole groups (identical to per-image split
        #    when every group has exactly one image)
        tr_cnt = va_cnt = 0
        for grp in shuffled:
            if tr_cnt < n_train:
                train_set.extend(grp)
                tr_cnt += len(grp)
            elif va_cnt < n_val:
                val_set.extend(grp)
                va_cnt += len(grp)
            else:
                test_set.extend(grp)

    return train_set, val_set, test_set


def _split_warnings(
    classes: List[ClassConfig],
    splits: Dict[str, List[Tuple[Path, List[Annotation]]]],
    ratios: Dict[str, float],
) -> List[str]:
    """Warn when a class is missing from a split that should contain data (typical with few groups)."""
    warnings: List[str] = []
    for split_name, split_items in splits.items():
        if ratios.get(split_name, 0.0) <= 0:
            continue
        present = {a.class_id for _, anns in split_items for a in anns}
        missing = [c.name for c in classes if c.class_id not in present and any(
            a.class_id == c.class_id for its in splits.values() for _, anns in its for a in anns
        )]
        if missing:
            warnings.append(f"Tập '{split_name}' không có mẫu của lớp: {', '.join(missing)}")
    return warnings


def _polygon_area(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0)


def _prepare_output_dir(out_dir: Path, store: ProjectStore, clear: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not clear:
        return
    # Never delete the project's own source images
    for img_p in store.image_paths:
        try:
            Path(img_p).resolve().relative_to(out_dir)
        except ValueError:
            continue
        raise ValueError(
            f"Thư mục xuất '{out_dir}' đang chứa ảnh gốc của dự án — hãy chọn thư mục khác để tránh xóa nhầm dữ liệu nguồn."
        )
    for name in _EXPORT_OWNED_ENTRIES:
        target = out_dir / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()


def _copy_preprocess_marker(store: ProjectStore, out_dir: Path) -> None:
    """Images produced by Tab 1 carry their preprocessing recipe; keep it with the dataset."""
    from .preprocess_engine import PREPROCESS_MARKER, find_preprocess_marker

    if store.root_dir is None:
        return
    marker = find_preprocess_marker(store.root_dir, max_up=1)
    dst = out_dir / PREPROCESS_MARKER
    if marker is not None and marker.resolve() != dst.resolve():
        shutil.copy2(marker, dst)


def _write_source_image(src: Path, dst: Path) -> bool:
    """Copy the original file byte-for-byte (fast, no quality loss, no PNG bloat)."""
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        return True
    except Exception:
        img = imread_unicode(src)
        return img is not None and imwrite_unicode(dst, img)


def _export_ext(src: Path) -> str:
    ext = src.suffix.lower()
    return ext if ext in IMAGE_EXTENSIONS else ".png"


def _aug_ext(src: Path) -> str:
    # Augmented copies are re-encoded: keep JPEG as JPEG, everything else lossless PNG
    return ".jpg" if src.suffix.lower() in (".jpg", ".jpeg") else ".png"


def _format_yolo_lines(
    anns: List[Annotation],
    w: int,
    h: int,
    task: TaskType,
    cid_to_idx: Dict[int, int],
) -> List[str]:
    lines: List[str] = []
    for a in anns:
        if a.class_id not in cid_to_idx:
            continue
        idx = cid_to_idx[a.class_id]
        if task == TaskType.DETECTION:
            if a.shape_type == "bbox" and len(a.points) >= 2:
                (x1, y1), (x2, y2) = a.points[0], a.points[1]
            elif len(a.points) >= 3:
                xs = [p[0] for p in a.points]
                ys = [p[1] for p in a.points]
                x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            else:
                continue
            x1, x2 = max(0.0, min(w, min(x1, x2))), max(0.0, min(w, max(x1, x2)))
            y1, y2 = max(0.0, min(h, min(y1, y2))), max(0.0, min(h, max(y1, y2)))
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            if bw <= 0 or bh <= 0:
                continue
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            lines.append(f"{idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        elif task == TaskType.OBB:
            pts = a.points
            if a.shape_type == "bbox" and len(pts) >= 2:
                (x1, y1), (x2, y2) = pts[0], pts[1]
                pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            if len(pts) != 4:
                continue
            coords = []
            for x, y in pts:
                coords.append(f"{max(0.0, min(1.0, x / w)):.6f}")
                coords.append(f"{max(0.0, min(1.0, y / h)):.6f}")
            lines.append(f"{idx} " + " ".join(coords))

        elif task == TaskType.SEGMENTATION:
            pts = a.points
            if a.shape_type == "bbox" and len(pts) >= 2:
                (x1, y1), (x2, y2) = pts[0], pts[1]
                pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            if len(pts) < 3:
                continue
            coords = []
            for x, y in pts:
                coords.append(f"{max(0.0, min(1.0, x / w)):.6f}")
                coords.append(f"{max(0.0, min(1.0, y / h)):.6f}")
            lines.append(f"{idx} " + " ".join(coords))
    return lines


def _safe_filename(stem: str, idx: int, ext: str) -> str:
    clean = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in stem)
    if not clean:
        clean = "img"
    return f"{clean}_{idx:04d}{ext}"


def export_dataset(
    store: ProjectStore,
    opts: ExportOptions,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> ExportSummary:
    """
    Export labeled project to YOLO, COCO, or Classification Folder format with
    Train/Val/Test split. Offline Augmentation (if enabled) is applied strictly
    to the Train split AFTER splitting to prevent data leakage.
    """
    out_dir = Path(opts.output_dir).resolve()
    _prepare_output_dir(out_dir, store, opts.clear_output)
    _copy_preprocess_marker(store, out_dir)

    task = store.task
    classes = list(store.classes)
    if not classes:
        raise ValueError("Chưa có lớp (class) nào trong dự án.")
    cid_to_idx = {c.class_id: i for i, c in enumerate(classes)}
    cid_to_name = {c.class_id: c.name for c in classes}

    items: List[Tuple[Path, List[Annotation]]] = []
    for p in store.image_paths:
        anns = store.get_annotations(p)
        is_bg = task != TaskType.CLASSIFICATION and store.is_background(p)
        if anns or is_bg or (opts.include_unlabeled and task != TaskType.CLASSIFICATION):
            items.append((p, anns))

    if not items:
        raise ValueError("Chưa có ảnh nào được gán nhãn để xuất dataset.")

    group_by = opts.group_by if opts.group_by in GROUP_MODES else "none"
    train_items, val_items, test_items = _stratified_split(
        items, opts.train_ratio, opts.val_ratio, opts.test_ratio, opts.seed, group_by
    )
    num_groups = len({_group_key(p, group_by) for p, _ in items})
    split_warnings = _split_warnings(
        classes,
        {"train": train_items, "val": val_items, "test": test_items},
        {"train": opts.train_ratio, "val": opts.val_ratio, "test": opts.test_ratio},
    )

    aug_cfg = opts.augment_config
    aug_enabled = bool(aug_cfg and aug_cfg.enabled and aug_cfg.copies_per_image > 0)
    rng = np.random.default_rng(opts.seed + 100)

    fmt = opts.dataset_format.lower()
    if task == TaskType.CLASSIFICATION and fmt == "yolo":
        fmt = "cls_folder"

    total_steps = len(train_items) * (1 + (aug_cfg.copies_per_image if aug_enabled else 0)) + len(val_items) + len(test_items)
    step = 0
    aug_added = 0
    yaml_path: Optional[Path] = None

    def tick(msg: str) -> None:
        nonlocal step
        step += 1
        if progress_cb:
            progress_cb(step, max(1, total_steps), msg)

    # --- Format A: Classification Folder ---
    if fmt == "cls_folder":
        for split_name, split_items in [("train", train_items), ("val", val_items), ("test", test_items)]:
            if not split_items:
                continue
            for idx, (img_p, anns) in enumerate(split_items):
                if not anns:
                    continue
                cname = cid_to_name.get(anns[0].class_id, "unknown")
                dst_dir = out_dir / split_name / cname
                dst_dir.mkdir(parents=True, exist_ok=True)
                out_name = _safe_filename(img_p.stem, idx, _export_ext(img_p))
                if not _write_source_image(img_p, dst_dir / out_name):
                    continue
                tick(f"Xuất {split_name}/{cname}/{out_name}")

                if split_name == "train" and aug_enabled and aug_cfg is not None:
                    img = imread_unicode(img_p)
                    if img is None:
                        continue
                    for k in range(aug_cfg.copies_per_image):
                        aug_img, _, _ = apply_augmentation(img, anns, aug_cfg, rng)
                        aug_name = _safe_filename(f"{img_p.stem}_aug{k+1}", idx, _aug_ext(img_p))
                        imwrite_unicode(dst_dir / aug_name, aug_img)
                        aug_added += 1
                        tick(f"Augment train/{cname}/{aug_name}")

        # data.yaml for convenience: Ultralytics classify trains straight from this folder, and every
        # tab in the app accepts either the folder or this yaml for Classification
        cls_yaml: Dict = {
            "path": str(out_dir),
            "train": "train",
            "val": "val" if val_items else "train",
            "names": {i: c.name for i, c in enumerate(classes)},
            "nc": len(classes),
            "task": task.yolo_task_str,
        }
        if test_items:
            cls_yaml["test"] = "test"
        yaml_path = out_dir / "data.yaml"
        yaml_path.write_text(yaml.safe_dump(cls_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")

        # Write meta json for convenience
        meta = {
            "task": task.value,
            "format": "cls_folder",
            "names": [c.name for c in classes],
        }
        (out_dir / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        return ExportSummary(
            output_dir=out_dir,
            dataset_format="cls_folder",
            task=task,
            train_count=len(train_items) + aug_added,
            val_count=len(val_items),
            test_count=len(test_items),
            augmented_train_added=aug_added,
            yaml_path=yaml_path,
            num_groups=num_groups,
            warnings=split_warnings,
        )

    # --- Format B: YOLO format (Detection / OBB / Segmentation) ---
    if fmt == "yolo":
        for split_name, split_items in [("train", train_items), ("val", val_items), ("test", test_items)]:
            if not split_items:
                continue
            img_dir = out_dir / "images" / split_name
            lbl_dir = out_dir / "labels" / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for idx, (img_p, anns) in enumerate(split_items):
                size = read_image_size(img_p)
                if size is None:
                    continue
                w, h = size
                out_name = _safe_filename(img_p.stem, idx, _export_ext(img_p))
                if not _write_source_image(img_p, img_dir / out_name):
                    continue
                lines = _format_yolo_lines(anns, w, h, task, cid_to_idx)
                (lbl_dir / Path(out_name).with_suffix(".txt")).write_text("\n".join(lines), encoding="utf-8")
                tick(f"Xuất YOLO {split_name}/{out_name}")

                if split_name == "train" and aug_enabled and aug_cfg is not None:
                    img = imread_unicode(img_p)
                    if img is None:
                        continue
                    for k in range(aug_cfg.copies_per_image):
                        aug_img, aug_anns, _ = apply_augmentation(img, anns, aug_cfg, rng)
                        ah, aw = aug_img.shape[:2]
                        aug_name = _safe_filename(f"{img_p.stem}_aug{k+1}", idx, _aug_ext(img_p))
                        imwrite_unicode(img_dir / aug_name, aug_img)
                        aug_lines = _format_yolo_lines(aug_anns, aw, ah, task, cid_to_idx)
                        (lbl_dir / Path(aug_name).with_suffix(".txt")).write_text("\n".join(aug_lines), encoding="utf-8")
                        aug_added += 1
                        tick(f"Augment YOLO train/{aug_name}")

        data_yaml: Dict = {
            "path": str(out_dir),
            "train": "images/train",
            "val": "images/val" if val_items else "images/train",
            "names": {i: c.name for i, c in enumerate(classes)},
            "task": task.yolo_task_str,
        }
        if test_items:
            data_yaml["test"] = "images/test"

        yaml_path = out_dir / "data.yaml"
        yaml_path.write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")

        return ExportSummary(
            output_dir=out_dir,
            dataset_format="yolo",
            task=task,
            train_count=len(train_items) + aug_added,
            val_count=len(val_items),
            test_count=len(test_items),
            augmented_train_added=aug_added,
            yaml_path=yaml_path,
            num_groups=num_groups,
            warnings=split_warnings,
        )

    # --- Format C: COCO JSON format ---
    if fmt == "coco":
        categories = [{"id": i + 1, "name": c.name, "supercategory": "object"} for i, c in enumerate(classes)]

        for split_name, split_items in [("train", train_items), ("val", val_items), ("test", test_items)]:
            if not split_items:
                continue
            split_dir = out_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            coco_images = []
            coco_anns = []
            img_id_counter = 1
            ann_id_counter = 1

            def add_coco_sample(img_arr: Optional[np.ndarray], src_path: Optional[Path], sample_anns: List[Annotation], fname: str) -> None:
                nonlocal img_id_counter, ann_id_counter
                if img_arr is not None:
                    h, w = img_arr.shape[:2]
                    if not imwrite_unicode(split_dir / fname, img_arr):
                        return
                else:
                    size = read_image_size(src_path) if src_path is not None else None
                    if size is None or not _write_source_image(src_path, split_dir / fname):
                        return
                    w, h = size
                cur_img_id = img_id_counter
                img_id_counter += 1
                coco_images.append({"id": cur_img_id, "file_name": fname, "width": w, "height": h})

                for a in sample_anns:
                    if a.class_id not in cid_to_idx:
                        continue
                    cat_id = cid_to_idx[a.class_id] + 1
                    entry: Dict = {
                        "id": ann_id_counter,
                        "image_id": cur_img_id,
                        "category_id": cat_id,
                        "iscrowd": 0,
                    }
                    if a.shape_type == "bbox" and len(a.points) >= 2:
                        (x1, y1), (x2, y2) = a.points[0], a.points[1]
                        bx, by = min(x1, x2), min(y1, y2)
                        bw, bh = abs(x2 - x1), abs(y2 - y1)
                        entry["bbox"] = [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)]
                        entry["area"] = round(bw * bh, 2)
                        entry["segmentation"] = []
                    elif a.shape_type in ("polygon", "obb") and len(a.points) >= 3:
                        xs = [p[0] for p in a.points]
                        ys = [p[1] for p in a.points]
                        bx, by = min(xs), min(ys)
                        bw, bh = max(xs) - bx, max(ys) - by
                        flat = []
                        for x, y in a.points:
                            flat.extend([round(x, 2), round(y, 2)])
                        entry["bbox"] = [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)]
                        entry["area"] = round(_polygon_area(a.points), 2)
                        entry["segmentation"] = [flat]
                        if a.shape_type == "obb" and len(a.points) == 4:
                            entry["obb_points"] = [[round(x, 2), round(y, 2)] for x, y in a.points]
                    else:
                        continue
                    ann_id_counter += 1
                    coco_anns.append(entry)

            for idx, (img_p, anns) in enumerate(split_items):
                fname = _safe_filename(img_p.stem, idx, _export_ext(img_p))
                add_coco_sample(None, img_p, anns, fname)
                tick(f"Xuất COCO {split_name}/{fname}")

                if split_name == "train" and aug_enabled and aug_cfg is not None:
                    img = imread_unicode(img_p)
                    if img is None:
                        continue
                    for k in range(aug_cfg.copies_per_image):
                        aug_img, aug_anns, _ = apply_augmentation(img, anns, aug_cfg, rng)
                        aug_fname = _safe_filename(f"{img_p.stem}_aug{k+1}", idx, _aug_ext(img_p))
                        add_coco_sample(aug_img, None, aug_anns, aug_fname)
                        aug_added += 1
                        tick(f"Augment COCO train/{aug_fname}")

            coco_doc = {
                "info": {"description": f"VisionTrainDL Studio V2 ({task.short_name})"},
                "images": coco_images,
                "annotations": coco_anns,
                "categories": categories,
            }
            (split_dir / "_annotations.coco.json").write_text(
                json.dumps(coco_doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        return ExportSummary(
            output_dir=out_dir,
            dataset_format="coco",
            task=task,
            train_count=len(train_items) + aug_added,
            val_count=len(val_items),
            test_count=len(test_items),
            augmented_train_added=aug_added,
            yaml_path=None,
            num_groups=num_groups,
            warnings=split_warnings,
        )

    raise ValueError(f"Định dạng xuất không hỗ trợ: {opts.dataset_format}")
