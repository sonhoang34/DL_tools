"""
Keeps training-time preprocessing and inference-time inputs consistent.

Flow:  Tab 1 batch preprocess  -> writes _vtdl_preprocess.json next to the output images
       Export dataset           -> copies the marker into the dataset root
       Train / learn OK samples -> copies it next to the model as <model>.preprocess.json
       Eval / Auto-Label        -> if the model has a sidecar and the input images are NOT
                                   already preprocessed the same way, the same pipeline is applied
                                   on the fly (labels / predictions mapped between raw and
                                   processed coordinates).
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

from .io_utils import collect_images, imread_unicode, imwrite_unicode, resolve_cls_eval_dir, resolve_cls_root
from .preprocess_engine import (
    PreprocessConfig,
    apply_preprocess,
    describe_preprocess,
    find_preprocess_marker,
    model_sidecar_path,
    preprocess_geometry,
    read_preprocess_file,
    same_pixel_pipeline,
    transform_points,
)
from .types import Annotation, TaskType

ProgressCb = Optional[Callable[[int, int, str], None]]


# --------------------------------------------------------------------------- model <-> dataset
def dataset_root_for(dataset_path: str | Path) -> Path:
    p = Path(dataset_path).resolve()
    if p.is_file():
        return resolve_cls_root(p) if p.suffix.lower() in (".yaml", ".yml") else p.parent
    return p


def attach_preprocess_to_model(source_path: str | Path, model_path: str | Path) -> Optional[str]:
    """Copy the dataset's preprocessing marker next to a freshly trained model. Returns a log line."""
    if not model_path or not Path(model_path).is_file():
        return None
    marker = find_preprocess_marker(dataset_root_for(source_path), max_up=1)
    sidecar = model_sidecar_path(model_path)
    if marker is None:
        if sidecar.is_file():
            sidecar.unlink()  # stale sidecar from an earlier run with the same file name
        return None
    shutil.copy2(marker, sidecar)
    cfg = read_preprocess_file(sidecar)
    steps = ", ".join(describe_preprocess(cfg)) if cfg else "?"
    return f"Model ghi nhớ tiền xử lý của dataset ({steps}) → {sidecar.name}"


def model_preprocess(model_path: str | Path) -> Optional[PreprocessConfig]:
    sc = model_sidecar_path(model_path)
    return read_preprocess_file(sc) if sc.is_file() else None


def already_preprocessed(location: str | Path, cfg: PreprocessConfig, max_up: int = 4) -> bool:
    marker = find_preprocess_marker(Path(location), max_up=max_up)
    if marker is None:
        return False
    other = read_preprocess_file(marker)
    return other is not None and same_pixel_pipeline(other, cfg)


# --------------------------------------------------------------------------- image helpers
def _processed_name(src: Path, cfg: PreprocessConfig, used: set) -> str:
    ext = cfg.output_ext if cfg.output_ext.startswith(".") else f".{cfg.output_ext}"
    name = f"{src.stem}{ext}"
    if name.lower() in used:
        name = f"{src.stem}_{src.suffix.lstrip('.')}{ext}"
    used.add(name.lower())
    return name


def _write_processed(src: Path, dst: Path, cfg: PreprocessConfig) -> Optional[Tuple[int, int]]:
    """Write the processed image; returns the RAW (w, h) or None if unreadable."""
    img = imread_unicode(src)
    if img is None:
        return None
    out, _, _ = apply_preprocess(img, cfg)
    ext = dst.suffix.lower()
    import cv2

    params = [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpg_quality)] if ext in (".jpg", ".jpeg") else []
    imwrite_unicode(dst, out, params)
    return img.shape[1], img.shape[0]


def preprocess_tree(src_dir: Path, dst_dir: Path, cfg: PreprocessConfig, progress_cb: ProgressCb = None) -> Dict[str, str]:
    """Process every image under src_dir into dst_dir keeping sub-folders. Returns {dst: src}."""
    imgs = collect_images(src_dir, recursive=True)
    mapping: Dict[str, str] = {}
    used_by_dir: Dict[Path, set] = {}
    for i, src in enumerate(imgs):
        rel_parent = src.parent.relative_to(src_dir)
        out_parent = dst_dir / rel_parent
        name = _processed_name(src, cfg, used_by_dir.setdefault(out_parent, set()))
        dst = out_parent / name
        if _write_processed(src, dst, cfg) is not None:
            mapping[str(dst.resolve())] = str(src.resolve())
        if progress_cb:
            progress_cb(i + 1, len(imgs), f"Áp dụng tiền xử lý của model: {src.name}")
    return mapping


# --------------------------------------------------------------------------- YOLO label transform
def _transform_yolo_line(line: str, M: np.ndarray, raw_wh: Tuple[int, int], new_wh: Tuple[int, int], task: TaskType) -> Optional[str]:
    toks = line.split()
    if len(toks) < 5:
        return None
    try:
        cid = int(float(toks[0]))
        vals = [float(v) for v in toks[1:]]
    except ValueError:
        return None
    rw, rh = raw_wh
    nw, nh = new_wh
    if len(vals) == 4 and task != TaskType.OBB:
        cx, cy, bw, bh = vals
        x1, y1, x2, y2 = (cx - bw / 2) * rw, (cy - bh / 2) * rh, (cx + bw / 2) * rw, (cy + bh / 2) * rh
        pts = transform_points([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], M)
        xs = [min(max(p[0], 0.0), nw) for p in pts]
        ys = [min(max(p[1], 0.0), nh) for p in pts]
        bw2, bh2 = (max(xs) - min(xs)) / nw, (max(ys) - min(ys)) / nh
        if bw2 <= 0 or bh2 <= 0:
            return None
        return f"{cid} {(min(xs) + max(xs)) / 2 / nw:.6f} {(min(ys) + max(ys)) / 2 / nh:.6f} {bw2:.6f} {bh2:.6f}"
    if len(vals) >= 6 and len(vals) % 2 == 0:
        raw_pts = [(vals[i] * rw, vals[i + 1] * rh) for i in range(0, len(vals), 2)]
        pts = transform_points(raw_pts, M)
        coords = []
        for x, y in pts:
            coords.append(f"{min(max(x / nw, 0.0), 1.0):.6f}")
            coords.append(f"{min(max(y / nh, 0.0), 1.0):.6f}")
        return f"{cid} " + " ".join(coords)
    return None


def _label_for(img_p: Path) -> Path:
    parts = list(img_p.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            return Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
    return img_p.with_suffix(".txt")


def _prepare_spatial(task: TaskType, test_path: Path, cfg: PreprocessConfig, tmp: Path, progress_cb: ProgressCb) -> Tuple[str, Dict[str, str]]:
    from .backends.yolo_backend import _resolve_split_dir

    yaml_path = test_path if test_path.is_file() else next(
        (c for c in (test_path / "data.yaml", test_path / "dataset.yaml") if c.is_file()), None
    )
    if yaml_path is None:
        raise FileNotFoundError(f"Cần data.yaml để đánh giá: {test_path}")
    ydata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    test_dir = _resolve_split_dir(yaml_path, ydata, "test")
    split_key = "test" if test_dir is not None and test_dir.exists() else "val"
    src_dir = _resolve_split_dir(yaml_path, ydata, split_key)
    if src_dir is None or not src_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy tập '{split_key}' trong {yaml_path}")

    img_out = tmp / "images" / "test"
    lbl_out = tmp / "labels" / "test"
    mapping: Dict[str, str] = {}
    inverse: Dict[str, np.ndarray] = {}
    imgs = collect_images(src_dir, recursive=True)
    used: set = set()
    for i, src in enumerate(imgs):
        dst = img_out / _processed_name(src, cfg, used)
        raw_wh = _write_processed(src, dst, cfg)
        if raw_wh is None:
            continue
        M, new_wh = preprocess_geometry(raw_wh[1], raw_wh[0], cfg)
        inverse[str(src.resolve())] = np.linalg.inv(M)
        lbl_src = _label_for(src)
        lines: List[str] = []
        if lbl_src.is_file():
            for ln in lbl_src.read_text(encoding="utf-8").splitlines():
                out = _transform_yolo_line(ln, M, raw_wh, new_wh, task)
                if out:
                    lines.append(out)
        lbl_out.mkdir(parents=True, exist_ok=True)
        (lbl_out / dst.with_suffix(".txt").name).write_text("\n".join(lines), encoding="utf-8")
        mapping[str(dst.resolve())] = str(src.resolve())
        if progress_cb:
            progress_cb(i + 1, len(imgs), f"Áp dụng tiền xử lý của model: {src.name}")

    new_yaml = {
        "path": str(tmp),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "names": ydata.get("names", {}),
        "task": ydata.get("task", task.yolo_task_str),
    }
    y_out = tmp / "data.yaml"
    y_out.write_text(yaml.safe_dump(new_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return str(y_out), mapping, inverse


# --------------------------------------------------------------------------- public entry points
class PreparedInput:
    """Temp workspace holding preprocessed copies; call cleanup() when done."""

    def __init__(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="vtdl_pp_"))
        self.path_map: Dict[str, str] = {}  # processed path -> original path
        self.inverse: Dict[str, np.ndarray] = {}  # original path -> processed->raw 3x3 matrix

    def to_raw_points(self, original: str, points: List[List[float]]) -> List[List[float]]:
        Minv = self.inverse.get(original)
        if Minv is None or not points:
            return points
        return [[round(x, 1), round(y, 1)] for x, y in transform_points([tuple(p) for p in points], Minv)]

    def original(self, processed: str) -> str:
        return self.path_map.get(str(Path(processed).resolve()), processed)

    def cleanup(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


def prepare_eval_input(
    task: TaskType, model_path: str, test_path: str, progress_cb: ProgressCb = None
) -> Tuple[str, Optional[PreparedInput], Optional[str]]:
    """
    Returns (path_to_evaluate, prepared_or_None, note_or_None). When the model was trained on
    preprocessed data and the test set is raw, a preprocessed temp copy (labels included) is built.
    """
    cfg = model_preprocess(model_path)
    if cfg is None:
        return test_path, None, None
    tp = Path(test_path).resolve()
    probe = tp.parent if tp.is_file() else tp
    if already_preprocessed(probe, cfg):
        return test_path, None, None

    prep = PreparedInput()
    try:
        if task in (TaskType.CLASSIFICATION, TaskType.ANOMALY):
            src = resolve_cls_eval_dir(tp) if task == TaskType.CLASSIFICATION else dataset_root_for(tp)
            prep.path_map = preprocess_tree(src, prep.tmp / "data", cfg, progress_cb)
            new_path = str(prep.tmp / "data")
        else:
            new_path, prep.path_map, prep.inverse = _prepare_spatial(task, tp, cfg, prep.tmp, progress_cb)
    except Exception:
        prep.cleanup()
        raise
    note = "Đã tự áp dụng tiền xử lý của model lên tập Test: " + ", ".join(describe_preprocess(cfg))
    return new_path, prep, note


def prepare_autolabel_input(
    model_path: str, image_paths: List[Path], progress_cb: ProgressCb = None
) -> Tuple[List[Path], Optional[PreparedInput], Dict[str, np.ndarray], Optional[str]]:
    """
    Returns (paths_to_predict, prepared_or_None, {original_path: inverse_matrix}, note).
    Images whose folder is already preprocessed the same way are passed through untouched.
    """
    cfg = model_preprocess(model_path)
    if cfg is None:
        return list(image_paths), None, {}, None
    dir_cache: Dict[Path, bool] = {}
    out_paths: List[Path] = []
    inv: Dict[str, np.ndarray] = {}
    prep: Optional[PreparedInput] = None
    used: set = set()
    for i, src in enumerate(image_paths):
        d = Path(src).resolve().parent
        if d not in dir_cache:
            dir_cache[d] = already_preprocessed(d, cfg)
        if dir_cache[d]:
            out_paths.append(Path(src))
            continue
        if prep is None:
            prep = PreparedInput()
        dst = prep.tmp / _processed_name(Path(src), cfg, used)
        raw_wh = _write_processed(Path(src), dst, cfg)
        if raw_wh is None:
            continue
        M, _ = preprocess_geometry(raw_wh[1], raw_wh[0], cfg)
        orig = str(Path(src).resolve())
        prep.path_map[str(dst.resolve())] = orig
        inv[orig] = np.linalg.inv(M)
        out_paths.append(dst)
        if progress_cb:
            progress_cb(i + 1, len(image_paths), f"Áp dụng tiền xử lý của model: {Path(src).name}")
    note = None
    if prep is not None:
        note = "Đã tự áp dụng tiền xử lý của model trước khi dự đoán: " + ", ".join(describe_preprocess(cfg))
    return out_paths, prep, inv, note


def map_annotations_to_raw(anns: List[Annotation], Minv: np.ndarray, raw_wh: Optional[Tuple[int, int]] = None) -> List[Annotation]:
    """Move predictions from processed-image coordinates back onto the original image."""
    out: List[Annotation] = []
    for a in anns:
        if a.shape_type == "image" or not a.points:
            out.append(a)
            continue
        if a.shape_type == "bbox" and len(a.points) >= 2:
            (x1, y1), (x2, y2) = a.points[0], a.points[1]
            pts = transform_points([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], Minv)
        else:
            pts = transform_points(a.points, Minv)
        if raw_wh is not None:
            w, h = raw_wh
            pts = [(min(max(x, 0.0), float(w)), min(max(y, 0.0), float(h))) for x, y in pts]
        if a.shape_type == "bbox":
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            if max(xs) - min(xs) < 1 or max(ys) - min(ys) < 1:
                continue  # prediction fell entirely in letterbox padding
            pts = [(min(xs), min(ys)), (max(xs), max(ys))]
        out.append(Annotation(a.class_id, a.shape_type, pts, a.confidence, dict(a.extra)))
    return out
