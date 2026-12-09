from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def get_app_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def ensure_local_yolo_config() -> Path:
    cfg_dir = get_app_dir() / ".yolo_config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))
    return cfg_dir


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Read image supporting Vietnamese / Unicode file paths on Windows."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        data = np.fromfile(str(p), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, flags)
        return img
    except Exception:
        return None


def imwrite_unicode(path: str | Path, img: np.ndarray, params: Optional[List[int]] = None) -> bool:
    """Write image supporting Vietnamese / Unicode file paths on Windows."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ext = p.suffix.lower() or ".png"
        ok, buf = cv2.imencode(ext, img, params or [])
        if not ok:
            return False
        buf.tofile(str(p))
        return True
    except Exception:
        return False


def read_image_size(path: str | Path) -> Optional[Tuple[int, int]]:
    """
    Return (width, height) by reading only the file header (no full decode).
    EXIF orientation is honored so the size matches what cv2.imread / Ultralytics see.
    """
    try:
        from PIL import Image

        with Image.open(str(path)) as im:
            w, h = im.size
            try:
                orientation = im.getexif().get(274, 1)  # 274 = EXIF Orientation tag
            except Exception:
                orientation = 1
        if orientation in (5, 6, 7, 8):
            w, h = h, w
        return int(w), int(h)
    except Exception:
        img = imread_unicode(path)
        if img is None:
            return None
        return int(img.shape[1]), int(img.shape[0])


def collect_images(folder: str | Path, recursive: bool = False) -> List[Path]:
    root = Path(folder)
    if not root.exists():
        return []
    files: List[Path] = []
    if recursive:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(p)
    else:
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(p)
    files.sort(key=lambda x: str(x).lower())
    return files


def resolve_cls_root(path: str | Path) -> Path:
    """
    Classification datasets are folders (train/ val/ test/<class>/). Accept a data.yaml as well:
    use its 'path' entry (relative to the yaml) or the folder that contains it.
    """
    p = Path(path).resolve()
    if p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml

            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            base = data.get("path")
            if base:
                bp = Path(str(base))
                bp = bp if bp.is_absolute() else (p.parent / bp)
                if bp.is_dir():
                    return bp.resolve()
        except Exception:
            pass
        return p.parent
    return p


def resolve_cls_eval_dir(root: str | Path) -> Path:
    """
    Pick the folder holding <class>/ sub-folders for Classification evaluation:
    <root>/test if present, else <root>/val when <root> is a train/val/test split root,
    else <root> itself (already a <class>/ folder). <root> may also be a data.yaml.
    """
    r = resolve_cls_root(root)
    if (r / "test").is_dir():
        return r / "test"
    if (r / "val").is_dir():
        non_split = [d for d in r.iterdir() if d.is_dir() and d.name not in ("train", "val", "valid", "test")]
        if not any(collect_images(d) for d in non_split):
            return r / "val"
    return r


def bgr_to_qpixmap(img_bgr: np.ndarray):
    from PySide6.QtGui import QImage, QPixmap

    if img_bgr is None or img_bgr.size == 0:
        return QPixmap()
    if img_bgr.ndim == 2:
        h, w = img_bgr.shape
        qimg = QImage(img_bgr.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        return QPixmap.fromImage(qimg)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)
