from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from .io_utils import imread_unicode, imwrite_unicode


@dataclass
class PreprocessConfig:
    # 1) Crop ROI (%)
    crop_enabled: bool = False
    crop_top_pct: float = 0.0
    crop_bottom_pct: float = 0.0
    crop_left_pct: float = 0.0
    crop_right_pct: float = 0.0

    # 2) Orientation
    rotate_deg: int = 0  # 0, 90, 180, 270
    flip_h: bool = False
    flip_v: bool = False

    # 3) Resize
    resize_enabled: bool = True
    resize_w: int = 640
    resize_h: int = 640
    resize_mode: str = "letterbox_black"  # letterbox_black, letterbox_white, stretch, keep_aspect_max

    # 4) Color & Illumination
    grayscale: bool = False
    auto_wb: bool = False
    clahe_enabled: bool = False
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    gamma_enabled: bool = False
    gamma_val: float = 1.0  # 0.2 .. 3.0
    bc_enabled: bool = False
    brightness: float = 0.0  # -100 .. +100
    contrast: float = 1.0  # 0.3 .. 2.5

    # 5) Denoise & Sharpen
    denoise_mode: str = "none"  # none, gaussian, median, bilateral
    denoise_ksize: int = 3
    sharpen_enabled: bool = False
    sharpen_strength: float = 1.0  # 0.2 .. 3.0

    # 6) Threshold / Edge / Morphology
    vision_op: str = "none"  # none, otsu, adaptive, canny, morph_open, morph_close
    canny_low: int = 50
    canny_high: int = 150
    morph_ksize: int = 3

    # Output save format
    output_ext: str = ".png"  # .png, .jpg, .bmp
    jpg_quality: int = 95


# ---------------------------------------------------------------------------
# Preprocessing provenance: a marker file records how a folder of images was produced, and is
# carried to the exported dataset and the trained model so inference can repeat the same steps.
# ---------------------------------------------------------------------------

PREPROCESS_MARKER = "_vtdl_preprocess.json"
MODEL_SIDECAR_SUFFIX = ".preprocess.json"
_NON_PIXEL_FIELDS = ("output_ext", "jpg_quality")


def preprocess_cfg_to_dict(cfg: PreprocessConfig) -> Dict:
    return asdict(cfg)


def preprocess_cfg_from_dict(d: Dict) -> PreprocessConfig:
    known = PreprocessConfig.__dataclass_fields__
    return PreprocessConfig(**{k: v for k, v in d.items() if k in known})


def same_pixel_pipeline(a: PreprocessConfig, b: PreprocessConfig) -> bool:
    da, db = asdict(a), asdict(b)
    for k in _NON_PIXEL_FIELDS:
        da.pop(k, None)
        db.pop(k, None)
    return da == db


def write_preprocess_marker(folder: Path, cfg: PreprocessConfig) -> Path:
    p = Path(folder) / PREPROCESS_MARKER
    p.write_text(json.dumps(preprocess_cfg_to_dict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def read_preprocess_file(path: Path) -> Optional[PreprocessConfig]:
    try:
        return preprocess_cfg_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    except Exception:
        return None


def find_preprocess_marker(start: Path, max_up: int = 3) -> Optional[Path]:
    """Look for the marker in `start` (a folder, or a file's folder) and up to `max_up` parents."""
    cur = Path(start).resolve()
    if cur.is_file():
        cur = cur.parent
    for _ in range(max_up + 1):
        cand = cur / PREPROCESS_MARKER
        if cand.is_file():
            return cand
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def model_sidecar_path(model_path: str | Path) -> Path:
    p = Path(model_path)
    return p.with_name(p.name + MODEL_SIDECAR_SUFFIX)


def describe_preprocess(cfg: PreprocessConfig) -> List[str]:
    """Human-readable list of active steps (runs the real pipeline on a tiny image)."""
    _, _, steps = apply_preprocess(np.full((64, 64, 3), 128, np.uint8), cfg)
    return steps


def preprocess_geometry(h: int, w: int, cfg: PreprocessConfig) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    3x3 matrix mapping raw image coordinates -> processed image coordinates for the geometric
    part of apply_preprocess (crop, rotate, flip, resize/letterbox), plus the output (w, h).
    Mirrors apply_preprocess exactly so labels/predictions can be moved between both spaces.
    """
    M = np.eye(3, dtype=np.float64)
    cw, ch = w, h

    def then(A: np.ndarray) -> None:
        nonlocal M
        M = A @ M

    if cfg.crop_enabled:
        y1 = int(round(h * max(0.0, min(45.0, cfg.crop_top_pct)) / 100.0))
        y2 = h - int(round(h * max(0.0, min(45.0, cfg.crop_bottom_pct)) / 100.0))
        x1 = int(round(w * max(0.0, min(45.0, cfg.crop_left_pct)) / 100.0))
        x2 = w - int(round(w * max(0.0, min(45.0, cfg.crop_right_pct)) / 100.0))
        if y2 > y1 + 4 and x2 > x1 + 4:
            then(np.array([[1, 0, -x1], [0, 1, -y1], [0, 0, 1]], dtype=np.float64))
            cw, ch = x2 - x1, y2 - y1

    if cfg.rotate_deg == 90:
        then(np.array([[0, -1, ch], [1, 0, 0], [0, 0, 1]], dtype=np.float64))
        cw, ch = ch, cw
    elif cfg.rotate_deg == 180:
        then(np.array([[-1, 0, cw], [0, -1, ch], [0, 0, 1]], dtype=np.float64))
    elif cfg.rotate_deg == 270:
        then(np.array([[0, 1, 0], [-1, 0, cw], [0, 0, 1]], dtype=np.float64))
        cw, ch = ch, cw

    if cfg.flip_h:
        then(np.array([[-1, 0, cw], [0, 1, 0], [0, 0, 1]], dtype=np.float64))
    if cfg.flip_v:
        then(np.array([[1, 0, 0], [0, -1, ch], [0, 0, 1]], dtype=np.float64))

    if cfg.resize_enabled and int(cfg.resize_w) > 0 and int(cfg.resize_h) > 0:
        w_dst, h_dst = int(cfg.resize_w), int(cfg.resize_h)
        if cfg.resize_mode == "stretch":
            then(np.diag([w_dst / cw, h_dst / ch, 1.0]))
            cw, ch = w_dst, h_dst
        else:
            scale = min(w_dst / max(1, cw), h_dst / max(1, ch))
            nw = max(1, int(round(cw * scale)))
            nh = max(1, int(round(ch * scale)))
            then(np.diag([nw / cw, nh / ch, 1.0]))
            if cfg.resize_mode == "keep_aspect_max":
                cw, ch = nw, nh
            else:
                left, top = (w_dst - nw) // 2, (h_dst - nh) // 2
                then(np.array([[1, 0, left], [0, 1, top], [0, 0, 1]], dtype=np.float64))
                cw, ch = w_dst, h_dst
    return M, (cw, ch)


def transform_points(points: List[Tuple[float, float]], M: np.ndarray) -> List[Tuple[float, float]]:
    if not points:
        return []
    arr = np.hstack([np.asarray(points, dtype=np.float64), np.ones((len(points), 1))])
    out = arr @ M.T
    return [(float(x), float(y)) for x, y in out[:, :2]]


def _resize_image(img: np.ndarray, w_dst: int, h_dst: int, mode: str) -> np.ndarray:
    h, w = img.shape[:2]
    if w_dst <= 0 or h_dst <= 0:
        return img
    if mode == "stretch":
        return cv2.resize(img, (w_dst, h_dst), interpolation=cv2.INTER_AREA if (w_dst < w or h_dst < h) else cv2.INTER_LINEAR)

    scale = min(w_dst / max(1, w), h_dst / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    if mode == "keep_aspect_max":
        return resized

    pad_color = (255, 255, 255) if mode == "letterbox_white" else (0, 0, 0)
    top = (h_dst - nh) // 2
    bottom = h_dst - nh - top
    left = (w_dst - nw) // 2
    right = w_dst - nw - left
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)


def _auto_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    """Fast Gray-World white balance."""
    f = img_bgr.astype(np.float32)
    avg_b, avg_g, avg_r = np.mean(f[:, :, 0]), np.mean(f[:, :, 1]), np.mean(f[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    if avg_b > 1e-3:
        f[:, :, 0] *= avg_gray / avg_b
    if avg_g > 1e-3:
        f[:, :, 1] *= avg_gray / avg_g
    if avg_r > 1e-3:
        f[:, :, 2] *= avg_gray / avg_r
    return np.clip(f, 0, 255).astype(np.uint8)


def apply_preprocess(img_bgr: np.ndarray, cfg: PreprocessConfig) -> Tuple[np.ndarray, float, List[str]]:
    """
    Apply full fast classical preprocessing pipeline to a single BGR image.
    Returns (processed_bgr, elapsed_ms, steps_applied).
    """
    t0 = time.perf_counter()
    out = img_bgr.copy()
    steps: List[str] = []

    # 1. Crop ROI (%)
    if cfg.crop_enabled:
        h, w = out.shape[:2]
        y1 = int(round(h * max(0.0, min(45.0, cfg.crop_top_pct)) / 100.0))
        y2 = h - int(round(h * max(0.0, min(45.0, cfg.crop_bottom_pct)) / 100.0))
        x1 = int(round(w * max(0.0, min(45.0, cfg.crop_left_pct)) / 100.0))
        x2 = w - int(round(w * max(0.0, min(45.0, cfg.crop_right_pct)) / 100.0))
        if y2 > y1 + 4 and x2 > x1 + 4:
            out = out[y1:y2, x1:x2]
            steps.append(f"Crop({x2-x1}x{y2-y1})")

    # 2. Rotate & Flip
    if cfg.rotate_deg == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
        steps.append("Rot90°")
    elif cfg.rotate_deg == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
        steps.append("Rot180°")
    elif cfg.rotate_deg == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
        steps.append("Rot270°")

    if cfg.flip_h:
        out = cv2.flip(out, 1)
        steps.append("FlipH")
    if cfg.flip_v:
        out = cv2.flip(out, 0)
        steps.append("FlipV")

    # 3. Resize
    if cfg.resize_enabled:
        out = _resize_image(out, int(cfg.resize_w), int(cfg.resize_h), cfg.resize_mode)
        steps.append(f"Resize({out.shape[1]}x{out.shape[0]})")

    # 4. Auto White Balance (before grayscale)
    if cfg.auto_wb and out.ndim == 3:
        out = _auto_white_balance(out)
        steps.append("AutoWB")

    # 5. Grayscale (kept as 3-channel BGR for full compatibility with YOLO/Canvas)
    if cfg.grayscale:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        steps.append("Gray")

    # 6. CLAHE (local contrast enhancement)
    if cfg.clahe_enabled:
        grid = max(2, int(cfg.clahe_grid))
        clahe = cv2.createCLAHE(clipLimit=max(0.5, float(cfg.clahe_clip)), tileGridSize=(grid, grid))
        if cfg.grayscale:
            g = clahe.apply(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))
            out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        else:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = clahe.apply(l_ch)
            out = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        steps.append(f"CLAHE({cfg.clahe_clip:.1f})")

    # 7. Gamma correction
    if cfg.gamma_enabled and abs(cfg.gamma_val - 1.0) > 1e-3:
        inv_g = 1.0 / max(0.1, float(cfg.gamma_val))
        lut = np.array([((i / 255.0) ** inv_g) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)
        steps.append(f"Gamma({cfg.gamma_val:.2f})")

    # 8. Brightness / Contrast
    if cfg.bc_enabled and (abs(cfg.brightness) > 1e-3 or abs(cfg.contrast - 1.0) > 1e-3):
        out = cv2.convertScaleAbs(out, alpha=float(cfg.contrast), beta=float(cfg.brightness))
        steps.append(f"B/C({cfg.brightness:+.0f},x{cfg.contrast:.2f})")

    # 9. Denoise
    k = max(3, int(cfg.denoise_ksize))
    if k % 2 == 0:
        k += 1
    if cfg.denoise_mode == "gaussian":
        out = cv2.GaussianBlur(out, (k, k), 0)
        steps.append(f"Gaussian({k})")
    elif cfg.denoise_mode == "median":
        out = cv2.medianBlur(out, k)
        steps.append(f"Median({k})")
    elif cfg.denoise_mode == "bilateral":
        out = cv2.bilateralFilter(out, d=k, sigmaColor=50, sigmaSpace=50)
        steps.append(f"Bilateral({k})")

    # 10. Sharpen (Unsharp Mask)
    if cfg.sharpen_enabled and cfg.sharpen_strength > 0:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.5)
        s = float(cfg.sharpen_strength)
        out = cv2.addWeighted(out, 1.0 + s, blurred, -s, 0)
        steps.append(f"Sharpen({s:.1f})")

    # 11. Classical Threshold / Edge / Morphology
    if cfg.vision_op != "none":
        mk = max(3, int(cfg.morph_ksize))
        if mk % 2 == 0:
            mk += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))

        if cfg.vision_op == "otsu":
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            out = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
            steps.append("Otsu")
        elif cfg.vision_op == "adaptive":
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3)
            out = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
            steps.append("AdaptiveThresh")
        elif cfg.vision_op == "canny":
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(g, int(cfg.canny_low), int(cfg.canny_high))
            out = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            steps.append(f"Canny({cfg.canny_low},{cfg.canny_high})")
        elif cfg.vision_op == "morph_open":
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
            steps.append(f"MorphOpen({mk})")
        elif cfg.vision_op == "morph_close":
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
            steps.append(f"MorphClose({mk})")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, elapsed_ms, steps


class PreprocessBatchWorker(QThread):
    """Applies PreprocessConfig to an entire image list and saves to output directory."""

    progress_signal = Signal(int, int, str)
    finished_signal = Signal(bool, str, str, int)  # ok, msg, output_dir, saved_count

    def __init__(
        self,
        image_paths: List[Path],
        src_root: Path,
        out_dir: Path,
        cfg: PreprocessConfig,
        preserve_subdirs: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_paths = list(image_paths)
        self.src_root = Path(src_root).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.cfg = cfg
        self.preserve_subdirs = preserve_subdirs
        self._stop = False

    def request_stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            total = len(self.image_paths)
            saved = 0
            ext = self.cfg.output_ext.lower()
            params = [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpg_quality)] if ext in (".jpg", ".jpeg") else []
            t_start = time.perf_counter()
            used_names: set = set()
            renamed = 0

            for idx, p in enumerate(self.image_paths):
                if self._stop:
                    break
                img = imread_unicode(p)
                if img is None:
                    continue
                processed, _, _ = apply_preprocess(img, self.cfg)
                if self.preserve_subdirs:
                    try:
                        rel = p.resolve().relative_to(self.src_root)
                        dst = (self.out_dir / rel).with_suffix(ext)
                    except ValueError:
                        dst = self.out_dir / f"{p.stem}{ext}"
                else:
                    dst = self.out_dir / f"{p.stem}{ext}"
                # Flattening sub-folders (or a.jpg + a.png) can map two inputs to one file name:
                # never let a later image silently overwrite an earlier one from this run
                if str(dst).lower() in used_names:
                    base = f"{p.stem}__{p.parent.name}" if p.parent.name else p.stem
                    cand = dst.with_name(f"{base}{ext}")
                    k = 2
                    while str(cand).lower() in used_names:
                        cand = dst.with_name(f"{base}_{k}{ext}")
                        k += 1
                    dst = cand
                    renamed += 1
                used_names.add(str(dst).lower())

                if imwrite_unicode(dst, processed, params):
                    saved += 1
                self.progress_signal.emit(idx + 1, total, f"Đang xử lý ({idx+1}/{total}): {p.name}")

            elapsed = time.perf_counter() - t_start
            write_preprocess_marker(self.out_dir, self.cfg)
            msg = f"Đã tiền xử lý & lưu {saved}/{total} ảnh trong {elapsed:.2f}s tại:\n{self.out_dir}"
            if renamed:
                msg += f"\n({renamed} ảnh trùng tên được đổi tên thêm hậu tố thư mục để không ghi đè nhau)"
            self.finished_signal.emit(True, msg, str(self.out_dir), saved)
        except Exception as ex:
            logging.getLogger("vtdl").exception("Preprocess batch failed")
            self.finished_signal.emit(False, f"Lỗi tiền xử lý hàng loạt: {ex}", str(self.out_dir), 0)
