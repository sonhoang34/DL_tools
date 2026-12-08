from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .types import Annotation


@dataclass
class AugmentConfig:
    enabled: bool = False
    copies_per_image: int = 2  # Offline multiplier on Train split (extra augmented copies)
    # Geometric
    rotate_enabled: bool = True
    rotate_limit: float = 15.0  # degrees [-limit, +limit]
    translate_enabled: bool = True
    translate_x_pct: float = 10.0  # percent of width
    translate_y_pct: float = 10.0  # percent of height
    padding_mode: str = "black"  # "black", "white", "replicate"
    flip_h: bool = True
    flip_v: bool = False
    # Photometric & Noise
    noise_enabled: bool = True
    gaussian_noise_std: float = 12.0  # 0..50
    salt_pepper_prob: float = 0.0  # 0..0.05
    brightness_enabled: bool = True
    brightness_limit: float = 25.0  # delta [-limit, +limit]
    contrast_enabled: bool = True
    contrast_limit: float = 0.20  # factor [1-limit, 1+limit]
    blur_enabled: bool = False
    blur_kernel: int = 3  # odd int 3, 5, 7

    def to_dict(self) -> Dict:
        return self.__dict__.copy()


def _border_params(padding_mode: str) -> Tuple[int, Tuple[int, int, int]]:
    if padding_mode == "white":
        return cv2.BORDER_CONSTANT, (255, 255, 255)
    if padding_mode == "replicate":
        return cv2.BORDER_REPLICATE, (0, 0, 0)
    return cv2.BORDER_CONSTANT, (0, 0, 0)


def _transform_points(points: List[Tuple[float, float]], M: np.ndarray) -> List[Tuple[float, float]]:
    if not points:
        return []
    arr = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    transformed = cv2.transform(arr, M).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in transformed]


def _poly_area(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    arr = np.array(pts, dtype=np.float32)
    return float(abs(cv2.contourArea(arr)))


def _clip_point(x: float, y: float, w: int, h: int) -> Tuple[float, float]:
    return (max(0.0, min(float(w - 1), x)), max(0.0, min(float(h - 1), y)))


def _transform_annotations(
    anns: List[Annotation],
    M: np.ndarray,
    w: int,
    h: int,
    flip_h: bool,
    flip_v: bool,
) -> List[Annotation]:
    out: List[Annotation] = []
    for ann in anns:
        if ann.shape_type == "image":
            out.append(ann.clone())
            continue

        if ann.shape_type == "bbox" and len(ann.points) >= 2:
            (x1, y1), (x2, y2) = ann.points[0], ann.points[1]
            orig_area = max(1.0, abs(x2 - x1) * abs(y2 - y1))
            corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            pts = _transform_points(corners, M)
            if flip_h:
                pts = [(w - 1 - x, y) for x, y in pts]
            if flip_v:
                pts = [(x, h - 1 - y) for x, y in pts]
            xs = [max(0.0, min(float(w - 1), p[0])) for p in pts]
            ys = [max(0.0, min(float(h - 1), p[1])) for p in pts]
            nx1, nx2 = min(xs), max(xs)
            ny1, ny2 = min(ys), max(ys)
            new_area = max(0.0, (nx2 - nx1) * (ny2 - ny1))
            if (nx2 - nx1) >= 2.0 and (ny2 - ny1) >= 2.0 and new_area >= 0.12 * orig_area:
                out.append(Annotation(ann.class_id, "bbox", [(nx1, ny1), (nx2, ny2)], ann.confidence, dict(ann.extra)))

        elif ann.shape_type == "obb" and len(ann.points) == 4:
            pts = _transform_points(ann.points, M)
            if flip_h:
                pts = [(w - 1 - x, y) for x, y in pts]
            if flip_v:
                pts = [(x, h - 1 - y) for x, y in pts]
            # Keep if center stays inside frame and clipped polygon has area
            cx = sum(p[0] for p in pts) / 4.0
            cy = sum(p[1] for p in pts) / 4.0
            if 0.0 <= cx < w and 0.0 <= cy < h:
                clipped = [_clip_point(x, y, w, h) for x, y in pts]
                if _poly_area(clipped) >= 9.0:
                    out.append(Annotation(ann.class_id, "obb", clipped, ann.confidence, dict(ann.extra)))

        elif ann.shape_type == "polygon" and len(ann.points) >= 3:
            orig_area = max(1.0, _poly_area(ann.points))
            pts = _transform_points(ann.points, M)
            if flip_h:
                pts = [(w - 1 - x, y) for x, y in pts]
            if flip_v:
                pts = [(x, h - 1 - y) for x, y in pts]
            clipped = [_clip_point(x, y, w, h) for x, y in pts]
            if _poly_area(clipped) >= max(9.0, 0.12 * orig_area):
                out.append(Annotation(ann.class_id, "polygon", clipped, ann.confidence, dict(ann.extra)))

    return out


def apply_augmentation(
    img_bgr: np.ndarray,
    anns: List[Annotation],
    cfg: AugmentConfig,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[Annotation], Dict[str, str]]:
    """
    Apply configured geometric & photometric augmentations to an image and its annotations.
    Returns (aug_img_bgr, aug_anns, applied_summary_dict).
    """
    if rng is None:
        rng = np.random.default_rng()

    h, w = img_bgr.shape[:2]
    out_img = img_bgr.copy()
    summary: Dict[str, str] = {}

    # 1. Combined Affine (Rotation + Translation) with selectable padding
    angle = 0.0
    tx = 0.0
    ty = 0.0
    if cfg.rotate_enabled and cfg.rotate_limit > 0:
        angle = float(rng.uniform(-cfg.rotate_limit, cfg.rotate_limit))
        summary["rotate"] = f"{angle:+.1f}°"
    if cfg.translate_enabled and (cfg.translate_x_pct > 0 or cfg.translate_y_pct > 0):
        tx = float(rng.uniform(-cfg.translate_x_pct, cfg.translate_x_pct) / 100.0 * w)
        ty = float(rng.uniform(-cfg.translate_y_pct, cfg.translate_y_pct) / 100.0 * h)
        summary["shift"] = f"dx={tx:+.0f}px, dy={ty:+.0f}px ({cfg.padding_mode})"

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty

    if abs(angle) > 1e-3 or abs(tx) > 1e-3 or abs(ty) > 1e-3:
        bmode, bval = _border_params(cfg.padding_mode)
        out_img = cv2.warpAffine(
            out_img,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=bmode,
            borderValue=bval,
        )

    # 2. Flips
    do_flip_h = bool(cfg.flip_h and rng.random() < 0.5)
    do_flip_v = bool(cfg.flip_v and rng.random() < 0.5)
    if do_flip_h:
        out_img = cv2.flip(out_img, 1)
        summary["flip_h"] = "Yes"
    if do_flip_v:
        out_img = cv2.flip(out_img, 0)
        summary["flip_v"] = "Yes"

    # Transform annotations cleanly
    aug_anns = _transform_annotations(anns, M, w, h, do_flip_h, do_flip_v)

    # 3. Brightness & Contrast
    alpha = 1.0
    beta = 0.0
    if cfg.contrast_enabled and cfg.contrast_limit > 0:
        alpha = float(rng.uniform(max(0.2, 1.0 - cfg.contrast_limit), 1.0 + cfg.contrast_limit))
        summary["contrast"] = f"x{alpha:.2f}"
    if cfg.brightness_enabled and cfg.brightness_limit > 0:
        beta = float(rng.uniform(-cfg.brightness_limit, cfg.brightness_limit))
        summary["brightness"] = f"{beta:+.1f}"
    if abs(alpha - 1.0) > 1e-3 or abs(beta) > 1e-3:
        out_img = cv2.convertScaleAbs(out_img, alpha=alpha, beta=beta)

    # 4. Blur
    if cfg.blur_enabled and cfg.blur_kernel >= 3:
        k = int(cfg.blur_kernel)
        if k % 2 == 0:
            k += 1
        out_img = cv2.GaussianBlur(out_img, (k, k), 0)
        summary["blur"] = f"{k}x{k}"

    # 5. Noise (Gaussian + Salt & Pepper)
    if cfg.noise_enabled:
        if cfg.gaussian_noise_std > 0:
            noise = rng.normal(0.0, cfg.gaussian_noise_std, out_img.shape).astype(np.float32)
            out_img = np.clip(out_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            summary["gaussian_noise"] = f"σ={cfg.gaussian_noise_std:.1f}"
        if cfg.salt_pepper_prob > 0:
            prob = min(0.15, float(cfg.salt_pepper_prob))
            rand_map = rng.random((h, w))
            out_img[rand_map < prob / 2.0] = 255
            out_img[(rand_map >= prob / 2.0) & (rand_map < prob)] = 0
            summary["salt_pepper"] = f"p={prob:.3f}"

    return out_img, aug_anns, summary
