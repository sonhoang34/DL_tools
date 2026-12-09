from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models
from PySide6.QtCore import QThread, Signal

from .io_utils import collect_images, get_app_dir, imread_unicode


class ResNetFeatureExtractor(nn.Module):
    """Multi-scale ResNet18 feature extractor (layer2 + layer3) for Anomaly Detection."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        weights_local = get_app_dir() / "models" / "resnet18-f37072fd.pth"
        if weights_local.is_file():
            backbone = tv_models.resnet18(weights=None)
            state = torch.load(str(weights_local), map_location="cpu", weights_only=True)
            backbone.load_state_dict(state)
        else:
            try:
                backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
            except Exception:
                backbone = tv_models.resnet18(weights=None)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.eval()
        self.to(device)
        self.device = device

    @torch.no_grad()
    def extract_patch_features(self, img_bgr: np.ndarray, img_size: int = 224) -> Tuple[np.ndarray, Tuple[int, int]]:
        rgb = cv2.cvtColor(cv2.resize(img_bgr, (img_size, img_size)), cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        x = self.stem(tensor)
        x = self.layer1(x)
        f2 = self.layer2(x)  # (1, 128, 28, 28)
        f3 = self.layer3(f2)  # (1, 256, 14, 14)
        f3_up = nn.functional.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        feat = torch.cat([f2, f3_up], dim=1)  # (1, 384, 28, 28)
        feat = nn.functional.normalize(feat, p=2, dim=1)
        gh, gw = feat.shape[-2], feat.shape[-1]
        patches = feat.squeeze(0).permute(1, 2, 0).reshape(-1, feat.shape[1]).cpu().numpy()
        return patches, (gh, gw)


def greedy_coreset(
    features: np.ndarray,
    k: int,
    device: torch.device,
    proj_dim: int = 128,
    max_candidates: int = 120_000,
    seed: int = 42,
    progress_cb=None,
) -> np.ndarray:
    """
    PatchCore greedy k-center coreset: iteratively pick the patch farthest from everything
    already selected, so rare-but-normal textures are kept (random sampling drops them).
    Distances are computed on a random projection for speed. Returns selected row indices.
    """
    n = features.shape[0]
    if n <= k:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    cand = np.sort(rng.choice(n, size=max_candidates, replace=False)) if n > max_candidates else np.arange(n)
    x = torch.from_numpy(features[cand]).to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if x.shape[1] > proj_dim:
        proj = torch.randn(x.shape[1], proj_dim, generator=gen).to(device) / np.sqrt(proj_dim)
        x = x @ proj
    selected = [int(rng.integers(0, x.shape[0]))]
    min_d = torch.linalg.norm(x - x[selected[0]], dim=1)
    report_every = max(1, k // 50)
    for i in range(1, k):
        idx = int(torch.argmax(min_d).item())
        selected.append(idx)
        min_d = torch.minimum(min_d, torch.linalg.norm(x - x[idx], dim=1))
        if progress_cb and i % report_every == 0:
            progress_cb(i, k, f"Chọn coreset memory bank ({i}/{k})")
    return cand[np.array(selected)]


class AnomalyDetector:
    """Memory-bank nearest-neighbor Anomaly Detector (PatchCore-lite with greedy coreset)."""

    # Fraction of OK images held out (not put into the memory bank) to calibrate the threshold.
    # Scoring images that are already in the bank gives near-zero scores -> threshold too low -> overkill.
    CALIB_FRACTION = 0.2
    MIN_IMAGES_FOR_HOLDOUT = 10

    def __init__(self, device_str: str = "cpu", img_size: int = 224) -> None:
        if device_str != "cpu" and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{device_str}" if device_str.isdigit() else "cuda:0")
        else:
            self.device = torch.device("cpu")
        self.img_size = img_size
        self.extractor = ResNetFeatureExtractor(self.device)
        self.memory_bank: Optional[np.ndarray] = None
        self.threshold: float = 0.5
        self.ok_mean: float = 0.0
        self.ok_std: float = 0.1

    def fit_ok_folder(self, ok_folder: str | Path, max_patches: int = 4000, progress_cb=None) -> Dict[str, float]:
        imgs = collect_images(ok_folder, recursive=True)
        if not imgs:
            raise ValueError(f"Không tìm thấy ảnh OK trong: {ok_folder}")

        # Split OK images: memory bank vs. held-out calibration set
        rng = np.random.default_rng(42)
        order = rng.permutation(len(imgs))
        if len(imgs) >= self.MIN_IMAGES_FOR_HOLDOUT:
            n_calib = max(2, int(round(len(imgs) * self.CALIB_FRACTION)))
            calib_imgs = [imgs[i] for i in order[:n_calib]]
            bank_imgs = [imgs[i] for i in order[n_calib:]]
        else:
            calib_imgs, bank_imgs = list(imgs), list(imgs)

        all_patches: List[np.ndarray] = []
        for idx, p in enumerate(bank_imgs):
            img = imread_unicode(p)
            if img is None:
                continue
            patches, _ = self.extractor.extract_patch_features(img, self.img_size)
            all_patches.append(patches)
            if progress_cb:
                progress_cb(idx + 1, len(bank_imgs), f"Trích xuất đặc trưng: {p.name}")
        if not all_patches:
            raise ValueError(f"Không đọc được ảnh OK nào trong: {ok_folder}")

        bank = np.concatenate(all_patches, axis=0).astype(np.float32)
        if bank.shape[0] > max_patches:
            sel = greedy_coreset(bank, max_patches, self.extractor.device, progress_cb=progress_cb)
            bank = bank[sel]
        self.memory_bank = np.ascontiguousarray(bank, dtype=np.float32)

        # Calibrate OK threshold on images NOT in the memory bank
        ok_scores = []
        for idx, p in enumerate(calib_imgs):
            img = imread_unicode(p)
            if img is None:
                continue
            ok_scores.append(self.score(img))
            if progress_cb:
                progress_cb(idx + 1, len(calib_imgs), f"Hiệu chỉnh ngưỡng: {p.name}")
        if not ok_scores:
            raise ValueError("Không có ảnh OK hợp lệ để hiệu chỉnh ngưỡng.")

        self.ok_mean = float(np.mean(ok_scores))
        self.ok_std = float(np.std(ok_scores))
        self.threshold = float(self.ok_mean + 2.5 * max(self.ok_std, 0.02))
        return {
            "num_ok_images": float(len(imgs)),
            "num_bank_images": float(len(bank_imgs)),
            "num_calib_images": float(len(calib_imgs)),
            "calib_holdout": float(len(imgs) >= self.MIN_IMAGES_FOR_HOLDOUT),
            "bank_patches": float(self.memory_bank.shape[0]),
            "ok_mean": self.ok_mean,
            "ok_std": self.ok_std,
            "threshold": self.threshold,
        }

    def _patch_distances(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], float]:
        if self.memory_bank is None:
            raise RuntimeError("Anomaly model chưa được train hoặc load.")
        patches, (gh, gw) = self.extractor.extract_patch_features(img_bgr, self.img_size)
        # Cosine distance to nearest patch in memory bank (vectors are L2-normalized)
        sim = patches @ self.memory_bank.T  # (N_patch, M_bank)
        dists = np.clip(1.0 - np.max(sim, axis=1), 0.0, 2.0)
        # Image-level score = mean of top 5% highest anomaly patches
        k = max(1, int(len(dists) * 0.05))
        score = float(np.mean(np.sort(dists)[-k:]))
        return dists, (gh, gw), score

    def score(self, img_bgr: np.ndarray) -> float:
        """Anomaly score only (no heatmap rendering) — used for fast threshold calibration."""
        return self._patch_distances(img_bgr)[2]

    def predict(self, img_bgr: np.ndarray) -> Tuple[float, np.ndarray]:
        """Return (anomaly_score, heatmap_bgr_overlay)."""
        dists, (gh, gw), score = self._patch_distances(img_bgr)
        amap = dists.reshape(gh, gw)
        amap_resized = cv2.resize(amap, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
        norm_max = max(self.threshold * 1.5, float(amap_resized.max()), 1e-5)
        amap_u8 = np.clip(amap_resized / norm_max * 255.0, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(amap_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_bgr, 0.60, heat, 0.40, 0)
        return score, overlay

    def save(self, path: str | Path) -> None:
        if self.memory_bank is None:
            raise RuntimeError("Chưa có memory_bank để lưu.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            memory_bank=self.memory_bank,
            threshold=np.array([self.threshold], dtype=np.float32),
            ok_mean=np.array([self.ok_mean], dtype=np.float32),
            ok_std=np.array([self.ok_std], dtype=np.float32),
            img_size=np.array([self.img_size], dtype=np.int32),
        )

    @staticmethod
    def update_threshold_in_file(path: str | Path, threshold: float) -> None:
        """Persist a new decision threshold into an existing .npz model (memory bank untouched)."""
        data = dict(np.load(str(path)))
        data["threshold"] = np.array([float(threshold)], dtype=np.float32)
        p = Path(path)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(str(tmp), **data)
        tmp.replace(p)

    def load(self, path: str | Path) -> None:
        data = np.load(str(path))
        self.memory_bank = data["memory_bank"].astype(np.float32)
        self.threshold = float(data["threshold"][0])
        self.ok_mean = float(data["ok_mean"][0])
        self.ok_std = float(data["ok_std"][0])
        self.img_size = int(data["img_size"][0])


def compute_auroc(labels: List[int], scores: List[float]) -> float:
    """Compute ROC-AUC cleanly without requiring scikit-learn. label=1 is NG (anomaly), 0 is OK."""
    y = np.array(labels, dtype=np.int32)
    s = np.array(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Mann-Whitney U statistic
    diffs = pos[:, None] - neg[None, :]
    auc = (np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg))
    return float(auc)


class _StopRequested(Exception):
    pass


class AnomalyTrainWorker(QThread):
    progress_signal = Signal(int, int, str)
    finished_signal = Signal(bool, str, dict, str)  # ok, msg, stats, model_path

    def __init__(self, ok_folder: str, save_path: str, device: str = "cpu", parent=None) -> None:
        super().__init__(parent)
        self.ok_folder = ok_folder
        self.save_path = save_path
        self.device = device
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def _progress(self, cur: int, total: int, msg: str) -> None:
        if self._stop_requested:
            raise _StopRequested()
        self.progress_signal.emit(cur, total, msg)

    def run(self) -> None:
        try:
            det = AnomalyDetector(device_str=self.device)
            stats = det.fit_ok_folder(self.ok_folder, progress_cb=self._progress)
            det.save(self.save_path)
            msg = f"Đã học xong mẫu OK! Lưu model tại: {self.save_path}"
            from .preprocess_link import attach_preprocess_to_model

            note = attach_preprocess_to_model(self.ok_folder, self.save_path)
            if note:
                msg += f"\n{note}"
            self.finished_signal.emit(True, msg, stats, self.save_path)
        except _StopRequested:
            self.finished_signal.emit(False, "Đã dừng học mẫu OK theo yêu cầu.", {}, "")
        except Exception as ex:
            logging.getLogger("vtdl").exception("%s failed", type(self).__name__)
            self.finished_signal.emit(False, f"Lỗi train Anomaly: {ex}", {}, "")
