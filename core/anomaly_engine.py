from __future__ import annotations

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


class AnomalyDetector:
    """Memory-bank nearest-neighbor Anomaly Detector (PatchCore-lite)."""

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

        all_patches: List[np.ndarray] = []
        for idx, p in enumerate(imgs):
            img = imread_unicode(p)
            if img is None:
                continue
            patches, _ = self.extractor.extract_patch_features(img, self.img_size)
            all_patches.append(patches)
            if progress_cb:
                progress_cb(idx + 1, len(imgs), f"Trích xuất đặc trưng: {p.name}")

        bank = np.concatenate(all_patches, axis=0)
        if bank.shape[0] > max_patches:
            rng = np.random.default_rng(42)
            sel = rng.choice(bank.shape[0], size=max_patches, replace=False)
            bank = bank[sel]
        self.memory_bank = bank.astype(np.float32)

        # Calibrate OK threshold
        ok_scores = []
        for p in imgs:
            img = imread_unicode(p)
            if img is None:
                continue
            score, _ = self.predict(img)
            ok_scores.append(score)

        self.ok_mean = float(np.mean(ok_scores))
        self.ok_std = float(np.std(ok_scores))
        self.threshold = float(self.ok_mean + 2.5 * max(self.ok_std, 0.02))
        return {
            "num_ok_images": float(len(imgs)),
            "bank_patches": float(self.memory_bank.shape[0]),
            "ok_mean": self.ok_mean,
            "ok_std": self.ok_std,
            "threshold": self.threshold,
        }

    def predict(self, img_bgr: np.ndarray) -> Tuple[float, np.ndarray]:
        """Return (anomaly_score, heatmap_bgr_overlay)."""
        if self.memory_bank is None:
            raise RuntimeError("Anomaly model chưa được train hoặc load.")
        patches, (gh, gw) = self.extractor.extract_patch_features(img_bgr, self.img_size)
        # Cosine distance to nearest patch in memory bank (vectors are L2-normalized)
        sim = patches @ self.memory_bank.T  # (N_patch, M_bank)
        max_sim = np.max(sim, axis=1)
        dists = np.clip(1.0 - max_sim, 0.0, 2.0)

        # Image-level score = mean of top 5% highest anomaly patches
        k = max(1, int(len(dists) * 0.05))
        score = float(np.mean(np.sort(dists)[-k:]))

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


class AnomalyTrainWorker(QThread):
    progress_signal = Signal(int, int, str)
    finished_signal = Signal(bool, str, dict, str)  # ok, msg, stats, model_path

    def __init__(self, ok_folder: str, save_path: str, device: str = "cpu", parent=None) -> None:
        super().__init__(parent)
        self.ok_folder = ok_folder
        self.save_path = save_path
        self.device = device

    def run(self) -> None:
        try:
            det = AnomalyDetector(device_str=self.device)
            stats = det.fit_ok_folder(
                self.ok_folder,
                progress_cb=lambda c, t, m: self.progress_signal.emit(c, t, m),
            )
            det.save(self.save_path)
            self.finished_signal.emit(True, f"Đã học xong mẫu OK! Lưu model tại: {self.save_path}", stats, self.save_path)
        except Exception as ex:
            self.finished_signal.emit(False, f"Lỗi train Anomaly: {ex}", {}, "")
