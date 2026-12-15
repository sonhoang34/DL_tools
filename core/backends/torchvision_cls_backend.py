from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.models as tv_models

from core.backend_base import BaseModelBackend, EvalResult, SampleEvalRecord, TrainCallbacks, TrainConfig
from core.io_utils import collect_images, get_app_dir, imread_unicode, resolve_cls_eval_dir, resolve_cls_root
from core.metrics_utils import compute_prf_from_cm, render_confusion_matrix_image
from core.run_dirs import model_label, new_run_dir
from core.types import Annotation, TaskType

TV_ARCHS = [
    ("tv:resnet18", "ResNet18 [TorchVision — hỗ trợ Offline]"),
    ("tv:mobilenet_v3_small", "MobileNetV3-Small [TorchVision — siêu nhẹ]"),
    ("tv:efficientnet_b0", "EfficientNet-B0 [TorchVision]"),
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INFER_BATCH = 32
# AdamW is unstable with the SGD-style lr0 (0.01) used by the YOLO UI defaults
ADAMW_MAX_LR = 1e-3


def _preprocess_tensor(img_bgr: np.ndarray, imgsz: int) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    arr = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _random_train_augment(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light online augmentation: random resized crop, horizontal flip, brightness/contrast jitter."""
    h, w = img_bgr.shape[:2]
    scale = rng.uniform(0.70, 1.0)
    ratio = rng.uniform(0.85, 1.15)
    cw = int(min(w, max(8, round(w * np.sqrt(scale * ratio)))))
    ch = int(min(h, max(8, round(h * np.sqrt(scale / ratio)))))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    out = img_bgr[y0 : y0 + ch, x0 : x0 + cw]
    if rng.random() < 0.5:
        out = out[:, ::-1]
    alpha = rng.uniform(0.8, 1.2)  # contrast
    beta = rng.uniform(-20.0, 20.0)  # brightness
    return cv2.convertScaleAbs(np.ascontiguousarray(out), alpha=alpha, beta=beta)


def _load_matching_weights(model: nn.Module, state_dict: dict) -> Tuple[int, int]:
    """Load only tensors whose name and shape match (backbone), skipping a mismatched head."""
    own = model.state_dict()
    compatible = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(compatible, strict=False)
    return len(compatible), len(own)


def _next_run_dir(base: Path, name: str) -> Path:
    """exp, exp2, exp3, ... — never overwrite the checkpoints of a previous run."""
    cand = base / name
    if not cand.exists() or not any(cand.iterdir()):
        return cand
    i = 2
    while (base / f"{name}{i}").exists():
        i += 1
    return base / f"{name}{i}"


def _build_tv_model(arch: str, num_classes: int, use_pretrained: bool = True) -> nn.Module:
    arch = arch.replace("tv:", "")
    if arch == "resnet18":
        local_w = get_app_dir() / "models" / "resnet18-f37072fd.pth"
        if use_pretrained and local_w.is_file():
            m = tv_models.resnet18(weights=None)
            m.load_state_dict(torch.load(str(local_w), map_location="cpu", weights_only=True))
        else:
            try:
                m = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT if use_pretrained else None)
            except Exception:
                m = tv_models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m

    if arch == "mobilenet_v3_small":
        try:
            m = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT if use_pretrained else None)
        except Exception:
            m = tv_models.mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m

    if arch == "efficientnet_b0":
        try:
            m = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.DEFAULT if use_pretrained else None)
        except Exception:
            m = tv_models.efficientnet_b0(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m

    raise ValueError(f"Kiến trúc TorchVision chưa hỗ trợ: {arch}")


class _FolderClsDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], imgsz: int, augment: bool = False, seed: int = 0) -> None:
        self.samples = samples
        self.imgsz = imgsz
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y = self.samples[idx]
        img = imread_unicode(p)
        if img is None:
            img = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        elif self.augment:
            img = _random_train_augment(img, self.rng)
        return _preprocess_tensor(img, self.imgsz), y


def _seed_worker(worker_id: int) -> None:
    # Give every DataLoader worker its own augmentation stream (otherwise all workers repeat the same one)
    info = torch.utils.data.get_worker_info()
    if info is not None:
        info.dataset.rng = np.random.default_rng(int(torch.initial_seed()) % (2**32))


def _scan_cls_split(split_dir: Path) -> Tuple[List[str], List[Tuple[Path, int]]]:
    class_dirs = [d for d in sorted(split_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    names = [d.name for d in class_dirs]
    samples: List[Tuple[Path, int]] = []
    for cid, d in enumerate(class_dirs):
        for im in collect_images(d):
            samples.append((im, cid))
    return names, samples


class TorchvisionClsBackend(BaseModelBackend):
    """
    Example plug-in PyTorch/TorchVision Classification backend (ResNet18, MobileNetV3, EfficientNet).
    Demonstrates plugging a completely non-YOLO framework cleanly into VisionTrainDL Studio V2.
    """

    backend_id = "torchvision_cls"
    display_name = "TorchVision PyTorch (ResNet / MobileNet / EfficientNet)"
    supported_tasks = {TaskType.CLASSIFICATION}
    model_extensions = (".tvcls.pt",)

    def list_models(self, task: TaskType) -> List[Tuple[str, str]]:
        if task != TaskType.CLASSIFICATION:
            return []
        items = list(TV_ARCHS)
        models_dir = get_app_dir() / "models"
        if models_dir.is_dir():
            for p in sorted(models_dir.glob("*.tvcls.pt")):
                items.append((str(p), f"{p.name} [Custom TorchVision]"))
        return items

    def model_class_names(self, model_path: str) -> Optional[List[str]]:
        if not (Path(model_path).is_file() and model_path.lower().endswith(".tvcls.pt")):
            return None
        return [str(n) for n in torch.load(model_path, map_location="cpu", weights_only=True).get("class_names", [])]

    def _load_checkpoint(self, model_path: str, device: torch.device) -> Tuple[nn.Module, List[str], int]:
        ckpt = torch.load(model_path, map_location=device, weights_only=True)
        arch = str(ckpt["arch"])
        class_names = list(ckpt["class_names"])
        imgsz = int(ckpt.get("imgsz", 224))
        model = _build_tv_model(arch, len(class_names), use_pretrained=False).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, class_names, imgsz

    def train(self, cfg: TrainConfig, cb: TrainCallbacks) -> Tuple[str, str]:
        root = resolve_cls_root(cfg.dataset_path)
        train_dir = root / "train" if (root / "train").is_dir() else root
        val_dir = root / "val" if (root / "val").is_dir() else train_dir

        class_names, train_samples = _scan_cls_split(train_dir)
        if not class_names or not train_samples:
            raise ValueError(f"Không tìm thấy dữ liệu Classification hợp lệ tại: {train_dir}")
        name_to_id = {n: i for i, n in enumerate(class_names)}

        val_samples: List[Tuple[Path, int]] = []
        for sub in sorted(val_dir.iterdir()):
            if sub.is_dir() and sub.name in name_to_id:
                for im in collect_images(sub):
                    val_samples.append((im, name_to_id[sub.name]))
        if not val_samples:
            val_samples = list(train_samples)

        dev_str = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        device = torch.device(f"cuda:{dev_str}" if dev_str != "cpu" else "cpu")
        imgsz = max(64, int(cfg.imgsz))

        # Build or resume model
        if Path(cfg.model_path).is_file() and cfg.model_path.lower().endswith(".tvcls.pt"):
            ckpt = torch.load(cfg.model_path, map_location="cpu", weights_only=True)
            arch = str(ckpt.get("arch", "resnet18"))
            old_names = list(ckpt.get("class_names", []))
            if old_names == class_names:
                model = _build_tv_model(arch, len(class_names), use_pretrained=False)
                model.load_state_dict(ckpt["state_dict"])
                cb.on_log(f"[{self.display_name}] Fine-tune toàn bộ từ checkpoint: {cfg.model_path}")
            else:
                # Different class set: start from ImageNet weights, reuse the checkpoint backbone, new head
                model = _build_tv_model(arch, len(class_names), use_pretrained=True)
                n_loaded, n_total = _load_matching_weights(model, ckpt["state_dict"])
                cb.on_log(
                    f"Cảnh báo: Lớp của checkpoint {old_names} khác dataset {class_names}. "
                    f"Giữ backbone ({n_loaded}/{n_total} tensor), khởi tạo lại lớp phân loại (head)."
                )
            model = model.to(device)
        else:
            arch = cfg.model_path.replace("tv:", "")
            model = _build_tv_model(arch, len(class_names), use_pretrained=True).to(device)
            cb.on_log(f"[{self.display_name}] Khởi tạo {arch} | Classes={len(class_names)} | Device={device}")

        counts = np.bincount([y for _, y in train_samples], minlength=len(class_names))
        cb.on_log("Số ảnh train theo lớp: " + ", ".join(f"{n}={int(c)}" for n, c in zip(class_names, counts)))
        nonzero = counts[counts > 0]
        if len(nonzero) > 1 and nonzero.max() >= 3 * nonzero.min() and not cfg.class_balance:
            cb.on_log("Cảnh báo: dữ liệu mất cân bằng lớp (chênh ≥3 lần) — nên bật 'Cân bằng lớp'.")
        sampler = None
        if cfg.class_balance:
            # Each class drawn with equal probability; epoch length unchanged
            weights = [1.0 / max(1, counts[y]) for _, y in train_samples]
            sampler = WeightedRandomSampler(weights, num_samples=len(train_samples), replacement=True)
            cb.on_log("Cân bằng lớp: BẬT (lấy mẫu có trọng số theo nghịch đảo số ảnh mỗi lớp).")

        n_workers = max(0, int(cfg.workers))
        loader_kw = dict(
            batch_size=max(1, cfg.batch),
            num_workers=n_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=n_workers > 0,
        )
        train_loader = DataLoader(
            _FolderClsDataset(train_samples, imgsz, augment=True, seed=42),
            shuffle=sampler is None,
            sampler=sampler,
            worker_init_fn=_seed_worker,
            **loader_kw,
        )
        val_loader = DataLoader(_FolderClsDataset(val_samples, imgsz), shuffle=False, **loader_kw)

        criterion = nn.CrossEntropyLoss()
        lr = float(cfg.lr0)
        if lr > ADAMW_MAX_LR:
            cb.on_log(f"Lưu ý: lr0={lr:g} quá cao cho AdamW (mức SGD của YOLO) → dùng lr={ADAMW_MAX_LR:g}.")
            lr = ADAMW_MAX_LR
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(cfg.epochs)), eta_min=lr * 0.01)
        patience = max(1, int(cfg.patience))
        epochs_no_improve = 0

        if cfg.project_dir:
            out_dir = _next_run_dir(Path(cfg.project_dir), cfg.run_name or "exp")
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = new_run_dir("train", cfg.task, cfg.run_name or "exp")
        cb.on_log(f"Thư mục lưu kết quả: {out_dir}")
        best_path = out_dir / "best.tvcls.pt"
        last_path = out_dir / "last.tvcls.pt"

        best_acc = -1.0
        best_epoch = 0
        t_start = time.perf_counter()

        for ep in range(1, int(cfg.epochs) + 1):
            model.train()
            tr_loss_sum, tr_n = 0.0, 0
            for xb, yb in train_loader:
                if cb.is_stop_requested():
                    break
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                tr_loss_sum += float(loss.item()) * len(yb)
                tr_n += len(yb)

            scheduler.step()
            train_loss = tr_loss_sum / max(1, tr_n)

            # Validate
            model.eval()
            val_loss_sum, val_n = 0.0, 0
            cm = np.zeros((len(class_names), len(class_names)), dtype=np.int32)
            t_val = time.perf_counter()
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    val_loss_sum += float(loss.item()) * len(yb)
                    val_n += len(yb)
                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                    for yt, yp in zip(yb.cpu().numpy(), preds):
                        cm[int(yt), int(yp)] += 1
            speed_ms = (time.perf_counter() - t_val) * 1000.0 / max(1, val_n)
            val_loss = val_loss_sum / max(1, val_n)
            acc, prec, rec, f1 = compute_prf_from_cm(cm)

            is_best = acc >= best_acc
            if acc > best_acc:
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            if is_best:
                best_acc = acc
                best_epoch = ep
                torch.save({"arch": arch, "class_names": class_names, "imgsz": imgsz, "state_dict": model.state_dict()}, str(best_path))
            torch.save({"arch": arch, "class_names": class_names, "imgsz": imgsz, "state_dict": model.state_dict()}, str(last_path))

            cb.on_epoch(
                {
                    "epoch": ep,
                    "total_epochs": int(cfg.epochs),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "metrics": {"Top-1 Acc": acc, "F1-Score": f1, "Precision": prec, "Recall": rec},
                    "primary_score": acc,
                    "best_epoch": best_epoch,
                    "is_best": is_best,
                    "speed_ms": speed_ms,
                }
            )
            cb.on_log(
                f"Epoch {ep}/{cfg.epochs} | TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | Top-1={acc:.4f} | F1={f1:.4f}"
            )
            if cb.is_stop_requested():
                break
            if epochs_no_improve >= patience:
                cb.on_log(f"Early stopping: Top-1 không cải thiện sau {patience} epoch (best epoch {best_epoch}).")
                break

        elapsed = time.perf_counter() - t_start
        final_pt = str(best_path if best_path.is_file() else last_path)
        msg = f"[TorchVision] Hoàn tất trong {elapsed:.1f}s! Best Epoch={best_epoch} (Top-1={best_acc*100:.2f}%). Model: {final_pt}"
        return final_pt, msg

    def evaluate(
        self,
        task: TaskType,
        model_path: str,
        test_path: str,
        conf: float,
        iou: float,
        device: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        out_dir: Optional[str] = None,
    ) -> EvalResult:
        od = Path(out_dir) if out_dir else new_run_dir("eval", task, model_label(model_path))
        dev_str = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        dev = torch.device(f"cuda:{dev_str}" if dev_str != "cpu" else "cpu")
        model, model_names, imgsz = self._load_checkpoint(model_path, dev)

        test_dir = resolve_cls_eval_dir(test_path)
        class_dirs = [d for d in sorted(test_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        all_names = sorted({d.name for d in class_dirs} | set(model_names))
        name_to_idx = {n: i for i, n in enumerate(all_names)}
        cm = np.zeros((len(all_names), len(all_names)), dtype=np.int32)

        pairs = [(im, d.name) for d in class_dirs for im in collect_images(d)]
        if not pairs:
            raise ValueError(f"Không tìm thấy ảnh test trong: {test_dir}")

        samples: List[SampleEvalRecord] = []
        t0 = time.perf_counter()
        for start in range(0, len(pairs), INFER_BATCH):
            chunk = pairs[start : start + INFER_BATCH]
            loaded = [(p, t, imread_unicode(p)) for p, t in chunk]
            loaded = [(p, t, img) for p, t, img in loaded if img is not None]
            if loaded:
                probs_all, preds = self._infer(model, [img for _, _, img in loaded], imgsz, dev)
                for (img_p, true_name, _), pred_i, probs in zip(loaded, preds, probs_all):
                    cf = float(probs[pred_i])
                    pred_name = model_names[pred_i] if pred_i < len(model_names) else str(pred_i)
                    cm[name_to_idx[true_name], name_to_idx[pred_name]] += 1
                    is_err = true_name != pred_name
                    samples.append(SampleEvalRecord(str(img_p), true_name, pred_name, cf, is_err, "Đoán sai" if is_err else "Chính xác"))
            if progress_cb:
                done = min(len(pairs), start + len(chunk))
                progress_cb(done, len(pairs), f"Đánh giá {chunk[-1][0].name}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
        acc, prec, rec, f1 = compute_prf_from_cm(cm)
        cm_path = render_confusion_matrix_image(cm, all_names, od / "confusion_matrix.png")
        return EvalResult(
            task=TaskType.CLASSIFICATION,
            metrics={
                "Top-1 Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "Số ảnh Test": float(len(samples)),
                "Số ảnh sai": float(sum(1 for s in samples if s.is_error)),
                "Tốc độ (ms/ảnh)": elapsed_ms,
            },
            class_names=all_names,
            confusion_matrix=cm,
            cm_image_path=cm_path,
            samples=samples,
            speed_ms=elapsed_ms,
            out_dir=str(od),
            summary_text=f"[TorchVision] Đánh giá Classification ({len(samples)} ảnh): Top-1 Acc={acc*100:.2f}%, F1={f1*100:.2f}%",
        )

    def predict_batch(
        self,
        model_path: str,
        image_paths: List[Path],
        task: TaskType,
        conf: float,
        iou: float,
        device: str,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        is_stop_requested: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Dict[str, List[Annotation]], List[str], TaskType]:
        dev_str = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        dev = torch.device(f"cuda:{dev_str}" if dev_str != "cpu" else "cpu")
        model, class_names, imgsz = self._load_checkpoint(model_path, dev)

        predictions: Dict[str, List[Annotation]] = {}
        total = len(image_paths)
        for start in range(0, total, INFER_BATCH):
            if is_stop_requested and is_stop_requested():
                break
            chunk = list(image_paths[start : start + INFER_BATCH])
            loaded = [(p, imread_unicode(p)) for p in chunk]
            loaded = [(p, img) for p, img in loaded if img is not None]
            if loaded:
                probs_all, preds = self._infer(model, [img for _, img in loaded], imgsz, dev)
                for (img_p, _), pred_i, probs in zip(loaded, preds, probs_all):
                    cf = float(probs[pred_i])
                    predictions[str(Path(img_p).resolve())] = [Annotation(pred_i, "image", [], confidence=cf)] if cf >= conf else []
            if progress_cb:
                done = min(total, start + len(chunk))
                progress_cb(done, total, f"Auto-label ({done}/{total}): {Path(chunk[-1]).name}")

        return predictions, class_names, TaskType.CLASSIFICATION

    @staticmethod
    @torch.no_grad()
    def _infer(model: nn.Module, imgs: List[np.ndarray], imgsz: int, dev: torch.device) -> Tuple[np.ndarray, List[int]]:
        x = torch.stack([_preprocess_tensor(img, imgsz) for img in imgs]).to(dev)
        probs = torch.softmax(model(x), dim=1).cpu().numpy()
        return probs, [int(i) for i in probs.argmax(axis=1)]
