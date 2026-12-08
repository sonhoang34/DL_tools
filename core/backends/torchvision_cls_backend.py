from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models

from core.backend_base import BaseModelBackend, EvalResult, SampleEvalRecord, TrainCallbacks, TrainConfig
from core.io_utils import collect_images, get_app_dir, imread_unicode
from core.metrics_utils import compute_prf_from_cm, render_confusion_matrix_image
from core.types import Annotation, TaskType

TV_ARCHS = [
    ("tv:resnet18", "ResNet18 [TorchVision — hỗ trợ Offline]"),
    ("tv:mobilenet_v3_small", "MobileNetV3-Small [TorchVision — siêu nhẹ]"),
    ("tv:efficientnet_b0", "EfficientNet-B0 [TorchVision]"),
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _preprocess_tensor(img_bgr: np.ndarray, imgsz: int) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    arr = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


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
    def __init__(self, samples: List[Tuple[Path, int]], imgsz: int) -> None:
        self.samples = samples
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y = self.samples[idx]
        img = imread_unicode(p)
        if img is None:
            img = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        return _preprocess_tensor(img, self.imgsz), y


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

    def _load_checkpoint(self, model_path: str, device: torch.device) -> Tuple[nn.Module, List[str], int]:
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        arch = str(ckpt["arch"])
        class_names = list(ckpt["class_names"])
        imgsz = int(ckpt.get("imgsz", 224))
        model = _build_tv_model(arch, len(class_names), use_pretrained=False).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, class_names, imgsz

    def train(self, cfg: TrainConfig, cb: TrainCallbacks) -> Tuple[str, str]:
        root = Path(cfg.dataset_path).resolve()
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
            ckpt = torch.load(cfg.model_path, map_location="cpu", weights_only=False)
            arch = str(ckpt.get("arch", "resnet18"))
            model = _build_tv_model(arch, len(class_names), use_pretrained=False).to(device)
            if len(ckpt.get("class_names", [])) == len(class_names):
                model.load_state_dict(ckpt["state_dict"])
            cb.on_log(f"[{self.display_name}] Fine-tune từ checkpoint: {cfg.model_path}")
        else:
            arch = cfg.model_path.replace("tv:", "")
            model = _build_tv_model(arch, len(class_names), use_pretrained=True).to(device)
            cb.on_log(f"[{self.display_name}] Khởi tạo {arch} | Classes={len(class_names)} | Device={device}")

        train_loader = DataLoader(_FolderClsDataset(train_samples, imgsz), batch_size=max(1, cfg.batch), shuffle=True, num_workers=0)
        val_loader = DataLoader(_FolderClsDataset(val_samples, imgsz), batch_size=max(1, cfg.batch), shuffle=False, num_workers=0)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=min(float(cfg.lr0), 1e-3))

        out_dir = Path(cfg.project_dir or (get_app_dir() / "runs" / "torchvision_cls")) / (cfg.run_name or "exp")
        out_dir.mkdir(parents=True, exist_ok=True)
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
    ) -> EvalResult:
        dev_str = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        dev = torch.device(f"cuda:{dev_str}" if dev_str != "cpu" else "cpu")
        model, model_names, imgsz = self._load_checkpoint(model_path, dev)

        root = Path(test_path).resolve()
        test_dir = root / "test" if (root / "test").is_dir() else (root / "val" if (root / "val").is_dir() else root)
        class_dirs = [d for d in sorted(test_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        all_names = sorted({d.name for d in class_dirs} | set(model_names))
        name_to_idx = {n: i for i, n in enumerate(all_names)}
        cm = np.zeros((len(all_names), len(all_names)), dtype=np.int32)

        pairs = [(im, d.name) for d in class_dirs for im in collect_images(d)]
        if not pairs:
            raise ValueError(f"Không tìm thấy ảnh test trong: {test_dir}")

        samples: List[SampleEvalRecord] = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for idx, (img_p, true_name) in enumerate(pairs):
                img = imread_unicode(img_p)
                if img is None:
                    continue
                x = _preprocess_tensor(img, imgsz).unsqueeze(0).to(dev)
                probs = torch.softmax(model(x), dim=1)[0]
                pred_i = int(torch.argmax(probs).item())
                cf = float(probs[pred_i].item())
                pred_name = model_names[pred_i] if pred_i < len(model_names) else str(pred_i)
                cm[name_to_idx[true_name], name_to_idx[pred_name]] += 1
                is_err = true_name != pred_name
                samples.append(SampleEvalRecord(str(img_p), true_name, pred_name, cf, is_err, "Đoán sai" if is_err else "Chính xác"))
                if progress_cb:
                    progress_cb(idx + 1, len(pairs), f"Đánh giá {img_p.name}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
        acc, prec, rec, f1 = compute_prf_from_cm(cm)
        cm_path = render_confusion_matrix_image(cm, all_names, get_app_dir() / "runs" / "eval" / "cm_tv_cls.png")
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
        with torch.no_grad():
            for idx, img_p in enumerate(image_paths):
                if is_stop_requested and is_stop_requested():
                    break
                img = imread_unicode(img_p)
                if img is None:
                    continue
                x = _preprocess_tensor(img, imgsz).unsqueeze(0).to(dev)
                probs = torch.softmax(model(x), dim=1)[0]
                pred_i = int(torch.argmax(probs).item())
                cf = float(probs[pred_i].item())
                anns = [Annotation(pred_i, "image", [], confidence=cf)] if cf >= conf else []
                predictions[str(img_p.resolve())] = anns
                if progress_cb:
                    progress_cb(idx + 1, total, f"Auto-label ({idx+1}/{total}): {img_p.name}")

        return predictions, class_names, TaskType.CLASSIFICATION
