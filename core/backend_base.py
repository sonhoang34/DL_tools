from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from .types import Annotation, TaskType


@dataclass
class TrainConfig:
    task: TaskType
    dataset_path: str
    model_path: str
    backend_id: str = "ultralytics_yolo"
    device: str = "cpu"
    epochs: int = 20
    imgsz: int = 640
    batch: int = 16
    lr0: float = 0.01
    patience: int = 20
    project_dir: str = ""
    run_name: str = "exp"
    workers: int = 0  # DataLoader worker processes (0 = load in the training thread)
    cache: str = ""  # Ultralytics image cache: "" (off), "ram" or "disk"
    class_balance: bool = False  # oversample rare classes (Classification, TorchVision backend)
    extra: Dict[str, Any] = field(default_factory=dict)  # backend-specific overrides (e.g. YOLO freeze / augmentation)


@dataclass
class SampleEvalRecord:
    image_path: str
    true_label: str
    pred_label: str
    confidence: float
    is_error: bool
    note: str = ""
    overlay_bgr: Optional[np.ndarray] = None
    # Shapes to draw on the preview (pixel coords of image_path). Each item:
    # {"src": "gt"|"pred", "name": str, "shape": "bbox"|"poly", "points": [[x, y], ...],
    #  "conf": float|None, "status": "match"|"missed"|"false"|"wrong_cls"}
    objects: List[dict] = field(default_factory=list)


@dataclass
class EvalResult:
    task: TaskType
    metrics: Dict[str, float]
    class_names: List[str]
    confusion_matrix: Optional[np.ndarray] = None
    cm_image_path: Optional[str] = None
    samples: List[SampleEvalRecord] = field(default_factory=list)
    speed_ms: float = 0.0
    summary_text: str = ""
    out_dir: str = ""  # runs/eval/<run>/ holding this evaluation's files


@dataclass
class TrainCallbacks:
    on_log: Callable[[str], None]
    on_epoch: Callable[[dict], None]
    is_stop_requested: Callable[[], bool]


class BaseModelBackend(ABC):
    """
    Plugin interface for any Deep Learning / Vision model family
    (e.g., Ultralytics YOLO, TorchVision, timm, Anomalib, PaddleOCR, MMDetection).

    To add a new model framework:
      1. Subclass BaseModelBackend
      2. Implement list_models(), train(), evaluate(), and predict_batch()
      3. Register an instance via BackendRegistry.register(...)
    """

    backend_id: str = "base"
    display_name: str = "Base Backend"
    supported_tasks: Set[TaskType] = set()
    model_extensions: Tuple[str, ...] = (".pt",)
    supports_training: bool = True  # False = inference-only backend (hidden from the Train tab)

    def supports(self, task: TaskType) -> bool:
        return TaskType.coerce(task) in self.supported_tasks

    def can_handle_model_file(self, model_path: str, task: TaskType) -> bool:
        if not self.supports(task):
            return False
        low = str(model_path).lower()
        return any(low.endswith(ext) for ext in self.model_extensions)

    @abstractmethod
    def list_models(self, task: TaskType) -> List[Tuple[str, str]]:
        """Return [(model_value_or_path, display_label), ...] for the given task."""

    def model_class_names(self, model_path: str) -> Optional[List[str]]:
        """Class names the model can predict (None if unknown, e.g. an untrained architecture)."""
        return None

    def model_info(self, model_path: str) -> Tuple[Optional[List[str]], Optional[TaskType]]:
        """(class names, task the model was trained for). Task None = unknown / backend has one task."""
        return self.model_class_names(model_path), (next(iter(self.supported_tasks)) if len(self.supported_tasks) == 1 else None)

    def train(self, cfg: TrainConfig, cb: TrainCallbacks) -> Tuple[str, str]:
        """Run training and return (best_model_path, summary_message)."""
        raise NotImplementedError(f"Backend '{self.display_name}' chưa hỗ trợ train trực tiếp.")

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
        """
        Run independent test-set evaluation and return EvalResult.
        out_dir (optional): folder for this run's files (plots, confusion matrix).
        """
        raise NotImplementedError(f"Backend '{self.display_name}' chưa hỗ trợ evaluate.")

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
        """
        Run batch inference for Auto-Label.
        Returns ({resolved_img_path_str: [Annotation]}, [class_names], effective_task).
        """
        raise NotImplementedError(f"Backend '{self.display_name}' chưa hỗ trợ Auto-Label.")


class BackendRegistry:
    """Central plugin registry for model backends."""

    _backends: Dict[str, BaseModelBackend] = {}

    @classmethod
    def register(cls, backend: BaseModelBackend) -> None:
        cls._backends[backend.backend_id] = backend

    @classmethod
    def unregister(cls, backend_id: str) -> None:
        cls._backends.pop(backend_id, None)

    @classmethod
    def get(cls, backend_id: str) -> BaseModelBackend:
        if backend_id not in cls._backends:
            raise KeyError(f"Backend '{backend_id}' chưa được đăng ký trong BackendRegistry.")
        return cls._backends[backend_id]

    @classmethod
    def all_backends(cls) -> List[BaseModelBackend]:
        return list(cls._backends.values())

    @classmethod
    def for_task(cls, task: TaskType) -> List[BaseModelBackend]:
        t = TaskType.coerce(task)
        return [b for b in cls._backends.values() if b.supports(t)]

    @classmethod
    def resolve_for_model(cls, model_path: str, task: TaskType, preferred_backend_id: Optional[str] = None) -> BaseModelBackend:
        t = TaskType.coerce(task)
        # Auto-match by model filename / extension (most specific extension first)
        candidates = cls.for_task(t)
        candidates.sort(key=lambda b: max((len(e) for e in b.model_extensions), default=0), reverse=True)
        file_match = next((b for b in candidates if b.can_handle_model_file(model_path, t)), None)
        if preferred_backend_id and preferred_backend_id in cls._backends:
            b = cls._backends[preferred_backend_id]
            if b.supports(t):
                # The model file decides when it clearly belongs to another backend
                # (e.g. a .tvcls.pt picked while the YOLO backend is selected)
                if file_match is not None and not b.can_handle_model_file(model_path, t):
                    return file_match
                return b
        if file_match is not None:
            return file_match
        if candidates:
            return candidates[0]
        raise ValueError(f"Không có backend nào hỗ trợ bài toán '{t.short_name}'.")
