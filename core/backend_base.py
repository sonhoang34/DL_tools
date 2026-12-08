from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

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


@dataclass
class SampleEvalRecord:
    image_path: str
    true_label: str
    pred_label: str
    confidence: float
    is_error: bool
    note: str = ""
    overlay_bgr: Optional[np.ndarray] = None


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
    ) -> EvalResult:
        """Run independent test-set evaluation and return EvalResult."""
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
        if preferred_backend_id and preferred_backend_id in cls._backends:
            b = cls._backends[preferred_backend_id]
            if b.supports(t):
                return b
        # Auto-match by model filename / extension (most specific extension first)
        candidates = cls.for_task(t)
        candidates.sort(key=lambda b: max((len(e) for e in b.model_extensions), default=0), reverse=True)
        for b in candidates:
            if b.can_handle_model_file(model_path, t):
                return b
        if candidates:
            return candidates[0]
        raise ValueError(f"Không có backend nào hỗ trợ bài toán '{t.short_name}'.")
