from __future__ import annotations

from core.backend_base import BackendRegistry
from .anomaly_backend import ResNetAnomalyBackend
from .fewshot_proto_backend import FewShotPrototypeBackend
from .torchvision_cls_backend import TorchvisionClsBackend
from .yolo_backend import UltralyticsYOLOBackend


def register_builtin_backends() -> None:
    """Register all built-in model backends. Add new plugin backends here!"""
    BackendRegistry.register(UltralyticsYOLOBackend())
    BackendRegistry.register(TorchvisionClsBackend())
    BackendRegistry.register(ResNetAnomalyBackend())
    BackendRegistry.register(FewShotPrototypeBackend())


register_builtin_backends()
