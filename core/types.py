from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class TaskType(Enum):
    CLASSIFICATION = "classification"
    DETECTION = "detection"
    OBB = "obb"
    SEGMENTATION = "segmentation"
    ANOMALY = "anomaly"

    @classmethod
    def coerce(cls, value: "TaskType | str") -> "TaskType":
        if isinstance(value, cls):
            return value
        return cls(str(value))

    @property
    def label_vi(self) -> str:
        mapping = {
            TaskType.CLASSIFICATION: "Classification (Phân loại cả ảnh)",
            TaskType.DETECTION: "Object Detection (Box)",
            TaskType.OBB: "OBB Detection (Box xoay có hướng)",
            TaskType.SEGMENTATION: "Segmentation (Polygon)",
            TaskType.ANOMALY: "Anomaly Detection (Bất thường)",
        }
        return mapping[self]

    @property
    def short_name(self) -> str:
        mapping = {
            TaskType.CLASSIFICATION: "Classification",
            TaskType.DETECTION: "Object Detection",
            TaskType.OBB: "OBB Detection",
            TaskType.SEGMENTATION: "Segmentation",
            TaskType.ANOMALY: "Anomaly Detection",
        }
        return mapping[self]

    @property
    def yolo_task_str(self) -> str:
        mapping = {
            TaskType.CLASSIFICATION: "classify",
            TaskType.DETECTION: "detect",
            TaskType.OBB: "obb",
            TaskType.SEGMENTATION: "segment",
            TaskType.ANOMALY: "anomaly",
        }
        return mapping[self]


DEFAULT_PALETTE = [
    "#22C55E",  # green
    "#EF4444",  # red
    "#3B82F6",  # blue
    "#F59E0B",  # amber
    "#A855F7",  # purple
    "#06B6D4",  # cyan
    "#EC4899",  # pink
    "#84CC16",  # lime
    "#F97316",  # orange
    "#14B8A6",  # teal
]


@dataclass
class ClassConfig:
    class_id: int
    name: str
    color: str = "#22C55E"
    border_width: int = 2
    overlay_alpha: float = 0.25  # 0.0 - 1.0
    visible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "name": self.name,
            "color": self.color,
            "border_width": int(self.border_width),
            "overlay_alpha": float(self.overlay_alpha),
            "visible": bool(self.visible),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ClassConfig":
        return cls(
            class_id=int(d.get("class_id", 0)),
            name=str(d.get("name", "class")),
            color=str(d.get("color", "#22C55E")),
            border_width=int(d.get("border_width", 2)),
            overlay_alpha=float(d.get("overlay_alpha", 0.25)),
            visible=bool(d.get("visible", True)),
        )


@dataclass
class Annotation:
    """
    Unified annotation object in pixel coordinates:
      - classification: shape_type="image", points=[]
      - detection:      shape_type="bbox",  points=[(x1, y1), (x2, y2)]
      - obb:            shape_type="obb",   points=[(x1, y1), (x2, y2), (x3, y3), (x4, y4)] (4 ordered corners)
      - segmentation:   shape_type="polygon", points=[(x1, y1), ..., (xn, yn)] (n >= 3)
      - extra:          extensible dictionary for future tasks (e.g., {"text": "..."} for OCR,
                        {"keypoints": [...]} for Pose, or custom measurement attributes)
    """
    class_id: int
    shape_type: str  # "image", "bbox", "obb", "polygon", ...
    points: List[Tuple[float, float]] = field(default_factory=list)
    confidence: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def clone(self) -> "Annotation":
        import copy
        return Annotation(
            class_id=self.class_id,
            shape_type=self.shape_type,
            points=[(float(x), float(y)) for x, y in self.points],
            confidence=self.confidence,
            extra=copy.deepcopy(self.extra),
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "class_id": int(self.class_id),
            "shape_type": self.shape_type,
            "points": [[round(float(x), 2), round(float(y), 2)] for x, y in self.points],
        }
        if self.confidence is not None:
            out["confidence"] = round(float(self.confidence), 4)
        if self.extra:
            out["extra"] = self.extra
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Annotation":
        pts = [(float(p[0]), float(p[1])) for p in d.get("points", [])]
        conf = d.get("confidence", None)
        extra = dict(d.get("extra", {}) or {})
        return cls(
            class_id=int(d.get("class_id", 0)),
            shape_type=str(d.get("shape_type", "bbox")),
            points=pts,
            confidence=float(conf) if conf is not None else None,
            extra=extra,
        )
