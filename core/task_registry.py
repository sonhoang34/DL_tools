from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .types import TaskType


@dataclass(frozen=True)
class TaskSpec:
    """
    Single source of truth describing a vision task's UI behavior, labeling shape,
    supported export formats, default training size, and metric chart titles.
    """
    task: TaskType
    display_name: str
    short_name: str
    canvas_shape: str  # "image", "bbox", "obb", "polygon", "none"
    canvas_hint: str
    export_formats: List[Tuple[str, str]]  # [(label, format_key), ...]
    default_imgsz: int = 640
    metric_chart_title: str = "Chỉ số đánh giá (Valid)"
    supports_labeling: bool = True
    supports_train_tab: bool = True
    supports_eval_tab: bool = True
    supports_autolabel: bool = True


class TaskRegistry:
    """Central registry for all supported vision tasks."""

    _specs: Dict[TaskType, TaskSpec] = {}

    @classmethod
    def register(cls, spec: TaskSpec) -> None:
        cls._specs[spec.task] = spec

    @classmethod
    def get(cls, task: TaskType) -> TaskSpec:
        t = TaskType.coerce(task)
        if t not in cls._specs:
            raise KeyError(f"Task '{t}' chưa được đăng ký trong TaskRegistry.")
        return cls._specs[t]

    @classmethod
    def all_specs(cls) -> List[TaskSpec]:
        return list(cls._specs.values())

    @classmethod
    def labeling_tasks(cls) -> List[TaskSpec]:
        return [s for s in cls._specs.values() if s.supports_labeling]

    @classmethod
    def train_tasks(cls) -> List[TaskSpec]:
        return [s for s in cls._specs.values() if s.supports_train_tab]

    @classmethod
    def eval_tasks(cls) -> List[TaskSpec]:
        return [s for s in cls._specs.values() if s.supports_eval_tab]

    @classmethod
    def autolabel_tasks(cls) -> List[TaskSpec]:
        return [s for s in cls._specs.values() if s.supports_autolabel]


def register_default_tasks() -> None:
    TaskRegistry.register(
        TaskSpec(
            task=TaskType.CLASSIFICATION,
            display_name="Classification (Phân loại cả ảnh)",
            short_name="Classification",
            canvas_shape="image",
            canvas_hint="Chế độ Classification: Chọn lớp bên phải rồi bấm chuột trái lên ảnh (hoặc phím 1-9) để gán nhãn cả ảnh.",
            export_formats=[
                ("Classification Folder (train/val/test/<class>)", "cls_folder"),
            ],
            default_imgsz=224,
            metric_chart_title="Chỉ số Classification (Valid): Top-1 Acc, F1-Score",
        )
    )
    TaskRegistry.register(
        TaskSpec(
            task=TaskType.DETECTION,
            display_name="Object Detection (Box)",
            short_name="Object Detection",
            canvas_shape="bbox",
            canvas_hint="Chế độ Object Detection: Kéo chuột trái vẽ khung Box. Kéo 4 góc để chỉnh, Delete xóa khung.",
            export_formats=[
                ("YOLO Format (images/ + labels/ + data.yaml)", "yolo"),
                ("COCO JSON Format (_annotations.coco.json)", "coco"),
            ],
            default_imgsz=640,
            metric_chart_title="Chỉ số Object Detection (Valid): mAP@50, mAP@50-95, F1-Score",
        )
    )
    TaskRegistry.register(
        TaskSpec(
            task=TaskType.OBB,
            display_name="OBB Detection (Chấm 4 điểm)",
            short_name="OBB Detection",
            canvas_shape="obb",
            canvas_hint="Chế độ OBB (Chấm 4 điểm): Click lần lượt 4 góc (P1→P4) của vật thể (Chuột phải/Backspace lùi 1 điểm, Esc hủy). Chọn khung để kéo từng góc hoặc xoay.",
            export_formats=[
                ("YOLO OBB Format (images/ + labels/ + data.yaml)", "yolo"),
                ("COCO JSON Format (+ obb_points)", "coco"),
            ],
            default_imgsz=640,
            metric_chart_title="Chỉ số OBB Detection (Valid): mAP@50, mAP@50-95, F1-Score",
        )
    )
    TaskRegistry.register(
        TaskSpec(
            task=TaskType.SEGMENTATION,
            display_name="Segmentation (Polygon)",
            short_name="Segmentation",
            canvas_shape="polygon",
            canvas_hint="Chế độ Segmentation (Polygon): Click chuột trái từng đỉnh, nhấp đúp / chuột phải / Enter để khép kín vùng.",
            export_formats=[
                ("YOLO Segmentation Format (images/ + labels/ + data.yaml)", "yolo"),
                ("COCO JSON Format (polygon segmentation)", "coco"),
            ],
            default_imgsz=640,
            metric_chart_title="Chỉ số Segmentation (Valid): Mask mAP@50, Mask mAP@50-95, F1-Score",
        )
    )
    TaskRegistry.register(
        TaskSpec(
            task=TaskType.ANOMALY,
            display_name="Anomaly Detection (Bất thường)",
            short_name="Anomaly Detection",
            canvas_shape="none",
            canvas_hint="Chế độ Anomaly Detection: Học đặc trưng trên tập ảnh OK và đánh giá AUROC trên tập Test (OK/NG).",
            export_formats=[],
            default_imgsz=224,
            metric_chart_title="Chỉ số Anomaly Detection: AUROC, F1-Score",
            supports_labeling=False,
            supports_train_tab=False,
            supports_eval_tab=True,
            supports_autolabel=False,
        )
    )


register_default_tasks()
