from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .types import Annotation, ClassConfig, DEFAULT_PALETTE, TaskType

PROJECT_FILENAME = "_vtdl_project.json"


class ProjectStore:
    """
    Stores task type, classes (with color, border_width, overlay_alpha, visible),
    image list, annotations per image, and full Undo/Redo history per image.
    """

    def __init__(self) -> None:
        self.task: TaskType = TaskType.DETECTION
        self.root_dir: Optional[Path] = None
        self.image_paths: List[Path] = []
        self.classes: List[ClassConfig] = [
            ClassConfig(0, "OK", DEFAULT_PALETTE[0], 2, 0.25, True),
            ClassConfig(1, "NG", DEFAULT_PALETTE[1], 2, 0.25, True),
        ]
        # Keyed by normalized relative/absolute string key
        self.annotations: Dict[str, List[Annotation]] = {}
        # Per-image Undo / Redo stacks of List[Annotation]
        self._undo_stacks: Dict[str, List[List[Annotation]]] = {}
        self._redo_stacks: Dict[str, List[List[Annotation]]] = {}
        self.max_history: int = 80

    # --- Key helpers ---
    def image_key(self, img_path: str | Path) -> str:
        p = Path(img_path).resolve()
        if self.root_dir is not None:
            try:
                return p.relative_to(self.root_dir.resolve()).as_posix()
            except ValueError:
                pass
        return str(p)

    # --- Class management ---
    def get_class(self, class_id: int) -> Optional[ClassConfig]:
        for c in self.classes:
            if c.class_id == class_id:
                return c
        return None

    def get_class_by_name(self, name: str) -> Optional[ClassConfig]:
        for c in self.classes:
            if c.name == name:
                return c
        return None

    def next_class_id(self) -> int:
        if not self.classes:
            return 0
        return max(c.class_id for c in self.classes) + 1

    def add_class(
        self,
        name: str,
        color: Optional[str] = None,
        border_width: int = 2,
        overlay_alpha: float = 0.25,
    ) -> ClassConfig:
        name = name.strip()
        if not name:
            raise ValueError("Tên lớp không được để trống.")
        if any(c.name.lower() == name.lower() for c in self.classes):
            raise ValueError(f"Lớp '{name}' đã tồn tại.")
        cid = self.next_class_id()
        if not color:
            color = DEFAULT_PALETTE[cid % len(DEFAULT_PALETTE)]
        cfg = ClassConfig(
            class_id=cid,
            name=name,
            color=color,
            border_width=max(1, min(12, int(border_width))),
            overlay_alpha=max(0.0, min(1.0, float(overlay_alpha))),
            visible=True,
        )
        self.classes.append(cfg)
        self.save()
        return cfg

    def update_class(
        self,
        class_id: int,
        name: Optional[str] = None,
        color: Optional[str] = None,
        border_width: Optional[int] = None,
        overlay_alpha: Optional[float] = None,
        visible: Optional[bool] = None,
    ) -> ClassConfig:
        cfg = self.get_class(class_id)
        if cfg is None:
            raise KeyError(f"Không tìm thấy lớp id={class_id}")
        if name is not None:
            new_name = name.strip()
            if not new_name:
                raise ValueError("Tên lớp không được để trống.")
            if any(c.class_id != class_id and c.name.lower() == new_name.lower() for c in self.classes):
                raise ValueError(f"Tên lớp '{new_name}' đã tồn tại.")
            cfg.name = new_name
        if color is not None:
            cfg.color = color
        if border_width is not None:
            cfg.border_width = max(1, min(12, int(border_width)))
        if overlay_alpha is not None:
            cfg.overlay_alpha = max(0.0, min(1.0, float(overlay_alpha)))
        if visible is not None:
            cfg.visible = bool(visible)
        self.save()
        return cfg

    def count_annotations_for_class(self, class_id: int) -> int:
        total = 0
        for ann_list in self.annotations.values():
            total += sum(1 for a in ann_list if a.class_id == class_id)
        return total

    def delete_class(self, class_id: int, remove_annotations: bool = True) -> None:
        self.classes = [c for c in self.classes if c.class_id != class_id]
        if remove_annotations:
            for k in list(self.annotations.keys()):
                self.annotations[k] = [a for a in self.annotations[k] if a.class_id != class_id]
        self.save()

    def ensure_classes(self, names: List[str]) -> Dict[int, int]:
        """Ensure a list of class names exists and return index->class_id mapping."""
        mapping: Dict[int, int] = {}
        for idx, name in enumerate(names):
            existing = self.get_class_by_name(name)
            if existing is None:
                existing = self.add_class(name)
            mapping[idx] = existing.class_id
        return mapping

    # --- Annotation access + Undo/Redo ---
    def get_annotations(self, img_path: str | Path) -> List[Annotation]:
        key = self.image_key(img_path)
        return [a.clone() for a in self.annotations.get(key, [])]

    def set_annotations(self, img_path: str | Path, anns: List[Annotation], record_undo: bool = True) -> None:
        key = self.image_key(img_path)
        if record_undo:
            prev = [a.clone() for a in self.annotations.get(key, [])]
            stack = self._undo_stacks.setdefault(key, [])
            stack.append(prev)
            if len(stack) > self.max_history:
                stack.pop(0)
            self._redo_stacks[key] = []
        self.annotations[key] = [a.clone() for a in anns]
        self.save()

    def can_undo(self, img_path: str | Path) -> bool:
        key = self.image_key(img_path)
        return bool(self._undo_stacks.get(key))

    def can_redo(self, img_path: str | Path) -> bool:
        key = self.image_key(img_path)
        return bool(self._redo_stacks.get(key))

    def undo(self, img_path: str | Path) -> Optional[List[Annotation]]:
        key = self.image_key(img_path)
        undo_stack = self._undo_stacks.get(key)
        if not undo_stack:
            return None
        current = [a.clone() for a in self.annotations.get(key, [])]
        self._redo_stacks.setdefault(key, []).append(current)
        restored = undo_stack.pop()
        self.annotations[key] = [a.clone() for a in restored]
        self.save()
        return self.get_annotations(img_path)

    def redo(self, img_path: str | Path) -> Optional[List[Annotation]]:
        key = self.image_key(img_path)
        redo_stack = self._redo_stacks.get(key)
        if not redo_stack:
            return None
        current = [a.clone() for a in self.annotations.get(key, [])]
        self._undo_stacks.setdefault(key, []).append(current)
        restored = redo_stack.pop()
        self.annotations[key] = [a.clone() for a in restored]
        self.save()
        return self.get_annotations(img_path)

    def clear_history(self) -> None:
        self._undo_stacks.clear()
        self._redo_stacks.clear()

    def is_labeled(self, img_path: str | Path) -> bool:
        key = self.image_key(img_path)
        return len(self.annotations.get(key, [])) > 0

    def stats(self) -> Tuple[int, int, int]:
        """Return (total_images, labeled_images, total_annotations)."""
        total_imgs = len(self.image_paths)
        labeled = 0
        total_anns = 0
        for p in self.image_paths:
            anns = self.annotations.get(self.image_key(p), [])
            if anns:
                labeled += 1
                total_anns += len(anns)
        return total_imgs, labeled, total_anns

    # --- Persistence ---
    def project_file_path(self) -> Optional[Path]:
        if self.root_dir is None:
            return None
        return self.root_dir / PROJECT_FILENAME

    def save(self) -> None:
        p = self.project_file_path()
        if p is None:
            return
        try:
            payload = {
                "version": 2,
                "task": self.task.value,
                "classes": [c.to_dict() for c in self.classes],
                "annotations": {
                    k: [a.to_dict() for a in v]
                    for k, v in self.annotations.items()
                    if v
                },
            }
            p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def load_from_folder(self, folder: str | Path, image_paths: List[Path], default_task: Optional[TaskType] = None) -> bool:
        """Load project JSON if present inside folder. Returns True if existing project found."""
        self.root_dir = Path(folder).resolve()
        self.image_paths = list(image_paths)
        self.clear_history()
        p = self.project_file_path()
        if p is not None and p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                self.task = TaskType(data.get("task", (default_task or self.task).value))
                loaded_classes = [ClassConfig.from_dict(c) for c in data.get("classes", [])]
                if loaded_classes:
                    self.classes = loaded_classes
                self.annotations = {
                    k: [Annotation.from_dict(a) for a in v]
                    for k, v in data.get("annotations", {}).items()
                }
                return True
            except Exception:
                pass
        if default_task is not None:
            self.task = default_task
        self.annotations = {}
        return False

    def snapshot_copy(self) -> "ProjectStore":
        return copy.deepcopy(self)
