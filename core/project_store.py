from __future__ import annotations

import copy
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

from .types import Annotation, ClassConfig, DEFAULT_PALETTE, TaskType

PROJECT_FILENAME = "_vtdl_project.json"
BACKUP_SUFFIX = ".bak"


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
        # Images the user reviewed and marked as containing no object ("ảnh trống"). They are not
        # "unlabeled": training uses them as negatives so the model learns what NOT to detect.
        self.background: Set[str] = set()
        # Per-image Undo / Redo stacks of List[Annotation]
        self._undo_stacks: Dict[str, List[List[Annotation]]] = {}
        self._redo_stacks: Dict[str, List[List[Annotation]]] = {}
        self.max_history: int = 80
        # Persistence state: save() is suppressed inside batch(); errors are reported, never swallowed
        self._batch_depth: int = 0
        self._dirty: bool = False
        self.last_save_error: Optional[str] = None
        self.last_load_warning: Optional[str] = None
        self.on_save_error: Optional[Callable[[str], None]] = None
        # False = keep everything in memory only (e.g. Auto-Label previews must not overwrite
        # an existing project file in the source folder until the user sends them to the editor)
        self.autosave: bool = True
        # Optional UI hook: when set, edits only mark the project dirty and call this (e.g. restart
        # a short timer that calls flush()), so dragging boxes never waits for a full JSON write.
        self.save_scheduler: Optional[Callable[[], None]] = None
        # Performance caches (rebuilt lazily, never persisted)
        self._key_cache: Dict[Tuple[str, str], str] = {}
        self._json_cache: Dict[str, Tuple[list, str]] = {}  # key -> (annotation list object, its JSON)

    def __getstate__(self) -> dict:
        # UI callbacks (bound Qt methods) must not be deep-copied with the store
        state = self.__dict__.copy()
        state["on_save_error"] = None
        state["save_scheduler"] = None
        return state

    # --- Key helpers ---
    def image_key(self, img_path: str | Path) -> str:
        # Path.resolve() hits the file system (~0.4 ms on Windows); with thousands of images and a
        # lookup on every edit / list refresh this dominated the UI, so keys are cached.
        cache_key = (str(img_path), str(self.root_dir))
        cached = self._key_cache.get(cache_key)
        if cached is not None:
            return cached
        p = Path(img_path).resolve()
        key = str(p)
        if self.root_dir is not None:
            try:
                key = p.relative_to(self.root_dir.resolve()).as_posix()
            except ValueError:
                pass
        self._key_cache[cache_key] = key
        return key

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
        return self.class_counts().get(class_id, 0)

    def class_counts(self) -> Dict[int, int]:
        """Annotation count per class in a single pass (cheap enough to call after every edit)."""
        counts: Dict[int, int] = {}
        for ann_list in self.annotations.values():
            for a in ann_list:
                counts[a.class_id] = counts.get(a.class_id, 0) + 1
        return counts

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
        if anns:
            self.background.discard(key)
        self._changed()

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
        if restored:
            self.background.discard(key)
        self._changed()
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
        if restored:
            self.background.discard(key)
        self._changed()
        return self.get_annotations(img_path)

    def clear_history(self) -> None:
        self._undo_stacks.clear()
        self._redo_stacks.clear()

    def is_background(self, img_path: str | Path) -> bool:
        return self.image_key(img_path) in self.background

    def set_background(self, img_path: str | Path, flag: bool = True, record_undo: bool = True) -> None:
        """Mark / unmark an image as reviewed-and-empty. Marking removes its annotations."""
        key = self.image_key(img_path)
        if flag:
            if self.annotations.get(key):
                self.set_annotations(img_path, [], record_undo=record_undo)
            self.background.add(key)
        else:
            self.background.discard(key)
        self._changed()

    def is_reviewed(self, img_path: str | Path) -> bool:
        """Labeled, or explicitly marked as containing no object."""
        key = self.image_key(img_path)
        return bool(self.annotations.get(key)) or key in self.background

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

    def _changed(self) -> None:
        if self.save_scheduler is not None and self._batch_depth == 0:
            self._dirty = True
            try:
                self.save_scheduler()
                return
            except Exception:
                pass
        self.save()

    def flush(self) -> bool:
        """Write pending changes now (call before switching project, exporting or closing)."""
        if self._dirty:
            return self.save()
        return True

    @contextmanager
    def batch(self) -> Iterator["ProjectStore"]:
        """Group many edits into a single save (e.g. Auto-Label over thousands of images)."""
        self._batch_depth += 1
        try:
            yield self
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0 and self._dirty:
                self.save()

    def _payload(self) -> dict:
        return {
            "version": 2,
            "task": self.task.value,
            "classes": [c.to_dict() for c in self.classes],
            "background": sorted(self.background),
            "annotations": {
                k: [a.to_dict() for a in v]
                for k, v in self.annotations.items()
                if v
            },
        }

    def _serialize(self) -> str:
        """
        Same JSON as json.dumps(_payload()), but each image's annotations are serialized only when
        its list changed. Every edit replaces the list object, and the cache keeps a reference to
        the list it serialized, so an identity check is a safe "unchanged" test.
        """
        parts = []
        fresh: Dict[str, Tuple[list, str]] = {}
        for k, v in self.annotations.items():
            if not v:
                continue
            cached = self._json_cache.get(k)
            if cached is not None and cached[0] is v:
                frag = cached[1]
            else:
                frag = json.dumps([a.to_dict() for a in v], ensure_ascii=False, separators=(",", ":"))
            fresh[k] = (v, frag)
            parts.append(json.dumps(k, ensure_ascii=False) + ":" + frag)
        self._json_cache = fresh
        head = json.dumps(
            {"version": 2, "task": self.task.value, "classes": [c.to_dict() for c in self.classes],
             "background": sorted(self.background)},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return head[:-1] + ',"annotations":{' + ",".join(parts) + "}}"

    def save(self) -> bool:
        """
        Atomically persist the project: write a temp file, keep the previous version as
        .bak, then rename into place. A crash mid-write can never corrupt the project file.
        Returns False (and reports via on_save_error) if writing failed.
        """
        p = self.project_file_path()
        if p is None or not self.autosave:
            return True
        if self._batch_depth > 0:
            self._dirty = True
            return True
        tmp = p.with_name(p.name + ".tmp")
        try:
            data = self._serialize()
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            if p.is_file():
                os.replace(p, p.with_name(p.name + BACKUP_SUFFIX))
            os.replace(tmp, p)
            self._dirty = False
            self.last_save_error = None
            return True
        except Exception as ex:
            self._dirty = True
            self.last_save_error = f"Không lưu được file dự án '{p}': {ex}"
            if self.on_save_error is not None:
                try:
                    self.on_save_error(self.last_save_error)
                except Exception:
                    pass
            return False

    def _read_project_file(self, p: Path) -> Optional[dict]:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def load_from_folder(
        self,
        folder: str | Path,
        image_paths: List[Path],
        default_task: Optional[TaskType] = None,
        quarantine_corrupt: bool = True,
    ) -> bool:
        """
        Load project JSON if present inside folder. Returns True if existing project found.
        If the main file is corrupt, falls back to the .bak copy; if both are unreadable the
        corrupt file is preserved under a new name (never silently overwritten) and
        last_load_warning explains what happened.
        """
        self.root_dir = Path(folder).resolve()
        self.image_paths = list(image_paths)
        self.clear_history()
        self.last_load_warning = None
        p = self.project_file_path()
        if p is not None:
            bak = p.with_name(p.name + BACKUP_SUFFIX)
            candidates = [c for c in (p, bak) if c.is_file()]
            for cand in candidates:
                data = self._read_project_file(cand)
                if data is None:
                    continue
                try:
                    task = TaskType(data.get("task", (default_task or self.task).value))
                    loaded_classes = [ClassConfig.from_dict(c) for c in data.get("classes", [])]
                    annotations = {
                        k: [Annotation.from_dict(a) for a in v]
                        for k, v in data.get("annotations", {}).items()
                    }
                    background = {str(k) for k in data.get("background", []) or []}
                except Exception:
                    continue
                self.task = task
                if loaded_classes:
                    self.classes = loaded_classes
                self.annotations = annotations
                self.background = background
                if cand == bak:
                    self.last_load_warning = (
                        f"File dự án '{p.name}' bị hỏng hoặc thiếu — đã khôi phục từ bản sao lưu '{bak.name}'."
                    )
                return True
            if candidates and quarantine_corrupt:
                # Every copy is unreadable: move the corrupt file aside so the next save cannot destroy it
                stamp = time.strftime("%Y%m%d-%H%M%S")
                kept = p.with_name(f"{p.stem}.corrupt-{stamp}{p.suffix}")
                try:
                    if p.is_file():
                        os.replace(p, kept)
                    self.last_load_warning = (
                        f"File dự án bị hỏng và không có bản sao lưu đọc được. Đã giữ lại bản lỗi tại '{kept.name}'."
                    )
                except Exception as ex:
                    self.last_load_warning = f"File dự án bị hỏng và không thể đổi tên để giữ lại: {ex}"
        if default_task is not None:
            self.task = default_task
        self.annotations = {}
        self.background = set()
        return False

    def snapshot_copy(self) -> "ProjectStore":
        return copy.deepcopy(self)
