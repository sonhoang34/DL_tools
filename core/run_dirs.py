"""
Single place that decides where outputs go. Layout:

    runs/
      train/    <YYYY-mm-dd_HHMM>_<task>_<run name>/   weights, plots, train_log.txt
      eval/     <YYYY-mm-dd_HHMM>_<task>_<model>/      confusion matrix, YOLO val plots, CSV
      anomaly/  <YYYY-mm-dd_HHMM>_<name>/              anomaly_model.npz (+ preprocess sidecar)

Every run gets its own time-stamped folder, so nothing is ever overwritten.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from .io_utils import get_app_dir
from .types import TaskType

TASK_CODES = {
    TaskType.CLASSIFICATION: "cls",
    TaskType.DETECTION: "det",
    TaskType.OBB: "obb",
    TaskType.SEGMENTATION: "seg",
    TaskType.ANOMALY: "anomaly",
}


def runs_root() -> Path:
    # VTDL_RUNS_DIR lets tests keep their output out of the real runs/ folder
    env = os.environ.get("VTDL_RUNS_DIR")
    return Path(env) if env else get_app_dir() / "runs"


def kind_dir(kind: str) -> Path:
    return runs_root() / kind


def _clean(label: str, max_len: int = 40) -> str:
    s = re.sub(r"[^\w\-]+", "_", label, flags=re.UNICODE).strip("_")
    return (s or "run")[:max_len]


def run_folder_name(task: TaskType, label: str) -> str:
    return f"{time.strftime('%Y-%m-%d_%H%M')}_{TASK_CODES.get(TaskType.coerce(task), 'run')}_{_clean(label)}"


def new_run_dir(kind: str, task: TaskType, label: str, create: bool = True) -> Path:
    """runs/<kind>/<time>_<task>_<label>, made unique with a numeric suffix if needed."""
    base = kind_dir(kind)
    name = run_folder_name(task, label)
    cand = base / name
    i = 2
    while cand.exists():
        cand = base / f"{name}_{i}"
        i += 1
    if create:
        cand.mkdir(parents=True, exist_ok=True)
    return cand


_RUN_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}_[a-z]+_")


def model_label(model_path: str) -> str:
    """
    Readable name for a model file: its training run name rather than 'best'
    (runs/train/2026-12-09_1430_cls_exp/weights/best.pt -> 'exp').
    """
    p = Path(model_path)
    if p.parent.name == "weights":
        name = p.parent.parent.name
    elif p.stem.lower() in ("best", "last", "best.tvcls", "last.tvcls", "anomaly_model"):
        name = p.parent.name
    else:
        name = p.stem.replace(".tvcls", "")
    return _RUN_PREFIX.sub("", name) or name


def run_dir_of_model(model_path: str) -> Path:
    p = Path(model_path)
    return p.parent.parent if p.parent.name == "weights" else p.parent
