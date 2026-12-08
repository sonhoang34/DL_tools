from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_confusion_matrix_image(
    cm: np.ndarray,
    class_names: List[str],
    out_path: Path,
    title: str = "Confusion Matrix (Test Set)",
) -> str:
    # Models can know far more classes than the test set uses (e.g. 1000 ImageNet classes):
    # draw only classes that occur in ground truth or predictions, otherwise the figure explodes.
    active = np.where((cm.sum(axis=0) + cm.sum(axis=1)) > 0)[0]
    if 0 < len(active) < len(class_names):
        cm = cm[np.ix_(active, active)]
        class_names = [class_names[i] for i in active]
    MAX_DRAWN = 60
    if len(class_names) > MAX_DRAWN:
        top = np.argsort(-(cm.sum(axis=0) + cm.sum(axis=1)))[:MAX_DRAWN]
        top.sort()
        cm = cm[np.ix_(top, top)]
        class_names = [class_names[i] for i in top]
        title = f"{title} — top {MAX_DRAWN} lớp"
    fig, ax = plt.subplots(
        figsize=(max(5.5, len(class_names) * 0.9 + 2), max(4.5, len(class_names) * 0.7 + 1.8)),
        dpi=120,
    )
    fig.patch.set_facecolor("#161B22")
    ax.set_facecolor("#161B22")
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="#E6EDF3")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E6EDF3")

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="Thực tế (Ground Truth)",
        xlabel="Dự đoán (Predicted)",
    )
    ax.title.set_color("#E6EDF3")
    ax.xaxis.label.set_color("#E6EDF3")
    ax.yaxis.label.set_color("#E6EDF3")
    ax.tick_params(colors="#E6EDF3")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if val > thresh else "#0D1117",
                fontsize=10,
                fontweight="bold",
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out_path)


def compute_prf_from_cm(cm: np.ndarray) -> Tuple[float, float, float, float]:
    """Accuracy + macro Precision/Recall/F1 over classes present in ground truth or predictions."""
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total > 0 else 0.0
    precs, recs, f1s = [], [], []
    for i in range(cm.shape[0]):
        if cm[i, :].sum() == 0 and cm[:, i].sum() == 0:
            continue  # class never seen nor predicted: must not drag the macro average to 0
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
    if not precs:
        return acc, 0.0, 0.0, 0.0
    return acc, float(np.mean(precs)), float(np.mean(recs)), float(np.mean(f1s))
