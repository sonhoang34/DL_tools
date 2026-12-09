"""
Draw evaluation results on the test image (all tasks), with QPainter so Vietnamese class names
render correctly.

Colours:  GT matched = green (dashed)   GT missed = orange (dashed, thick)
          Pred matched = blue           False alarm = red        Wrong class = purple
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap, QPolygonF

from core.backend_base import SampleEvalRecord
from core.io_utils import bgr_to_qpixmap, imread_unicode
from core.types import TaskType

C_OK = QColor("#3FB950")
C_BAD = QColor("#F85149")
C_GT = QColor("#3FB950")
C_MISSED = QColor("#F59E0B")
C_PRED = QColor("#58A6FF")
C_WRONG = QColor("#D2A8FF")

_STYLE = {
    ("gt", "match"): (C_GT, Qt.PenStyle.DashLine, 2, "GT"),
    ("gt", "wrong_cls"): (C_MISSED, Qt.PenStyle.DashLine, 2, "GT"),
    ("gt", "missed"): (C_MISSED, Qt.PenStyle.DashLine, 3, "LỌT"),
    ("pred", "match"): (C_PRED, Qt.PenStyle.SolidLine, 2, ""),
    ("pred", "false"): (C_BAD, Qt.PenStyle.SolidLine, 3, "BÁO GIẢ"),
    ("pred", "wrong_cls"): (C_WRONG, Qt.PenStyle.SolidLine, 3, "SAI LỚP"),
}


def _text_box(p: QPainter, x: float, y: float, text: str, color: QColor, bounds: QRectF, font: QFont) -> None:
    fm = QFontMetrics(font)
    w, h = fm.horizontalAdvance(text) + 8, fm.height() + 2
    x = min(max(bounds.left(), x), bounds.right() - w)
    y = y - h if y - h >= bounds.top() else y  # above the shape when there is room
    y = min(y, bounds.bottom() - h)
    p.fillRect(QRectF(x, y, w, h), color)
    p.setPen(QColor("#0D1117") if color.lightness() > 120 else QColor("#FFFFFF"))
    p.drawText(QRectF(x + 4, y, w - 4, h), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)


def render_sample(
    sample: SampleEvalRecord,
    task: TaskType,
    max_w: int,
    max_h: int,
    show_gt: bool = True,
    show_pred: bool = True,
    threshold: Optional[float] = None,
) -> QPixmap:
    """
    Preview of one test image: a header strip with the verdict, the image with ground truth and
    predictions drawn on it, and (for shape tasks) a legend strip — strips never cover the image.
    """
    if sample.overlay_bgr is not None:
        base = bgr_to_qpixmap(sample.overlay_bgr)
    else:
        img = imread_unicode(sample.image_path)
        base = bgr_to_qpixmap(img) if img is not None else QPixmap()
    if base.isNull():
        return base

    font = QFont("Segoe UI", 9)
    font.setBold(True)
    fm = QFontMetrics(font)
    line_h = fm.height() + 3

    ok = not sample.is_error
    if task == TaskType.ANOMALY:
        thr_txt = f" / ngưỡng {threshold:.4f}" if threshold is not None else ""
        lines = [f"Thực tế: {sample.true_label}    Dự đoán: {sample.pred_label}",
                 f"Score {sample.confidence:.4f}{thr_txt}    {sample.note}"]
    elif task == TaskType.CLASSIFICATION or not sample.objects:
        lines = [f"Thực tế: {sample.true_label}    Dự đoán: {sample.pred_label} ({sample.confidence:.3f})", sample.note]
    else:
        lines = [f"GT: {sample.true_label}    Dự đoán: {sample.pred_label}", sample.note]
    lines = [Path(sample.image_path).name] + [t for t in lines if t]
    header_h = line_h * len(lines) + 10
    legend_h = line_h + 8 if sample.objects else 0

    scaled = base.scaled(max(50, max_w), max(50, max_h - header_h - legend_h), Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
    k = scaled.width() / max(1, base.width())
    legend_items = [("GT", C_GT), ("Lọt", C_MISSED), ("Dự đoán", C_PRED), ("Báo giả", C_BAD), ("Sai lớp", C_WRONG)]
    legend_w = sum(fm.horizontalAdvance(t) + 26 for t, _ in legend_items) + 12 if legend_h else 0
    text_w = max(fm.horizontalAdvance(t) for t in lines) + 24
    width = max(scaled.width(), min(max_w, max(text_w, legend_w)))

    canvas = QPixmap(width, header_h + scaled.height() + legend_h)
    canvas.fill(QColor("#0B0F14"))
    p = QPainter(canvas)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setFont(font)

    # Header: verdict colour bar + text
    p.fillRect(QRectF(0, 0, width, header_h), QColor("#161B22"))
    p.fillRect(QRectF(0, 0, 6, header_h), C_OK if ok else C_BAD)
    for i, t in enumerate(lines):
        p.setPen(QColor("#8B949E") if i == 0 else QColor("#E6EDF3"))
        p.drawText(QRectF(14, 5 + i * line_h, width - 18, line_h), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), t)

    # Image + shapes
    ox = (width - scaled.width()) / 2.0
    oy = float(header_h)
    p.drawPixmap(QPointF(ox, oy), scaled)
    img_rect = QRectF(ox, oy, scaled.width(), scaled.height())
    p.save()
    p.setClipRect(img_rect)
    for obj in sample.objects:
        src = obj.get("src", "pred")
        status = obj.get("status", "match")
        if (src == "gt" and not show_gt) or (src == "pred" and not show_pred):
            continue
        color, style, pen_w, tag = _STYLE.get((src, status), (C_PRED, Qt.PenStyle.SolidLine, 2, ""))
        pts = [QPointF(ox + x * k, oy + y * k) for x, y in obj.get("points", [])]
        if not pts:
            continue
        p.setPen(QPen(color, pen_w, style))
        fill = QColor(color)
        fill.setAlpha(35 if src == "pred" else 0)
        p.setBrush(QBrush(fill))
        if obj.get("shape") == "bbox" and len(pts) == 2:
            r = QRectF(pts[0], pts[1]).normalized()
            p.drawRect(r)
        else:
            poly = QPolygonF(pts)
            p.drawPolygon(poly)
            r = poly.boundingRect()
        name = obj.get("name", "")
        conf = obj.get("conf")
        if src == "pred":
            _text_box(p, r.left(), r.top(), f"{tag + ': ' if tag else ''}{name}{f' {conf:.2f}' if conf is not None else ''}",
                      color, img_rect, font)
        elif status != "match" or not show_pred:
            # matched GT needs no text (the prediction already names it): label only what went wrong
            _text_box(p, r.left(), min(r.bottom() + line_h, img_rect.bottom()), f"{tag}: {name}", color, img_rect, font)
    p.restore()

    # Frame around the image: green = correct, red = error
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(C_OK if ok else C_BAD, 3))
    p.drawRect(img_rect.adjusted(1, 1, -1, -1))

    # Legend strip (shape tasks)
    if legend_h:
        y = oy + scaled.height() + 4
        x = 8.0
        for t, c in legend_items:
            p.fillRect(QRectF(x, y + 4, 14, line_h - 8), c)
            p.setPen(QColor("#E6EDF3"))
            p.drawText(QPointF(x + 18, y + fm.ascent() + 1), t)
            x += fm.horizontalAdvance(t) + 26
    p.end()
    return canvas
