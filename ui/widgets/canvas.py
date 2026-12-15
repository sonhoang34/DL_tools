from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPen, QPixmap, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QWidget

from core.io_utils import bgr_to_qpixmap
from core.types import Annotation, ClassConfig, TaskType


def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _point_in_poly(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


def _obb_rotation_handle(pts: List[Tuple[float, float]], stem_len: float) -> Tuple[float, float]:
    """Handle extending outward from top edge midpoint (pts[0] -> pts[1])."""
    mx = (pts[0][0] + pts[1][0]) / 2.0
    my = (pts[0][1] + pts[1][1]) / 2.0
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    vx, vy = mx - cx, my - cy
    norm = math.hypot(vx, vy) or 1.0
    return (mx + vx / norm * stem_len, my + vy / norm * stem_len)


def _rotate_points_around(pts: List[Tuple[float, float]], cx: float, cy: float, angle_rad: float) -> List[Tuple[float, float]]:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    res = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        res.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return res


def _order_quad_points(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """
    Keep the user's 4 clicked points non-self-intersecting while preserving point 0 as start
    when already convex/simple.
    """
    if len(pts) != 4:
        return list(pts)

    def _ccw(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _segments_intersect(a, b, c, d) -> bool:
        d1, d2 = _ccw(a, b, c), _ccw(a, b, d)
        d3, d4 = _ccw(c, d, a), _ccw(c, d, b)
        return (d1 * d2 < 0) and (d3 * d4 < 0)

    p0, p1, p2, p3 = pts
    if not _segments_intersect(p0, p1, p2, p3) and not _segments_intersect(p1, p2, p3, p0):
        return [p0, p1, p2, p3]

    # Sort cyclically around centroid to eliminate bowtie crossing
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return ordered


class LabelingCanvas(QWidget):
    """
    Interactive industrial canvas supporting:
      - Classification (whole-image banner overlay)
      - Object Detection (axis-aligned BBox: draw, select, move, 4-corner resize)
      - OBB Detection (4-point click: click 4 corners, drag any corner, drag rotation handle, move)
      - Segmentation (Polygon: click vertices, double-click/Enter/close-loop to finish, drag vertices, move)
    Zoom with wheel, pan with right/middle drag.
    """

    annotations_changed = Signal(list)  # emits List[Annotation]
    selection_changed = Signal(int)  # emits selected index (-1 if none)
    cursor_moved = Signal(int, int)

    def __init__(self, parent=None, read_only: bool = False) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(200, 160)

        self.read_only = read_only
        self.empty_text = "Chưa có ảnh — Bấm 'Mở thư mục ảnh' hoặc 'Nạp Dataset'"
        self._pixmap: QPixmap = QPixmap()
        self._img_w: int = 0
        self._img_h: int = 0

        self.task: TaskType = TaskType.DETECTION
        self.active_class_id: int = 0
        self.classes_map: Dict[int, ClassConfig] = {}
        self.annotations: List[Annotation] = []
        self.selected_idx: int = -1

        # Display overrides
        self.show_labels: bool = True
        self.global_border_scale: float = 1.0
        self.global_alpha_override: Optional[float] = None  # None = use per-class overlay_alpha
        self._static_cache = None  # (key, QPixmap) of the non-changing layer during an interaction

        # View transform
        self._scale: float = 1.0
        self._offset: QPointF = QPointF(0.0, 0.0)
        self._panning: bool = False
        self._pan_start: QPointF = QPointF()

        # Interaction state
        self._mode: str = "idle"  # idle, draw_bbox, draw_obb_4pts, draw_poly, drag_vertex, move_shape, rotate_obb
        self._draw_start: Optional[Tuple[float, float]] = None
        self._draw_current: Optional[Tuple[float, float]] = None
        self._poly_points: List[Tuple[float, float]] = []
        self._obb_click_points: List[Tuple[float, float]] = []
        self._drag_vertex_idx: int = -1
        self._move_last_pt: Optional[Tuple[float, float]] = None
        self._obb_orig_pts: List[Tuple[float, float]] = []
        self._obb_rot_start_angle: float = 0.0
        self._modified_during_drag: bool = False

    # --- Public API ---
    def set_classes(self, classes: List[ClassConfig]) -> None:
        self.classes_map = {c.class_id: c for c in classes}
        self.update()

    def set_task(self, task: TaskType) -> None:
        self.task = task
        self._cancel_drawing()
        self.selected_idx = -1
        self.update()

    def set_active_class(self, class_id: int) -> None:
        self.active_class_id = class_id
        self.update()

    def set_image_bgr(self, img_bgr: Optional[np.ndarray], anns: Optional[List[Annotation]] = None, fit: bool = True) -> None:
        self._cancel_drawing()
        self.selected_idx = -1
        if img_bgr is None or img_bgr.size == 0:
            self._pixmap = QPixmap()
            self._img_w = 0
            self._img_h = 0
            self.annotations = []
            self.update()
            return
        self._pixmap = bgr_to_qpixmap(img_bgr)
        self._img_h, self._img_w = img_bgr.shape[:2]
        self.annotations = [a.clone() for a in (anns or [])]
        if fit:
            self.fit_to_view()
        self.update()

    def set_annotations(self, anns: List[Annotation]) -> None:
        self.annotations = [a.clone() for a in anns]
        if self.selected_idx >= len(self.annotations):
            self.selected_idx = -1
        self.update()

    def delete_selected(self) -> bool:
        if self.read_only:
            return False
        if 0 <= self.selected_idx < len(self.annotations):
            self.annotations.pop(self.selected_idx)
            self.selected_idx = -1
            self.selection_changed.emit(-1)
            self.annotations_changed.emit([a.clone() for a in self.annotations])
            self.update()
            return True
        return False

    def fit_to_view(self) -> None:
        if self._img_w <= 0 or self._img_h <= 0 or self.width() <= 0 or self.height() <= 0:
            return
        margin = 16
        sx = (self.width() - margin * 2) / self._img_w
        sy = (self.height() - margin * 2) / self._img_h
        self._scale = max(0.05, min(sx, sy))
        dw = self._img_w * self._scale
        dh = self._img_h * self._scale
        self._offset = QPointF((self.width() - dw) / 2.0, (self.height() - dh) / 2.0)
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._img_w > 0:
            if self.read_only or (self._scale == 1.0 and self._offset == QPointF(0.0, 0.0)):
                self.fit_to_view()

    # --- Coordinate transforms ---
    def img_to_screen(self, x: float, y: float) -> QPointF:
        return QPointF(self._offset.x() + x * self._scale, self._offset.y() + y * self._scale)

    def screen_to_img(self, pt: QPointF) -> Tuple[float, float]:
        if self._scale <= 1e-6:
            return (0.0, 0.0)
        x = (pt.x() - self._offset.x()) / self._scale
        y = (pt.y() - self._offset.y()) / self._scale
        return (x, y)

    def _clamp_img(self, x: float, y: float) -> Tuple[float, float]:
        return (max(0.0, min(float(self._img_w - 1), x)), max(0.0, min(float(self._img_h - 1), y)))

    def _cancel_drawing(self) -> None:
        self._mode = "idle"
        self._draw_start = None
        self._draw_current = None
        self._poly_points = []
        self._obb_click_points = []
        self._drag_vertex_idx = -1
        self._modified_during_drag = False

    # --- Hit testing ---
    def _hit_test(self, screen_pt: QPointF) -> Tuple[str, int, int]:
        """
        Return (hit_type, ann_idx, vertex_idx):
          hit_type in ("rotate_obb", "vertex", "inside", "none")
        """
        if self.read_only or self._img_w <= 0:
            return ("none", -1, -1)

        hit_r = 9.0
        # 1. Prioritize selected annotation handles first
        order = list(range(len(self.annotations) - 1, -1, -1))
        if 0 <= self.selected_idx < len(self.annotations):
            order.remove(self.selected_idx)
            order.insert(0, self.selected_idx)

        for idx in order:
            ann = self.annotations[idx]
            cfg = self.classes_map.get(ann.class_id)
            if cfg and not cfg.visible:
                continue

            if ann.shape_type == "obb" and len(ann.points) == 4:
                stem_img = 26.0 / max(self._scale, 0.1)
                rh = _obb_rotation_handle(ann.points, stem_img)
                rh_scr = self.img_to_screen(rh[0], rh[1])
                if math.hypot(screen_pt.x() - rh_scr.x(), screen_pt.y() - rh_scr.y()) <= hit_r + 3:
                    return ("rotate_obb", idx, -1)
                for vi, p in enumerate(ann.points):
                    ps = self.img_to_screen(p[0], p[1])
                    if math.hypot(screen_pt.x() - ps.x(), screen_pt.y() - ps.y()) <= hit_r:
                        return ("vertex", idx, vi)

            elif ann.shape_type == "bbox" and len(ann.points) == 2:
                (x1, y1), (x2, y2) = ann.points[0], ann.points[1]
                corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                for vi, p in enumerate(corners):
                    ps = self.img_to_screen(p[0], p[1])
                    if math.hypot(screen_pt.x() - ps.x(), screen_pt.y() - ps.y()) <= hit_r:
                        return ("vertex", idx, vi)

            elif ann.shape_type == "polygon" and len(ann.points) >= 3:
                for vi, p in enumerate(ann.points):
                    ps = self.img_to_screen(p[0], p[1])
                    if math.hypot(screen_pt.x() - ps.x(), screen_pt.y() - ps.y()) <= hit_r:
                        return ("vertex", idx, vi)

        # 2. Check inside shape
        ix, iy = self.screen_to_img(screen_pt)
        for idx in order:
            ann = self.annotations[idx]
            cfg = self.classes_map.get(ann.class_id)
            if cfg and not cfg.visible:
                continue
            if ann.shape_type == "bbox" and len(ann.points) == 2:
                (x1, y1), (x2, y2) = ann.points[0], ann.points[1]
                if min(x1, x2) <= ix <= max(x1, x2) and min(y1, y2) <= iy <= max(y1, y2):
                    return ("inside", idx, -1)
            elif ann.shape_type in ("obb", "polygon") and len(ann.points) >= 3:
                if _point_in_poly((ix, iy), ann.points):
                    return ("inside", idx, -1)

        return ("none", -1, -1)

    # --- Mouse & Keyboard Events ---
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._img_w <= 0:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        old_scale = self._scale
        new_scale = max(0.05, min(20.0, old_scale * factor))
        mouse_pos = event.position()
        img_pt = self.screen_to_img(mouse_pos)
        self._scale = new_scale
        self._offset = QPointF(mouse_pos.x() - img_pt[0] * new_scale, mouse_pos.y() - img_pt[1] * new_scale)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._img_w <= 0:
            return

        # Right-click: finishes polygon if drawing poly, removes last point if drawing 4-pt OBB, else pans
        if event.button() == Qt.MouseButton.RightButton:
            if self._mode == "draw_poly" and len(self._poly_points) >= 3:
                self._finish_polygon()
                return
            if self._mode == "draw_obb_4pts" and self._obb_click_points:
                self._obb_click_points.pop()
                if not self._obb_click_points:
                    self._mode = "idle"
                self.update()
                return
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() != Qt.MouseButton.LeftButton or self.read_only:
            return

        pos = event.position()
        ix, iy = self._clamp_img(*self.screen_to_img(pos))

        # Classification: clicking image assigns active class to whole image
        if self.task == TaskType.CLASSIFICATION:
            self.annotations = [Annotation(self.active_class_id, "image", [])]
            self.selected_idx = 0
            self.annotations_changed.emit([a.clone() for a in self.annotations])
            self.update()
            return

        # If currently placing 4 points for OBB
        if self._mode == "draw_obb_4pts":
            self._obb_click_points.append((ix, iy))
            if len(self._obb_click_points) >= 4:
                ordered = _order_quad_points(self._obb_click_points[:4])
                self.annotations.append(Annotation(self.active_class_id, "obb", ordered))
                self.selected_idx = len(self.annotations) - 1
                self.selection_changed.emit(self.selected_idx)
                self.annotations_changed.emit([a.clone() for a in self.annotations])
                self._cancel_drawing()
            self.update()
            return

        # If currently drawing polygon, add point or close loop
        if self._mode == "draw_poly":
            if len(self._poly_points) >= 3:
                first_scr = self.img_to_screen(*self._poly_points[0])
                if math.hypot(pos.x() - first_scr.x(), pos.y() - first_scr.y()) <= 12.0:
                    self._finish_polygon()
                    return
            self._poly_points.append((ix, iy))
            self.update()
            return

        # Check hit on existing shapes / handles
        hit_type, idx, vi = self._hit_test(pos)
        if hit_type == "rotate_obb":
            self.selected_idx = idx
            self.selection_changed.emit(idx)
            self._mode = "rotate_obb"
            self._obb_orig_pts = list(self.annotations[idx].points)
            cx = sum(p[0] for p in self._obb_orig_pts) / 4.0
            cy = sum(p[1] for p in self._obb_orig_pts) / 4.0
            self._obb_rot_start_angle = math.atan2(iy - cy, ix - cx)
            self._modified_during_drag = False
            self.update()
            return

        if hit_type == "vertex":
            self.selected_idx = idx
            self.selection_changed.emit(idx)
            self._mode = "drag_vertex"
            self._drag_vertex_idx = vi
            self._modified_during_drag = False
            self.update()
            return

        if hit_type == "inside":
            self.selected_idx = idx
            self.selection_changed.emit(idx)
            self._mode = "move_shape"
            self._move_last_pt = (ix, iy)
            self._modified_during_drag = False
            self.update()
            return

        # Otherwise start drawing new shape according to task
        self.selected_idx = -1
        self.selection_changed.emit(-1)

        if self.task == TaskType.DETECTION:
            self._mode = "draw_bbox"
            self._draw_start = (ix, iy)
            self._draw_current = (ix, iy)
        elif self.task == TaskType.OBB:
            self._mode = "draw_obb_4pts"
            self._obb_click_points = [(ix, iy)]
            self._draw_current = (ix, iy)
        elif self.task == TaskType.SEGMENTATION:
            self._mode = "draw_poly"
            self._poly_points = [(ix, iy)]
            self._draw_current = (ix, iy)
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._mode == "draw_poly":
            if len(self._poly_points) >= 3:
                self._finish_polygon()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._img_w <= 0:
            return
        pos = event.position()

        if self._panning:
            delta = pos - self._pan_start
            self._offset += delta
            self._pan_start = pos
            self.update()
            return

        ix, iy = self.screen_to_img(pos)
        self.cursor_moved.emit(int(round(ix)), int(round(iy)))
        cix, ciy = self._clamp_img(ix, iy)

        if self._mode in ("draw_bbox", "draw_obb_4pts", "draw_poly"):
            self._draw_current = (cix, ciy)
            self.update()
            return

        if self._mode == "drag_vertex" and 0 <= self.selected_idx < len(self.annotations):
            ann = self.annotations[self.selected_idx]
            if ann.shape_type == "bbox" and len(ann.points) == 2:
                (x1, y1), (x2, y2) = ann.points[0], ann.points[1]
                vi = self._drag_vertex_idx
                if vi == 0:
                    x1, y1 = cix, ciy
                elif vi == 1:
                    x2, y1 = cix, ciy
                elif vi == 2:
                    x2, y2 = cix, ciy
                elif vi == 3:
                    x1, y2 = cix, ciy
                ann.points = [(x1, y1), (x2, y2)]
                self._modified_during_drag = True
            elif ann.shape_type == "obb" and len(ann.points) == 4:
                # Allow free 4-corner adjustment directly on each clicked point
                ann.points[self._drag_vertex_idx] = (cix, ciy)
                self._modified_during_drag = True
            elif ann.shape_type == "polygon" and 0 <= self._drag_vertex_idx < len(ann.points):
                ann.points[self._drag_vertex_idx] = (cix, ciy)
                self._modified_during_drag = True
            self.update()
            return

        if self._mode == "rotate_obb" and 0 <= self.selected_idx < len(self.annotations):
            cx = sum(p[0] for p in self._obb_orig_pts) / 4.0
            cy = sum(p[1] for p in self._obb_orig_pts) / 4.0
            cur_angle = math.atan2(cix - cx, -(ciy - cy))  # or standard atan2
            cur_a = math.atan2(ciy - cy, cix - cx)
            delta = cur_a - self._obb_rot_start_angle
            self.annotations[self.selected_idx].points = _rotate_points_around(self._obb_orig_pts, cx, cy, delta)
            self._modified_during_drag = True
            self.update()
            return

        if self._mode == "move_shape" and 0 <= self.selected_idx < len(self.annotations) and self._move_last_pt:
            dx = cix - self._move_last_pt[0]
            dy = ciy - self._move_last_pt[1]
            ann = self.annotations[self.selected_idx]
            ann.points = [self._clamp_img(p[0] + dx, p[1] + dy) for p in ann.points]
            self._move_last_pt = (cix, ciy)
            self._modified_during_drag = True
            self.update()
            return

        # Hover cursor feedback
        hit_type, _, _ = self._hit_test(pos)
        if hit_type in ("vertex", "rotate_obb"):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        elif hit_type == "inside":
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor if not self.read_only else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning and event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self._mode == "draw_bbox" and self._draw_start and self._draw_current:
            x1, y1 = self._draw_start
            x2, y2 = self._draw_current
            nx1, nx2 = min(x1, x2), max(x1, x2)
            ny1, ny2 = min(y1, y2), max(y1, y2)
            if (nx2 - nx1) >= 4 and (ny2 - ny1) >= 4:
                self.annotations.append(Annotation(self.active_class_id, "bbox", [(nx1, ny1), (nx2, ny2)]))
                self.selected_idx = len(self.annotations) - 1
                self.selection_changed.emit(self.selected_idx)
                self.annotations_changed.emit([a.clone() for a in self.annotations])
            self._cancel_drawing()
            self.update()
            return

        if self._mode == "draw_obb" and self._draw_start and self._draw_current:
            x1, y1 = self._draw_start
            x2, y2 = self._draw_current
            nx1, nx2 = min(x1, x2), max(x1, x2)
            ny1, ny2 = min(y1, y2), max(y1, y2)
            if (nx2 - nx1) >= 6 and (ny2 - ny1) >= 6:
                pts = [(nx1, ny1), (nx2, ny1), (nx2, ny2), (nx1, ny2)]
                self.annotations.append(Annotation(self.active_class_id, "obb", pts))
                self.selected_idx = len(self.annotations) - 1
                self.selection_changed.emit(self.selected_idx)
                self.annotations_changed.emit([a.clone() for a in self.annotations])
            self._cancel_drawing()
            self.update()
            return

        if self._mode in ("drag_vertex", "move_shape", "rotate_obb"):
            if self._modified_during_drag:
                # Normalize bbox ordering
                if 0 <= self.selected_idx < len(self.annotations):
                    a = self.annotations[self.selected_idx]
                    if a.shape_type == "bbox" and len(a.points) == 2:
                        (x1, y1), (x2, y2) = a.points[0], a.points[1]
                        a.points = [(min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))]
                self.annotations_changed.emit([a.clone() for a in self.annotations])
            self._mode = "idle"
            self._drag_vertex_idx = -1
            self._modified_during_drag = False
            self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._cancel_drawing()
            self.update()
        elif event.key() == Qt.Key.Key_Backspace:
            if self._mode == "draw_obb_4pts" and self._obb_click_points:
                self._obb_click_points.pop()
                if not self._obb_click_points:
                    self._mode = "idle"
                self.update()
            elif self._mode == "draw_poly" and self._poly_points:
                self._poly_points.pop()
                if not self._poly_points:
                    self._mode = "idle"
                self.update()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._mode == "draw_poly":
            if len(self._poly_points) >= 3:
                self._finish_polygon()
        elif event.key() == Qt.Key.Key_Delete:
            self.delete_selected()
        elif event.key() == Qt.Key.Key_F:
            self.fit_to_view()
        else:
            super().keyPressEvent(event)

    def _finish_polygon(self) -> None:
        if len(self._poly_points) >= 3:
            self.annotations.append(Annotation(self.active_class_id, "polygon", list(self._poly_points)))
            self.selected_idx = len(self.annotations) - 1
            self.selection_changed.emit(self.selected_idx)
            self.annotations_changed.emit([a.clone() for a in self.annotations])
        self._cancel_drawing()
        self.update()

    # --- Painting ---
    _INTERACTIVE_MODES = ("draw_bbox", "draw_obb_4pts", "draw_poly", "drag_vertex", "move_shape", "rotate_obb")

    def _static_layer(self, target_rect: QRectF, skip_idx: int) -> QPixmap:
        """Image + every annotation except skip_idx, rendered once per interaction (re-made on zoom/pan/resize)."""
        key = (self.width(), self.height(), round(self._scale, 6), round(self._offset.x(), 2),
               round(self._offset.y(), 2), skip_idx, len(self.annotations), id(self._pixmap))
        if self._static_cache is not None and self._static_cache[0] == key:
            return self._static_cache[1]
        dpr = self.devicePixelRatioF()
        layer = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
        layer.setDevicePixelRatio(dpr)
        layer.fill(QColor("#0B0F14"))
        lp = QPainter(layer)
        lp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        lp.drawPixmap(target_rect, self._pixmap, QRectF(self._pixmap.rect()))
        self._paint_annotations(lp, target_rect, skip_idx=skip_idx)
        lp.end()
        self._static_cache = (key, layer)
        return layer

    def _paint_annotations(self, p: QPainter, target_rect: QRectF, skip_idx: int = -1, only_idx: Optional[int] = None) -> None:
        for idx, ann in enumerate(self.annotations):
            if idx == skip_idx or (only_idx is not None and idx != only_idx):
                continue
            cfg = self.classes_map.get(ann.class_id)
            if cfg is not None and not cfg.visible:
                continue
            color_hex = cfg.color if cfg else "#22C55E"
            cname = cfg.name if cfg else f"class_{ann.class_id}"
            bw = int(round((cfg.border_width if cfg else 2) * self.global_border_scale))
            alpha = self.global_alpha_override if self.global_alpha_override is not None else (cfg.overlay_alpha if cfg else 0.25)

            base_col = QColor(color_hex)
            fill_col = QColor(base_col)
            fill_col.setAlphaF(max(0.0, min(1.0, alpha)))
            is_sel = (idx == self.selected_idx)

            pen = QPen(QColor("#FFFFFF") if is_sel else base_col, max(1, bw + (1 if is_sel else 0)))
            p.setPen(pen)
            p.setBrush(QBrush(fill_col))

            label_txt = cname if ann.confidence is None else f"{cname} {ann.confidence:.2f}"

            if ann.shape_type == "image":
                # Draw whole-image subtle tint & top-left badge
                p.setPen(QPen(base_col, max(2, bw)))
                p.drawRect(target_rect)
                badge_rect = QRectF(target_rect.left() + 10, target_rect.top() + 10, max(160, len(label_txt) * 11 + 24), 34)
                p.setBrush(QBrush(base_col))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(badge_rect, 6, 6)
                p.setPen(QColor("#FFFFFF"))
                p.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
                p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, f"CLASS: {label_txt}")

            elif ann.shape_type == "bbox" and len(ann.points) == 2:
                p1 = self.img_to_screen(*ann.points[0])
                p2 = self.img_to_screen(*ann.points[1])
                rect = QRectF(p1, p2).normalized()
                p.drawRect(rect)
                if self.show_labels:
                    self._draw_label_tag(p, rect.topLeft(), label_txt, base_col)
                if is_sel and not self.read_only:
                    for c_pt in (rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()):
                        self._draw_handle(p, c_pt, base_col)

            elif ann.shape_type == "obb" and len(ann.points) == 4:
                scr_pts = [self.img_to_screen(x, y) for x, y in ann.points]
                p.drawPolygon(QPolygonF(scr_pts))
                # Draw direction arrow from center to top-edge midpoint
                cx = sum(pt.x() for pt in scr_pts) / 4.0
                cy = sum(pt.y() for pt in scr_pts) / 4.0
                tmx = (scr_pts[0].x() + scr_pts[1].x()) / 2.0
                tmy = (scr_pts[0].y() + scr_pts[1].y()) / 2.0
                p.setPen(QPen(base_col, 2, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(cx, cy), QPointF(tmx, tmy))

                # Angle in degrees
                ang_deg = math.degrees(math.atan2(ann.points[1][1] - ann.points[0][1], ann.points[1][0] - ann.points[0][0]))
                if self.show_labels:
                    self._draw_label_tag(p, scr_pts[0], f"{label_txt} ({ang_deg:+.0f}°)", base_col)
                if is_sel and not self.read_only:
                    for pt in scr_pts:
                        self._draw_handle(p, pt, base_col)
                    stem_img = 26.0 / max(self._scale, 0.1)
                    rh = self.img_to_screen(*_obb_rotation_handle(ann.points, stem_img))
                    p.setPen(QPen(QColor("#F59E0B"), 2))
                    p.drawLine(QPointF(tmx, tmy), rh)
                    self._draw_handle(p, rh, QColor("#F59E0B"), radius=6.0)

            elif ann.shape_type == "polygon" and len(ann.points) >= 3:
                scr_pts = [self.img_to_screen(x, y) for x, y in ann.points]
                p.drawPolygon(QPolygonF(scr_pts))
                if self.show_labels:
                    self._draw_label_tag(p, scr_pts[0], label_txt, base_col)
                if is_sel and not self.read_only:
                    for pt in scr_pts:
                        self._draw_handle(p, pt, base_col)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#0B0F14"))

        if self._pixmap.isNull():
            p.setPen(QColor("#6E7F91"))
            p.setFont(QFont("Segoe UI", 12))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty_text)
            return

        # Draw image + annotations. While the user is drawing or dragging, everything that does
        # not change (image + all other annotations) comes from a cached layer, so each mouse
        # move only repaints the shape being edited instead of every object on the image.
        target_rect = QRectF(self._offset.x(), self._offset.y(), self._img_w * self._scale, self._img_h * self._scale)
        if self._mode in self._INTERACTIVE_MODES:
            skip_idx = self.selected_idx if 0 <= self.selected_idx < len(self.annotations) else -1
            p.drawPixmap(0, 0, self._static_layer(target_rect, skip_idx))
            if skip_idx >= 0:
                self._paint_annotations(p, target_rect, only_idx=skip_idx)
        else:
            self._static_cache = None
            p.drawPixmap(target_rect, self._pixmap, QRectF(self._pixmap.rect()))
            # The selected shape is always drawn last (on top), exactly as during dragging
            sel = self.selected_idx if 0 <= self.selected_idx < len(self.annotations) else -1
            self._paint_annotations(p, target_rect, skip_idx=sel)
            if sel >= 0:
                self._paint_annotations(p, target_rect, only_idx=sel)

        # Draw active draft shape
        if self._mode == "draw_bbox" and self._draw_start and self._draw_current:
            cfg = self.classes_map.get(self.active_class_id)
            col = QColor(cfg.color if cfg else "#388BFD")
            p.setPen(QPen(col, 2, Qt.PenStyle.DashLine))
            fill = QColor(col)
            fill.setAlphaF(0.20)
            p.setBrush(QBrush(fill))
            r = QRectF(self.img_to_screen(*self._draw_start), self.img_to_screen(*self._draw_current)).normalized()
            p.drawRect(r)

        elif self._mode == "draw_obb_4pts" and self._obb_click_points:
            cfg = self.classes_map.get(self.active_class_id)
            col = QColor(cfg.color if cfg else "#388BFD")
            scr_pts = [self.img_to_screen(x, y) for x, y in self._obb_click_points]
            preview_pts = list(scr_pts)
            if self._draw_current:
                preview_pts.append(self.img_to_screen(*self._draw_current))

            # Translucent preview fill once 3+ points (including cursor) exist
            if len(preview_pts) >= 3:
                fill = QColor(col)
                fill.setAlphaF(0.18)
                p.setBrush(QBrush(fill))
                p.setPen(QPen(col, 1.5, Qt.PenStyle.DashLine))
                p.drawPolygon(QPolygonF(preview_pts))

            # Solid confirmed edges
            p.setPen(QPen(col, 2.2, Qt.PenStyle.SolidLine))
            for i in range(len(scr_pts) - 1):
                p.drawLine(scr_pts[i], scr_pts[i + 1])

            # Dashed line to cursor (and closing preview to point 1 when placing point 4)
            if self._draw_current:
                cur_scr = self.img_to_screen(*self._draw_current)
                p.setPen(QPen(col, 1.6, Qt.PenStyle.DashLine))
                p.drawLine(scr_pts[-1], cur_scr)
                if len(scr_pts) == 3:
                    p.drawLine(cur_scr, scr_pts[0])

            # Numbered handles 1..3
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            for i, pt in enumerate(scr_pts):
                self._draw_handle(p, pt, QColor("#F59E0B") if i == 0 else col, radius=5.5)
                p.setPen(QColor("#FFFFFF"))
                p.drawText(QPointF(pt.x() + 7, pt.y() - 6), f"P{i+1}")

            # Live step hint near cursor
            if self._draw_current:
                cur_scr = self.img_to_screen(*self._draw_current)
                p.setPen(QColor("#F59E0B"))
                p.drawText(QPointF(cur_scr.x() + 10, cur_scr.y() - 8), f"Chấm P{len(scr_pts)+1}/4")

        elif self._mode == "draw_poly" and self._poly_points:
            cfg = self.classes_map.get(self.active_class_id)
            col = QColor(cfg.color if cfg else "#388BFD")
            p.setPen(QPen(col, 2, Qt.PenStyle.SolidLine))
            scr_pts = [self.img_to_screen(x, y) for x, y in self._poly_points]
            for i in range(len(scr_pts) - 1):
                p.drawLine(scr_pts[i], scr_pts[i + 1])
            if self._draw_current:
                p.setPen(QPen(col, 1.5, Qt.PenStyle.DashLine))
                p.drawLine(scr_pts[-1], self.img_to_screen(*self._draw_current))
            for i, pt in enumerate(scr_pts):
                self._draw_handle(p, pt, QColor("#F59E0B") if i == 0 else col, radius=5.0 if i == 0 else 4.0)

    def _draw_handle(self, p: QPainter, pt: QPointF, color: QColor, radius: float = 4.5) -> None:
        p.setBrush(QBrush(QColor("#FFFFFF")))
        p.setPen(QPen(color, 2))
        p.drawEllipse(pt, radius, radius)

    def _draw_label_tag(self, p: QPainter, anchor: QPointF, text: str, color: QColor) -> None:
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text) + 10
        th = fm.height() + 4
        rect = QRectF(anchor.x(), max(2.0, anchor.y() - th - 2), tw, th)
        p.setBrush(QBrush(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(rect, 3, 3)
        p.setPen(QColor("#FFFFFF"))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
