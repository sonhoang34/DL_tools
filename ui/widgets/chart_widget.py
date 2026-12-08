from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


SERIES_COLORS = [
    "#388BFD",  # blue
    "#F97316",  # orange
    "#22C55E",  # green
    "#A855F7",  # purple
    "#EC4899",  # pink
    "#06B6D4",  # cyan
]


class LiveLineChart(QWidget):
    """Lightweight industrial QPainter line chart with multiple series and Best Epoch highlight."""

    def __init__(self, title: str = "Biểu đồ", parent=None) -> None:
        super().__init__(parent)
        self.title = title
        self.epochs: List[int] = []
        self.series: Dict[str, List[float]] = {}
        self.best_epoch: int = 0
        self.setMinimumHeight(210)

    def clear(self) -> None:
        self.epochs.clear()
        self.series.clear()
        self.best_epoch = 0
        self.update()

    def set_title(self, title: str) -> None:
        self.title = title
        self.update()

    def append_point(self, epoch: int, values: Dict[str, float], best_epoch: int = 0) -> None:
        self.epochs.append(epoch)
        for k, v in values.items():
            self.series.setdefault(k, []).append(float(v))
        if best_epoch > 0:
            self.best_epoch = best_epoch
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#0D1117"))
        p.setPen(QPen(QColor("#26303D"), 1))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

        w, h = self.width(), self.height()
        ml, mr, mt, mb = 56, 20, 38, 30
        plot = QRectF(ml, mt, max(40, w - ml - mr), max(40, h - mt - mb))

        # Title
        p.setPen(QColor("#E6EDF3"))
        p.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        p.drawText(QRectF(12, 6, w - 24, 24), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)

        if not self.epochs or not self.series:
            p.setPen(QColor("#6E7F91"))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Chờ dữ liệu huấn luyện...")
            return

        # Compute Y range
        all_vals = [v for vals in self.series.values() for v in vals]
        y_min = min(all_vals)
        y_max = max(all_vals)
        if abs(y_max - y_min) < 1e-6:
            y_min -= 0.1
            y_max += 0.1
        pad = (y_max - y_min) * 0.12
        y_min = max(0.0, y_min - pad) if min(all_vals) >= 0 else y_min - pad
        y_max = y_max + pad

        # Horizontal grid
        p.setFont(QFont("Segoe UI", 8))
        for i in range(5):
            frac = i / 4.0
            y = plot.bottom() - frac * plot.height()
            val = y_min + frac * (y_max - y_min)
            p.setPen(QPen(QColor("#1F2937"), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor("#8B949E"))
            p.drawText(QRectF(4, y - 8, ml - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{val:.3f}")

        # Axes
        p.setPen(QPen(QColor("#3B4859"), 1))
        p.drawLine(plot.topLeft(), plot.bottomLeft())
        p.drawLine(plot.bottomLeft(), plot.bottomRight())

        n = len(self.epochs)
        def to_xy(idx: int, val: float) -> QPointF:
            x = plot.left() + (idx / max(1, n - 1)) * plot.width() if n > 1 else plot.center().x()
            yn = (val - y_min) / max(1e-9, (y_max - y_min))
            y = plot.bottom() - yn * plot.height()
            return QPointF(x, y)

        # Best epoch vertical line
        if self.best_epoch in self.epochs:
            bidx = self.epochs.index(self.best_epoch)
            bx = to_xy(bidx, y_min).x()
            p.setPen(QPen(QColor("#F59E0B"), 1.5, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(bx, plot.top()), QPointF(bx, plot.bottom()))
            p.setPen(QColor("#F59E0B"))
            p.drawText(QRectF(bx - 30, plot.bottom() + 2, 60, 18), Qt.AlignmentFlag.AlignCenter, f"Best #{self.best_epoch}")

        # X axis labels (first & last epoch)
        p.setPen(QColor("#8B949E"))
        p.drawText(QRectF(plot.left(), plot.bottom() + 4, 50, 18), Qt.AlignmentFlag.AlignLeft, f"Ep {self.epochs[0]}")
        if n > 1:
            p.drawText(QRectF(plot.right() - 55, plot.bottom() + 4, 55, 18), Qt.AlignmentFlag.AlignRight, f"Ep {self.epochs[-1]}")

        # Plot series + Legend
        legend_x = plot.right()
        for s_idx, (name, vals) in enumerate(self.series.items()):
            col = QColor(SERIES_COLORS[s_idx % len(SERIES_COLORS)])
            pen = QPen(col, 2.2)
            p.setPen(pen)
            path = QPainterPath()
            for i, v in enumerate(vals):
                pt = to_xy(i, v)
                if i == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
            p.drawPath(path)

            # Dots on small epoch counts
            if len(vals) <= 30:
                p.setBrush(QBrush(col))
                for i, v in enumerate(vals):
                    p.drawEllipse(to_xy(i, v), 2.8, 2.8)

            # Legend right-aligned in header
            last_v = vals[-1]
            leg_txt = f"● {name}: {last_v:.4f}"
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            tw = p.fontMetrics().horizontalAdvance(leg_txt) + 12
            legend_x -= tw
            p.setPen(col)
            p.drawText(QRectF(legend_x, 6, tw, 24), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, leg_txt)
