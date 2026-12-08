from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from core.types import ClassConfig


class ClassEditDialog(QDialog):
    """Dialog to add or edit a class: name, color, border width, overlay transparency."""

    def __init__(self, existing: Optional[ClassConfig] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sửa lớp (Edit Class)" if existing else "Thêm lớp mới (Add Class)")
        self.setMinimumWidth(380)

        self._color_hex = existing.color if existing else "#22C55E"

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.name_edit = QLineEdit(existing.name if existing else "")
        self.name_edit.setPlaceholderText("VD: scratch, crack, OK, NG...")
        form.addRow("Tên lớp (Class Name):", self.name_edit)

        # Color picker row
        color_row = QHBoxLayout()
        self.color_preview = QLabel()
        self.color_preview.setFixedSize(48, 26)
        self.color_hex_lbl = QLabel(self._color_hex)
        self.btn_pick_color = QPushButton("Chọn màu...")
        self.btn_pick_color.clicked.connect(self._pick_color)
        color_row.addWidget(self.color_preview)
        color_row.addWidget(self.color_hex_lbl)
        color_row.addWidget(self.btn_pick_color)
        color_row.addStretch()
        form.addRow("Màu sắc:", color_row)

        # Border width
        self.border_spin = QSpinBox()
        self.border_spin.setRange(1, 12)
        self.border_spin.setValue(existing.border_width if existing else 2)
        self.border_spin.setSuffix(" px")
        form.addRow("Độ dày viền:", self.border_spin)

        # Overlay opacity (0 - 100%)
        alpha_row = QHBoxLayout()
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(0, 100)
        init_pct = int(round((existing.overlay_alpha if existing else 0.25) * 100))
        self.alpha_slider.setValue(init_pct)
        self.alpha_val_lbl = QLabel(f"{init_pct}%")
        self.alpha_val_lbl.setFixedWidth(40)
        self.alpha_slider.valueChanged.connect(lambda v: self.alpha_val_lbl.setText(f"{v}%"))
        alpha_row.addWidget(self.alpha_slider)
        alpha_row.addWidget(self.alpha_val_lbl)
        form.addRow("Độ trong suốt overlay:", alpha_row)

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._refresh_color_preview()

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self._color_hex), self, "Chọn màu cho lớp")
        if c.isValid():
            self._color_hex = c.name().upper()
            self._refresh_color_preview()

    def _refresh_color_preview(self) -> None:
        self.color_preview.setStyleSheet(
            f"background-color: {self._color_hex}; border: 1px solid #E6EDF3; border-radius: 4px;"
        )
        self.color_hex_lbl.setText(self._color_hex)

    def get_values(self) -> tuple[str, str, int, float]:
        return (
            self.name_edit.text().strip(),
            self._color_hex,
            int(self.border_spin.value()),
            float(self.alpha_slider.value()) / 100.0,
        )
