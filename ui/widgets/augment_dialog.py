from __future__ import annotations

from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.augmentation import AugmentConfig, apply_augmentation
from core.types import Annotation, ClassConfig, TaskType
from .canvas import LabelingCanvas


class AugmentPreviewDialog(QDialog):
    """
    Top-Bottom Layout:
      - Top (~68% height): 2 full-width side-by-side preview canvases (Original vs Augmented + labels)
      - Bottom (~32% height): 3-column parameter cards + Preview/OK/Cancel bar
    """

    def __init__(
        self,
        config: AugmentConfig,
        sample_img: Optional[np.ndarray],
        sample_anns: List[Annotation],
        classes: List[ClassConfig],
        task: TaskType,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cấu hình Augmentation & Xem trước (Preview)")
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowMinimizeButtonHint
        )
        self.resize(1360, 800)

        self._sample_img = sample_img
        self._sample_anns = [a.clone() for a in sample_anns]
        self._classes = classes
        self._task = task
        self._seed_counter = 1

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Vertical)

        # =====================================================================
        # TOP: 2 Side-by-Side Full-Width Preview Canvases
        # =====================================================================
        top_widget = QWidget()
        top_lay = QVBoxLayout(top_widget)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(6)

        canv_row = QHBoxLayout()
        canv_row.setSpacing(10)

        orig_box = QGroupBox("Ảnh gốc + Nhãn gốc")
        orig_lay = QVBoxLayout(orig_box)
        orig_lay.setContentsMargins(6, 10, 6, 6)
        self.orig_canvas = LabelingCanvas(read_only=True)
        self.orig_canvas.set_classes(classes)
        self.orig_canvas.set_task(task)
        orig_lay.addWidget(self.orig_canvas)

        aug_box = QGroupBox("Ảnh sau Augmentation + Nhãn biến đổi")
        aug_lay = QVBoxLayout(aug_box)
        aug_lay.setContentsMargins(6, 10, 6, 6)
        self.aug_canvas = LabelingCanvas(read_only=True)
        self.aug_canvas.set_classes(classes)
        self.aug_canvas.set_task(task)
        aug_lay.addWidget(self.aug_canvas)

        canv_row.addWidget(orig_box, 1)
        canv_row.addWidget(aug_box, 1)
        top_lay.addLayout(canv_row, 1)

        self.info_lbl = QLabel("Biến đổi áp dụng: —")
        self.info_lbl.setStyleSheet("color: #79C0FF; padding: 6px 10px; background: #161D26; border-radius: 4px;")
        top_lay.addWidget(self.info_lbl)

        splitter.addWidget(top_widget)

        # =====================================================================
        # BOTTOM: 3-Column Parameter Panel + Action Footer
        # =====================================================================
        bottom_widget = QWidget()
        bottom_lay = QVBoxLayout(bottom_widget)
        bottom_lay.setContentsMargins(0, 4, 0, 0)
        bottom_lay.setSpacing(8)

        params_row = QHBoxLayout()
        params_row.setSpacing(10)

        # --- Column 1: General & Flip ---
        grp_gen = QGroupBox("1. Chung & Lật ảnh")
        f1 = QFormLayout(grp_gen)
        f1.setSpacing(8)

        self.chk_enable = QCheckBox("Bật Augment khi xuất tập Train")
        self.chk_enable.setChecked(config.enabled)
        f1.addRow(self.chk_enable)

        self.spin_copies = QSpinBox()
        self.spin_copies.setRange(1, 10)
        self.spin_copies.setValue(config.copies_per_image)
        self.spin_copies.setSuffix(" ảnh thêm / ảnh gốc")
        f1.addRow("Hệ số nhân:", self.spin_copies)

        flip_row = QHBoxLayout()
        flip_row.setSpacing(14)
        self.chk_flip_h = QCheckBox("Lật ngang (Flip H)")
        self.chk_flip_h.setChecked(config.flip_h)
        self.chk_flip_v = QCheckBox("Lật dọc (Flip V)")
        self.chk_flip_v.setChecked(config.flip_v)
        flip_row.addWidget(self.chk_flip_h)
        flip_row.addWidget(self.chk_flip_v)
        flip_row.addStretch()
        f1.addRow("Lật ảnh:", flip_row)

        note = QLabel("Chỉ áp dụng lên tập TRAIN sau khi chia Train/Valid/Test để tránh rò rỉ dữ liệu.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #9FB0C3; font-size: 11px;")
        f1.addRow(note)

        # --- Column 2: Geometry (Rotate, Translate, Padding) ---
        grp_geo = QGroupBox("2. Hình học (Xoay, Dịch chuyển & Padding)")
        f2 = QFormLayout(grp_geo)
        f2.setSpacing(8)

        self.chk_rotate = QCheckBox("Xoay ảnh (Rotate)")
        self.chk_rotate.setChecked(config.rotate_enabled)
        self.spin_rotate = QDoubleSpinBox()
        self.spin_rotate.setRange(0.0, 180.0)
        self.spin_rotate.setDecimals(1)
        self.spin_rotate.setValue(config.rotate_limit)
        self.spin_rotate.setPrefix("± ")
        self.spin_rotate.setSuffix(" °")
        f2.addRow(self.chk_rotate, self.spin_rotate)

        self.chk_shift = QCheckBox("Dịch chuyển (Translate)")
        self.chk_shift.setChecked(config.translate_enabled)
        shift_row = QHBoxLayout()
        shift_row.setSpacing(8)
        self.spin_shift_x = QDoubleSpinBox()
        self.spin_shift_x.setRange(0.0, 45.0)
        self.spin_shift_x.setDecimals(0)
        self.spin_shift_x.setValue(config.translate_x_pct)
        self.spin_shift_x.setPrefix("X ± ")
        self.spin_shift_x.setSuffix(" %")
        self.spin_shift_y = QDoubleSpinBox()
        self.spin_shift_y.setRange(0.0, 45.0)
        self.spin_shift_y.setDecimals(0)
        self.spin_shift_y.setValue(config.translate_y_pct)
        self.spin_shift_y.setPrefix("Y ± ")
        self.spin_shift_y.setSuffix(" %")
        shift_row.addWidget(self.spin_shift_x)
        shift_row.addWidget(self.spin_shift_y)
        f2.addRow(self.chk_shift, shift_row)

        self.cmb_pad = QComboBox()
        self.cmb_pad.addItem("Padding đen (Black)", "black")
        self.cmb_pad.addItem("Padding trắng (White)", "white")
        self.cmb_pad.addItem("Lặp viền ảnh (Replicate)", "replicate")
        idx_pad = self.cmb_pad.findData(config.padding_mode)
        if idx_pad >= 0:
            self.cmb_pad.setCurrentIndex(idx_pad)
        f2.addRow("Kiểu chèn viền:", self.cmb_pad)

        # --- Column 3: Photometric & Noise ---
        grp_photo = QGroupBox("3. Nhiễu, Ánh sáng & Làm mờ")
        f3 = QFormLayout(grp_photo)
        f3.setSpacing(8)

        self.chk_noise = QCheckBox("Nhiễu (Noise)")
        self.chk_noise.setChecked(config.noise_enabled)
        noise_row = QHBoxLayout()
        noise_row.setSpacing(8)
        self.spin_gauss = QDoubleSpinBox()
        self.spin_gauss.setRange(0.0, 60.0)
        self.spin_gauss.setDecimals(1)
        self.spin_gauss.setValue(config.gaussian_noise_std)
        self.spin_gauss.setPrefix("Gauss σ = ")
        self.spin_sp = QDoubleSpinBox()
        self.spin_sp.setRange(0.0, 0.10)
        self.spin_sp.setSingleStep(0.005)
        self.spin_sp.setDecimals(3)
        self.spin_sp.setValue(config.salt_pepper_prob)
        self.spin_sp.setPrefix("S&P = ")
        noise_row.addWidget(self.spin_gauss)
        noise_row.addWidget(self.spin_sp)
        f3.addRow(self.chk_noise, noise_row)

        self.chk_bright = QCheckBox("Sáng / Tối")
        self.chk_bright.setChecked(config.brightness_enabled)
        self.spin_bright = QDoubleSpinBox()
        self.spin_bright.setRange(0.0, 100.0)
        self.spin_bright.setDecimals(0)
        self.spin_bright.setValue(config.brightness_limit)
        self.spin_bright.setPrefix("± ")
        f3.addRow(self.chk_bright, self.spin_bright)

        self.chk_contrast = QCheckBox("Tương phản")
        self.chk_contrast.setChecked(config.contrast_enabled)
        self.spin_contrast = QDoubleSpinBox()
        self.spin_contrast.setRange(0.0, 0.80)
        self.spin_contrast.setSingleStep(0.05)
        self.spin_contrast.setValue(config.contrast_limit)
        self.spin_contrast.setPrefix("± ")
        f3.addRow(self.chk_contrast, self.spin_contrast)

        self.chk_blur = QCheckBox("Làm mờ (Blur)")
        self.chk_blur.setChecked(config.blur_enabled)
        self.spin_blur = QSpinBox()
        self.spin_blur.setRange(3, 11)
        self.spin_blur.setSingleStep(2)
        self.spin_blur.setValue(config.blur_kernel)
        self.spin_blur.setSuffix(" px")
        f3.addRow(self.chk_blur, self.spin_blur)

        params_row.addWidget(grp_gen, 1)
        params_row.addWidget(grp_geo, 1)
        params_row.addWidget(grp_photo, 1)
        bottom_lay.addLayout(params_row, 1)

        # Action footer bar
        footer = QHBoxLayout()
        self.btn_random = QPushButton("🎲 Tạo mẫu Preview ngẫu nhiên khác")
        self.btn_random.setProperty("accent", "primary")
        self.btn_random.setMinimumHeight(34)
        self.btn_random.setMinimumWidth(250)
        self.btn_random.clicked.connect(self._run_preview)
        footer.addWidget(self.btn_random)

        footer.addStretch()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Lưu cấu hình")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty("accent", "success")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setMinimumHeight(34)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setMinimumHeight(34)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        bottom_lay.addLayout(footer)

        splitter.addWidget(bottom_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([540, 240])
        outer.addWidget(splitter, 1)

        # Connect live update triggers
        for w in [
            self.chk_rotate, self.chk_shift, self.chk_flip_h, self.chk_flip_v,
            self.chk_noise, self.chk_bright, self.chk_contrast, self.chk_blur,
        ]:
            w.toggled.connect(self._run_preview)
        for w in [
            self.spin_rotate, self.spin_shift_x, self.spin_shift_y,
            self.spin_gauss, self.spin_sp, self.spin_bright, self.spin_contrast, self.spin_blur,
        ]:
            w.valueChanged.connect(self._run_preview)
        self.cmb_pad.currentIndexChanged.connect(self._run_preview)

        if self._sample_img is not None:
            self.orig_canvas.set_image_bgr(self._sample_img, self._sample_anns, fit=True)
            self._run_preview()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self.isMaximized():
            self.showMaximized()
        QTimer.singleShot(50, self._fit_both_previews)

    def _fit_both_previews(self) -> None:
        self.orig_canvas.fit_to_view()
        self.aug_canvas.fit_to_view()

    def get_config(self) -> AugmentConfig:
        return AugmentConfig(
            enabled=self.chk_enable.isChecked(),
            copies_per_image=int(self.spin_copies.value()),
            rotate_enabled=self.chk_rotate.isChecked(),
            rotate_limit=float(self.spin_rotate.value()),
            translate_enabled=self.chk_shift.isChecked(),
            translate_x_pct=float(self.spin_shift_x.value()),
            translate_y_pct=float(self.spin_shift_y.value()),
            padding_mode=str(self.cmb_pad.currentData()),
            flip_h=self.chk_flip_h.isChecked(),
            flip_v=self.chk_flip_v.isChecked(),
            noise_enabled=self.chk_noise.isChecked(),
            gaussian_noise_std=float(self.spin_gauss.value()),
            salt_pepper_prob=float(self.spin_sp.value()),
            brightness_enabled=self.chk_bright.isChecked(),
            brightness_limit=float(self.spin_bright.value()),
            contrast_enabled=self.chk_contrast.isChecked(),
            contrast_limit=float(self.spin_contrast.value()),
            blur_enabled=self.chk_blur.isChecked(),
            blur_kernel=int(self.spin_blur.value()),
        )

    def _run_preview(self) -> None:
        if self._sample_img is None:
            self.info_lbl.setText("Chưa có ảnh mẫu trong Tab Gán nhãn để xem trước.")
            return
        self._seed_counter += 1
        cfg = self.get_config()
        rng = np.random.default_rng(self._seed_counter * 17)
        aug_img, aug_anns, summary = apply_augmentation(self._sample_img, self._sample_anns, cfg, rng)
        self.aug_canvas.set_image_bgr(aug_img, aug_anns, fit=True)
        txt = " | ".join(f"{k}: {v}" for k, v in summary.items()) if summary else "Không có biến đổi"
        self.info_lbl.setText(f"Biến đổi: {txt}  —  Số nhãn: {len(self._sample_anns)} → {len(aug_anns)}")
