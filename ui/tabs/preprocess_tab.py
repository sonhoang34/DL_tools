from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.io_utils import collect_images, imread_unicode
from core.preprocess_engine import PreprocessBatchWorker, PreprocessConfig, apply_preprocess
from ui.widgets.canvas import LabelingCanvas


class PreprocessTab(QWidget):
    """
    Image Preprocessing Studio:
      - Load an entire folder of images
      - Real-time side-by-side preview (Original vs Processed) with Top-Bottom layout
      - Fast, lightweight industrial algorithms: Resize (Letterbox/Stretch), ROI Crop, Rotate/Flip,
        Grayscale, Auto WB, CLAHE, Gamma, Brightness/Contrast, Gaussian/Median/Bilateral Denoise,
        Unsharp Mask Sharpen, Otsu/Adaptive Threshold, Canny Edge, Morphology
      - Batch apply & save to chosen output folder + 1-click send to Label Tab
    """

    send_folder_to_label_tab = Signal(str)
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._src_dir: Optional[Path] = None
        self._image_paths: List[Path] = []
        self._cur_idx: int = -1
        self._cur_img_bgr: Optional[np.ndarray] = None
        self._last_saved_dir: str = ""
        self._worker: Optional[PreprocessBatchWorker] = None
        self._updating_preset = False

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # --- Top Toolbar (single clean compact row) ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self.btn_open = QPushButton("📂 Mở thư mục")
        self.btn_open.setProperty("accent", "primary")
        self.btn_open.clicked.connect(self._open_folder)
        top_bar.addWidget(self.btn_open)

        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(30)
        self.btn_prev.clicked.connect(self._prev_img)
        self.cmb_images = QComboBox()
        self.cmb_images.setMinimumWidth(140)
        self.cmb_images.setMaximumWidth(230)
        self.cmb_images.currentIndexChanged.connect(self._on_img_changed)
        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(30)
        self.btn_next.clicked.connect(self._next_img)
        top_bar.addWidget(self.btn_prev)
        top_bar.addWidget(self.cmb_images)
        top_bar.addWidget(self.btn_next)

        top_bar.addSpacing(8)
        top_bar.addWidget(QLabel("Preset:"))
        self.cmb_preset = QComboBox()
        self.cmb_preset.setMinimumWidth(160)
        self.cmb_preset.setMaximumWidth(280)
        self.cmb_preset.addItem("— Tùy chỉnh —", "custom")
        self.cmb_preset.addItem("Chuẩn YOLO (Resize 640×640 Letterbox)", "yolo_640")
        self.cmb_preset.addItem("Nổi lỗi bề mặt (Gray + CLAHE + Sharpen)", "surface_defect")
        self.cmb_preset.addItem("Khử nhiễu giữ biên (Bilateral + Sharpen)", "denoise_sharp")
        self.cmb_preset.addItem("Cân bằng sáng & màu (AutoWB + CLAHE)", "color_balance")
        self.cmb_preset.addItem("Nhị phân tự động (Gray + Otsu)", "otsu")
        self.cmb_preset.addItem("Tách biên (Gaussian + Canny)", "canny")
        self.cmb_preset.currentIndexChanged.connect(self._apply_preset)
        top_bar.addWidget(self.cmb_preset, 1)

        self.btn_reset = QPushButton("↺ Reset")
        self.btn_reset.clicked.connect(self._reset_defaults)
        top_bar.addWidget(self.btn_reset)

        top_bar.addStretch()

        self.btn_send_label = QPushButton("➡ Mở ở Tab Gán nhãn")
        self.btn_send_label.setProperty("accent", "warning")
        self.btn_send_label.setEnabled(False)
        self.btn_send_label.clicked.connect(self._send_to_label_tab)
        top_bar.addWidget(self.btn_send_label)

        self.btn_save_all = QPushButton("💾 ÁP DỤNG & LƯU TOÀN BỘ")
        self.btn_save_all.setProperty("accent", "success")
        self.btn_save_all.clicked.connect(self._start_batch_save)
        top_bar.addWidget(self.btn_save_all)
        root.addLayout(top_bar)

        # --- Vertical Splitter: Top = 2 Full-Width Previews | Bottom = 3-Col Controls ---
        splitter = QSplitter(Qt.Orientation.Vertical)

        # TOP PREVIEW AREA
        top_w = QWidget()
        top_lay = QVBoxLayout(top_w)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(5)

        canv_row = QHBoxLayout()
        canv_row.setSpacing(8)

        self.orig_box = QGroupBox("Ảnh gốc")
        o_lay = QVBoxLayout(self.orig_box)
        o_lay.setContentsMargins(6, 10, 6, 6)
        self.orig_canvas = LabelingCanvas(read_only=True)
        o_lay.addWidget(self.orig_canvas)

        self.proc_box = QGroupBox("Ảnh sau Tiền xử lý (Live Preview)")
        p_lay = QVBoxLayout(self.proc_box)
        p_lay.setContentsMargins(6, 10, 6, 6)
        self.proc_canvas = LabelingCanvas(read_only=True)
        p_lay.addWidget(self.proc_canvas)

        canv_row.addWidget(self.orig_box, 1)
        canv_row.addWidget(self.proc_box, 1)
        top_lay.addLayout(canv_row, 1)

        info_row = QHBoxLayout()
        self.info_lbl = QLabel("Chọn thư mục ảnh để xem trước các phép tiền xử lý theo thời gian thực.")
        self.info_lbl.setStyleSheet("color: #79C0FF; padding: 5px 10px; background: #161D26; border-radius: 4px;")
        info_row.addWidget(self.info_lbl, 1)

        self.prog = QProgressBar()
        self.prog.setFixedWidth(260)
        self.prog.setVisible(False)
        info_row.addWidget(self.prog)
        top_lay.addLayout(info_row)

        splitter.addWidget(top_w)

        # BOTTOM CONTROLS AREA (3 clean horizontal columns inside frameless scroll area so minWidth stays compact)
        bot_scroll = QScrollArea()
        bot_scroll.setWidgetResizable(True)
        bot_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        bot_w = QWidget()
        bot_lay = QHBoxLayout(bot_w)
        bot_lay.setContentsMargins(0, 4, 0, 0)
        bot_lay.setSpacing(10)

        # --- Col 1: Resize, Crop ROI, Orientation ---
        g1 = QGroupBox("1. Resize, Cắt viền & Xoay/Lật")
        f1 = QFormLayout(g1)
        f1.setContentsMargins(8, 10, 8, 8)
        f1.setSpacing(6)
        f1.setHorizontalSpacing(6)

        self.chk_resize = QCheckBox("Resize")
        self.chk_resize.setChecked(True)
        rs_row = QHBoxLayout()
        rs_row.setSpacing(4)
        self.spin_w = QSpinBox()
        self.spin_w.setRange(32, 4096)
        self.spin_w.setSingleStep(32)
        self.spin_w.setValue(640)
        self.spin_w.setPrefix("W:")
        self.spin_h = QSpinBox()
        self.spin_h.setRange(32, 4096)
        self.spin_h.setSingleStep(32)
        self.spin_h.setValue(640)
        self.spin_h.setPrefix("H:")
        rs_row.addWidget(self.spin_w)
        rs_row.addWidget(self.spin_h)
        f1.addRow(self.chk_resize, rs_row)

        self.cmb_resize_mode = QComboBox()
        self.cmb_resize_mode.addItem("Giữ tỷ lệ + Viền đen (Letterbox)", "letterbox_black")
        self.cmb_resize_mode.addItem("Giữ tỷ lệ + Viền trắng (Letterbox)", "letterbox_white")
        self.cmb_resize_mode.addItem("Kéo giãn vừa khung (Stretch)", "stretch")
        self.cmb_resize_mode.addItem("Giữ tỷ lệ (không thêm viền)", "keep_aspect_max")
        f1.addRow("Kiểu:", self.cmb_resize_mode)

        self.chk_crop = QCheckBox("Cắt ROI%")
        crop_row = QHBoxLayout()
        crop_row.setSpacing(3)
        self.spin_ct = QDoubleSpinBox(); self.spin_ct.setRange(0, 45); self.spin_ct.setDecimals(0); self.spin_ct.setPrefix("T:"); self.spin_ct.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.spin_cb = QDoubleSpinBox(); self.spin_cb.setRange(0, 45); self.spin_cb.setDecimals(0); self.spin_cb.setPrefix("B:"); self.spin_cb.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.spin_cl = QDoubleSpinBox(); self.spin_cl.setRange(0, 45); self.spin_cl.setDecimals(0); self.spin_cl.setPrefix("L:"); self.spin_cl.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.spin_cr = QDoubleSpinBox(); self.spin_cr.setRange(0, 45); self.spin_cr.setDecimals(0); self.spin_cr.setPrefix("R:"); self.spin_cr.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        for sp in (self.spin_ct, self.spin_cb, self.spin_cl, self.spin_cr):
            sp.setMinimumWidth(42)
            crop_row.addWidget(sp)
        f1.addRow(self.chk_crop, crop_row)

        ori_row = QHBoxLayout()
        ori_row.setSpacing(6)
        self.cmb_rot = QComboBox()
        for deg in (0, 90, 180, 270):
            self.cmb_rot.addItem(f"Xoay {deg}°", deg)
        self.chk_fliph = QCheckBox("Lật H")
        self.chk_flipv = QCheckBox("Lật V")
        ori_row.addWidget(self.cmb_rot, 1)
        ori_row.addWidget(self.chk_fliph)
        ori_row.addWidget(self.chk_flipv)
        f1.addRow("Hướng:", ori_row)

        # --- Col 2: Color & Illumination ---
        g2 = QGroupBox("2. Màu sắc & Cân bằng sáng")
        f2 = QFormLayout(g2)
        f2.setContentsMargins(8, 10, 8, 8)
        f2.setSpacing(6)
        f2.setHorizontalSpacing(6)

        color_row = QHBoxLayout()
        color_row.setSpacing(8)
        self.chk_gray = QCheckBox("Ảnh xám (Gray)")
        self.chk_wb = QCheckBox("Auto WB")
        color_row.addWidget(self.chk_gray)
        color_row.addWidget(self.chk_wb)
        f2.addRow("Màu:", color_row)

        self.chk_clahe = QCheckBox("CLAHE")
        cl_row = QHBoxLayout()
        cl_row.setSpacing(4)
        self.spin_clahe_clip = QDoubleSpinBox()
        self.spin_clahe_clip.setRange(0.5, 10.0)
        self.spin_clahe_clip.setSingleStep(0.5)
        self.spin_clahe_clip.setValue(2.0)
        self.spin_clahe_clip.setPrefix("Clip:")
        self.spin_clahe_grid = QSpinBox()
        self.spin_clahe_grid.setRange(2, 16)
        self.spin_clahe_grid.setValue(8)
        self.spin_clahe_grid.setPrefix("Grid:")
        cl_row.addWidget(self.spin_clahe_clip)
        cl_row.addWidget(self.spin_clahe_grid)
        f2.addRow(self.chk_clahe, cl_row)

        self.chk_gamma = QCheckBox("Gamma")
        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setRange(0.2, 3.0)
        self.spin_gamma.setSingleStep(0.1)
        self.spin_gamma.setValue(1.0)
        self.spin_gamma.setPrefix("γ = ")
        f2.addRow(self.chk_gamma, self.spin_gamma)

        self.chk_bc = QCheckBox("Sáng/TP")
        bc_row = QHBoxLayout()
        bc_row.setSpacing(4)
        self.spin_bright = QDoubleSpinBox()
        self.spin_bright.setRange(-100, 100)
        self.spin_bright.setDecimals(0)
        self.spin_bright.setValue(0)
        self.spin_bright.setPrefix("S:")
        self.spin_contrast = QDoubleSpinBox()
        self.spin_contrast.setRange(0.3, 2.5)
        self.spin_contrast.setSingleStep(0.1)
        self.spin_contrast.setValue(1.0)
        self.spin_contrast.setPrefix("x")
        bc_row.addWidget(self.spin_bright)
        bc_row.addWidget(self.spin_contrast)
        f2.addRow(self.chk_bc, bc_row)

        # --- Col 3: Filter, Edge & Save ---
        g3 = QGroupBox("3. Lọc nhiễu, Biên & Lưu")
        f3 = QFormLayout(g3)
        f3.setContentsMargins(8, 10, 8, 8)
        f3.setSpacing(6)
        f3.setHorizontalSpacing(6)

        dn_row = QHBoxLayout()
        dn_row.setSpacing(4)
        self.cmb_denoise = QComboBox()
        self.cmb_denoise.addItem("Không lọc nhiễu", "none")
        self.cmb_denoise.addItem("Gaussian Blur (mịn nhanh)", "gaussian")
        self.cmb_denoise.addItem("Median Blur (khử bụi/nhiễu hạt)", "median")
        self.cmb_denoise.addItem("Bilateral (mịn nền, giữ biên)", "bilateral")
        self.spin_dk = QSpinBox()
        self.spin_dk.setRange(3, 15)
        self.spin_dk.setSingleStep(2)
        self.spin_dk.setValue(3)
        self.spin_dk.setPrefix("k=")
        self.spin_dk.setFixedWidth(68)
        dn_row.addWidget(self.cmb_denoise, 1)
        dn_row.addWidget(self.spin_dk)
        f3.addRow("Khử nhiễu:", dn_row)

        self.chk_sharp = QCheckBox("Sharpen")
        self.spin_sharp = QDoubleSpinBox()
        self.spin_sharp.setRange(0.2, 3.0)
        self.spin_sharp.setSingleStep(0.2)
        self.spin_sharp.setValue(1.0)
        self.spin_sharp.setPrefix("Mức: ")
        f3.addRow(self.chk_sharp, self.spin_sharp)

        vo_row = QHBoxLayout()
        vo_row.setSpacing(4)
        self.cmb_vop = QComboBox()
        self.cmb_vop.addItem("Không dùng", "none")
        self.cmb_vop.addItem("Nhị phân Otsu tự động", "otsu")
        self.cmb_vop.addItem("Nhị phân thích nghi (Adaptive)", "adaptive")
        self.cmb_vop.addItem("Tách biên Canny", "canny")
        self.cmb_vop.addItem("Morphology Open (bỏ đốm)", "morph_open")
        self.cmb_vop.addItem("Morphology Close (lấp lỗ)", "morph_close")
        self.spin_c1 = QSpinBox(); self.spin_c1.setRange(5, 250); self.spin_c1.setValue(50); self.spin_c1.setPrefix("L:"); self.spin_c1.setFixedWidth(54); self.spin_c1.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.spin_c2 = QSpinBox(); self.spin_c2.setRange(10, 300); self.spin_c2.setValue(150); self.spin_c2.setPrefix("H:"); self.spin_c2.setFixedWidth(54); self.spin_c2.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        vo_row.addWidget(self.cmb_vop, 1)
        vo_row.addWidget(self.spin_c1)
        vo_row.addWidget(self.spin_c2)
        f3.addRow("Biên/Ngưỡng:", vo_row)

        save_row = QHBoxLayout()
        save_row.setSpacing(4)
        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setPlaceholderText("Chọn khi bấm Lưu...")
        btn_out = QPushButton("...")
        btn_out.setFixedWidth(30)
        btn_out.clicked.connect(self._browse_out_dir)
        self.cmb_ext = QComboBox()
        self.cmb_ext.addItem(".png", ".png")
        self.cmb_ext.addItem(".jpg", ".jpg")
        self.cmb_ext.addItem(".bmp", ".bmp")
        self.cmb_ext.setFixedWidth(64)
        save_row.addWidget(self.out_dir_edit, 1)
        save_row.addWidget(btn_out)
        save_row.addWidget(self.cmb_ext)
        f3.addRow("Định dạng:", save_row)

        bot_lay.addWidget(g1, 1)
        bot_lay.addWidget(g2, 1)
        bot_lay.addWidget(g3, 1)
        for cmb in (self.cmb_resize_mode, self.cmb_rot, self.cmb_denoise, self.cmb_vop):
            cmb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cmb.setMinimumContentsLength(6)
        for sp in (
            self.spin_w, self.spin_h, self.spin_clahe_clip, self.spin_clahe_grid,
            self.spin_gamma, self.spin_bright, self.spin_contrast, self.spin_sharp,
        ):
            sp.setMinimumWidth(68)
        bot_scroll.setWidget(bot_w)
        splitter.addWidget(bot_scroll)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([520, 250])
        root.addWidget(splitter, 1)

        # Wire live preview updates
        for chk in (
            self.chk_resize, self.chk_crop, self.chk_fliph, self.chk_flipv,
            self.chk_gray, self.chk_wb, self.chk_clahe, self.chk_gamma, self.chk_bc, self.chk_sharp,
        ):
            chk.toggled.connect(self._update_preview)
        for sp in (
            self.spin_w, self.spin_h, self.spin_ct, self.spin_cb, self.spin_cl, self.spin_cr,
            self.spin_clahe_clip, self.spin_clahe_grid, self.spin_gamma, self.spin_bright,
            self.spin_contrast, self.spin_dk, self.spin_sharp, self.spin_c1, self.spin_c2,
        ):
            sp.valueChanged.connect(self._update_preview)
        for cmb in (self.cmb_resize_mode, self.cmb_rot, self.cmb_denoise, self.cmb_vop):
            cmb.currentIndexChanged.connect(self._update_preview)

    # --- Folder & Image navigation ---
    def _open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh cần tiền xử lý")
        if not folder:
            return
        imgs = collect_images(folder, recursive=False)
        if not imgs:
            imgs = collect_images(folder, recursive=True)
        if not imgs:
            QMessageBox.information(self, "Không có ảnh", "Thư mục này không chứa file ảnh hợp lệ.")
            return

        self._src_dir = Path(folder).resolve()
        self._image_paths = imgs
        if not self.out_dir_edit.text().strip():
            self.out_dir_edit.setText(str(self._src_dir.parent / f"{self._src_dir.name}_preprocessed"))

        self.cmb_images.blockSignals(True)
        self.cmb_images.clear()
        for i, p in enumerate(imgs):
            self.cmb_images.addItem(f"[{i+1}/{len(imgs)}] {p.name}")
        self.cmb_images.blockSignals(False)
        self.cmb_images.setCurrentIndex(0)
        self._on_img_changed(0)
        self.status_message.emit(f"Tiền xử lý: đã nạp {len(imgs)} ảnh từ {folder}")

    def _on_img_changed(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._image_paths):
            return
        self._cur_idx = idx
        self._cur_img_bgr = imread_unicode(self._image_paths[idx])
        if self._cur_img_bgr is not None:
            h, w = self._cur_img_bgr.shape[:2]
            self.orig_box.setTitle(f"Ảnh gốc — {w}×{h} ({self._image_paths[idx].name})")
            self.orig_canvas.set_image_bgr(self._cur_img_bgr, [], fit=True)
            self._update_preview()
            QTimer.singleShot(20, self.orig_canvas.fit_to_view)

    def _prev_img(self) -> None:
        if self._cur_idx > 0:
            self.cmb_images.setCurrentIndex(self._cur_idx - 1)

    def _next_img(self) -> None:
        if 0 <= self._cur_idx < len(self._image_paths) - 1:
            self.cmb_images.setCurrentIndex(self._cur_idx + 1)

    def _browse_out_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu ảnh sau tiền xử lý", self.out_dir_edit.text())
        if d:
            self.out_dir_edit.setText(d)

    # --- Presets & Config ---
    def get_config(self) -> PreprocessConfig:
        return PreprocessConfig(
            crop_enabled=self.chk_crop.isChecked(),
            crop_top_pct=float(self.spin_ct.value()),
            crop_bottom_pct=float(self.spin_cb.value()),
            crop_left_pct=float(self.spin_cl.value()),
            crop_right_pct=float(self.spin_cr.value()),
            rotate_deg=int(self.cmb_rot.currentData()),
            flip_h=self.chk_fliph.isChecked(),
            flip_v=self.chk_flipv.isChecked(),
            resize_enabled=self.chk_resize.isChecked(),
            resize_w=int(self.spin_w.value()),
            resize_h=int(self.spin_h.value()),
            resize_mode=str(self.cmb_resize_mode.currentData()),
            grayscale=self.chk_gray.isChecked(),
            auto_wb=self.chk_wb.isChecked(),
            clahe_enabled=self.chk_clahe.isChecked(),
            clahe_clip=float(self.spin_clahe_clip.value()),
            clahe_grid=int(self.spin_clahe_grid.value()),
            gamma_enabled=self.chk_gamma.isChecked(),
            gamma_val=float(self.spin_gamma.value()),
            bc_enabled=self.chk_bc.isChecked(),
            brightness=float(self.spin_bright.value()),
            contrast=float(self.spin_contrast.value()),
            denoise_mode=str(self.cmb_denoise.currentData()),
            denoise_ksize=int(self.spin_dk.value()),
            sharpen_enabled=self.chk_sharp.isChecked(),
            sharpen_strength=float(self.spin_sharp.value()),
            vision_op=str(self.cmb_vop.currentData()),
            canny_low=int(self.spin_c1.value()),
            canny_high=int(self.spin_c2.value()),
            output_ext=str(self.cmb_ext.currentData()),
        )

    def _reset_defaults(self) -> None:
        self._updating_preset = True
        self.chk_resize.setChecked(True)
        self.spin_w.setValue(640)
        self.spin_h.setValue(640)
        self.cmb_resize_mode.setCurrentIndex(0)
        self.chk_crop.setChecked(False)
        for sp in (self.spin_ct, self.spin_cb, self.spin_cl, self.spin_cr):
            sp.setValue(0)
        self.cmb_rot.setCurrentIndex(0)
        self.chk_fliph.setChecked(False)
        self.chk_flipv.setChecked(False)
        self.chk_gray.setChecked(False)
        self.chk_wb.setChecked(False)
        self.chk_clahe.setChecked(False)
        self.spin_clahe_clip.setValue(2.0)
        self.spin_clahe_grid.setValue(8)
        self.chk_gamma.setChecked(False)
        self.spin_gamma.setValue(1.0)
        self.chk_bc.setChecked(False)
        self.spin_bright.setValue(0)
        self.spin_contrast.setValue(1.0)
        self.cmb_denoise.setCurrentIndex(0)
        self.spin_dk.setValue(3)
        self.chk_sharp.setChecked(False)
        self.spin_sharp.setValue(1.0)
        self.cmb_vop.setCurrentIndex(0)
        self.cmb_preset.setCurrentIndex(0)
        self._updating_preset = False
        self._update_preview()

    def _apply_preset(self) -> None:
        key = self.cmb_preset.currentData()
        if not key or key == "custom":
            return
        self._updating_preset = True
        # Reset flags first
        self.chk_gray.setChecked(False)
        self.chk_wb.setChecked(False)
        self.chk_clahe.setChecked(False)
        self.chk_gamma.setChecked(False)
        self.chk_bc.setChecked(False)
        self.chk_sharp.setChecked(False)
        self.cmb_denoise.setCurrentIndex(0)
        self.cmb_vop.setCurrentIndex(0)

        if key == "yolo_640":
            self.chk_resize.setChecked(True)
            self.spin_w.setValue(640)
            self.spin_h.setValue(640)
            self.cmb_resize_mode.setCurrentIndex(0)
        elif key == "surface_defect":
            self.chk_gray.setChecked(True)
            self.chk_clahe.setChecked(True)
            self.spin_clahe_clip.setValue(3.0)
            self.chk_sharp.setChecked(True)
            self.spin_sharp.setValue(1.2)
        elif key == "denoise_sharp":
            self.cmb_denoise.setCurrentIndex(self.cmb_denoise.findData("bilateral"))
            self.spin_dk.setValue(5)
            self.chk_sharp.setChecked(True)
            self.spin_sharp.setValue(1.0)
        elif key == "color_balance":
            self.chk_wb.setChecked(True)
            self.chk_clahe.setChecked(True)
            self.spin_clahe_clip.setValue(2.0)
        elif key == "otsu":
            self.chk_gray.setChecked(True)
            self.cmb_vop.setCurrentIndex(self.cmb_vop.findData("otsu"))
        elif key == "canny":
            self.cmb_denoise.setCurrentIndex(self.cmb_denoise.findData("gaussian"))
            self.spin_dk.setValue(3)
            self.cmb_vop.setCurrentIndex(self.cmb_vop.findData("canny"))
        self._updating_preset = False
        self._update_preview()

    def _update_preview(self) -> None:
        if self._updating_preset or self._cur_img_bgr is None:
            return
        cfg = self.get_config()
        proc, ms, steps = apply_preprocess(self._cur_img_bgr, cfg)
        ph, pw = proc.shape[:2]
        self.proc_box.setTitle(f"Ảnh sau Tiền xử lý — {pw}×{ph} ({ms:.1f} ms)")
        self.proc_canvas.set_image_bgr(proc, [], fit=True)
        pipeline_txt = " → ".join(steps) if steps else "Chưa bật phép xử lý nào (giữ nguyên ảnh gốc)"
        self.info_lbl.setText(f"Pipeline: {pipeline_txt}   |   Tốc độ: {ms:.1f} ms/ảnh")

    # --- Batch Save ---
    def _start_batch_save(self) -> None:
        if not self._image_paths or self._src_dir is None:
            QMessageBox.warning(self, "Chưa có ảnh", "Vui lòng mở thư mục ảnh trước khi lưu.")
            return

        start_dir = self.out_dir_edit.text().strip() or str(self._src_dir.parent)
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục lưu ảnh sau tiền xử lý",
            start_dir,
        )
        if not chosen:
            return

        self.out_dir_edit.setText(chosen)
        out_dir = Path(chosen).resolve()
        if out_dir == self._src_dir:
            ans = QMessageBox.question(
                self,
                "Cảnh báo ghi đè",
                "Thư mục lưu trùng với thư mục ảnh gốc. Bạn có chắc chắn muốn ghi đè không?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        self.btn_save_all.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setValue(0)
        self._worker = PreprocessBatchWorker(
            image_paths=self._image_paths,
            src_root=self._src_dir,
            out_dir=out_dir,
            cfg=self.get_config(),
        )
        self._worker.progress_signal.connect(self._on_batch_progress)
        self._worker.finished_signal.connect(self._on_batch_finished)
        self._worker.start()

    def _on_batch_progress(self, cur: int, total: int, msg: str) -> None:
        self.prog.setMaximum(max(1, total))
        self.prog.setValue(cur)
        self.status_message.emit(msg)

    def _on_batch_finished(self, ok: bool, msg: str, out_dir: str, saved_count: int) -> None:
        self.btn_save_all.setEnabled(True)
        self.prog.setVisible(False)
        self.status_message.emit(msg.replace("\n", " "))
        if ok and saved_count > 0:
            self._last_saved_dir = out_dir
            self.btn_send_label.setEnabled(True)
            QMessageBox.information(self, "Lưu ảnh tiền xử lý hoàn tất", msg)
        elif not ok:
            QMessageBox.critical(self, "Lỗi tiền xử lý", msg)

    def _send_to_label_tab(self) -> None:
        if self._last_saved_dir and Path(self._last_saved_dir).is_dir():
            self.send_folder_to_label_tab.emit(self._last_saved_dir)
