from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.eval_engine import EvalResult, EvalWorker, SampleEvalRecord
from core.io_utils import bgr_to_qpixmap, imread_unicode
from core.task_registry import TaskRegistry
from core.train_engine import get_available_devices, list_backends_for_task
from core.types import TaskType


class EvalTab(QWidget):
    """Tab 3: Independent Test-set Evaluation for Classification, Detection, OBB, Segmentation & Anomaly."""

    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[EvalWorker] = None
        self._last_result: Optional[EvalResult] = None
        self._displayed_samples: List[SampleEvalRecord] = []
        self._build_ui()
        self._refresh_backends()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # --- Top Config Bar ---
        cfg_box = QGroupBox("Cấu hình Đánh giá độc lập trên tập Test")
        form = QFormLayout(cfg_box)

        row1 = QHBoxLayout()
        self.cmb_task = QComboBox()
        for spec in TaskRegistry.eval_tasks():
            self.cmb_task.addItem(spec.display_name, spec.task)
        idx_det = self.cmb_task.findData(TaskType.DETECTION)
        if idx_det >= 0:
            self.cmb_task.setCurrentIndex(idx_det)
        self.cmb_task.currentIndexChanged.connect(self._refresh_backends)
        row1.addWidget(self.cmb_task, 2)

        self.cmb_backend = QComboBox()
        row1.addWidget(self.cmb_backend, 2)

        row1.addWidget(QLabel("Conf:"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.25)
        row1.addWidget(self.spin_conf)

        row1.addWidget(QLabel("IoU:"))
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.10, 0.95)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.50)
        row1.addWidget(self.spin_iou)

        self.cmb_device = QComboBox()
        for val, lbl in get_available_devices():
            self.cmb_device.addItem(lbl, val)
        row1.addWidget(self.cmb_device)
        form.addRow("Kiểu bài toán & Ngưỡng:", row1)

        m_row = QHBoxLayout()
        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText("Chọn file model (.pt cho YOLO hoặc .npz cho Anomaly)...")
        btn_m = QPushButton("Chọn Model...")
        btn_m.clicked.connect(self._browse_model)
        m_row.addWidget(self.model_edit, 1)
        m_row.addWidget(btn_m)
        form.addRow("File Model:", m_row)

        t_row = QHBoxLayout()
        self.test_edit = QLineEdit()
        self.test_edit.setPlaceholderText("Chọn thư mục tập Test (hoặc data.yaml có mục test)...")
        btn_td = QPushButton("Chọn Thư mục")
        btn_td.clicked.connect(self._browse_test_dir)
        btn_ty = QPushButton("Chọn YAML")
        btn_ty.clicked.connect(self._browse_test_yaml)
        self.btn_run = QPushButton("▶ CHẠY ĐÁNH GIÁ (TEST)")
        self.btn_run.setProperty("accent", "primary")
        self.btn_run.clicked.connect(self._run_eval)
        t_row.addWidget(self.test_edit, 1)
        t_row.addWidget(btn_td)
        t_row.addWidget(btn_ty)
        t_row.addWidget(self.btn_run)
        form.addRow("Tập Test độc lập:", t_row)

        root.addWidget(cfg_box)

        self.prog = QProgressBar()
        self.prog.setVisible(False)
        root.addWidget(self.prog)

        # --- Bottom Splitter: Left Metrics + Samples | Right CM + Image Preview ---
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left side
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)

        m_box = QGroupBox("Bảng chỉ số đánh giá (Test Metrics)")
        m_lay = QVBoxLayout(m_box)
        self.metrics_table = QTableWidget(0, 2)
        self.metrics_table.setHorizontalHeaderLabels(["Chỉ số", "Giá trị"])
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.metrics_table.setAlternatingRowColors(True)
        self.metrics_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        m_lay.addWidget(self.metrics_table)
        left_lay.addWidget(m_box, 2)

        s_box = QGroupBox("Chi tiết từng ảnh Test (phát hiện lọt lỗi / báo giả)")
        s_lay = QVBoxLayout(s_box)
        self.chk_only_err = QCheckBox("Chỉ hiển thị các ảnh đoán sai / nghi lỗi")
        self.chk_only_err.toggled.connect(self._refresh_sample_table)
        s_lay.addWidget(self.chk_only_err)

        self.sample_table = QTableWidget(0, 5)
        self.sample_table.setHorizontalHeaderLabels(["Ảnh", "Thực tế", "Dự đoán", "Score", "Ghi chú"])
        self.sample_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.sample_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.sample_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.sample_table.currentCellChanged.connect(self._on_sample_clicked)
        s_lay.addWidget(self.sample_table)
        left_lay.addWidget(s_box, 3)

        splitter.addWidget(left_w)

        # Right side: Tabs for Confusion Matrix & Sample Image Preview
        self.preview_tabs = QTabWidget()

        self.cm_label = QLabel("Chạy đánh giá để xem biểu đồ Confusion Matrix")
        self.cm_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cm_label.setStyleSheet("background: #0B0F14; color: #8B949E;")
        self.preview_tabs.addTab(self.cm_label, "📊 Confusion Matrix")

        self.img_preview_lbl = QLabel("Bấm vào một dòng trong danh sách ảnh Test để xem kết quả")
        self.img_preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_preview_lbl.setStyleSheet("background: #0B0F14; color: #8B949E;")
        self.preview_tabs.addTab(self.img_preview_lbl, "🖼 Xem ảnh kiểm thử")

        splitter.addWidget(self.preview_tabs)
        splitter.setSizes([520, 620])
        root.addWidget(splitter, 1)

    # --- External integration ---
    def set_model_and_dataset(self, task: TaskType, model_path: str, dataset_path: str = "") -> None:
        idx = self.cmb_task.findData(task)
        if idx >= 0:
            self.cmb_task.setCurrentIndex(idx)
        if model_path:
            self.model_edit.setText(model_path)
        if dataset_path:
            self.test_edit.setText(dataset_path)

    def _refresh_backends(self) -> None:
        task: TaskType = self.cmb_task.currentData()
        self.cmb_backend.clear()
        self.cmb_backend.addItem("Auto-detect Backend", None)
        for bid, bname in list_backends_for_task(task):
            self.cmb_backend.addItem(bname, bid)

    def _browse_model(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self, "Chọn Model đánh giá", "", "Models (*.pt *.npz);;All Files (*.*)"
        )
        if f:
            self.model_edit.setText(f)

    def _browse_test_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục Tập Test")
        if d:
            self.test_edit.setText(d)

    def _browse_test_yaml(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Chọn file data.yaml", "", "YAML Files (*.yaml *.yml)")
        if f:
            self.test_edit.setText(f)

    def _run_eval(self) -> None:
        model_p = self.model_edit.text().strip()
        test_p = self.test_edit.text().strip()
        if not model_p or not Path(model_p).is_file():
            QMessageBox.warning(self, "Thiếu Model", "Vui lòng chọn file model hợp lệ.")
            return
        if not test_p or not Path(test_p).exists():
            QMessageBox.warning(self, "Thiếu Tập Test", "Vui lòng chọn thư mục Test hoặc file data.yaml hợp lệ.")
            return

        task: TaskType = self.cmb_task.currentData()
        self.btn_run.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setValue(0)

        self._worker = EvalWorker(
            task=task,
            model_path=model_p,
            test_path=test_p,
            conf=float(self.spin_conf.value()),
            iou=float(self.spin_iou.value()),
            device=str(self.cmb_device.currentData()),
            backend_id=self.cmb_backend.currentData(),
        )
        self._worker.progress_signal.connect(self._on_progress)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()
        self.status_message.emit(f"Đang đánh giá {task.short_name} trên tập Test...")

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        self.prog.setMaximum(max(1, total))
        self.prog.setValue(cur)
        self.status_message.emit(msg)

    def _on_finished(self, ok: bool, msg: str, result: Optional[EvalResult]) -> None:
        self.btn_run.setEnabled(True)
        self.prog.setVisible(False)
        self.status_message.emit(msg)
        if not ok or result is None:
            QMessageBox.critical(self, "Lỗi đánh giá", msg)
            return

        self._last_result = result
        # Fill metrics table
        self.metrics_table.setRowCount(0)
        for k, v in result.metrics.items():
            r = self.metrics_table.rowCount()
            self.metrics_table.insertRow(r)
            self.metrics_table.setItem(r, 0, QTableWidgetItem(k))
            if any(x in k for x in ("Accuracy", "Precision", "Recall", "F1", "mAP", "AUROC", "Tỷ lệ")):
                val_str = f"{v * 100:.2f}%"
            elif "Số ảnh" in k:
                val_str = f"{int(round(v))}"
            else:
                val_str = f"{v:.3f}"
            item = QTableWidgetItem(val_str)
            item.setForeground(QColor("#3FB950"))
            self.metrics_table.setItem(r, 1, item)

        # Confusion Matrix image
        if result.cm_image_path and Path(result.cm_image_path).is_file():
            pm = QPixmap(result.cm_image_path)
            self.cm_label.setPixmap(pm.scaled(580, 500, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            self.preview_tabs.setCurrentIndex(0)
        else:
            self.cm_label.setText("Không có biểu đồ Confusion Matrix cho lần chạy này.")

        self._refresh_sample_table()
        QMessageBox.information(self, "Đánh giá hoàn tất", msg)

    def _refresh_sample_table(self) -> None:
        self.sample_table.setRowCount(0)
        self._displayed_samples = []
        if self._last_result is None:
            return
        only_err = self.chk_only_err.isChecked()
        for s in self._last_result.samples:
            if only_err and not s.is_error:
                continue
            self._displayed_samples.append(s)
            r = self.sample_table.rowCount()
            self.sample_table.insertRow(r)
            vals = [Path(s.image_path).name, s.true_label, s.pred_label, f"{s.confidence:.3f}", s.note]
            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                if s.is_error:
                    it.setForeground(QColor("#F85149"))
                self.sample_table.setItem(r, c_idx, it)

    def _on_sample_clicked(self, row: int, *_args) -> None:
        if row < 0 or row >= len(self._displayed_samples):
            return
        rec = self._displayed_samples[row]
        if rec.overlay_bgr is not None:
            pm = bgr_to_qpixmap(rec.overlay_bgr)
        else:
            img = imread_unicode(rec.image_path)
            pm = bgr_to_qpixmap(img) if img is not None else QPixmap()
        if not pm.isNull():
            self.img_preview_lbl.setPixmap(
                pm.scaled(600, 520, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            self.preview_tabs.setCurrentIndex(1)
