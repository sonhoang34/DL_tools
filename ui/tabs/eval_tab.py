from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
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

from core.anomaly_engine import AnomalyDetector
from core.backends.anomaly_backend import anomaly_threshold_suggestions, apply_anomaly_threshold
from core.eval_engine import EvalResult, EvalWorker, SampleEvalRecord, format_metric, write_eval_csv
from core.task_registry import TaskRegistry
from core.train_engine import get_available_devices, list_backends_for_task
from core.types import TaskType
from ui.widgets.eval_overlay import render_sample


class EvalTab(QWidget):
    """Tab 3: Independent Test-set Evaluation for Classification, Detection, OBB, Segmentation & Anomaly."""

    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[EvalWorker] = None
        self._last_result: Optional[EvalResult] = None
        self._last_model_path: str = ""
        self._model_threshold: Optional[float] = None
        self._displayed_samples: List[SampleEvalRecord] = []
        self._current_sample: Optional[SampleEvalRecord] = None
        self._thr_timer = QTimer(self)
        self._thr_timer.setSingleShot(True)
        self._thr_timer.setInterval(250)
        self._thr_timer.timeout.connect(self._apply_threshold_now)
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

        # Anomaly what-if threshold (re-decides OK/NG from stored scores, no re-run needed)
        self.thr_box = QGroupBox("Ngưỡng quyết định Anomaly (chỉnh để xem ngay lọt lỗi / báo giả)")
        thr_grid = QGridLayout(self.thr_box)
        self.spin_thr = QDoubleSpinBox()
        self.spin_thr.setDecimals(4)
        self.spin_thr.setRange(0.0, 2.0)
        self.spin_thr.setSingleStep(0.005)
        self.spin_thr.valueChanged.connect(lambda _v: self._thr_timer.start())
        thr_grid.addWidget(QLabel("Ngưỡng:"), 0, 0)
        thr_grid.addWidget(self.spin_thr, 0, 1)
        self.btn_thr_zero_escape = QPushButton("0% lọt lỗi")
        self.btn_thr_zero_escape.setToolTip("Ngưỡng cao nhất mà vẫn bắt được MỌI ảnh NG trong tập Test")
        self.btn_thr_zero_escape.clicked.connect(lambda: self._set_suggested_threshold("zero_escape"))
        self.btn_thr_best_f1 = QPushButton("Tối ưu F1")
        self.btn_thr_best_f1.clicked.connect(lambda: self._set_suggested_threshold("best_f1"))
        self.btn_thr_reset = QPushButton("Ngưỡng của model")
        self.btn_thr_reset.clicked.connect(self._reset_threshold)
        self.btn_thr_save = QPushButton("💾 Lưu vào model")
        self.btn_thr_save.setToolTip("Ghi ngưỡng đang chọn vào file .npz — Tab Anomaly và các lần đánh giá sau sẽ dùng ngưỡng này")
        self.btn_thr_save.clicked.connect(self._save_threshold_to_model)
        thr_grid.addWidget(self.btn_thr_zero_escape, 0, 2)
        thr_grid.addWidget(self.btn_thr_best_f1, 0, 3)
        thr_grid.addWidget(self.btn_thr_reset, 1, 2)
        thr_grid.addWidget(self.btn_thr_save, 1, 3)
        thr_grid.setColumnStretch(1, 1)
        self.thr_box.setVisible(False)
        left_lay.addWidget(m_box, 2)
        left_lay.addWidget(self.thr_box)

        s_box = QGroupBox("Chi tiết từng ảnh Test (phát hiện lọt lỗi / báo giả)")
        s_lay = QVBoxLayout(s_box)
        self.chk_only_err = QCheckBox("Chỉ hiển thị các ảnh đoán sai / nghi lỗi")
        self.chk_only_err.toggled.connect(self._refresh_sample_table)
        err_row = QHBoxLayout()
        err_row.addWidget(self.chk_only_err, 1)
        self.btn_export_csv = QPushButton("💾 Xuất CSV")
        self.btn_export_csv.setToolTip("Lưu bảng chỉ số và kết quả từng ảnh ra CSV (mở được bằng Excel)")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_csv.clicked.connect(self._export_csv)
        err_row.addWidget(self.btn_export_csv)
        s_lay.addLayout(err_row)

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

        preview_w = QWidget()
        pv_lay = QVBoxLayout(preview_w)
        pv_lay.setContentsMargins(4, 4, 4, 4)
        pv_opts = QHBoxLayout()
        self.chk_show_gt = QCheckBox("Hiện nhãn thực tế (GT)")
        self.chk_show_gt.setChecked(True)
        self.chk_show_pred = QCheckBox("Hiện dự đoán")
        self.chk_show_pred.setChecked(True)
        for chk in (self.chk_show_gt, self.chk_show_pred):
            chk.toggled.connect(self._render_current_sample)
            pv_opts.addWidget(chk)
        pv_opts.addStretch(1)
        pv_lay.addLayout(pv_opts)
        self.img_preview_lbl = QLabel("Bấm vào một dòng trong danh sách ảnh Test để xem kết quả")
        self.img_preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_preview_lbl.setStyleSheet("background: #0B0F14; color: #8B949E;")
        self.img_preview_lbl.setMinimumSize(200, 200)
        pv_lay.addWidget(self.img_preview_lbl, 1)
        self.preview_tabs.addTab(preview_w, "🖼 Xem ảnh kiểm thử")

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
        self._last_model_path = model_p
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
        self.btn_export_csv.setEnabled(True)
        is_anomaly = result.task == TaskType.ANOMALY
        self.thr_box.setVisible(is_anomaly)
        if is_anomaly:
            thr = float(result.metrics.get("Ngưỡng (Threshold)", 0.0))
            self._model_threshold = thr
            scores = [smp.confidence for smp in result.samples] or [thr]
            self.spin_thr.blockSignals(True)
            self.spin_thr.setRange(0.0, max(2.0, max(scores) * 1.5))
            self.spin_thr.setValue(thr)
            self.spin_thr.blockSignals(False)
        self._show_result(result)
        QMessageBox.information(self, "Đánh giá hoàn tất", msg)

    @staticmethod
    def _format_metric(key: str, v: float) -> str:
        return format_metric(key, v)

    def _show_result(self, result: EvalResult) -> None:
        self.metrics_table.setRowCount(0)
        for k, v in result.metrics.items():
            r = self.metrics_table.rowCount()
            self.metrics_table.insertRow(r)
            self.metrics_table.setItem(r, 0, QTableWidgetItem(k))
            item = QTableWidgetItem(self._format_metric(k, v))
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

    # --- Anomaly threshold what-if ---
    def _apply_threshold_now(self) -> None:
        if self._last_result is None or self._last_result.task != TaskType.ANOMALY:
            return
        apply_anomaly_threshold(self._last_result, float(self.spin_thr.value()))
        self._show_result(self._last_result)
        self._render_current_sample()
        if self._last_result.out_dir:
            try:
                write_eval_csv(self._last_result, Path(self._last_result.out_dir) / "results.csv",
                               self._last_model_path, self.test_edit.text().strip())
            except Exception:
                pass
        self.status_message.emit(self._last_result.summary_text)

    def _set_suggested_threshold(self, key: str) -> None:
        if self._last_result is None:
            return
        sug = anomaly_threshold_suggestions(self._last_result)
        if key not in sug:
            QMessageBox.information(self, "Chưa đủ dữ liệu", "Tập Test cần có cả ảnh OK và NG để gợi ý ngưỡng.")
            return
        self.spin_thr.setValue(sug[key])

    def _reset_threshold(self) -> None:
        if self._model_threshold is not None:
            self.spin_thr.setValue(self._model_threshold)

    def _save_threshold_to_model(self) -> None:
        mp = self._last_model_path
        if not mp or not Path(mp).is_file() or not mp.lower().endswith(".npz"):
            QMessageBox.warning(self, "Không có model", "Không tìm thấy file model Anomaly (.npz) của lần đánh giá này.")
            return
        thr = float(self.spin_thr.value())
        ans = QMessageBox.question(
            self,
            "Lưu ngưỡng",
            f"Ghi ngưỡng {thr:.4f} vào model?\n{mp}\n(Ngưỡng cũ: {self._model_threshold:.4f})",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            AnomalyDetector.update_threshold_in_file(mp, thr)
            self._model_threshold = thr
            self.status_message.emit(f"Đã lưu ngưỡng {thr:.4f} vào {Path(mp).name}")
        except Exception as ex:
            QMessageBox.critical(self, "Lỗi lưu ngưỡng", str(ex))

    # --- CSV report ---
    def _export_csv(self) -> None:
        res = self._last_result
        if res is None:
            return
        base = Path(res.out_dir) if res.out_dir else Path(self._last_model_path or ".").parent
        f, _ = QFileDialog.getSaveFileName(self, "Lưu kết quả đánh giá (CSV)", str(base / "results.csv"), "CSV (*.csv)")
        if not f:
            return
        try:
            metrics_path = write_eval_csv(res, Path(f), self._last_model_path, self.test_edit.text().strip())
            self.status_message.emit(f"Đã lưu: {Path(f).name} và {metrics_path.name}")
            QMessageBox.information(self, "Đã xuất CSV", f"Kết quả từng ảnh:\n{f}\n\nBảng chỉ số:\n{metrics_path}")
        except Exception as ex:
            QMessageBox.critical(self, "Lỗi xuất CSV", str(ex))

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
        self._current_sample = self._displayed_samples[row]
        self._render_current_sample()
        self.preview_tabs.setCurrentIndex(1)

    def _render_current_sample(self, *_args) -> None:
        rec = getattr(self, "_current_sample", None)
        if rec is None or self._last_result is None:
            return
        thr = float(self.spin_thr.value()) if self._last_result.task == TaskType.ANOMALY else None
        pm = render_sample(
            rec,
            self._last_result.task,
            max(300, self.img_preview_lbl.width() - 8),
            max(300, self.img_preview_lbl.height() - 8),
            show_gt=self.chk_show_gt.isChecked(),
            show_pred=self.chk_show_pred.isChecked(),
            threshold=thr,
        )
        if not pm.isNull():
            self.img_preview_lbl.setPixmap(pm)
