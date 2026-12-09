from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.anomaly_engine import AnomalyDetector, AnomalyTrainWorker
from core.io_utils import bgr_to_qpixmap, get_app_dir, imread_unicode
from core.run_dirs import new_run_dir
from core.train_engine import get_available_devices
from core.types import TaskType


class AnomalyTab(QWidget):
    """Tab 4: OK-only ResNet18 Anomaly Detection (Train + Live Heatmap Check)."""

    model_trained = Signal(object, str, str)  # (TaskType.ANOMALY, npz_path, "")
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[AnomalyTrainWorker] = None
        self._detector: Optional[AnomalyDetector] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        left_col = QVBoxLayout()

        # Train box
        tr_box = QGroupBox("1. Học mẫu OK (Train Anomaly — ResNet18)")
        form = QFormLayout(tr_box)

        ok_row = QHBoxLayout()
        self.ok_dir_edit = QLineEdit()
        self.ok_dir_edit.setPlaceholderText("Chọn thư mục chỉ chứa ảnh OK...")
        btn_ok = QPushButton("Chọn...")
        btn_ok.clicked.connect(self._browse_ok_dir)
        ok_row.addWidget(self.ok_dir_edit, 1)
        ok_row.addWidget(btn_ok)
        form.addRow("Thư mục ảnh OK:", ok_row)

        sv_row = QHBoxLayout()
        self.save_edit = QLineEdit()
        self.save_edit.setPlaceholderText("Để trống = tự lưu vào runs/anomaly/<thời gian>_<thư mục OK>/anomaly_model.npz")
        btn_sv = QPushButton("Lưu tại...")
        btn_sv.clicked.connect(self._browse_save_path)
        sv_row.addWidget(self.save_edit, 1)
        sv_row.addWidget(btn_sv)
        form.addRow("File lưu Model:", sv_row)

        self.cmb_device = QComboBox()
        for val, lbl in get_available_devices():
            self.cmb_device.addItem(lbl, val)
        form.addRow("Thiết bị chạy:", self.cmb_device)

        self.btn_train = QPushButton("▶ HỌC MẪU OK (TRAIN ANOMALY)")
        self.btn_train.setProperty("accent", "success")
        self.btn_train.clicked.connect(self._start_train)
        form.addRow(self.btn_train)

        self.prog = QProgressBar()
        self.prog.setVisible(False)
        form.addRow(self.prog)

        self.stats_lbl = QLabel("Chưa huấn luyện.")
        self.stats_lbl.setWordWrap(True)
        self.stats_lbl.setStyleSheet("color: #9FB0C3;")
        form.addRow(self.stats_lbl)
        left_col.addWidget(tr_box)

        # Quick Test box
        ts_box = QGroupBox("2. Kiểm tra nhanh Heatmap trên 1 ảnh")
        ts_lay = QVBoxLayout(ts_box)
        btn_load_m = QPushButton("📂 Nạp model Anomaly (.npz)")
        btn_load_m.clicked.connect(self._load_model)
        btn_test_img = QPushButton("🔍 Chọn ảnh để kiểm tra Heatmap")
        btn_test_img.setProperty("accent", "primary")
        btn_test_img.clicked.connect(self._test_single_image)
        self.verdict_lbl = QLabel("Kết quả: —")
        self.verdict_lbl.setStyleSheet("font-size: 16px; font-weight: 700; padding: 8px; background: #151C24; border-radius: 5px;")
        ts_lay.addWidget(btn_load_m)
        ts_lay.addWidget(btn_test_img)
        ts_lay.addWidget(self.verdict_lbl)
        left_col.addWidget(ts_box)

        left_col.addStretch()
        root.addLayout(left_col, 4)

        # Right: Heatmap preview
        self.heatmap_lbl = QLabel("Heatmap bất thường sẽ hiển thị tại đây")
        self.heatmap_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.heatmap_lbl.setStyleSheet("background: #0B0F14; border: 1px solid #26303D; border-radius: 6px; color: #8B949E;")
        root.addWidget(self.heatmap_lbl, 7)

    def _browse_ok_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh OK")
        if d:
            self.ok_dir_edit.setText(d)

    def _browse_save_path(self) -> None:
        f, _ = QFileDialog.getSaveFileName(self, "Lưu model Anomaly", self.save_edit.text(), "Anomaly Model (*.npz)")
        if f:
            self.save_edit.setText(f)

    def _start_train(self) -> None:
        ok_dir = self.ok_dir_edit.text().strip()
        if not ok_dir or not Path(ok_dir).is_dir():
            QMessageBox.warning(self, "Thiếu thư mục OK", "Vui lòng chọn thư mục chứa ảnh OK.")
            return
        custom = self.save_edit.text().strip()
        legacy_default = str(get_app_dir() / "runs" / "anomaly" / "anomaly_model.npz")
        if custom and custom != legacy_default:
            save_p = custom
        else:
            self.save_edit.clear()
            save_p = str(new_run_dir("anomaly", TaskType.ANOMALY, Path(ok_dir).name, create=False) / "anomaly_model.npz")
        self.btn_train.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setValue(0)
        self._worker = AnomalyTrainWorker(ok_dir, save_p, device=str(self.cmb_device.currentData()))
        self._worker.progress_signal.connect(self._on_progress)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        self.prog.setMaximum(max(1, total))
        self.prog.setValue(cur)
        self.status_message.emit(msg)

    def _on_finished(self, ok: bool, msg: str, stats: dict, model_path: str) -> None:
        self.btn_train.setEnabled(True)
        self.prog.setVisible(False)
        self.status_message.emit(msg)
        if not ok:
            QMessageBox.critical(self, "Lỗi Anomaly", msg)
            return
        self._detector = AnomalyDetector(device_str=str(self.cmb_device.currentData()))
        self._detector.load(model_path)
        self.stats_lbl.setText(
            f"Số ảnh OK: {int(stats.get('num_ok_images', 0))} "
            f"(bank {int(stats.get('num_bank_images', 0))} / hiệu chỉnh {int(stats.get('num_calib_images', 0))}"
            f"{'' if stats.get('calib_holdout') else ' — ít ảnh, hiệu chỉnh trên chính tập học'}) | "
            f"Mean={stats.get('ok_mean', 0):.4f} | Threshold={stats.get('threshold', 0):.4f}"
        )
        self.model_trained.emit(TaskType.ANOMALY, model_path, "")
        QMessageBox.information(self, "Hoàn tất", msg)

    def _load_model(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Chọn file model Anomaly (.npz)", "", "Anomaly Model (*.npz)")
        if not f:
            return
        try:
            det = AnomalyDetector(device_str=str(self.cmb_device.currentData()))
            det.load(f)
            self._detector = det
            self.stats_lbl.setText(f"Đã nạp model: {Path(f).name} | Threshold={det.threshold:.4f}")
        except Exception as ex:
            QMessageBox.critical(self, "Lỗi nạp model", str(ex))

    def _test_single_image(self) -> None:
        if self._detector is None:
            QMessageBox.warning(self, "Chưa có model", "Hãy Train hoặc Nạp model Anomaly (.npz) trước.")
            return
        f, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh kiểm tra", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not f:
            return
        img = imread_unicode(f)
        if img is None:
            return
        score, overlay = self._detector.predict(img)
        is_ng = score >= self._detector.threshold
        col = "#F85149" if is_ng else "#3FB950"
        verdict = "NG (BẤT THƯỜNG)" if is_ng else "OK (ĐẠT)"
        self.verdict_lbl.setText(f"<span style='color:{col}'>{verdict}</span> | Score={score:.4f} (Ngưỡng={self._detector.threshold:.4f})")
        pm = bgr_to_qpixmap(overlay)
        self.heatmap_lbl.setPixmap(pm.scaled(640, 520, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
