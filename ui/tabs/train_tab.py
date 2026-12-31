from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import Signal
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
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.task_registry import TaskRegistry
from core.train_engine import (
    TrainConfig,
    TrainWorker,
    get_available_devices,
    list_backends_for_task,
    list_models_for_task,
)
from core.types import TaskType
from ui.widgets.chart_widget import LiveLineChart


class TrainTab(QWidget):
    """Tab 2: Train on Train set + Validate each epoch on Valid set with live Loss & Task-Metric charts."""

    model_trained = Signal(object, str, str)  # (TaskType, best_pt_path, dataset_path)
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[TrainWorker] = None
        self._custom_model_path: str = ""
        self._build_ui()
        self._refresh_backends_for_task()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # --- Left Config Column ---
        left_col = QVBoxLayout()
        cfg_box = QGroupBox("Cấu hình Huấn luyện (Train + Valid)")
        form = QFormLayout(cfg_box)

        # Task selector (driven by TaskRegistry)
        self.cmb_task = QComboBox()
        for spec in TaskRegistry.train_tasks():
            self.cmb_task.addItem(spec.display_name, spec.task)
        idx_det = self.cmb_task.findData(TaskType.DETECTION)
        if idx_det >= 0:
            self.cmb_task.setCurrentIndex(idx_det)
        self.cmb_task.currentIndexChanged.connect(self._refresh_backends_for_task)
        form.addRow("Kiểu bài toán:", self.cmb_task)

        # Framework / Backend selector (driven by BackendRegistry)
        self.cmb_backend = QComboBox()
        self.cmb_backend.currentIndexChanged.connect(self._refresh_models_for_backend)
        form.addRow("Model Backend:", self.cmb_backend)

        # Dataset path
        ds_row = QHBoxLayout()
        self.ds_edit = QLineEdit()
        self.ds_edit.setPlaceholderText("Chọn data.yaml hoặc thư mục dataset...")
        btn_ds_dir = QPushButton("Thư mục")
        btn_ds_dir.clicked.connect(self._browse_dataset_dir)
        btn_ds_file = QPushButton("YAML")
        btn_ds_file.clicked.connect(self._browse_dataset_yaml)
        ds_row.addWidget(self.ds_edit, 1)
        ds_row.addWidget(btn_ds_dir)
        ds_row.addWidget(btn_ds_file)
        form.addRow("Dataset (Train/Val):", ds_row)

        # Pretrained / Custom model selector
        self.cmb_model = QComboBox()
        form.addRow("Model có sẵn:", self.cmb_model)

        cust_row = QHBoxLayout()
        self.custom_model_edit = QLineEdit()
        self.custom_model_edit.setPlaceholderText("(Tùy chọn) Chọn file .pt riêng để fine-tune...")
        btn_browse_pt = QPushButton("Chọn .pt...")
        btn_browse_pt.clicked.connect(self._browse_custom_model)
        cust_row.addWidget(self.custom_model_edit, 1)
        cust_row.addWidget(btn_browse_pt)
        form.addRow("Hoặc Model tùy chỉnh:", cust_row)

        # Device selector (CPU / GPU)
        self.cmb_device = QComboBox()
        for val, lbl in get_available_devices():
            self.cmb_device.addItem(lbl, val)
        form.addRow("Thiết bị chạy:", self.cmb_device)

        # Hyperparameters
        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(1, 500)
        self.spin_epochs.setValue(25)
        form.addRow("Epochs:", self.spin_epochs)

        self.spin_imgsz = QSpinBox()
        self.spin_imgsz.setRange(64, 1536)
        self.spin_imgsz.setSingleStep(32)
        self.spin_imgsz.setValue(640)
        form.addRow("Kích thước ảnh (imgsz):", self.spin_imgsz)

        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 128)
        self.spin_batch.setValue(16)
        form.addRow("Batch size:", self.spin_batch)

        self.spin_lr = QDoubleSpinBox()
        self.spin_lr.setRange(0.00001, 0.5)
        self.spin_lr.setDecimals(5)
        self.spin_lr.setSingleStep(0.001)
        self.spin_lr.setValue(0.01)
        form.addRow("Learning rate (lr0):", self.spin_lr)

        self.spin_patience = QSpinBox()
        self.spin_patience.setRange(1, 200)
        self.spin_patience.setValue(20)
        form.addRow("Early Stop Patience:", self.spin_patience)

        self.run_name_edit = QLineEdit("exp")
        form.addRow("Tên phiên train:", self.run_name_edit)

        # Data loading speed
        load_row = QHBoxLayout()
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(0, 16)
        self.spin_workers.setValue(0)
        self.spin_workers.setPrefix("Workers ")
        self.spin_workers.setToolTip(
            "Số tiến trình nạp ảnh song song. 0 = nạp trong luồng train (ổn định nhất).\n"
            "Có GPU: thử 2–4 để GPU không phải chờ dữ liệu."
        )
        self.cmb_cache = QComboBox()
        self.cmb_cache.addItem("Không cache", "")
        self.cmb_cache.addItem("Cache RAM (nhanh, tốn RAM)", "ram")
        self.cmb_cache.addItem("Cache ổ đĩa", "disk")
        self.cmb_cache.setToolTip("Chỉ áp dụng cho backend Ultralytics: giữ ảnh đã giải mã để các epoch sau nhanh hơn.")
        load_row.addWidget(self.spin_workers)
        load_row.addWidget(self.cmb_cache, 1)
        form.addRow("Nạp dữ liệu:", load_row)

        self.chk_class_balance = QCheckBox("Cân bằng lớp khi train (lớp ít ảnh được lấy mẫu nhiều hơn)")
        self.chk_class_balance.setToolTip(
            "Dùng khi dữ liệu lệch nhiều (ví dụ OK nhiều hơn NG hàng chục lần).\n"
            "Áp dụng cho Classification với backend TorchVision."
        )
        form.addRow("Mất cân bằng:", self.chk_class_balance)

        left_col.addWidget(cfg_box)

        # Action buttons
        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("▶ BẮT ĐẦU TRAIN")
        self.btn_start.setProperty("accent", "success")
        self.btn_start.setMinimumHeight(38)
        self.btn_start.clicked.connect(self._start_train)

        self.btn_stop = QPushButton("⏹ DỪNG AN TOÀN")
        self.btn_stop.setProperty("accent", "danger")
        self.btn_stop.setMinimumHeight(38)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_train)

        btn_row.addWidget(self.btn_start, 2)
        btn_row.addWidget(self.btn_stop, 1)
        left_col.addLayout(btn_row)

        self.prog_bar = QProgressBar()
        self.prog_bar.setValue(0)
        left_col.addWidget(self.prog_bar)

        # Last best model display
        self.best_pt_lbl = QLabel("Model tốt nhất: (chưa có)")
        self.best_pt_lbl.setWordWrap(True)
        self.best_pt_lbl.setStyleSheet("color: #3FB950; padding: 6px; background: #151C24; border-radius: 4px;")
        left_col.addWidget(self.best_pt_lbl)

        left_col.addStretch()
        root.addLayout(left_col, 4)

        # --- Right Charts & Metrics Column ---
        right_col = QVBoxLayout()

        # KPI Strip
        kpi_row = QHBoxLayout()
        self.kpi_cards: Dict[str, QLabel] = {}
        for key, title in [
            ("epoch", "Epoch"),
            ("loss", "Train / Val Loss"),
            ("primary", "Chỉ số chính"),
            ("best", "Best Epoch"),
            ("speed", "Tốc độ (ms/ảnh)"),
        ]:
            card = QLabel(f"<div style='color:#8B949E;font-size:11px'>{title}</div><div style='font-size:15px;font-weight:700;color:#E6EDF3'>—</div>")
            card.setStyleSheet("background: #151C24; border: 1px solid #26303D; border-radius: 6px; padding: 8px 10px;")
            self.kpi_cards[key] = card
            kpi_row.addWidget(card)
        right_col.addLayout(kpi_row)

        # Chart 1: Train Loss vs Val Loss
        self.loss_chart = LiveLineChart("Biểu đồ Loss: Train Loss vs Val Loss")
        right_col.addWidget(self.loss_chart, 3)

        # Chart 2: Task-specific Metrics
        self.metric_chart = LiveLineChart("Chỉ số đánh giá trên tập Valid")
        right_col.addWidget(self.metric_chart, 3)

        # Console Log
        log_box = QGroupBox("Nhật ký huấn luyện")
        log_lay = QVBoxLayout(log_box)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(140)
        log_lay.addWidget(self.log_text)
        right_col.addWidget(log_box, 2)

        root.addLayout(right_col, 7)

    # --- External helpers ---
    def set_dataset_from_export(self, task: TaskType, path: str) -> None:
        idx = self.cmb_task.findData(task)
        if idx >= 0:
            self.cmb_task.setCurrentIndex(idx)
        self.ds_edit.setText(path)

    def _refresh_backends_for_task(self) -> None:
        task: TaskType = self.cmb_task.currentData()
        spec = TaskRegistry.get(task)
        self.spin_imgsz.setValue(spec.default_imgsz)
        self.metric_chart.set_title(spec.metric_chart_title)

        self.cmb_backend.blockSignals(True)
        self.cmb_backend.clear()
        for bid, bname in list_backends_for_task(task, trainable_only=True):
            self.cmb_backend.addItem(bname, bid)
        self.cmb_backend.blockSignals(False)
        self._refresh_models_for_backend()

    def _refresh_models_for_backend(self) -> None:
        task: TaskType = self.cmb_task.currentData()
        backend_id = self.cmb_backend.currentData()
        if hasattr(self, "chk_class_balance"):
            self.chk_class_balance.setEnabled(backend_id == "torchvision_cls")
        self.cmb_model.clear()
        for val, lbl in list_models_for_task(task, backend_id):
            self.cmb_model.addItem(lbl, val)

    def _browse_dataset_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục Dataset")
        if d:
            self.ds_edit.setText(d)

    def _browse_dataset_yaml(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Chọn file data.yaml", "", "YAML Files (*.yaml *.yml)")
        if f:
            self.ds_edit.setText(f)

    def _browse_custom_model(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Chọn file model YOLO (.pt)", "", "PyTorch Model (*.pt)")
        if f:
            self.custom_model_edit.setText(f)

    def _set_kpi(self, key: str, title: str, value: str, color: str = "#E6EDF3") -> None:
        self.kpi_cards[key].setText(
            f"<div style='color:#8B949E;font-size:11px'>{title}</div>"
            f"<div style='font-size:15px;font-weight:700;color:{color}'>{value}</div>"
        )

    def _start_train(self) -> None:
        ds = self.ds_edit.text().strip()
        if not ds or not Path(ds).exists():
            QMessageBox.warning(self, "Thiếu Dataset", "Vui lòng chọn thư mục dataset hoặc file data.yaml hợp lệ.")
            return
        task: TaskType = self.cmb_task.currentData()
        model_path = self.custom_model_edit.text().strip() or str(self.cmb_model.currentData())

        cfg = TrainConfig(
            task=task,
            dataset_path=ds,
            model_path=model_path,
            backend_id=str(self.cmb_backend.currentData() or "ultralytics_yolo"),
            device=str(self.cmb_device.currentData()),
            epochs=int(self.spin_epochs.value()),
            imgsz=int(self.spin_imgsz.value()),
            batch=int(self.spin_batch.value()),
            lr0=float(self.spin_lr.value()),
            patience=int(self.spin_patience.value()),
            run_name=self.run_name_edit.text().strip() or "exp",
            workers=int(self.spin_workers.value()),
            cache=str(self.cmb_cache.currentData() or ""),
            class_balance=self.chk_class_balance.isChecked(),
        )

        self.loss_chart.clear()
        self.metric_chart.clear()
        self.log_text.clear()
        self.prog_bar.setMaximum(cfg.epochs)
        self.prog_bar.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self._worker = TrainWorker(cfg)
        self._worker.log_signal.connect(self.log_text.appendPlainText)
        self._worker.epoch_metrics_signal.connect(self._on_epoch_metrics)
        self._worker.finished_signal.connect(self._on_train_finished)
        self._worker.start()
        self.status_message.emit(f"Đang huấn luyện {task.short_name} trên {cfg.device}...")

    def _stop_train(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self.btn_stop.setEnabled(False)

    def _on_epoch_metrics(self, payload: dict) -> None:
        ep = payload["epoch"]
        total = payload["total_epochs"]
        tloss = payload["train_loss"]
        vloss = payload["val_loss"]
        metrics: Dict[str, float] = payload["metrics"]
        best_ep = payload["best_epoch"]
        speed_ms = payload["speed_ms"]

        self.prog_bar.setMaximum(max(1, total))
        self.prog_bar.setValue(ep)

        self.loss_chart.append_point(ep, {"Train Loss": tloss, "Val Loss": vloss}, best_epoch=best_ep)
        if metrics:
            self.metric_chart.append_point(ep, metrics, best_epoch=best_ep)

        self._set_kpi("epoch", "Epoch", f"{ep} / {total}")
        self._set_kpi("loss", "Train / Val Loss", f"{tloss:.3f} / {vloss:.3f}", "#79C0FF")
        if metrics:
            first_k = next(iter(metrics.keys()))
            self._set_kpi("primary", first_k, f"{metrics[first_k]*100:.2f}%", "#3FB950")
        self._set_kpi("best", "Best Epoch", f"#{best_ep}", "#F59E0B")
        self._set_kpi("speed", "Tốc độ (ms/ảnh)", f"{speed_ms:.1f} ms" if speed_ms > 0 else "—")

    def _on_train_finished(self, ok: bool, msg: str, best_pt: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_message.emit(msg)
        if ok and best_pt:
            self.best_pt_lbl.setText(f"Model tốt nhất: {best_pt}")
            self.model_trained.emit(self.cmb_task.currentData(), best_pt, self.ds_edit.text().strip())
            QMessageBox.information(self, "Hoàn tất huấn luyện", msg)
        elif not ok:
            QMessageBox.critical(self, "Lỗi huấn luyện", msg)
