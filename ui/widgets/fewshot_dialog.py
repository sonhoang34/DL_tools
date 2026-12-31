"""Labeling tab → "🧠 Train few-shot": train a quick model from the labels of the current project."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from core.fewshot_train import (
    REC_CLS_IMAGES_PER_CLASS,
    REC_OBJECTS_PER_CLASS,
    FewShotTrainWorker,
    analyse_project,
    default_base_model,
)
from core.project_store import ProjectStore
from core.train_engine import get_available_devices, list_models_for_task
from core.types import TaskType


class FewShotTrainDialog(QDialog):
    model_ready = Signal(object, str)  # (TaskType, model path) — "use in Auto Label"

    def __init__(self, store: ProjectStore, parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.task = store.task
        self.plan = analyse_project(store)
        self._worker: Optional[FewShotTrainWorker] = None
        self._model_path = ""
        self.setWindowTitle(f"Train few-shot — {self.task.short_name}")
        self.setMinimumSize(720, 640)
        self._build()

    # ------------------------------------------------------------------ ui
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        is_cls = self.task == TaskType.CLASSIFICATION
        method = (
            "Mạng prototype trên ResNet18 đóng băng — train vài giây, cần 3–10 ảnh mỗi lớp."
            if is_cls else
            "Fine-tune YOLO với backbone đóng băng + augmentation mạnh — 1–3 phút trên GPU, nên có ≥10 ảnh."
        )
        intro = QLabel(f"<b>{self.task.short_name}</b> · {method}<br>"
                       "Train từ các ảnh đã gán trong dự án hiện tại; model dùng ngay ở Tab Auto Label (nguồn <i>Few-shot</i>).")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(intro)

        # Data summary
        data_box = QGroupBox("Dữ liệu dùng để train")
        d_lay = QVBoxLayout(data_box)
        bg_txt = "" if is_cls else f" · {self.plan.background_images} ảnh trống (∅)"
        d_lay.addWidget(QLabel(f"{self.plan.labeled_images} ảnh có nhãn{bg_txt}"))
        table = QTableWidget(0, 3 if not is_cls else 2)
        table.setHorizontalHeaderLabels(["Lớp", "Ảnh", "Đối tượng"][: table.columnCount()])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        for name in self.plan.per_class_images:
            r = table.rowCount()
            table.insertRow(r)
            n_img = self.plan.per_class_images[name]
            n_obj = self.plan.per_class_objects[name]
            low = (n_img < REC_CLS_IMAGES_PER_CLASS) if is_cls else (n_obj < REC_OBJECTS_PER_CLASS)
            cells = [name, str(n_img)] + ([] if is_cls else [str(n_obj)])
            for c, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                if n_obj == 0:
                    it.setForeground(QColor("#6E7681"))
                elif low:
                    it.setForeground(QColor("#F59E0B"))
                table.setItem(r, c, it)
        table.setMaximumHeight(min(220, 34 + 30 * max(1, table.rowCount())))
        d_lay.addWidget(table)
        msgs = [f"⛔ {e}" for e in self.plan.errors] + [f"⚠ {w}" for w in self.plan.warnings]
        if msgs:
            m = QLabel("<br>".join(msgs))
            m.setWordWrap(True)
            m.setStyleSheet("color: #F85149;" if self.plan.errors else "color: #F59E0B;")
            d_lay.addWidget(m)
        lay.addWidget(data_box)

        # Settings
        s_box = QGroupBox("Thiết lập")
        form = QFormLayout(s_box)
        default_name = (self.store.root_dir.name if self.store.root_dir else "fewshot") or "fewshot"
        self.name_edit = QLineEdit(default_name)
        form.addRow("Tên model:", self.name_edit)
        self.cmb_base = QComboBox()
        if is_cls:
            self.cmb_base.addItem("ResNet18 prototype (chạy được không cần GPU)", "")
            self.cmb_base.setEnabled(False)
        else:
            default = default_base_model(self.task)
            seen = set()
            for val, lbl in list_models_for_task(self.task, "ultralytics_yolo"):
                if val in seen:
                    continue
                seen.add(val)
                self.cmb_base.addItem(lbl, val)
            i = self.cmb_base.findData(default)
            if i < 0:
                self.cmb_base.insertItem(0, f"{Path(default).name} (mặc định)", default)
                i = 0
            self.cmb_base.setCurrentIndex(i)
            self.cmb_base.setToolTip("Model pretrained đúng bài toán; nên dùng bản n/s cho few-shot.")
        form.addRow("Model nền:", self.cmb_base)
        self.cmb_device = QComboBox()
        for val, lbl in get_available_devices():
            self.cmb_device.addItem(lbl, val)
        form.addRow("Thiết bị:", self.cmb_device)
        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(0, 1000)
        self.spin_epochs.setSpecialValueText("Tự động")
        self.spin_epochs.setToolTip("Tự động: chọn theo số ảnh (ít ảnh → nhiều epoch, 60–250).")
        self.spin_epochs.setEnabled(not is_cls)
        form.addRow("Epochs:", self.spin_epochs)
        lay.addWidget(s_box)

        self.prog = QProgressBar()
        self.prog.setVisible(False)
        lay.addWidget(self.prog)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        lay.addWidget(self.log, 1)
        self.result_lbl = QLabel("")
        self.result_lbl.setWordWrap(True)
        lay.addWidget(self.result_lbl)

        btns = QHBoxLayout()
        self.btn_start = QPushButton("🧠  Bắt đầu train few-shot")
        self.btn_start.setProperty("accent", "primary")
        self.btn_start.setMinimumHeight(34)
        self.btn_start.setEnabled(self.plan.ok)
        self.btn_start.clicked.connect(self._start)
        self.btn_stop = QPushButton("⏹ Dừng")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_use = QPushButton("⚡ Dùng ở Tab Auto Label")
        self.btn_use.setProperty("accent", "success")
        self.btn_use.setEnabled(False)
        self.btn_use.clicked.connect(self._use_model)
        self.btn_close = QPushButton("Đóng")
        self.btn_close.clicked.connect(self.close)
        btns.addWidget(self.btn_start, 2)
        btns.addWidget(self.btn_stop)
        btns.addWidget(self.btn_use, 2)
        btns.addWidget(self.btn_close)
        lay.addLayout(btns)

    # ------------------------------------------------------------------ actions
    def _start(self) -> None:
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_use.setEnabled(False)
        self.btn_close.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setRange(0, 0)
        self.log.clear()
        self.result_lbl.clear()
        self._worker = FewShotTrainWorker(
            self.store.snapshot_copy(),
            self.name_edit.text().strip() or "fewshot",
            device=str(self.cmb_device.currentData()),
            base_model=str(self.cmb_base.currentData() or ""),
            epochs=int(self.spin_epochs.value()),
        )
        self._worker.log_signal.connect(self.log.appendPlainText)
        self._worker.progress_signal.connect(self._on_progress)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self.prog.setRange(0, total)
            self.prog.setValue(cur)
        else:
            self.prog.setRange(0, 0)
        self.prog.setFormat(msg)
        self.prog.setTextVisible(True)

    def _on_finished(self, ok: bool, msg: str, model_path: str, meta: dict) -> None:
        self.prog.setVisible(False)
        self.btn_stop.setEnabled(False)
        self.btn_close.setEnabled(True)
        self.btn_start.setEnabled(self.plan.ok)
        self.log.appendPlainText(msg)
        if not ok:
            self.result_lbl.setText(f"<span style='color:#F85149'>{msg}</span>")
            return
        self._model_path = model_path
        q = meta.get("quality") or {}
        val = q.get("value")
        q_txt = f"{q.get('metric')}: <b>{val * 100:.1f}%</b>" if isinstance(val, (int, float)) else "chưa ước lượng được"
        if q.get("checked_on_train"):
            q_txt += " <span style='color:#F59E0B'>(kiểm tra trên chính ảnh train — lạc quan)</span>"
        rc = meta.get("recommended_conf")
        rc_txt = f" · Conf đề xuất cho Auto Label: <b>{rc:.2f}</b>" if isinstance(rc, (int, float)) else ""
        self.result_lbl.setText(f"✓ Xong — {q_txt}{rc_txt}<br><span style='color:#8B949E'>{model_path}</span>")
        self.result_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.btn_use.setEnabled(True)

    def _stop(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self.btn_stop.setEnabled(False)

    def _use_model(self) -> None:
        if self._model_path:
            self.model_ready.emit(self.task, self._model_path)
            self.accept()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Đang train", "Hãy bấm Dừng (hoặc chờ train xong) trước khi đóng.")
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self) -> None:  # Esc key
        if self._worker is not None and self._worker.isRunning():
            return
        super().reject()
