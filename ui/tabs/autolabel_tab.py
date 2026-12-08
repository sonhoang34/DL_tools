from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.augmentation import AugmentConfig
from core.autolabel_engine import AutoLabelWorker
from core.dataset_io import ExportSummary, export_dataset
from core.io_utils import collect_images, imread_unicode
from core.project_store import ProjectStore
from core.task_registry import TaskRegistry
from core.train_engine import get_available_devices, list_backends_for_task, list_models_for_task
from core.types import Annotation, TaskType
from ui.widgets.canvas import LabelingCanvas
from ui.widgets.export_dialog import ExportDatasetDialog


class AutoLabelTab(QWidget):
    """
    Tab 5: Batch Auto-Label Studio.
    Load any YOLO model -> predict entire image folder -> preview -> send to Label Tab for review OR export dataset directly.
    """

    send_to_label_tab = Signal(object, str)  # (ProjectStore, msg)
    dataset_exported = Signal(object, str)  # (TaskType, dataset_path)
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.store = ProjectStore()
        self._worker: Optional[AutoLabelWorker] = None
        self._build_ui()
        self._refresh_backends()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        cfg_box = QGroupBox("Cấu hình Auto Label hàng loạt (Load Model → Tự dự đoán → Đánh nhãn → Lưu Dataset)")
        form = QFormLayout(cfg_box)

        row1 = QHBoxLayout()
        self.cmb_task = QComboBox()
        for spec in TaskRegistry.autolabel_tasks():
            self.cmb_task.addItem(spec.display_name, spec.task)
        idx_det = self.cmb_task.findData(TaskType.DETECTION)
        if idx_det >= 0:
            self.cmb_task.setCurrentIndex(idx_det)
        self.cmb_task.currentIndexChanged.connect(self._refresh_backends)
        row1.addWidget(self.cmb_task, 2)

        self.cmb_backend = QComboBox()
        self.cmb_backend.currentIndexChanged.connect(self._refresh_models)
        row1.addWidget(self.cmb_backend, 2)

        row1.addWidget(QLabel("Conf:"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.35)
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
        form.addRow("Bài toán & Ngưỡng:", row1)

        m_row = QHBoxLayout()
        self.cmb_model = QComboBox()
        self.custom_model_edit = QLineEdit()
        self.custom_model_edit.setPlaceholderText("Hoặc chọn file model .pt đã train...")
        btn_m = QPushButton("Chọn .pt...")
        btn_m.clicked.connect(self._browse_model)
        m_row.addWidget(self.cmb_model, 1)
        m_row.addWidget(self.custom_model_edit, 1)
        m_row.addWidget(btn_m)
        form.addRow("Model dự đoán:", m_row)

        f_row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Chọn thư mục ảnh đầu vào chưa gán nhãn...")
        btn_f = QPushButton("Chọn thư mục ảnh...")
        btn_f.clicked.connect(self._browse_folder)
        self.btn_run = QPushButton("⚡ CHẠY AUTO LABEL")
        self.btn_run.setProperty("accent", "primary")
        self.btn_run.clicked.connect(self._run_autolabel)
        f_row.addWidget(self.folder_edit, 1)
        f_row.addWidget(btn_f)
        f_row.addWidget(self.btn_run)
        form.addRow("Thư mục ảnh:", f_row)

        root.addWidget(cfg_box)

        self.prog = QProgressBar()
        self.prog.setVisible(False)
        root.addWidget(self.prog)

        # Preview area
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)
        self.summary_lbl = QLabel("Chưa chạy Auto Label.")
        self.summary_lbl.setStyleSheet("font-weight: 600; color: #79C0FF;")
        left_lay.addWidget(self.summary_lbl)

        self.img_list = QListWidget()
        self.img_list.currentRowChanged.connect(self._on_select_image)
        left_lay.addWidget(self.img_list, 1)

        action_row = QHBoxLayout()
        self.btn_send_edit = QPushButton("✏ Chuyển sang Tab Gán nhãn để sửa")
        self.btn_send_edit.setProperty("accent", "warning")
        self.btn_send_edit.setEnabled(False)
        self.btn_send_edit.clicked.connect(self._send_to_label_tab)

        self.btn_export = QPushButton("📦 Lưu thẳng Dataset")
        self.btn_export.setProperty("accent", "success")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_direct)

        action_row.addWidget(self.btn_send_edit)
        action_row.addWidget(self.btn_export)
        left_lay.addLayout(action_row)
        splitter.addWidget(left_w)

        self.canvas = LabelingCanvas(read_only=True)
        splitter.addWidget(self.canvas)
        splitter.setSizes([380, 760])
        root.addWidget(splitter, 1)

    def set_model_path(self, task: TaskType, path: str) -> None:
        idx = self.cmb_task.findData(task)
        if idx >= 0:
            self.cmb_task.setCurrentIndex(idx)
        if path:
            self.custom_model_edit.setText(path)

    def _refresh_backends(self) -> None:
        task: TaskType = self.cmb_task.currentData()
        self.cmb_backend.blockSignals(True)
        self.cmb_backend.clear()
        for bid, bname in list_backends_for_task(task):
            self.cmb_backend.addItem(bname, bid)
        self.cmb_backend.blockSignals(False)
        self._refresh_models()

    def _refresh_models(self) -> None:
        task: TaskType = self.cmb_task.currentData()
        backend_id = self.cmb_backend.currentData()
        self.cmb_model.clear()
        for val, lbl in list_models_for_task(task, backend_id):
            self.cmb_model.addItem(lbl, val)

    def _browse_model(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Chọn model YOLO (.pt)", "", "YOLO Model (*.pt)")
        if f:
            self.custom_model_edit.setText(f)

    def _browse_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh đầu vào")
        if d:
            self.folder_edit.setText(d)

    def _run_autolabel(self) -> None:
        folder = self.folder_edit.text().strip()
        if not folder or not Path(folder).is_dir():
            QMessageBox.warning(self, "Thiếu thư mục", "Vui lòng chọn thư mục ảnh đầu vào.")
            return
        imgs = collect_images(folder, recursive=False)
        if not imgs:
            imgs = collect_images(folder, recursive=True)
        if not imgs:
            QMessageBox.warning(self, "Không có ảnh", "Thư mục này không chứa ảnh hợp lệ.")
            return

        model_path = self.custom_model_edit.text().strip() or str(self.cmb_model.currentData())
        task: TaskType = self.cmb_task.currentData()

        self.store = ProjectStore()
        self.store.autosave = False  # preview only: never overwrite a project file already in this folder
        self.store.root_dir = Path(folder).resolve()
        self.store.image_paths = imgs
        self.store.classes = []
        self.store.annotations = {}

        self.btn_run.setEnabled(False)
        self.btn_send_edit.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setValue(0)

        self._worker = AutoLabelWorker(
            model_path=model_path,
            image_paths=imgs,
            task=task,
            conf=float(self.spin_conf.value()),
            iou=float(self.spin_iou.value()),
            device=str(self.cmb_device.currentData()),
            backend_id=None if self.custom_model_edit.text().strip() else self.cmb_backend.currentData(),
        )
        self._worker.progress_signal.connect(self._on_progress)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        self.prog.setMaximum(max(1, total))
        self.prog.setValue(cur)
        self.status_message.emit(msg)

    def _on_finished(
        self,
        ok: bool,
        msg: str,
        predictions: Dict[str, List[Annotation]],
        class_names: List[str],
        detected_task: TaskType,
    ) -> None:
        self.btn_run.setEnabled(True)
        self.prog.setVisible(False)
        self.status_message.emit(msg)
        if not ok:
            QMessageBox.critical(self, "Lỗi Auto Label", msg)
            return

        self.store.task = detected_task
        with self.store.batch():
            idx_to_cid = self.store.ensure_classes(class_names)
            for img_str, anns in predictions.items():
                remapped = [
                    Annotation(idx_to_cid.get(a.class_id, a.class_id), a.shape_type, a.points, a.confidence, dict(a.extra))
                    for a in anns
                ]
                self.store.set_annotations(img_str, remapped, record_undo=False)

        self.canvas.set_task(detected_task)
        self.canvas.set_classes(self.store.classes)

        self.img_list.clear()
        for p in self.store.image_paths:
            cnt = len(self.store.get_annotations(p))
            self.img_list.addItem(QListWidgetItem(f"{p.name}  ({cnt} nhãn)"))
        if self.img_list.count() > 0:
            self.img_list.setCurrentRow(0)

        total, labeled, total_anns = self.store.stats()
        self.summary_lbl.setText(f"[{detected_task.short_name}] {labeled}/{total} ảnh có nhãn ({total_anns} nhãn)")
        self.btn_send_edit.setEnabled(True)
        self.btn_export.setEnabled(labeled > 0)
        QMessageBox.information(self, "Auto Label hoàn tất", msg)

    def _on_select_image(self, row: int) -> None:
        if row < 0 or row >= len(self.store.image_paths):
            return
        p = self.store.image_paths[row]
        img = imread_unicode(p)
        anns = self.store.get_annotations(p)
        self.canvas.set_image_bgr(img, anns, fit=True)

    def _send_to_label_tab(self) -> None:
        proj_file = self.store.project_file_path()
        if proj_file is not None and proj_file.is_file():
            ans = QMessageBox.question(
                self,
                "Thư mục đã có dự án gán nhãn",
                f"Thư mục ảnh đã có file dự án '{proj_file.name}' (nhãn cũ).\n"
                "Nếu chuyển sang Tab Gán nhãn, kết quả Auto Label sẽ THAY THẾ nhãn cũ khi lưu "
                f"(bản cũ được giữ ở '{proj_file.name}.bak').\n\nTiếp tục?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        store = self.store.snapshot_copy()
        store.autosave = True
        store.save()
        self.send_to_label_tab.emit(
            store,
            f"Đã chuyển {len(self.store.image_paths)} ảnh từ Auto Label sang Tab Gán nhãn để duyệt & chỉnh sửa.",
        )

    def _export_direct(self) -> None:
        total, labeled, _ = self.store.stats()
        num_folders = len({Path(p).parent for p in self.store.image_paths})
        dlg = ExportDatasetDialog(self.store.task, total, labeled, AugmentConfig(), self, num_source_folders=num_folders)
        if dlg.exec() == ExportDatasetDialog.DialogCode.Accepted:
            opts = dlg.get_options()
            try:
                summary: ExportSummary = export_dataset(self.store, opts)
                msg = (
                    f"Đã xuất {summary.dataset_format.upper()} tại:\n{summary.output_dir}\n"
                    f"Train: {summary.train_count} | Val: {summary.val_count} | Test: {summary.test_count}"
                )
                if summary.warnings:
                    msg += "\n\n⚠ Cảnh báo:\n" + "\n".join(f"• {w}" for w in summary.warnings)
                QMessageBox.information(self, "Lưu Dataset hoàn tất", msg)
                self.dataset_exported.emit(summary.task, str(summary.yaml_path or summary.output_dir))
            except Exception as ex:
                QMessageBox.critical(self, "Lỗi xuất Dataset", str(ex))
