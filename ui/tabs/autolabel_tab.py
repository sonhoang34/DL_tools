from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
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
from core.autolabel_engine import AutoLabelWorker, read_model_info
from core.autolabel_merge import FRESH_MODE, MERGE_MODES, MERGE_MODES_HELP, apply_autolabel, existing_project_summary
from core.dataset_io import ExportSummary, export_dataset
from core.fewshot_train import list_fewshot_models, read_fewshot_meta
from core.fewshot_yoloe import (
    FEWSHOT_TASKS,
    MIN_EXAMPLES_HINT,
    FewShotAutoLabelWorker,
    collect_references,
    example_counts,
    list_yoloe_models,
)
from core.io_utils import collect_images, imread_unicode
from core.project_store import ProjectStore
from core.task_registry import TaskRegistry
from core.train_engine import get_available_devices, list_backends_for_task, list_models_for_task
from core.types import Annotation, TaskType
from ui.widgets.canvas import LabelingCanvas
from ui.widgets.class_filter import ClassFilterWidget
from ui.widgets.export_dialog import ExportDatasetDialog

_HINT_STYLE = "color: #8B949E;"
_INFO_OK = "color: #3FB950;"
_INFO_WARN = "color: #F59E0B;"
SOURCE_MODEL = "model"
SOURCE_FEWSHOT = "fewshot"
SOURCE_YOLOE = "yoloe"
_CONF_DEFAULT = {SOURCE_MODEL: 0.35, SOURCE_FEWSHOT: 0.25, SOURCE_YOLOE: 0.25}


class AutoLabelTab(QWidget):
    """
    Batch Auto-Label Studio, laid out in the order of work:
      left   ① model → ② classes → ③ input images → RUN
      middle preview of the selected image with its labels
      right  results: summary, filterable image list, send to Labeling tab / export dataset
    """

    send_to_label_tab = Signal(object, str)  # (ProjectStore, msg)
    dataset_exported = Signal(object, str)  # (TaskType, dataset_path)
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.store = ProjectStore()
        self._worker = None  # AutoLabelWorker | FewShotAutoLabelWorker
        self._row_to_idx: List[int] = []
        self._has_result = False
        self._changed_keys: set = set()
        self._skipped_keys: set = set()
        self._build_ui()
        self._refresh_backends()

    # ------------------------------------------------------------------ layout
    SIDE_PANEL_WIDTH = 300

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)
        root.addWidget(self._build_config_bar())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_classes_panel())
        splitter.addWidget(self._build_preview_panel())
        splitter.addWidget(self._build_results_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        # Symmetric side panels around the preview
        splitter.setSizes([self.SIDE_PANEL_WIDTH, 1000, self.SIDE_PANEL_WIDTH])
        root.addWidget(splitter, 1)
        self._splitter = splitter
        self._sides_equalized = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._sides_equalized:
            self._sides_equalized = True
            QTimer.singleShot(0, self._equalize_side_panels)

    def _equalize_side_panels(self) -> None:
        """Classes (left) and Results (right) get exactly the same width once real sizes are known."""
        sizes = self._splitter.sizes()
        if len(sizes) != 3 or sum(sizes) <= 0:
            return
        side = max(sizes[0], sizes[2], self.SIDE_PANEL_WIDTH)
        self._splitter.setSizes([side, max(200, sum(sizes) - 2 * side), side])

    def _build_config_bar(self) -> QWidget:
        """Compact horizontal settings: ① model · thresholds · ③ input images · RUN."""
        box = QGroupBox("Cấu hình Auto Label")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        def lbl(text: str) -> QLabel:
            w = QLabel(text)
            w.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            w.setStyleSheet("background: transparent;")
            return w

        # Row 0 — ① source / task / backend / model
        self.cmb_source = QComboBox()
        self.cmb_source.addItem("Model đã train", SOURCE_MODEL)
        self.cmb_source.addItem("Few-shot (tự train)", SOURCE_FEWSHOT)
        self.cmb_source.addItem("Theo mẫu — YOLOE few-shot", SOURCE_YOLOE)
        self.cmb_source.setToolTip(
            "Model đã train: dùng model .pt có sẵn.\n"
            "Few-shot (tự train): model train nhanh ở Tab Gán nhãn → 'Train few-shot' (cả 4 bài toán).\n"
            "Theo mẫu (YOLOE): gán tay vài khung cho mỗi lớp ở Tab Gán nhãn (cùng thư mục ảnh),\n"
            "YOLOE học từ các khung đó rồi tự đánh nhãn phần còn lại — không cần train.\n"
            "Chỉ hỗ trợ Object Detection và Segmentation."
        )
        self.cmb_task = QComboBox()
        for spec in TaskRegistry.autolabel_tasks():
            self.cmb_task.addItem(spec.display_name, spec.task)
        idx_det = self.cmb_task.findData(TaskType.DETECTION)
        if idx_det >= 0:
            self.cmb_task.setCurrentIndex(idx_det)
        self.cmb_task.currentIndexChanged.connect(self._refresh_backends)
        self.cmb_task.currentIndexChanged.connect(self._enforce_fewshot_task)
        self.cmb_backend = QComboBox()
        self.cmb_backend.currentIndexChanged.connect(self._refresh_models)
        self.cmb_model = QComboBox()
        cust = QHBoxLayout()
        self.custom_model_edit = QLineEdit()
        self.custom_model_edit.setPlaceholderText("hoặc file model riêng (.pt) — được ưu tiên")
        self.custom_model_edit.setClearButtonEnabled(True)
        btn_m = QPushButton("📁")
        btn_m.setFixedWidth(36)
        btn_m.setToolTip("Chọn file model đã train (.pt)")
        btn_m.clicked.connect(self._browse_model)
        cust.addWidget(self.custom_model_edit, 1)
        cust.addWidget(btn_m)

        grid.addWidget(lbl("① Nguồn:"), 0, 0)
        grid.addWidget(self.cmb_source, 0, 1)
        grid.addWidget(lbl("Bài toán:"), 0, 2)
        grid.addWidget(self.cmb_task, 0, 3)
        grid.addWidget(lbl("Backend:"), 0, 4)
        grid.addWidget(self.cmb_backend, 0, 5)
        grid.addWidget(lbl("Model:"), 0, 6)
        grid.addWidget(self.cmb_model, 0, 7)

        # Row 1 — device / thresholds / model info
        self.cmb_device = QComboBox()
        for val, lbl_txt in get_available_devices():
            self.cmb_device.addItem(lbl_txt, val)
        thr = QHBoxLayout()
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.01, 0.95)
        self.spin_conf.setDecimals(3)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.35)
        self.spin_conf.setPrefix("Conf ")
        self.spin_conf.setToolTip("Độ tin cậy tối thiểu để giữ một dự đoán")
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.10, 0.95)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.50)
        self.spin_iou.setPrefix("IoU ")
        self.spin_iou.setToolTip(
            "Ngưỡng gộp khung trùng CÙNG LỚP (NMS): hai khung chồng nhau quá mức này thì chỉ giữ 1.\n"
            "THẤP hơn (0.4–0.5) = gộp mạnh, ít khung trùng.  CAO (0.7+) = giữ nhiều khung chồng nhau.\n"
            "Khung trùng KHÁC lớp được xử lý bởi tùy chọn 'Mỗi vật chỉ 1 nhãn'."
        )
        thr.addWidget(self.spin_conf, 1)
        thr.addWidget(self.spin_iou, 1)
        self.model_info_lbl = QLabel("")
        self.model_info_lbl.setStyleSheet(_HINT_STYLE)
        self.cmb_device.setToolTip("Thiết bị chạy model")

        grid.addWidget(lbl("File riêng:"), 1, 0)
        grid.addLayout(cust, 1, 1)
        grid.addWidget(lbl("Thiết bị:"), 1, 2)
        grid.addWidget(self.cmb_device, 1, 3)
        grid.addWidget(lbl("Ngưỡng:"), 1, 4)
        grid.addLayout(thr, 1, 5)
        grid.addWidget(self.model_info_lbl, 1, 6, 1, 2)

        # Row 2 — ③ input images, merge mode, run
        fold = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Thư mục ảnh cần đánh nhãn...")
        btn_f = QPushButton("📁")
        btn_f.setFixedWidth(36)
        btn_f.setToolTip("Chọn thư mục ảnh")
        btn_f.clicked.connect(self._browse_folder)
        fold.addWidget(self.folder_edit, 1)
        fold.addWidget(btn_f)
        self.cmb_merge = QComboBox()
        for key, label in MERGE_MODES:
            self.cmb_merge.addItem(label, key)
        self.cmb_merge.setToolTip(MERGE_MODES_HELP)
        run_col = QVBoxLayout()
        run_col.setSpacing(2)
        self.btn_run = QPushButton("⚡  CHẠY AUTO LABEL")
        self.btn_run.setProperty("accent", "primary")
        self.btn_run.setMinimumHeight(34)
        self.btn_run.clicked.connect(self._run_autolabel)
        self.prog = QProgressBar()
        self.prog.setVisible(False)
        self.prog.setMaximumHeight(8)
        self.prog.setTextVisible(False)
        run_col.addWidget(self.btn_run)
        run_col.addWidget(self.prog)

        grid.addWidget(lbl("③ Thư mục ảnh:"), 2, 0)
        grid.addLayout(fold, 2, 1, 1, 3)
        grid.addWidget(lbl("Đã có nhãn:"), 2, 4)
        grid.addWidget(self.cmb_merge, 2, 5)
        grid.addLayout(run_col, 2, 6, 1, 2)

        # Row 3 — warn when the folder already has labels (they show in the preview unless discarded)
        self.folder_info_lbl = QLabel("")
        self.folder_info_lbl.setWordWrap(True)
        self.folder_info_lbl.setStyleSheet(_INFO_WARN)
        self.folder_info_lbl.setVisible(False)
        grid.addWidget(self.folder_info_lbl, 3, 1, 1, 7)
        self.folder_edit.textChanged.connect(self._update_folder_info)
        self.cmb_merge.currentIndexChanged.connect(self._update_folder_info)

        for col in (1, 3, 5, 7):
            grid.setColumnStretch(col, 1)

        # A different model has different classes: old ticks no longer apply
        self.custom_model_edit.textChanged.connect(self._on_model_source_changed)
        self.cmb_model.currentIndexChanged.connect(lambda _i: self._on_model_source_changed())
        # Few-shot classes come from the folder's labels: a new folder means a new class list
        self.folder_edit.textChanged.connect(lambda _t: self._is_fewshot() and self.class_filter.clear_classes())
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)
        self.cmb_source.currentIndexChanged.connect(self._update_folder_info)
        return box

    def _build_classes_panel(self) -> QWidget:
        box = QGroupBox("② Lớp cần đánh nhãn")
        lay = QVBoxLayout(box)
        self.class_filter = ClassFilterWidget(self._read_classes_of_current_model, self, list_height=0)
        lay.addWidget(self.class_filter)
        self.chk_one_label = QCheckBox("Mỗi vật chỉ 1 nhãn")
        self.chk_one_label.setChecked(True)
        self.chk_one_label.setToolTip(
            "Model chỉ gộp khung trùng CÙNG lớp, nên một vật có thể nhận nhiều nhãn khác lớp\n"
            "(ví dụ pill_2 0.86 và pill_4 0.01 trên cùng viên thuốc). Bật để giữ nhãn tin cậy nhất,\n"
            "và không thêm nhãn mới đè lên nhãn có sẵn của vật đó."
        )
        lay.addWidget(self.chk_one_label)
        box.setMinimumWidth(240)
        return box

    def _build_preview_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.preview_title = QLabel("Xem trước")
        self.preview_title.setStyleSheet("font-weight: 600; color: #9FB0C3; padding: 4px 2px;")
        lay.addWidget(self.preview_title)
        self.canvas = LabelingCanvas(read_only=True)
        self.canvas.empty_text = "Chạy Auto Label rồi chọn một ảnh trong danh sách Kết quả để xem nhãn"
        lay.addWidget(self.canvas, 1)
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Ảnh trước")
        self.btn_prev.clicked.connect(lambda: self._step_image(-1))
        self.btn_next = QPushButton("Ảnh sau ▶")
        self.btn_next.clicked.connect(lambda: self._step_image(1))
        nav.addStretch(1)
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.btn_next)
        nav.addStretch(1)
        lay.addLayout(nav)
        return w

    def _build_results_panel(self) -> QWidget:
        box = QGroupBox("Kết quả")
        lay = QVBoxLayout(box)
        self.summary_lbl = QLabel("Chưa chạy Auto Label.")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.summary_lbl.setStyleSheet("color: #9FB0C3;")
        lay.addWidget(self.summary_lbl)

        self.cmb_result_filter = QComboBox()
        self.cmb_result_filter.addItem("Tất cả ảnh", "all")
        self.cmb_result_filter.addItem("Có nhãn", "labeled")
        self.cmb_result_filter.addItem("Không có nhãn", "unlabeled")
        self.cmb_result_filter.currentIndexChanged.connect(self._fill_image_list)
        lay.addWidget(self.cmb_result_filter)

        self.img_list = QListWidget()
        self.img_list.currentRowChanged.connect(self._on_select_image)
        lay.addWidget(self.img_list, 1)
        legend = QLabel("✓ nhãn mới   <span style='color:#D29922'>• giữ nhãn cũ</span>   "
                        "<span style='color:#6E7681'>○ không phát hiện</span>")
        legend.setTextFormat(Qt.TextFormat.RichText)
        legend.setStyleSheet("color: #9FB0C3; font-size: 11px;")
        lay.addWidget(legend)

        self.btn_send_edit = QPushButton("✏  Sang Tab Gán nhãn để sửa")
        self.btn_send_edit.setProperty("accent", "warning")
        self.btn_send_edit.setMinimumHeight(34)
        self.btn_send_edit.setEnabled(False)
        self.btn_send_edit.clicked.connect(self._send_to_label_tab)
        self.btn_export = QPushButton("📦  Lưu thành Dataset")
        self.btn_export.setProperty("accent", "success")
        self.btn_export.setMinimumHeight(34)
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_direct)
        lay.addWidget(self.btn_send_edit)
        lay.addWidget(self.btn_export)
        box.setMinimumWidth(240)
        return box

    # ------------------------------------------------------------------ model selection
    def set_model_path(self, task: TaskType, path: str) -> None:
        # A freshly trained model is an ordinary model, not a YOLOE prompt model
        self.cmb_source.setCurrentIndex(self.cmb_source.findData(SOURCE_MODEL))
        idx = self.cmb_task.findData(task)
        if idx >= 0:
            self.cmb_task.setCurrentIndex(idx)
        if path:
            self.custom_model_edit.setText(path)

    def _is_fewshot(self) -> bool:
        """YOLOE visual-prompt mode (examples read from the folder)."""
        return hasattr(self, "cmb_source") and self.cmb_source.currentData() == SOURCE_YOLOE

    def _is_trained_fewshot(self) -> bool:
        """Self-trained few-shot models from runs/fewshot."""
        return hasattr(self, "cmb_source") and self.cmb_source.currentData() == SOURCE_FEWSHOT

    def use_fewshot_model(self, task: TaskType, model_path: str, folder: str = "") -> None:
        """Called after 'Train few-shot' → 'Dùng ở Tab Auto Label'."""
        self.cmb_source.setCurrentIndex(self.cmb_source.findData(SOURCE_FEWSHOT))
        idx = self.cmb_task.findData(task)
        if idx >= 0:
            self.cmb_task.setCurrentIndex(idx)
        self.custom_model_edit.clear()
        self._refresh_models()
        j = self.cmb_model.findData(model_path)
        if j >= 0:
            self.cmb_model.setCurrentIndex(j)
        if folder:
            self.folder_edit.setText(folder)

    def _on_source_changed(self, *_args) -> None:
        fewshot = self._is_fewshot()
        prev = getattr(self, "_prev_source", SOURCE_MODEL)
        self._prev_source = self.cmb_source.currentData()
        # YOLOE few-shot: Detection & Segmentation only
        model = self.cmb_task.model()
        for i in range(self.cmb_task.count()):
            item = model.item(i)
            if item is not None:
                item.setEnabled(not fewshot or self.cmb_task.itemData(i) in FEWSHOT_TASKS)
        self._enforce_fewshot_task()
        if abs(self.spin_conf.value() - _CONF_DEFAULT.get(prev, 0.35)) < 1e-6:
            self.spin_conf.setValue(_CONF_DEFAULT[self.cmb_source.currentData()])
        if fewshot:
            self.custom_model_edit.setPlaceholderText("hoặc file yoloe-*-seg.pt riêng")
            self.class_filter.set_read_button_text(
                "📋 Đọc lớp && mẫu từ thư mục ảnh",  # "&&" = literal & on a button
                "Chưa đọc lớp — sẽ dùng mọi lớp đã có mẫu trong thư mục ảnh. Bấm 'Đọc lớp & mẫu…' để xem số mẫu và chọn lớp.",
            )
        else:
            self.custom_model_edit.setPlaceholderText("hoặc file model riêng (.pt) — được ưu tiên")
            self.class_filter.set_read_button_text(
                "📋 Đọc lớp từ model",
                "Chưa đọc lớp — sẽ đánh nhãn TẤT CẢ lớp của model. Bấm 'Đọc lớp từ model' để chọn.",
            )
        self._refresh_models()

    def _enforce_fewshot_task(self, *_args) -> None:
        if self._is_fewshot() and self.cmb_task.currentData() not in FEWSHOT_TASKS:
            idx = self.cmb_task.findData(TaskType.DETECTION)
            if idx >= 0:
                self.cmb_task.setCurrentIndex(idx)
            self.status_message.emit("Auto Label theo mẫu (YOLOE) chỉ hỗ trợ Object Detection và Segmentation.")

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
        if self._is_fewshot():
            models = list_yoloe_models()
            for val, lbl in models:
                self.cmb_model.addItem(lbl, val)
            if not models:
                self.cmb_model.addItem("(chưa có yoloe-*.pt trong thư mục models/)", "")
        elif self._is_trained_fewshot():
            fs_models = list_fewshot_models(task)
            for val, lbl, _t in fs_models:
                self.cmb_model.addItem(lbl, val)
            if not fs_models:
                self.cmb_model.addItem("(chưa có model few-shot cho bài toán này — Tab Gán nhãn → Train few-shot)", "")
        else:
            for val, lbl in list_models_for_task(task, backend_id):
                self.cmb_model.addItem(lbl, val)
        if hasattr(self, "class_filter"):
            self._on_model_source_changed()

    def _using_custom_file(self) -> bool:
        return bool(self.custom_model_edit.text().strip())

    def _current_model_path(self) -> str:
        return self.custom_model_edit.text().strip() or str(self.cmb_model.currentData() or "")

    def _on_model_source_changed(self, *_args) -> None:
        custom = self._using_custom_file()
        self.cmb_model.setEnabled(not custom)
        self.cmb_backend.setEnabled(not custom and not self._is_fewshot() and not self._is_trained_fewshot())
        self.class_filter.clear_classes()
        if self._is_trained_fewshot() and not custom:
            meta = read_fewshot_meta(self._current_model_path()) if self._current_model_path() else None
            if meta:
                rc = meta.get("recommended_conf")
                if isinstance(rc, (int, float)):
                    self.spin_conf.setValue(float(rc))  # calibrated when the model was trained
                q = meta.get("quality") or {}
                q_txt = f" · {q.get('metric')} {q['value'] * 100:.0f}%" if isinstance(q.get("value"), (int, float)) else ""
                self._set_model_info(
                    f"Few-shot · {len(meta.get('classes', []))} lớp · {meta.get('labeled_images', '?')} ảnh mẫu{q_txt}"
                    + (f" · conf đề xuất {rc:.2f}" if isinstance(rc, (int, float)) else ""), _HINT_STYLE)
            else:
                self._set_model_info("", _HINT_STYLE)
        elif self._is_fewshot():
            self._set_model_info("YOLOE học từ các khung đã gán tay trong thư mục ảnh (Tab Gán nhãn).", _HINT_STYLE)
        elif custom:
            self._set_model_info(f"Đang dùng file riêng: {Path(self.custom_model_edit.text().strip()).name}", _HINT_STYLE)
        else:
            self._set_model_info("", _HINT_STYLE)

    def _set_model_info(self, text: str, style: str) -> None:
        self.model_info_lbl.setText(text)
        self.model_info_lbl.setStyleSheet(style)

    def _load_folder_project(self, image_paths: Optional[List[Path]] = None) -> ProjectStore:
        """Read the labels already in the input folder (never writes anything)."""
        folder = self.folder_edit.text().strip()
        if not folder or not Path(folder).is_dir():
            raise ValueError("Hãy chọn thư mục ảnh (bước ③) — YOLOE lấy mẫu từ các ảnh đã gán nhãn trong thư mục đó.")
        st = ProjectStore()
        st.autosave = False
        if not st.load_from_folder(folder, image_paths or [], quarantine_corrupt=False):
            raise ValueError(
                "Thư mục ảnh chưa có nhãn mẫu.\nHãy mở thư mục này ở Tab Gán nhãn, vẽ tay vài khung cho mỗi lớp "
                f"(nên ≥{MIN_EXAMPLES_HINT} mẫu / lớp, trên nhiều ảnh khác nhau) rồi đọc lại."
            )
        return st

    def _read_fewshot_classes(self):
        st = self._load_folder_project()
        boxes, images = example_counts(st)
        names = [c.name for c in st.classes]
        notes = {}
        for n in names:
            b, k = boxes.get(n, 0), images.get(n, 0)
            if b == 0:
                notes[n] = "!chưa có mẫu"
            else:
                notes[n] = f"{b} mẫu / {k} ảnh" + (f"  (nên ≥{MIN_EXAMPLES_HINT})" if b < MIN_EXAMPLES_HINT else "")
        with_examples = sum(1 for n in names if boxes.get(n, 0) > 0)
        self._set_model_info(f"✓ YOLOE theo mẫu · {with_examples}/{len(names)} lớp có mẫu", _INFO_OK if with_examples else _INFO_WARN)
        return names, notes

    def _read_classes_of_current_model(self):
        if self._is_fewshot():
            return self._read_fewshot_classes()
        model_path = self._current_model_path()
        if not model_path:
            raise ValueError("Chưa chọn model.")
        backend_id = None if (self._using_custom_file() or self._is_trained_fewshot()) else self.cmb_backend.currentData()
        names, model_task = read_model_info(model_path, self.cmb_task.currentData(), backend_id)
        # Follow the model's real task so the run and the preview use the right shapes
        if model_task is not None and model_task != self.cmb_task.currentData():
            idx = self.cmb_task.findData(model_task)
            if idx >= 0:
                keep = self.cmb_model.currentData()
                self.cmb_task.setCurrentIndex(idx)  # refreshes backends / models
                if not self._using_custom_file():
                    j = self.cmb_model.findData(keep)
                    if j >= 0:
                        self.cmb_model.setCurrentIndex(j)
        task_name = (model_task or self.cmb_task.currentData()).short_name
        self._set_model_info(f"✓ {Path(model_path).name} · {task_name} · {len(names or [])} lớp", _INFO_OK)
        return names

    def _browse_model(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Chọn model (.pt)", "", "Model (*.pt)")
        if f:
            self.custom_model_edit.setText(f)
            self.class_filter.load_from_model()

    def _browse_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh đầu vào", self.folder_edit.text().strip())
        if d:
            self.folder_edit.setText(d)

    def _update_folder_info(self, *_args) -> None:
        folder = self.folder_edit.text().strip()
        info = existing_project_summary(folder) if folder and Path(folder).is_dir() else None
        if not info or info[0] == 0:
            self.folder_info_lbl.setVisible(False)
            return
        labeled, n_cls = info
        if self._is_fewshot():
            # In few-shot mode the existing labels ARE the examples: inform, don't warn
            self.folder_info_lbl.setStyleSheet(_HINT_STYLE)
            self.folder_info_lbl.setText(
                f"Thư mục có {labeled} ảnh đã gán nhãn ({n_cls} lớp) — YOLOE dùng các khung này làm mẫu. "
                f"Ảnh đã gán xử lý theo chế độ '{self.cmb_merge.currentText()}'."
            )
            self.folder_info_lbl.setVisible(True)
            return
        self.folder_info_lbl.setStyleSheet(_INFO_WARN)
        if self.cmb_merge.currentData() == FRESH_MODE:
            text = (f"Thư mục đã có nhãn ({labeled} ảnh, {n_cls} lớp) — chế độ hiện tại BỎ QUA nhãn cũ: "
                    "kết quả chỉ gồm các lớp đã chọn.")
        else:
            text = (f"⚠ Thư mục đã có nhãn: {labeled} ảnh, {n_cls} lớp. Nhãn cũ (kể cả lớp không tick) sẽ được giữ và hiện "
                    "trong kết quả. Muốn chỉ có lớp đã chọn → chọn 'Bỏ nhãn cũ, chỉ dùng kết quả mới'.")
        self.folder_info_lbl.setText(text)
        self.folder_info_lbl.setVisible(True)

    # ------------------------------------------------------------------ run
    def _run_autolabel(self) -> None:
        folder = self.folder_edit.text().strip()
        if not folder or not Path(folder).is_dir():
            QMessageBox.warning(self, "Thiếu thư mục", "Vui lòng chọn thư mục ảnh đầu vào (bước ③).")
            return
        imgs = collect_images(folder, recursive=False)
        if not imgs:
            imgs = collect_images(folder, recursive=True)
        if not imgs:
            QMessageBox.warning(self, "Không có ảnh", "Thư mục này không chứa ảnh hợp lệ.")
            return

        model_path = self._current_model_path()
        if not model_path:
            QMessageBox.warning(self, "Thiếu model", "Vui lòng chọn model (bước ①).")
            return
        task: TaskType = self.cmb_task.currentData()

        if self.class_filter.all_names() and not self.class_filter.checked_names():
            QMessageBox.warning(self, "Chưa chọn lớp", "Hãy chọn ít nhất 1 lớp cần đánh nhãn (bước ②).")
            return

        references = None
        if self._is_fewshot():
            if task not in FEWSHOT_TASKS:
                QMessageBox.warning(self, "Chưa hỗ trợ", "Auto Label theo mẫu chỉ hỗ trợ Object Detection và Segmentation.")
                return
            if not Path(model_path).is_file():
                QMessageBox.warning(self, "Thiếu model YOLOE", "Hãy đặt file yoloe-*-seg.pt vào thư mục models/ hoặc chọn File riêng.")
                return
            try:
                ref_store = self._load_folder_project(imgs)
            except ValueError as ex:
                QMessageBox.warning(self, "Chưa có mẫu", str(ex))
                return
            boxes, _ = example_counts(ref_store)
            wanted = self.class_filter.selected_names() or self.class_filter.all_names() or [
                c.name for c in ref_store.classes if boxes.get(c.name, 0) > 0
            ]
            references = collect_references(ref_store, wanted)
            if not references.images:
                QMessageBox.warning(self, "Chưa có mẫu", "Các lớp đã chọn chưa có khung mẫu nào trong thư mục ảnh.")
                return

        # Start from the labels already in this folder (read-only) so the merge mode can protect them
        self.store = ProjectStore()
        self.store.autosave = False  # preview only: never overwrite a project file already in this folder
        fresh = self.cmb_merge.currentData() == FRESH_MODE
        had_project = False
        if fresh:
            self.store.root_dir = Path(folder).resolve()
            self.store.image_paths = list(imgs)
        else:
            had_project = self.store.load_from_folder(folder, imgs, default_task=task, quarantine_corrupt=False)
        if not had_project:
            self.store.classes = []
            self.store.annotations = {}

        self.btn_run.setEnabled(False)
        self.btn_send_edit.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setValue(0)

        if references is not None:
            self._worker = FewShotAutoLabelWorker(
                model_path=model_path,
                image_paths=imgs,
                references=references,
                task=task,
                conf=float(self.spin_conf.value()),
                iou=float(self.spin_iou.value()),
                device=str(self.cmb_device.currentData()),
            )
        else:
            self._worker = AutoLabelWorker(
                model_path=model_path,
                image_paths=imgs,
                task=task,
                conf=float(self.spin_conf.value()),
                iou=float(self.spin_iou.value()),
                device=str(self.cmb_device.currentData()),
                backend_id=None if (self._using_custom_file() or self._is_trained_fewshot()) else self.cmb_backend.currentData(),
                class_filter=self.class_filter.selected_names(),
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
        stats = apply_autolabel(
            self.store,
            predictions,
            class_names,
            mode=str(self.cmb_merge.currentData()),
            selected=self.class_filter.selected_names(),
            record_undo=False,
            one_label_per_object=self.chk_one_label.isChecked(),
        )
        msg = f"{msg}\nGhép vào dự án: {stats.summary()}."
        self._changed_keys = stats.changed_keys
        self._skipped_keys = stats.skipped_keys

        self.canvas.set_task(detected_task)
        self.canvas.set_classes(self.store.classes)
        self._has_result = True
        self._update_summary(stats.summary())
        self._fill_image_list()
        total, labeled, _ = self.store.stats()
        self.btn_send_edit.setEnabled(True)
        self.btn_export.setEnabled(labeled > 0)
        QMessageBox.information(self, "Auto Label hoàn tất", msg)

    # ------------------------------------------------------------------ results
    def _update_summary(self, merge_summary: str = "") -> None:
        total, labeled, total_anns = self.store.stats()
        per_class = Counter(a.class_id for p in self.store.image_paths for a in self.store.get_annotations(p))
        rows = "".join(
            f"<tr><td>{c.name}</td><td align='right'><b>{per_class[c.class_id]}</b></td></tr>"
            for c in sorted(self.store.classes, key=lambda c: -per_class[c.class_id])
            if per_class[c.class_id]
        )
        self.summary_lbl.setText(
            f"<div style='font-size:13px;color:#E6EDF3'><b>{labeled}</b>/{total} ảnh có nhãn · "
            f"<b>{total_anns}</b> nhãn</div>"
            f"<div style='color:#8B949E'>{self.store.task.short_name}"
            f"{' · ' + merge_summary if merge_summary else ''}</div>"
            + (f"<table width='100%' style='margin-top:4px'>{rows}</table>" if rows else "")
        )

    def _display_name(self, p: Path) -> str:
        root = self.store.root_dir
        try:
            return p.resolve().relative_to(root).as_posix() if root else p.name
        except ValueError:
            return p.name

    def _fill_image_list(self, *_args) -> None:
        if not self._has_result:
            return
        mode = self.cmb_result_filter.currentData()
        self.img_list.blockSignals(True)
        self.img_list.clear()
        self._row_to_idx = []
        for idx, p in enumerate(self.store.image_paths):
            cnt = len(self.store.get_annotations(p))
            if (mode == "labeled" and not cnt) or (mode == "unlabeled" and cnt):
                continue
            key = self.store.image_key(p)
            if key in self._skipped_keys:
                mark, note, color = "•", "giữ nhãn cũ", QColor("#D29922")
            elif key in self._changed_keys:
                mark, note, color = "✓", "mới", None
            elif cnt:
                mark, note, color = "•", "nhãn cũ", QColor("#D29922")
            else:
                mark, note, color = "○", "", QColor("#6E7681")
            item = QListWidgetItem(f"{mark}  {self._display_name(p)}   ({cnt}{', ' + note if note else ''})")
            item.setToolTip(str(p))
            if color is not None:
                item.setForeground(color)
            self.img_list.addItem(item)
            self._row_to_idx.append(idx)
        self.img_list.blockSignals(False)
        if self.img_list.count() > 0:
            self.img_list.setCurrentRow(0)
        else:
            self.canvas.set_image_bgr(None)
            self.preview_title.setText("Không có ảnh nào khớp bộ lọc")

    def _on_select_image(self, row: int) -> None:
        if row < 0 or row >= len(self._row_to_idx):
            return
        p = self.store.image_paths[self._row_to_idx[row]]
        img = imread_unicode(p)
        anns = self.store.get_annotations(p)
        self.canvas.set_image_bgr(img, anns, fit=True)
        self.preview_title.setText(f"{self._display_name(p)}  —  {len(anns)} nhãn   ({row + 1}/{self.img_list.count()})")

    def _step_image(self, delta: int) -> None:
        r = self.img_list.currentRow() + delta
        if 0 <= r < self.img_list.count():
            self.img_list.setCurrentRow(r)

    # ------------------------------------------------------------------ outputs
    def _send_to_label_tab(self) -> None:
        proj_file = self.store.project_file_path()
        if proj_file is not None and proj_file.is_file() and self.cmb_merge.currentData() == FRESH_MODE:
            ans = QMessageBox.question(
                self,
                "Thay dự án gán nhãn cũ",
                f"Thư mục ảnh đã có file dự án '{proj_file.name}'.\n"
                "Bạn đang dùng chế độ 'Bỏ nhãn cũ': chuyển sang Tab Gán nhãn sẽ THAY toàn bộ nhãn và lớp cũ "
                f"bằng kết quả mới (bản cũ được giữ ở '{proj_file.name}.bak').\n\nTiếp tục?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        elif proj_file is not None and proj_file.is_file():
            ans = QMessageBox.question(
                self,
                "Thư mục đã có dự án gán nhãn",
                f"Thư mục ảnh đã có file dự án '{proj_file.name}'.\n"
                f"Kết quả Auto Label đã được ghép với nhãn cũ theo chế độ: {self.cmb_merge.currentText()}.\n"
                f"Chuyển sang Tab Gán nhãn sẽ lưu kết quả này vào dự án (bản cũ được giữ ở '{proj_file.name}.bak').\n\n"
                "Tiếp tục?",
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
