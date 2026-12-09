from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.augmentation import AugmentConfig
from core.autolabel_engine import AutoLabelWorker
from core.dataset_io import ExportSummary, export_dataset, load_existing_dataset
from core.io_utils import collect_images, imread_unicode
from core.project_store import ProjectStore
from core.task_registry import TaskRegistry
from core.train_engine import get_available_devices
from core.types import Annotation, ClassConfig, TaskType
from ui.widgets.augment_dialog import AugmentPreviewDialog
from ui.widgets.canvas import LabelingCanvas
from ui.widgets.class_dialog import ClassEditDialog
from ui.widgets.export_dialog import ExportDatasetDialog


def _make_color_icon(hex_color: str) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(QColor(hex_color))
    return QIcon(pm)


class LabelTab(QWidget):
    dataset_exported = Signal(object, str)  # (TaskType, dataset_path)
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.store = ProjectStore()
        self.store.on_save_error = self._on_store_save_error
        self.aug_config = AugmentConfig()
        self._current_img_path: Optional[Path] = None
        self._current_img_bgr = None
        self._autolabel_worker: Optional[AutoLabelWorker] = None
        self._syncing_ui = False
        self._row_to_idx: List[int] = []  # visible list row -> index in store.image_paths

        self._build_ui()
        self._setup_shortcuts()
        self._refresh_class_list()
        self._update_task_hint()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # --- Top Toolbar (2 clean compact rows so it fits comfortably on 1080p / laptop screens) ---
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("<b>Bài toán:</b>"))
        self.cmb_task = QComboBox()
        self.cmb_task.setMaximumWidth(280)
        for spec in TaskRegistry.labeling_tasks():
            self.cmb_task.addItem(spec.display_name, spec.task)
        idx_det = self.cmb_task.findData(TaskType.DETECTION)
        if idx_det >= 0:
            self.cmb_task.setCurrentIndex(idx_det)
        self.cmb_task.currentIndexChanged.connect(self._on_task_changed)
        top_bar.addWidget(self.cmb_task)

        self.btn_open_folder = QPushButton("📂 Mở thư mục ảnh")
        self.btn_open_folder.clicked.connect(self._open_image_folder)
        top_bar.addWidget(self.btn_open_folder)

        self.btn_load_ds = QPushButton("📥 Nạp Dataset sẵn có")
        self.btn_load_ds.clicked.connect(self._load_existing_dataset)
        top_bar.addWidget(self.btn_load_ds)

        top_bar.addStretch()

        self.btn_aug = QPushButton("✨ Augmentation + Preview")
        self.btn_aug.setProperty("accent", "warning")
        self.btn_aug.clicked.connect(self._open_augment_dialog)
        top_bar.addWidget(self.btn_aug)

        self.btn_export = QPushButton("📦 Xuất Dataset")
        self.btn_export.setProperty("accent", "success")
        self.btn_export.clicked.connect(self._open_export_dialog)
        top_bar.addWidget(self.btn_export)
        root.addLayout(top_bar)

        # Row 2: Editing tools + Hint bar
        tools_row = QHBoxLayout()
        self.btn_undo = QPushButton("↩ Undo")
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self._do_undo)
        tools_row.addWidget(self.btn_undo)

        self.btn_redo = QPushButton("↪ Redo")
        self.btn_redo.setEnabled(False)
        self.btn_redo.clicked.connect(self._do_redo)
        tools_row.addWidget(self.btn_redo)

        self.btn_del_ann = QPushButton("🗑 Xóa nhãn")
        self.btn_del_ann.clicked.connect(lambda: self.canvas.delete_selected())
        tools_row.addWidget(self.btn_del_ann)

        self.btn_fit = QPushButton("🔍 Fit ảnh")
        self.btn_fit.clicked.connect(lambda: self.canvas.fit_to_view())
        tools_row.addWidget(self.btn_fit)

        self.hint_lbl = QLabel()
        self.hint_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.hint_lbl.setStyleSheet("color: #79C0FF; background: #151C24; padding: 5px 10px; border-radius: 4px;")
        tools_row.addWidget(self.hint_lbl, 1)
        root.addLayout(tools_row)

        # --- Main 3-column Splitter ---
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left column: Image list
        left_panel = QWidget()
        left_panel.setMinimumWidth(170)
        left_lay = QVBoxLayout(left_panel)
        left_lay.setContentsMargins(0, 0, 0, 0)
        self.img_stats_lbl = QLabel("Ảnh: 0 | Đã nhãn: 0")
        self.img_stats_lbl.setStyleSheet("font-weight: 600; color: #9FB0C3;")
        left_lay.addWidget(self.img_stats_lbl)

        filter_row = QHBoxLayout()
        self.cmb_img_filter = QComboBox()
        self.cmb_img_filter.addItem("Tất cả ảnh", "all")
        self.cmb_img_filter.addItem("Chưa gán nhãn", "unlabeled")
        self.cmb_img_filter.addItem("Đã gán nhãn", "labeled")
        self.cmb_img_filter.currentIndexChanged.connect(self._refresh_image_list)
        filter_row.addWidget(self.cmb_img_filter, 1)
        left_lay.addLayout(filter_row)
        self.img_search_edit = QLineEdit()
        self.img_search_edit.setPlaceholderText("Tìm theo tên / thư mục...")
        self.img_search_edit.setClearButtonEnabled(True)
        self.img_search_edit.textChanged.connect(self._refresh_image_list)
        left_lay.addWidget(self.img_search_edit)

        self.img_list = QListWidget()
        self.img_list.currentRowChanged.connect(self._on_image_selected)
        left_lay.addWidget(self.img_list, 1)

        nav_row = QHBoxLayout()
        btn_prev = QPushButton("◀ Trước (A)")
        btn_prev.clicked.connect(self._prev_image)
        btn_next = QPushButton("Tiếp (D) ▶")
        btn_next.clicked.connect(self._next_image)
        nav_row.addWidget(btn_prev)
        nav_row.addWidget(btn_next)
        left_lay.addLayout(nav_row)
        splitter.addWidget(left_panel)

        # Center column: Canvas + Display bar
        center_panel = QWidget()
        center_lay = QVBoxLayout(center_panel)
        center_lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = LabelingCanvas()
        self.canvas.annotations_changed.connect(self._on_canvas_annotations_changed)
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.cursor_moved.connect(lambda x, y: self.coord_lbl.setText(f"X: {x}, Y: {y}"))
        center_lay.addWidget(self.canvas, 1)

        disp_bar = QHBoxLayout()
        self.chk_show_labels = QCheckBox("Hiện tên lớp")
        self.chk_show_labels.setChecked(True)
        self.chk_show_labels.toggled.connect(self._on_display_toggled)
        disp_bar.addWidget(self.chk_show_labels)

        disp_bar.addWidget(QLabel("Phóng to viền:"))
        self.sld_border_scale = QSlider(Qt.Orientation.Horizontal)
        self.sld_border_scale.setRange(5, 30)
        self.sld_border_scale.setValue(10)
        self.sld_border_scale.setFixedWidth(90)
        self.sld_border_scale.valueChanged.connect(self._on_display_toggled)
        disp_bar.addWidget(self.sld_border_scale)

        disp_bar.addStretch()
        self.coord_lbl = QLabel("X: 0, Y: 0")
        self.coord_lbl.setStyleSheet("color: #8B949E;")
        disp_bar.addWidget(self.coord_lbl)
        center_lay.addLayout(disp_bar)
        splitter.addWidget(center_panel)

        # Right column: Classes + Current Annotations + Quick Auto-Label
        right_panel = QWidget()
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(0, 0, 0, 0)

        # 1) Classes Group
        cls_box = QGroupBox("Danh sách Lớp (Classes)")
        cls_lay = QVBoxLayout(cls_box)
        self.cls_list = QListWidget()
        self.cls_list.currentRowChanged.connect(self._on_class_selected)
        self.cls_list.itemChanged.connect(self._on_class_visibility_changed)
        self.cls_list.itemDoubleClicked.connect(lambda _: self._edit_class())
        cls_lay.addWidget(self.cls_list)

        cls_btns = QHBoxLayout()
        btn_add_cls = QPushButton("+ Thêm")
        btn_add_cls.clicked.connect(self._add_class)
        btn_edit_cls = QPushButton("✏ Sửa lớp")
        btn_edit_cls.setProperty("accent", "primary")
        btn_edit_cls.clicked.connect(self._edit_class)
        btn_del_cls = QPushButton("Xóa")
        btn_del_cls.setProperty("accent", "danger")
        btn_del_cls.clicked.connect(self._delete_class)
        cls_btns.addWidget(btn_add_cls)
        cls_btns.addWidget(btn_edit_cls)
        cls_btns.addWidget(btn_del_cls)
        cls_lay.addLayout(cls_btns)
        right_lay.addWidget(cls_box, 3)

        # 2) Annotations on current image
        ann_box = QGroupBox("Nhãn trên ảnh hiện tại")
        ann_lay = QVBoxLayout(ann_box)
        self.ann_list = QListWidget()
        self.ann_list.currentRowChanged.connect(self._on_ann_list_selected)
        ann_lay.addWidget(self.ann_list)
        right_lay.addWidget(ann_box, 2)

        # 3) Integrated Quick Auto-Label box
        auto_box = QGroupBox("⚡ Auto Label nhanh (dùng Model có sẵn)")
        auto_lay = QVBoxLayout(auto_box)
        m_row = QHBoxLayout()
        self.auto_model_edit = QLineEdit()
        self.auto_model_edit.setPlaceholderText("Chọn file model .pt...")
        btn_browse_m = QPushButton("...")
        btn_browse_m.setFixedWidth(34)
        btn_browse_m.clicked.connect(self._browse_autolabel_model)
        m_row.addWidget(self.auto_model_edit)
        m_row.addWidget(btn_browse_m)
        auto_lay.addLayout(m_row)

        p_row = QHBoxLayout()
        p_row.addWidget(QLabel("Conf:"))
        self.auto_conf_spin = QDoubleSpinBox()
        self.auto_conf_spin.setRange(0.05, 0.95)
        self.auto_conf_spin.setSingleStep(0.05)
        self.auto_conf_spin.setValue(0.35)
        p_row.addWidget(self.auto_conf_spin)

        self.auto_dev_cmb = QComboBox()
        for val, lbl in get_available_devices():
            self.auto_dev_cmb.addItem(lbl, val)
        p_row.addWidget(self.auto_dev_cmb)
        auto_lay.addLayout(p_row)

        ab_row = QHBoxLayout()
        self.btn_auto_cur = QPushButton("Gán ảnh này")
        self.btn_auto_cur.clicked.connect(lambda: self._run_quick_autolabel(all_images=False))
        self.btn_auto_all = QPushButton("Gán tất cả ảnh")
        self.btn_auto_all.setProperty("accent", "primary")
        self.btn_auto_all.clicked.connect(lambda: self._run_quick_autolabel(all_images=True))
        ab_row.addWidget(self.btn_auto_cur)
        ab_row.addWidget(self.btn_auto_all)
        auto_lay.addLayout(ab_row)

        self.auto_prog = QProgressBar()
        self.auto_prog.setVisible(False)
        auto_lay.addWidget(self.auto_prog)
        right_lay.addWidget(auto_box, 2)

        splitter.addWidget(right_panel)
        splitter.setSizes([220, 680, 300])
        root.addWidget(splitter, 1)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence.StandardKey.Undo, self, self._do_undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self._do_redo)
        QShortcut(QKeySequence("A"), self, self._prev_image)
        QShortcut(QKeySequence("D"), self, self._next_image)
        QShortcut(QKeySequence("N"), self, self._next_unlabeled_image)
        for num in range(1, 10):
            QShortcut(QKeySequence(str(num)), self, lambda n=num: self._select_class_by_hotkey(n - 1))

    # --- External integration ---
    def _on_store_save_error(self, message: str) -> None:
        self.status_message.emit(f"LỖI LƯU DỰ ÁN: {message}")
        if not getattr(self, "_save_error_shown", False):
            # Show the dialog once per session; later failures only go to the status bar
            self._save_error_shown = True
            QMessageBox.warning(self, "Không lưu được dự án", message)

    def load_external_store(self, store: ProjectStore, message: str = "") -> None:
        self.store = store
        self.store.on_save_error = self._on_store_save_error
        idx = self.cmb_task.findData(store.task)
        if idx >= 0:
            self._syncing_ui = True
            self.cmb_task.setCurrentIndex(idx)
            self._syncing_ui = False
        self.canvas.set_task(store.task)
        self._refresh_class_list()
        self._refresh_image_list()
        if self.img_list.count() > 0:
            self.img_list.setCurrentRow(0)
        self._update_task_hint()
        if message:
            self.status_message.emit(message)

    def set_autolabel_model_path(self, path: str) -> None:
        if path:
            self.auto_model_edit.setText(path)

    # --- Task & Display ---
    def _on_task_changed(self) -> None:
        if self._syncing_ui:
            return
        task: TaskType = self.cmb_task.currentData()
        self.store.task = task
        self.store.save()
        self.canvas.set_task(task)
        self._update_task_hint()

    def _update_task_hint(self) -> None:
        task: TaskType = self.cmb_task.currentData()
        self.hint_lbl.setText(TaskRegistry.get(task).canvas_hint)

    def _on_display_toggled(self) -> None:
        self.canvas.show_labels = self.chk_show_labels.isChecked()
        self.canvas.global_border_scale = self.sld_border_scale.value() / 10.0
        self.canvas.update()

    # --- Image & Dataset Loading ---
    def open_folder_path(self, folder: str | Path) -> None:
        imgs = collect_images(folder, recursive=False)
        if not imgs:
            imgs = collect_images(folder, recursive=True)
        if not imgs:
            QMessageBox.information(self, "Không có ảnh", "Thư mục này không chứa file ảnh hợp lệ.")
            return
        task: TaskType = self.cmb_task.currentData()
        existed = self.store.load_from_folder(folder, imgs, default_task=task)
        idx = self.cmb_task.findData(self.store.task)
        if idx >= 0:
            self._syncing_ui = True
            self.cmb_task.setCurrentIndex(idx)
            self._syncing_ui = False
        self.canvas.set_task(self.store.task)
        self._refresh_class_list()
        self._refresh_image_list()
        self.img_list.setCurrentRow(0)
        msg = f"Đã nạp {len(imgs)} ảnh từ {folder}" + (" (đã khôi phục nhãn cũ)." if existed else ".")
        self.status_message.emit(msg)
        if self.store.last_load_warning:
            QMessageBox.warning(self, "Cảnh báo file dự án", self.store.last_load_warning)

    def _open_image_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa ảnh")
        if not folder:
            return
        self.open_folder_path(folder)

    def _load_existing_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục Dataset sẵn có (YOLO / COCO / Classification)")
        if not folder:
            return
        try:
            task: TaskType = self.cmb_task.currentData()
            new_store, msg = load_existing_dataset(folder, preferred_task=task)
            self.load_external_store(new_store, msg)
            QMessageBox.information(self, "Nạp Dataset thành công", msg)
        except Exception as ex:
            QMessageBox.critical(self, "Lỗi nạp Dataset", str(ex))

    def _display_name(self, p: Path) -> str:
        """Relative path when images come from sub-folders, so equal file names stay distinguishable."""
        root = self.store.root_dir
        if root is not None:
            try:
                return Path(p).resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                pass
        return Path(p).name

    def _refresh_image_list(self, *_args) -> None:
        cur_path = self._current_img_path
        mode = self.cmb_img_filter.currentData() if hasattr(self, "cmb_img_filter") else "all"
        needle = self.img_search_edit.text().strip().lower() if hasattr(self, "img_search_edit") else ""
        self.img_list.blockSignals(True)
        self.img_list.clear()
        self._row_to_idx = []
        select_row = -1
        for idx, p in enumerate(self.store.image_paths):
            labeled = self.store.is_labeled(p)
            if (mode == "labeled" and not labeled) or (mode == "unlabeled" and labeled):
                continue
            name = self._display_name(p)
            if needle and needle not in name.lower():
                continue
            item = QListWidgetItem(f"{'✓' if labeled else '○'}  {name}")
            item.setToolTip(str(p))
            if labeled:
                item.setForeground(QColor("#3FB950"))
            self.img_list.addItem(item)
            if cur_path is not None and p == cur_path:
                select_row = len(self._row_to_idx)
            self._row_to_idx.append(idx)
        self.img_list.blockSignals(False)
        if select_row >= 0:
            self.img_list.blockSignals(True)
            self.img_list.setCurrentRow(select_row)
            self.img_list.blockSignals(False)
        total, labeled, total_anns = self.store.stats()
        shown = f" | Đang hiện: {len(self._row_to_idx)}" if len(self._row_to_idx) != total else ""
        self.img_stats_lbl.setText(f"Ảnh: {total} | Đã nhãn: {labeled} | Tổng nhãn: {total_anns}{shown}")

    def _on_image_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._row_to_idx):
            self._current_img_path = None
            self._current_img_bgr = None
            self.canvas.set_image_bgr(None)
            self._update_undo_buttons()
            return
        p = self.store.image_paths[self._row_to_idx[row]]
        self._current_img_path = p
        self._current_img_bgr = imread_unicode(p)
        anns = self.store.get_annotations(p)
        self.canvas.set_classes(self.store.classes)
        self.canvas.set_image_bgr(self._current_img_bgr, anns, fit=True)
        self._refresh_ann_list(anns)
        self._update_undo_buttons()

    def _prev_image(self) -> None:
        r = self.img_list.currentRow()
        if r > 0:
            self.img_list.setCurrentRow(r - 1)

    def _next_image(self) -> None:
        r = self.img_list.currentRow()
        if r >= 0 and r + 1 < self.img_list.count():
            self.img_list.setCurrentRow(r + 1)

    def _next_unlabeled_image(self) -> None:
        """Jump (N) to the next image without labels, wrapping around; widens the filter if needed."""
        paths = self.store.image_paths
        if not paths:
            return
        start = 0
        if self._current_img_path is not None and self._current_img_path in paths:
            start = paths.index(self._current_img_path) + 1
        for k in range(len(paths)):
            idx = (start + k) % len(paths)
            if self.store.is_labeled(paths[idx]):
                continue
            if idx not in self._row_to_idx:
                self.img_search_edit.blockSignals(True)
                self.img_search_edit.clear()
                self.img_search_edit.blockSignals(False)
                self.cmb_img_filter.blockSignals(True)
                self.cmb_img_filter.setCurrentIndex(0)
                self.cmb_img_filter.blockSignals(False)
                self._refresh_image_list()
            self.img_list.setCurrentRow(self._row_to_idx.index(idx))
            return
        self.status_message.emit("Tất cả ảnh đều đã được gán nhãn.")

    # --- Classes CRUD ---
    def _refresh_class_list(self) -> None:
        cur_id = self.canvas.active_class_id
        self.cls_list.blockSignals(True)
        self.cls_list.clear()
        select_row = 0
        for i, c in enumerate(self.store.classes):
            cnt = self.store.count_annotations_for_class(c.class_id)
            item = QListWidgetItem(
                _make_color_icon(c.color),
                f"[{i+1}] {c.name}  ({cnt})  |  {c.border_width}px  {int(c.overlay_alpha*100)}%",
            )
            item.setData(Qt.ItemDataRole.UserRole, c.class_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if c.visible else Qt.CheckState.Unchecked)
            self.cls_list.addItem(item)
            if c.class_id == cur_id:
                select_row = i
        self.cls_list.blockSignals(False)
        if self.cls_list.count() > 0:
            self.cls_list.setCurrentRow(select_row)
            cid = self.cls_list.item(select_row).data(Qt.ItemDataRole.UserRole)
            self.canvas.set_active_class(cid)
        self.canvas.set_classes(self.store.classes)

    def _select_class_by_hotkey(self, row_idx: int) -> None:
        if 0 <= row_idx < self.cls_list.count():
            self.cls_list.setCurrentRow(row_idx)
            # In classification mode, hotkey immediately assigns class to current image
            if self.store.task == TaskType.CLASSIFICATION and self._current_img_path is not None:
                cid = self.cls_list.item(row_idx).data(Qt.ItemDataRole.UserRole)
                anns = [Annotation(cid, "image", [])]
                self.store.set_annotations(self._current_img_path, anns, record_undo=True)
                self.canvas.set_annotations(anns)
                self._refresh_ann_list(anns)
                self._update_current_image_marker()
                self._update_undo_buttons()

    def _on_class_selected(self, row: int) -> None:
        if row < 0 or row >= self.cls_list.count():
            return
        cid = self.cls_list.item(row).data(Qt.ItemDataRole.UserRole)
        self.canvas.set_active_class(cid)

    def _on_class_visibility_changed(self, item: QListWidgetItem) -> None:
        cid = item.data(Qt.ItemDataRole.UserRole)
        visible = item.checkState() == Qt.CheckState.Checked
        try:
            self.store.update_class(cid, visible=visible)
            self.canvas.set_classes(self.store.classes)
        except Exception:
            pass

    def _add_class(self) -> None:
        dlg = ClassEditDialog(None, self)
        if dlg.exec() == ClassEditDialog.DialogCode.Accepted:
            name, color, bw, alpha = dlg.get_values()
            try:
                cfg = self.store.add_class(name, color, bw, alpha)
                self.canvas.set_active_class(cfg.class_id)
                self._refresh_class_list()
            except ValueError as ex:
                QMessageBox.warning(self, "Lỗi thêm lớp", str(ex))

    def _edit_class(self) -> None:
        row = self.cls_list.currentRow()
        if row < 0:
            QMessageBox.information(self, "Chưa chọn lớp", "Hãy chọn một lớp để sửa.")
            return
        cid = self.cls_list.item(row).data(Qt.ItemDataRole.UserRole)
        cfg = self.store.get_class(cid)
        if cfg is None:
            return
        dlg = ClassEditDialog(cfg, self)
        if dlg.exec() == ClassEditDialog.DialogCode.Accepted:
            name, color, bw, alpha = dlg.get_values()
            try:
                self.store.update_class(cid, name=name, color=color, border_width=bw, overlay_alpha=alpha)
                self._refresh_class_list()
                if self._current_img_path is not None:
                    self._refresh_ann_list(self.store.get_annotations(self._current_img_path))
            except ValueError as ex:
                QMessageBox.warning(self, "Lỗi sửa lớp", str(ex))

    def _delete_class(self) -> None:
        row = self.cls_list.currentRow()
        if row < 0:
            return
        if len(self.store.classes) <= 1:
            QMessageBox.warning(self, "Không thể xóa", "Cần giữ lại ít nhất 1 lớp trong dự án.")
            return
        cid = self.cls_list.item(row).data(Qt.ItemDataRole.UserRole)
        cfg = self.store.get_class(cid)
        cnt = self.store.count_annotations_for_class(cid)
        ans = QMessageBox.question(
            self,
            "Xác nhận xóa lớp",
            f"Bạn có chắc muốn xóa lớp '{cfg.name}'?\nHiện có {cnt} nhãn thuộc lớp này và chúng sẽ bị xóa theo.",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.store.delete_class(cid, remove_annotations=True)
            self._refresh_class_list()
            if self._current_img_path is not None:
                anns = self.store.get_annotations(self._current_img_path)
                self.canvas.set_annotations(anns)
                self._refresh_ann_list(anns)
            self._refresh_image_list()

    # --- Annotations & Undo/Redo ---
    def _on_canvas_annotations_changed(self, anns: List[Annotation]) -> None:
        if self._current_img_path is None:
            return
        self.store.set_annotations(self._current_img_path, anns, record_undo=True)
        self._refresh_ann_list(anns)
        self._update_current_image_marker()
        self._refresh_class_list()
        self._update_undo_buttons()

    def _on_canvas_selection_changed(self, idx: int) -> None:
        self.ann_list.blockSignals(True)
        if 0 <= idx < self.ann_list.count():
            self.ann_list.setCurrentRow(idx)
        else:
            self.ann_list.clearSelection()
        self.ann_list.blockSignals(False)

    def _on_ann_list_selected(self, row: int) -> None:
        self.canvas.selected_idx = row
        self.canvas.update()

    def _refresh_ann_list(self, anns: List[Annotation]) -> None:
        self.ann_list.blockSignals(True)
        self.ann_list.clear()
        for i, a in enumerate(anns):
            cfg = self.store.get_class(a.class_id)
            cname = cfg.name if cfg else f"class_{a.class_id}"
            conf_s = f" ({a.confidence:.2f})" if a.confidence is not None else ""
            item = QListWidgetItem(
                _make_color_icon(cfg.color if cfg else "#22C55E"),
                f"#{i+1} {cname} [{a.shape_type}]{conf_s}",
            )
            self.ann_list.addItem(item)
        self.ann_list.blockSignals(False)

    def _update_current_image_marker(self) -> None:
        row = self.img_list.currentRow()
        if row >= 0 and self._current_img_path is not None:
            labeled = self.store.is_labeled(self._current_img_path)
            item = self.img_list.item(row)
            item.setText(f"{'✓' if labeled else '○'}  {self._display_name(self._current_img_path)}")
            item.setForeground(QColor("#3FB950") if labeled else QColor("#E6EDF3"))
        total, labeled, total_anns = self.store.stats()
        self.img_stats_lbl.setText(f"Ảnh: {total} | Đã nhãn: {labeled} | Tổng nhãn: {total_anns}")

    def _update_undo_buttons(self) -> None:
        if self._current_img_path is None:
            self.btn_undo.setEnabled(False)
            self.btn_redo.setEnabled(False)
        else:
            self.btn_undo.setEnabled(self.store.can_undo(self._current_img_path))
            self.btn_redo.setEnabled(self.store.can_redo(self._current_img_path))

    def _do_undo(self) -> None:
        if self._current_img_path is None:
            return
        restored = self.store.undo(self._current_img_path)
        if restored is not None:
            self.canvas.set_annotations(restored)
            self._refresh_ann_list(restored)
            self._update_current_image_marker()
            self._refresh_class_list()
            self._update_undo_buttons()

    def _do_redo(self) -> None:
        if self._current_img_path is None:
            return
        restored = self.store.redo(self._current_img_path)
        if restored is not None:
            self.canvas.set_annotations(restored)
            self._refresh_ann_list(restored)
            self._update_current_image_marker()
            self._refresh_class_list()
            self._update_undo_buttons()

    # --- Augmentation & Export ---
    def _open_augment_dialog(self) -> None:
        sample_anns = self.store.get_annotations(self._current_img_path) if self._current_img_path else []
        dlg = AugmentPreviewDialog(
            self.aug_config,
            self._current_img_bgr,
            sample_anns,
            self.store.classes,
            self.store.task,
            self,
        )
        if dlg.exec() == AugmentPreviewDialog.DialogCode.Accepted:
            self.aug_config = dlg.get_config()
            status = "BẬT" if self.aug_config.enabled else "TẮT"
            self.status_message.emit(f"Đã lưu cấu hình Augmentation ({status}, +{self.aug_config.copies_per_image} bản sao/ảnh Train).")

    def _open_export_dialog(self) -> None:
        total, labeled, _ = self.store.stats()
        if labeled == 0:
            QMessageBox.warning(self, "Chưa có nhãn", "Vui lòng gán nhãn ít nhất 1 ảnh trước khi xuất Dataset.")
            return
        num_folders = len({Path(p).parent for p in self.store.image_paths})
        dlg = ExportDatasetDialog(self.store.task, total, labeled, self.aug_config, self, num_source_folders=num_folders)
        if dlg.exec() == ExportDatasetDialog.DialogCode.Accepted:
            opts = dlg.get_options()
            try:
                summary: ExportSummary = export_dataset(self.store, opts)
                msg = (
                    f"Xuất Dataset thành công!\n"
                    f"• Định dạng: {summary.dataset_format.upper()} ({summary.task.short_name})\n"
                    f"• Train: {summary.train_count} (gồm +{summary.augmented_train_added} ảnh Augment)\n"
                    f"• Valid: {summary.val_count} | Test: {summary.test_count}\n"
                    f"• Số nhóm khi chia: {summary.num_groups}\n"
                    f"• Thư mục: {summary.output_dir}"
                )
                if summary.warnings:
                    msg += "\n\n⚠ Cảnh báo:\n" + "\n".join(f"• {w}" for w in summary.warnings)
                QMessageBox.information(self, "Xuất Dataset hoàn tất", msg)
                target = str(summary.yaml_path or summary.output_dir)
                self.dataset_exported.emit(summary.task, target)
                self.status_message.emit(f"Đã xuất Dataset tại: {summary.output_dir}")
            except Exception as ex:
                QMessageBox.critical(self, "Lỗi xuất Dataset", str(ex))

    # --- Quick Auto Label inside Tab 1 ---
    def _browse_autolabel_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Chọn model YOLO (.pt)", "", "YOLO Model (*.pt);;All Files (*.*)")
        if path:
            self.auto_model_edit.setText(path)

    def _run_quick_autolabel(self, all_images: bool) -> None:
        model_path = self.auto_model_edit.text().strip()
        if not model_path or not Path(model_path).is_file():
            QMessageBox.warning(self, "Thiếu model", "Vui lòng chọn file model .pt hợp lệ cho Auto Label.")
            return
        if not self.store.image_paths:
            QMessageBox.warning(self, "Chưa có ảnh", "Hãy mở thư mục ảnh trước.")
            return
        targets = self.store.image_paths if all_images else ([self._current_img_path] if self._current_img_path else [])
        if not targets:
            return

        self.btn_auto_cur.setEnabled(False)
        self.btn_auto_all.setEnabled(False)
        self.auto_prog.setVisible(True)
        self.auto_prog.setValue(0)

        self._autolabel_worker = AutoLabelWorker(
            model_path=model_path,
            image_paths=targets,
            task=self.store.task,
            conf=float(self.auto_conf_spin.value()),
            device=str(self.auto_dev_cmb.currentData()),
        )
        self._autolabel_worker.progress_signal.connect(self._on_auto_progress)
        self._autolabel_worker.finished_signal.connect(self._on_auto_finished)
        self._autolabel_worker.start()

    def _on_auto_progress(self, cur: int, total: int, msg: str) -> None:
        self.auto_prog.setMaximum(max(1, total))
        self.auto_prog.setValue(cur)
        self.status_message.emit(msg)

    def _on_auto_finished(
        self,
        ok: bool,
        msg: str,
        predictions: Dict[str, List[Annotation]],
        class_names: List[str],
        detected_task: TaskType,
    ) -> None:
        self.btn_auto_cur.setEnabled(True)
        self.btn_auto_all.setEnabled(True)
        self.auto_prog.setVisible(False)
        if not ok:
            QMessageBox.critical(self, "Lỗi Auto Label", msg)
            return

        # Sync task & classes from model
        self.store.task = detected_task
        idx = self.cmb_task.findData(detected_task)
        if idx >= 0:
            self._syncing_ui = True
            self.cmb_task.setCurrentIndex(idx)
            self._syncing_ui = False
        self.canvas.set_task(detected_task)

        with self.store.batch():
            idx_to_cid = self.store.ensure_classes(class_names)
            for img_str, anns in predictions.items():
                remapped = [
                    Annotation(idx_to_cid.get(a.class_id, a.class_id), a.shape_type, a.points, a.confidence, dict(a.extra))
                    for a in anns
                ]
                self.store.set_annotations(img_str, remapped, record_undo=True)

        self._refresh_class_list()
        self._refresh_image_list()
        if self._current_img_path is not None:
            anns = self.store.get_annotations(self._current_img_path)
            self.canvas.set_annotations(anns)
            self._refresh_ann_list(anns)
            self._update_undo_buttons()
        self._update_task_hint()
        self.status_message.emit(msg)
        QMessageBox.information(self, "Auto Label hoàn tất", msg)
