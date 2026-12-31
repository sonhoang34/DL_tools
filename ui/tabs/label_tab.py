from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.augmentation import AugmentConfig
from core.dataset_io import ExportSummary, export_dataset, load_existing_dataset
from core.io_utils import collect_images, imread_unicode
from core.project_store import ProjectStore
from core.task_registry import TaskRegistry
from core.types import Annotation, TaskType
from ui.widgets.augment_dialog import AugmentPreviewDialog
from ui.widgets.canvas import LabelingCanvas
from ui.widgets.class_dialog import ClassEditDialog
from ui.widgets.export_dialog import ExportDatasetDialog


def _make_color_icon(hex_color: str) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(QColor(hex_color))
    return QIcon(pm)


class LabelTab(QWidget):
    LEFT_PANEL_WIDTH = 240
    RIGHT_PANEL_WIDTH = 340

    dataset_exported = Signal(object, str)  # (TaskType, dataset_path)
    fewshot_model_ready = Signal(object, str, str)  # (TaskType, model_path, image folder) -> Auto Label
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        # Edits are written to disk shortly after the user pauses, not on every stroke
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(lambda: self.store.flush())
        self.store = ProjectStore()
        self._attach_store(self.store)
        self.aug_config = AugmentConfig()
        self._current_img_path: Optional[Path] = None
        self._current_img_bgr = None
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

        self.btn_fewshot = QPushButton("🧠 Train few-shot")
        self.btn_fewshot.setToolTip(
            "Train nhanh một model từ các ảnh đã gán trong dự án này (Classification: vài giây, "
            "Detection/OBB/Segmentation: 1–3 phút trên GPU) để Auto Label phần còn lại."
        )
        self.btn_fewshot.clicked.connect(self._open_fewshot_dialog)
        top_bar.addWidget(self.btn_fewshot)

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

        self.btn_bg = QPushButton("∅ Ảnh trống (E)")
        self.btn_bg.setCheckable(True)
        self.btn_bg.setToolTip(
            "Đánh dấu ảnh đã xem và KHÔNG có đối tượng nào.\n"
            "Ảnh trống được dùng làm ảnh nền khi train / xuất dataset, giúp model bớt báo giả.\n"
            "Bấm lần nữa để bỏ đánh dấu."
        )
        self.btn_bg.clicked.connect(self._toggle_background)
        tools_row.addWidget(self.btn_bg)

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

        # Right column: Classes + Current Annotations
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

        splitter.addWidget(right_panel)
        splitter.setChildrenCollapsible(False)
        # Only the image grows with the window; the side panels keep their working width
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([self.LEFT_PANEL_WIDTH, 1000, self.RIGHT_PANEL_WIDTH])
        root.addWidget(splitter, 1)
        self._splitter = splitter
        self._panels_sized = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._panels_sized:
            self._panels_sized = True
            QTimer.singleShot(0, self._size_panels)

    def _size_panels(self) -> None:
        total = sum(self._splitter.sizes())
        if total <= 0:
            return
        left = max(self.LEFT_PANEL_WIDTH, self._splitter.widget(0).minimumSizeHint().width())
        right = max(self.RIGHT_PANEL_WIDTH, self._splitter.widget(2).minimumSizeHint().width())
        self._splitter.setSizes([left, max(300, total - left - right), right])

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence.StandardKey.Undo, self, self._do_undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self._do_redo)
        QShortcut(QKeySequence("A"), self, self._prev_image)
        QShortcut(QKeySequence("D"), self, self._next_image)
        QShortcut(QKeySequence("N"), self, self._next_unlabeled_image)
        QShortcut(QKeySequence("E"), self, self._toggle_background)
        for num in range(1, 10):
            QShortcut(QKeySequence(str(num)), self, lambda n=num: self._select_class_by_hotkey(n - 1))

    # --- External integration ---
    def _on_store_save_error(self, message: str) -> None:
        self.status_message.emit(f"LỖI LƯU DỰ ÁN: {message}")
        if not getattr(self, "_save_error_shown", False):
            # Show the dialog once per session; later failures only go to the status bar
            self._save_error_shown = True
            QMessageBox.warning(self, "Không lưu được dự án", message)

    def _attach_store(self, store: ProjectStore) -> None:
        store.on_save_error = self._on_store_save_error
        store.save_scheduler = self._save_timer.start

    def flush_project(self) -> None:
        """Write any pending edits now (before switching project, exporting, closing)."""
        self._save_timer.stop()
        self.store.flush()

    def load_external_store(self, store: ProjectStore, message: str = "") -> None:
        self.flush_project()
        self.store = store
        self._attach_store(self.store)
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

    # --- Task & Display ---
    def _on_task_changed(self) -> None:
        if self._syncing_ui:
            return
        task: TaskType = self.cmb_task.currentData()
        self.store.task = task
        self.store.save()
        self.canvas.set_task(task)
        self._update_task_hint()
        self._sync_background_button()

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
        self.flush_project()  # the previous folder's pending edits belong to the previous project file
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
        key = self.store.image_key(p)  # cached: relative POSIX path when inside the project folder
        return key if not Path(key).is_absolute() else Path(p).name

    def _refresh_image_list(self, *_args) -> None:
        cur_path = self._current_img_path
        mode = self.cmb_img_filter.currentData() if hasattr(self, "cmb_img_filter") else "all"
        needle = self.img_search_edit.text().strip().lower() if hasattr(self, "img_search_edit") else ""
        self.img_list.blockSignals(True)
        self.img_list.clear()
        self._row_to_idx = []
        select_row = -1
        for idx, p in enumerate(self.store.image_paths):
            reviewed = self.store.is_reviewed(p)
            if (mode == "labeled" and not reviewed) or (mode == "unlabeled" and reviewed):
                continue
            name = self._display_name(p)
            if needle and needle not in name.lower():
                continue
            mark, color = self._image_marker(p)
            item = QListWidgetItem(f"{mark}  {name}")
            item.setToolTip(str(p))
            if color is not None:
                item.setForeground(color)
            self.img_list.addItem(item)
            if cur_path is not None and p == cur_path:
                select_row = len(self._row_to_idx)
            self._row_to_idx.append(idx)
        self.img_list.blockSignals(False)
        if select_row >= 0:
            self.img_list.blockSignals(True)
            self.img_list.setCurrentRow(select_row)
            self.img_list.blockSignals(False)
        shown = f" | Đang hiện: {len(self._row_to_idx)}" if len(self._row_to_idx) != len(self.store.image_paths) else ""
        self.img_stats_lbl.setText(self._stats_text() + shown)

    def _image_marker(self, p: Path):
        if self.store.is_labeled(p):
            return "✓", QColor("#3FB950")
        if self.store.is_background(p):
            return "∅", QColor("#8FA3B8")
        return "○", None

    def _stats_text(self) -> str:
        total, labeled, total_anns = self.store.stats()
        n_bg = len(self.store.background)
        return f"Ảnh: {total} | Đã nhãn: {labeled}" + (f" | Trống: {n_bg}" if n_bg else "") + f" | Tổng nhãn: {total_anns}"

    def _sync_background_button(self) -> None:
        is_cls = self.store.task == TaskType.CLASSIFICATION
        self.btn_bg.setEnabled(self._current_img_path is not None and not is_cls)
        self.btn_bg.blockSignals(True)
        self.btn_bg.setChecked(self._current_img_path is not None and self.store.is_background(self._current_img_path))
        self.btn_bg.blockSignals(False)

    def _toggle_background(self) -> None:
        p = self._current_img_path
        if p is None or self.store.task == TaskType.CLASSIFICATION:
            self._sync_background_button()
            return
        if self.store.is_background(p):
            self.store.set_background(p, False)
            self.status_message.emit(f"Đã bỏ đánh dấu ảnh trống: {p.name}")
        else:
            n = len(self.store.get_annotations(p))
            if n:
                ans = QMessageBox.question(
                    self, "Đánh dấu ảnh trống",
                    f"Ảnh này đang có {n} nhãn. Xóa hết và đánh dấu là ảnh trống (không có đối tượng)?\n(Ctrl+Z để hoàn tác)",
                )
                if ans != QMessageBox.StandardButton.Yes:
                    self._sync_background_button()
                    return
            self.store.set_background(p, True)
            self.canvas.set_annotations([])
            self.status_message.emit(f"Đã đánh dấu ảnh trống: {p.name}")
        self._refresh_ann_list(self.store.get_annotations(p))
        self._update_current_image_marker()
        self._refresh_class_list()
        self._update_undo_buttons()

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
        self._sync_background_button()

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
            if self.store.is_reviewed(paths[idx]):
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
        counts = self.store.class_counts()  # one pass over all annotations instead of one per class
        for i, c in enumerate(self.store.classes):
            cnt = counts.get(c.class_id, 0)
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
        if not anns and self._current_img_path is not None and self.store.is_background(self._current_img_path):
            hint = QListWidgetItem("∅ Ảnh trống — không có đối tượng (dùng làm ảnh nền)")
            hint.setForeground(QColor("#8FA3B8"))
            hint.setFlags(Qt.ItemFlag.NoItemFlags)
            self.ann_list.addItem(hint)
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
            mark, color = self._image_marker(self._current_img_path)
            item = self.img_list.item(row)
            item.setText(f"{mark}  {self._display_name(self._current_img_path)}")
            item.setForeground(color if color is not None else QColor("#E6EDF3"))
        self.img_stats_lbl.setText(self._stats_text())
        self._sync_background_button()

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

    def _open_fewshot_dialog(self) -> None:
        if not self.store.image_paths:
            QMessageBox.information(self, "Chưa có ảnh", "Hãy mở thư mục ảnh và gán nhãn vài ảnh trước.")
            return
        self.flush_project()
        from ui.widgets.fewshot_dialog import FewShotTrainDialog

        dlg = FewShotTrainDialog(self.store, self)
        folder = str(self.store.root_dir or "")
        dlg.model_ready.connect(lambda task, path: self.fewshot_model_ready.emit(task, path, folder))
        dlg.exec()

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
                self.flush_project()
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
