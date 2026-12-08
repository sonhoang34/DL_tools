from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from core.augmentation import AugmentConfig
from core.dataset_io import ExportOptions
from core.io_utils import get_app_dir
from core.task_registry import TaskRegistry
from core.types import TaskType


class ExportDatasetDialog(QDialog):
    """Dialog to pick destination folder, dataset format (YOLO / COCO / Cls), Train/Val/Test split & Augmentation."""

    def __init__(
        self,
        task: TaskType,
        total_images: int,
        labeled_images: int,
        aug_config: AugmentConfig,
        parent=None,
        num_source_folders: int = 1,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Xuất Dataset — {task.short_name}")
        self.setMinimumWidth(520)
        self.task = task
        self.aug_config = aug_config
        self._clear_output = False

        layout = QVBoxLayout(self)

        # Stats banner
        unlabeled = total_images - labeled_images
        stat_lbl = QLabel(
            f"Tổng ảnh: <b>{total_images}</b> | Đã gán nhãn: <b>{labeled_images}</b> | Chưa gán nhãn: <b>{unlabeled}</b>"
        )
        stat_lbl.setStyleSheet("padding: 8px; background: #161D26; border-radius: 5px; color: #E6EDF3;")
        layout.addWidget(stat_lbl)

        form = QFormLayout()

        # Output folder
        dir_row = QHBoxLayout()
        default_out = str(get_app_dir() / "datasets" / f"dataset_{task.value}")
        self.dir_edit = QLineEdit(default_out)
        btn_browse = QPushButton("Chọn thư mục...")
        btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.dir_edit)
        dir_row.addWidget(btn_browse)
        form.addRow("Vị trí lưu Dataset:", dir_row)

        # Format selector (driven by TaskRegistry)
        self.cmb_format = QComboBox()
        spec = TaskRegistry.get(task)
        for label, fmt_key in spec.export_formats:
            self.cmb_format.addItem(label, fmt_key)
        form.addRow("Định dạng dữ liệu:", self.cmb_format)

        # Train / Val / Test split
        split_row = QHBoxLayout()
        self.spin_train = QSpinBox()
        self.spin_train.setRange(10, 100)
        self.spin_train.setValue(70)
        self.spin_train.setPrefix("Train ")
        self.spin_train.setSuffix("%")

        self.spin_val = QSpinBox()
        self.spin_val.setRange(0, 80)
        self.spin_val.setValue(15)
        self.spin_val.setPrefix("Val ")
        self.spin_val.setSuffix("%")

        self.spin_test = QSpinBox()
        self.spin_test.setRange(0, 80)
        self.spin_test.setValue(15)
        self.spin_test.setPrefix("Test ")
        self.spin_test.setSuffix("%")

        split_row.addWidget(self.spin_train)
        split_row.addWidget(self.spin_val)
        split_row.addWidget(self.spin_test)
        form.addRow("Tỷ lệ chia tập:", split_row)

        # Group-aware split (anti data-leakage for video / track frames)
        self.cmb_group = QComboBox()
        self.cmb_group.addItem("Từng ảnh độc lập (ngẫu nhiên)", "none")
        self.cmb_group.addItem("Theo thư mục con — mỗi track / video / lô = 1 nhóm", "parent_dir")
        self.cmb_group.addItem("Theo tiền tố tên file (phần trước dấu '_' cuối cùng)", "name_prefix")
        self.cmb_group.setToolTip(
            "Ảnh cùng nhóm luôn nằm chung 1 tập (Train/Val/Test).\n"
            "Dùng khi có nhiều frame gần giống nhau (cùng track/video) để kết quả Test không bị ảo."
        )
        form.addRow("Chia theo nhóm:", self.cmb_group)
        if num_source_folders > 1:
            hint = QLabel(
                f"⚠ Ảnh đến từ {num_source_folders} thư mục con. Nếu mỗi thư mục là 1 track/video, "
                "hãy chọn 'Theo thư mục con' để tránh rò rỉ dữ liệu giữa Train và Test."
            )
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #F59E0B;")
            form.addRow("", hint)

        # Augmentation toggle
        self.chk_aug = QCheckBox(
            f"Áp dụng Augmentation lên tập Train (+{aug_config.copies_per_image} bản sao / ảnh train)"
        )
        self.chk_aug.setChecked(aug_config.enabled)
        form.addRow("Làm giàu dữ liệu:", self.chk_aug)

        # Unlabeled option
        self.chk_unlabeled = QCheckBox("Bao gồm ảnh chưa gán nhãn (làm ảnh nền / background)")
        self.chk_unlabeled.setChecked(False)
        self.chk_unlabeled.setEnabled(task != TaskType.CLASSIFICATION)
        form.addRow("Ảnh chưa nhãn:", self.chk_unlabeled)

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Xuất Dataset")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu Dataset", self.dir_edit.text())
        if d:
            self.dir_edit.setText(d)

    def _validate_and_accept(self) -> None:
        total = self.spin_train.value() + self.spin_val.value() + self.spin_test.value()
        if total != 100:
            QMessageBox.warning(self, "Tỷ lệ chưa hợp lệ", f"Tổng tỷ lệ Train + Val + Test phải bằng 100% (hiện tại là {total}%).")
            return
        if not self.dir_edit.text().strip():
            QMessageBox.warning(self, "Thiếu thư mục", "Vui lòng chọn vị trí lưu Dataset.")
            return
        out_dir = Path(self.dir_edit.text().strip())
        self._clear_output = False
        if out_dir.is_dir() and any(out_dir.iterdir()):
            ans = QMessageBox.question(
                self,
                "Thư mục đã có dữ liệu",
                f"Thư mục '{out_dir}' không trống.\n\n"
                "Yes: Xóa dữ liệu xuất cũ (images/, labels/, train/, val/, test/, data.yaml) rồi xuất mới.\n"
                "No: Xuất chồng lên (ảnh cũ có thể lẫn vào dataset mới).",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                return
            self._clear_output = ans == QMessageBox.StandardButton.Yes
        self.accept()

    def get_options(self) -> ExportOptions:
        aug_copy = AugmentConfig(**self.aug_config.to_dict())
        aug_copy.enabled = self.chk_aug.isChecked()
        return ExportOptions(
            output_dir=Path(self.dir_edit.text().strip()),
            dataset_format=str(self.cmb_format.currentData()),
            train_ratio=self.spin_train.value() / 100.0,
            val_ratio=self.spin_val.value() / 100.0,
            test_ratio=self.spin_test.value() / 100.0,
            include_unlabeled=self.chk_unlabeled.isChecked(),
            augment_config=aug_copy,
            group_by=str(self.cmb_group.currentData()),
            clear_output=self._clear_output,
        )
