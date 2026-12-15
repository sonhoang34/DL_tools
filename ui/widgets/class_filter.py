"""Pick which model classes Auto-Label should produce."""
from __future__ import annotations

from typing import Callable, Collection, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

ClassLoader = Callable[[], Optional[List[str]]]


class ClassFilterWidget(QWidget):
    """Checkable class list with search, select all / none, and a 'read classes from model' button."""

    selection_changed = Signal()

    def __init__(self, loader: Optional[ClassLoader] = None, parent=None, list_height: int = 130) -> None:
        super().__init__(parent)
        self._loader = loader
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self.btn_read = QPushButton("📋 Đọc lớp từ model")
        self.btn_read.setToolTip("Lấy danh sách lớp mà model dự đoán được")
        self.btn_read.clicked.connect(self.load_from_model)
        lay.addWidget(self.btn_read)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Tìm lớp...")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_search)
        lay.addWidget(self.search_edit)
        # Every row fits a narrow side panel: one control per row, the two small buttons share one
        sel_row = QHBoxLayout()
        btn_all = QPushButton("Chọn tất cả")
        btn_all.clicked.connect(lambda: self._set_all(True))
        btn_none = QPushButton("Bỏ chọn")
        btn_none.clicked.connect(lambda: self._set_all(False))
        sel_row.addWidget(btn_all, 1)
        sel_row.addWidget(btn_none, 1)

        self.list = QListWidget()
        if list_height > 0:  # 0 = grow with the layout
            self.list.setMaximumHeight(list_height)
        self.list.itemChanged.connect(lambda _it: self._on_changed())
        lay.addWidget(self.list, 1)
        lay.addLayout(sel_row)
        self.count_lbl = QLabel()
        self.count_lbl.setWordWrap(True)
        self.count_lbl.setStyleSheet("color: #9FB0C3;")
        lay.addWidget(self.count_lbl)
        self._on_changed()

    # --- data ---
    def set_loader(self, loader: Optional[ClassLoader]) -> None:
        self._loader = loader

    def clear_classes(self, hint: str = "") -> None:
        self.list.clear()
        self._on_changed(hint)

    def set_class_names(self, names: List[str], checked: Optional[Collection[str]] = None) -> None:
        """Fill the list; keep previous ticks for names that already existed, new names ticked."""
        prev = {self.list.item(i).text(): self.list.item(i).checkState() for i in range(self.list.count())}
        self.list.blockSignals(True)
        self.list.clear()
        for n in names:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            if checked is not None:
                state = Qt.CheckState.Checked if n in set(checked) else Qt.CheckState.Unchecked
            else:
                state = prev.get(n, Qt.CheckState.Checked)
            it.setCheckState(state)
            self.list.addItem(it)
        self.list.blockSignals(False)
        self._apply_search(self.search_edit.text())
        self._on_changed()

    def all_names(self) -> List[str]:
        return [self.list.item(i).text() for i in range(self.list.count())]

    def checked_names(self) -> List[str]:
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def selected_names(self) -> Optional[List[str]]:
        """None = no filter (list not loaded, or every class ticked)."""
        names = self.all_names()
        chosen = self.checked_names()
        if not names or len(chosen) == len(names):
            return None
        return chosen

    def load_from_model(self) -> bool:
        if self._loader is None:
            return False
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            names = self._loader()
        except Exception as ex:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Không đọc được lớp", f"Không đọc được danh sách lớp của model:\n{ex}")
            return False
        QGuiApplication.restoreOverrideCursor()
        if not names:
            QMessageBox.information(
                self, "Chưa có danh sách lớp",
                "Model này chưa có danh sách lớp (ví dụ kiến trúc chưa train). Hãy chọn file model đã train.",
            )
            return False
        self.set_class_names(names)
        return True

    # --- ui helpers ---
    def _set_all(self, on: bool) -> None:
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            it = self.list.item(i)
            if not it.isHidden():  # respects the search box: "select all matching 'car'"
                it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.list.blockSignals(False)
        self._on_changed()

    def _apply_search(self, text: str) -> None:
        needle = text.strip().lower()
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(bool(needle) and needle not in it.text().lower())

    def _on_changed(self, hint: str = "") -> None:
        total = self.list.count()
        if total == 0:
            self.count_lbl.setText(hint or "Chưa đọc lớp — sẽ đánh nhãn TẤT CẢ lớp của model. Bấm 'Đọc lớp từ model' để chọn.")
        else:
            n = len(self.checked_names())
            self.count_lbl.setText(f"Đã chọn {n}/{total} lớp" + (" (tất cả)" if n == total else ""))
        self.selection_changed.emit()
