from __future__ import annotations

from typing import List

import torch
from PySide6.QtCore import QThread, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.project_store import ProjectStore
from core.types import TaskType
from ui.settings import app_settings, restore_tabs, save_tabs
from ui.tabs.anomaly_tab import AnomalyTab
from ui.tabs.autolabel_tab import AutoLabelTab
from ui.tabs.eval_tab import EvalTab
from ui.tabs.label_tab import LabelTab
from ui.tabs.preprocess_tab import PreprocessTab
from ui.tabs.train_tab import TrainTab


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VisionTrainDL Studio V2 — YOLO Multi-Task & Anomaly Workbench")
        self.resize(1380, 840)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)

        self.tabs = QTabWidget()
        self.preprocess_tab = PreprocessTab()
        self.label_tab = LabelTab()
        self.train_tab = TrainTab()
        self.eval_tab = EvalTab()
        self.anomaly_tab = AnomalyTab()
        self.autolabel_tab = AutoLabelTab()

        self.tabs.addTab(self.preprocess_tab, "1. Tiền xử lý")
        self.tabs.addTab(self.label_tab, "2. Gán nhãn & Dữ liệu")
        self.tabs.addTab(self.train_tab, "3. Huấn luyện (Train + Valid)")
        self.tabs.addTab(self.eval_tab, "4. Đánh giá (Test)")
        self.tabs.addTab(self.anomaly_tab, "5. Anomaly Detection")
        self.tabs.addTab(self.autolabel_tab, "6. Auto Label hàng loạt")
        self.tabs.setCurrentWidget(self.label_tab)
        # Auto Label (few-shot) reads the examples from disk: flush pending edits on every tab switch
        self.tabs.currentChanged.connect(lambda _i: self.label_tab.flush_project())

        layout.addWidget(self.tabs)
        self.setCentralWidget(central)

        # Prevent long ComboBox items from inflating MainWindow minimumSizeHint past screen width
        for cmb in self.findChildren(QComboBox):
            cmb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            if cmb.minimumContentsLength() == 0:
                cmb.setMinimumContentsLength(10)
            cmb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumSize(1024, 640)

        # Status bar
        sb = QStatusBar()
        gpu_info = f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU Mode (chưa phát hiện CUDA GPU)"
        sb.showMessage(f"Sẵn sàng | {gpu_info}")
        self.setStatusBar(sb)
        self._closing = False
        self._shutdown_timer = QTimer(self)
        self._shutdown_timer.setInterval(200)
        self._shutdown_timer.timeout.connect(self._poll_shutdown)

        # Restore the user's last inputs (paths, parameters, devices) and the selected tab
        self._settings_tabs = [
            self.preprocess_tab,
            self.label_tab,
            self.train_tab,
            self.eval_tab,
            self.anomaly_tab,
            self.autolabel_tab,
        ]
        try:
            restore_tabs(self._settings_tabs)
            last_tab = app_settings().value("MainWindow/tab_index")
            if last_tab is not None and 0 <= int(last_tab) < self.tabs.count():
                self.tabs.setCurrentIndex(int(last_tab))
        except Exception:
            pass

        # Wire cross-tab automation signals
        self.preprocess_tab.status_message.connect(sb.showMessage)
        self.label_tab.status_message.connect(sb.showMessage)
        self.train_tab.status_message.connect(sb.showMessage)
        self.eval_tab.status_message.connect(sb.showMessage)
        self.anomaly_tab.status_message.connect(sb.showMessage)
        self.autolabel_tab.status_message.connect(sb.showMessage)

        self.preprocess_tab.send_folder_to_label_tab.connect(self._on_open_preprocessed_in_label_tab)
        self.label_tab.dataset_exported.connect(self._on_dataset_exported)
        self.autolabel_tab.dataset_exported.connect(self._on_dataset_exported)
        self.train_tab.model_trained.connect(self._on_model_trained)
        self.anomaly_tab.model_trained.connect(self._on_anomaly_trained)
        self.autolabel_tab.send_to_label_tab.connect(self._on_send_autolabel_to_editor)
        self.label_tab.fewshot_model_ready.connect(self._on_fewshot_model_ready)

    def _on_open_preprocessed_in_label_tab(self, folder: str) -> None:
        self.label_tab.open_folder_path(folder)
        self.tabs.setCurrentWidget(self.label_tab)

    def _on_dataset_exported(self, task: TaskType, dataset_path: str) -> None:
        self.train_tab.set_dataset_from_export(task, dataset_path)
        self.eval_tab.set_model_and_dataset(task, "", dataset_path)

    def _on_model_trained(self, task: TaskType, best_pt: str, dataset_path: str) -> None:
        self.eval_tab.set_model_and_dataset(task, best_pt, dataset_path)
        self.autolabel_tab.set_model_path(task, best_pt)

    def _on_anomaly_trained(self, task: TaskType, model_path: str, _unused: str) -> None:
        self.eval_tab.set_model_and_dataset(task, model_path, "")

    def _on_fewshot_model_ready(self, task: TaskType, model_path: str, folder: str) -> None:
        self.autolabel_tab.use_fewshot_model(task, model_path, folder)
        self.tabs.setCurrentWidget(self.autolabel_tab)

    def _on_send_autolabel_to_editor(self, store: ProjectStore, msg: str) -> None:
        self.label_tab.load_external_store(store, msg)
        self.tabs.setCurrentWidget(self.label_tab)

    # --- Safe shutdown: never destroy a QThread that is still running ---
    def _running_workers(self) -> List[QThread]:
        candidates = [
            getattr(self.preprocess_tab, "_worker", None),
            getattr(self.train_tab, "_worker", None),
            getattr(self.eval_tab, "_worker", None),
            getattr(self.anomaly_tab, "_worker", None),
            getattr(self.autolabel_tab, "_worker", None),
        ]
        return [w for w in candidates if isinstance(w, QThread) and w.isRunning()]

    def _save_settings(self) -> None:
        try:
            save_tabs(self._settings_tabs)
            st = app_settings()
            st.setValue("MainWindow/tab_index", self.tabs.currentIndex())
            st.sync()
        except Exception:
            pass  # settings are a convenience; never block closing the app

    def _poll_shutdown(self) -> None:
        if self._running_workers():
            return
        self._shutdown_timer.stop()
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        running = self._running_workers()
        if not running:
            self.label_tab.flush_project()
            self.label_tab.store.save()
            self._save_settings()
            event.accept()
            return
        if not self._closing:
            ans = QMessageBox.question(
                self,
                "Đang có tác vụ chạy",
                f"Đang có {len(running)} tác vụ chạy nền (train / đánh giá / auto label...).\n"
                "Dừng an toàn rồi thoát? (Model tốt nhất đã lưu vẫn được giữ lại.)",
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._closing = True
            for w in running:
                stop = getattr(w, "request_stop", None)
                if callable(stop):
                    stop()
            self.centralWidget().setEnabled(False)
            self.statusBar().showMessage("Đang dừng các tác vụ nền an toàn, ứng dụng sẽ tự đóng...")
            self._shutdown_timer.start()
        event.ignore()
