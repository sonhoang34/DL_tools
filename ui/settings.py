"""
Remember the user's inputs between sessions (paths, training parameters, devices, ...).

Every editable input widget stored as an attribute of a tab is persisted automatically under
"<TabClass>/<attribute>" in an INI file next to the app (git-ignored), so new widgets are
picked up without extra code. Combo boxes are restored by visible text, combos first, so that
dependent lists (task -> backend -> model) are filled before their children are restored.
"""
from __future__ import annotations

import os
from typing import Iterable, List, Tuple

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit, QSlider, QSpinBox, QWidget

from core.io_utils import get_app_dir

SETTINGS_FILE = ".vtdl_settings.ini"
_PERSISTED_TYPES = (QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox, QSlider)
# Attributes that must not be restored (transient or derived values)
_SKIP = {"img_search_edit"}


def app_settings() -> QSettings:
    # VTDL_SETTINGS_FILE lets tests (or a second profile) use a separate file
    path = os.environ.get("VTDL_SETTINGS_FILE") or str(get_app_dir() / SETTINGS_FILE)
    return QSettings(path, QSettings.Format.IniFormat)


def _widgets(tab: QWidget) -> List[Tuple[str, QWidget]]:
    out = []
    for name, w in vars(tab).items():
        if name in _SKIP or not isinstance(w, _PERSISTED_TYPES):
            continue
        if isinstance(w, QLineEdit) and w.isReadOnly():
            continue
        out.append((name, w))
    return out


def save_tabs(tabs: Iterable[QWidget]) -> None:
    st = app_settings()
    for tab in tabs:
        prefix = type(tab).__name__
        for name, w in _widgets(tab):
            key = f"{prefix}/{name}"
            if isinstance(w, QComboBox):
                st.setValue(key, w.currentText())
            elif isinstance(w, QLineEdit):
                st.setValue(key, w.text())
            elif isinstance(w, QCheckBox):
                st.setValue(key, bool(w.isChecked()))
            elif isinstance(w, (QSpinBox, QDoubleSpinBox, QSlider)):
                st.setValue(key, w.value())
    st.sync()


def restore_tabs(tabs: Iterable[QWidget]) -> None:
    st = app_settings()
    for tab in tabs:
        prefix = type(tab).__name__
        items = _widgets(tab)
        # Pass 1: combos in creation order (parents before children); pass 2: everything else
        ordered = [it for it in items if isinstance(it[1], QComboBox)] + [it for it in items if not isinstance(it[1], QComboBox)]
        for name, w in ordered:
            key = f"{prefix}/{name}"
            if not st.contains(key):
                continue
            val = st.value(key)
            try:
                if isinstance(w, QComboBox):
                    idx = w.findText(str(val))
                    if idx >= 0 and idx != w.currentIndex():
                        w.setCurrentIndex(idx)
                elif isinstance(w, QLineEdit):
                    w.setText(str(val or ""))
                elif isinstance(w, QCheckBox):
                    w.setChecked(str(val).lower() in ("true", "1"))
                elif isinstance(w, QDoubleSpinBox):
                    w.setValue(float(val))
                elif isinstance(w, (QSpinBox, QSlider)):
                    w.setValue(int(float(val)))
            except Exception:
                continue  # a bad stored value must never break startup
