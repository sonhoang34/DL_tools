from __future__ import annotations

DARK_INDUSTRIAL_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #0F141A;
    color: #E6EDF3;
    font-family: "Segoe UI", "Roboto", sans-serif;
    font-size: 13px;
}

QTabWidget::pane {
    border: 1px solid #26303D;
    background-color: #131921;
    border-radius: 6px;
}

QTabBar::tab {
    background-color: #161D26;
    color: #9FB0C3;
    padding: 9px 18px;
    margin-right: 4px;
    border: 1px solid #26303D;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #1F6FEB;
    color: #FFFFFF;
    border-color: #388BFD;
}

QTabBar::tab:hover:!selected {
    background-color: #1E2733;
    color: #E6EDF3;
}

QGroupBox {
    border: 1px solid #26303D;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #79C0FF;
    background-color: #151C24;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}

QPushButton {
    background-color: #212B36;
    color: #E6EDF3;
    border: 1px solid #344252;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2B3847;
    border-color: #4E637A;
}

QPushButton:pressed {
    background-color: #1A222B;
}

QPushButton:disabled {
    background-color: #161C24;
    color: #5C6B7A;
    border-color: #232C38;
}

QPushButton[accent="primary"] {
    background-color: #1F6FEB;
    border-color: #388BFD;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton[accent="primary"]:hover {
    background-color: #388BFD;
}

QPushButton[accent="success"] {
    background-color: #238636;
    border-color: #2EA043;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton[accent="success"]:hover {
    background-color: #2EA043;
}

QPushButton[accent="danger"] {
    background-color: #B62324;
    border-color: #DA3633;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton[accent="danger"]:hover {
    background-color: #DA3633;
}

QPushButton[accent="warning"] {
    background-color: #9E6A03;
    border-color: #D29922;
    color: #FFFFFF;
    font-weight: 600;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QPlainTextEdit {
    background-color: #0D1117;
    color: #E6EDF3;
    border: 1px solid #303B4A;
    border-radius: 4px;
    padding: 5px 8px;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #388BFD;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QListWidget, QTableWidget {
    background-color: #0D1117;
    color: #E6EDF3;
    border: 1px solid #26303D;
    border-radius: 4px;
    alternate-background-color: #131A22;
}

QListWidget::item:selected, QTableWidget::item:selected {
    background-color: #1F6FEB;
    color: #FFFFFF;
}

QHeaderView::section {
    background-color: #1B232E;
    color: #9FB0C3;
    padding: 6px;
    border: none;
    border-right: 1px solid #26303D;
    border-bottom: 1px solid #26303D;
    font-weight: 600;
}

QProgressBar {
    border: 1px solid #26303D;
    border-radius: 4px;
    background-color: #0D1117;
    text-align: center;
    color: #E6EDF3;
    height: 18px;
}

QProgressBar::chunk {
    background-color: #238636;
    border-radius: 3px;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #26303D;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #388BFD;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}

QCheckBox {
    spacing: 6px;
}

QSplitter::handle {
    background-color: #212B36;
}

QStatusBar {
    background-color: #0B0F14;
    color: #9FB0C3;
    border-top: 1px solid #26303D;
}
"""
