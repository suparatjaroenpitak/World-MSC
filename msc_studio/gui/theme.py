"""Professional Dark Mode QSS stylesheet inspired by Blender / Meshy / Tripo3D."""

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #14171c;
    color: #e6ebf2;
    font-family: "Segoe UI", "Tahoma", sans-serif;
    font-size: 13px;
}

QGroupBox {
    border: 1px solid #2a313d;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 600;
    color: #8ab4f8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}

QPushButton {
    background-color: #242b36;
    border: 1px solid #384354;
    border-radius: 5px;
    padding: 6px 12px;
    color: #e6ebf2;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2f3948;
    border-color: #5b9bd5;
}

QPushButton:pressed {
    background-color: #1d242e;
}

QPushButton#PrimaryButton {
    background-color: #2563eb;
    border: 1px solid #3b82f6;
    color: #ffffff;
    font-weight: 700;
    padding: 9px 16px;
}

QPushButton#PrimaryButton:hover {
    background-color: #1d4ed8;
}

QPushButton#DangerButton {
    background-color: #7f1d1d;
    border: 1px solid #dc2626;
    color: #fee2e2;
}

QPushButton#DangerButton:hover {
    background-color: #991b1b;
}

QComboBox, QSpinBox, QLineEdit, QTextEdit, QPlainTextEdit, QListWidget, QTableWidget {
    background-color: #1c2129;
    border: 1px solid #2f3846;
    border-radius: 4px;
    padding: 4px 6px;
    color: #e6ebf2;
}

QTabWidget::pane {
    border: 1px solid #2a313d;
    background-color: #181c23;
}

QTabBar::tab {
    background-color: #1c2129;
    color: #9aa7b8;
    padding: 7px 14px;
    border: 1px solid #2a313d;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}

QTabBar::tab:selected {
    background-color: #262e3a;
    color: #ffffff;
    font-weight: 600;
}

QProgressBar {
    border: 1px solid #2f3846;
    border-radius: 4px;
    background-color: #1c2129;
    text-align: center;
    height: 18px;
}

QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 3px;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #2a313d;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #3b82f6;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}

QStatusBar {
    background-color: #101318;
    border-top: 1px solid #252c37;
}
"""
