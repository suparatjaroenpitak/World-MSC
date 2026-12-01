"""UV Layout Preview, Real 3D Render Preview, and PBR Texture Channel Viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class UVTextureViewerWidget(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._images: Dict[str, str] = {}
        self._is_estimated_pbr: bool = False

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("เลือกภาพ:"))
        self.channel_combo = QComboBox()
        self.channel_combo.currentTextChanged.connect(self._refresh_image)
        top.addWidget(self.channel_combo, 1)

        self.pbr_badge = QLabel("")
        self.pbr_badge.setStyleSheet("color: #f59e0b; font-weight: 600;")
        top.addWidget(self.pbr_badge)
        layout.addLayout(top)

        self.image_label = QLabel("ยังไม่มีภาพ UV / Texture / 3D Render Preview")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet(
            "background-color: #0f1318; border: 1px solid #2a313d; border-radius: 6px;"
        )
        self.image_label.setMinimumHeight(260)
        layout.addWidget(self.image_label, 1)

    def set_previews(
        self,
        render_preview: Optional[str] = None,
        uv_preview: Optional[str] = None,
        texture_paths: Optional[Dict[str, str]] = None,
        is_estimated_pbr: bool = False,
    ) -> None:
        self._images.clear()
        self._is_estimated_pbr = is_estimated_pbr

        if render_preview and Path(render_preview).is_file():
            self._images["3D Mesh Render Preview"] = render_preview
        if uv_preview and Path(uv_preview).is_file():
            self._images["UV Layout Preview"] = uv_preview
        for ch, path in (texture_paths or {}).items():
            if path and Path(path).is_file():
                label = f"PBR: {ch.replace('_', ' ').title()}"
                self._images[label] = path

        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        self.channel_combo.addItems(list(self._images.keys()))
        self.channel_combo.blockSignals(False)

        self.pbr_badge.setText("Estimated PBR" if is_estimated_pbr else "")
        self._refresh_image()

    def _refresh_image(self) -> None:
        key = self.channel_combo.currentText()
        path = self._images.get(key)
        if not path or not Path(path).is_file():
            self.image_label.setText("ยังไม่มีภาพ Preview")
            self.image_label.setPixmap(QPixmap())
            return

        pix = QPixmap(path)
        if pix.isNull():
            self.image_label.setText(f"ไม่สามารถโหลดภาพ: {path}")
            return
        scaled = pix.scaled(
            max(200, self.image_label.width() - 12),
            max(200, self.image_label.height() - 12),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_image()
