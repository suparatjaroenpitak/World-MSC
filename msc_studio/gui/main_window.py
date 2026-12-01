"""Main PySide6 Desktop Window for MSC AI 3D Studio."""

from __future__ import annotations

import logging
import os
import subprocess
import uuid
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from msc_studio import __app_name__, __version__
from msc_studio.ai_engines.manager import EngineManager
from msc_studio.blender_worker.presets import GAME_ENGINE_PRESETS
from msc_studio.core.compatibility import run_full_compatibility_check
from msc_studio.core.config import AppConfig
from msc_studio.core.database import StudioDatabase
from msc_studio.core.gpu_monitor import GPUMonitor
from msc_studio.core.logger import setup_logging
from msc_studio.core.models import (
    ExportFormat,
    GenerationRequest,
    GenerationResult,
    JobStatus,
    ViewAngle,
)
from msc_studio.gui.theme import DARK_STYLESHEET
from msc_studio.gui.uv_texture_viewer import UVTextureViewerWidget
from msc_studio.gui.viewport3d import Viewport3DWidget
from msc_studio.image_processing.processor import SUPPORTED_EXTENSIONS
from msc_studio.pipeline.orchestrator import PipelineOrchestrator

logger = logging.getLogger("msc_studio.gui")


class ImageDropZone(QLabel):
    """Drag-and-drop image upload zone supporting PNG, JPG, JPEG, WebP."""

    image_selected = Signal(str)

    def __init__(self, title: str = "ลากรูปภาพมาวางที่นี่ หรือคลิกเพื่อเลือกไฟล์", parent=None) -> None:
        super().__init__(title, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumHeight(170)
        self.setStyleSheet(
            "border: 2px dashed #3b82f6; border-radius: 8px; background-color: #161b22; padding: 8px;"
        )
        self._current_path: Optional[str] = None

    @property
    def current_path(self) -> Optional[str]:
        return self._current_path

    def set_image(self, path: str) -> None:
        p = Path(path)
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return
        self._current_path = str(p)
        pix = QPixmap(str(p))
        if not pix.isNull():
            self.setPixmap(
                pix.scaled(
                    max(140, self.width() - 16),
                    max(140, self.height() - 16),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        self.image_selected.emit(str(p))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if Path(local).suffix.lower() in SUPPORTED_EXTENSIONS:
                self.set_image(local)
                break

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "เลือกรูปภาพต้นฉบับ",
                "",
                "Images (*.png *.jpg *.jpeg *.webp)",
            )
            if path:
                self.set_image(path)


class JobWorkerThread(QThread):
    """Background worker thread running PipelineOrchestrator without freezing GUI."""

    progress_changed = Signal(str, float, str)
    job_finished = Signal(object)

    def __init__(self, orchestrator: PipelineOrchestrator, request: GenerationRequest) -> None:
        super().__init__()
        self.orchestrator = orchestrator
        self.request = request
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        res = self.orchestrator.run_job(
            self.request,
            progress_cb=lambda p, m: self.progress_changed.emit(self.request.job_id, p, m),
            cancel_check=lambda: self._cancelled,
        )
        self.job_finished.emit(res)


class ModelDownloadThread(QThread):
    progress_changed = Signal(float, str)
    finished_download = Signal(bool, str)

    def __init__(self, engine_manager: EngineManager, engine_id: str) -> None:
        super().__init__()
        self.engine_manager = engine_manager
        self.engine_id = engine_id

    def run(self) -> None:
        try:
            eng = self.engine_manager.get(self.engine_id)
            path = eng.download_model(
                progress_cb=lambda p, m: self.progress_changed.emit(p, m)
            )
            self.finished_download.emit(True, f"ดาวน์โหลด {eng.info.display_name} สำเร็จที่ {path}")
        except Exception as exc:
            self.finished_download.emit(False, str(exc))


class MainWindow(QMainWindow):
    log_signal = Signal(str, str)

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.db = StudioDatabase(self.config.db_path)
        self.gpu_monitor = GPUMonitor(self.config.low_vram_threshold_gb)
        self.engine_manager = EngineManager(self.config.models_cache_dir)
        self.orchestrator = PipelineOrchestrator(
            self.config, self.db, self.engine_manager
        )

        self._job_queue: Deque[GenerationRequest] = deque()
        self._active_worker: Optional[JobWorkerThread] = None
        self._download_worker: Optional[ModelDownloadThread] = None
        self._current_raw_mesh: Optional[str] = None
        self._current_processed_mesh: Optional[str] = None
        self._current_output_dir: Optional[str] = None

        self.setWindowTitle(f"{__app_name__} v{__version__}")
        self.resize(1440, 880)
        self.setStyleSheet(DARK_STYLESHEET)

        self.log_signal.connect(self._append_log)
        setup_logging(
            self.config.logs_dir,
            gui_callback=lambda lvl, msg: self.log_signal.emit(lvl, msg),
        )

        self._build_ui()
        self._refresh_engine_status()
        self._refresh_history()
        self._run_startup_diagnostics()

        # Real-time GPU/VRAM monitor timer (every 2 seconds)
        self._gpu_timer = QTimer(self)
        self._gpu_timer.timeout.connect(self._update_gpu_monitor)
        self._gpu_timer.start(2000)
        self._update_gpu_monitor()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)

        # Top Bar: Title + GPU/VRAM Status + Compatibility Check
        top_bar = QHBoxLayout()
        title_lbl = QLabel(f"<b>{__app_name__}</b> — Local Image-to-3D + Blender 5.x")
        title_lbl.setStyleSheet("font-size: 16px; color: #f8fafc;")
        top_bar.addWidget(title_lbl)
        top_bar.addStretch()

        self.gpu_label = QLabel("GPU: กำลังตรวจสอบ...")
        self.gpu_label.setStyleSheet("color: #38bdf8; font-weight: 600;")
        top_bar.addWidget(self.gpu_label)

        self.vram_bar = QProgressBar()
        self.vram_bar.setFixedWidth(160)
        self.vram_bar.setFormat("VRAM %p%")
        top_bar.addWidget(self.vram_bar)

        btn_diag = QPushButton("ตรวจสอบระบบ")
        btn_diag.clicked.connect(self._show_compatibility_dialog)
        top_bar.addWidget(btn_diag)
        root_layout.addLayout(top_bar)

        # Main 3-Column Splitter
        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter, 1)

        # LEFT PANEL: Input Image + AI Engine + Mesh/UV/PBR/Export Settings
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(360)
        left_scroll.setMaximumWidth(450)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_scroll.setWidget(left_panel)
        splitter.addWidget(left_scroll)

        # 1. Image Input (Single & Multi-View)
        img_group = QGroupBox("1. รูปภาพต้นฉบับ (PNG/JPG/JPEG/WebP)")
        img_layout = QVBoxLayout(img_group)
        self.view_tabs = QTabWidget()
        self.view_dropzones: Dict[str, ImageDropZone] = {}
        for view in ViewAngle:
            dz = ImageDropZone(f"ลากภาพ {view.value.upper()} มาวาง หรือคลิกเลือก")
            self.view_dropzones[view.value] = dz
            self.view_tabs.addTab(dz, view.value.upper())
        img_layout.addWidget(self.view_tabs)

        img_opts = QHBoxLayout()
        self.chk_remove_bg = QCheckBox("Remove Background")
        self.chk_remove_bg.setChecked(True)
        self.chk_enhance = QCheckBox("Enhance Image")
        self.chk_enhance.setChecked(True)
        img_opts.addWidget(self.chk_remove_bg)
        img_opts.addWidget(self.chk_enhance)
        img_layout.addLayout(img_opts)
        left_layout.addWidget(img_group)

        # 2. AI Generation Engine
        ai_group = QGroupBox("2. AI Generation Engine")
        ai_form = QFormLayout(ai_group)
        self.engine_combo = QComboBox()
        for info in self.engine_manager.list_infos():
            self.engine_combo.addItem(info.display_name, info.engine_id)
        self.engine_combo.currentIndexChanged.connect(self._refresh_engine_status)
        ai_form.addRow("Engine:", self.engine_combo)

        self.engine_status_lbl = QLabel("")
        self.engine_status_lbl.setWordWrap(True)
        ai_form.addRow("สถานะ:", self.engine_status_lbl)

        dl_row = QHBoxLayout()
        self.btn_download_model = QPushButton("ดาวน์โหลด Model Weights")
        self.btn_download_model.clicked.connect(self._download_selected_model)
        dl_row.addWidget(self.btn_download_model)
        ai_form.addRow("", dl_row)

        self.remote_url_edit = QLineEdit()
        self.remote_url_edit.setPlaceholderText("http://remote-gpu-host:8000/generate")
        ai_form.addRow("Remote URL:", self.remote_url_edit)

        self.chk_low_vram = QCheckBox("Low VRAM Mode (แนะนำสำหรับ RTX 3060 6GB)")
        self.chk_low_vram.setChecked(True)
        ai_form.addRow("", self.chk_low_vram)
        left_layout.addWidget(ai_group)

        # 3. Mesh, Polygon & UV Settings
        mesh_group = QGroupBox("3. Mesh, Polygon & UV Control")
        mesh_form = QFormLayout(mesh_group)
        self.asset_name_edit = QLineEdit("msc_asset")
        mesh_form.addRow("ชื่อโมเดล:", self.asset_name_edit)

        poly_row = QHBoxLayout()
        self.poly_slider = QSlider(Qt.Horizontal)
        self.poly_slider.setRange(500, 1_000_000)
        self.poly_slider.setSingleStep(500)
        self.poly_slider.setValue(25000)
        self.poly_spin = QSpinBox()
        self.poly_spin.setRange(500, 1_000_000)
        self.poly_spin.setSingleStep(500)
        self.poly_spin.setValue(25000)
        self.poly_slider.valueChanged.connect(self.poly_spin.setValue)
        self.poly_spin.valueChanged.connect(self.poly_slider.setValue)
        poly_row.addWidget(self.poly_slider, 1)
        poly_row.addWidget(self.poly_spin)
        mesh_form.addRow("Target Tris:", poly_row)

        self.chk_quad_retopo = QCheckBox("Quad Retopology")
        self.chk_sharp_edges = QCheckBox("Preserve Sharp Edges")
        self.chk_sharp_edges.setChecked(True)
        mesh_form.addRow("", self.chk_quad_retopo)
        mesh_form.addRow("", self.chk_sharp_edges)

        self.uv_combo = QComboBox()
        self.uv_combo.addItem("Smart UV Project", "smart_uv_project")
        self.uv_combo.addItem("Seam-Based Unwrap", "seam_unwrap")
        mesh_form.addRow("UV Method:", self.uv_combo)
        left_layout.addWidget(mesh_group)

        # 4. PBR Texture & Game Ready Export
        exp_group = QGroupBox("4. PBR Texture & Game Ready Export")
        exp_form = QFormLayout(exp_group)
        self.tex_res_combo = QComboBox()
        for res in (512, 1024, 2048, 4096, 8192):
            self.tex_res_combo.addItem(f"{res} x {res}", res)
        self.tex_res_combo.setCurrentText("2048 x 2048")
        exp_form.addRow("Texture Res:", self.tex_res_combo)

        self.chk_pbr = QCheckBox("สร้าง PBR Textures & Principled BSDF")
        self.chk_pbr.setChecked(True)
        exp_form.addRow("", self.chk_pbr)

        self.preset_combo = QComboBox()
        for pid, pcfg in GAME_ENGINE_PRESETS.items():
            self.preset_combo.addItem(pcfg.display_name, pid)
        exp_form.addRow("Game Preset:", self.preset_combo)

        self.format_combo = QComboBox()
        for fmt in ExportFormat:
            self.format_combo.addItem(fmt.value, fmt.value)
        exp_form.addRow("Export Format:", self.format_combo)

        self.chk_lods = QCheckBox("สร้าง LOD0, LOD1, LOD2, LOD3")
        self.chk_collision = QCheckBox("สร้าง Collision Mesh (Convex Hull)")
        self.chk_zip = QCheckBox("สร้าง ZIP Package พร้อม Metadata")
        self.chk_zip.setChecked(True)
        exp_form.addRow("", self.chk_lods)
        exp_form.addRow("", self.chk_collision)
        exp_form.addRow("", self.chk_zip)
        left_layout.addWidget(exp_group)

        # Action Buttons
        btn_row = QHBoxLayout()
        self.btn_generate = QPushButton("เริ่มสร้างโมเดล 3D (เข้าคิว)")
        self.btn_generate.setObjectName("PrimaryButton")
        self.btn_generate.clicked.connect(self._enqueue_generation)
        self.btn_cancel = QPushButton("ยกเลิกงาน")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.clicked.connect(self._cancel_current_job)
        btn_row.addWidget(self.btn_generate, 2)
        btn_row.addWidget(self.btn_cancel, 1)
        left_layout.addLayout(btn_row)
        left_layout.addStretch()

        # CENTER PANEL: 3D Viewport + UV/Texture Preview + Progress
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        splitter.addWidget(center_widget)

        # Viewport Toolbar
        vp_bar = QHBoxLayout()
        for label, mode in [
            ("Clay", Viewport3DWidget.MODE_CLAY),
            ("Wireframe", Viewport3DWidget.MODE_WIREFRAME),
            ("Material", Viewport3DWidget.MODE_MATERIAL),
        ]:
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, m=mode: self.viewport.set_render_mode(m))
            vp_bar.addWidget(b)

        vp_bar.addStretch()
        self.btn_show_before = QPushButton("Before (Raw Mesh)")
        self.btn_show_before.clicked.connect(self._show_before_mesh)
        self.btn_show_after = QPushButton("After (Optimized)")
        self.btn_show_after.clicked.connect(self._show_after_mesh)
        self.btn_open_folder = QPushButton("เปิดโฟลเดอร์ Output")
        self.btn_open_folder.clicked.connect(self._open_output_folder)
        vp_bar.addWidget(self.btn_show_before)
        vp_bar.addWidget(self.btn_show_after)
        vp_bar.addWidget(self.btn_open_folder)
        center_layout.addLayout(vp_bar)

        self.center_tabs = QTabWidget()
        self.viewport = Viewport3DWidget()
        self.uv_viewer = UVTextureViewerWidget()
        self.center_tabs.addTab(self.viewport, "Interactive 3D Viewport")
        self.center_tabs.addTab(self.uv_viewer, "UV / PBR Textures / 3D Render Preview")
        center_layout.addWidget(self.center_tabs, 1)

        # Stats & Progress Bar
        self.stats_label = QLabel("Mesh Stats: รอการสร้างโมเดล...")
        self.stats_label.setStyleSheet(
            "background-color: #1c2129; padding: 6px; border-radius: 4px; color: #cbd5e1;"
        )
        center_layout.addWidget(self.stats_label)

        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_status = QLabel("พร้อมใช้งาน")
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.progress_status, 2)
        center_layout.addLayout(prog_row)

        # RIGHT PANEL: Job Queue, Model History, QA Report, Error Log
        right_tabs = QTabWidget()
        right_tabs.setMinimumWidth(300)
        right_tabs.setMaximumWidth(420)
        splitter.addWidget(right_tabs)

        self.queue_list = QListWidget()
        right_tabs.addTab(self.queue_list, "Job Queue")

        self.history_list = QListWidget()
        self.history_list.itemClicked.connect(self._on_history_selected)
        right_tabs.addTab(self.history_list, "Model History")

        self.qa_text = QPlainTextEdit()
        self.qa_text.setReadOnly(True)
        right_tabs.addTab(self.qa_text, "QA Report")

        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        right_tabs.addTab(self.log_text, "Error / System Log")

        splitter.setSizes([390, 700, 340])

    def _append_log(self, level: str, msg: str) -> None:
        self.log_text.appendPlainText(msg)

    def _run_startup_diagnostics(self) -> None:
        report = run_full_compatibility_check(self.config.blender_path)
        logger.info("Environment Compatibility Check:\n%s", report.format_summary())

    def _show_compatibility_dialog(self) -> None:
        report = run_full_compatibility_check(self.config.blender_path)
        QMessageBox.information(
            self, "Environment Compatibility Check", report.format_summary()
        )

    def _update_gpu_monitor(self) -> None:
        st = self.gpu_monitor.get_status()
        if st.available:
            temp_s = f" | {st.temperature_c:.0f}°C" if st.temperature_c is not None else ""
            util_s = f" | GPU {st.utilization_percent:.0f}%" if st.utilization_percent is not None else ""
            cuda_s = "CUDA OK" if st.cuda_available_in_torch else "PyTorch CPU-only"
            self.gpu_label.setText(
                f"{st.name} ({st.used_vram_mb:.0f}/{st.total_vram_mb:.0f} MB{util_s}{temp_s}) [{cuda_s}]"
            )
            self.vram_bar.setValue(int(st.usage_percent))
        else:
            self.gpu_label.setText("GPU: ไม่พบ NVIDIA GPU (CPU Mode)")
            self.vram_bar.setValue(0)

    def _refresh_engine_status(self) -> None:
        eid = self.engine_combo.currentData()
        eng = self.engine_manager.get(eid)
        if eid == "remote_gpu":
            eng.endpoint_url = self.remote_url_edit.text().strip()
        st = eng.check_status()
        if st.ready:
            self.engine_status_lbl.setStyleSheet("color: #22c55e;")
            self.engine_status_lbl.setText(f"พร้อมใช้งาน ({eng.info.license_name})")
        else:
            self.engine_status_lbl.setStyleSheet("color: #f59e0b;")
            self.engine_status_lbl.setText(f"ยังไม่พร้อม: {st.missing_reason}")
        self.btn_download_model.setEnabled(bool(eng.info.repo_id))

    def _download_selected_model(self) -> None:
        eid = self.engine_combo.currentData()
        if self._download_worker and self._download_worker.isRunning():
            return
        self.btn_download_model.setEnabled(False)
        self._download_worker = ModelDownloadThread(self.engine_manager, eid)
        self._download_worker.progress_changed.connect(
            lambda p, m: (self.progress_bar.setValue(int(p * 100)), self.progress_status.setText(m))
        )
        self._download_worker.finished_download.connect(self._on_download_finished)
        self._download_worker.start()

    def _on_download_finished(self, ok: bool, msg: str) -> None:
        self._refresh_engine_status()
        if ok:
            QMessageBox.information(self, "ดาวน์โหลดโมเดลสำเร็จ", msg)
        else:
            QMessageBox.critical(self, "ดาวน์โหลดโมเดลล้มเหลว", msg)

    def _enqueue_generation(self) -> None:
        images: Dict[str, str] = {}
        for view, dz in self.view_dropzones.items():
            if dz.current_path:
                images[view] = dz.current_path
        if not images:
            QMessageBox.warning(
                self, "ยังไม่ได้เลือกรูปภาพ", "กรุณาลากหรือเลือกรูปภาพอย่างน้อย 1 รูป (Front View)"
            )
            return

        eid = self.engine_combo.currentData()
        req = GenerationRequest(
            job_id=f"job_{uuid.uuid4().hex[:10]}",
            name=self.asset_name_edit.text().strip() or "msc_asset",
            input_images=images,
            engine_id=eid,
            remove_background=self.chk_remove_bg.isChecked(),
            enhance_image=self.chk_enhance.isChecked(),
            low_vram_mode=self.chk_low_vram.isChecked(),
            target_triangles=self.poly_spin.value(),
            quad_retopology=self.chk_quad_retopo.isChecked(),
            preserve_sharp_edges=self.chk_sharp_edges.isChecked(),
            uv_method=self.uv_combo.currentData(),
            texture_resolution=int(self.tex_res_combo.currentData()),
            generate_pbr=self.chk_pbr.isChecked(),
            generate_lods=self.chk_lods.isChecked(),
            generate_collision=self.chk_collision.isChecked(),
            game_preset=self.preset_combo.currentData(),
            export_formats=[self.format_combo.currentData()],
            create_zip_package=self.chk_zip.isChecked(),
            remote_endpoint=self.remote_url_edit.text().strip() or None,
        )

        self._job_queue.append(req)
        self.queue_list.addItem(f"[QUEUED] {req.name} ({req.engine_id}) — {req.job_id}")
        self._process_next_job()

    def _process_next_job(self) -> None:
        if self._active_worker and self._active_worker.isRunning():
            return
        if not self._job_queue:
            return

        req = self._job_queue.popleft()
        self.progress_bar.setValue(0)
        self.progress_status.setText(f"เริ่มงาน {req.name}...")
        self._active_worker = JobWorkerThread(self.orchestrator, req)
        self._active_worker.progress_changed.connect(self._on_job_progress)
        self._active_worker.job_finished.connect(self._on_job_finished)
        self._active_worker.start()

    def _cancel_current_job(self) -> None:
        if self._active_worker and self._active_worker.isRunning():
            self._active_worker.cancel()
            self.progress_status.setText("กำลังยกเลิกงาน...")

    def _on_job_progress(self, job_id: str, pct: float, msg: str) -> None:
        self.progress_bar.setValue(int(pct * 100))
        self.progress_status.setText(msg)

    def _on_job_finished(self, result: GenerationResult) -> None:
        self._refresh_history()
        if result.status == JobStatus.COMPLETED:
            self._display_result(result)
            self.statusBar().showMessage(
                f"สร้างโมเดล {result.job_id} สำเร็จใน {result.elapsed_seconds:.1f}s", 8000
            )
        elif result.status == JobStatus.CANCELLED:
            self.statusBar().showMessage(f"ยกเลิกงาน {result.job_id}", 5000)
        else:
            QMessageBox.critical(
                self,
                "การสร้างโมเดลล้มเหลว",
                result.error_message or "เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ",
            )
        self._process_next_job()

    def _display_result(self, result: GenerationResult) -> None:
        self._current_raw_mesh = result.raw_mesh_path
        primary = next(iter(result.processed_mesh_paths.values()), None)
        self._current_processed_mesh = primary
        if primary:
            self._current_output_dir = str(Path(primary).parent.parent)
            try:
                self.viewport.load_mesh(primary, label=f"After ({Path(primary).name})")
            except Exception as exc:
                logger.error("Viewport load error: %s", exc)

        self.uv_viewer.set_previews(
            render_preview=result.render_preview_path,
            uv_preview=result.uv_preview_path,
            texture_paths=result.texture_paths,
            is_estimated_pbr=result.is_estimated_pbr,
        )

        if result.stats_before and result.stats_after:
            sb, sa = result.stats_before, result.stats_after
            self.stats_label.setText(
                f"Before: {sb.vertices:,}V / {sb.faces:,}F / {sb.triangles:,}T  -->  "
                f"After: {sa.vertices:,}V / {sa.edges:,}E / {sa.faces:,}F / {sa.triangles:,}T "
                f"| Deviation: {sa.shape_deviation_ratio:.4f} | UV Overlap: {sa.uv_overlap_ratio*100:.1f}%"
            )

        if result.qa_report:
            lines = [result.qa_report.summary, ""]
            for c in result.qa_report.checks:
                mark = "PASS" if c.passed else "FAIL"
                lines.append(f"[{mark}] ({c.severity.upper()}) {c.name}: {c.message}")
            self.qa_text.setPlainText("\n".join(lines))

    def _show_before_mesh(self) -> None:
        if self._current_raw_mesh and Path(self._current_raw_mesh).is_file():
            self.viewport.load_mesh(self._current_raw_mesh, label="Before (Raw AI Mesh)")

    def _show_after_mesh(self) -> None:
        if self._current_processed_mesh and Path(self._current_processed_mesh).is_file():
            self.viewport.load_mesh(self._current_processed_mesh, label="After (Optimized Mesh)")

    def _open_output_folder(self) -> None:
        target = self._current_output_dir or str(self.config.outputs_dir)
        if os.path.isdir(target):
            subprocess.Popen(["explorer", target])

    def _refresh_history(self) -> None:
        self.history_list.clear()
        for job in self.db.list_jobs(limit=50):
            item = QListWidgetItem(
                f"[{job['status'].upper()}] {job['name']} ({job['engine_id']}) — {job['job_id']}"
            )
            item.setData(Qt.UserRole, job["job_id"])
            self.history_list.addItem(item)

    def _on_history_selected(self, item: QListWidgetItem) -> None:
        job_id = item.data(Qt.UserRole)
        rec = self.db.get_job(job_id)
        if not rec:
            return
        self._current_raw_mesh = rec.get("raw_mesh_path")
        proc_paths = rec.get("processed_mesh_paths") or {}
        primary = next(iter(proc_paths.values()), None)
        self._current_processed_mesh = primary
        if primary and Path(primary).is_file():
            self._current_output_dir = str(Path(primary).parent.parent)
            try:
                self.viewport.load_mesh(primary, label=f"{rec['name']} ({Path(primary).name})")
            except Exception as exc:
                logger.error("Failed to load history mesh: %s", exc)
        self.uv_viewer.set_previews(
            render_preview=rec.get("render_preview_path"),
            uv_preview=rec.get("uv_preview_path"),
            texture_paths=rec.get("texture_paths") or {},
            is_estimated_pbr=bool(rec.get("is_estimated_pbr")),
        )
