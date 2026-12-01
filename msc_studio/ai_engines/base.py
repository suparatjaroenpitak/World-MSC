"""Base interfaces, model registry, downloader, and strict installation errors."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("msc_studio.ai_engines")

ProgressCallback = Callable[[float, str], None]


class ModelNotInstalledError(RuntimeError):
    """Raised strictly when a requested AI engine or its model weights are not installed."""


@dataclass
class EngineInfo:
    engine_id: str
    display_name: str
    description: str
    license_name: str
    repo_id: Optional[str]
    min_vram_gb: float
    supports_multiview: bool = False
    supports_native_pbr: bool = False
    is_remote: bool = False


@dataclass
class EngineInstallStatus:
    engine_id: str
    code_installed: bool
    weights_cached: bool
    ready: bool
    cache_path: Optional[str] = None
    missing_reason: Optional[str] = None


@dataclass
class MeshGenerationOutput:
    mesh_path: str
    engine_id: str
    has_vertex_colors: bool = False
    native_pbr_textures: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)


class AIEngineBase(ABC):
    """Abstract base class for all local and remote Image-to-3D engines."""

    def __init__(self, models_cache_dir: Path) -> None:
        self.models_cache_dir = Path(models_cache_dir)
        self.models_cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    @abstractmethod
    def info(self) -> EngineInfo:
        ...

    @property
    def engine_cache_dir(self) -> Path:
        d = self.models_cache_dir / self.info.engine_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    @abstractmethod
    def check_status(self) -> EngineInstallStatus:
        """Strictly inspect whether both runtime code and model weights are installed."""
        ...

    def download_model(
        self,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> Path:
        """Download model weights from Hugging Face Hub into local model cache."""
        if not self.info.repo_id:
            raise NotImplementedError(
                f"Engine '{self.info.display_name}' ไม่มี Hugging Face repo สำหรับดาวน์โหลดอัตโนมัติ"
            )
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise ModelNotInstalledError(
                "ยังไม่ได้ติดตั้ง huggingface-hub — กรุณารัน Setup.bat"
            ) from exc

        if progress_cb:
            progress_cb(0.05, f"กำลังดาวน์โหลดโมเดล {self.info.repo_id}...")

        local_dir = self.engine_cache_dir
        snapshot_download(
            repo_id=self.info.repo_id,
            local_dir=str(local_dir),
        )
        if progress_cb:
            progress_cb(1.0, f"ดาวน์โหลดโมเดล {self.info.display_name} สำเร็จ")
        return local_dir

    @abstractmethod
    def generate_mesh(
        self,
        image_paths: Dict[str, str],
        output_dir: Path,
        low_vram_mode: bool = True,
        mc_resolution: int = 256,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        extra_options: Optional[Dict[str, object]] = None,
    ) -> MeshGenerationOutput:
        """Generate a real 3D mesh from input image(s). MUST NOT fabricate placeholder geometry."""
        ...

    def unload(self) -> None:
        """Release model memory from GPU/CPU."""
        return None
