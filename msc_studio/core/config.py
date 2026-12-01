"""Application configuration and directory management."""

from __future__ import annotations

import glob
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def detect_blender_executable(preferred: Optional[str] = None) -> Optional[str]:
    """Find installed Blender 5.x (or fallback 4.x+) executable on Windows."""
    if preferred and os.path.isfile(preferred):
        return preferred

    env_path = os.environ.get("MSC_BLENDER_PATH") or os.environ.get("BLENDER_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path

    # Search Program Files for Blender 5.x first (highest version first)
    candidates: list[str] = []
    for base in [
        r"C:\Program Files\Blender Foundation",
        r"C:\Program Files (x86)\Blender Foundation",
    ]:
        if os.path.isdir(base):
            matches = glob.glob(os.path.join(base, "Blender *", "blender.exe"))
            candidates.extend(matches)

    # Sort descending so Blender 5.2 > Blender 5.0 > Blender 4.x
    candidates.sort(reverse=True)
    for cand in candidates:
        if os.path.isfile(cand):
            return cand

    which_blender = shutil.which("blender")
    if which_blender:
        return which_blender

    return None


@dataclass
class AppConfig:
    project_root: Path = field(default_factory=get_project_root)
    data_dir: Path = field(init=False)
    models_cache_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)
    temp_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    db_path: Path = field(init=False)
    blender_path: Optional[str] = field(default=None)

    # Hardware defaults tuned for RTX 3060 Laptop 6GB VRAM
    low_vram_threshold_gb: float = 6.5
    default_engine: str = "triposr"
    default_target_triangles: int = 25000
    default_texture_resolution: int = 2048
    default_export_format: str = "GLB"
    default_game_preset: str = "blender"

    def __post_init__(self) -> None:
        self.data_dir = self.project_root / "workspace_data"
        self.models_cache_dir = self.data_dir / "models_cache"
        self.outputs_dir = self.data_dir / "outputs"
        self.temp_dir = self.data_dir / "temp"
        self.logs_dir = self.data_dir / "logs"
        self.db_path = self.data_dir / "msc_studio.db"
        if self.blender_path is None:
            self.blender_path = detect_blender_executable()
        self.ensure_directories()

    def ensure_directories(self) -> None:
        for d in (
            self.data_dir,
            self.models_cache_dir,
            self.outputs_dir,
            self.temp_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
