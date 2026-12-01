"""Unit tests ensuring uninstalled AI engines NEVER fake success."""

from __future__ import annotations

from pathlib import Path

import pytest

from msc_studio.ai_engines.base import ModelNotInstalledError
from msc_studio.ai_engines.manager import EngineManager


def test_uninstalled_engines_raise_strict_error(tmp_path: Path):
    cache_dir = tmp_path / "empty_cache"
    manager = EngineManager(cache_dir)
    dummy_img = tmp_path / "img.png"
    dummy_img.write_bytes(b"placeholder")

    for engine_id in ("triposr", "hunyuan3d_2_0", "hunyuan3d_2_1", "trellis_2", "custom_adapter", "remote_gpu"):
        eng = manager.get(engine_id)
        status = eng.check_status()
        assert status.ready is False, f"{engine_id} should not be ready in an empty cache"
        with pytest.raises(ModelNotInstalledError):
            eng.generate_mesh(
                image_paths={"front": str(dummy_img)},
                output_dir=tmp_path / f"out_{engine_id}",
            )
