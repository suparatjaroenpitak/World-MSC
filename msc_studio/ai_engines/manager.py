"""Registry and lifecycle manager for all AI Generation Engines."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from msc_studio.ai_engines.base import AIEngineBase, EngineInfo, EngineInstallStatus
from msc_studio.ai_engines.custom_adapter import CustomModelAdapter, RemoteGPUEngine
from msc_studio.ai_engines.hunyuan3d_engine import Hunyuan3D20Engine, Hunyuan3D21Engine
from msc_studio.ai_engines.trellis_engine import Trellis2Engine
from msc_studio.ai_engines.triposr_engine import TripoSREngine


class EngineManager:
    def __init__(self, models_cache_dir: Path, remote_endpoint: Optional[str] = None) -> None:
        self.models_cache_dir = Path(models_cache_dir)
        self._engines: Dict[str, AIEngineBase] = {}
        self.register(TripoSREngine(self.models_cache_dir))
        self.register(Hunyuan3D20Engine(self.models_cache_dir))
        self.register(Hunyuan3D21Engine(self.models_cache_dir))
        self.register(Trellis2Engine(self.models_cache_dir))
        self.register(CustomModelAdapter(self.models_cache_dir))
        self.register(RemoteGPUEngine(self.models_cache_dir, endpoint_url=remote_endpoint))

    def register(self, engine: AIEngineBase) -> None:
        self._engines[engine.info.engine_id] = engine

    def get(self, engine_id: str) -> AIEngineBase:
        if engine_id not in self._engines:
            raise KeyError(f"ไม่พบ AI Engine '{engine_id}'")
        return self._engines[engine_id]

    def list_infos(self) -> List[EngineInfo]:
        return [e.info for e in self._engines.values()]

    def list_statuses(self) -> Dict[str, EngineInstallStatus]:
        return {eid: eng.check_status() for eid, eng in self._engines.items()}

    def unload_all(self) -> None:
        for eng in self._engines.values():
            eng.unload()
