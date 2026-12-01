"""Modular adapters for Hunyuan3D 2.0 and Hunyuan3D 2.1 (strict install verification)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, Optional

from msc_studio.ai_engines.base import (
    AIEngineBase,
    EngineInfo,
    EngineInstallStatus,
    MeshGenerationOutput,
    ModelNotInstalledError,
    ProgressCallback,
)
from msc_studio.core.gpu_monitor import GPUMonitor

logger = logging.getLogger("msc_studio.ai_engines.hunyuan3d")


class _Hunyuan3DBaseEngine(AIEngineBase):
    """Shared local execution logic for Hunyuan3D 2.x family."""

    VERSION_TAG: str = "2.0"
    REPO_ID: str = "tencent/Hunyuan3D-2"
    ENGINE_ID: str = "hunyuan3d_2_0"
    DISPLAY_NAME: str = "Hunyuan3D 2.0"

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            engine_id=self.ENGINE_ID,
            display_name=self.DISPLAY_NAME,
            description=f"Tencent {self.DISPLAY_NAME} (รองรับ Single/Multi-View, ต้องตรวจสอบ Community License ก่อนใช้เชิงพาณิชย์)",
            license_name="Tencent Hunyuan 3D Community License",
            repo_id=self.REPO_ID,
            min_vram_gb=6.0,
            supports_multiview=True,
            supports_native_pbr=(self.VERSION_TAG == "2.1"),
            is_remote=False,
        )

    def _is_package_installed(self) -> bool:
        try:
            import hy3dgen  # type: ignore # noqa: F401
            return True
        except ImportError:
            return False

    def _has_cached_weights(self) -> bool:
        if not self.engine_cache_dir.is_dir():
            return False
        weight_files = list(self.engine_cache_dir.rglob("*.safetensors")) + list(
            self.engine_cache_dir.rglob("*.ckpt")
        )
        return any(f.stat().st_size > 1_000_000 for f in weight_files)

    def check_status(self) -> EngineInstallStatus:
        code_ok = self._is_package_installed()
        weights_ok = self._has_cached_weights()
        reasons = []
        if not code_ok:
            reasons.append(
                f"ยังไม่ได้ติดตั้งแพ็กเกจ hy3dgen สำหรับ {self.DISPLAY_NAME} (ติดตั้งจาก GitHub Tencent-Hunyuan)"
            )
        if not weights_ok:
            reasons.append(
                f"ยังไม่ได้ดาวน์โหลด weights {self.REPO_ID} ลงใน {self.engine_cache_dir}"
            )
        return EngineInstallStatus(
            engine_id=self.ENGINE_ID,
            code_installed=code_ok,
            weights_cached=weights_ok,
            ready=code_ok and weights_ok,
            cache_path=str(self.engine_cache_dir),
            missing_reason="; ".join(reasons) if reasons else None,
        )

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
        status = self.check_status()
        if not status.ready:
            raise ModelNotInstalledError(
                f"ไม่สามารถรัน {self.DISPLAY_NAME} ได้: {status.missing_reason}"
            )

        import torch  # type: ignore
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_mesh_path = output_dir / f"{self.ENGINE_ID}_raw.glb"

        if progress_cb:
            progress_cb(0.15, f"กำลังโหลด {self.DISPLAY_NAME} pipeline...")

        def _run(use_low_vram: bool) -> Path:
            if cancel_check and cancel_check():
                raise InterruptedError("ผู้ใช้ยกเลิกการทำงาน")
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                str(self.engine_cache_dir),
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            if use_low_vram and hasattr(pipeline, "enable_model_cpu_offload"):
                pipeline.enable_model_cpu_offload()
            elif torch.cuda.is_available():
                pipeline.to("cuda")

            if progress_cb:
                progress_cb(0.55, f"กำลังสร้าง 3D Geometry ด้วย {self.DISPLAY_NAME}...")

            if len(image_paths) > 1:
                image_arg = dict(image_paths)
            else:
                image_arg = image_paths.get("front") or next(iter(image_paths.values()))

            mesh = pipeline(image=image_arg, octree_resolution=mc_resolution)[0]
            mesh.export(str(out_mesh_path))
            del pipeline
            GPUMonitor.clear_vram_cache()
            return out_mesh_path

        mesh_file = GPUMonitor.run_with_oom_recovery(_run, initial_low_vram=low_vram_mode)
        if progress_cb:
            progress_cb(1.0, f"สร้าง Raw Mesh ด้วย {self.DISPLAY_NAME} สำเร็จ")
        return MeshGenerationOutput(
            mesh_path=str(mesh_file),
            engine_id=self.ENGINE_ID,
            has_vertex_colors=False,
        )


class Hunyuan3D20Engine(_Hunyuan3DBaseEngine):
    VERSION_TAG = "2.0"
    REPO_ID = "tencent/Hunyuan3D-2"
    ENGINE_ID = "hunyuan3d_2_0"
    DISPLAY_NAME = "Hunyuan3D 2.0"


class Hunyuan3D21Engine(_Hunyuan3DBaseEngine):
    VERSION_TAG = "2.1"
    REPO_ID = "tencent/Hunyuan3D-2.1"
    ENGINE_ID = "hunyuan3d_2_1"
    DISPLAY_NAME = "Hunyuan3D 2.1 (PBR)"
