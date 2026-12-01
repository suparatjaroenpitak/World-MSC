"""Modular adapter for Microsoft TRELLIS.2 (strict installation & VRAM verification)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, Optional

from PIL import Image

from msc_studio.ai_engines.base import (
    AIEngineBase,
    EngineInfo,
    EngineInstallStatus,
    MeshGenerationOutput,
    ModelNotInstalledError,
    ProgressCallback,
)
from msc_studio.core.gpu_monitor import GPUMonitor

logger = logging.getLogger("msc_studio.ai_engines.trellis")


class Trellis2Engine(AIEngineBase):
    """Adapter for Microsoft TRELLIS.2 (requires >=12GB VRAM locally or Remote GPU)."""

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            engine_id="trellis_2",
            display_name="Microsoft TRELLIS.2",
            description="Structured 3D Latents (แนะนำ VRAM >= 12GB หรือใช้งานผ่าน Remote GPU Server)",
            license_name="MIT (Code) / Check model weights license",
            repo_id="microsoft/TRELLIS-image-large",
            min_vram_gb=12.0,
            supports_multiview=True,
            supports_native_pbr=True,
            is_remote=False,
        )

    def _is_package_installed(self) -> bool:
        try:
            import trellis  # type: ignore # noqa: F401
            return True
        except ImportError:
            return False

    def _has_cached_weights(self) -> bool:
        if not self.engine_cache_dir.is_dir():
            return False
        files = list(self.engine_cache_dir.rglob("*.safetensors"))
        return any(f.stat().st_size > 1_000_000 for f in files)

    def check_status(self) -> EngineInstallStatus:
        code_ok = self._is_package_installed()
        weights_ok = self._has_cached_weights()
        reasons = []
        if not code_ok:
            reasons.append("ยังไม่ได้ติดตั้งแพ็กเกจ microsoft/TRELLIS (trellis + spconv)")
        if not weights_ok:
            reasons.append(f"ยังไม่ได้ดาวน์โหลด weights ไปที่ {self.engine_cache_dir}")
        return EngineInstallStatus(
            engine_id=self.info.engine_id,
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
                f"ไม่สามารถรัน Microsoft TRELLIS.2 ได้: {status.missing_reason}"
            )

        from trellis.pipelines import TrellisImageTo3DPipeline  # type: ignore
        from trellis.utils import postprocessing_utils  # type: ignore

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_glb = output_dir / "trellis2_raw.glb"

        front_path = image_paths.get("front") or next(iter(image_paths.values()))
        image = Image.open(front_path).convert("RGBA")

        def _run(_use_low_vram: bool) -> Path:
            if cancel_check and cancel_check():
                raise InterruptedError("ผู้ใช้ยกเลิกการทำงาน")
            if progress_cb:
                progress_cb(0.20, "กำลังโหลด Microsoft TRELLIS.2...")
            pipeline = TrellisImageTo3DPipeline.from_pretrained(str(self.engine_cache_dir))
            pipeline.cuda()
            if progress_cb:
                progress_cb(0.60, "กำลังสร้าง 3D Mesh + PBR ด้วย TRELLIS.2...")
            outputs = pipeline.run(image, seed=42)
            glb = postprocessing_utils.to_glb(
                outputs["gaussian"][0],
                outputs["mesh"][0],
                simplify=0.95,
                texture_size=1024,
            )
            glb.export(str(out_glb))
            del pipeline
            GPUMonitor.clear_vram_cache()
            return out_glb

        mesh_file = GPUMonitor.run_with_oom_recovery(_run, initial_low_vram=low_vram_mode)
        if progress_cb:
            progress_cb(1.0, "สร้าง Raw Mesh ด้วย TRELLIS.2 สำเร็จ")
        return MeshGenerationOutput(
            mesh_path=str(mesh_file),
            engine_id=self.info.engine_id,
            has_vertex_colors=False,
        )
