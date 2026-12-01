"""Real TripoSR Local GPU Engine with Model Cache, Low VRAM Mode, and OOM Recovery."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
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

logger = logging.getLogger("msc_studio.ai_engines.triposr")


class TripoSREngine(AIEngineBase):
    """Default local Image-to-3D engine powered by stabilityai/TripoSR."""

    def __init__(self, models_cache_dir: Path, third_party_dir: Optional[Path] = None) -> None:
        super().__init__(models_cache_dir)
        self._third_party_dir = third_party_dir or (
            Path(__file__).resolve().parent.parent.parent / "third_party" / "TripoSR"
        )
        self._model = None
        self._loaded_device: Optional[str] = None

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            engine_id="triposr",
            display_name="TripoSR (Default Local)",
            description="Single-image to 3D feed-forward reconstruction (MIT License, เหมาะกับ RTX 3060 6GB)",
            license_name="MIT",
            repo_id="stabilityai/TripoSR",
            min_vram_gb=4.5,
            supports_multiview=False,
            supports_native_pbr=False,
            is_remote=False,
        )

    def _ensure_tsr_on_path(self) -> None:
        if self._third_party_dir.is_dir():
            p = str(self._third_party_dir)
            if p not in sys.path:
                sys.path.insert(0, p)

    def _is_tsr_importable(self) -> tuple[bool, Optional[str]]:
        self._ensure_tsr_on_path()
        try:
            import torch  # noqa: F401
        except ImportError:
            return False, "ยังไม่ได้ติดตั้ง PyTorch"
        try:
            from tsr.system import TSR  # type: ignore # noqa: F401
            return True, None
        except ImportError:
            return (
                False,
                "ไม่พบแพ็กเกจ TripoSR (tsr) — รัน Setup.bat เพื่อโคลน VAST-AI-Research/TripoSR และติดตั้ง dependencies",
            )

    def _has_cached_weights(self) -> bool:
        ckpt = self.engine_cache_dir / "model.ckpt"
        cfg = self.engine_cache_dir / "config.yaml"
        return ckpt.is_file() and cfg.is_file() and ckpt.stat().st_size > 1_000_000

    def check_status(self) -> EngineInstallStatus:
        code_ok, code_err = self._is_tsr_importable()
        weights_ok = self._has_cached_weights()

        reasons = []
        if not code_ok and code_err:
            reasons.append(code_err)
        if not weights_ok:
            reasons.append(
                f"ยังไม่ได้ดาวน์โหลดไฟล์น้ำหนักโมเดล stabilityai/TripoSR ไปที่ {self.engine_cache_dir}"
            )

        return EngineInstallStatus(
            engine_id=self.info.engine_id,
            code_installed=code_ok,
            weights_cached=weights_ok,
            ready=code_ok and weights_ok,
            cache_path=str(self.engine_cache_dir),
            missing_reason="; ".join(reasons) if reasons else None,
        )

    def _load_model(self, device: str, chunk_size: int) -> None:
        self._ensure_tsr_on_path()
        from tsr.system import TSR  # type: ignore

        if self._model is not None and self._loaded_device == device:
            self._model.renderer.set_chunk_size(chunk_size)
            return

        self.unload()
        logger.info("Loading TripoSR from %s onto %s", self.engine_cache_dir, device)
        model = TSR.from_pretrained(
            str(self.engine_cache_dir),
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(chunk_size)
        model.to(device)
        self._model = model
        self._loaded_device = device

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._loaded_device = None
        GPUMonitor.clear_vram_cache()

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
                f"ไม่สามารถรัน TripoSR ได้เนื่องจากยังติดตั้งไม่ครบ: {status.missing_reason}"
            )

        front_path = image_paths.get("front") or next(iter(image_paths.values()), None)
        if not front_path or not Path(front_path).is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์รูปภาพสำหรับ TripoSR: {front_path}")

        import torch  # type: ignore

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_mesh_path = output_dir / "triposr_raw.obj"

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            logger.warning("PyTorch CUDA ไม่พร้อมใช้งาน — รัน TripoSR บน CPU (จะใช้เวลานานกว่า GPU)")

        # Composite RGBA onto neutral gray background as expected by TripoSR
        with Image.open(front_path) as img:
            rgba = img.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.float32) / 255.0
            rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
            pil_input = Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))

        def _run_inference(use_low_vram: bool) -> Path:
            if cancel_check and cancel_check():
                raise InterruptedError("ผู้ใช้ยกเลิกการทำงาน")

            chunk_size = 2048 if use_low_vram else 4096
            eff_res = min(mc_resolution, 192) if use_low_vram else mc_resolution

            if progress_cb:
                progress_cb(
                    0.15,
                    f"กำลังโหลดโมเดล TripoSR ({device}, chunk={chunk_size}, res={eff_res})...",
                )
            self._load_model(device=device, chunk_size=chunk_size)

            if cancel_check and cancel_check():
                raise InterruptedError("ผู้ใช้ยกเลิกการทำงาน")

            if progress_cb:
                progress_cb(0.45, "กำลังประมวลผล Triplane 3D Reconstruction (TripoSR)...")

            with torch.no_grad():
                if device.startswith("cuda") and use_low_vram:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        scene_codes = self._model([pil_input], device=device)
                else:
                    scene_codes = self._model([pil_input], device=device)

                if cancel_check and cancel_check():
                    raise InterruptedError("ผู้ใช้ยกเลิกการทำงาน")

                if progress_cb:
                    progress_cb(0.75, f"กำลังสกัด Mesh ด้วย Marching Cubes (res={eff_res})...")

                meshes = self._model.extract_mesh(
                    scene_codes,
                    has_vertex_color=True,
                    resolution=eff_res,
                )
                mesh = meshes[0]
                if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
                    raise RuntimeError("TripoSR สร้าง Mesh ว่างเปล่า (0 faces)")

                mesh.export(str(out_mesh_path))

            if progress_cb:
                progress_cb(1.0, f"สร้าง Raw Mesh สำเร็จ ({len(mesh.faces):,} faces)")
            return out_mesh_path

        def _on_oom_retry(msg: str) -> None:
            self.unload()
            if progress_cb:
                progress_cb(0.20, msg)

        try:
            mesh_file = GPUMonitor.run_with_oom_recovery(
                _run_inference,
                initial_low_vram=low_vram_mode,
                on_retry=_on_oom_retry,
            )
        finally:
            if low_vram_mode:
                self.unload()

        return MeshGenerationOutput(
            mesh_path=str(mesh_file),
            engine_id=self.info.engine_id,
            has_vertex_colors=True,
            metadata={"device": device, "low_vram_mode": low_vram_mode},
        )
