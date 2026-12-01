"""Custom Model Adapter (local Python plugin) and Remote GPU Server Engine."""

from __future__ import annotations

import importlib.util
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

logger = logging.getLogger("msc_studio.ai_engines.custom")


class RemoteGPUEngine(AIEngineBase):
    """Delegates Image-to-3D inference to an external Remote GPU HTTP Server."""

    def __init__(self, models_cache_dir: Path, endpoint_url: Optional[str] = None) -> None:
        super().__init__(models_cache_dir)
        self.endpoint_url = endpoint_url

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            engine_id="remote_gpu",
            display_name="Remote GPU Server",
            description="ส่งรูปภาพไปยัง Remote GPU Server (HTTP API) สำหรับโมเดลขนาดใหญ่เช่น Hunyuan3D / TRELLIS.2",
            license_name="Depends on Remote Server",
            repo_id=None,
            min_vram_gb=0.0,
            supports_multiview=True,
            supports_native_pbr=True,
            is_remote=True,
        )

    def check_status(self) -> EngineInstallStatus:
        configured = bool(self.endpoint_url and self.endpoint_url.startswith(("http://", "https://")))
        return EngineInstallStatus(
            engine_id=self.info.engine_id,
            code_installed=True,
            weights_cached=configured,
            ready=configured,
            missing_reason=None if configured else "ยังไม่ได้กำหนด URL ของ Remote GPU Server",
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
        endpoint = (
            str(extra_options.get("remote_endpoint"))
            if extra_options and extra_options.get("remote_endpoint")
            else self.endpoint_url
        )
        if not endpoint or not endpoint.startswith(("http://", "https://")):
            raise ModelNotInstalledError("กรุณาระบุ URL ของ Remote GPU Server (http:// หรือ https://)")

        try:
            import requests  # type: ignore
        except ImportError as exc:
            raise ModelNotInstalledError("ยังไม่ได้ติดตั้ง requests") from exc

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(0.15, f"กำลังอัปโหลดรูปภาพไปยัง Remote GPU Server ({endpoint})...")

        files = []
        opened = []
        try:
            for view, path in image_paths.items():
                f = open(path, "rb")
                opened.append(f)
                files.append(("images", (f"{view}.png", f, "image/png")))

            resp = requests.post(
                endpoint,
                files=files,
                data={"mc_resolution": str(mc_resolution)},
                timeout=600,
            )
            resp.raise_for_status()
            if not resp.content or len(resp.content) < 64:
                raise RuntimeError("Remote GPU Server ส่งคืนข้อมูล Mesh ไม่สมบูรณ์")

            content_type = resp.headers.get("Content-Type", "").lower()
            ext = ".glb" if "gltf" in content_type or resp.content[:4] == b"glTF" else ".obj"
            out_path = output_dir / f"remote_gpu_raw{ext}"
            out_path.write_bytes(resp.content)
        finally:
            for f in opened:
                f.close()

        if progress_cb:
            progress_cb(1.0, "รับไฟล์ 3D Mesh จาก Remote GPU Server สำเร็จ")

        return MeshGenerationOutput(
            mesh_path=str(out_path),
            engine_id=self.info.engine_id,
            metadata={"endpoint": endpoint},
        )


class CustomModelAdapter(AIEngineBase):
    """Loads a user-provided Python adapter script from models_cache/custom_adapter/adapter.py."""

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            engine_id="custom_adapter",
            display_name="Custom Model Adapter",
            description="ปลั๊กอินสำหรับเชื่อมต่อ AI Model ภายนอกผ่านไฟล์ adapter.py ของผู้ใช้",
            license_name="User Defined",
            repo_id=None,
            min_vram_gb=0.0,
            supports_multiview=True,
            supports_native_pbr=False,
            is_remote=False,
        )

    @property
    def adapter_script_path(self) -> Path:
        return self.engine_cache_dir / "adapter.py"

    def check_status(self) -> EngineInstallStatus:
        exists = self.adapter_script_path.is_file()
        return EngineInstallStatus(
            engine_id=self.info.engine_id,
            code_installed=exists,
            weights_cached=exists,
            ready=exists,
            cache_path=str(self.adapter_script_path),
            missing_reason=(
                None
                if exists
                else f"ไม่พบไฟล์ Custom Adapter ที่ {self.adapter_script_path} (ต้องมีฟังก์ชัน generate_mesh(image_paths, output_dir, options) -> str)"
            ),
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
            raise ModelNotInstalledError(str(status.missing_reason))

        spec = importlib.util.spec_from_file_location(
            "msc_custom_adapter", str(self.adapter_script_path)
        )
        if spec is None or spec.loader is None:
            raise ModelNotInstalledError(f"ไม่สามารถโหลด Custom Adapter: {self.adapter_script_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "generate_mesh"):
            raise ModelNotInstalledError("Custom Adapter ไม่มีฟังก์ชัน generate_mesh()")

        if progress_cb:
            progress_cb(0.25, "กำลังรัน Custom Model Adapter...")

        result_path = module.generate_mesh(
            image_paths=image_paths,
            output_dir=str(output_dir),
            options={
                "low_vram_mode": low_vram_mode,
                "mc_resolution": mc_resolution,
                **(extra_options or {}),
            },
        )
        if not result_path or not Path(result_path).is_file():
            raise RuntimeError(f"Custom Model Adapter ไม่ได้สร้างไฟล์ Mesh ที่ {result_path}")

        if progress_cb:
            progress_cb(1.0, "Custom Model Adapter สร้าง Mesh สำเร็จ")
        return MeshGenerationOutput(
            mesh_path=str(result_path),
            engine_id=self.info.engine_id,
        )
