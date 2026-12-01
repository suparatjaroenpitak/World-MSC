"""End-to-end PipelineOrchestrator coordinating Image Processing, AI Engine, Blender Worker, PBR, QA, and Packaging."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

from msc_studio.ai_engines.manager import EngineManager
from msc_studio.blender_worker.presets import get_preset
from msc_studio.blender_worker.runner import BlenderWorkerRunner
from msc_studio.core.config import AppConfig
from msc_studio.core.database import StudioDatabase
from msc_studio.core.models import (
    GenerationRequest,
    GenerationResult,
    JobStatus,
    MeshStats,
)
from msc_studio.export.packager import build_zip_package
from msc_studio.image_processing.processor import ImageProcessor
from msc_studio.qa.validator import MeshQAValidator
from msc_studio.textures.pbr_estimator import generate_estimated_pbr_maps

logger = logging.getLogger("msc_studio.pipeline")

ProgressCallback = Callable[[float, str], None]


class PipelineOrchestrator:
    """Executes a complete Image-to-3D job with real stage progress and strict error handling."""

    def __init__(
        self,
        config: AppConfig,
        db: StudioDatabase,
        engine_manager: EngineManager,
        blender_runner: Optional[BlenderWorkerRunner] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.engine_manager = engine_manager
        self.blender_runner = blender_runner or BlenderWorkerRunner(config.blender_path)
        self.image_processor = ImageProcessor()
        self.qa_validator = MeshQAValidator()

    def run_job(
        self,
        req: GenerationRequest,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        req.validate()
        self.db.create_job(req)

        job_dir = self.config.outputs_dir / req.job_id
        preproc_dir = job_dir / "preprocessed"
        raw_dir = job_dir / "raw_mesh"
        blender_dir = job_dir / "processed"
        job_dir.mkdir(parents=True, exist_ok=True)

        def report(pct: float, msg: str) -> None:
            if progress_cb:
                progress_cb(max(0.0, min(1.0, pct)), msg)

        try:
            # Stage 1: Image Processing (0% -> 15%)
            self.db.update_status(req.job_id, JobStatus.PREPROCESSING)
            report(0.03, "กำลังประมวลผลรูปภาพ (Remove Background / Segmentation / Enhancement)...")
            if cancel_check and cancel_check():
                raise InterruptedError("ผู้ใช้ยกเลิกการทำงาน")

            processed_views = self.image_processor.process_views(
                input_images=req.input_images,
                output_dir=preproc_dir,
                remove_bg=req.remove_background,
                enhance=req.enhance_image,
            )
            processed_paths = {v: r.output_path for v, r in processed_views.items()}
            report(0.15, f"ประมวลผลรูปภาพสำเร็จ ({len(processed_paths)} มุมมอง)")

            # Stage 2: AI Mesh Generation (15% -> 55%)
            self.db.update_status(req.job_id, JobStatus.GENERATING_MESH)
            engine = self.engine_manager.get(req.engine_id)
            ai_out = engine.generate_mesh(
                image_paths=processed_paths,
                output_dir=raw_dir,
                low_vram_mode=req.low_vram_mode,
                mc_resolution=req.mc_resolution,
                progress_cb=lambda p, m: report(0.15 + p * 0.40, m),
                cancel_check=cancel_check,
                extra_options={"remote_endpoint": req.remote_endpoint},
            )

            # Stage 3: Blender 5.x Background Processing (55% -> 90%)
            self.db.update_status(req.job_id, JobStatus.BLENDER_PROCESSING)
            preset_cfg = get_preset(req.game_preset)

            # First pass or combined pass in Blender
            external_textures = dict(ai_out.native_pbr_textures)
            is_estimated_pbr = False

            blender_cfg = {
                "input_mesh": ai_out.mesh_path,
                "output_dir": str(blender_dir),
                "asset_name": req.name,
                "target_triangles": req.target_triangles,
                "quad_retopology": req.quad_retopology,
                "preserve_sharp_edges": req.preserve_sharp_edges,
                "uv_method": req.uv_method,
                "texture_resolution": req.texture_resolution,
                "bake_textures": req.generate_pbr,
                "external_textures": external_textures,
                "export_formats": req.export_formats,
                "generate_lods": req.generate_lods,
                "generate_collision": req.generate_collision,
                "preset": preset_cfg.to_dict(),
            }

            bl_res = self.blender_runner.run(
                job_config=blender_cfg,
                work_dir=job_dir / "blender_work",
                progress_cb=lambda p, m: report(0.55 + p * 0.33, m),
                cancel_check=cancel_check,
            )

            texture_paths = dict(bl_res.get("texture_paths", {}))

            # If engine doesn't output native PBR and we have a baked base_color, generate Estimated PBR maps
            if (
                req.generate_pbr
                and not engine.info.supports_native_pbr
                and "base_color" in texture_paths
                and Path(texture_paths["base_color"]).is_file()
            ):
                est_maps = generate_estimated_pbr_maps(
                    base_color_path=texture_paths["base_color"],
                    output_dir=blender_dir / "textures_estimated_pbr",
                    resolution=min(req.texture_resolution, 2048),
                )
                for k, v in est_maps.items():
                    texture_paths.setdefault(k, v)
                is_estimated_pbr = True

            # Stage 4: Quality Assurance (90% -> 95%)
            self.db.update_status(req.job_id, JobStatus.QA_VALIDATION)
            report(0.91, "กำลังตรวจสอบคุณภาพโมเดล (QA Validation)...")

            stats_before = MeshStats.from_dict(bl_res.get("stats_before", {}))
            stats_after = MeshStats.from_dict(bl_res.get("stats_after", {}))
            qa_report = self.qa_validator.validate(
                stats_after=stats_after,
                target_triangles=req.target_triangles,
                exported_paths=bl_res.get("exported_paths", {}),
                texture_paths=texture_paths,
                render_preview_path=bl_res.get("render_preview_path"),
            )

            elapsed = time.perf_counter() - t0
            result = GenerationResult(
                job_id=req.job_id,
                status=JobStatus.COMPLETED if qa_report.passed else JobStatus.FAILED,
                engine_id=req.engine_id,
                raw_mesh_path=ai_out.mesh_path,
                processed_mesh_paths=bl_res.get("exported_paths", {}),
                lod_paths=bl_res.get("lod_paths", {}),
                collision_mesh_path=bl_res.get("collision_mesh_path"),
                texture_paths=texture_paths,
                is_estimated_pbr=is_estimated_pbr,
                uv_preview_path=bl_res.get("uv_preview_path"),
                render_preview_path=bl_res.get("render_preview_path"),
                stats_before=stats_before,
                stats_after=stats_after,
                qa_report=qa_report,
                error_message=None if qa_report.passed else qa_report.summary,
                elapsed_seconds=elapsed,
            )

            # Stage 5: ZIP Packaging (95% -> 100%)
            if req.create_zip_package:
                self.db.update_status(req.job_id, JobStatus.PACKAGING)
                report(0.96, "กำลังสร้าง ZIP Package...")
                zip_path = build_zip_package(
                    result,
                    job_dir / f"{req.name.replace(' ', '_')}_package.zip",
                    extra_metadata={"game_preset": req.game_preset},
                )
                result.zip_package_path = zip_path

            self.db.save_result(result)
            report(1.0, f"เสร็จสมบูรณ์ใน {elapsed:.1f} วินาที — {qa_report.summary}")
            return result

        except InterruptedError as exc:
            elapsed = time.perf_counter() - t0
            res = GenerationResult(
                job_id=req.job_id,
                status=JobStatus.CANCELLED,
                engine_id=req.engine_id,
                error_message=str(exc),
                elapsed_seconds=elapsed,
            )
            self.db.save_result(res)
            report(0.0, "ยกเลิกงานแล้ว")
            return res

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.exception("Job %s failed: %s", req.job_id, exc)
            res = GenerationResult(
                job_id=req.job_id,
                status=JobStatus.FAILED,
                engine_id=req.engine_id,
                error_message=str(exc),
                elapsed_seconds=elapsed,
            )
            self.db.save_result(res)
            report(0.0, f"เกิดข้อผิดพลาด: {exc}")
            return res
