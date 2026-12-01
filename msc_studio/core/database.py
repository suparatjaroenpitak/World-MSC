"""SQLite persistence for Model History, Jobs, Mesh Stats, and QA Reports."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from msc_studio.core.models import GenerationRequest, GenerationResult, JobStatus


class StudioDatabase:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_jobs (
                    job_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    engine_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    input_images_json TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    raw_mesh_path TEXT,
                    processed_mesh_paths_json TEXT,
                    lod_paths_json TEXT,
                    collision_mesh_path TEXT,
                    texture_paths_json TEXT,
                    is_estimated_pbr INTEGER DEFAULT 0,
                    uv_preview_path TEXT,
                    render_preview_path TEXT,
                    zip_package_path TEXT,
                    stats_before_json TEXT,
                    stats_after_json TEXT,
                    qa_report_json TEXT,
                    error_message TEXT,
                    elapsed_seconds REAL DEFAULT 0.0
                )
                """
            )
            conn.commit()

    def create_job(self, req: GenerationRequest) -> None:
        now = datetime.now(timezone.utc).isoformat()
        settings = {
            "remove_background": req.remove_background,
            "enhance_image": req.enhance_image,
            "low_vram_mode": req.low_vram_mode,
            "mc_resolution": req.mc_resolution,
            "target_triangles": req.target_triangles,
            "quad_retopology": req.quad_retopology,
            "preserve_sharp_edges": req.preserve_sharp_edges,
            "uv_method": req.uv_method,
            "texel_density": req.texel_density,
            "texture_resolution": req.texture_resolution,
            "generate_pbr": req.generate_pbr,
            "generate_lods": req.generate_lods,
            "generate_collision": req.generate_collision,
            "auto_rig": req.auto_rig,
            "game_preset": req.game_preset,
            "export_formats": req.export_formats,
            "create_zip_package": req.create_zip_package,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO generation_jobs (
                    job_id, name, engine_id, status, created_at, updated_at,
                    input_images_json, settings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    req.job_id,
                    req.name,
                    req.engine_id,
                    JobStatus.QUEUED.value,
                    now,
                    now,
                    json.dumps(req.input_images, ensure_ascii=False),
                    json.dumps(settings, ensure_ascii=False),
                ),
            )
            conn.commit()

    def update_status(
        self, job_id: str, status: JobStatus, error_message: Optional[str] = None
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = ?, updated_at = ?, error_message = COALESCE(?, error_message)
                WHERE job_id = ?
                """,
                (status.value, now, error_message, job_id),
            )
            conn.commit()

    def save_result(self, result: GenerationResult) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE generation_jobs
                SET status = ?,
                    updated_at = ?,
                    raw_mesh_path = ?,
                    processed_mesh_paths_json = ?,
                    lod_paths_json = ?,
                    collision_mesh_path = ?,
                    texture_paths_json = ?,
                    is_estimated_pbr = ?,
                    uv_preview_path = ?,
                    render_preview_path = ?,
                    zip_package_path = ?,
                    stats_before_json = ?,
                    stats_after_json = ?,
                    qa_report_json = ?,
                    error_message = ?,
                    elapsed_seconds = ?
                WHERE job_id = ?
                """,
                (
                    result.status.value,
                    now,
                    result.raw_mesh_path,
                    json.dumps(result.processed_mesh_paths, ensure_ascii=False),
                    json.dumps(result.lod_paths, ensure_ascii=False),
                    result.collision_mesh_path,
                    json.dumps(result.texture_paths, ensure_ascii=False),
                    1 if result.is_estimated_pbr else 0,
                    result.uv_preview_path,
                    result.render_preview_path,
                    result.zip_package_path,
                    json.dumps(result.stats_before.to_dict(), ensure_ascii=False)
                    if result.stats_before
                    else None,
                    json.dumps(result.stats_after.to_dict(), ensure_ascii=False)
                    if result.stats_after
                    else None,
                    json.dumps(result.qa_report.to_dict(), ensure_ascii=False)
                    if result.qa_report
                    else None,
                    result.error_message,
                    result.elapsed_seconds,
                    result.job_id,
                ),
            )
            conn.commit()

    def list_jobs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM generation_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def delete_job(self, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM generation_jobs WHERE job_id = ?", (job_id,)
            )
            conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for key in (
            "input_images_json",
            "settings_json",
            "processed_mesh_paths_json",
            "lod_paths_json",
            "texture_paths_json",
            "stats_before_json",
            "stats_after_json",
            "qa_report_json",
        ):
            val = d.get(key)
            if isinstance(val, str) and val:
                try:
                    d[key[:-5]] = json.loads(val)
                except json.JSONDecodeError:
                    d[key[:-5]] = None
            else:
                d[key[:-5]] = None
        return d
