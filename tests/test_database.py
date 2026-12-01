"""Unit tests for SQLite Model History & Job Queue persistence."""

from __future__ import annotations

from pathlib import Path

from msc_studio.core.database import StudioDatabase
from msc_studio.core.models import (
    GenerationRequest,
    GenerationResult,
    JobStatus,
    MeshStats,
    QACheckItem,
    QAReport,
)


def test_database_crud_lifecycle(tmp_path: Path):
    db = StudioDatabase(tmp_path / "test_studio.db")
    req = GenerationRequest(
        job_id="job_test_001",
        name="helmet_asset",
        input_images={"front": "helmet.png"},
        engine_id="triposr",
        target_triangles=15000,
        texture_resolution=2048,
    )
    db.create_job(req)

    fetched = db.get_job("job_test_001")
    assert fetched is not None
    assert fetched["name"] == "helmet_asset"
    assert fetched["status"] == JobStatus.QUEUED.value

    db.update_status("job_test_001", JobStatus.BLENDER_PROCESSING)
    assert db.get_job("job_test_001")["status"] == JobStatus.BLENDER_PROCESSING.value

    res = GenerationResult(
        job_id="job_test_001",
        status=JobStatus.COMPLETED,
        engine_id="triposr",
        processed_mesh_paths={"GLB": "out.glb"},
        is_estimated_pbr=True,
        stats_before=MeshStats(vertices=10000, faces=20000, triangles=20000),
        stats_after=MeshStats(vertices=7500, faces=15000, triangles=15000, uv_layers=1),
        qa_report=QAReport(
            passed=True,
            checks=[QACheckItem("Geometry", True, "info", "OK")],
            summary="QA ผ่าน",
        ),
        elapsed_seconds=12.5,
    )
    db.save_result(res)

    done = db.get_job("job_test_001")
    assert done["status"] == JobStatus.COMPLETED.value
    assert done["stats_after"]["triangles"] == 15000
    assert done["processed_mesh_paths"]["GLB"] == "out.glb"
    assert len(db.list_jobs()) == 1

    assert db.delete_job("job_test_001") is True
    assert db.get_job("job_test_001") is None
