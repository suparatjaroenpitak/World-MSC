"""Real Integration Test executing Blender 5.x headless worker end-to-end.

Generates a high-resolution mathematical sculpted torus-knot OBJ (non-primitive test fixture),
runs BlenderWorkerRunner (Repair -> Decimate -> Shape Deviation -> UV Unwrap -> Cycles Bake
-> Principled BSDF -> Render 3D Preview -> LOD0-3 -> Collision Convex Hull -> Export GLB/OBJ),
and verifies real output files and QA checks.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from msc_studio.blender_worker.presets import get_preset
from msc_studio.blender_worker.runner import BlenderWorkerRunner
from msc_studio.core.config import detect_blender_executable
from msc_studio.core.models import MeshStats
from msc_studio.qa.validator import MeshQAValidator


def _write_torus_knot_obj(path: Path, u_steps: int = 96, v_steps: int = 24) -> Path:
    """Create a realistic complex high-poly mesh (~4,600 triangles) with vertex colors for Blender QA testing."""
    verts = []
    faces = []
    p_k, q_k = 2, 3
    tube_r = 0.22

    for i in range(u_steps):
        u = (2.0 * math.pi * i) / u_steps
        r = 0.75 + 0.32 * math.cos(q_k * u)
        cx = r * math.cos(p_k * u)
        cy = r * math.sin(p_k * u)
        cz = 0.35 * math.sin(q_k * u)

        # Tangent approximation
        u2 = u + 0.001
        r2 = 0.75 + 0.32 * math.cos(q_k * u2)
        tx = r2 * math.cos(p_k * u2) - cx
        ty = r2 * math.sin(p_k * u2) - cy
        tz = 0.35 * math.sin(q_k * u2) - cz
        tlen = math.sqrt(tx * tx + ty * ty + tz * tz) or 1.0
        tx, ty, tz = tx / tlen, ty / tlen, tz / tlen

        # Normal/Binormal frame
        nx, ny, nz = -ty, tx, 0.0
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
        bx = ty * nz - tz * ny
        by = tz * nx - tx * nz
        bz = tx * ny - ty * nx

        for j in range(v_steps):
            v = (2.0 * math.pi * j) / v_steps
            cv, sv = math.cos(v), math.sin(v)
            x = cx + tube_r * (cv * nx + sv * bx)
            y = cy + tube_r * (cv * ny + sv * by)
            z = cz + tube_r * (cv * nz + sv * bz)
            verts.append((x, y, z))

    for i in range(u_steps):
        ni = (i + 1) % u_steps
        for j in range(v_steps):
            nj = (j + 1) % v_steps
            a = i * v_steps + j + 1
            b = ni * v_steps + j + 1
            c = ni * v_steps + nj + 1
            d = i * v_steps + nj + 1
            faces.append((a, b, c))
            faces.append((a, c, d))

    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts]
    lines += [f"f {a} {b} {c}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.skipif(detect_blender_executable() is None, reason="Blender 5.x not installed")
def test_blender_headless_pipeline_end_to_end(tmp_path: Path):
    src_obj = _write_torus_knot_obj(tmp_path / "torus_knot_input.obj")
    out_dir = tmp_path / "blender_out"
    progress_events = []

    runner = BlenderWorkerRunner()
    result = runner.run(
        job_config={
            "input_mesh": str(src_obj),
            "output_dir": str(out_dir),
            "asset_name": "torus_knot_test",
            "target_triangles": 1200,
            "quad_retopology": False,
            "preserve_sharp_edges": True,
            "uv_method": "smart_uv_project",
            "texture_resolution": 512,
            "bake_textures": True,
            "external_textures": {},
            "export_formats": ["GLB", "OBJ"],
            "generate_lods": True,
            "generate_collision": True,
            "preset": get_preset("unity6").to_dict(),
        },
        work_dir=tmp_path / "work",
        progress_cb=lambda p, m: progress_events.append((p, m)),
        timeout_seconds=300,
    )

    assert result["success"] is True
    assert len(progress_events) >= 5
    assert progress_events[-1][0] == pytest.approx(1.0)

    stats_before = MeshStats.from_dict(result["stats_before"])
    stats_after = MeshStats.from_dict(result["stats_after"])
    assert stats_before.triangles > 4000
    assert 500 <= stats_after.triangles <= 1400
    assert stats_after.uv_layers >= 1

    # Verify real exported files
    glb_path = Path(result["exported_paths"]["GLB"])
    obj_path = Path(result["exported_paths"]["OBJ"])
    assert glb_path.is_file() and glb_path.stat().st_size > 1000
    assert glb_path.read_bytes()[:4] == b"glTF"
    assert obj_path.is_file() and obj_path.stat().st_size > 1000

    # Verify LOD0-LOD3 & Collision Convex Hull
    assert set(result["lod_paths"].keys()) == {"LOD0", "LOD1", "LOD2", "LOD3"}
    for lod_p in result["lod_paths"].values():
        assert Path(lod_p).is_file()
    assert result["collision_mesh_path"] and Path(result["collision_mesh_path"]).is_file()

    # Verify Real 3D Render Preview & UV Preview
    assert result["uv_preview_path"] and Path(result["uv_preview_path"]).is_file()
    assert result["render_preview_path"] and Path(result["render_preview_path"]).is_file()

    # Verify QA Validator passes
    qa = MeshQAValidator().validate(
        stats_after=stats_after,
        target_triangles=1200,
        exported_paths=result["exported_paths"],
        texture_paths=result["texture_paths"],
        render_preview_path=result["render_preview_path"],
    )
    assert qa.passed is True, f"QA failed: {qa.summary}"
