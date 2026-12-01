"""Unit tests for Estimated PBR generator, QA Validator, and ZIP Packager."""

from __future__ import annotations

import zipfile
from pathlib import Path

from PIL import Image

from msc_studio.core.models import GenerationResult, JobStatus, MeshStats
from msc_studio.export.packager import build_zip_package
from msc_studio.qa.validator import MeshQAValidator
from msc_studio.textures.pbr_estimator import generate_estimated_pbr_maps


def test_estimated_pbr_maps_generated(tmp_path: Path):
    base = tmp_path / "base_color.png"
    Image.new("RGB", (128, 128), (180, 110, 80)).save(base)

    maps = generate_estimated_pbr_maps(base, tmp_path / "pbr", resolution=128)
    assert set(maps.keys()) == {"base_color", "height", "normal", "roughness", "metallic", "ao"}
    for p in maps.values():
        assert Path(p).is_file()


def test_qa_validator_and_zip_packager(tmp_path: Path):
    glb = tmp_path / "model.glb"
    glb.write_bytes(b"glTF" + b"\x00" * 128)
    tex = tmp_path / "base_color.png"
    Image.new("RGB", (64, 64), (100, 150, 200)).save(tex)
    prev = tmp_path / "render_preview.png"
    Image.new("RGB", (64, 64), (50, 50, 50)).save(prev)

    stats = MeshStats(
        vertices=1200,
        edges=3500,
        faces=2300,
        triangles=2300,
        non_manifold_edges=0,
        uv_layers=1,
        uv_overlap_ratio=0.02,
    )
    qa = MeshQAValidator().validate(
        stats_after=stats,
        target_triangles=2500,
        exported_paths={"GLB": str(glb)},
        texture_paths={"base_color": str(tex)},
        render_preview_path=str(prev),
    )
    assert qa.passed is True

    res = GenerationResult(
        job_id="job_pkg_1",
        status=JobStatus.COMPLETED,
        engine_id="triposr",
        processed_mesh_paths={"GLB": str(glb)},
        texture_paths={"base_color": str(tex)},
        is_estimated_pbr=True,
        render_preview_path=str(prev),
        stats_after=stats,
        qa_report=qa,
    )
    zip_file = build_zip_package(res, tmp_path / "pkg.zip")
    with zipfile.ZipFile(zip_file, "r") as zf:
        names = set(zf.namelist())
        assert "metadata.json" in names
        assert "models/model.glb" in names
        assert "previews/render_preview.png" in names
