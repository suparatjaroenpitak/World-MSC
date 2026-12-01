"""Creates a self-contained ZIP package with Models, Textures, Material info, Metadata, and QA Report."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

from msc_studio.core.models import GenerationResult


def build_zip_package(
    result: GenerationResult,
    output_zip_path: str | Path,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    zip_path = Path(output_zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "job_id": result.job_id,
        "engine_id": result.engine_id,
        "is_estimated_pbr": result.is_estimated_pbr,
        "elapsed_seconds": round(result.elapsed_seconds, 2),
        "stats_before": result.stats_before.to_dict() if result.stats_before else None,
        "stats_after": result.stats_after.to_dict() if result.stats_after else None,
        "qa_report": result.qa_report.to_dict() if result.qa_report else None,
        **(extra_metadata or {}),
    }

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))

        for fmt, p in result.processed_mesh_paths.items():
            fp = Path(p)
            if fp.is_file():
                zf.write(fp, arcname=f"models/{fp.name}")
                # Include sidecar .mtl / .bin if present
                for sidecar_ext in (".mtl", ".bin"):
                    sc = fp.with_suffix(sidecar_ext)
                    if sc.is_file():
                        zf.write(sc, arcname=f"models/{sc.name}")

        for lod_name, p in result.lod_paths.items():
            fp = Path(p)
            if fp.is_file():
                zf.write(fp, arcname=f"lods/{fp.name}")

        if result.collision_mesh_path and Path(result.collision_mesh_path).is_file():
            cp = Path(result.collision_mesh_path)
            zf.write(cp, arcname=f"collision/{cp.name}")

        for ch, p in result.texture_paths.items():
            fp = Path(p)
            if fp.is_file():
                zf.write(fp, arcname=f"textures/{ch}_{fp.name}")

        if result.uv_preview_path and Path(result.uv_preview_path).is_file():
            zf.write(result.uv_preview_path, arcname="previews/uv_preview.png")

        if result.render_preview_path and Path(result.render_preview_path).is_file():
            zf.write(result.render_preview_path, arcname="previews/render_preview.png")

    return str(zip_path)
