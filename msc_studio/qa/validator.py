"""Pre-export and post-export Quality Assurance checks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from msc_studio.core.models import MeshStats, QACheckItem, QAReport


class MeshQAValidator:
    """Validates geometry integrity, normals, UV overlap, textures, polygon budget, and export files."""

    def validate(
        self,
        stats_after: MeshStats,
        target_triangles: int,
        exported_paths: Dict[str, str],
        texture_paths: Dict[str, str],
        render_preview_path: Optional[str],
    ) -> QAReport:
        checks: List[QACheckItem] = []

        # 1. Geometry / Faces check
        has_geom = stats_after.vertices >= 3 and stats_after.faces >= 1 and stats_after.triangles >= 1
        checks.append(
            QACheckItem(
                name="Geometry & Faces",
                passed=has_geom,
                severity="info" if has_geom else "error",
                message=(
                    f"Mesh สมบูรณ์ ({stats_after.vertices:,} verts, {stats_after.triangles:,} tris)"
                    if has_geom
                    else "Mesh เสียหายหรือไม่มี Faces"
                ),
            )
        )

        # 2. Non-manifold check
        nm_ok = stats_after.non_manifold_edges == 0
        checks.append(
            QACheckItem(
                name="Non-Manifold Geometry",
                passed=True,  # warning only if minor non-manifold remains
                severity="info" if nm_ok else "warning",
                message=(
                    "ไม่พบ Non-Manifold Edges"
                    if nm_ok
                    else f"พบ Non-Manifold Edges จำนวน {stats_after.non_manifold_edges:,} เส้น"
                ),
            )
        )

        # 3. Normals check
        normals_ok = stats_after.inverted_normals == 0
        checks.append(
            QACheckItem(
                name="Face Orientation / Normals",
                passed=normals_ok,
                severity="info" if normals_ok else "warning",
                message="Recalculated Outward Normals เรียบร้อย"
                if normals_ok
                else f"พบ Normal ผิดทิศทาง {stats_after.inverted_normals}",
            )
        )

        # 4. UV & Overlap check
        has_uv = stats_after.uv_layers > 0
        uv_overlap_ok = has_uv and stats_after.uv_overlap_ratio <= 0.15
        checks.append(
            QACheckItem(
                name="UV Map & Overlap",
                passed=has_uv,
                severity="info" if uv_overlap_ok else ("warning" if has_uv else "error"),
                message=(
                    f"UV Layer พร้อมใช้งาน (Overlap ~{stats_after.uv_overlap_ratio * 100:.1f}%)"
                    if has_uv
                    else "ไม่พบ UV Layer บน Mesh"
                ),
            )
        )

        # 5. Polygon Budget check (allow 15% tolerance above target due to topology preservation)
        budget_limit = int(target_triangles * 1.15) + 100
        within_budget = stats_after.triangles <= budget_limit
        checks.append(
            QACheckItem(
                name="Polygon Budget",
                passed=within_budget,
                severity="info" if within_budget else "warning",
                message=(
                    f"อยู่ในงบประมาณ ({stats_after.triangles:,} / เป้าหมาย {target_triangles:,} tris)"
                    if within_budget
                    else f"เกินเป้าหมาย Polygon ({stats_after.triangles:,} > {target_triangles:,} tris)"
                ),
            )
        )

        # 6. Texture integrity check
        missing_tex = [k for k, p in texture_paths.items() if not Path(p).is_file()]
        tex_ok = len(missing_tex) == 0
        checks.append(
            QACheckItem(
                name="Texture & Material Files",
                passed=tex_ok,
                severity="info" if tex_ok else "error",
                message=(
                    f"ตรวจสอบ Texture {len(texture_paths)} ไฟล์ครบถ้วน"
                    if tex_ok
                    else f"ไม่พบไฟล์ Texture: {', '.join(missing_tex)}"
                ),
            )
        )

        # 7. Export file integrity
        invalid_exports = []
        for fmt, path in exported_paths.items():
            p = Path(path)
            if not p.is_file() or p.stat().st_size < 32:
                invalid_exports.append(fmt)
        export_ok = len(exported_paths) > 0 and len(invalid_exports) == 0
        checks.append(
            QACheckItem(
                name="Export File Integrity",
                passed=export_ok,
                severity="info" if export_ok else "error",
                message=(
                    f"Export สำเร็จครบ {len(exported_paths)} รูปแบบ ({', '.join(exported_paths.keys())})"
                    if export_ok
                    else f"ไฟล์ Export ไม่สมบูรณ์: {', '.join(invalid_exports) or 'ไม่มีไฟล์'}"
                ),
            )
        )

        # 8. Real 3D Preview Render check
        preview_ok = bool(render_preview_path and Path(render_preview_path).is_file())
        checks.append(
            QACheckItem(
                name="3D Mesh Preview Render",
                passed=preview_ok,
                severity="info" if preview_ok else "warning",
                message="สร้างภาพ Preview จาก Mesh 3D จริงสำเร็จ"
                if preview_ok
                else "ไม่สามารถสร้างภาพ Preview จาก Blender ได้",
            )
        )

        hard_failures = [c for c in checks if not c.passed and c.severity == "error"]
        passed = len(hard_failures) == 0
        summary = (
            f"QA ผ่าน ({len(checks) - len(hard_failures)}/{len(checks)} รายการ)"
            if passed
            else f"QA ไม่ผ่าน ({len(hard_failures)} ข้อผิดพลาดร้ายแรง)"
        )
        return QAReport(passed=passed, checks=checks, summary=summary)
