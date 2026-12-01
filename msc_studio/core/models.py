"""Domain data models for MSC AI 3D Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class JobStatus(str, Enum):
    QUEUED = "queued"
    PREPROCESSING = "preprocessing"
    GENERATING_MESH = "generating_mesh"
    BLENDER_PROCESSING = "blender_processing"
    QA_VALIDATION = "qa_validation"
    PACKAGING = "packaging"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ViewAngle(str, Enum):
    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"


class ExportFormat(str, Enum):
    GLB = "GLB"
    GLTF = "GLTF"
    FBX = "FBX"
    OBJ = "OBJ"
    BLEND = "BLEND"
    STL = "STL"


class GameEnginePreset(str, Enum):
    BLENDER = "blender"
    UNITY6 = "unity6"
    UNREAL = "unreal"
    ROBLOX = "roblox"


class UVMethod(str, Enum):
    SMART_PROJECT = "smart_uv_project"
    SEAM_UNWRAP = "seam_unwrap"


@dataclass
class MeshStats:
    vertices: int = 0
    edges: int = 0
    faces: int = 0
    triangles: int = 0
    non_manifold_edges: int = 0
    loose_vertices: int = 0
    inverted_normals: int = 0
    holes_filled: int = 0
    duplicates_removed: int = 0
    uv_layers: int = 0
    uv_overlap_ratio: float = 0.0
    bounding_box_min: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounding_box_max: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    shape_deviation_ratio: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vertices": self.vertices,
            "edges": self.edges,
            "faces": self.faces,
            "triangles": self.triangles,
            "non_manifold_edges": self.non_manifold_edges,
            "loose_vertices": self.loose_vertices,
            "inverted_normals": self.inverted_normals,
            "holes_filled": self.holes_filled,
            "duplicates_removed": self.duplicates_removed,
            "uv_layers": self.uv_layers,
            "uv_overlap_ratio": self.uv_overlap_ratio,
            "bounding_box_min": self.bounding_box_min,
            "bounding_box_max": self.bounding_box_max,
            "shape_deviation_ratio": self.shape_deviation_ratio,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MeshStats":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class QACheckItem:
    name: str
    passed: bool
    severity: str  # "info", "warning", "error"
    message: str


@dataclass
class QAReport:
    passed: bool
    checks: List[QACheckItem] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "severity": c.severity,
                    "message": c.message,
                }
                for c in self.checks
            ],
        }


@dataclass
class GenerationRequest:
    job_id: str
    name: str
    input_images: Dict[str, str]  # ViewAngle.value -> file path
    engine_id: str = "triposr"
    remove_background: bool = True
    enhance_image: bool = True
    low_vram_mode: bool = True
    mc_resolution: int = 256
    target_triangles: int = 25000  # 500 to 1,000,000
    quad_retopology: bool = False
    preserve_sharp_edges: bool = True
    uv_method: str = UVMethod.SMART_PROJECT.value
    texel_density: float = 10.24
    texture_resolution: int = 2048  # 512, 1024, 2048, 4096, 8192
    generate_pbr: bool = True
    generate_lods: bool = False
    generate_collision: bool = False
    auto_rig: bool = False
    game_preset: str = GameEnginePreset.BLENDER.value
    export_formats: List[str] = field(default_factory=lambda: [ExportFormat.GLB.value])
    create_zip_package: bool = True
    remote_endpoint: Optional[str] = None

    def validate(self) -> None:
        if not self.input_images:
            raise ValueError("ต้องระบุรูปภาพต้นฉบับอย่างน้อย 1 รูป (Front View)")
        if not (500 <= self.target_triangles <= 1_000_000):
            raise ValueError(
                f"Target Triangle Count ต้องอยู่ระหว่าง 500 ถึง 1,000,000 (ได้รับ {self.target_triangles})"
            )
        if self.texture_resolution not in (512, 1024, 2048, 4096, 8192):
            raise ValueError(
                f"Texture Resolution ต้องเป็น 512, 1024, 2048, 4096 หรือ 8192 (ได้รับ {self.texture_resolution})"
            )


@dataclass
class GenerationResult:
    job_id: str
    status: JobStatus
    engine_id: str
    raw_mesh_path: Optional[str] = None
    processed_mesh_paths: Dict[str, str] = field(default_factory=dict)  # format -> path
    lod_paths: Dict[str, str] = field(default_factory=dict)  # LOD0..LOD3 -> path
    collision_mesh_path: Optional[str] = None
    texture_paths: Dict[str, str] = field(default_factory=dict)  # channel -> path
    is_estimated_pbr: bool = False
    uv_preview_path: Optional[str] = None
    render_preview_path: Optional[str] = None
    zip_package_path: Optional[str] = None
    stats_before: Optional[MeshStats] = None
    stats_after: Optional[MeshStats] = None
    qa_report: Optional[QAReport] = None
    error_message: Optional[str] = None
    elapsed_seconds: float = 0.0
