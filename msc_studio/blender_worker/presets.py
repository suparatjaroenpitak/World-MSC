"""Game Engine export presets (Unity 6, Unreal Engine, Roblox Studio, Blender)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ExportPresetConfig:
    preset_id: str
    display_name: str
    scale_factor: float
    pivot_mode: str  # "bottom_center" or "center"
    forward_axis: str
    up_axis: str
    fbx_apply_unit_scale: bool
    fbx_use_space_transform: bool
    gltf_yup: bool
    default_max_triangles: int
    notes: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "preset_id": self.preset_id,
            "display_name": self.display_name,
            "scale_factor": self.scale_factor,
            "pivot_mode": self.pivot_mode,
            "forward_axis": self.forward_axis,
            "up_axis": self.up_axis,
            "fbx_apply_unit_scale": self.fbx_apply_unit_scale,
            "fbx_use_space_transform": self.fbx_use_space_transform,
            "gltf_yup": self.gltf_yup,
            "default_max_triangles": self.default_max_triangles,
            "notes": self.notes,
        }


GAME_ENGINE_PRESETS: Dict[str, ExportPresetConfig] = {
    "blender": ExportPresetConfig(
        preset_id="blender",
        display_name="Blender (Native Z-Up, 1m)",
        scale_factor=1.0,
        pivot_mode="bottom_center",
        forward_axis="-Y",
        up_axis="Z",
        fbx_apply_unit_scale=True,
        fbx_use_space_transform=True,
        gltf_yup=True,
        default_max_triangles=50000,
        notes="มาตรฐาน Blender Z-Up, 1 unit = 1 meter",
    ),
    "unity6": ExportPresetConfig(
        preset_id="unity6",
        display_name="Unity 6 (Y-Up, Meters, FBX/GLB)",
        scale_factor=1.0,
        pivot_mode="bottom_center",
        forward_axis="-Z",
        up_axis="Y",
        fbx_apply_unit_scale=True,
        fbx_use_space_transform=True,
        gltf_yup=True,
        default_max_triangles=30000,
        notes="Unity 6 Left-Handed Y-Up, 1 unit = 1 meter, Pivot ที่ฐานกลางวัตถุ",
    ),
    "unreal": ExportPresetConfig(
        preset_id="unreal",
        display_name="Unreal Engine (Z-Up, cm Scale)",
        scale_factor=100.0,
        pivot_mode="bottom_center",
        forward_axis="X",
        up_axis="Z",
        fbx_apply_unit_scale=False,
        fbx_use_space_transform=False,
        gltf_yup=True,
        default_max_triangles=60000,
        notes="Unreal Engine Z-Up, 1 unit = 1 cm (Scale x100), Pivot ที่ฐานกลางวัตถุ",
    ),
    "roblox": ExportPresetConfig(
        preset_id="roblox",
        display_name="Roblox Studio (Y-Up, <= 10k Tris)",
        scale_factor=1.0,
        pivot_mode="bottom_center",
        forward_axis="-Z",
        up_axis="Y",
        fbx_apply_unit_scale=True,
        fbx_use_space_transform=True,
        gltf_yup=True,
        default_max_triangles=10000,
        notes="Roblox Studio แนะนำไม่เกิน 10,000 Triangles สำหรับ MeshPart",
    ),
}


def get_preset(preset_id: str) -> ExportPresetConfig:
    return GAME_ENGINE_PRESETS.get(preset_id, GAME_ENGINE_PRESETS["blender"])
