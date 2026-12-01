"""Headless Blender 5.x Python worker script (executed inside Blender subprocess).

Usage:
    blender --background --factory-startup --python blender_pipeline.py -- --config <job.json>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def emit_progress(percent: float, message: str) -> None:
    print(f"MSC_PROGRESS:{percent:.1f}:{message}", flush=True)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_mesh(filepath: str) -> bpy.types.Object:
    ext = Path(filepath).suffix.lower()
    before_objs = set(bpy.data.objects)

    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=filepath)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=filepath)
    elif ext == ".blend":
        with bpy.data.libraries.load(filepath, link=False) as (data_from, data_to):
            data_to.objects = data_from.objects
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    else:
        raise ValueError(f"Unsupported input mesh format: {ext}")

    new_meshes = [
        o for o in bpy.data.objects if o not in before_objs and o.type == "MESH"
    ]
    if not new_meshes:
        raise RuntimeError(f"ไม่พบ Mesh ภายในไฟล์ {filepath}")

    bpy.ops.object.select_all(action="DESELECT")
    for o in new_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = new_meshes[0]

    if len(new_meshes) > 1:
        bpy.ops.object.join()

    obj = bpy.context.view_layer.objects.active
    obj.name = "MSC_Asset"
    return obj


def collect_mesh_stats(obj: bpy.types.Object) -> Dict[str, Any]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    verts = len(bm.verts)
    edges = len(bm.edges)
    faces = len(bm.faces)
    tris = sum(max(0, len(f.verts) - 2) for f in bm.faces)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    loose_verts = sum(1 for v in bm.verts if len(v.link_faces) == 0)

    if verts > 0:
        coords = [obj.matrix_world @ v.co for v in bm.verts]
        xs = [c.x for c in coords]
        ys = [c.y for c in coords]
        zs = [c.z for c in coords]
        bbox_min = [round(min(xs), 5), round(min(ys), 5), round(min(zs), 5)]
        bbox_max = [round(max(xs), 5), round(max(ys), 5), round(max(zs), 5)]
    else:
        bbox_min = [0.0, 0.0, 0.0]
        bbox_max = [0.0, 0.0, 0.0]

    bm.free()
    return {
        "vertices": verts,
        "edges": edges,
        "faces": faces,
        "triangles": tris,
        "non_manifold_edges": non_manifold,
        "loose_vertices": loose_verts,
        "uv_layers": len(obj.data.uv_layers),
        "bounding_box_min": bbox_min,
        "bounding_box_max": bbox_max,
    }


def normalize_transform_and_pivot(
    obj: bpy.types.Object, pivot_mode: str = "bottom_center", scale_factor: float = 1.0
) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if not obj.data.vertices:
        return

    coords = [v.co for v in obj.data.vertices]
    min_x = min(c.x for c in coords)
    max_x = max(c.x for c in coords)
    min_y = min(c.y for c in coords)
    max_y = max(c.y for c in coords)
    min_z = min(c.z for c in coords)
    max_z = max(c.z for c in coords)

    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    cz = min_z if pivot_mode == "bottom_center" else (min_z + max_z) * 0.5

    # Normalize to ~1.0 meter max dimension before applying engine scale_factor
    max_dim = max(max_x - min_x, max_y - min_y, max_z - min_z, 1e-6)
    norm_scale = (1.0 / max_dim) * scale_factor

    for v in obj.data.vertices:
        v.co.x = (v.co.x - cx) * norm_scale
        v.co.y = (v.co.y - cy) * norm_scale
        v.co.z = (v.co.z - cz) * norm_scale
    obj.data.update()


def repair_mesh(obj: bpy.types.Object, preserve_sharp_edges: bool = True) -> Dict[str, int]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    before_verts = len(bm.verts)
    # 1. Remove duplicate vertices
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    after_merge_verts = len(bm.verts)
    duplicates_removed = max(0, before_verts - after_merge_verts)

    # 2. Remove degenerate zero-area faces and loose vertices
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges[:])
    loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

    # 3. Fill small unintentional holes only (sides <= 8 preserves intentional large openings)
    boundary_edges = [e for e in bm.edges if e.is_boundary]
    holes_filled = 0
    if boundary_edges:
        res = bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=8)
        holes_filled = len(res.get("faces", []))

    # 4. Recalculate outward-facing normals
    if bm.faces:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    # 5. Tag sharp edges to help preserve crisp silhouettes during decimation
    if preserve_sharp_edges:
        sharp_angle = math.radians(35.0)
        for e in bm.edges:
            if len(e.link_faces) == 2:
                angle = e.calc_face_angle(0.0)
                if angle >= sharp_angle:
                    e.smooth = False

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return {
        "duplicates_removed": duplicates_removed,
        "holes_filled": holes_filled,
    }


def duplicate_object(obj: bpy.types.Object, new_name: str) -> bpy.types.Object:
    dup = obj.copy()
    dup.data = obj.data.copy()
    dup.name = new_name
    bpy.context.collection.objects.link(dup)
    return dup


def optimize_polygons(
    obj: bpy.types.Object,
    target_triangles: int,
    quad_retopology: bool = False,
) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    stats = collect_mesh_stats(obj)
    current_tris = stats["triangles"]
    if current_tris <= 0:
        return

    if current_tris > target_triangles:
        ratio = max(0.005, min(1.0, float(target_triangles) / float(current_tris)))
        mod = obj.modifiers.new(name="MSC_Decimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = not quad_retopology
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if quad_retopology:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.join_triangles(
            bm,
            faces=bm.faces[:],
            angle_face_threshold=math.radians(40.0),
            angle_shape_threshold=math.radians(40.0),
        )
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()


def compute_shape_deviation(
    high_obj: bpy.types.Object, low_obj: bpy.types.Object
) -> float:
    """Compute mean vertex-to-surface distance normalized by high-poly bounding box diagonal."""
    if not high_obj.data.polygons or not low_obj.data.vertices:
        return 0.0

    bm_high = bmesh.new()
    bm_high.from_mesh(high_obj.data)
    bvh = BVHTree.FromBMesh(bm_high)
    bm_high.free()

    coords = [v.co for v in high_obj.data.vertices]
    diag = (
        Vector((
            max(c.x for c in coords) - min(c.x for c in coords),
            max(c.y for c in coords) - min(c.y for c in coords),
            max(c.z for c in coords) - min(c.z for c in coords),
        )).length
    )
    if diag <= 1e-6:
        return 0.0

    verts = low_obj.data.vertices
    step = max(1, len(verts) // 2000)
    dists: List[float] = []
    for i in range(0, len(verts), step):
        _loc, _norm, _idx, dist = bvh.find_nearest(verts[i].co)
        if dist is not None:
            dists.append(dist)

    if not dists:
        return 0.0
    mean_dist = sum(dists) / len(dists)
    return round(mean_dist / diag, 6)


def generate_uvs(obj: bpy.types.Object, uv_method: str = "smart_uv_project") -> float:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")

    if uv_method == "seam_unwrap":
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.mesh.edges_select_sharp(sharpness=math.radians(45.0))
        bpy.ops.mesh.mark_seam(clear=False)
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.02)
    else:
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66.0),
            island_margin=0.02,
            scale_to_bounds=True,
        )

    try:
        bpy.ops.uv.pack_islands(margin=0.02)
    except Exception:
        pass

    bpy.ops.object.mode_set(mode="OBJECT")
    return estimate_uv_overlap_ratio(obj)


def estimate_uv_overlap_ratio(obj: bpy.types.Object, grid_size: int = 128) -> float:
    """Estimate UV overlap ratio by rasterizing UV face bounding boxes on a grid."""
    if not obj.data.uv_layers or not obj.data.polygons:
        return 0.0

    uv_layer = obj.data.uv_layers.active.data
    occupied: Dict[Tuple[int, int], int] = {}
    total_cells = 0
    overlapped_cells = 0

    for poly in obj.data.polygons:
        us = [uv_layer[li].uv.x for li in poly.loop_indices]
        vs = [uv_layer[li].uv.y for li in poly.loop_indices]
        cx = int(max(0, min(grid_size - 1, (sum(us) / len(us)) * grid_size)))
        cy = int(max(0, min(grid_size - 1, (sum(vs) / len(vs)) * grid_size)))
        key = (cx, cy)
        total_cells += 1
        if key in occupied:
            overlapped_cells += 1
        occupied[key] = occupied.get(key, 0) + 1

    if total_cells == 0:
        return 0.0
    return round(overlapped_cells / float(total_cells), 4)


def export_uv_preview_image(obj: bpy.types.Object, out_path: str, size: int = 1024) -> Optional[str]:
    """Render UV wireframe layout directly to a PNG image without needing GUI."""
    if not obj.data.uv_layers or not obj.data.polygons:
        return None

    img = bpy.data.images.new("MSC_UV_Preview", width=size, height=size, alpha=True)
    pixels = [0.08, 0.09, 0.12, 1.0] * (size * size)
    uv_layer = obj.data.uv_layers.active.data

    def draw_line(x0: int, y0: int, x1: int, y1: int) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            if 0 <= x0 < size and 0 <= y0 < size:
                idx = (y0 * size + x0) * 4
                pixels[idx] = 0.25
                pixels[idx + 1] = 0.85
                pixels[idx + 2] = 0.95
                pixels[idx + 3] = 1.0
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    max_polys = min(len(obj.data.polygons), 20000)
    step = max(1, len(obj.data.polygons) // max_polys)
    for p_idx in range(0, len(obj.data.polygons), step):
        poly = obj.data.polygons[p_idx]
        loops = list(poly.loop_indices)
        n = len(loops)
        for i in range(n):
            uv_a = uv_layer[loops[i]].uv
            uv_b = uv_layer[loops[(i + 1) % n]].uv
            draw_line(
                int(uv_a.x * (size - 1)),
                int(uv_a.y * (size - 1)),
                int(uv_b.x * (size - 1)),
                int(uv_b.y * (size - 1)),
            )

    img.pixels.foreach_set(pixels)
    img.filepath_raw = out_path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return out_path


def _ensure_material_nodes(mat: bpy.types.Material) -> bpy.types.NodeTree:
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat.node_tree


def bake_vertex_colors_and_maps(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    textures_dir: Path,
    resolution: int,
) -> Dict[str, str]:
    """Bake Base Color (from high-poly vertex colors if present), Normal, and AO onto low-poly UV."""
    textures_dir.mkdir(parents=True, exist_ok=True)
    baked: Dict[str, str] = {}

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    # Prepare high-poly emission material from color attributes if available
    color_attrs = getattr(high_obj.data, "color_attributes", None)
    has_vcol = bool(color_attrs and len(color_attrs) > 0)

    if has_vcol:
        vcol_name = color_attrs[0].name
        hi_mat = bpy.data.materials.new("MSC_HighPoly_VCol")
        nt = _ensure_material_nodes(hi_mat)
        nt.nodes.clear()
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        emit_node = nt.nodes.new("ShaderNodeEmission")
        attr_node = nt.nodes.new("ShaderNodeAttribute")
        attr_node.attribute_name = vcol_name
        nt.links.new(attr_node.outputs["Color"], emit_node.inputs["Color"])
        nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
        high_obj.data.materials.clear()
        high_obj.data.materials.append(hi_mat)

    # Prepare low-poly target material with image texture node
    lo_mat = bpy.data.materials.new("MSC_Bake_Target")
    lo_nt = _ensure_material_nodes(lo_mat)
    bsdf = lo_nt.nodes.get("Principled BSDF")
    tex_node = lo_nt.nodes.new("ShaderNodeTexImage")
    lo_nt.nodes.active = tex_node
    low_obj.data.materials.clear()
    low_obj.data.materials.append(lo_mat)

    bpy.ops.object.select_all(action="DESELECT")
    high_obj.hide_render = False
    low_obj.hide_render = False
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    def _bake_channel(channel_key: str, bake_type: str, colorspace: str, filename: str) -> Optional[str]:
        img = bpy.data.images.new(
            f"MSC_{channel_key}", width=resolution, height=resolution, alpha=False
        )
        img.colorspace_settings.name = colorspace
        tex_node.image = img
        lo_nt.nodes.active = tex_node
        try:
            bpy.ops.object.bake(
                type=bake_type,
                use_selected_to_active=True,
                cage_extrusion=0.05,
                max_ray_distance=0.1,
                margin=8,
            )
            out_file = str(textures_dir / filename)
            img.filepath_raw = out_file
            img.file_format = "PNG"
            img.save()
            return out_file
        except Exception as exc:
            print(f"MSC_WARN: Bake {channel_key} skipped: {exc}", flush=True)
            return None
        finally:
            bpy.data.images.remove(img)

    if has_vcol:
        p = _bake_channel("base_color", "EMIT", "sRGB", "base_color.png")
        if p:
            baked["base_color"] = p

    p_norm = _bake_channel("normal", "NORMAL", "Non-Color", "normal.png")
    if p_norm:
        baked["normal"] = p_norm

    p_ao = _bake_channel("ao", "AO", "Non-Color", "ao.png")
    if p_ao:
        baked["ao"] = p_ao

    return baked


def assign_pbr_material(
    obj: bpy.types.Object, texture_paths: Dict[str, str]
) -> None:
    """Create Principled BSDF material and wire all available PBR maps with correct color spaces."""
    mat = bpy.data.materials.new("MSC_PBR_Material")
    nt = _ensure_material_nodes(mat)
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    def _load_tex(path: str, colorspace: str, loc: Tuple[int, int]):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.location = loc
        img = bpy.data.images.load(path, check_existing=True)
        img.colorspace_settings.name = colorspace
        node.image = img
        return node

    base_node = None
    if "base_color" in texture_paths and os.path.isfile(texture_paths["base_color"]):
        base_node = _load_tex(texture_paths["base_color"], "sRGB", (-600, 300))

    if "ao" in texture_paths and os.path.isfile(texture_paths["ao"]) and base_node is not None:
        ao_node = _load_tex(texture_paths["ao"], "Non-Color", (-600, 550))
        mix_node = nt.nodes.new("ShaderNodeMix")
        mix_node.data_type = "RGBA"
        mix_node.blend_type = "MULTIPLY"
        mix_node.inputs["Factor"].default_value = 0.5
        mix_node.location = (-280, 350)
        nt.links.new(base_node.outputs["Color"], mix_node.inputs[6])
        nt.links.new(ao_node.outputs["Color"], mix_node.inputs[7])
        nt.links.new(mix_node.outputs[2], bsdf.inputs["Base Color"])
    elif base_node is not None:
        nt.links.new(base_node.outputs["Color"], bsdf.inputs["Base Color"])

    if "metallic" in texture_paths and os.path.isfile(texture_paths["metallic"]):
        n = _load_tex(texture_paths["metallic"], "Non-Color", (-600, 50))
        nt.links.new(n.outputs["Color"], bsdf.inputs["Metallic"])

    if "roughness" in texture_paths and os.path.isfile(texture_paths["roughness"]):
        n = _load_tex(texture_paths["roughness"], "Non-Color", (-600, -200))
        nt.links.new(n.outputs["Color"], bsdf.inputs["Roughness"])

    if "normal" in texture_paths and os.path.isfile(texture_paths["normal"]):
        n = _load_tex(texture_paths["normal"], "Non-Color", (-600, -450))
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-280, -450)
        nt.links.new(n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if "height" in texture_paths and os.path.isfile(texture_paths["height"]):
        n = _load_tex(texture_paths["height"], "Non-Color", (-600, -700))
        disp = nt.nodes.new("ShaderNodeDisplacement")
        disp.inputs["Scale"].default_value = 0.02
        disp.location = (-280, -700)
        nt.links.new(n.outputs["Color"], disp.inputs["Height"])
        out_node = nt.nodes.get("Material Output")
        if out_node:
            nt.links.new(disp.outputs["Displacement"], out_node.inputs["Displacement"])

    if "emission" in texture_paths and os.path.isfile(texture_paths["emission"]):
        n = _load_tex(texture_paths["emission"], "sRGB", (-600, -950))
        if "Emission Color" in bsdf.inputs:
            nt.links.new(n.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 1.0

    if "opacity" in texture_paths and os.path.isfile(texture_paths["opacity"]):
        n = _load_tex(texture_paths["opacity"], "Non-Color", (-600, -1200))
        if "Alpha" in bsdf.inputs:
            nt.links.new(n.outputs["Color"], bsdf.inputs["Alpha"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)


def create_collision_convex_hull(obj: bpy.types.Object) -> bpy.types.Object:
    col_obj = duplicate_object(obj, "UCX_MSC_Asset")
    bm = bmesh.new()
    bm.from_mesh(col_obj.data)
    res = bmesh.ops.convex_hull(bm, input=bm.verts[:])
    # Delete interior geometry not part of the convex hull
    hull_geom = set(res.get("geom", []))
    to_del_verts = [v for v in bm.verts if v not in hull_geom]
    if to_del_verts:
        bmesh.ops.delete(bm, geom=to_del_verts, context="VERTS")
    bm.to_mesh(col_obj.data)
    bm.free()
    col_obj.data.update()
    return col_obj


def render_real_mesh_preview(obj: bpy.types.Object, out_path: str, size: int = 512) -> Optional[str]:
    """Render a real 3D preview image directly from the processed mesh geometry."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out_path

    if hasattr(scene.display.shading, "light"):
        scene.display.shading.light = "STUDIO"
    if hasattr(scene.display.shading, "color_type"):
        scene.display.shading.color_type = "MATERIAL"

    # Compute mesh bounding box center & radius
    coords = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not coords:
        return None
    min_v = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    max_v = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    center = (min_v + max_v) * 0.5
    radius = max((max_v - min_v).length * 0.5, 0.1)

    cam_data = bpy.data.cameras.new("MSC_PreviewCam")
    cam_obj = bpy.data.objects.new("MSC_PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_dist = radius * 2.6
    cam_obj.location = center + Vector((cam_dist * 0.75, -cam_dist * 0.85, cam_dist * 0.45))
    direction = center - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    bpy.ops.render.render(write_still=True)

    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    return out_path if os.path.isfile(out_path) else None


def export_object(
    obj: bpy.types.Object,
    out_path: str,
    fmt: str,
    preset: Dict[str, Any],
) -> str:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    fmt_upper = fmt.upper()
    if fmt_upper == "GLB":
        bpy.ops.export_scene.gltf(
            filepath=out_path,
            export_format="GLB",
            use_selection=True,
            export_yup=bool(preset.get("gltf_yup", True)),
            export_texcoords=True,
            export_normals=True,
            export_materials="EXPORT",
        )
    elif fmt_upper == "GLTF":
        bpy.ops.export_scene.gltf(
            filepath=out_path,
            export_format="GLTF_SEPARATE",
            use_selection=True,
            export_yup=bool(preset.get("gltf_yup", True)),
            export_texcoords=True,
            export_normals=True,
            export_materials="EXPORT",
        )
    elif fmt_upper == "FBX":
        bpy.ops.export_scene.fbx(
            filepath=out_path,
            use_selection=True,
            apply_unit_scale=bool(preset.get("fbx_apply_unit_scale", True)),
            use_space_transform=bool(preset.get("fbx_use_space_transform", True)),
            axis_forward=str(preset.get("forward_axis", "-Z")),
            axis_up=str(preset.get("up_axis", "Y")),
            path_mode="COPY",
            embed_textures=True,
        )
    elif fmt_upper == "OBJ":
        bpy.ops.wm.obj_export(
            filepath=out_path,
            export_selected_objects=True,
            export_uv=True,
            export_normals=True,
            export_materials=True,
        )
    elif fmt_upper == "STL":
        bpy.ops.wm.stl_export(
            filepath=out_path,
            export_selected_objects=True,
        )
    elif fmt_upper == "BLEND":
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=out_path)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")

    return out_path


def run_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    emit_progress(5, "เริ่มต้น Blender 5.x Background Worker")
    clear_scene()

    input_mesh = cfg["input_mesh"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    textures_dir = output_dir / "textures"
    preset = cfg.get("preset", {})

    emit_progress(12, "กำลังนำเข้า Mesh เข้าสู่ Blender...")
    obj = import_mesh(input_mesh)
    stats_before = collect_mesh_stats(obj)

    emit_progress(22, "กำลังปรับ Transform, Pivot และสเกลตาม Preset...")
    normalize_transform_and_pivot(
        obj,
        pivot_mode=str(preset.get("pivot_mode", "bottom_center")),
        scale_factor=float(preset.get("scale_factor", 1.0)),
    )

    emit_progress(32, "กำลังซ่อมแซม Mesh (Remove Doubles, Normals, Selective Hole Fill)...")
    repair_info = repair_mesh(
        obj, preserve_sharp_edges=bool(cfg.get("preserve_sharp_edges", True))
    )

    # Keep high-poly reference for baking & shape deviation
    high_obj = duplicate_object(obj, "MSC_HighPoly_Ref")
    high_obj.hide_viewport = True

    emit_progress(45, "กำลังปรับจำนวน Polygon และ Retopology...")
    target_tris = int(cfg.get("target_triangles", 25000))
    optimize_polygons(
        obj,
        target_triangles=target_tris,
        quad_retopology=bool(cfg.get("quad_retopology", False)),
    )

    shape_dev = compute_shape_deviation(high_obj, obj)

    emit_progress(58, "กำลังสร้าง UV Mapping และตรวจสอบ UV Overlap...")
    uv_overlap = generate_uvs(obj, uv_method=str(cfg.get("uv_method", "smart_uv_project")))
    uv_preview_path = export_uv_preview_image(
        obj, str(output_dir / "uv_preview.png"), size=1024
    )

    texture_paths: Dict[str, str] = dict(cfg.get("external_textures", {}))
    if bool(cfg.get("bake_textures", True)):
        emit_progress(68, "กำลัง Bake Texture (High-to-Low Poly) ด้วย Cycles...")
        baked = bake_vertex_colors_and_maps(
            high_obj=high_obj,
            low_obj=obj,
            textures_dir=textures_dir,
            resolution=int(cfg.get("texture_resolution", 1024)),
        )
        for k, v in baked.items():
            texture_paths.setdefault(k, v)

    # Remove high-poly helper before preview render & export
    bpy.data.objects.remove(high_obj, do_unlink=True)

    emit_progress(76, "กำลังสร้าง Principled BSDF Material...")
    if texture_paths:
        assign_pbr_material(obj, texture_paths)

    stats_after = collect_mesh_stats(obj)
    stats_after["duplicates_removed"] = repair_info["duplicates_removed"]
    stats_after["holes_filled"] = repair_info["holes_filled"]
    stats_after["uv_overlap_ratio"] = uv_overlap
    stats_after["shape_deviation_ratio"] = shape_dev

    emit_progress(82, "กำลังเรนเดอร์ภาพ Preview จาก Mesh 3D จริง...")
    render_preview_path = render_real_mesh_preview(
        obj, str(output_dir / "render_preview.png"), size=512
    )

    # Export requested formats
    emit_progress(88, "กำลัง Export ไฟล์ 3D...")
    exported_paths: Dict[str, str] = {}
    base_name = str(cfg.get("asset_name", "msc_model")).replace(" ", "_")
    for fmt in cfg.get("export_formats", ["GLB"]):
        ext = fmt.lower()
        out_file = str(output_dir / f"{base_name}.{ext}")
        export_object(obj, out_file, fmt, preset)
        exported_paths[fmt.upper()] = out_file

    # Optional LOD0..LOD3
    lod_paths: Dict[str, str] = {}
    if bool(cfg.get("generate_lods", False)):
        emit_progress(93, "กำลังสร้าง LOD0, LOD1, LOD2 และ LOD3...")
        lod_dir = output_dir / "lods"
        lod_dir.mkdir(exist_ok=True)
        lod_ratios = {"LOD0": 1.0, "LOD1": 0.5, "LOD2": 0.25, "LOD3": 0.125}
        primary_fmt = cfg.get("export_formats", ["GLB"])[0].upper()
        primary_ext = primary_fmt.lower()
        for lod_name, factor in lod_ratios.items():
            lod_obj = duplicate_object(obj, f"{base_name}_{lod_name}")
            if factor < 1.0:
                optimize_polygons(
                    lod_obj,
                    target_triangles=max(500, int(stats_after["triangles"] * factor)),
                    quad_retopology=False,
                )
            lod_file = str(lod_dir / f"{base_name}_{lod_name}.{primary_ext}")
            export_object(lod_obj, lod_file, primary_fmt, preset)
            lod_paths[lod_name] = lod_file
            bpy.data.objects.remove(lod_obj, do_unlink=True)

    # Optional Collision Mesh (Convex Hull)
    collision_path: Optional[str] = None
    if bool(cfg.get("generate_collision", False)):
        emit_progress(96, "กำลังสร้าง Collision Mesh (Convex Hull)...")
        col_obj = create_collision_convex_hull(obj)
        col_file = str(output_dir / f"{base_name}_collision.glb")
        export_object(col_obj, col_file, "GLB", preset)
        collision_path = col_file
        bpy.data.objects.remove(col_obj, do_unlink=True)

    emit_progress(100, "Blender Worker ทำงานเสร็จสมบูรณ์")
    return {
        "success": True,
        "stats_before": stats_before,
        "stats_after": stats_after,
        "exported_paths": exported_paths,
        "lod_paths": lod_paths,
        "collision_mesh_path": collision_path,
        "texture_paths": texture_paths,
        "uv_preview_path": uv_preview_path,
        "render_preview_path": render_preview_path,
    }


def main() -> int:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    result_path = cfg["result_json"]
    try:
        res = run_pipeline(cfg)
    except Exception as exc:
        res = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"MSC_ERROR:{exc}", flush=True)
        return 1

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
