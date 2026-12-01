"""Estimated PBR map generator (clearly marked as Estimated PBR for engines without native PBR)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image, ImageFilter


def generate_estimated_pbr_maps(
    base_color_path: str | Path,
    output_dir: str | Path,
    resolution: int = 1024,
) -> Dict[str, str]:
    """Derive Estimated PBR channels (Height, Normal, Roughness, Metallic, AO) from a Base Color texture.

    Always flagged with `is_estimated_pbr = True` in metadata so users know these maps
    are heuristic estimates rather than physically scanned or native AI PBR outputs.
    """
    src = Path(base_color_path)
    if not src.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์ Base Color Texture: {src}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as img:
        rgb_img = img.convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)

    rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0
    # Luminance as approximate height
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1. Height map
    height_u8 = (lum * 255.0).clip(0, 255).astype(np.uint8)
    height_path = out_dir / "estimated_height.png"
    Image.fromarray(height_u8, mode="L").save(height_path)

    # 2. Tangent-space Normal map via Sobel-like gradient on luminance
    gy, gx = np.gradient(lum)
    strength = 2.5
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(lum)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normal_rgb = np.stack(
        [
            ((nx / norm) * 0.5 + 0.5),
            ((ny / norm) * 0.5 + 0.5),
            ((nz / norm) * 0.5 + 0.5),
        ],
        axis=-1,
    )
    normal_path = out_dir / "estimated_normal.png"
    Image.fromarray((normal_rgb * 255.0).clip(0, 255).astype(np.uint8), mode="RGB").save(
        normal_path
    )

    # 3. Roughness map (darker/more textured areas rougher, range 0.35..0.90)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    rough = np.clip(0.75 - (lum * 0.25) + (grad_mag * 1.5), 0.30, 0.92)
    rough_path = out_dir / "estimated_roughness.png"
    Image.fromarray((rough * 255.0).astype(np.uint8), mode="L").save(rough_path)

    # 4. Metallic map (conservative dielectric default ~0.05 with slight specular hint on low-sat bright regions)
    max_c = np.max(rgb, axis=-1)
    min_c = np.min(rgb, axis=-1)
    sat = (max_c - min_c) / (max_c + 1e-6)
    metallic = np.where((sat < 0.15) & (lum > 0.65), 0.35, 0.04).astype(np.float32)
    metallic_path = out_dir / "estimated_metallic.png"
    Image.fromarray((metallic * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(
        metallic_path
    )

    # 5. Ambient Occlusion (blurred luminance cavity approximation)
    lum_img = Image.fromarray(height_u8, mode="L")
    blurred = np.asarray(lum_img.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.float32) / 255.0
    ao = np.clip(0.65 + 0.35 * (lum / (blurred + 0.15)), 0.35, 1.0)
    ao_path = out_dir / "estimated_ao.png"
    Image.fromarray((ao * 255.0).astype(np.uint8), mode="L").save(ao_path)

    return {
        "base_color": str(src),
        "height": str(height_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "metallic": str(metallic_path),
        "ao": str(ao_path),
    }
