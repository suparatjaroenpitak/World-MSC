"""Image processing pipeline supporting PNG, JPG, JPEG, WebP, BG removal, segmentation, enhancement, and multi-view."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from msc_studio.core.models import ViewAngle

logger = logging.getLogger("msc_studio.image_processing")

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class ProcessedImageResult:
    view: str
    source_path: str
    output_path: str
    width: int
    height: int
    bg_removal_method: str
    foreground_coverage: float


class ImageProcessor:
    """Prepares single-view or multi-view images for 3D reconstruction."""

    def __init__(self, target_size: int = 1024, foreground_ratio: float = 0.85) -> None:
        self.target_size = target_size
        self.foreground_ratio = foreground_ratio
        self._rembg_session = None

    @staticmethod
    def validate_image_path(path: str | Path) -> Path:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์รูปภาพ: {p}")
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"ไม่รองรับนามสกุลไฟล์ '{p.suffix}' — รองรับเฉพาะ PNG, JPG, JPEG และ WebP"
            )
        return p

    def _has_meaningful_alpha(self, img: Image.Image) -> bool:
        if img.mode != "RGBA":
            return False
        alpha = np.asarray(img.getchannel("A"))
        transparent_ratio = float(np.mean(alpha < 245))
        opaque_ratio = float(np.mean(alpha > 20))
        return transparent_ratio > 0.03 and opaque_ratio > 0.02

    def remove_background(self, img: Image.Image) -> Tuple[Image.Image, str]:
        """Remove background using existing alpha, rembg (u2net), or OpenCV GrabCut fallback."""
        rgba = img.convert("RGBA")
        if self._has_meaningful_alpha(rgba):
            return rgba, "existing_alpha"

        # 1. Try rembg (U2-Net)
        try:
            import rembg  # type: ignore

            if self._rembg_session is None:
                self._rembg_session = rembg.new_session("u2net")
            result = rembg.remove(rgba, session=self._rembg_session)
            if isinstance(result, Image.Image):
                return result.convert("RGBA"), "rembg_u2net"
        except Exception as exc:
            logger.warning("rembg ไม่พร้อมใช้งาน (%s) — ใช้ OpenCV GrabCut แทน", exc)

        # 2. Fallback: OpenCV GrabCut object segmentation
        try:
            import cv2  # type: ignore

            rgb = np.asarray(rgba.convert("RGB"))
            h, w = rgb.shape[:2]
            mask = np.zeros((h, w), np.uint8)
            margin_x = max(2, int(w * 0.05))
            margin_y = max(2, int(h * 0.05))
            rect = (margin_x, margin_y, max(1, w - 2 * margin_x), max(1, h - 2 * margin_y))
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(rgb, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            fg_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)

            # Only apply if foreground is reasonable
            fg_ratio = float(np.mean(fg_mask > 0))
            if 0.02 < fg_ratio < 0.98:
                out_arr = np.dstack([rgb, fg_mask])
                return Image.fromarray(out_arr, mode="RGBA"), "opencv_grabcut"
        except Exception as exc:
            logger.warning("OpenCV GrabCut ล้มเหลว (%s) — คงพื้นหลังเดิม", exc)

        return rgba, "none_kept_original"

    def enhance_image(self, img: Image.Image) -> Image.Image:
        """Apply mild contrast and sharpness enhancement while preserving silhouette."""
        rgba = img.convert("RGBA")
        alpha = rgba.getchannel("A")
        rgb = rgba.convert("RGB")
        rgb = ImageEnhance.Contrast(rgb).enhance(1.06)
        rgb = ImageEnhance.Sharpness(rgb).enhance(1.12)
        rgb = rgb.filter(ImageFilter.MedianFilter(size=3)) if min(rgb.size) >= 512 else rgb
        out = rgb.convert("RGBA")
        out.putalpha(alpha)
        return out

    def segment_and_center(self, img: Image.Image) -> Tuple[Image.Image, float]:
        """Crop tight around segmented foreground and center on a square canvas."""
        rgba = img.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"))
        ys, xs = np.where(alpha > 15)

        if len(xs) == 0 or len(ys) == 0:
            # No transparent pixels — center-fit original image
            canvas = Image.new("RGBA", (self.target_size, self.target_size), (127, 127, 127, 255))
            fitted = ImageOps.contain(rgba, (self.target_size, self.target_size), Image.Resampling.LANCZOS)
            offset = ((self.target_size - fitted.width) // 2, (self.target_size - fitted.height) // 2)
            canvas.paste(fitted, offset, fitted)
            return canvas, 1.0

        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        cropped = rgba.crop((x0, y0, x1, y1))

        fg_pixels = float(np.sum(alpha[y0:y1, x0:x1] > 15))
        coverage = fg_pixels / float(max(1, alpha.size))

        max_side = int(self.target_size * self.foreground_ratio)
        scale = min(max_side / max(1, cropped.width), max_side / max(1, cropped.height))
        new_w = max(1, int(round(cropped.width * scale)))
        new_h = max(1, int(round(cropped.height * scale)))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", (self.target_size, self.target_size), (0, 0, 0, 0))
        offset = ((self.target_size - new_w) // 2, (self.target_size - new_h) // 2)
        canvas.paste(resized, offset, resized)
        return canvas, coverage

    def process_single(
        self,
        image_path: str | Path,
        output_path: str | Path,
        view: str = ViewAngle.FRONT.value,
        remove_bg: bool = True,
        enhance: bool = True,
    ) -> ProcessedImageResult:
        src = self.validate_image_path(image_path)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(src) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGBA")

        bg_method = "skipped"
        if remove_bg:
            img, bg_method = self.remove_background(img)

        if enhance:
            img = self.enhance_image(img)

        centered, coverage = self.segment_and_center(img)
        centered.save(out, format="PNG")

        logger.info(
            "Preprocessed [%s] %s -> %s (method=%s, fg=%.1f%%)",
            view,
            src.name,
            out.name,
            bg_method,
            coverage * 100.0,
        )
        return ProcessedImageResult(
            view=view,
            source_path=str(src),
            output_path=str(out),
            width=centered.width,
            height=centered.height,
            bg_removal_method=bg_method,
            foreground_coverage=coverage,
        )

    def process_views(
        self,
        input_images: Dict[str, str],
        output_dir: str | Path,
        remove_bg: bool = True,
        enhance: bool = True,
    ) -> Dict[str, ProcessedImageResult]:
        valid_views = {v.value for v in ViewAngle}
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        results: Dict[str, ProcessedImageResult] = {}
        for view, path in input_images.items():
            if view not in valid_views:
                raise ValueError(
                    f"มุมมองภาพไม่ถูกต้อง: '{view}' (ต้องเป็น {sorted(valid_views)})"
                )
            out_file = out_dir / f"preprocessed_{view}.png"
            results[view] = self.process_single(
                image_path=path,
                output_path=out_file,
                view=view,
                remove_bg=remove_bg,
                enhance=enhance,
            )
        return results
