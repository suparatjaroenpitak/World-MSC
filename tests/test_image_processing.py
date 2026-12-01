"""Unit tests for Image Processing (PNG/JPG/WebP, segmentation, enhancement, multi-view)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from msc_studio.image_processing.processor import ImageProcessor


def _create_sample_rgba(path: Path) -> Path:
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((64, 48, 192, 208), fill=(210, 90, 50, 255))
    img.save(path)
    return path


def test_image_processor_validates_extension(tmp_path: Path):
    bad = tmp_path / "bad.bmp"
    bad.write_bytes(b"BM")
    with pytest.raises(ValueError, match="ไม่รองรับนามสกุลไฟล์"):
        ImageProcessor.validate_image_path(bad)


def test_image_processor_segments_and_centers_rgba(tmp_path: Path):
    src = _create_sample_rgba(tmp_path / "front.png")
    out = tmp_path / "processed_front.png"
    proc = ImageProcessor(target_size=512, foreground_ratio=0.85)
    res = proc.process_single(src, out, view="front", remove_bg=True, enhance=True)
    assert Path(res.output_path).is_file()
    assert res.width == 512 and res.height == 512
    assert res.bg_removal_method == "existing_alpha"
    assert 0.05 < res.foreground_coverage < 0.95


def test_image_processor_supports_multiview_and_rejects_invalid_view(tmp_path: Path):
    front = _create_sample_rgba(tmp_path / "front.png")
    back = _create_sample_rgba(tmp_path / "back.webp")
    proc = ImageProcessor(target_size=256)
    out = proc.process_views({"front": str(front), "back": str(back)}, tmp_path / "out")
    assert set(out.keys()) == {"front", "back"}

    with pytest.raises(ValueError, match="มุมมองภาพไม่ถูกต้อง"):
        proc.process_views({"diagonal": str(front)}, tmp_path / "out2")
