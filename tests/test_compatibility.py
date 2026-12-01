"""Unit tests for compatibility checker and GPU/VRAM monitor."""

from __future__ import annotations

import pytest

from msc_studio.core.compatibility import (
    check_blender_compatibility,
    check_python_compatibility,
    run_full_compatibility_check,
)
from msc_studio.core.gpu_monitor import GPUMonitor


def test_python_compatibility_passes_on_supported_version():
    item = check_python_compatibility()
    assert item.status in ("ok", "warning")
    assert item.version


def test_blender_detection_returns_item():
    item = check_blender_compatibility()
    assert item.component == "Blender"
    assert item.status in ("ok", "warning", "error")


def test_full_compatibility_report_formats_text():
    report = run_full_compatibility_check()
    text = report.format_summary()
    assert "Python" in text
    assert "Blender" in text


def test_oom_recovery_retries_in_low_vram_mode():
    calls = []

    def flaky_gpu_fn(low_vram: bool) -> str:
        calls.append(low_vram)
        if not low_vram:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return "recovered_ok"

    retried = []
    result = GPUMonitor.run_with_oom_recovery(
        flaky_gpu_fn,
        initial_low_vram=False,
        on_retry=retried.append,
    )
    assert result == "recovered_ok"
    assert calls == [False, True]
    assert len(retried) == 1


def test_oom_recovery_raises_if_already_low_vram():
    def always_oom(low_vram: bool) -> str:
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="Low VRAM Mode"):
        GPUMonitor.run_with_oom_recovery(always_oom, initial_low_vram=True)
