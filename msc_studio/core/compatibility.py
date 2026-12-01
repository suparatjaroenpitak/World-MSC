"""Environment compatibility checker for Python, PyTorch, CUDA, and Blender 5.x."""

from __future__ import annotations

import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from msc_studio.core.config import detect_blender_executable


@dataclass
class CompatibilityItem:
    component: str
    status: str  # "ok", "warning", "error"
    version: str
    detail: str


@dataclass
class CompatibilityReport:
    os_info: str
    items: List[CompatibilityItem] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(i.status == "error" for i in self.items)

    @property
    def is_gpu_ready(self) -> bool:
        for i in self.items:
            if i.component == "PyTorch CUDA" and i.status == "ok":
                return True
        return False

    @property
    def is_blender_ready(self) -> bool:
        for i in self.items:
            if i.component == "Blender" and i.status == "ok":
                return True
        return False

    def format_summary(self) -> str:
        lines = [f"OS: {self.os_info}"]
        for item in self.items:
            icon = {"ok": "[OK]", "warning": "[WARN]", "error": "[ERR]"}.get(
                item.status, "[?]"
            )
            lines.append(f"{icon} {item.component}: {item.version} — {item.detail}")
        return "\n".join(lines)


def check_python_compatibility() -> CompatibilityItem:
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    if (3, 10) <= (ver.major, ver.minor) <= (3, 12):
        return CompatibilityItem(
            component="Python",
            status="ok",
            version=ver_str,
            detail="รองรับ PyTorch CUDA, PySide6 และ AI Engines",
        )
    if (ver.major, ver.minor) >= (3, 13):
        return CompatibilityItem(
            component="Python",
            status="warning",
            version=ver_str,
            detail="Python 3.13+ อาจยังไม่รองรับบาง AI wheel แนะนำ Python 3.10–3.12",
        )
    return CompatibilityItem(
        component="Python",
        status="error",
        version=ver_str,
        detail="ต้องใช้ Python 3.10 ถึง 3.12",
    )


def check_pytorch_cuda_compatibility() -> CompatibilityItem:
    try:
        import torch  # type: ignore
    except ImportError:
        return CompatibilityItem(
            component="PyTorch CUDA",
            status="error",
            version="Not Installed",
            detail="ยังไม่ได้ติดตั้ง PyTorch — รัน Setup.bat เพื่อติดตั้ง PyTorch CUDA",
        )

    torch_ver = getattr(torch, "__version__", "unknown")
    cuda_ver = getattr(torch.version, "cuda", None)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        status = "ok"
        detail = f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), CUDA {cuda_ver}"
        if vram_gb <= 6.5:
            detail += " — แนะนำเปิด Low VRAM Mode"
        return CompatibilityItem(
            component="PyTorch CUDA",
            status=status,
            version=f"torch {torch_ver} / CUDA {cuda_ver}",
            detail=detail,
        )

    return CompatibilityItem(
        component="PyTorch CUDA",
        status="warning",
        version=f"torch {torch_ver} (CPU-only)",
        detail="ติดตั้ง PyTorch แบบ CPU-only หรือไม่พบ CUDA — ควรติดตั้ง PyTorch CUDA wheel เพื่อใช้ RTX GPU",
    )


def check_blender_compatibility(blender_path: Optional[str] = None) -> CompatibilityItem:
    exe = detect_blender_executable(blender_path)
    if not exe:
        return CompatibilityItem(
            component="Blender",
            status="error",
            version="Not Found",
            detail="ไม่พบ Blender 5.x ในเครื่อง กรุณาติดตั้ง Blender 5.x หรือกำหนด MSC_BLENDER_PATH",
        )

    try:
        proc = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        match = re.search(r"Blender\s+(\d+\.\d+(?:\.\d+)?)", out)
        version_str = match.group(1) if match else "Unknown"
        major = int(version_str.split(".")[0]) if match else 0
        if major >= 5:
            return CompatibilityItem(
                component="Blender",
                status="ok",
                version=version_str,
                detail=f"พบ Blender {version_str} ที่ {exe}",
            )
        if major == 4:
            return CompatibilityItem(
                component="Blender",
                status="warning",
                version=version_str,
                detail=f"พบ Blender {version_str} (แนะนำ Blender 5.x) ที่ {exe}",
            )
        return CompatibilityItem(
            component="Blender",
            status="error",
            version=version_str,
            detail=f"Blender เวอร์ชันต่ำเกินไป ({version_str}) ต้องใช้ Blender 5.x",
        )
    except Exception as exc:
        return CompatibilityItem(
            component="Blender",
            status="error",
            version="Error",
            detail=f"ไม่สามารถรัน Blender ({exe}): {exc}",
        )


def check_pyside6_compatibility() -> CompatibilityItem:
    try:
        import PySide6  # type: ignore

        ver = getattr(PySide6, "__version__", "unknown")
        return CompatibilityItem(
            component="PySide6 GUI",
            status="ok",
            version=ver,
            detail="พร้อมใช้งาน Dark Mode Desktop GUI",
        )
    except ImportError:
        return CompatibilityItem(
            component="PySide6 GUI",
            status="error",
            version="Not Installed",
            detail="ยังไม่ได้ติดตั้ง PySide6 — รัน Setup.bat",
        )


def run_full_compatibility_check(blender_path: Optional[str] = None) -> CompatibilityReport:
    report = CompatibilityReport(
        os_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        items=[
            check_python_compatibility(),
            check_pytorch_cuda_compatibility(),
            check_blender_compatibility(blender_path),
            check_pyside6_compatibility(),
        ],
    )
    return report
