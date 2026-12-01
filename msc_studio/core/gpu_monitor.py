"""GPU detection, real-time VRAM monitoring, Low VRAM Mode, and OOM recovery."""

from __future__ import annotations

import gc
import logging
import subprocess
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

logger = logging.getLogger("msc_studio.gpu")

T = TypeVar("T")


@dataclass
class GPUStatus:
    available: bool
    name: str
    total_vram_mb: float
    used_vram_mb: float
    free_vram_mb: float
    utilization_percent: Optional[float] = None
    temperature_c: Optional[float] = None
    cuda_available_in_torch: bool = False
    recommended_low_vram: bool = True
    source: str = "none"

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_mb / 1024.0

    @property
    def used_vram_gb(self) -> float:
        return self.used_vram_mb / 1024.0

    @property
    def free_vram_gb(self) -> float:
        return self.free_vram_mb / 1024.0

    @property
    def usage_percent(self) -> float:
        if self.total_vram_mb <= 0:
            return 0.0
        return min(100.0, max(0.0, (self.used_vram_mb / self.total_vram_mb) * 100.0))


class GPUMonitor:
    """Queries NVIDIA GPU metrics via pynvml, torch.cuda, or nvidia-smi."""

    def __init__(self, low_vram_threshold_gb: float = 6.5) -> None:
        self.low_vram_threshold_gb = low_vram_threshold_gb

    def _torch_cuda_ready(self) -> bool:
        try:
            import torch  # type: ignore

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def get_status(self) -> GPUStatus:
        torch_cuda = self._torch_cuda_ready()

        # 1. Try pynvml (fastest, lowest overhead)
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                temp = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )
                total_mb = mem.total / (1024**2)
                used_mb = mem.used / (1024**2)
                free_mb = mem.free / (1024**2)
                return GPUStatus(
                    available=True,
                    name=str(name),
                    total_vram_mb=total_mb,
                    used_vram_mb=used_mb,
                    free_vram_mb=free_mb,
                    utilization_percent=float(util.gpu),
                    temperature_c=float(temp),
                    cuda_available_in_torch=torch_cuda,
                    recommended_low_vram=(total_mb / 1024.0) <= self.low_vram_threshold_gb,
                    source="pynvml",
                )
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass

        # 2. Try nvidia-smi CLI
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    total_mb = float(parts[1])
                    used_mb = float(parts[2])
                    free_mb = float(parts[3])
                    util = float(parts[4]) if len(parts) > 4 and parts[4].isdigit() else None
                    temp = float(parts[5]) if len(parts) > 5 and parts[5].isdigit() else None
                    return GPUStatus(
                        available=True,
                        name=parts[0],
                        total_vram_mb=total_mb,
                        used_vram_mb=used_mb,
                        free_vram_mb=free_mb,
                        utilization_percent=util,
                        temperature_c=temp,
                        cuda_available_in_torch=torch_cuda,
                        recommended_low_vram=(total_mb / 1024.0) <= self.low_vram_threshold_gb,
                        source="nvidia-smi",
                    )
        except Exception:
            pass

        # 3. Try torch.cuda fallback
        if torch_cuda:
            try:
                import torch  # type: ignore

                props = torch.cuda.get_device_properties(0)
                total_mb = props.total_memory / (1024**2)
                used_mb = torch.cuda.memory_allocated(0) / (1024**2)
                free_mb = max(0.0, total_mb - used_mb)
                return GPUStatus(
                    available=True,
                    name=props.name,
                    total_vram_mb=total_mb,
                    used_vram_mb=used_mb,
                    free_vram_mb=free_mb,
                    cuda_available_in_torch=True,
                    recommended_low_vram=(total_mb / 1024.0) <= self.low_vram_threshold_gb,
                    source="torch.cuda",
                )
            except Exception:
                pass

        return GPUStatus(
            available=False,
            name="CPU Only (No NVIDIA GPU detected)",
            total_vram_mb=0.0,
            used_vram_mb=0.0,
            free_vram_mb=0.0,
            cuda_available_in_torch=False,
            recommended_low_vram=True,
            source="none",
        )

    @staticmethod
    def clear_vram_cache() -> None:
        """Aggressively reclaim Python + CUDA memory."""
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    @staticmethod
    def is_oom_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return (
            "out of memory" in msg
            or "cuda oom" in msg
            or "cublas_status_alloc_failed" in msg
        )

    @classmethod
    def run_with_oom_recovery(
        cls,
        fn: Callable[[bool], T],
        initial_low_vram: bool = False,
        on_retry: Optional[Callable[[str], None]] = None,
    ) -> T:
        """Execute a GPU callable; if CUDA OOM occurs, clear VRAM and retry in Low VRAM mode."""
        try:
            return fn(initial_low_vram)
        except RuntimeError as exc:
            if not cls.is_oom_error(exc):
                raise
            cls.clear_vram_cache()
            if not initial_low_vram:
                msg = "ตรวจพบ CUDA Out-of-Memory — ล้าง VRAM Cache และลองใหม่ด้วย Low VRAM Mode"
                logger.warning(msg)
                if on_retry:
                    on_retry(msg)
                return fn(True)
            raise RuntimeError(
                "CUDA Out-of-Memory แม้จะเปิด Low VRAM Mode แล้ว — กรุณาลด Resolution หรือใช้ Remote GPU Server"
            ) from exc
