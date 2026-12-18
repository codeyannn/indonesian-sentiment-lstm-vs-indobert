"""CUDA-synchronized timing and GPU/RAM resource monitoring utilities."""

# Import standard timing and process inspection libraries
import os
import time
import psutil
import torch

# Attempt to import NVML for physical device VRAM/temperature/utilization checks
try:
    import pynvml
    _HAS_NVML = True
except ImportError:
    _HAS_NVML = False


def sync_cuda_if_available(device: torch.device | str | None = None) -> None:
    """Synchronize CUDA stream when running on GPU so elapsed time is accurate."""
    if torch.cuda.is_available():
        if device is None or str(device).startswith("cuda"):
            torch.cuda.synchronize()


class CudaTimer:
    """Context manager measuring wall-clock seconds with CUDA synchronization."""

    def __init__(self, use_cuda: bool = True):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.start_time = 0.0
        self.elapsed = 0.0

    def __enter__(self):
        if self.use_cuda:
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.use_cuda:
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.start_time


def get_process_ram_mb() -> float:
    """Return current Python process Resident Set Size (RSS) in megabytes."""
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 ** 2), 2)


def get_system_ram_gb() -> dict[str, float]:
    """Return total and available system RAM in gigabytes."""
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / (1024 ** 3), 2),
        "available_gb": round(vm.available / (1024 ** 3), 2),
    }


def get_nvml_gpu_snapshot(device_index: int = 0) -> dict:
    """Query physical GPU memory usage, utilization, and temperature via NVML."""
    if not (_HAS_NVML and torch.cuda.is_available()):
        return {}
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        return {
            "nvml_vram_used_mb": round(mem.used / (1024 ** 2), 2),
            "nvml_vram_free_mb": round(mem.free / (1024 ** 2), 2),
            "nvml_vram_total_mb": round(mem.total / (1024 ** 2), 2),
            "gpu_util_pct": int(util.gpu),
            "gpu_temp_c": int(temp),
        }
    except Exception as exc:
        return {"nvml_error": str(exc)}
