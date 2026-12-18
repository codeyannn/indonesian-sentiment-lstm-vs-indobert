"""Stage P0: Verify GPU, CUDA, precision support, library versions, RAM, and dataset hashes."""

# Import standard libraries for platform inspection and path handling
import platform
import sys
from pathlib import Path

# Add Tugas3 root to sys.path so src modules can be imported cleanly
TUGAS3_DIR = Path(__file__).resolve().parents[1]
if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

import torch
import numpy as np
import pandas as pd
import sklearn
import matplotlib
import seaborn

# Import project utilities for hashing, JSON saving, and resource snapshots
from src.timing import get_nvml_gpu_snapshot, get_process_ram_mb, get_system_ram_gb
from src.utils import RESULTS_DIR, TUGAS2_DATASETS_DIR, compute_sha256, save_json, utc_now_iso


def get_optional_package_version(pkg_name: str) -> str | None:
    """Safely retrieve version string of an optional installed package."""
    try:
        mod = __import__(pkg_name)
        return getattr(mod, "__version__", "installed_unknown_version")
    except ImportError:
        return None


def main() -> None:
    """Collect hardware, software, and dataset integrity metadata."""
    cuda_available = torch.cuda.is_available()
    gpu_info = {"cuda_available": cuda_available}

    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        gpu_info.update({
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{cap[0]}.{cap[1]}",
            "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "fp16_supported": True,
            "nvml_snapshot": get_nvml_gpu_snapshot(0),
        })

    # Compute SHA-256 hashes of read-only Tugas 2 sentiment CSV files
    dataset_hashes = {}
    for split_file in ["train.csv", "dev.csv", "test.csv"]:
        fp = TUGAS2_DATASETS_DIR / split_file
        dataset_hashes[split_file] = compute_sha256(fp) if fp.exists() else None

    env_report = {
        "timestamp_utc": utc_now_iso(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "packages": {
            "torch": torch.__version__,
            "transformers": get_optional_package_version("transformers"),
            "tokenizers": get_optional_package_version("tokenizers"),
            "safetensors": get_optional_package_version("safetensors"),
            "datasets": get_optional_package_version("datasets"),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
        },
        "gpu": gpu_info,
        "system_ram": get_system_ram_gb(),
        "process_ram_mb": get_process_ram_mb(),
        "dataset_sha256": dataset_hashes,
    }

    out_path = RESULTS_DIR / "environment.json"
    save_json(env_report, out_path)
    print(f"Environment check saved to: {out_path}")
    print(f"PyTorch: {torch.__version__} | CUDA available: {cuda_available}")
    if cuda_available:
        print(
            f"GPU: {gpu_info['device_name']} (CC {gpu_info['compute_capability']}, "
            f"{gpu_info['total_vram_gb']} GB) | BF16: {gpu_info['bf16_supported']}"
        )
        print(f"NVML idle snapshot: {gpu_info['nvml_snapshot']}")
    print(f"System RAM: {env_report['system_ram']}")


if __name__ == "__main__":
    main()
