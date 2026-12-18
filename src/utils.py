"""Utility functions for reproducibility, hashing, and structured I/O."""

# Import standard libraries for hashing, JSON/CSV serialization, and OS paths
import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

# Import third-party numerical and deep learning libraries
import numpy as np
import torch

# Define root directory paths relative to this module
SRC_DIR = Path(__file__).resolve().parent
TUGAS3_DIR = SRC_DIR.parent
TUGAS2_DATASETS_DIR = TUGAS3_DIR.parent / "Tugas2" / "datasets" / "sentiment_id"
RESULTS_DIR = TUGAS3_DIR / "results"
CHECKPOINTS_DIR = TUGAS3_DIR / "checkpoints"
CONFIGS_DIR = TUGAS3_DIR / "configs"


def set_seed(seed: int, deterministic_cudnn: bool = False) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    # Seed built-in Python random module and hash seed
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Seed NumPy random number generator
    np.random.seed(seed)

    # Seed PyTorch CPU and all available CUDA devices
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Configure cuDNN benchmark vs deterministic mode consistently across runs
    torch.backends.cudnn.benchmark = False
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for dataset integrity tracking."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        # Read file in 64 KB chunks to keep memory usage minimal
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_json(data: dict, path: Path) -> None:
    """Save dictionary as formatted UTF-8 JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict:
    """Load JSON file into a Python dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv_rows(rows: list[dict], fieldnames: list[str], path: Path) -> None:
    """Save a list of dictionaries to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()
