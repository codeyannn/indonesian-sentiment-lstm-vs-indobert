"""Read-only dataset loading and stratified subsampling for Indonesian Sentiment."""

# Import standard libraries for CSV reading and regex normalization
import csv
import re
from collections import Counter
from pathlib import Path

# Import scikit-learn helper for stratified subsampling
from sklearn.model_selection import StratifiedShuffleSplit

# Import dataset directory constant from utils
from src.utils import TUGAS2_DATASETS_DIR


def load_split_csv(file_path: Path) -> list[dict]:
    """Load a sentiment CSV split into a list of records with id, text, and label."""
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            # Strip outer whitespace while preserving original text content
            text = row.get("text", "").strip()
            label_str = row.get("label", "").strip()
            if text and label_str.isdigit():
                records.append({
                    "id": idx,
                    "text": text,
                    "label": int(label_str),
                })
    return records


def load_sentiment_splits(datasets_dir: Path = TUGAS2_DATASETS_DIR) -> dict[str, list[dict]]:
    """Load official train, dev, and test splits in read-only mode from Tugas 2."""
    return {
        "train": load_split_csv(datasets_dir / "train.csv"),
        "dev": load_split_csv(datasets_dir / "dev.csv"),
        "test": load_split_csv(datasets_dir / "test.csv"),
    }


def stratified_subsample(records: list[dict], n_samples: int, seed: int = 42) -> list[dict]:
    """Create a stratified subset of records preserving exact class proportions."""
    if n_samples >= len(records):
        return list(records)

    # Extract labels for stratified splitting
    labels = [r["label"] for r in records]
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
    train_idx, _ = next(splitter.split(records, labels))

    # Return selected records sorted by original index for deterministic order
    return [records[i] for i in sorted(train_idx)]


def normalize_for_near_dup_check(text: str) -> str:
    """Normalize text by collapsing whitespace and removing punctuation for duplicate checks."""
    cleaned = re.sub(r"[^\w\s]", "", text.casefold())
    return re.sub(r"\s+", " ", cleaned).strip()


def summarize_split_stats(splits: dict[str, list[dict]]) -> dict:
    """Compute basic label distribution and near-duplicate statistics across splits."""
    stats = {}
    norm_sets = {}

    for split_name, records in splits.items():
        labels = [r["label"] for r in records]
        counts = Counter(labels)
        total = len(records)
        norm_texts = [normalize_for_near_dup_check(r["text"]) for r in records]
        norm_sets[split_name] = set(norm_texts)

        stats[split_name] = {
            "num_samples": total,
            "class_0_negative": counts.get(0, 0),
            "class_1_positive": counts.get(1, 0),
            "positive_ratio": round(counts.get(1, 0) / total, 4) if total else 0.0,
            "near_dup_within_split": len(norm_texts) - len(norm_sets[split_name]),
        }

    # Check normalized near-duplicate overlaps across official splits
    stats["near_dup_overlaps"] = {
        "train_dev": len(norm_sets["train"] & norm_sets["dev"]),
        "train_test": len(norm_sets["train"] & norm_sets["test"]),
        "dev_test": len(norm_sets["dev"] & norm_sets["test"]),
    }
    return stats
