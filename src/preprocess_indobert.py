"""IndoBERT preprocessing: WordPiece tokenization, dynamic padding, and truncation tracking."""

# Import PyTorch dataset and tensor utilities
import torch
from torch.utils.data import Dataset


def compute_indobert_truncation_stats(records: list[dict], tokenizer, max_len: int) -> dict:
    """Compute percentage of samples truncated at max_len in WordPiece subword tokens."""
    texts = [r["text"] for r in records]
    # Tokenize without truncation to measure full WordPiece subword length (including [CLS]/[SEP])
    encoded = tokenizer(texts, truncation=False, padding=False)
    lengths = [len(ids) for ids in encoded["input_ids"]]
    total = len(lengths)
    truncated = sum(1 for l in lengths if l > max_len)
    return {
        "max_len": max_len,
        "total_samples": total,
        "truncated_samples": truncated,
        "truncation_rate_pct": round((truncated / total) * 100.0, 2) if total else 0.0,
    }


class IndoBERTSentimentDataset(Dataset):
    """PyTorch Dataset storing pre-tokenized WordPiece input_ids and attention_mask."""

    def __init__(self, records: list[dict], tokenizer, max_seq_len: int):
        texts = [r["text"] for r in records]
        labels = [r["label"] for r in records]

        # Measure untruncated lengths first to record exact truncation rate
        full_enc = tokenizer(texts, truncation=False, padding=False)
        self.truncated_count = sum(1 for ids in full_enc["input_ids"] if len(ids) > max_seq_len)
        self.total_count = len(texts)

        # Encode with truncation at max_seq_len; padding is deferred to dynamic collator
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_seq_len,
            padding=False,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class DynamicPaddingCollator:
    """Collate batches by padding dynamically to the longest sequence in each batch."""

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []

        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids_batch.append(item["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask_batch.append(item["attention_mask"] + [0] * pad_len)
            labels_batch.append(item["labels"])

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
            "labels": torch.tensor(labels_batch, dtype=torch.long),
        }
