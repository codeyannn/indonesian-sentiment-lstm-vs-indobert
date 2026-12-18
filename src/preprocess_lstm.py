"""LSTM preprocessing: regex tokenization, train-only vocabulary, and tensor encoding."""

# Import standard libraries for token counting and regex matching
import collections
import re

# Import PyTorch dataset utilities
import torch
from torch.utils.data import Dataset

# Match Tugas 2 regex pattern preserving Unicode alphanumeric words
TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)

# Define special vocabulary tokens and fixed indices
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1


def tokenize_lstm(text: str) -> list[str]:
    """Tokenize lowercase text into Unicode alphanumeric tokens (LSTM tokens)."""
    return TOKEN_PATTERN.findall(text.casefold())


def build_vocab(train_records: list[dict], min_freq: int = 2) -> tuple[dict[str, int], dict]:
    """Build word-to-index vocabulary strictly from training records."""
    counter = collections.Counter()
    for rec in train_records:
        counter.update(tokenize_lstm(rec["text"]))

    # Initialize vocabulary with padding and unknown tokens
    word_to_idx = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for word, freq in sorted(counter.items()):
        if freq >= min_freq:
            word_to_idx[word] = len(word_to_idx)

    # Record vocabulary statistics for reporting
    vocab_stats = {
        "total_unique_raw_tokens": len(counter),
        "vocab_size_min_freq": len(word_to_idx),
        "min_freq": min_freq,
    }
    return word_to_idx, vocab_stats


def compute_lstm_truncation_stats(records: list[dict], max_len: int) -> dict:
    """Compute exact percentage of samples truncated at a given LSTM token length."""
    lengths = [len(tokenize_lstm(r["text"])) for r in records]
    total = len(lengths)
    truncated = sum(1 for l in lengths if l > max_len)
    return {
        "max_len": max_len,
        "total_samples": total,
        "truncated_samples": truncated,
        "truncation_rate_pct": round((truncated / total) * 100.0, 2) if total else 0.0,
    }


class LSTMSentimentDataset(Dataset):
    """PyTorch Dataset storing encoded token IDs, true unpadded lengths, and labels."""

    def __init__(self, records: list[dict], word_to_idx: dict[str, int], max_seq_len: int):
        self.samples = []
        self.truncated_count = 0

        for rec in records:
            tokens = tokenize_lstm(rec["text"])
            if len(tokens) > max_seq_len:
                self.truncated_count += 1

            # Clamp sequence length to [1, max_seq_len] so pack_padded_sequence never receives 0
            actual_len = max(1, min(len(tokens), max_seq_len))
            indices = [word_to_idx.get(t, UNK_IDX) for t in tokens[:max_seq_len]]

            # Right-pad sequence with PAD_IDX up to max_seq_len
            if len(indices) < max_seq_len:
                indices += [PAD_IDX] * (max_seq_len - len(indices))

            self.samples.append((
                torch.tensor(indices, dtype=torch.long),
                torch.tensor(actual_len, dtype=torch.long),
                torch.tensor(rec["label"], dtype=torch.long),
            ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]
