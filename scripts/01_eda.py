"""Stage P1: Exploratory Data Analysis comparing raw words, LSTM tokens, and IndoBERT subwords."""

# Import standard libraries for statistics and path setup
import statistics
import sys
from pathlib import Path

TUGAS3_DIR = Path(__file__).resolve().parents[1]
if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

from transformers import AutoTokenizer

from src.data import load_sentiment_splits, summarize_split_stats
from src.preprocess_indobert import compute_indobert_truncation_stats
from src.preprocess_lstm import compute_lstm_truncation_stats, tokenize_lstm
from src.timing import CudaTimer
from src.utils import RESULTS_DIR, save_csv_rows, save_json, utc_now_iso

INDOBERT_MODEL_NAME = "indobenchmark/indobert-base-p1"


def summarize_lengths(lengths: list[int]) -> dict:
    """Compute descriptive percentiles for a list of integer token lengths."""
    s = sorted(lengths)
    n = len(s)
    pct = lambda p: s[min(n - 1, int(p * n))]
    return {
        "count": n,
        "min": s[0],
        "mean": round(statistics.mean(s), 2),
        "median": float(statistics.median(s)),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": s[-1],
    }


def main() -> None:
    """Run full EDA across train, dev, and test splits for all three length definitions."""
    splits = load_sentiment_splits()
    split_stats = summarize_split_stats(splits)

    print(f"Loading IndoBERT tokenizer ({INDOBERT_MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME)

    length_distributions = {}
    truncation_rows = []

    for split_name, records in splits.items():
        texts = [r["text"] for r in records]

        # 1. Raw whitespace-separated word counts
        ws_lengths = [len(t.split()) for t in texts]

        # 2. LSTM alphanumeric regex token counts (measured with timing)
        with CudaTimer(use_cuda=False) as lstm_tok_timer:
            lstm_lengths = [len(tokenize_lstm(t)) for t in texts]

        # 3. IndoBERT WordPiece subword token counts (includes [CLS] and [SEP])
        with CudaTimer(use_cuda=False) as bert_tok_timer:
            enc = tokenizer(texts, truncation=False, padding=False)
            bert_lengths = [len(ids) for ids in enc["input_ids"]]

        length_distributions[split_name] = {
            "whitespace_words": summarize_lengths(ws_lengths),
            "lstm_regex_tokens": summarize_lengths(lstm_lengths),
            "indobert_wordpiece_subwords": summarize_lengths(bert_lengths),
            "tokenization_time_sec": {
                "lstm_regex": round(lstm_tok_timer.elapsed, 4),
                "indobert_wordpiece": round(bert_tok_timer.elapsed, 4),
            },
        }

        # Record exact truncation percentages across candidate max_len thresholds
        for limit in [16, 32, 64, 128]:
            lstm_trunc = compute_lstm_truncation_stats(records, limit)
            bert_trunc = compute_indobert_truncation_stats(records, tokenizer, limit)
            truncation_rows.append({
                "split": split_name,
                "max_len": limit,
                "total_samples": len(records),
                "lstm_truncated_count": lstm_trunc["truncated_samples"],
                "lstm_truncation_pct": lstm_trunc["truncation_rate_pct"],
                "indobert_truncated_count": bert_trunc["truncated_samples"],
                "indobert_truncation_pct": bert_trunc["truncation_rate_pct"],
            })

    eda_dir = RESULTS_DIR / "eda"
    save_json({
        "timestamp_utc": utc_now_iso(),
        "model_tokenizer": INDOBERT_MODEL_NAME,
        "split_stats": split_stats,
        "length_distributions": length_distributions,
    }, eda_dir / "eda_summary.json")

    save_csv_rows(
        truncation_rows,
        [
            "split",
            "max_len",
            "total_samples",
            "lstm_truncated_count",
            "lstm_truncation_pct",
            "indobert_truncated_count",
            "indobert_truncation_pct",
        ],
        eda_dir / "truncation_rates.csv",
    )

    print("\n=== Length Summary (Train Split) ===")
    for k, v in length_distributions["train"].items():
        if k != "tokenization_time_sec":
            print(f"  {k}: {v}")
    print("\n=== Truncation Rates (%) ===")
    for row in truncation_rows:
        if row["split"] == "train":
            print(
                f"  max_len={row['max_len']:>3} | LSTM: {row['lstm_truncation_pct']:>6.2f}% "
                f"| IndoBERT WordPiece: {row['indobert_truncation_pct']:>6.2f}%"
            )


if __name__ == "__main__":
    main()
