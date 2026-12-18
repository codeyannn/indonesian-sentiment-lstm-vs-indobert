"""Stage P2: Run LSTM hyperparameter exploration strictly on train and dev (validation) splits."""

# Import standard libraries for CLI parsing, statistics, and path resolution
import argparse
import gc
import math
import statistics
import sys
from pathlib import Path

TUGAS3_DIR = Path(__file__).resolve().parents[1]
if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

import torch
from torch.utils.data import DataLoader

from src.data import load_sentiment_splits
from src.models_lstm import LSTMClassifier
from src.preprocess_lstm import (
    LSTMSentimentDataset,
    build_vocab,
    compute_lstm_truncation_stats,
)
from src.timing import CudaTimer
from src.trainer import train_and_validate_run
from src.utils import (
    CONFIGS_DIR,
    RESULTS_DIR,
    load_json,
    save_csv_rows,
    save_json,
    set_seed,
)


def aggregate_lstm_summary(runs_dir: Path, experiments_cfg: list[dict], seeds: list[int]) -> list[dict]:
    """Aggregate validation metrics across seeds for all completed LSTM experiments."""
    summary_rows = []
    for exp in experiments_cfg:
        exp_id = exp["exp_id"]
        val_f1s, val_accs, train_secs, best_epochs, conv_epochs, gaps = [], [], [], [], [], []
        params_total = None
        trunc_train_pct = None
        steps_per_epoch = None
        total_steps = None

        for seed in seeds:
            run_dir = runs_dir / f"{exp_id}__seed{seed}"
            metrics_file = run_dir / "val_metrics.json"
            timing_file = run_dir / "timing.json"
            cfg_file = run_dir / "config.json"
            if not (metrics_file.exists() and timing_file.exists() and cfg_file.exists()):
                continue

            vm = load_json(metrics_file)
            tm = load_json(timing_file)
            cf = load_json(cfg_file)

            val_f1s.append(vm["val_metrics"]["macro_f1"])
            val_accs.append(vm["val_metrics"]["accuracy"])
            train_secs.append(tm["total_pure_train_sec"])
            best_epochs.append(vm["best_epoch"])
            conv_epochs.append(vm["convergence_epoch_95pct"])
            gaps.append(vm["generalization_gap_loss"])
            params_total = vm["model_complexity"]["total_params"]
            trunc_train_pct = cf.get("train_truncation_pct")
            steps_per_epoch = cf.get("steps_per_epoch")
            total_steps = cf.get("total_optimizer_steps")

        if not val_f1s:
            continue

        f1_mean = round(statistics.mean(val_f1s), 4)
        f1_std = round(statistics.stdev(val_f1s), 4) if len(val_f1s) > 1 else 0.0
        acc_mean = round(statistics.mean(val_accs), 4)
        acc_std = round(statistics.stdev(val_accs), 4) if len(val_accs) > 1 else 0.0

        summary_rows.append({
            "exp_id": exp_id,
            "tier": exp["tier"],
            "description": exp["description"],
            "n_seeds": len(val_f1s),
            "val_macro_f1_mean": f1_mean,
            "val_macro_f1_std": f1_std,
            "val_accuracy_mean": acc_mean,
            "val_accuracy_std": acc_std,
            "avg_best_epoch": round(statistics.mean(best_epochs), 2),
            "avg_convergence_epoch_95pct": round(statistics.mean(conv_epochs), 2),
            "avg_generalization_gap_loss": round(statistics.mean(gaps), 4),
            "avg_train_sec": round(statistics.mean(train_secs), 2),
            "total_params": params_total,
            "train_truncation_pct": trunc_train_pct,
            "steps_per_epoch": steps_per_epoch,
            "total_optimizer_steps": total_steps,
        })

    if summary_rows:
        out_csv = RESULTS_DIR / "summary" / "lstm_val_summary.csv"
        save_csv_rows(summary_rows, list(summary_rows[0].keys()), out_csv)
    return summary_rows


def main() -> None:
    """Run requested LSTM experiments using official train and dev splits only."""
    parser = argparse.ArgumentParser(description="Run LSTM experiments for Tugas 3.")
    parser.add_argument("--exp-id", nargs="*", default=None, help="Optional list of exp_ids to run (e.g. L0 L-LR1).")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional seed override (e.g. 42).")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs that already produced val_metrics.json.")
    args = parser.parse_args()

    cfg_all = load_json(CONFIGS_DIR / "experiments.json")
    base_cfg = cfg_all["lstm_baseline"]
    exp_list = cfg_all["lstm_experiments"]
    seeds = args.seeds if args.seeds else cfg_all["seeds"]

    if args.exp_id:
        wanted = set(args.exp_id)
        exp_list = [e for e in exp_list if e["exp_id"] in wanted]
        if not exp_list:
            raise ValueError(f"No matching exp_id found in experiments.json for: {args.exp_id}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"LSTM Runner starting on device: {device}")

    # Load ONLY train and dev splits; test split is strictly isolated from tuning
    splits = load_sentiment_splits()
    train_records = splits["train"]
    dev_records = splits["dev"]

    # Build train-only vocabulary once (shared across all LSTM configs with min_freq=2)
    with CudaTimer(use_cuda=False) as vocab_timer:
        word_to_idx, vocab_stats = build_vocab(train_records, min_freq=base_cfg["min_freq"])
    vocab_size = vocab_stats["vocab_size_min_freq"]
    print(f"Train-only vocabulary built: {vocab_size} tokens in {vocab_timer.elapsed:.4f}s")

    # Cache encoded datasets by max_len so identical max_len configs reuse tensors fairly
    dataset_cache = {}
    runs_dir = RESULTS_DIR / "runs"

    for exp in exp_list:
        exp_id = exp["exp_id"]
        merged_cfg = {**base_cfg, **exp["overrides"], "exp_id": exp_id, "tier": exp["tier"]}
        max_len = merged_cfg["max_len"]

        if max_len not in dataset_cache:
            with CudaTimer(use_cuda=False) as train_enc_timer:
                train_ds = LSTMSentimentDataset(train_records, word_to_idx, max_len)
            with CudaTimer(use_cuda=False) as dev_enc_timer:
                dev_ds = LSTMSentimentDataset(dev_records, word_to_idx, max_len)

            train_trunc = compute_lstm_truncation_stats(train_records, max_len)
            dev_trunc = compute_lstm_truncation_stats(dev_records, max_len)
            dataset_cache[max_len] = {
                "train_ds": train_ds,
                "dev_ds": dev_ds,
                "train_trunc": train_trunc,
                "dev_trunc": dev_trunc,
                "prep_timing": {
                    "vocab_build_sec": round(vocab_timer.elapsed, 4),
                    "train_encode_sec": round(train_enc_timer.elapsed, 4),
                    "val_encode_sec": round(dev_enc_timer.elapsed, 4),
                    "total_prep_sec": round(vocab_timer.elapsed + train_enc_timer.elapsed + dev_enc_timer.elapsed, 4),
                },
            }

        cached = dataset_cache[max_len]
        train_ds = cached["train_ds"]
        dev_ds = cached["dev_ds"]
        steps_per_epoch = math.ceil(len(train_ds) / merged_cfg["batch_size"])
        total_optimizer_steps = steps_per_epoch * merged_cfg["epochs"]

        for seed in seeds:
            run_dir = runs_dir / f"{exp_id}__seed{seed}"
            if args.skip_existing and (run_dir / "val_metrics.json").exists():
                print(f"[SKIP] {exp_id} seed={seed} already exists.")
                continue

            print(f"[RUN] {exp_id} ({exp['description']}) | seed={seed} | bs={merged_cfg['batch_size']} | lr={merged_cfg['learning_rate']} | max_len={max_len}")
            set_seed(seed)

            # Deterministic DataLoader shuffling per seed
            dl_gen = torch.Generator()
            dl_gen.manual_seed(seed)
            train_loader = DataLoader(
                train_ds,
                batch_size=merged_cfg["batch_size"],
                shuffle=True,
                generator=dl_gen,
                num_workers=0,
            )
            val_loader = DataLoader(
                dev_ds,
                batch_size=64,
                shuffle=False,
                num_workers=0,
            )

            model = LSTMClassifier(
                vocab_size=vocab_size,
                embed_dim=merged_cfg["embed_dim"],
                hidden_dim=merged_cfg["hidden_dim"],
                num_classes=2,
                dropout=merged_cfg["dropout"],
                padding_idx=0,
                bidirectional=False,
            ).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=merged_cfg["learning_rate"])

            run_cfg = {
                **merged_cfg,
                "seed": seed,
                "vocab_size": vocab_size,
                "steps_per_epoch": steps_per_epoch,
                "total_optimizer_steps": total_optimizer_steps,
                "train_truncation_pct": cached["train_trunc"]["truncation_rate_pct"],
                "val_truncation_pct": cached["dev_trunc"]["truncation_rate_pct"],
                "device": str(device),
            }

            result = train_and_validate_run(
                model=model,
                model_type="lstm",
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                scheduler=None,
                epochs=merged_cfg["epochs"],
                device=device,
                run_dir=run_dir,
                config_dict=run_cfg,
                preprocessing_timing=cached["prep_timing"],
                grad_accum=1,
                max_grad_norm=merged_cfg["max_grad_norm"],
                use_amp=False,
                val_records=dev_records,
            )

            vm = result["val_summary"]["val_metrics"]
            tm = result["timing"]
            print(
                f"  -> Done | Best Epoch: {result['val_summary']['best_epoch']} | "
                f"Val Macro F1: {vm['macro_f1']:.2f}% | Val Acc: {vm['accuracy']:.2f}% | "
                f"Pure Train: {tm['total_pure_train_sec']:.2f}s | Peak VRAM: {tm['peak_torch_allocated_mb']:.1f} MB"
            )

            # Clean up model and optimizer memory after each run
            del model, optimizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_rows = aggregate_lstm_summary(runs_dir, cfg_all["lstm_experiments"], cfg_all["seeds"])
    if summary_rows:
        save_json({"experiments": summary_rows}, RESULTS_DIR / "summary" / "lstm_val_summary.json")
        print(f"\nLSTM validation summary updated ({len(summary_rows)} configs).")


if __name__ == "__main__":
    main()
