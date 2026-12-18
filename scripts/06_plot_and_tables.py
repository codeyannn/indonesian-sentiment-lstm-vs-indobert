"""Stage P5: Generate publication-grade plots and master summary tables from actual P2-P5 results."""

# Configure writable Matplotlib cache directory before importing pyplot
import os
import sys
from pathlib import Path

TUGAS3_DIR = Path(__file__).resolve().parents[1]
if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

mpl_cache = TUGAS3_DIR / ".cache" / "matplotlib"
mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_cache)

import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import RESULTS_DIR, load_json, save_csv_rows

# Set clean academic visual styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.bbox"] = "tight"

COLORS = {
    "lstm": "#0F766E",      # Deep teal
    "bert": "#1D4ED8",      # Royal blue
    "accent": "#D97706",    # Amber
    "danger": "#DC2626",    # Crimson
    "muted": "#64748B",     # Slate
}


def load_history_df(run_name: str) -> pd.DataFrame:
    """Load epoch-by-epoch training history CSV for a given run folder."""
    return pd.read_csv(RESULTS_DIR / "runs" / run_name / "history.csv")


def plot_01_dataset_and_truncation(fig_dir: Path) -> None:
    """Plot class distribution across splits and truncation rates per tokenizer."""
    eda = load_json(RESULTS_DIR / "eda" / "eda_summary.json")
    trunc_df = pd.read_csv(RESULTS_DIR / "eda" / "truncation_rates.csv")
    train_trunc = trunc_df[trunc_df["split"] == "train"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Panel A: Class imbalance across official splits
    splits = ["train", "dev", "test"]
    neg_counts = [eda["split_stats"][s]["class_0_negative"] for s in splits]
    pos_counts = [eda["split_stats"][s]["class_1_positive"] for s in splits]
    x = np.arange(len(splits))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, neg_counts, width=w, label="Negative (0)", color=COLORS["muted"])
    b2 = axes[0].bar(x + w / 2, pos_counts, width=w, label="Positive (1)", color=COLORS["lstm"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Train (7,926)", "Dev (1,132)", "Test (2,266)"])
    axes[0].set_ylabel("Number of Samples")
    axes[0].set_title("A. Class Distribution (~65:35 Imbalance)")
    axes[0].legend()
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{int(h):,}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=9)

    # Panel B: Truncation rates for LSTM regex tokens vs IndoBERT WordPiece
    axes[1].plot(train_trunc["max_len"], train_trunc["lstm_truncation_pct"], marker="o", linewidth=2.2, color=COLORS["lstm"], label="LSTM Regex Tokens")
    axes[1].plot(train_trunc["max_len"], train_trunc["indobert_truncation_pct"], marker="s", linewidth=2.2, color=COLORS["bert"], label="IndoBERT WordPiece Subwords")
    for _, r in train_trunc.iterrows():
        axes[1].annotate(f"{r['lstm_truncation_pct']:.1f}%", (r["max_len"], r["lstm_truncation_pct"]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=COLORS["lstm"])
        axes[1].annotate(f"{r['indobert_truncation_pct']:.1f}%", (r["max_len"], r["indobert_truncation_pct"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=COLORS["bert"])
    axes[1].set_xticks([16, 32, 64, 128])
    axes[1].set_ylim(-5, 95)
    axes[1].set_xlabel("max_len (Model-Specific Tokens)")
    axes[1].set_ylabel("Truncated Samples (%)")
    axes[1].set_title("B. Truncation Rate on Train Split (7,926 Samples)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "01_dataset_and_truncation.png")
    plt.close()


def plot_02_lstm_learning_curves(fig_dir: Path) -> None:
    """Plot LSTM learning curves across LR and Dropout variations (seed 42)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: LR curves (Train dashed vs Val solid)
    lr_configs = [
        ("L-LR1__seed42", "LR = 1e-4", COLORS["muted"]),
        ("L0__seed42", "LR = 1e-3 (Baseline)", COLORS["lstm"]),
        ("L-LR2__seed42", "LR = 1e-2 (L-best)", COLORS["accent"]),
    ]
    for run_name, label, col in lr_configs:
        df = load_history_df(run_name)
        axes[0].plot(df["epoch"], df["val_loss"], marker="o", markersize=4, linewidth=2, color=col, label=f"{label} Val Loss")
        axes[0].plot(df["epoch"], df["train_loss"], linestyle="--", linewidth=1.4, alpha=0.75, color=col, label=f"{label} Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("A. LSTM Learning Rate Effect on Loss (Seed 42)")
    axes[0].legend(fontsize=8, ncol=2)

    # Panel B: Dropout curves on Val Macro F1
    do_configs = [
        ("L-DO1__seed42", "Dropout = 0.0 (No Reg.)", COLORS["danger"]),
        ("L0__seed42", "Dropout = 0.3 (Baseline)", COLORS["lstm"]),
        ("L-DO2__seed42", "Dropout = 0.5 (High Reg.)", COLORS["bert"]),
        ("L-LR2__seed42", "L-LR2 (LR=1e-2, DO=0.3)", COLORS["accent"]),
    ]
    for run_name, label, col in do_configs:
        df = load_history_df(run_name)
        axes[1].plot(df["epoch"], df["val_macro_f1"], marker="o", markersize=4, linewidth=2, color=col, label=label)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro F1 (%)")
    axes[1].set_title("B. LSTM Validation Macro F1 Dynamics (Seed 42)")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "02_lstm_learning_curves.png")
    plt.close()


def plot_03_lstm_comparison(fig_dir: Path) -> None:
    """Plot horizontal bar chart of 13 LSTM configurations (3-seed Mean +/- Std)."""
    df = pd.read_csv(RESULTS_DIR / "summary" / "lstm_val_summary.csv")
    df_sorted = df.sort_values("val_macro_f1_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    colors = [
        COLORS["accent"] if eid == "L-LR2" else (COLORS["lstm"] if eid == "L0" else "#60A5FA")
        for eid in df_sorted["exp_id"]
    ]
    y_pos = np.arange(len(df_sorted))
    ax.barh(y_pos, df_sorted["val_macro_f1_mean"], xerr=df_sorted["val_macro_f1_std"], color=colors, capsize=4, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['exp_id']} ({r['description']})" for _, r in df_sorted.iterrows()], fontsize=9)
    ax.set_xlim(85.0, 94.0)
    ax.set_xlabel("Validation Macro F1 (%) — 3-Seed Mean ± Std")
    ax.set_title("LSTM Hyperparameter Exploration (13 Configs × 3 Seeds on Dev Split)")
    for idx, (_, r) in enumerate(df_sorted.iterrows()):
        ax.text(r["val_macro_f1_mean"] + r["val_macro_f1_std"] + 0.08, idx, f"{r['val_macro_f1_mean']:.2f}%", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "03_lstm_hyperparameter_comparison.png")
    plt.close()


def plot_04_indobert_learning_curves(fig_dir: Path) -> None:
    """Plot IndoBERT learning curves across learning rates (showing 1e-4 destabilization)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    configs = [
        ("B-LR1__seed42", "B-LR1 (1e-5)", COLORS["lstm"]),
        ("B0__seed42", "B0 (2e-5, Baseline)", COLORS["bert"]),
        ("B-WD1__seed42", "B-WD1 (2e-5, WD=0.0, B-best)", COLORS["accent"]),
        ("B-LR2__seed42", "B-LR2 (5e-5)", "#8B5CF6"),
        ("B-LR3__seed42", "B-LR3 (1e-4, Destabilized)", COLORS["danger"]),
    ]
    for run_name, label, col in configs:
        df = load_history_df(run_name)
        axes[0].plot(df["epoch"], df["val_loss"], marker="o", linewidth=2, color=col, label=label)
        axes[1].plot(df["epoch"], df["val_macro_f1"], marker="o", linewidth=2, color=col, label=label)

    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].set_title("A. IndoBERT Validation Loss across Learning Rates (Seed 42)")
    axes[0].legend(fontsize=8.5)

    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro F1 (%)")
    axes[1].set_title("B. IndoBERT Validation Macro F1 across Learning Rates (Seed 42)")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "04_indobert_learning_curves.png")
    plt.close()


def plot_05_indobert_variations_and_bs(fig_dir: Path) -> None:
    """Plot IndoBERT validation variations and physical batch micro-benchmark throughput."""
    df = pd.read_csv(RESULTS_DIR / "summary" / "indobert_val_summary.csv").sort_values("val_macro_f1_mean", ascending=True)
    bs_df = pd.read_csv(RESULTS_DIR / "summary" / "indobert_bs_benchmark.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    colors = [
        COLORS["accent"] if eid == "B-WD1" else (COLORS["bert"] if eid == "B0" else "#93C5FD")
        for eid in df["exp_id"]
    ]
    y_pos = np.arange(len(df))
    axes[0].barh(y_pos, df["val_macro_f1_mean"], xerr=df["val_macro_f1_std"], color=colors, capsize=4)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{r['exp_id']} (n={int(r['n_seeds'])})" for _, r in df.iterrows()], fontsize=9)
    axes[0].set_xlim(93.0, 97.0)
    axes[0].set_xlabel("Validation Macro F1 (%)")
    axes[0].set_title("A. IndoBERT Variations (Note: B-WD1/LR1/WD2 Tied)")
    for idx, (_, r) in enumerate(df.iterrows()):
        axes[0].text(r["val_macro_f1_mean"] + r["val_macro_f1_std"] + 0.05, idx, f"{r['val_macro_f1_mean']:.2f}%", va="center", fontsize=8.5)

    # Panel B: Physical batch throughput vs Peak Reserved VRAM
    x_bs = np.arange(len(bs_df))
    bars = axes[1].bar(x_bs, bs_df["samples_per_sec"], color=COLORS["bert"], width=0.45)
    axes[1].set_xticks(x_bs)
    axes[1].set_xticklabels([f"phys={int(r['physical_batch_size'])}\n(accum={int(r['grad_accum'])})" for _, r in bs_df.iterrows()])
    axes[1].set_ylabel("Training Throughput (samples/sec)")
    axes[1].set_title("B. Physical Batch Micro-Benchmark (Effective Batch = 16)")
    axes[1].set_ylim(0, 78)
    for bar, (_, r) in zip(bars, bs_df.iterrows()):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.1f} samp/s\n({r['peak_torch_reserved_mb']:.0f} MB resv)",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center", va="bottom", fontsize=8.5
        )

    plt.tight_layout()
    plt.savefig(fig_dir / "05_indobert_variations_and_bs.png")
    plt.close()


def plot_06_final_test_and_o1(fig_dir: Path, final_report: dict, o1_report: dict, classical: dict) -> None:
    """Plot Full-Resource vs Low-Resource (O1) Test Macro F1 and Training Cost Trade-off."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: Full (7,926) vs Low-Resource (2,000) vs TF-IDF & Majority
    labels = [
        "Majority\nClass",
        "TF-IDF +\nLogReg",
        "LSTM\n(2k O1)",
        "LSTM\n(7.9k Full)",
        "IndoBERT\n(2k O1)",
        "IndoBERT\n(7.9k Full)",
    ]
    o1_lstm = next(r for r in o1_report["summary"] if "LSTM" in r["model"])
    o1_bert = next(r for r in o1_report["summary"] if "IndoBERT" in r["model"])

    means = [
        classical["majority_class"]["test"]["macro_f1"],
        classical["tfidf_logreg"]["test"]["macro_f1"],
        o1_lstm["test_macro_f1_mean"],
        final_report["lstm_best"]["macro_f1_mean"],
        o1_bert["test_macro_f1_mean"],
        final_report["indobert_best"]["macro_f1_mean"],
    ]
    stds = [0.0, 0.0, o1_lstm["test_macro_f1_std"], final_report["lstm_best"]["macro_f1_std"], o1_bert["test_macro_f1_std"], final_report["indobert_best"]["macro_f1_std"]]
    bar_cols = [COLORS["muted"], "#94A3B8", "#5EEAD4", COLORS["lstm"], "#93C5FD", COLORS["bert"]]

    x = np.arange(len(labels))
    bars = axes[0].bar(x, means, yerr=stds, color=bar_cols, capsize=4, width=0.58)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(30, 103)
    axes[0].set_ylabel("Test Macro F1 (%)")
    axes[0].set_title("A. Test Performance: Baselines, Full vs Low-Resource (O1)")
    for bar, m, sd in zip(bars, means, stds):
        axes[0].annotate(f"{m:.2f}%", (bar.get_x() + bar.get_width() / 2, m + sd + 0.8), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Performance vs Training Time Trade-off (LSTM vs IndoBERT)
    lstm_timing = load_json(RESULTS_DIR / "runs" / "L-LR2__seed42" / "timing.json")
    bert_timing = load_json(RESULTS_DIR / "runs" / "B-WD1__seed42" / "timing.json")

    points = [
        ("TF-IDF + LogReg", classical["tfidf_logreg"]["fit_sec"], classical["tfidf_logreg"]["test"]["macro_f1"], COLORS["muted"], "D"),
        ("LSTM O1 (2k)", o1_lstm["avg_train_sec"], o1_lstm["test_macro_f1_mean"], "#14B8A6", "o"),
        ("LSTM Full (L-LR2)", 53.82, final_report["lstm_best"]["macro_f1_mean"], COLORS["lstm"], "o"),
        ("IndoBERT O1 (2k)", o1_bert["avg_train_sec"], o1_bert["test_macro_f1_mean"], "#60A5FA", "s"),
        ("IndoBERT Full (B-WD1)", 650.11, final_report["indobert_best"]["macro_f1_mean"], COLORS["bert"], "s"),
    ]
    for name, t_sec, f1_val, col, marker in points:
        axes[1].scatter(t_sec, f1_val, color=col, marker=marker, s=110, label=name, zorder=3)
        if "IndoBERT O1" in name:
            xy_off, ha_align = (-12, -26), "right"
        elif "IndoBERT Full" in name:
            xy_off, ha_align = (-8, 10), "center"
        else:
            xy_off, ha_align = (0, 8), "center"
        axes[1].annotate(
            f"{name}\n({f1_val:.2f}%, {t_sec:.1f}s)",
            (t_sec, f1_val),
            textcoords="offset points",
            xytext=xy_off,
            ha=ha_align,
            fontsize=8,
        )
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.2, 2000)
    axes[1].set_ylim(84, 99)
    axes[1].set_xlabel("Average Training Time (seconds, log scale)")
    axes[1].set_ylabel("Test Macro F1 (%)")
    axes[1].set_title("B. Cost-Performance Trade-Off (Test Set)")

    plt.tight_layout()
    plt.savefig(fig_dir / "06_final_test_tradeoff_and_o1.png")
    plt.close()


def plot_07_cm_and_negation(fig_dir: Path, final_report: dict) -> None:
    """Plot 3-seed ensemble Confusion Matrices and Negation Subgroup Macro F1."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    cm_lstm = np.array(final_report["lstm_ensemble_3seed"]["confusion_matrix"])
    cm_bert = np.array(final_report["indobert_ensemble_3seed"]["confusion_matrix"])

    sns.heatmap(cm_lstm, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=axes[0], xticklabels=["Pred Neg", "Pred Pos"], yticklabels=["True Neg", "True Pos"])
    axes[0].set_title(f"A. LSTM (L-LR2 Ens.)\nTest Macro F1: {final_report['lstm_ensemble_3seed']['macro_f1']:.2f}%")

    sns.heatmap(cm_bert, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1], xticklabels=["Pred Neg", "Pred Pos"], yticklabels=["True Neg", "True Pos"])
    axes[1].set_title(f"B. IndoBERT (B-WD1 Ens.)\nTest Macro F1: {final_report['indobert_ensemble_3seed']['macro_f1']:.2f}%")

    # Panel C: Negation vs Non-Negation Subgroup Macro F1
    sub = final_report["subgroup_negation_analysis"]
    groups = [f"With Negation\n(n={sub['negation_count']})", f"Without Negation\n(n={sub['non_negation_count']})"]
    lstm_vals = [sub["lstm_ens_negation"]["macro_f1"], sub["lstm_ens_non_negation"]["macro_f1"]]
    bert_vals = [sub["bert_ens_negation"]["macro_f1"], sub["bert_ens_non_negation"]["macro_f1"]]

    x = np.arange(len(groups))
    w = 0.34
    b1 = axes[2].bar(x - w / 2, lstm_vals, width=w, color=COLORS["lstm"], label="LSTM (L-LR2)")
    b2 = axes[2].bar(x + w / 2, bert_vals, width=w, color=COLORS["bert"], label="IndoBERT (B-WD1)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(groups)
    axes[2].set_ylim(82, 100)
    axes[2].set_ylabel("Test Macro F1 (%)")
    axes[2].set_title("C. Negation Subgroup Performance")
    axes[2].legend(fontsize=8.5)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[2].annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h + 0.3), ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "07_confusion_matrices_and_negation.png")
    plt.close()


def plot_08_inference_latency(fig_dir: Path) -> None:
    """Plot GPU vs CPU Model-Only vs End-to-End inference latency and throughput."""
    df = pd.read_csv(RESULTS_DIR / "summary" / "inference_benchmark.csv")
    df["scenario"] = df.apply(lambda r: f"{r['device'].upper()} (bs={int(r['batch_size'])})", axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    order = ["CUDA (bs=64)", "CUDA (bs=1)", "CPU (bs=64)", "CPU (bs=1)"]
    x = np.arange(len(order))
    w = 0.20

    lstm_mo = [df[(df["model"].str.contains("LSTM")) & (df["scenario"] == s)]["model_only_ms_per_sample"].values[0] for s in order]
    lstm_e2e = [df[(df["model"].str.contains("LSTM")) & (df["scenario"] == s)]["e2e_ms_per_sample"].values[0] for s in order]
    bert_mo = [df[(df["model"].str.contains("IndoBERT")) & (df["scenario"] == s)]["model_only_ms_per_sample"].values[0] for s in order]
    bert_e2e = [df[(df["model"].str.contains("IndoBERT")) & (df["scenario"] == s)]["e2e_ms_per_sample"].values[0] for s in order]

    b1 = axes[0].bar(x - 1.5 * w, lstm_mo, width=w, color="#5EEAD4", label="LSTM Model-Only")
    b2 = axes[0].bar(x - 0.5 * w, lstm_e2e, width=w, color=COLORS["lstm"], label="LSTM End-to-End")
    b3 = axes[0].bar(x + 0.5 * w, bert_mo, width=w, color="#93C5FD", label="IndoBERT Model-Only")
    b4 = axes[0].bar(x + 1.5 * w, bert_e2e, width=w, color=COLORS["bert"], label="IndoBERT End-to-End")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(order)
    axes[0].set_ylabel("Latency (ms/sample, log scale)")
    axes[0].set_title("A. Model-Only vs End-to-End Latency (Lower is Faster)")
    axes[0].legend(fontsize=8)
    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7, rotation=35)

    lstm_tps_mo = [df[(df["model"].str.contains("LSTM")) & (df["scenario"] == s)]["model_only_samples_per_sec"].values[0] for s in order]
    lstm_tps_e2e = [df[(df["model"].str.contains("LSTM")) & (df["scenario"] == s)]["e2e_samples_per_sec"].values[0] for s in order]
    bert_tps_mo = [df[(df["model"].str.contains("IndoBERT")) & (df["scenario"] == s)]["model_only_samples_per_sec"].values[0] for s in order]
    bert_tps_e2e = [df[(df["model"].str.contains("IndoBERT")) & (df["scenario"] == s)]["e2e_samples_per_sec"].values[0] for s in order]

    b5 = axes[1].bar(x - 1.5 * w, lstm_tps_mo, width=w, color="#5EEAD4", label="LSTM Model-Only")
    b6 = axes[1].bar(x - 0.5 * w, lstm_tps_e2e, width=w, color=COLORS["lstm"], label="LSTM End-to-End")
    b7 = axes[1].bar(x + 0.5 * w, bert_tps_mo, width=w, color="#93C5FD", label="IndoBERT Model-Only")
    b8 = axes[1].bar(x + 1.5 * w, bert_tps_e2e, width=w, color=COLORS["bert"], label="IndoBERT End-to-End")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order)
    axes[1].set_ylabel("Throughput (samples/sec, log scale)")
    axes[1].set_title("B. Model-Only vs End-to-End Throughput (Higher is Faster)")
    axes[1].legend(fontsize=8)
    for bars in [b5, b6, b7, b8]:
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7, rotation=35)

    plt.tight_layout()
    plt.savefig(fig_dir / "08_inference_latency_gpu_cpu.png")
    plt.close()


def build_master_comparison_csv(final_report: dict, o1_report: dict, classical: dict) -> None:
    """Create a unified summary CSV comparing Baselines, Full L-best/B-best, and Low-Resource O1."""
    o1_lstm = next(r for r in o1_report["summary"] if "LSTM" in r["model"])
    o1_bert = next(r for r in o1_report["summary"] if "IndoBERT" in r["model"])
    inf_df = pd.read_csv(RESULTS_DIR / "summary" / "inference_benchmark.csv")

    def get_inf(m_sub, dev, bs):
        row = inf_df[(inf_df["model"].str.contains(m_sub)) & (inf_df["device"] == dev) & (inf_df["batch_size"] == bs)].iloc[0]
        return row["e2e_ms_per_sample"]

    rows = [
        {
            "model": "Majority Class Baseline",
            "train_samples": 7926,
            "test_macro_f1_mean": classical["majority_class"]["test"]["macro_f1"],
            "test_macro_f1_std": 0.0,
            "test_accuracy_mean": classical["majority_class"]["test"]["accuracy"],
            "test_accuracy_std": 0.0,
            "total_params": 0,
            "avg_train_sec": 0.0,
            "gpu_e2e_bs64_ms": None,
            "cpu_e2e_bs1_ms": None,
        },
        {
            "model": "TF-IDF (1-2 gram) + LogReg",
            "train_samples": 7926,
            "test_macro_f1_mean": classical["tfidf_logreg"]["test"]["macro_f1"],
            "test_macro_f1_std": 0.0,
            "test_accuracy_mean": classical["tfidf_logreg"]["test"]["accuracy"],
            "test_accuracy_std": 0.0,
            "total_params": classical["tfidf_logreg"]["vocab_features"],
            "avg_train_sec": classical["tfidf_logreg"]["fit_sec"],
            "gpu_e2e_bs64_ms": None,
            "cpu_e2e_bs1_ms": None,
        },
        {
            "model": "LSTM Best (L-LR2, Full)",
            "train_samples": 7926,
            "test_macro_f1_mean": final_report["lstm_best"]["macro_f1_mean"],
            "test_macro_f1_std": final_report["lstm_best"]["macro_f1_std"],
            "test_accuracy_mean": final_report["lstm_best"]["accuracy_mean"],
            "test_accuracy_std": final_report["lstm_best"]["accuracy_std"],
            "total_params": 830718,
            "avg_train_sec": 53.82,
            "gpu_e2e_bs64_ms": get_inf("LSTM", "cuda", 64),
            "cpu_e2e_bs1_ms": get_inf("LSTM", "cpu", 1),
        },
        {
            "model": "IndoBERT Best (B-WD1, Full)",
            "train_samples": 7926,
            "test_macro_f1_mean": final_report["indobert_best"]["macro_f1_mean"],
            "test_macro_f1_std": final_report["indobert_best"]["macro_f1_std"],
            "test_accuracy_mean": final_report["indobert_best"]["accuracy_mean"],
            "test_accuracy_std": final_report["indobert_best"]["accuracy_std"],
            "total_params": 124442882,
            "avg_train_sec": 650.11,
            "gpu_e2e_bs64_ms": get_inf("IndoBERT", "cuda", 64),
            "cpu_e2e_bs1_ms": get_inf("IndoBERT", "cpu", 1),
        },
        {
            "model": "LSTM Low-Resource (O1, 2k)",
            "train_samples": 2000,
            "test_macro_f1_mean": o1_lstm["test_macro_f1_mean"],
            "test_macro_f1_std": o1_lstm["test_macro_f1_std"],
            "test_accuracy_mean": o1_lstm["test_accuracy_mean"],
            "test_accuracy_std": o1_lstm["test_accuracy_std"],
            "total_params": None,
            "avg_train_sec": o1_lstm["avg_train_sec"],
            "gpu_e2e_bs64_ms": None,
            "cpu_e2e_bs1_ms": None,
        },
        {
            "model": "IndoBERT Low-Resource (O1, 2k)",
            "train_samples": 2000,
            "test_macro_f1_mean": o1_bert["test_macro_f1_mean"],
            "test_macro_f1_std": o1_bert["test_macro_f1_std"],
            "test_accuracy_mean": o1_bert["test_accuracy_mean"],
            "test_accuracy_std": o1_bert["test_accuracy_std"],
            "total_params": 124442882,
            "avg_train_sec": o1_bert["avg_train_sec"],
            "gpu_e2e_bs64_ms": None,
            "cpu_e2e_bs1_ms": None,
        },
    ]
    save_csv_rows(rows, list(rows[0].keys()), RESULTS_DIR / "summary" / "master_comparison.csv")


def main() -> None:
    """Generate all 8 figures and master comparison table."""
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    final_report = load_json(RESULTS_DIR / "final_test" / "final_test_report.json")
    o1_report = load_json(RESULTS_DIR / "final_test" / "low_resource" / "low_resource_report.json")
    classical = load_json(RESULTS_DIR / "final_test" / "classical_baselines.json")

    plot_01_dataset_and_truncation(fig_dir)
    plot_02_lstm_learning_curves(fig_dir)
    plot_03_lstm_comparison(fig_dir)
    plot_04_indobert_learning_curves(fig_dir)
    plot_05_indobert_variations_and_bs(fig_dir)
    plot_06_final_test_and_o1(fig_dir, final_report, o1_report, classical)
    plot_07_cm_and_negation(fig_dir, final_report)
    plot_08_inference_latency(fig_dir)
    build_master_comparison_csv(final_report, o1_report, classical)
    print(f"All 8 figures saved to: {fig_dir}")
    print("Master comparison table saved to: results/summary/master_comparison.csv")


if __name__ == "__main__":
    main()
