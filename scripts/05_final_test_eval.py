"""Stage P5: Final test evaluation, O1 low-resource, O3 CPU/GPU inference, and statistical tests."""

# Import standard libraries for CLI, CSV/JSON, math, statistics, and subprocess isolation
import argparse
import csv
import gc
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

TUGAS3_DIR = Path(__file__).resolve().parents[1]
if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data import load_sentiment_splits, stratified_subsample
from src.metrics import (
    compute_classification_metrics,
    mcnemar_disagreement_test,
    paired_bootstrap_macro_f1_diff,
)
from src.models_lstm import LSTMClassifier
from src.preprocess_indobert import DynamicPaddingCollator, IndoBERTSentimentDataset
from src.preprocess_lstm import LSTMSentimentDataset, build_vocab, tokenize_lstm
from src.timing import CudaTimer, get_nvml_gpu_snapshot, get_process_ram_mb
from src.trainer import evaluate_on_loader, train_and_validate_run
from src.utils import CONFIGS_DIR, RESULTS_DIR, load_json, save_csv_rows, save_json, set_seed, utc_now_iso

L_BEST_ID = "L-LR2"
B_BEST_ID = "B-WD1"
SEEDS = [42, 100, 2026]
NEGATION_WORDS = ("tidak", "bukan", "kurang", "belum", "jangan", "tak", "nggak", "gak", "ga")


def build_adamw_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Separate parameters so weight decay is excluded from biases and LayerNorm weights."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def load_indobert_from_cache(model_name: str, load_model: bool = True):
    """Load IndoBERT tokenizer and optional model from local HF cache."""
    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(model_name)

    if not load_model:
        return tok, None

    try:
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            id2label={0: "negative", 1: "positive"},
            label2id={"negative": 0, "positive": 1},
            local_files_only=True,
        )
    except OSError:
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            id2label={0: "negative", 1: "positive"},
            label2id={"negative": 0, "positive": 1},
        )
    return tok, mdl


def evaluate_classical_baselines(splits: dict[str, list[dict]], out_dir: Path) -> dict:
    """Evaluate Majority-Class and TF-IDF + Logistic Regression baselines on dev and test."""
    train_texts = [r["text"] for r in splits["train"]]
    train_y = [r["label"] for r in splits["train"]]
    dev_texts = [r["text"] for r in splits["dev"]]
    dev_y = [r["label"] for r in splits["dev"]]
    test_texts = [r["text"] for r in splits["test"]]
    test_y = [r["label"] for r in splits["test"]]

    # 1. Majority class predictor (always predict positive = 1)
    maj_dev = compute_classification_metrics(dev_y, [1] * len(dev_y))
    maj_test = compute_classification_metrics(test_y, [1] * len(test_y))

    # 2. TF-IDF + Logistic Regression (unigram + bigram)
    with CudaTimer(use_cuda=False) as tfidf_timer:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_train = vec.fit_transform(train_texts)
        X_dev = vec.transform(dev_texts)
        X_test = vec.transform(test_texts)
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train, train_y)

    tfidf_dev_pred = clf.predict(X_dev).tolist()
    tfidf_test_pred = clf.predict(X_test).tolist()
    tfidf_dev = compute_classification_metrics(dev_y, tfidf_dev_pred)
    tfidf_test = compute_classification_metrics(test_y, tfidf_test_pred)

    res = {
        "majority_class": {"dev": maj_dev, "test": maj_test},
        "tfidf_logreg": {
            "fit_sec": round(tfidf_timer.elapsed, 4),
            "vocab_features": len(vec.vocabulary_),
            "dev": tfidf_dev,
            "test": tfidf_test,
        },
    }
    save_json(res, out_dir / "classical_baselines.json")
    return res


def eval_saved_lstm_on_test(
    run_dir: Path,
    word_to_idx: dict[str, int],
    test_records: list[dict],
    device: torch.device,
) -> dict:
    """Load a saved LSTM checkpoint and evaluate once on test.csv."""
    cfg = load_json(run_dir / "config.json")
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model = LSTMClassifier(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_classes=2,
        dropout=cfg["dropout"],
        padding_idx=0,
        bidirectional=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_ds = LSTMSentimentDataset(test_records, word_to_idx, cfg["max_len"])
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    res = evaluate_on_loader(model, test_loader, "lstm", device, nn.CrossEntropyLoss(), use_amp=False)
    res["best_epoch"] = ckpt["epoch"]
    res["config"] = cfg
    del model, ckpt
    gc.collect()
    return res


def eval_saved_indobert_on_test(
    run_dir: Path,
    tokenizer,
    test_records: list[dict],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict:
    """Load a saved IndoBERT checkpoint and evaluate once on test.csv."""
    cfg = load_json(run_dir / "config.json")
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    _, model = load_indobert_from_cache(cfg["model_name"], load_model=True)
    model = model.to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_ds = IndoBERTSentimentDataset(test_records, tokenizer, cfg["max_len"])
    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id or 0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collator, num_workers=0)
    res = evaluate_on_loader(
        model, test_loader, "indobert", device, nn.CrossEntropyLoss(), use_amp=True, amp_dtype=amp_dtype
    )
    res["best_epoch"] = ckpt["epoch"]
    res["config"] = cfg
    del model, ckpt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_final_test_evaluation(splits: dict[str, list[dict]], out_dir: Path, smoke_test: bool = False) -> dict:
    """Evaluate locked L-best (L-LR2) and B-best (B-WD1) checkpoints once on test.csv."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    runs_dir = RESULTS_DIR / "runs"

    train_records = splits["train"]
    test_records = splits["test"][:64] if smoke_test else splits["test"]
    seeds = [42] if smoke_test else SEEDS

    # Rebuild train-only LSTM vocabulary deterministically (identical to P2)
    word_to_idx, _ = build_vocab(train_records, min_freq=2)
    tokenizer, _ = load_indobert_from_cache("indobenchmark/indobert-base-p1", load_model=False)

    lstm_runs, bert_runs = {}, {}
    for seed in seeds:
        print(f"[TEST-EVAL] Evaluating {L_BEST_ID} seed={seed}...")
        lstm_runs[seed] = eval_saved_lstm_on_test(
            runs_dir / f"{L_BEST_ID}__seed{seed}", word_to_idx, test_records, device
        )
        print(f"  -> {L_BEST_ID} s{seed} Test Macro F1: {lstm_runs[seed]['metrics']['macro_f1']:.4f}% | Acc: {lstm_runs[seed]['metrics']['accuracy']:.4f}%")

        print(f"[TEST-EVAL] Evaluating {B_BEST_ID} seed={seed}...")
        bert_runs[seed] = eval_saved_indobert_on_test(
            runs_dir / f"{B_BEST_ID}__seed{seed}", tokenizer, test_records, device, amp_dtype
        )
        print(f"  -> {B_BEST_ID} s{seed} Test Macro F1: {bert_runs[seed]['metrics']['macro_f1']:.4f}% | Acc: {bert_runs[seed]['metrics']['accuracy']:.4f}%")

    if smoke_test:
        print("[SMOKE-TEST] Model loading, tokenization, and test evaluation passed cleanly!")
        return {"smoke_test": "OK"}

    y_true = [r["label"] for r in test_records]

    # Compute 3-seed ensemble average probability predictions for unified McNemar & error analysis
    n_test = len(y_true)
    lstm_ens_p1 = [sum(lstm_runs[s]["prob_1"][i] for s in SEEDS) / len(SEEDS) for i in range(n_test)]
    bert_ens_p1 = [sum(bert_runs[s]["prob_1"][i] for s in SEEDS) / len(SEEDS) for i in range(n_test)]
    lstm_ens_pred = [1 if p >= 0.5 else 0 for p in lstm_ens_p1]
    bert_ens_pred = [1 if p >= 0.5 else 0 for p in bert_ens_p1]

    lstm_ens_metrics = compute_classification_metrics(y_true, lstm_ens_pred)
    bert_ens_metrics = compute_classification_metrics(y_true, bert_ens_pred)

    # Paired bootstrap & McNemar per seed and on 3-seed ensemble
    paired_stats = {"per_seed": {}, "ensemble_3seed": {}}
    for s in SEEDS:
        boot = paired_bootstrap_macro_f1_diff(y_true, lstm_runs[s]["y_pred"], bert_runs[s]["y_pred"], n_bootstrap=2000, seed=42)
        mcn = mcnemar_disagreement_test(y_true, lstm_runs[s]["y_pred"], bert_runs[s]["y_pred"])
        paired_stats["per_seed"][str(s)] = {"paired_bootstrap": boot, "mcnemar": mcn}

    paired_stats["ensemble_3seed"] = {
        "paired_bootstrap": paired_bootstrap_macro_f1_diff(y_true, lstm_ens_pred, bert_ens_pred, n_bootstrap=2000, seed=42),
        "mcnemar": mcnemar_disagreement_test(y_true, lstm_ens_pred, bert_ens_pred),
    }

    # Negation subgroup analysis & concrete disagreement examples
    neg_indices = [
        i for i, rec in enumerate(test_records)
        if any(tok in NEGATION_WORDS for tok in tokenize_lstm(rec["text"]))
    ]
    non_neg_indices = [i for i in range(n_test) if i not in set(neg_indices)]

    def subset_metrics(preds: list[int], indices: list[int]) -> dict:
        yt_sub = [y_true[i] for i in indices]
        yp_sub = [preds[i] for i in indices]
        return compute_classification_metrics(yt_sub, yp_sub)

    subgroup_analysis = {
        "negation_count": len(neg_indices),
        "non_negation_count": len(non_neg_indices),
        "lstm_ens_negation": subset_metrics(lstm_ens_pred, neg_indices),
        "bert_ens_negation": subset_metrics(bert_ens_pred, neg_indices),
        "lstm_ens_non_negation": subset_metrics(lstm_ens_pred, non_neg_indices),
        "bert_ens_non_negation": subset_metrics(bert_ens_pred, non_neg_indices),
    }

    # Collect disagreement examples (n10: IndoBERT right & LSTM wrong; n01: LSTM right & IndoBERT wrong)
    n10_examples, n01_examples, n00_examples = [], [], []
    pred_rows = []
    for i, rec in enumerate(test_records):
        yt = y_true[i]
        lp = lstm_ens_pred[i]
        bp = bert_ens_pred[i]
        has_neg = any(tok in NEGATION_WORDS for tok in tokenize_lstm(rec["text"]))
        pred_rows.append({
            "id": rec["id"],
            "y_true": yt,
            "has_negation": int(has_neg),
            "lstm_s42_pred": lstm_runs[42]["y_pred"][i],
            "lstm_s100_pred": lstm_runs[100]["y_pred"][i],
            "lstm_s2026_pred": lstm_runs[2026]["y_pred"][i],
            "lstm_ens_pred": lp,
            "lstm_ens_prob1": round(lstm_ens_p1[i], 6),
            "bert_s42_pred": bert_runs[42]["y_pred"][i],
            "bert_s100_pred": bert_runs[100]["y_pred"][i],
            "bert_s2026_pred": bert_runs[2026]["y_pred"][i],
            "bert_ens_pred": bp,
            "bert_ens_prob1": round(bert_ens_p1[i], 6),
            "text": rec["text"],
        })
        item = {
            "id": rec["id"],
            "y_true": yt,
            "lstm_pred": lp,
            "lstm_prob1": round(lstm_ens_p1[i], 4),
            "bert_pred": bp,
            "bert_prob1": round(bert_ens_p1[i], 4),
            "has_negation": has_neg,
            "text": rec["text"],
        }
        if bp == yt and lp != yt:
            n10_examples.append(item)
        elif lp == yt and bp != yt:
            n01_examples.append(item)
        elif lp != yt and bp != yt:
            n00_examples.append(item)

    save_csv_rows(pred_rows, list(pred_rows[0].keys()), out_dir / "test_predictions.csv")

    def agg_seed_metrics(runs_dict: dict) -> dict:
        f1s = [runs_dict[s]["metrics"]["macro_f1"] for s in SEEDS]
        accs = [runs_dict[s]["metrics"]["accuracy"] for s in SEEDS]
        wf1s = [runs_dict[s]["metrics"]["weighted_f1"] for s in SEEDS]
        return {
            "per_seed": {str(s): runs_dict[s]["metrics"] for s in SEEDS},
            "macro_f1_mean": round(statistics.mean(f1s), 4),
            "macro_f1_std": round(statistics.stdev(f1s), 4),
            "accuracy_mean": round(statistics.mean(accs), 4),
            "accuracy_std": round(statistics.stdev(accs), 4),
            "weighted_f1_mean": round(statistics.mean(wf1s), 4),
            "weighted_f1_std": round(statistics.stdev(wf1s), 4),
        }

    final_report = {
        "timestamp_utc": utc_now_iso(),
        "l_best_id": L_BEST_ID,
        "b_best_id": B_BEST_ID,
        "methodological_note": "B-WD1, B-LR1, and B-WD2 are statistically tied on dev.csv; B-WD1 selected strictly by highest 3-seed validation Macro F1 mean.",
        "test_samples": n_test,
        "lstm_best": agg_seed_metrics(lstm_runs),
        "indobert_best": agg_seed_metrics(bert_runs),
        "lstm_ensemble_3seed": lstm_ens_metrics,
        "indobert_ensemble_3seed": bert_ens_metrics,
        "paired_statistical_tests": paired_stats,
        "subgroup_negation_analysis": subgroup_analysis,
        "error_examples": {
            "n10_bert_right_lstm_wrong_total": len(n10_examples),
            "n01_lstm_right_bert_wrong_total": len(n01_examples),
            "n00_both_wrong_total": len(n00_examples),
            "sample_n10_negation": [e for e in n10_examples if e["has_negation"]][:10],
            "sample_n10_general": n10_examples[:10],
            "sample_n01_general": n01_examples[:10],
            "sample_n00_general": n00_examples[:10],
        },
    }
    save_json(final_report, out_dir / "final_test_report.json")
    return final_report


def run_o1_low_resource_lstm(splits: dict[str, list[dict]], out_dir: Path) -> list[dict]:
    """Train L-best (L-LR2) on 2,000 stratified train samples (train-only vocab) across 3 seeds."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_all = load_json(CONFIGS_DIR / "experiments.json")
    base_cfg = cfg_all["lstm_baseline"]
    lr2_override = next(e["overrides"] for e in cfg_all["lstm_experiments"] if e["exp_id"] == L_BEST_ID)
    cfg = {**base_cfg, **lr2_override, "exp_id": "O1-LSTM", "tier": "low_resource"}

    sub_train = stratified_subsample(splits["train"], 2000, seed=42)
    dev_records = splits["dev"]
    test_records = splits["test"]

    # Build vocabulary strictly from the 2,000 selected training samples
    with CudaTimer(use_cuda=False) as vocab_t:
        word_to_idx, vocab_stats = build_vocab(sub_train, min_freq=cfg["min_freq"])
    vocab_size = vocab_stats["vocab_size_min_freq"]

    train_ds = LSTMSentimentDataset(sub_train, word_to_idx, cfg["max_len"])
    dev_ds = LSTMSentimentDataset(dev_records, word_to_idx, cfg["max_len"])
    test_ds = LSTMSentimentDataset(test_records, word_to_idx, cfg["max_len"])
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    results = []
    for seed in SEEDS:
        run_dir = out_dir / f"O1_LSTM__seed{seed}"
        if (run_dir / "test_metrics.json").exists():
            results.append(load_json(run_dir / "test_metrics.json"))
            continue

        set_seed(seed)
        dl_gen = torch.Generator()
        dl_gen.manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=dl_gen, num_workers=0)
        val_loader = DataLoader(dev_ds, batch_size=64, shuffle=False, num_workers=0)

        model = LSTMClassifier(
            vocab_size=vocab_size,
            embed_dim=cfg["embed_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_classes=2,
            dropout=cfg["dropout"],
            padding_idx=0,
            bidirectional=False,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])

        run_cfg = {**cfg, "seed": seed, "vocab_size": vocab_size, "train_samples": 2000}
        res = train_and_validate_run(
            model=model,
            model_type="lstm",
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            epochs=cfg["epochs"],
            device=device,
            run_dir=run_dir,
            config_dict=run_cfg,
            preprocessing_timing={"vocab_build_sec": round(vocab_t.elapsed, 4)},
            grad_accum=1,
            max_grad_norm=cfg["max_grad_norm"],
            use_amp=False,
            val_records=dev_records,
        )

        # Evaluate best dev checkpoint once on test.csv
        ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_eval = evaluate_on_loader(model, test_loader, "lstm", device, nn.CrossEntropyLoss(), use_amp=False)
        out_rec = {
            "exp_id": "O1-LSTM",
            "seed": seed,
            "train_samples": 2000,
            "vocab_size": vocab_size,
            "best_epoch": res["val_summary"]["best_epoch"],
            "val_macro_f1": res["val_summary"]["val_metrics"]["macro_f1"],
            "test_metrics": test_eval["metrics"],
            "pure_train_sec": res["timing"]["total_pure_train_sec"],
        }
        save_json(out_rec, run_dir / "test_metrics.json")
        results.append(out_rec)
        print(f"[O1-LSTM] seed={seed} | vocab={vocab_size} | Val F1={out_rec['val_macro_f1']:.2f}% | Test F1={out_rec['test_metrics']['macro_f1']:.2f}%")

        del model, optimizer, ckpt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def run_o1_indobert_worker(seed: int) -> None:
    """Train B-best (B-WD1) on 2,000 stratified train samples in an isolated subprocess."""
    out_dir = RESULTS_DIR / "final_test" / "low_resource"
    run_dir = out_dir / f"O1_IndoBERT__seed{seed}"
    if (run_dir / "test_metrics.json").exists():
        print(f"[SKIP] O1-IndoBERT seed={seed} already exists.")
        return

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    cfg_all = load_json(CONFIGS_DIR / "experiments.json")
    base_cfg = cfg_all["indobert_baseline"]
    wd1_override = next(e["overrides"] for e in cfg_all["indobert_experiments"] if e["exp_id"] == B_BEST_ID)
    cfg = {**base_cfg, **wd1_override, "exp_id": "O1-IndoBERT", "tier": "low_resource"}

    splits = load_sentiment_splits()
    sub_train = stratified_subsample(splits["train"], 2000, seed=42)
    dev_records = splits["dev"]
    test_records = splits["test"]

    tokenizer, _ = load_indobert_from_cache(cfg["model_name"], load_model=False)
    train_ds = IndoBERTSentimentDataset(sub_train, tokenizer, cfg["max_len"])
    dev_ds = IndoBERTSentimentDataset(dev_records, tokenizer, cfg["max_len"])
    test_ds = IndoBERTSentimentDataset(test_records, tokenizer, cfg["max_len"])
    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id or 0)

    set_seed(seed)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["physical_batch_size"], shuffle=True, generator=dl_gen, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(dev_ds, batch_size=32, shuffle=False, collate_fn=collator, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collator, num_workers=0)

    _, model = load_indobert_from_cache(cfg["model_name"], load_model=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(build_adamw_param_groups(model, cfg["weight_decay"]), lr=cfg["learning_rate"])
    steps_per_epoch = math.ceil(len(train_loader) / cfg["grad_accum"])
    total_steps = max(1, steps_per_epoch * cfg["epochs"])
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(cfg["warmup_ratio"] * total_steps)), total_steps)

    res = train_and_validate_run(
        model=model,
        model_type="indobert",
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=cfg["epochs"],
        device=device,
        run_dir=run_dir,
        config_dict={**cfg, "seed": seed, "train_samples": 2000},
        preprocessing_timing={"train_samples": 2000},
        grad_accum=cfg["grad_accum"],
        max_grad_norm=cfg["max_grad_norm"],
        use_amp=True,
        amp_dtype=amp_dtype,
        val_records=dev_records,
    )

    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_eval = evaluate_on_loader(model, test_loader, "indobert", device, nn.CrossEntropyLoss(), use_amp=True, amp_dtype=amp_dtype)
    out_rec = {
        "exp_id": "O1-IndoBERT",
        "seed": seed,
        "train_samples": 2000,
        "best_epoch": res["val_summary"]["best_epoch"],
        "val_macro_f1": res["val_summary"]["val_metrics"]["macro_f1"],
        "test_metrics": test_eval["metrics"],
        "pure_train_sec": res["timing"]["total_pure_train_sec"],
    }
    save_json(out_rec, run_dir / "test_metrics.json")
    print(f"[O1-IndoBERT] seed={seed} | Val F1={out_rec['val_macro_f1']:.2f}% | Test F1={out_rec['test_metrics']['macro_f1']:.2f}%")


def _prepare_lstm_batch(chunk: list[str], word_to_idx: dict[str, int], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize and pad a text chunk into identical CPU tensors for LSTM Model-Only and E2E."""
    idx_rows, len_rows = [], []
    for txt in chunk:
        toks = tokenize_lstm(txt)[:max_len]
        actual_l = max(1, len(toks))
        ids = [word_to_idx.get(tk, 1) for tk in toks]
        if len(ids) < max_len:
            ids += [0] * (max_len - len(ids))
        idx_rows.append(ids)
        len_rows.append(actual_l)
    return torch.tensor(idx_rows, dtype=torch.long), torch.tensor(len_rows, dtype=torch.long)


def _prepare_indobert_batch(chunk: list[str], tokenizer, max_len: int) -> dict[str, torch.Tensor]:
    """Tokenize and dynamically pad a text chunk into CPU tensors for IndoBERT Model-Only and E2E."""
    return tokenizer(
        chunk,
        truncation=True,
        max_length=max_len,
        padding=True,
        return_tensors="pt",
    )


def run_o3_inference_benchmark(splits: dict[str, list[dict]], out_dir: Path) -> list[dict]:
    """Benchmark model-only, tokenization, and end-to-end inference on GPU and CPU."""
    runs_dir = RESULTS_DIR / "runs"
    test_records = splits["test"]
    test_texts_full = [r["text"] for r in test_records]
    test_texts_bs1 = test_texts_full[:200]

    word_to_idx, _ = build_vocab(splits["train"], min_freq=2)
    tokenizer, _ = load_indobert_from_cache("indobenchmark/indobert-base-p1", load_model=False)

    l_cfg = load_json(runs_dir / f"{L_BEST_ID}__seed42" / "config.json")
    b_cfg = load_json(runs_dir / f"{B_BEST_ID}__seed42" / "config.json")

    cpu_threads = torch.get_num_threads()
    rows = []
    detailed_records = []

    for model_key, run_name in [("LSTM (L-LR2)", f"{L_BEST_ID}__seed42"), ("IndoBERT (B-WD1)", f"{B_BEST_ID}__seed42")]:
        ckpt = torch.load(runs_dir / run_name / "best_model.pt", map_location="cpu", weights_only=False)
        is_lstm = ("LSTM" in model_key)

        for dev_name in ["cuda", "cpu"]:
            if dev_name == "cuda" and not torch.cuda.is_available():
                continue
            device = torch.device(dev_name)
            use_cuda = (dev_name == "cuda")
            use_amp = use_cuda and (not is_lstm)
            amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16

            if is_lstm:
                model = LSTMClassifier(
                    vocab_size=l_cfg["vocab_size"],
                    embed_dim=l_cfg["embed_dim"],
                    hidden_dim=l_cfg["hidden_dim"],
                    num_classes=2,
                    dropout=l_cfg["dropout"],
                ).to(device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
            else:
                _, model = load_indobert_from_cache(b_cfg["model_name"], load_model=True)
                model.load_state_dict(ckpt["model_state_dict"])
                model = model.to(device)
                model.eval()

            for bs, texts_subset in [(64, test_texts_full), (1, test_texts_bs1)]:
                n_samp = len(texts_subset)
                chunks = [texts_subset[start:start + bs] for start in range(0, n_samp, bs)]

                # Pre-build CPU tensor batches using the exact same helper as End-to-End
                if is_lstm:
                    pre_batches = [_prepare_lstm_batch(c, word_to_idx, l_cfg["max_len"]) for c in chunks]
                else:
                    pre_batches = [_prepare_indobert_batch(c, tokenizer, b_cfg["max_len"]) for c in chunks]

                # Full pipeline warmup: >=30 samples for bs=1, >=4 batches for bs=64
                warmup_batches = 30 if bs == 1 else 4
                with torch.no_grad():
                    for c in chunks[:warmup_batches]:
                        if is_lstm:
                            x_w, l_w = _prepare_lstm_batch(c, word_to_idx, l_cfg["max_len"])
                            _ = model(x_w.to(device), l_w.to(device))
                        else:
                            enc_w = _prepare_indobert_batch(c, tokenizer, b_cfg["max_len"])
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                                _ = model(
                                    input_ids=enc_w["input_ids"].to(device),
                                    attention_mask=enc_w["attention_mask"].to(device),
                                )
                    if use_cuda:
                        torch.cuda.synchronize()

                reps = 3 if (dev_name == "cpu" and (not is_lstm) and bs == 64) else 5
                model_only_times, prep_only_times, e2e_times = [], [], []

                # Alternate Model-Only, Prep-Only, and E2E across repetitions to avoid ordering/thermal bias
                for _ in range(reps):
                    # A. Model-Only (pre-built CPU tensors -> device transfer + model forward)
                    with CudaTimer(use_cuda=use_cuda) as t_mo:
                        with torch.no_grad():
                            for b_item in pre_batches:
                                if is_lstm:
                                    _ = model(b_item[0].to(device), b_item[1].to(device))
                                else:
                                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                                        _ = model(
                                            input_ids=b_item["input_ids"].to(device),
                                            attention_mask=b_item["attention_mask"].to(device),
                                        )
                    model_only_times.append(t_mo.elapsed)

                    # B. Preprocessing/Tokenization-Only (raw string chunks -> CPU tensors)
                    with CudaTimer(use_cuda=False) as t_prep:
                        for c in chunks:
                            if is_lstm:
                                _ = _prepare_lstm_batch(c, word_to_idx, l_cfg["max_len"])
                            else:
                                _ = _prepare_indobert_batch(c, tokenizer, b_cfg["max_len"])
                    prep_only_times.append(t_prep.elapsed)

                    # C. End-to-End (wall-clock over full raw string -> tokenize -> transfer -> forward)
                    with CudaTimer(use_cuda=use_cuda) as t_e2e:
                        with torch.no_grad():
                            for c in chunks:
                                if is_lstm:
                                    x_b, l_b = _prepare_lstm_batch(c, word_to_idx, l_cfg["max_len"])
                                    _ = model(x_b.to(device), l_b.to(device))
                                else:
                                    enc_b = _prepare_indobert_batch(c, tokenizer, b_cfg["max_len"])
                                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                                        _ = model(
                                            input_ids=enc_b["input_ids"].to(device),
                                            attention_mask=enc_b["attention_mask"].to(device),
                                        )
                    e2e_times.append(t_e2e.elapsed)

                med_mo = statistics.median(model_only_times)
                med_prep = statistics.median(prep_only_times)
                med_e2e = statistics.median(e2e_times)

                row = {
                    "model": model_key,
                    "device": dev_name,
                    "batch_size": bs,
                    "n_samples": n_samp,
                    "warmup_batches": warmup_batches,
                    "repetitions": reps,
                    "cpu_threads": cpu_threads if dev_name == "cpu" else None,
                    "prep_only_sec": round(med_prep, 4),
                    "prep_only_ms_per_sample": round((med_prep / n_samp) * 1000.0, 4),
                    "model_only_sec": round(med_mo, 4),
                    "model_only_ms_per_sample": round((med_mo / n_samp) * 1000.0, 4),
                    "model_only_samples_per_sec": round(n_samp / med_mo, 2),
                    "e2e_sec": round(med_e2e, 4),
                    "e2e_ms_per_sample": round((med_e2e / n_samp) * 1000.0, 4),
                    "e2e_samples_per_sec": round(n_samp / med_e2e, 2),
                }
                rows.append(row)
                detailed_records.append({
                    **row,
                    "raw_prep_times_sec": [round(v, 5) for v in prep_only_times],
                    "raw_model_only_times_sec": [round(v, 5) for v in model_only_times],
                    "raw_e2e_times_sec": [round(v, 5) for v in e2e_times],
                })
                print(
                    f"[O3-INF] {model_key:16s} | {dev_name:4s} | bs={bs:2d} | "
                    f"Prep: {row['prep_only_ms_per_sample']:.4f} ms | "
                    f"ModelOnly: {row['model_only_ms_per_sample']:.4f} ms ({row['model_only_samples_per_sec']:.1f} samp/s) | "
                    f"E2E: {row['e2e_ms_per_sample']:.4f} ms ({row['e2e_samples_per_sec']:.1f} samp/s)"
                )

            del model
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

    save_csv_rows(rows, list(rows[0].keys()), RESULTS_DIR / "summary" / "inference_benchmark.csv")
    save_json({
        "timestamp_utc": utc_now_iso(),
        "benchmark": rows,
        "detailed_repetitions": detailed_records,
    }, out_dir / "inference_benchmark.json")
    return rows


def main() -> None:
    """Run Stage P5 smoke test, --only-o3 benchmark, or full final evaluation."""
    parser = argparse.ArgumentParser(description="Stage P5 final test evaluation and benchmarks.")
    parser.add_argument("--smoke-test", action="store_true", help="Verify checkpoint loading and 64-sample eval.")
    parser.add_argument("--only-o3", action="store_true", help="Re-run only O3 CPU/GPU inference benchmark without touching final_test/O1.")
    parser.add_argument("--o1-bert-worker", type=int, default=None, help="Internal worker for O1 IndoBERT seed.")
    args = parser.parse_args()

    if args.o1_bert_worker is not None:
        run_o1_indobert_worker(args.o1_bert_worker)
        return

    splits = load_sentiment_splits()
    out_dir = RESULTS_DIR / "final_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        run_final_test_evaluation(splits, out_dir, smoke_test=True)
        return

    if args.only_o3:
        print("=== Running ONLY O3 CPU vs GPU Inference Benchmark ===")
        run_o3_inference_benchmark(splits, out_dir)
        return

    print("=== 1. Classical Baselines (Majority & TF-IDF + LogReg) ===")
    evaluate_classical_baselines(splits, out_dir)

    print("\n=== 2. Final One-Time Test Evaluation (L-best & B-best, 3 seeds) ===")
    run_final_test_evaluation(splits, out_dir, smoke_test=False)

    print("\n=== 3. O1 Low-Resource Experiment (2,000 Stratified Train Samples, 3 seeds) ===")
    o1_dir = out_dir / "low_resource"
    o1_dir.mkdir(parents=True, exist_ok=True)
    o1_lstm = run_o1_low_resource_lstm(splits, o1_dir)
    for seed in SEEDS:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--o1-bert-worker", str(seed)], check=True)
    o1_bert = [load_json(o1_dir / f"O1_IndoBERT__seed{s}" / "test_metrics.json") for s in SEEDS]

    o1_summary = []
    for label, recs in [("O1-LSTM (L-LR2)", o1_lstm), ("O1-IndoBERT (B-WD1)", o1_bert)]:
        val_f1s = [r["val_macro_f1"] for r in recs]
        test_f1s = [r["test_metrics"]["macro_f1"] for r in recs]
        test_accs = [r["test_metrics"]["accuracy"] for r in recs]
        train_secs = [r["pure_train_sec"] for r in recs]
        o1_summary.append({
            "model": label,
            "train_samples": 2000,
            "n_seeds": len(recs),
            "val_macro_f1_mean": round(statistics.mean(val_f1s), 4),
            "val_macro_f1_std": round(statistics.stdev(val_f1s), 4),
            "test_macro_f1_mean": round(statistics.mean(test_f1s), 4),
            "test_macro_f1_std": round(statistics.stdev(test_f1s), 4),
            "test_accuracy_mean": round(statistics.mean(test_accs), 4),
            "test_accuracy_std": round(statistics.stdev(test_accs), 4),
            "avg_train_sec": round(statistics.mean(train_secs), 2),
        })
    save_csv_rows(o1_summary, list(o1_summary[0].keys()), RESULTS_DIR / "summary" / "low_resource_summary.csv")
    save_json({"summary": o1_summary, "lstm_runs": o1_lstm, "indobert_runs": o1_bert}, o1_dir / "low_resource_report.json")

    print("\n=== 4. O3 CPU vs GPU Inference Benchmark (Batch 64 & Batch 1) ===")
    run_o3_inference_benchmark(splits, out_dir)
    print("\nStage P5 evaluation and benchmarks completed successfully!")


if __name__ == "__main__":
    main()
