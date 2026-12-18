"""Stage P3/P4: Run IndoBERT fine-tuning & physical-batch micro-benchmark via isolated subprocesses."""

# Import standard libraries for CLI parsing, disk/time checks, statistics, and subprocess isolation
import argparse
import gc
import math
import shutil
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
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data import load_sentiment_splits
from src.preprocess_indobert import (
    DynamicPaddingCollator,
    IndoBERTSentimentDataset,
    compute_indobert_truncation_stats,
)
from src.timing import CudaTimer, get_nvml_gpu_snapshot, get_process_ram_mb
from src.trainer import train_and_validate_run
from src.utils import (
    CONFIGS_DIR,
    RESULTS_DIR,
    load_json,
    save_csv_rows,
    save_json,
    set_seed,
    utc_now_iso,
)

# Threshold for +2 seed confirmation (exact Val Macro F1 of B0__seed42)
B0_SEED42_MACRO_F1 = 95.8826


def build_adamw_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Separate parameters so weight decay is excluded from biases and LayerNorm weights."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    decay_params = []
    no_decay_params = []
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


def load_indobert_tokenizer_and_model(model_name: str, load_model: bool = True):
    """Load IndoBERT tokenizer (and optionally classification model) preferring local cache."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    if not load_model:
        return tokenizer, None

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            id2label={0: "negative", 1: "positive"},
            label2id={"negative": 0, "positive": 1},
            local_files_only=True,
        )
    except OSError:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            id2label={0: "negative", 1: "positive"},
            label2id={"negative": 0, "positive": 1},
        )
    return tokenizer, model


def run_single_indobert_worker(exp_id: str, seed: int, smoke_test: bool = False) -> None:
    """Execute a single IndoBERT experiment + seed inside its own clean Python process."""
    cfg_all = load_json(CONFIGS_DIR / "experiments.json")
    base_cfg = cfg_all["indobert_baseline"]
    exp_map = {e["exp_id"]: e for e in cfg_all["indobert_experiments"]}
    if exp_id not in exp_map:
        raise ValueError(f"Unknown IndoBERT exp_id: {exp_id}")

    exp = exp_map[exp_id]
    merged_cfg = {**base_cfg, **exp["overrides"], "exp_id": exp_id, "tier": exp["tier"]}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for IndoBERT fine-tuning.")

    device = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    nvml_start = get_nvml_gpu_snapshot(0)

    # Load ONLY train and dev splits; test split is strictly isolated from tuning
    splits = load_sentiment_splits()
    train_records = splits["train"][:64] if smoke_test else splits["train"]
    dev_records = splits["dev"][:64] if smoke_test else splits["dev"]
    epochs = 1 if smoke_test else merged_cfg["epochs"]

    model_name = merged_cfg["model_name"]
    max_len = merged_cfg["max_len"]

    # Measure WordPiece tokenization + truncation statistics
    tokenizer, _ = load_indobert_tokenizer_and_model(model_name, load_model=False)
    with CudaTimer(use_cuda=False) as train_tok_timer:
        train_ds = IndoBERTSentimentDataset(train_records, tokenizer, max_len)
    with CudaTimer(use_cuda=False) as dev_tok_timer:
        dev_ds = IndoBERTSentimentDataset(dev_records, tokenizer, max_len)

    train_trunc = compute_indobert_truncation_stats(train_records, tokenizer, max_len)
    dev_trunc = compute_indobert_truncation_stats(dev_records, tokenizer, max_len)

    prep_timing = {
        "train_tokenize_sec": round(train_tok_timer.elapsed, 4),
        "val_tokenize_sec": round(dev_tok_timer.elapsed, 4),
        "total_prep_sec": round(train_tok_timer.elapsed + dev_tok_timer.elapsed, 4),
    }

    # Set random seed BEFORE model initialization so classification head weights are seeded
    set_seed(seed)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)

    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id or 0)
    train_loader = DataLoader(
        train_ds,
        batch_size=merged_cfg["physical_batch_size"],
        shuffle=True,
        generator=dl_gen,
        collate_fn=collator,
        num_workers=0,
    )
    # Use batch_size=32 during validation to avoid VRAM spikes while optimizer states reside on GPU
    val_loader = DataLoader(
        dev_ds,
        batch_size=32,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    run_dir = (
        RESULTS_DIR / "_smoke_indobert"
        if smoke_test
        else RESULTS_DIR / "runs" / f"{exp_id}__seed{seed}"
    )

    try:
        _, model = load_indobert_tokenizer_and_model(model_name, load_model=True)
        model = model.to(device)

        param_groups = build_adamw_param_groups(model, weight_decay=merged_cfg["weight_decay"])
        optimizer = torch.optim.AdamW(param_groups, lr=merged_cfg["learning_rate"])

        grad_accum = merged_cfg["grad_accum"]
        steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
        total_optimizer_steps = max(1, steps_per_epoch * epochs)
        num_warmup_steps = max(1, int(merged_cfg["warmup_ratio"] * total_optimizer_steps))
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_optimizer_steps,
        )

        run_cfg = {
            **merged_cfg,
            "seed": seed,
            "epochs": epochs,
            "effective_batch_size": merged_cfg["physical_batch_size"] * grad_accum,
            "steps_per_epoch": steps_per_epoch,
            "total_optimizer_steps": total_optimizer_steps,
            "num_warmup_steps": num_warmup_steps,
            "amp_dtype": str(amp_dtype),
            "train_truncation_pct": train_trunc["truncation_rate_pct"],
            "val_truncation_pct": dev_trunc["truncation_rate_pct"],
            "device": str(device),
            "smoke_test": smoke_test,
        }

        print(
            f"[RUN] {exp_id} ({exp['description']}) | seed={seed} | "
            f"phys_bs={merged_cfg['physical_batch_size']} x accum={grad_accum} | "
            f"lr={merged_cfg['learning_rate']} | max_len={max_len} | dtype={amp_dtype} | "
            f"Start Temp={nvml_start.get('gpu_temp_c')}C, FreeVRAM={nvml_start.get('nvml_vram_free_mb')} MB"
        )

        result = train_and_validate_run(
            model=model,
            model_type="indobert",
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            epochs=epochs,
            device=device,
            run_dir=run_dir,
            config_dict=run_cfg,
            preprocessing_timing=prep_timing,
            grad_accum=grad_accum,
            max_grad_norm=merged_cfg["max_grad_norm"],
            use_amp=True,
            amp_dtype=amp_dtype,
            val_records=dev_records,
        )

        # Attach start NVML snapshot to timing.json for thermal & VRAM delta tracking
        timing_path = run_dir / "timing.json"
        tm = load_json(timing_path)
        tm["nvml_snapshot_start"] = nvml_start
        save_json(tm, timing_path)

        vm = result["val_summary"]["val_metrics"]
        print(
            f"  -> Done | Best Epoch: {result['val_summary']['best_epoch']} | "
            f"Val Macro F1: {vm['macro_f1']:.2f}% | Val Acc: {vm['accuracy']:.2f}% | "
            f"Pure Train: {tm['total_pure_train_sec']:.2f}s | "
            f"Peak Alloc: {tm['peak_torch_allocated_mb']:.1f} MB | "
            f"Peak Reserved: {tm['peak_torch_reserved_mb']:.1f} MB | "
            f"NVML Used: {tm['nvml_snapshot_end'].get('nvml_vram_used_mb')} MB | "
            f"End Temp: {tm['nvml_snapshot_end'].get('gpu_temp_c')}C"
        )
    except torch.cuda.OutOfMemoryError as oom_err:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json({
            "timestamp_utc": utc_now_iso(),
            "exp_id": exp_id,
            "seed": seed,
            "status": "CUDA_OOM",
            "error": str(oom_err),
            "nvml_at_fail": get_nvml_gpu_snapshot(0),
        }, run_dir / "oom_error.json")
        torch.cuda.empty_cache()
        raise
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_bs_benchmark_worker(phys_bs: int, grad_accum: int, n_samples: int = 800) -> None:
    """Benchmark physical batch size (4, 8, 16) at fixed effective_batch=16 on real train samples."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for batch size micro-benchmark.")

    cfg_all = load_json(CONFIGS_DIR / "experiments.json")
    base_cfg = cfg_all["indobert_baseline"]
    model_name = base_cfg["model_name"]
    max_len = base_cfg["max_len"]

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.cuda.reset_peak_memory_stats(device)
    nvml_start = get_nvml_gpu_snapshot(0)

    splits = load_sentiment_splits()
    # Deterministic subset of 800 real training samples (= 50 optimizer steps at effective_batch=16)
    set_seed(42)
    train_subset = splits["train"][:n_samples]

    tokenizer, model = load_indobert_tokenizer_and_model(model_name, load_model=True)
    train_ds = IndoBERTSentimentDataset(train_subset, tokenizer, max_len)
    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id or 0)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(42)
    train_loader = DataLoader(
        train_ds,
        batch_size=phys_bs,
        shuffle=True,
        generator=dl_gen,
        collate_fn=collator,
        num_workers=0,
    )

    out_path = RESULTS_DIR / "summary" / f"bs_bench_phys{phys_bs}.json"
    record = {
        "timestamp_utc": utc_now_iso(),
        "physical_batch_size": phys_bs,
        "grad_accum": grad_accum,
        "effective_batch_size": phys_bs * grad_accum,
        "n_samples": n_samples,
        "optimizer_steps": n_samples // (phys_bs * grad_accum),
        "max_len": max_len,
        "amp_dtype": str(amp_dtype),
        "nvml_start": nvml_start,
        "status": "unknown",
    }

    try:
        model = model.to(device)
        optimizer = torch.optim.AdamW(
            build_adamw_param_groups(model, weight_decay=base_cfg["weight_decay"]),
            lr=base_cfg["learning_rate"],
        )
        criterion = nn.CrossEntropyLoss()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Warmup 1 optimizer step (excluded from measured throughput)
        warmup_batches = []
        for idx, batch in enumerate(train_loader, start=1):
            warmup_batches.append(batch)
            if idx == grad_accum:
                break
        for batch in warmup_batches:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                loss = criterion(out.logits.float(), batch["labels"].to(device)) / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), base_cfg["max_grad_norm"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)

        # Measure full 50-step pass on 800 real samples
        with CudaTimer(use_cuda=True) as bench_timer:
            for step_idx, batch in enumerate(train_loader, start=1):
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    )
                    loss = criterion(out.logits.float(), batch["labels"].to(device)) / grad_accum
                loss.backward()
                if (step_idx % grad_accum == 0) or (step_idx == len(train_loader)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), base_cfg["max_grad_norm"])
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        opt_steps = max(1, n_samples // (phys_bs * grad_accum))
        record.update({
            "status": "OK",
            "total_elapsed_sec": round(bench_timer.elapsed, 4),
            "sec_per_optimizer_step": round(bench_timer.elapsed / opt_steps, 4),
            "samples_per_sec": round(n_samples / bench_timer.elapsed, 2),
            "peak_torch_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "peak_torch_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
            "nvml_end": get_nvml_gpu_snapshot(0),
            "process_ram_mb": get_process_ram_mb(),
        })
        print(
            f"[BS-BENCH] phys_bs={phys_bs} x accum={grad_accum} -> OK | "
            f"Total: {record['total_elapsed_sec']}s | {record['samples_per_sec']} samp/s | "
            f"Peak Alloc: {record['peak_torch_allocated_mb']} MB | "
            f"Peak Resv: {record['peak_torch_reserved_mb']} MB | "
            f"NVML: {record['nvml_end'].get('nvml_vram_used_mb')} MB"
        )
    except torch.cuda.OutOfMemoryError as oom_err:
        record.update({
            "status": "CUDA_OOM",
            "error": str(oom_err),
            "nvml_at_fail": get_nvml_gpu_snapshot(0),
        })
        print(f"[BS-BENCH] phys_bs={phys_bs} -> CUDA_OOM safely caught!")
    finally:
        save_json(record, out_path)
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_indobert_summary(runs_dir: Path, experiments_cfg: list[dict], default_seeds: list[int]) -> list[dict]:
    """Aggregate validation metrics across completed seeds for IndoBERT experiments."""
    summary_rows = []
    for exp in experiments_cfg:
        exp_id = exp["exp_id"]
        val_f1s, val_accs, train_secs, best_epochs, conv_epochs, gaps = [], [], [], [], [], []
        params_total = None
        trunc_train_pct = None
        peak_alloc_mbs, peak_res_mbs = [], []

        for seed in default_seeds:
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
            peak_alloc_mbs.append(tm["peak_torch_allocated_mb"])
            peak_res_mbs.append(tm["peak_torch_reserved_mb"])
            params_total = vm["model_complexity"]["total_params"]
            trunc_train_pct = cf.get("train_truncation_pct")

        if not val_f1s:
            continue

        summary_rows.append({
            "exp_id": exp_id,
            "tier": exp["tier"],
            "description": exp["description"],
            "n_seeds": len(val_f1s),
            "val_macro_f1_mean": round(statistics.mean(val_f1s), 4),
            "val_macro_f1_std": round(statistics.stdev(val_f1s), 4) if len(val_f1s) > 1 else 0.0,
            "val_accuracy_mean": round(statistics.mean(val_accs), 4),
            "val_accuracy_std": round(statistics.stdev(val_accs), 4) if len(val_accs) > 1 else 0.0,
            "avg_best_epoch": round(statistics.mean(best_epochs), 2),
            "avg_convergence_epoch_95pct": round(statistics.mean(conv_epochs), 2),
            "avg_generalization_gap_loss": round(statistics.mean(gaps), 4),
            "avg_train_sec": round(statistics.mean(train_secs), 2),
            "max_peak_alloc_mb": max(peak_alloc_mbs),
            "max_peak_reserved_mb": max(peak_res_mbs),
            "total_params": params_total,
            "train_truncation_pct": trunc_train_pct,
        })

    if summary_rows:
        out_csv = RESULTS_DIR / "summary" / "indobert_val_summary.csv"
        save_csv_rows(summary_rows, list(summary_rows[0].keys()), out_csv)
    return summary_rows


def check_preflight_resources(min_disk_gb: float = 2.0) -> None:
    """Verify sufficient free disk space and report idle GPU VRAM/temp before starting a run."""
    free_gb = shutil.disk_usage(RESULTS_DIR).free / (1024 ** 3)
    if free_gb < min_disk_gb:
        raise RuntimeError(
            f"Insufficient free disk space ({free_gb:.2f} GB < {min_disk_gb:.2f} GB). "
            "Stopping without deleting any checkpoints."
        )
    snap = get_nvml_gpu_snapshot(0)
    print(
        f"[PREFLIGHT] Free Disk: {free_gb:.2f} GB | "
        f"Free VRAM: {snap.get('nvml_vram_free_mb')} MB | Temp: {snap.get('gpu_temp_c')}C"
    )


def main() -> None:
    """Orchestrate IndoBERT experiments and physical batch micro-benchmark in isolated subprocesses."""
    parser = argparse.ArgumentParser(description="Run IndoBERT experiments for Tugas 3.")
    parser.add_argument("--exp-id", nargs="*", default=None, help="Experiment IDs to run (e.g. B0 B-LR1).")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs that already produced val_metrics.json.")
    parser.add_argument("--cooldown-sec", type=int, default=15, help="Cooldown seconds between isolated runs.")
    parser.add_argument("--auto-confirm", action="store_true", help="Run +2 seeds (100, 2026) if seed 42 beats B0__seed42.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny 64-sample 1-epoch sanity check.")
    parser.add_argument("--bs-benchmark", action="store_true", help="Run physical batch 4/8/16 micro-benchmark.")
    parser.add_argument("--worker", action="store_true", help="Internal flag: execute single run in current process.")
    parser.add_argument("--bs-worker", nargs=2, type=int, metavar=("PHYS_BS", "GRAD_ACCUM"), help="Internal flag for BS bench.")
    args = parser.parse_args()

    if args.worker:
        if not args.exp_id or len(args.exp_id) != 1 or not args.seeds or len(args.seeds) != 1:
            raise ValueError("--worker requires exactly one --exp-id and one --seeds value.")
        run_single_indobert_worker(args.exp_id[0], args.seeds[0], smoke_test=args.smoke_test)
        return

    if args.bs_worker:
        run_bs_benchmark_worker(args.bs_worker[0], args.bs_worker[1])
        return

    if args.smoke_test:
        check_preflight_resources()
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--exp-id", "B0", "--seeds", "42", "--smoke-test"]
        subprocess.run(cmd, check=True)
        return

    if args.bs_benchmark:
        bench_rows = []
        for phys_bs, accum in [(4, 4), (8, 2), (16, 1)]:
            check_preflight_resources(min_disk_gb=0.5)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--bs-worker", str(phys_bs), str(accum)]
            print(f"\n>>> Launching isolated BS benchmark: phys_bs={phys_bs}, grad_accum={accum}...")
            subprocess.run(cmd, check=True)
            rec = load_json(RESULTS_DIR / "summary" / f"bs_bench_phys{phys_bs}.json")
            bench_rows.append({
                "physical_batch_size": rec["physical_batch_size"],
                "grad_accum": rec["grad_accum"],
                "effective_batch_size": rec["effective_batch_size"],
                "status": rec["status"],
                "total_elapsed_sec": rec.get("total_elapsed_sec"),
                "sec_per_optimizer_step": rec.get("sec_per_optimizer_step"),
                "samples_per_sec": rec.get("samples_per_sec"),
                "peak_torch_allocated_mb": rec.get("peak_torch_allocated_mb"),
                "peak_torch_reserved_mb": rec.get("peak_torch_reserved_mb"),
                "nvml_vram_used_mb": rec.get("nvml_end", {}).get("nvml_vram_used_mb"),
                "gpu_temp_c": rec.get("nvml_end", {}).get("gpu_temp_c"),
            })
            time.sleep(args.cooldown_sec)

        save_csv_rows(bench_rows, list(bench_rows[0].keys()), RESULTS_DIR / "summary" / "indobert_bs_benchmark.csv")
        save_json({"benchmark": bench_rows}, RESULTS_DIR / "summary" / "indobert_bs_benchmark.json")
        print("\nSaved physical batch benchmark to results/summary/indobert_bs_benchmark.csv")
        return

    cfg_all = load_json(CONFIGS_DIR / "experiments.json")
    exp_list = cfg_all["indobert_experiments"]
    if args.exp_id:
        wanted = set(args.exp_id)
        exp_list = [e for e in exp_list if e["exp_id"] in wanted]
        if not exp_list:
            raise ValueError(f"No matching IndoBERT exp_id found for: {args.exp_id}")

    runs_dir = RESULTS_DIR / "runs"
    executed_any = False
    for exp in exp_list:
        exp_id = exp["exp_id"]
        seeds = args.seeds if args.seeds else exp["seeds"]
        for seed in seeds:
            run_dir = runs_dir / f"{exp_id}__seed{seed}"
            if args.skip_existing and (run_dir / "val_metrics.json").exists():
                print(f"[SKIP] {exp_id} seed={seed} already exists.")
                continue

            if executed_any and args.cooldown_sec > 0:
                print(f"[COOLDOWN] Waiting {args.cooldown_sec}s for GPU thermal stabilization...")
                time.sleep(args.cooldown_sec)

            check_preflight_resources()
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--exp-id", exp_id,
                "--seeds", str(seed),
            ]
            print(f"\n>>> Launching isolated subprocess for {exp_id} seed={seed}...")
            subprocess.run(cmd, check=True)
            executed_any = True

        # Optional +2 seed confirmation if seed 42 outperformed B0__seed42
        if args.auto_confirm and exp_id != "B0" and len(seeds) == 1 and seeds[0] == 42:
            s42_metrics = runs_dir / f"{exp_id}__seed42" / "val_metrics.json"
            if s42_metrics.exists():
                s42_f1 = load_json(s42_metrics)["val_metrics"]["macro_f1"]
                if s42_f1 > B0_SEED42_MACRO_F1:
                    print(
                        f"\n[AUTO-CONFIRM] {exp_id} seed=42 ({s42_f1:.4f}%) > B0__seed42 ({B0_SEED42_MACRO_F1:.4f}%). "
                        "Running +2 confirmation seeds (100, 2026)..."
                    )
                    for conf_seed in [100, 2026]:
                        conf_dir = runs_dir / f"{exp_id}__seed{conf_seed}"
                        if args.skip_existing and (conf_dir / "val_metrics.json").exists():
                            print(f"[SKIP] {exp_id} seed={conf_seed} already exists.")
                            continue
                        time.sleep(args.cooldown_sec)
                        check_preflight_resources()
                        subprocess.run([
                            sys.executable, str(Path(__file__).resolve()),
                            "--worker", "--exp-id", exp_id, "--seeds", str(conf_seed),
                        ], check=True)

    summary_rows = aggregate_indobert_summary(runs_dir, cfg_all["indobert_experiments"], cfg_all["seeds"])
    if summary_rows:
        save_json({"experiments": summary_rows}, RESULTS_DIR / "summary" / "indobert_val_summary.json")
        print(f"\nIndoBERT validation summary updated ({len(summary_rows)} configs).")


if __name__ == "__main__":
    main()
