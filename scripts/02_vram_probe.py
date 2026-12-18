"""Stage P0: VRAM probe (forward + backward + optimizer.step) and 1-epoch IndoBERT timing."""

# Import standard libraries for argument parsing, timing, and path resolution
import gc
import sys
from pathlib import Path

TUGAS3_DIR = Path(__file__).resolve().parents[1]
if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.data import load_sentiment_splits
from src.preprocess_indobert import DynamicPaddingCollator, IndoBERTSentimentDataset
from src.timing import CudaTimer, get_nvml_gpu_snapshot, get_process_ram_mb, get_system_ram_gb
from src.utils import RESULTS_DIR, save_json, set_seed, utc_now_iso

MODEL_NAME = "indobenchmark/indobert-base-p1"


def probe_batch_configuration(
    model_name: str,
    batch_size: int,
    seq_len: int,
    dtype: torch.dtype,
    steps: int = 3,
) -> dict:
    """Run worst-case full training steps (forward + backward + optimizer.step) to measure peak VRAM."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    gc.collect()

    nvml_before = get_nvml_gpu_snapshot(0)
    use_scaler = (dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    result = {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "amp_dtype": str(dtype),
        "status": "unknown",
    }

    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()

        # Construct worst-case full-length input tensors (no padding savings)
        input_ids = torch.randint(100, 10000, (batch_size, seq_len), device=device, dtype=torch.long)
        attention_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.long)
        labels = torch.randint(0, 2, (batch_size,), device=device, dtype=torch.long)

        step_times = []
        model.train()
        for _ in range(steps):
            with CudaTimer(use_cuda=True) as t:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=dtype):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, labels)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            step_times.append(round(t.elapsed, 4))

        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        peak_reserved_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
        nvml_after = get_nvml_gpu_snapshot(0)

        result.update({
            "status": "OK",
            "peak_torch_allocated_mb": peak_alloc_mb,
            "peak_torch_reserved_mb": peak_reserved_mb,
            "nvml_before": nvml_before,
            "nvml_after": nvml_after,
            "step_times_sec": step_times,
            "median_step_sec": sorted(step_times)[len(step_times) // 2],
            "process_ram_mb": get_process_ram_mb(),
        })
    except torch.cuda.OutOfMemoryError as oom_err:
        result.update({
            "status": "CUDA_OOM",
            "error": str(oom_err),
            "nvml_at_fail": get_nvml_gpu_snapshot(0),
        })
    finally:
        # Clean up GPU memory before next probe
        for var_name in ["model", "optimizer", "input_ids", "attention_mask", "labels"]:
            if var_name in locals():
                del locals()[var_name]
        gc.collect()
        torch.cuda.empty_cache()

    return result


def benchmark_one_real_epoch(
    model_name: str,
    batch_size: int,
    grad_accum: int,
    max_len: int,
    dtype: torch.dtype,
) -> dict:
    """Measure actual 1-epoch training + validation duration on real Indonesian_sentiment splits."""
    set_seed(42)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    splits = load_sentiment_splits()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id or 0)

    train_ds = IndoBERTSentimentDataset(splits["train"], tokenizer, max_len)
    val_ds = IndoBERTSentimentDataset(splits["dev"], tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator, num_workers=0)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_optim_steps = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(0.1 * total_optim_steps)), num_training_steps=total_optim_steps)
    criterion = nn.CrossEntropyLoss()
    use_scaler = (dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    with CudaTimer(use_cuda=True) as train_timer:
        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", dtype=dtype):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels) / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step_idx % grad_accum == 0) or (step_idx == len(train_loader)):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

    # Measure validation pass separately
    model.eval()
    with CudaTimer(use_cuda=True) as val_timer:
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast("cuda", dtype=dtype):
                    _ = model(input_ids=input_ids, attention_mask=attention_mask)

    return {
        "physical_batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "max_len": max_len,
        "amp_dtype": str(dtype),
        "train_epoch_sec": round(train_timer.elapsed, 2),
        "val_epoch_sec": round(val_timer.elapsed, 2),
        "total_epoch_sec": round(train_timer.elapsed + val_timer.elapsed, 2),
        "peak_torch_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        "nvml_after_epoch": get_nvml_gpu_snapshot(0),
        "process_ram_mb": get_process_ram_mb(),
    }


def main() -> None:
    """Run VRAM probes for batch 4, 8, 16 and measure 1 actual IndoBERT epoch."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available. Cannot run VRAM probe.")

    # Select BF16 if supported on Ampere RTX 2050, otherwise FP16
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Running VRAM probe with model={MODEL_NAME}, dtype={amp_dtype}...")
    print(f"Initial System RAM: {get_system_ram_gb()}")

    probe_results = []
    for bs in [4, 8, 16]:
        print(f"  Probing physical batch_size={bs}, seq_len=128 (3 full steps)...")
        res = probe_batch_configuration(MODEL_NAME, batch_size=bs, seq_len=128, dtype=amp_dtype, steps=3)
        probe_results.append(res)
        print(f"    -> Status: {res['status']} | Peak Alloc: {res.get('peak_torch_allocated_mb')} MB | NVML Used: {res.get('nvml_after', {}).get('nvml_vram_used_mb')} MB | Step: {res.get('median_step_sec')} s")

    # Pick largest safe physical batch <= 8 to preserve effective batch 16
    bs8_ok = next((r for r in probe_results if r["batch_size"] == 8 and r["status"] == "OK"), None)
    bs4_ok = next((r for r in probe_results if r["batch_size"] == 4 and r["status"] == "OK"), None)

    real_epoch_bench = None
    if bs8_ok:
        print("\nBenchmarking 1 actual epoch with physical_batch=8, grad_accum=2 (effective=16)...")
        real_epoch_bench = benchmark_one_real_epoch(MODEL_NAME, batch_size=8, grad_accum=2, max_len=128, dtype=amp_dtype)
    elif bs4_ok:
        print("\nBatch 8 failed/tight; benchmarking 1 actual epoch with physical_batch=4, grad_accum=4 (effective=16)...")
        real_epoch_bench = benchmark_one_real_epoch(MODEL_NAME, batch_size=4, grad_accum=4, max_len=128, dtype=amp_dtype)

    if real_epoch_bench:
        print(f"  -> Real 1 Epoch Train: {real_epoch_bench['train_epoch_sec']}s | Val: {real_epoch_bench['val_epoch_sec']}s | Total: {real_epoch_bench['total_epoch_sec']}s")
        print(f"  -> Peak VRAM Alloc: {real_epoch_bench['peak_torch_allocated_mb']} MB | NVML Used: {real_epoch_bench['nvml_after_epoch'].get('nvml_vram_used_mb')} MB")

    out_path = RESULTS_DIR / "vram_probe.json"
    save_json({
        "timestamp_utc": utc_now_iso(),
        "model_name": MODEL_NAME,
        "amp_dtype": str(amp_dtype),
        "probe_results": probe_results,
        "real_epoch_benchmark": real_epoch_bench,
    }, out_path)
    print(f"\nProbe report saved to: {out_path}")


if __name__ == "__main__":
    main()
