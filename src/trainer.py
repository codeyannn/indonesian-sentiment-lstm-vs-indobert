"""Unified training, validation, and resource-tracking loop for LSTM and IndoBERT."""

# Import standard libraries for math, statistics, and path operations
import csv
import math
import statistics
from pathlib import Path

# Import PyTorch modules and functional utilities
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import project evaluation and timing helpers
from src.metrics import compute_classification_metrics
from src.models_lstm import count_parameters
from src.timing import CudaTimer, get_nvml_gpu_snapshot, get_process_ram_mb
from src.utils import save_csv_rows, save_json, utc_now_iso


def _forward_batch(model, batch, model_type: str, device: torch.device, use_amp: bool, amp_dtype: torch.dtype):
    """Run a single forward pass for either LSTM or IndoBERT under optional AMP."""
    if model_type == "lstm":
        input_ids, lengths, labels = batch
        input_ids = input_ids.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(input_ids, lengths)
        return logits, labels

    if model_type == "indobert":
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits, labels

    raise ValueError(f"Unsupported model_type: {model_type}")


def evaluate_on_loader(
    model: nn.Module,
    data_loader,
    model_type: str,
    device: torch.device,
    criterion: nn.Module,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Evaluate model on a validation/test DataLoader and return loss, metrics, and probabilities."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_preds = []
    all_probs_0 = []
    all_probs_1 = []

    with torch.no_grad():
        for batch in data_loader:
            logits, labels = _forward_batch(model, batch, model_type, device, use_amp, amp_dtype)
            loss = criterion(logits.float(), labels)
            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

            probs = F.softmax(logits.float(), dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs_0.extend(probs[:, 0].cpu().tolist())
            all_probs_1.extend(probs[:, 1].cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    metrics = compute_classification_metrics(all_targets, all_preds)
    metrics["loss"] = round(avg_loss, 6)

    return {
        "metrics": metrics,
        "y_true": all_targets,
        "y_pred": all_preds,
        "prob_0": all_probs_0,
        "prob_1": all_probs_1,
    }


def train_and_validate_run(
    model: nn.Module,
    model_type: str,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epochs: int,
    device: torch.device,
    run_dir: Path,
    config_dict: dict,
    preprocessing_timing: dict,
    grad_accum: int = 1,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    val_records: list[dict] | None = None,
) -> dict:
    """Train model across epochs, select best checkpoint purely via val Macro F1, and save artifacts."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.pt"

    use_cuda = (device.type == "cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    use_scaler = use_amp and (amp_dtype == torch.float16) and use_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    criterion = nn.CrossEntropyLoss()

    best_val_macro_f1 = -1.0
    best_epoch = 0
    time_to_best_val_sec = 0.0
    cumulative_train_sec = 0.0
    checkpoint_save_sec_total = 0.0

    history_rows = []
    train_epoch_secs = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen_samples = 0

        # Measure pure training pass (forward + backward + clip + optimizer step)
        with CudaTimer(use_cuda=use_cuda) as train_timer:
            for step_idx, batch in enumerate(train_loader, start=1):
                logits, labels = _forward_batch(model, batch, model_type, device, use_amp, amp_dtype)
                loss = criterion(logits.float(), labels)
                bs = labels.size(0)
                running_loss += loss.item() * bs
                seen_samples += bs

                # Abort immediately if NaN or Inf loss is detected
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"Non-finite training loss ({loss.item()}) at epoch {epoch}, step {step_idx}")

                scaled_loss = loss / grad_accum
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if (step_idx % grad_accum == 0) or (step_idx == len(train_loader)):
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        optimizer.step()

                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

        train_sec = train_timer.elapsed
        cumulative_train_sec += train_sec
        train_epoch_secs.append(train_sec)
        avg_train_loss = running_loss / max(1, seen_samples)

        # Measure validation pass separately on dev set
        with CudaTimer(use_cuda=use_cuda) as val_timer:
            val_eval = evaluate_on_loader(
                model, val_loader, model_type, device, criterion, use_amp=use_amp, amp_dtype=amp_dtype
            )
        val_sec = val_timer.elapsed
        val_metrics = val_eval["metrics"]
        val_macro_f1 = val_metrics["macro_f1"]

        is_best = val_macro_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            time_to_best_val_sec = cumulative_train_sec

            # Time checkpoint disk I/O separately so it never pollutes training duration
            with CudaTimer(use_cuda=use_cuda) as save_timer:
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_macro_f1": val_macro_f1,
                    "config": config_dict,
                }, ckpt_path)
            checkpoint_save_sec_total += save_timer.elapsed

        history_rows.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": val_metrics["weighted_f1"],
            "train_sec": round(train_sec, 4),
            "val_sec": round(val_sec, 4),
            "is_best": int(is_best),
        })

    # Reload best validation checkpoint to compute exact best-checkpoint train/val eval & save predictions
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    best_val_eval = evaluate_on_loader(
        model, val_loader, model_type, device, criterion, use_amp=use_amp, amp_dtype=amp_dtype
    )
    # Compute eval-mode train loss at best checkpoint for accurate generalization gap
    best_train_eval = evaluate_on_loader(
        model, train_loader, model_type, device, criterion, use_amp=use_amp, amp_dtype=amp_dtype
    )

    # Save full validation predictions for downstream error analysis
    val_pred_rows = []
    for idx, (yt, yp, p0, p1) in enumerate(zip(
        best_val_eval["y_true"],
        best_val_eval["y_pred"],
        best_val_eval["prob_0"],
        best_val_eval["prob_1"],
    )):
        sample_id = val_records[idx]["id"] if val_records else idx
        val_pred_rows.append({
            "id": sample_id,
            "y_true": yt,
            "y_pred": yp,
            "prob_0": round(p0, 6),
            "prob_1": round(p1, 6),
        })

    save_csv_rows(
        history_rows,
        ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "val_weighted_f1", "train_sec", "val_sec", "is_best"],
        run_dir / "history.csv",
    )
    save_csv_rows(
        val_pred_rows,
        ["id", "y_true", "y_pred", "prob_0", "prob_1"],
        run_dir / "val_predictions.csv",
    )

    # Compute operational convergence and overfitting indicators (Audit M7)
    target_95 = 0.95 * best_val_macro_f1
    convergence_epoch = next(
        (r["epoch"] for r in history_rows if r["val_macro_f1"] >= target_95),
        best_epoch,
    )
    generalization_gap_loss = round(
        best_val_eval["metrics"]["loss"] - best_train_eval["metrics"]["loss"], 6
    )

    param_counts = count_parameters(model)
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 3) if ckpt_path.exists() else 0.0

    # Separate Epoch 1 CUDA warmup from steady-state Epoch 2..N median
    epoch_1_sec = round(train_epoch_secs[0], 4) if train_epoch_secs else 0.0
    steady_secs = train_epoch_secs[1:] if len(train_epoch_secs) > 1 else train_epoch_secs
    median_epoch_sec = round(statistics.median(steady_secs), 4) if steady_secs else 0.0

    timing_info = {
        "preprocessing": preprocessing_timing,
        "epoch_1_train_sec": epoch_1_sec,
        "median_epoch_2_to_n_train_sec": median_epoch_sec,
        "total_pure_train_sec": round(cumulative_train_sec, 4),
        "total_val_sec": round(sum(r["val_sec"] for r in history_rows), 4),
        "time_to_best_val_sec": round(time_to_best_val_sec, 4),
        "checkpoint_save_sec": round(checkpoint_save_sec_total, 4),
        "peak_torch_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if use_cuda else 0.0,
        "peak_torch_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2) if use_cuda else 0.0,
        "nvml_snapshot_end": get_nvml_gpu_snapshot(0) if use_cuda else {},
        "process_ram_mb": get_process_ram_mb(),
    }

    val_summary = {
        "timestamp_utc": utc_now_iso(),
        "exp_id": config_dict["exp_id"],
        "seed": config_dict["seed"],
        "model_type": model_type,
        "best_epoch": best_epoch,
        "convergence_epoch_95pct": convergence_epoch,
        "generalization_gap_loss": generalization_gap_loss,
        "best_ckpt_train_loss_eval": best_train_eval["metrics"]["loss"],
        "val_metrics": best_val_eval["metrics"],
        "model_complexity": {
            **param_counts,
            "checkpoint_size_mb": ckpt_size_mb,
        },
    }

    save_json(config_dict, run_dir / "config.json")
    save_json(val_summary, run_dir / "val_metrics.json")
    save_json(timing_info, run_dir / "timing.json")

    return {
        "config": config_dict,
        "val_summary": val_summary,
        "timing": timing_info,
    }
