"""Evaluation metrics, paired bootstrap confidence intervals, and McNemar's test."""

# Import standard math and numerical libraries
import math
import numpy as np

# Import scikit-learn classification metrics
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_classification_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Compute accuracy, macro/weighted F1, per-class metrics, and confusion matrix."""
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0

    # Compute per-class precision, recall, F1, and support (0=negative, 1=positive)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # Track predicted class distribution to detect majority-class collapse
    pred_pos = int(sum(1 for p in y_pred if p == 1))
    pred_neg = int(len(y_pred) - pred_pos)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": {
            "negative_0": {
                "precision": round(float(p_cls[0]) * 100.0, 4),
                "recall": round(float(r_cls[0]) * 100.0, 4),
                "f1": round(float(f1_cls[0]) * 100.0, 4),
                "support": int(sup_cls[0]),
            },
            "positive_1": {
                "precision": round(float(p_cls[1]) * 100.0, 4),
                "recall": round(float(r_cls[1]) * 100.0, 4),
                "f1": round(float(f1_cls[1]) * 100.0, 4),
                "support": int(sup_cls[1]),
            },
        },
        "confusion_matrix": cm.tolist(),
        "pred_distribution": {"0": pred_neg, "1": pred_pos},
    }


def paired_bootstrap_macro_f1_diff(
    y_true: list[int],
    pred_a: list[int],
    pred_b: list[int],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    """Compute 95% paired bootstrap CI for Macro F1 difference (Model B - Model A)."""
    y_true_arr = np.asarray(y_true)
    pred_a_arr = np.asarray(pred_a)
    pred_b_arr = np.asarray(pred_b)
    n = len(y_true_arr)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=np.float64)

    # Resample sample indices with replacement so both models are evaluated on identical resamples
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_true_arr[idx], pred_a_arr[idx], average="macro", zero_division=0) * 100.0
        f1_b = f1_score(y_true_arr[idx], pred_b_arr[idx], average="macro", zero_division=0) * 100.0
        diffs[i] = f1_b - f1_a

    obs_f1_a = f1_score(y_true_arr, pred_a_arr, average="macro", zero_division=0) * 100.0
    obs_f1_b = f1_score(y_true_arr, pred_b_arr, average="macro", zero_division=0) * 100.0
    obs_diff = obs_f1_b - obs_f1_a

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))

    return {
        "model_a_macro_f1": round(float(obs_f1_a), 4),
        "model_b_macro_f1": round(float(obs_f1_b), 4),
        "observed_diff_b_minus_a": round(float(obs_diff), 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "statistically_different": bool(ci_low > 0.0 or ci_high < 0.0),
        "n_bootstrap": n_bootstrap,
    }


def mcnemar_disagreement_test(
    y_true: list[int],
    pred_a: list[int],
    pred_b: list[int],
) -> dict:
    """Run McNemar's test on paired prediction correctness (error-pattern asymmetry)."""
    n11 = 0  # Both correct
    n00 = 0  # Both wrong
    n10 = 0  # Model B correct, Model A wrong
    n01 = 0  # Model A correct, Model B wrong

    for yt, pa, pb in zip(y_true, pred_a, pred_b):
        ca = (pa == yt)
        cb = (pb == yt)
        if ca and cb:
            n11 += 1
        elif (not ca) and (not cb):
            n00 += 1
        elif cb and (not ca):
            n10 += 1
        else:
            n01 += 1

    discordant = n10 + n01
    if discordant == 0:
        chi2_stat = 0.0
        p_value = 1.0
        method = "no_discordant_pairs"
    elif discordant < 25:
        # Exact two-sided binomial test for small discordant counts
        k = min(n10, n01)
        prob_sum = sum(math.comb(discordant, i) * (0.5 ** discordant) for i in range(0, k + 1))
        p_value = min(1.0, 2.0 * prob_sum)
        chi2_stat = None
        method = "exact_binomial"
    else:
        # Continuity-corrected McNemar chi-square statistic (1 degree of freedom)
        chi2_stat = ((abs(n10 - n01) - 1.0) ** 2) / discordant
        # Survival function of chi2(df=1) equals erfc(sqrt(x / 2))
        p_value = math.erfc(math.sqrt(chi2_stat / 2.0))
        method = "edwards_continuity_corrected_chi2"

    return {
        "n11_both_correct": n11,
        "n00_both_wrong": n00,
        "n10_b_correct_a_wrong": n10,
        "n01_a_correct_b_wrong": n01,
        "discordant_total": discordant,
        "chi2_statistic": round(chi2_stat, 4) if chi2_stat is not None else None,
        "p_value": p_value,
        "method": method,
    }
