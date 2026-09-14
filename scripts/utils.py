"""Utilities: seeding, windowing, normalisation, augmentation, metrics and result files."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Windows and normalisation
# ---------------------------------------------------------------------------

def sliding_windows(x, win, stride):
    """Cut a recording [T, C] into windows [N, win, C] starting at 0, stride, 2*stride, ..."""
    if len(x) < win:
        return np.empty((0, win, x.shape[1]), dtype=np.float32)
    views = np.lib.stride_tricks.sliding_window_view(x, win, axis=0)[::stride]  # [N, C, win]
    return np.ascontiguousarray(views.transpose(0, 2, 1), dtype=np.float32)


def channel_stats(X, eps=1e-6):
    """Per-channel mean and std over all windows and time steps of X [N, T, C].

    Accumulated in float64: float32 sums over millions of samples are inexact and depend on memory layout.
    """
    mu = X.mean(axis=(0, 1), dtype=np.float64)
    sig = np.maximum(X.std(axis=(0, 1), dtype=np.float64), eps)
    return mu.astype(np.float32), sig.astype(np.float32)


def standardize(X, mu, sig):
    """Standardise X in place (statistics come from the training subjects)."""
    X -= mu
    X /= sig
    return X


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

class SensorAugment:
    """Random augmentation of a training batch [B, T, C].

    With probability p_apply the batch gets, in order: Gaussian noise, per-sample per-channel
    scaling, a per-sample circular time shift and per-sample channel dropout.
    """

    def __init__(self, noise_std=0.05, scale_range=(0.85, 1.15), shift_frac=0.1, channel_drop_p=0.1, p_apply=0.8):
        self.noise_std = noise_std
        self.scale_lo, self.scale_hi = scale_range
        self.shift_frac = shift_frac
        self.channel_drop_p = channel_drop_p
        self.p_apply = p_apply

    @torch.no_grad()
    def __call__(self, x):
        if torch.rand(1).item() > self.p_apply:
            return x
        B, T, C = x.shape

        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std

        x = x * torch.empty(B, 1, C, device=x.device).uniform_(self.scale_lo, self.scale_hi)

        max_shift = max(1, int(T * self.shift_frac))
        shifts = torch.randint(-max_shift, max_shift + 1, (B,))
        x = torch.stack([torch.roll(x[i], shifts[i].item(), dims=0) for i in range(B)], dim=0)

        if self.channel_drop_p > 0:
            x = x * torch.bernoulli(torch.full((B, 1, C), 1.0 - self.channel_drop_p, device=x.device))
        return x


# ---------------------------------------------------------------------------
# Metrics and result files
# ---------------------------------------------------------------------------

def classification_metrics(y_true, y_pred, num_classes):
    """Accuracy, macro/weighted/micro scores, per-class scores and confusion matrix over all classes."""
    kw = dict(labels=list(range(num_classes)), zero_division=0)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", **kw)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", **kw)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", **kw)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", **kw)),
        "weighted_precision": float(precision_score(y_true, y_pred, average="weighted", **kw)),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", **kw)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", **kw)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, **kw).tolist(),
        "per_class_precision": precision_score(y_true, y_pred, average=None, **kw).tolist(),
        "per_class_recall": recall_score(y_true, y_pred, average=None, **kw).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=kw["labels"]).tolist(),
    }


SUMMARY_METRICS = ["acc", "macro_f1", "weighted_f1", "micro_f1", "macro_precision", "macro_recall"]


def aggregate(folds):
    """Mean and (population) std of the test metrics over folds."""
    return {
        key: {"mean": float(np.mean([f["test"][key] for f in folds])), "std": float(np.std([f["test"][key] for f in folds]))}
        for key in SUMMARY_METRICS
    }


def _to_builtin(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON serialisable")


def save_results(summary, prefix):
    """Write <prefix>_results.json (everything) and <prefix>_report.txt (readable summary)."""
    with open(f"{prefix}_results.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=_to_builtin)

    args, folds, agg = summary["args"], summary["folds"], summary["aggregate"]
    lines = [f"Stella | {args['dataset']} | {summary['run_label']} | {summary['timestamp']}", "", "Arguments"]
    lines += [f"  {k:<16}: {v!r}" for k, v in args.items()]
    lines += ["", f"Test results over {len(folds)} of {summary['n_folds']} folds, mean ± std "
                  f"(epoch selection: {args['select_epoch']})"]
    lines += [f"  {k:<16}: {agg[k]['mean']:.4f} ± {agg[k]['std']:.4f}" for k in SUMMARY_METRICS]

    bench = summary.get("benchmark")
    if bench:
        lines += ["", "Model (batch size 1)"]
        lines += [f"  {k:<16}: {bench[k]:,}" for k in ("total_params", "trainable_params", "tower_params", "projector_params", "llm_params")]
        lines += [f"  {k:<16}: {bench[k + '_ms_mean']:.2f} ± {bench[k + '_ms_std']:.2f} ms" for k in ("encoder", "ttft", "ttpt")]

    lines += ["", f"  {'Fold':>4}  {'Test subjects':<14}  {'#Train':>7}  {'#Test':>6}  {'Epoch':>5}  {'Acc':>6}  {'MacroF1':>7}  {'WtdF1':>6}"]
    for f in folds:
        t = f["test"]
        lines.append(f"  {f['fold']:>4}  {','.join(map(str, f['test_subjects'])):<14}  {f['train_windows']:>7}  "
                     f"{f['test_windows']:>6}  {f['epoch']:>5}  {t['acc']:>6.4f}  {t['macro_f1']:>7.4f}  {t['weighted_f1']:>6.4f}")

    per_class_f1 = np.mean([f["test"]["per_class_f1"] for f in folds], axis=0)
    lines += ["", "Per-class F1, mean over folds"]
    lines += [f"  {name:<24}: {f1:.4f}" for name, f1 in zip(summary["class_names"], per_class_f1)]
    Path(f"{prefix}_report.txt").write_text("\n".join(lines) + "\n")
