"""Inference: label scoring, evaluation, latency benchmark, and evaluation of a saved checkpoint.

    python scripts/inference.py --checkpoint results/mhealth/mhealth_loso_<time>_fold1.pt

evaluates a fold checkpoint written by train.py on that fold's test subjects (or on --subjects).
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloader import IGNORE_INDEX, LabelPrompts, WindowDataset, gather, load_windows
from model import build_model, load_tokenizer
from utils import classification_metrics, standardize


def text_logits(logits, num_sensor_tokens):
    """Logits that predict text tokens 0..S-1, taken from logits over [N sensor tokens, S text tokens]."""
    return logits[:, num_sensor_tokens - 1: -1]


@torch.no_grad()
def label_nll(model, sensor_x, prompts, reduction="sum"):
    """Negative log-likelihood of every label text for every window, [B, K].

    'sum' adds the NLL of the label tokens; 'mean' divides it by the number of label tokens.
    """
    B, K = len(sensor_x), len(prompts)
    device = sensor_x.device
    sensor_emb = model.encode(sensor_x).repeat_interleave(K, dim=0)  # row b*K + k: window b ...
    input_ids = prompts.input_ids.to(device).repeat(B, 1)            # ... paired with label k
    attention_mask = prompts.attention_mask.to(device).repeat(B, 1)
    logits = text_logits(model.lm_logits(sensor_emb, input_ids, attention_mask), model.num_sensor_tokens).float()
    labels = prompts.labels.to(logits.device).repeat(B, 1)
    token_nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                ignore_index=IGNORE_INDEX, reduction="none").view_as(labels)
    nll = token_nll.sum(dim=1)
    if reduction == "mean":
        nll = nll / (labels != IGNORE_INDEX).sum(dim=1)
    return nll.view(B, K)


@torch.no_grad()
def predict(model, sensor_x, prompts, reduction="sum"):
    """Class with the lowest label NLL, [B]."""
    return label_nll(model, sensor_x, prompts, reduction).argmin(dim=1)


@torch.no_grad()
def evaluate(model, loader, prompts, device, reduction="sum"):
    model.eval()
    y_true, y_pred = [], []
    for sensor_x, y in loader:
        y_pred.append(predict(model, sensor_x.to(device), prompts, reduction).cpu())
        y_true.append(y)
    return classification_metrics(torch.cat(y_true).numpy(), torch.cat(y_pred).numpy(), len(prompts))


@torch.no_grad()
def benchmark_model(model, prompts, in_channels, win, device, reduction="sum", n_warmup=10, n_runs=50):
    """Parameter counts and batch-size-1 latency in ms.

    encoder: tower + projector | ttft: encoder + one LLM pass over the prompt and first label |
    ttpt: full prediction (encoder + scoring all labels).
    """
    model.eval()
    x = torch.randn(1, win, in_channels, device=device)
    n = int(prompts.attention_mask[0].sum())
    ids, mask = prompts.input_ids[:1, :n].to(device), prompts.attention_mask[:1, :n].to(device)

    result = {f"{name}_params": sum(p.numel() for p in module.parameters())
              for name, module in (("total", model), ("tower", model.tower), ("projector", model.projector), ("llm", model.llm))}
    result["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def sync():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    for name, fn in (("encoder", lambda: model.encode(x)),
                     ("ttft", lambda: model(x, ids, mask)),
                     ("ttpt", lambda: predict(model, x, prompts, reduction))):
        for _ in range(n_warmup):
            fn()
        times = []
        for _ in range(n_runs):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - start) * 1e3)
        result[f"{name}_ms_mean"], result[f"{name}_ms_std"] = float(np.mean(times)), float(np.std(times))
    return result


def load_checkpoint(path, device, hf_token=None):
    """Rebuild the model of a train.py checkpoint. Returns (model, prompts, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["args"]
    model = build_model(ckpt["in_channels"], cfg, device, hf_token)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected or any(not k.startswith("llm.") for k in missing):  # a frozen LLM is not stored
        raise RuntimeError(f"Checkpoint does not match the model (missing {missing[:3]}, unexpected {unexpected[:3]})")
    prompts = LabelPrompts(load_tokenizer(cfg["llm_name"], hf_token), ckpt["prompt"], ckpt["label_texts"])
    return model.eval(), prompts, ckpt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="fold checkpoint written by train.py")
    p.add_argument("--root", help="dataset directory (default: the one used for training)")
    p.add_argument("--subjects", nargs="+", help="subjects to evaluate (default: the fold's test subjects)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    args = p.parse_args()

    model, prompts, ckpt = load_checkpoint(args.checkpoint, args.device, args.hf_token)
    cfg = ckpt["args"]
    subjects = [int(s) if s.isdigit() else s for s in args.subjects] if args.subjects else ckpt["test_subjects"]

    windows = load_windows(cfg["dataset"], args.root or cfg["root"], cfg["win"], cfg["stride"])
    X, Y = gather(windows, subjects)
    standardize(X, ckpt["mu"], ckpt["sig"])  # statistics of the training subjects
    loader = DataLoader(WindowDataset(X, Y), batch_size=args.batch_size)
    metrics = evaluate(model, loader, prompts, args.device, cfg["score_reduction"])

    print(f"{cfg['dataset']} fold {ckpt['fold']} (epoch {ckpt['epoch']}) on subjects {subjects}: {len(X)} windows")
    print(f"accuracy {metrics['acc']:.4f} | macro F1 {metrics['macro_f1']:.4f} | weighted F1 {metrics['weighted_f1']:.4f}")
    for text, f1 in zip(prompts.texts, metrics["per_class_f1"]):
        print(f"  {text:<24} F1 {f1:.4f}")


if __name__ == "__main__":
    main()
