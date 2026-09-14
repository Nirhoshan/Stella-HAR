"""Train and evaluate Stella with subject-independent cross-validation.

    python scripts/train.py --dataset hhar    --root data/hhar --protocol kfold --k_folds 9
    python scripts/train.py --dataset pamap2  --root data/PAMAP2_Dataset/Protocol
    python scripts/train.py --dataset mhealth --root data/MHEALTHDATASET
    python scripts/train.py --dataset uschad  --root data/USC-HAD --protocol holdout --label_style names --no_freeze_llm

Options that are not given take the dataset value in PRESETS, then DEFAULTS. Results are written to
<results_dir>/<dataset>/: a report and a JSON file (rewritten after every fold) and one checkpoint
per fold.
"""

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloader import DATASETS, IGNORE_INDEX, LabelPrompts, TrainCollator, WindowDataset, gather, label_texts, load_windows, make_splits
from inference import benchmark_model, evaluate, text_logits
from model import build_model, load_tokenizer
from utils import SensorAugment, aggregate, channel_stats, save_results, set_seed, standardize

PHYSICAL_PROMPT = "Classify the physical activity from the sensor window.\nAnswer:"

# Settings that differ between datasets.
PRESETS = {
    "hhar": dict(protocol="kfold", win=200, stride=100, epochs=40, lr=5e-4, dropout=0.1, precision="fp16",
                 prompt=PHYSICAL_PROMPT, label_style="names", score_reduction="sum"),
    "pamap2": dict(protocol="loso", win=200, stride=50, epochs=13, lr=5e-4, dropout=0.1, precision="fp16",
                   prompt=PHYSICAL_PROMPT, label_style="names", score_reduction="sum"),
    "mhealth": dict(protocol="loso", win=200, stride=50, epochs=40, lr=5e-4, dropout=0.1, precision="bf16",
                    prompt=PHYSICAL_PROMPT, label_style="names", score_reduction="sum"),
    "uschad": dict(protocol="uschad_5fold", win=500, stride=250, epochs=35, lr=2e-4, dropout=0.3, precision="fp16",
                   prompt="Classify the activity from the sensor window.\nAnswer:", label_style="class_id",
                   score_reduction="mean"),
}
# Settings shared by all datasets.
DEFAULTS = dict(k_folds=5, select_epoch="best", llm_name="gpt2", llm_dtype="float32", batch_size=16,
                weight_decay=1e-4, warmup_epochs=2, label_smoothing=0.1, seed=42, num_workers=2,
                device="cuda" if torch.cuda.is_available() else "cpu", results_dir="results")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--root", required=True, help="dataset directory (layouts in dataloader.py)")
    # evaluation
    p.add_argument("--protocol", choices=["loso", "kfold", "holdout", "uschad_5fold"])
    p.add_argument("--k_folds", type=int, help="folds for --protocol kfold")
    p.add_argument("--test_subjects", nargs="+", help="test subjects for --protocol holdout")
    p.add_argument("--folds", nargs="+", type=int, help="run only these folds (1-based)")
    p.add_argument("--select_epoch", choices=["best", "last"],
                   help="report the epoch with the highest test accuracy (best) or the last epoch")
    p.add_argument("--win", type=int, help="window length in samples")
    p.add_argument("--stride", type=int, help="window stride in samples")
    # model
    p.add_argument("--llm_name", help="Hugging Face causal LM, e.g. gpt2, Qwen/Qwen2-1.5B")
    p.add_argument("--llm_dtype", choices=["float32", "float16", "bfloat16", "auto"])
    p.add_argument("--load_in_4bit", action="store_true", help="4-bit NF4 LLM (bitsandbytes, frozen LLM only)")
    p.add_argument("--no_freeze_llm", dest="freeze_llm", action="store_false", help="fine-tune the LLM as well")
    p.add_argument("--freeze_tower", action="store_true", help="train the projector only")
    p.add_argument("--dropout", type=float)
    p.add_argument("--prompt")
    p.add_argument("--label_style", choices=["names", "class_id"])
    p.add_argument("--score_reduction", choices=["sum", "mean"], help="sum or mean NLL over the label tokens")
    # optimisation
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight_decay", type=float)
    p.add_argument("--warmup_epochs", type=int)
    p.add_argument("--label_smoothing", type=float)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], help="autocast precision when training on CUDA")
    # runtime
    p.add_argument("--seed", type=int)
    p.add_argument("--num_workers", type=int)
    p.add_argument("--device")
    p.add_argument("--results_dir")
    p.add_argument("--no_benchmark", dest="benchmark", action="store_false", help="skip the latency benchmark")
    p.add_argument("--hf_token", help="Hugging Face token for gated models (default: $HF_TOKEN)")
    args = p.parse_args()

    for key, value in {**DEFAULTS, **PRESETS[args.dataset]}.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.test_subjects:
        args.test_subjects = [int(s) if s.isdigit() else s for s in args.test_subjects]
    elif args.protocol == "holdout":
        if args.dataset != "uschad":
            p.error("--protocol holdout needs --test_subjects")
        args.test_subjects = [13, 14]
    if args.load_in_4bit and not args.freeze_llm:
        p.error("a 4-bit LLM cannot be fine-tuned")
    if args.precision == "fp16" and not args.freeze_llm:
        print("fp16 autocast gives NaNs when fine-tuning the LLM; training in fp32")
        args.precision = "fp32"

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    del args.hf_token
    return args, hf_token


def train_one_epoch(model, loader, optimizer, scaler, args):
    """One epoch of cross-entropy on the label tokens; returns the mean loss per window."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    use_amp = args.precision != "fp32" and args.device.startswith("cuda")
    amp_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    total, count = 0.0, 0
    for sensor_x, input_ids, attention_mask, labels in loader:
        sensor_x = sensor_x.to(args.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(sensor_x, input_ids.to(args.device), attention_mask.to(args.device))
            logits = text_logits(logits, model.num_sensor_tokens)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1).to(logits.device),
                                   ignore_index=IGNORE_INDEX, label_smoothing=args.label_smoothing)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(sensor_x)
        count += len(sensor_x)
    return total / max(1, count)


def lr_factor(epoch, warmup_epochs, epochs):
    """Linear warm-up, then cosine decay (stepped once per epoch)."""
    if epoch < warmup_epochs:
        return (epoch + 1) / max(1, warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)))


def run_fold(args, fold, train_subjects, test_subjects, windows, prompts, out_prefix, hf_token):
    """Train on train_subjects, evaluate on test_subjects after every epoch, save the selected epoch."""
    X_train, Y_train = gather(windows, train_subjects)
    X_test, Y_test = gather(windows, test_subjects)
    mu, sig = channel_stats(X_train)
    standardize(X_train, mu, sig)
    standardize(X_test, mu, sig)
    print(f"\nFold {fold}: train {train_subjects} ({len(X_train)} windows), test {test_subjects} ({len(X_test)} windows)")

    train_loader = DataLoader(WindowDataset(X_train, Y_train), batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, collate_fn=TrainCollator(prompts, SensorAugment()))
    test_loader = DataLoader(WindowDataset(X_test, Y_test), batch_size=args.batch_size, num_workers=args.num_workers)

    in_channels = X_train.shape[-1]
    model = build_model(in_channels, vars(args), args.device, hf_token)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: lr_factor(e, args.warmup_epochs, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16" and args.device.startswith("cuda"))

    epoch_log, best = [], None
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = train_one_epoch(model, train_loader, optimizer, scaler, args)
        scheduler.step()
        test = evaluate(model, test_loader, prompts, args.device, args.score_reduction)
        epoch_log.append({"epoch": epoch, "lr": lr, "train_loss": loss, "test_acc": test["acc"], "test_macro_f1": test["macro_f1"]})
        print(f"Fold {fold} | epoch {epoch:3d}/{args.epochs} | lr {lr:.2e} | loss {loss:.4f} | "
              f"test acc {test['acc']:.4f} | macro F1 {test['macro_f1']:.4f}", flush=True)

        if args.select_epoch == "last" or best is None or test["acc"] > best["test"]["acc"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                     if not (args.freeze_llm and k.startswith("llm."))}  # a frozen LLM is not saved
            best = {"epoch": epoch, "test": test, "state_dict": state}

    checkpoint = f"{out_prefix}_fold{fold}.pt"
    torch.save({"args": vars(args), "fold": fold, "epoch": best["epoch"], "state_dict": best["state_dict"],
                "in_channels": in_channels, "prompt": prompts.prompt, "label_texts": prompts.texts,
                "mu": mu, "sig": sig, "train_subjects": train_subjects, "test_subjects": test_subjects}, checkpoint)

    return {"fold": fold, "train_subjects": train_subjects, "test_subjects": test_subjects,
            "train_windows": len(X_train), "test_windows": len(X_test), "epoch": best["epoch"],
            "test": best["test"], "epoch_log": epoch_log, "checkpoint": checkpoint}


def main():
    args, hf_token = parse_args()
    set_seed(args.seed)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_label = f"{args.k_folds}fold" if args.protocol == "kfold" else args.protocol
    out_dir = Path(args.results_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = out_dir / f"{args.dataset}_{run_label}_{timestamp}"

    print(f"Loading {args.dataset} from {args.root}")
    windows = load_windows(args.dataset, args.root, args.win, args.stride)
    splits = make_splits(args.protocol, sorted(windows), args.k_folds, args.test_subjects, args.seed)
    folds = args.folds or range(1, len(splits) + 1)

    tokenizer = load_tokenizer(args.llm_name, hf_token)
    prompts = LabelPrompts(tokenizer, args.prompt, label_texts(args.dataset, args.label_style))
    in_channels = next(iter(windows.values()))[0].shape[-1]

    summary = {"args": vars(args), "run_label": run_label, "timestamp": timestamp,
               "class_names": DATASETS[args.dataset][1], "n_folds": len(splits), "benchmark": None, "folds": []}
    if args.benchmark:
        model = build_model(in_channels, vars(args), args.device, hf_token)
        summary["benchmark"] = b = benchmark_model(model, prompts, in_channels, args.win, args.device, args.score_reduction)
        del model
        torch.cuda.empty_cache()
        print(f"Params {b['total_params']:,} (trainable {b['trainable_params']:,}) | encoder {b['encoder_ms_mean']:.2f} ms | "
              f"TTFT {b['ttft_ms_mean']:.2f} ms | TTPT {b['ttpt_ms_mean']:.2f} ms")

    for fold in folds:
        train_subjects, test_subjects = splits[fold - 1]
        set_seed(args.seed + fold)
        summary["folds"].append(run_fold(args, fold, train_subjects, test_subjects, windows, prompts, out_prefix, hf_token))
        torch.cuda.empty_cache()
        summary["aggregate"] = aggregate(summary["folds"])
        save_results(summary, out_prefix)

    agg = summary["aggregate"]
    print(f"\nAccuracy {agg['acc']['mean']:.4f} ± {agg['acc']['std']:.4f} | macro F1 {agg['macro_f1']['mean']:.4f} ± "
          f"{agg['macro_f1']['std']:.4f} over {len(summary['folds'])} folds\nReport: {out_prefix}_report.txt")


if __name__ == "__main__":
    main()
