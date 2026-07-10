"""
train_baseline.py — train the URLNet-style char-CNN baseline on a chosen
corpus-control level.

Training protocol is IDENTICAL to models/train.py (AdamW 3e-4, cosine with
500-step warmup, batch 256, up to 20 epochs, early stop on val AUC patience 4,
seed-42 80/10/10 split, checkpoint on best val AUC). Holding the protocol,
tokenizer, and data fixed means CNN-vs-transformer differences isolate
architecture, and naive-vs-tld differences isolate dataset construction.

Usage:
    python models/train_baseline.py --level naive
    python models/train_baseline.py --level tld

Outputs:
    models/best_char_cnn_{level}.pt
    data/models/char_cnn_{level}_metrics.json   (test-split metrics)
"""

import argparse
import json
import os

import torch
import torch.nn as nn
from torch.optim import AdamW

from dataset import get_dataloaders
from char_cnn_baseline import CharCNNBaseline
from train import (
    _select_device, get_cosine_schedule_with_warmup, run_epoch,
    LR, WEIGHT_DECAY, BATCH_SIZE, EPOCHS, EARLY_STOP_PATIENCE, WARMUP_STEPS,
)
import train as train_mod

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPORA = {
    "naive":   os.path.join(_ROOT, "data", "processed", "model_a_v2_naive_corpus.csv"),
    "tld":     os.path.join(_ROOT, "data", "processed", "model_a_v2_tld_corpus.csv"),
    "tld_len": os.path.join(_ROOT, "data", "processed", "model_a_v2_tld_len_corpus.csv"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train char-CNN baseline on a corpus level.")
    ap.add_argument("--level", choices=CORPORA, required=True)
    args = ap.parse_args()

    device = _select_device()
    # run_epoch reads the device off the train module's global.
    train_mod.DEVICE = device
    print(f"Device: {device}")

    checkpoint_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   f"best_char_cnn_{args.level}.pt")
    metrics_path = os.path.join(_ROOT, "data", "models",
                                f"char_cnn_{args.level}_metrics.json")

    train_loader, val_loader, test_loader = get_dataloaders(
        CORPORA[args.level], batch_size=BATCH_SIZE)

    model = CharCNNBaseline().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, WARMUP_STEPS, len(train_loader) * EPOCHS)

    best_val_auc = 0.0
    epochs_since_improve = 0
    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, scheduler)
        vl = run_epoch(model, val_loader, criterion)
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train AUC: {tr[1]:.4f}  F1: {tr[2]:.4f} | "
              f"Val AUC: {vl[1]:.4f}  F1: {vl[2]:.4f}  FPR: {vl[5]:.4f}")

        if vl[1] > best_val_auc:
            best_val_auc = vl[1]
            epochs_since_improve = 0
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"epoch": epoch, "model_state": cpu_state,
                        "val_auc": vl[1], "val_f1": vl[2], "level": args.level},
                       checkpoint_path)
            print(f"  saved checkpoint (val AUC: {vl[1]:.4f})")
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= EARLY_STOP_PATIENCE:
                print(f"  early stop (best val AUC {best_val_auc:.4f})")
                break

    print("\n--- Test set (best checkpoint) ---")
    ck = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ck["model_state"])
    model.to(device)
    ts = run_epoch(model, test_loader, criterion)
    print(f"Test AUC {ts[1]:.4f}  F1 {ts[2]:.4f}  Prec {ts[3]:.4f}  "
          f"Rec {ts[4]:.4f}  FPR {ts[5]:.4f}")

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"level": args.level, "corpus": os.path.basename(CORPORA[args.level]),
                   "architecture": "urlnet_char_cnn",
                   "best_val_auc": round(float(best_val_auc), 4),
                   "test": {"auc": round(float(ts[1]), 4), "f1": round(float(ts[2]), 4),
                            "precision": round(float(ts[3]), 4),
                            "recall": round(float(ts[4]), 4), "fpr": round(float(ts[5]), 4)},
                   "checkpoint": os.path.basename(checkpoint_path)}, f, indent=2)
    print(f"Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
