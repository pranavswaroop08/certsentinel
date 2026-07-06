"""
Training loop for CharTransformer — phishing domain classifier.

Config (from CertSentinel architecture spec):
    Optimizer  : AdamW (lr=3e-4, weight_decay=0.01)
    Scheduler  : Cosine decay with linear warmup (500 steps)
    Batch size : 256
    Epochs     : 20
    Loss       : BCEWithLogitsLoss

Metrics tracked per epoch:
    loss, F1, precision, recall, FPR (false positive rate)

Best checkpoint saved by val F1.
"""

import os
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

from dataset import get_dataloaders
from char_transformer_smoketest import CharTransformer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Frozen, string-normalized v2 corpus (registrable domains, TLD-matched).
# NOT data/raw/domains_balanced.csv — that file carries the source-format
# artifact (benign mean len 12.3 vs phishing 27.2), which a char model would
# trivially learn as "long -> phishing" and then collapse in production. The
# v2 corpus reduces both classes to the registrable so the transformer has to
# learn sequence structure, not string length. See ml/build_model_a_corpus_v2.
CSV_PATH    = r"C:\Users\Naveen\Documents\pes\ccncs\implementation\certsentinel\data\processed\model_a_v2_tld_corpus.csv"
CHECKPOINT  = "best_char_transformer_v2_tld.pt"

LR           = 3e-4
WEIGHT_DECAY = 0.01
BATCH_SIZE   = 256
EPOCHS       = 20
WARMUP_STEPS = 500
THRESHOLD    = 0.5   # sigmoid threshold for binary prediction

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Scheduler: linear warmup → cosine decay
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    """
    Linear warmup for warmup_steps, then cosine decay to 0.
    Standard schedule for transformer training.
    """
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)   # linear warmup
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))  # cosine decay

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(all_labels, all_preds):
    """
    Compute F1, precision, recall, and FPR from flat lists of labels and predictions.
    FPR = FP / (FP + TN)  — fraction of benign domains flagged as phishing.
    """
    f1        = f1_score(all_labels, all_preds, zero_division=0)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall    = recall_score(all_labels, all_preds, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return f1, precision, recall, fpr


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None, scheduler=None):
    """
    Run one pass over the data.
    If optimizer is provided → training mode.
    If optimizer is None     → eval mode (no gradients).
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss  = 0.0
    all_labels  = []
    all_preds   = []

    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for input_ids, attention_mask, labels in loader:
            input_ids      = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            labels         = labels.to(DEVICE)

            logits = model(input_ids, attention_mask)   # [B, 1]
            loss   = criterion(logits.squeeze(-1), labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # gradient clipping
                optimizer.step()
                scheduler.step()

            total_loss += loss.item()

            probs = torch.sigmoid(logits.squeeze(-1))
            preds = (probs >= THRESHOLD).long().cpu().tolist()
            all_labels.extend(labels.long().cpu().tolist())
            all_preds.extend(preds)

    avg_loss              = total_loss / len(loader)
    f1, prec, rec, fpr    = compute_metrics(all_labels, all_preds)

    return avg_loss, f1, prec, rec, fpr


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train():
    print(f"Device: {DEVICE}\n")

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(CSV_PATH, batch_size=BATCH_SIZE)

    # Model
    model = CharTransformer().to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}\n")

    # Loss — no sigmoid in model, BCEWithLogitsLoss handles it numerically
    criterion = nn.BCEWithLogitsLoss()

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Scheduler — total steps = steps_per_epoch × epochs
    total_steps = len(train_loader) * EPOCHS
    scheduler   = get_cosine_schedule_with_warmup(optimizer, WARMUP_STEPS, total_steps)

    print(f"Total training steps : {total_steps}")
    print(f"Warmup steps         : {WARMUP_STEPS}")
    print(f"Steps per epoch      : {len(train_loader)}\n")

    best_val_f1 = 0.0

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_f1, train_prec, train_rec, train_fpr = run_epoch(
            model, train_loader, criterion, optimizer, scheduler
        )

        val_loss, val_f1, val_prec, val_rec, val_fpr = run_epoch(
            model, val_loader, criterion
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f}  F1: {train_f1:.4f}  FPR: {train_fpr:.4f} | "
            f"Val   loss: {val_loss:.4f}  F1: {val_f1:.4f}  FPR: {val_fpr:.4f}"
        )

        # Save best checkpoint by val F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_f1":      val_f1,
                "val_fpr":     val_fpr,
            }, CHECKPOINT)
            print(f"  ✓ Saved checkpoint (val F1: {val_f1:.4f})")

    # ---------------------------------------------------------------------------
    # Final evaluation on test set using best checkpoint
    # ---------------------------------------------------------------------------
    print("\n--- Test set evaluation (best checkpoint) ---")
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])

    test_loss, test_f1, test_prec, test_rec, test_fpr = run_epoch(
        model, test_loader, criterion
    )

    print(f"Test loss      : {test_loss:.4f}")
    print(f"Test F1        : {test_f1:.4f}")
    print(f"Test Precision : {test_prec:.4f}")
    print(f"Test Recall    : {test_rec:.4f}")
    print(f"Test FPR       : {test_fpr:.4f}  (target < 0.02)")


if __name__ == "__main__":
    train()