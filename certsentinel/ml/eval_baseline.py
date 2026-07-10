"""
eval_baseline.py — score the URLNet-style char-CNN baseline on the
aliveness-matched fusion eval set (the prior-work comparison, paper item #2).

Loads each trained char-CNN checkpoint (one per corpus-control level it was
trained on) and evaluates on the SAME eval rows, positives subsets, and
bootstrap-CI machinery as the fusion measurement. The transformer's lexical
score is computed on identical rows for the head-to-head.

The table this produces is the prior-work argument:
  * cnn(naive)  test-split AUC is the "published-style" number (its own
    metrics JSON, naive corpus) — high because the corpus is confounded.
  * cnn(naive)  on the aliveness-matched set — the same model, honestly
    evaluated; the drop is what naive-sampling papers over-report.
  * cnn(tld)    on the aliveness-matched set vs our CharTransformer — the
    architecture comparison once training data is honest.

Usage:
    python ml/eval_baseline.py                # evaluates all found checkpoints
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "models"))

from ml.predict_live import predict as predict_ab  # noqa: E402
from ml.predict_live import transformer_scores, DEFAULT_CHECKPOINT  # noqa: E402
from ml.measure_fusion import bootstrap_ci  # noqa: E402
from char_cnn_baseline import CharCNNBaseline  # noqa: E402
from tokenizer import tokenize, PAD_ID  # noqa: E402

LEVELS = ["naive", "tld", "tld_len"]


def cnn_scores(registrables: pd.Series, checkpoint: str,
               batch_size: int = 512) -> np.ndarray:
    """Sigmoid scores from a char-CNN checkpoint. CPU inference (n is small)."""
    ck = torch.load(checkpoint, map_location="cpu")
    model = CharCNNBaseline()
    model.load_state_dict(ck["model_state"])
    model.eval()
    out = []
    domains = registrables.astype(str).tolist()
    with torch.no_grad():
        for i in range(0, len(domains), batch_size):
            ids = torch.tensor([tokenize(d) for d in domains[i:i + batch_size]],
                               dtype=torch.long)
            mask = ids != PAD_ID
            out.append(torch.sigmoid(model(ids, mask).squeeze(-1)))
    return torch.cat(out).numpy()


def _block(y, s, n_boot, seed) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "roc_auc_ci95": bootstrap_ci(y, s, roc_auc_score, n_boot, seed),
        "pr_auc": round(float(average_precision_score(y, s)), 4),
        "n": int(len(y)), "n_pos": int(np.sum(y)),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Char-CNN baseline on the fusion eval set.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "processed", "fusion_eval_multimodal.csv"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "processed", "baseline_comparison.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    y = df["label"].astype(int).to_numpy()
    print(f"Loaded {len(df):,} domains ({int(y.sum())} phishing / {int((y == 0).sum())} benign)")

    # Registrables via the production path (identical rows for every model).
    reg = predict_ab(df, explain=False)["registrable"]
    op_mask = (df["source"].to_numpy() == "openphish") | (y == 0)

    results: dict = {"n_total": int(len(df)), "n_phish": int(y.sum()), "models": {}}

    # Our transformer, same rows (reference point).
    print("Scoring CharTransformer (reference) ...")
    lex = transformer_scores(reg, DEFAULT_CHECKPOINT)
    results["models"]["char_transformer_tld"] = {
        "mixed": _block(y, lex, args.n_boot, args.seed),
        "openphish_only": _block(y[op_mask], lex[op_mask], args.n_boot, args.seed),
    }

    # Each trained CNN checkpoint found on disk.
    for level in LEVELS:
        ckpt = os.path.join(_ROOT, "models", f"best_char_cnn_{level}.pt")
        mjson = os.path.join(_ROOT, "data", "models", f"char_cnn_{level}_metrics.json")
        if not os.path.exists(ckpt):
            continue
        print(f"Scoring char-CNN ({level}-trained) ...")
        s = cnn_scores(reg, ckpt)
        block = {
            "mixed": _block(y, s, args.n_boot, args.seed),
            "openphish_only": _block(y[op_mask], s[op_mask], args.n_boot, args.seed),
        }
        if os.path.exists(mjson):
            with open(mjson, encoding="utf-8") as f:
                block["own_test_split"] = json.load(f)["test"]
        results["models"][f"char_cnn_{level}"] = block

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ---- console table ------------------------------------------------------
    print(f"\n=== Aliveness-matched eval set (mixed / OpenPhish-only ROC-AUC) ===")
    print(f"{'model':28s} {'own-test':>9s} {'mixed':>8s} {'CI95':>17s} {'openphish':>10s}")
    for name, m in results["models"].items():
        own = m.get("own_test_split", {}).get("auc")
        ci = m["mixed"]["roc_auc_ci95"]
        print(f"{name:28s} {own if own is not None else '   -':>9} "
              f"{m['mixed']['roc_auc']:8.4f} [{ci[0]:.3f}, {ci[1]:.3f}] "
              f"{m['openphish_only']['roc_auc']:10.4f}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
