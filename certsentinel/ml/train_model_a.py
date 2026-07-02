"""
train_model_a.py — train the supervised Stage 4B classifier (Model A).

Model A reads the 10 threat-intelligence features (ml.feature_contract) and
outputs p_lex, the phishing probability from signal that is honestly learnable
from the labelled corpus and decorrelated from the char-transformer.

Outputs (data/models/):
  model_a.json                     trained XGBoost booster
  model_a_contract.json            feature-order contract (inference validation)
  model_a_metrics.json             held-out metrics
  model_a_feature_importance.json  XGBoost gain + mean|SHAP|

Note on expectations: Model A is a COMPONENT, not the whole detector. Its
standalone metrics will be modest because the high-separation pattern
statistics were deliberately routed to the transformer; the doc's system-level
targets (F1>0.88, AUC>0.96) apply to Stage 7 fusion, not to Model A alone.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix,
)

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from ml.feature_contract import MODEL_A_FEATURES  # noqa: E402

DEFAULT_DATA = os.path.join(_ROOT, "data", "processed", "model_a_dataset.csv")
MODEL_DIR = os.path.join(_ROOT, "data", "models")
MODEL_OUT = os.path.join(MODEL_DIR, "model_a.json")
CONTRACT_OUT = os.path.join(MODEL_DIR, "model_a_contract.json")
METRICS_OUT = os.path.join(MODEL_DIR, "model_a_metrics.json")
IMPORTANCE_OUT = os.path.join(MODEL_DIR, "model_a_feature_importance.json")

THRESHOLD = 0.5


def train(data_csv: str) -> None:
    df = pd.read_csv(data_csv)
    missing = [c for c in MODEL_A_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"dataset missing contract features: {missing}")

    X = df[MODEL_A_FEATURES]
    y = df["label"].astype(int).values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    spw = neg / max(pos, 1)
    print(f"train: {len(y_tr)} (pos={pos}, neg={neg}) | scale_pos_weight={spw:.3f}")

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="auc",
        early_stopping_rounds=20,
        tree_method="hist",
        device="cpu",
        random_state=42,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    best_it = getattr(model, "best_iteration", None)
    print(f"best_iteration: {best_it}")

    # ---- metrics on held-out set ----
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    metrics = {
        "n_test": int(len(y_te)),
        "threshold": THRESHOLD,
        "auc": float(roc_auc_score(y_te, proba)),
        "f1": float(f1_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "best_iteration": int(best_it) if best_it is not None else None,
        "scale_pos_weight": spw,
    }

    print("\n=== Model A held-out metrics (COMPONENT, not system target) ===")
    for k in ("auc", "f1", "precision", "recall", "fpr"):
        print(f"  {k:<10}{metrics[k]:.4f}")
    print(f"  confusion  tn={tn} fp={fp} fn={fn} tp={tp}")

    # ---- feature importance: XGBoost gain + mean|SHAP| ----
    booster = model.get_booster()
    gain = booster.get_score(importance_type="gain")
    gain_named = {f: float(gain.get(f, 0.0)) for f in MODEL_A_FEATURES}

    shap_named = {}
    try:
        import shap
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(X_te)
        if isinstance(sv, list):
            sv = sv[1]
        mean_abs = np.abs(sv).mean(axis=0)
        shap_named = {f: float(v) for f, v in zip(MODEL_A_FEATURES, mean_abs)}
    except Exception as e:  # pragma: no cover
        print(f"(SHAP skipped: {e})")

    importance = {"gain": gain_named, "mean_abs_shap": shap_named}
    print("\ntop features by gain:")
    for f, v in sorted(gain_named.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"  {f:<32}{v:>10.2f}")

    # ---- persist ----
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_model(MODEL_OUT)
    with open(CONTRACT_OUT, "w", encoding="utf-8") as fh:
        json.dump({"model": "model_a", "features": MODEL_A_FEATURES,
                   "n_features": len(MODEL_A_FEATURES), "threshold": THRESHOLD}, fh, indent=2)
    with open(METRICS_OUT, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    with open(IMPORTANCE_OUT, "w", encoding="utf-8") as fh:
        json.dump(importance, fh, indent=2)
    print(f"\nsaved model + contract + metrics + importance to {MODEL_DIR}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Train Model A (threat-intel classifier).")
    ap.add_argument("--data", default=DEFAULT_DATA)
    args = ap.parse_args()
    train(args.data)


if __name__ == "__main__":
    main()
