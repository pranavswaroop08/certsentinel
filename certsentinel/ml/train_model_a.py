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

THRESHOLD = 0.5


def _paths(tag: str) -> dict:
    suffix = f"_{tag}" if tag else ""
    return {
        "model": os.path.join(MODEL_DIR, f"model_a{suffix}.json"),
        "contract": os.path.join(MODEL_DIR, f"model_a{suffix}_contract.json"),
        "metrics": os.path.join(MODEL_DIR, f"model_a{suffix}_metrics.json"),
        "importance": os.path.join(MODEL_DIR, f"model_a{suffix}_feature_importance.json"),
    }


def train(data_csv: str, drop_features: list[str] | None = None, tag: str = "",
          seed: int = 42) -> dict:
    """Train Model A; returns the held-out metrics dict. `seed` drives both
    the train/test split and the XGBoost RNG (default 42 = the frozen
    artifacts; other seeds are for the seed-variance report)."""
    drop_features = drop_features or []
    features = [f for f in MODEL_A_FEATURES if f not in drop_features]
    df = pd.read_csv(data_csv)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"dataset missing contract features: {missing}")
    if drop_features:
        print(f"ABLATION: dropping {drop_features} -> {len(features)} features")

    X = df[features]
    y = df["label"].astype(int).values
    # carry domain so we can evaluate on same-TLD (.com-only) test subset
    dom = df["domain"].astype(str) if "domain" in df.columns else pd.Series([""] * len(df))

    X_tr, X_te, y_tr, y_te, _, dom_te = train_test_split(
        X, y, dom, test_size=0.2, random_state=seed, stratify=y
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
        random_state=seed,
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
        "seed": seed,
        "auc": float(roc_auc_score(y_te, proba)),
        "f1": float(f1_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "best_iteration": int(best_it) if best_it is not None else None,
        "scale_pos_weight": spw,
    }

    # same-TLD (.com-only) test subset: with TLD held constant, any accuracy
    # here MUST come from non-TLD (content) features — the honest-case metric.
    com_mask = dom_te.str.endswith(".com").to_numpy()
    if com_mask.sum() > 20:
        cp, cy = proba[com_mask], y_te[com_mask]
        metrics["com_only"] = {
            "n": int(com_mask.sum()),
            "auc": float(roc_auc_score(cy, cp)) if len(set(cy)) > 1 else None,
            "f1": float(f1_score(cy, (cp >= THRESHOLD).astype(int))),
        }

    print("\n=== Model A held-out metrics (COMPONENT, not system target) ===")
    for k in ("auc", "f1", "precision", "recall", "fpr"):
        print(f"  {k:<10}{metrics[k]:.4f}")
    print(f"  confusion  tn={tn} fp={fp} fn={fn} tp={tp}")
    if "com_only" in metrics:
        c = metrics["com_only"]
        print(f"  .com-only  n={c['n']}  auc={c['auc']:.4f}  f1={c['f1']:.4f}  "
              f"(TLD held constant -> content-driven)")

    # ---- feature importance: XGBoost gain + mean|SHAP| ----
    booster = model.get_booster()
    gain = booster.get_score(importance_type="gain")
    total_gain = sum(gain.values()) or 1.0
    gain_named = {f: float(gain.get(f, 0.0)) for f in features}

    shap_named = {}
    try:
        import shap
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(X_te)
        if isinstance(sv, list):
            sv = sv[1]
        mean_abs = np.abs(sv).mean(axis=0)
        shap_named = {f: float(v) for f, v in zip(features, mean_abs)}
    except Exception as e:  # pragma: no cover
        print(f"(SHAP skipped: {e})")

    tld_gain_pct = 100.0 * sum(gain.get(f, 0.0) for f in ("tld_risk_score", "tld_category")) / total_gain
    importance = {"gain": gain_named, "mean_abs_shap": shap_named,
                  "tld_gain_pct": tld_gain_pct}
    print(f"\nTLD share of gain: {tld_gain_pct:.1f}%  (naive corpus was ~62%)")
    print("top features by gain:")
    for f, v in sorted(gain_named.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"  {f:<32}{v:>10.2f}  ({100*v/total_gain:4.1f}%)")

    # ---- persist ----
    paths = _paths(tag)
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_model(paths["model"])
    with open(paths["contract"], "w", encoding="utf-8") as fh:
        json.dump({"model": f"model_a{('_'+tag) if tag else ''}", "features": features,
                   "n_features": len(features), "threshold": THRESHOLD,
                   "dropped_features": drop_features}, fh, indent=2)
    with open(paths["metrics"], "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    with open(paths["importance"], "w", encoding="utf-8") as fh:
        json.dump(importance, fh, indent=2)
    print(f"\nsaved model + contract + metrics + importance to {MODEL_DIR} (tag='{tag or 'default'}')")
    return metrics


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Train Model A (threat-intel classifier).")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--drop-features", default="", help="comma-separated features to ablate")
    ap.add_argument("--tag", default="", help="suffix for output artifacts (e.g. matched, ablation)")
    ap.add_argument("--seed", type=int, default=42,
                    help="train/test split + XGBoost seed (42 = frozen artifacts)")
    args = ap.parse_args()
    drop = [f.strip() for f in args.drop_features.split(",") if f.strip()]
    train(args.data, drop_features=drop, tag=args.tag, seed=args.seed)


if __name__ == "__main__":
    main()
