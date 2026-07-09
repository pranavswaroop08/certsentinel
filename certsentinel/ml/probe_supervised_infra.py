"""
probe_supervised_infra.py — upper-bound probe: what does keeping the infra
side UNSUPERVISED cost?

Model B scores the 9 cert/graph features as an unsupervised anomaly (s_infra),
by design — the Stage 4B rationale is that the labelled corpus has those
features frozen at defaults, so nothing supervised can be learned there, and on
the live stream there are no labels at all. But the aliveness-matched fusion
eval set DOES carry labels alongside those same 9 features. That lets us measure
the gap: train a supervised classifier on the 9 features and compare its
held-out AUC to s_infra's on the identical split.

Method (apples-to-apples with ml/measure_fusion.py):
  * Same features (feature_contract.MODEL_B_FEATURES), same log1p transform Model
    B applies to the heavy-tailed graph counts.
  * Same stratified calibration/held-out split (seed 42, 50/50). Supervised
    models train on the calibration half ONLY; everything is reported on the
    held-out half.
  * Baselines: s_infra (unsupervised, as fusion consumes it) on the same held-out
    rows; each single feature's AUC.
  * Supervised: L2 logistic regression (linear) and a random forest (captures
    the multivariate interactions IsolationForest is supposed to find).

Caveat carried, not hidden: two of the nine features (graph_component_size,
asn_domain_count) are run-scale — their discriminativeness on THIS one collection
may not transfer to a differently-sized run. The probe measures in-set headroom;
it is an upper bound on what a supervised infra head could contribute, not a
generalization guarantee. That is exactly why Model B stays unsupervised in
production; this script quantifies the price of that decision on measurable data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from ml.feature_contract import MODEL_B_FEATURES, MODEL_B_LOG_FEATURES  # noqa: E402
from ml.predict_live import predict as predict_ab  # noqa: E402


def _transform(X: pd.DataFrame) -> pd.DataFrame:
    """log1p the heavy-tailed graph features — identical to Model B's transform,
    so the supervised model sees the same feature scale the anomaly model does."""
    out = X.copy()
    for c in MODEL_B_LOG_FEATURES:
        if c in out.columns:
            out[c] = np.log1p(out[c].clip(lower=0))
    return out


def _auc_pr(y, s) -> tuple[float, float]:
    return (float(roc_auc_score(y, s)), float(average_precision_score(y, s)))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Supervised vs unsupervised infra-signal probe.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "processed", "fusion_eval_multimodal.csv"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calib-frac", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "processed", "infra_probe.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    y = df["label"].astype(int).to_numpy()
    print(f"Loaded {len(df):,} domains ({int(y.sum())} phishing / {int((y == 0).sum())} benign)")

    # Features (transformed), median-imputed for the linear model.
    X = _transform(df[MODEL_B_FEATURES].apply(pd.to_numeric, errors="coerce"))
    X = X.fillna(X.median())

    # s_infra exactly as fusion consumes it (recalibrated over the full set).
    print("Scoring Model B s_infra (unsupervised baseline) ...")
    s_infra = predict_ab(df, explain=False)["s_infra"].to_numpy()

    # Same split as measure_fusion.
    idx = np.arange(len(df))
    cal_i, ho_i = train_test_split(idx, test_size=1 - args.calib_frac,
                                   stratify=y, random_state=args.seed)
    yc, yh = y[cal_i], y[ho_i]
    Xc, Xh = X.iloc[cal_i], X.iloc[ho_i]
    print(f"Split -> train(calib) {len(cal_i)} | held-out {len(ho_i)}\n")

    results: dict = {"n_total": int(len(df)), "n_phish": int(y.sum()),
                     "seed": args.seed, "held_out": {}}

    # ---- unsupervised baseline on held-out ----
    hb_auc, hb_pr = _auc_pr(yh, s_infra[ho_i])
    results["held_out"]["s_infra_unsupervised"] = {"roc_auc": round(hb_auc, 4), "pr_auc": round(hb_pr, 4)}

    # ---- supervised models (train on calib, report held-out) ----
    models = {
        "logreg_l2": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)),
        "random_forest": RandomForestClassifier(n_estimators=400, random_state=args.seed, n_jobs=-1),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    for name, model in models.items():
        cv_auc = cross_val_score(model, Xc, yc, cv=cv, scoring="roc_auc")
        model.fit(Xc, yc)
        proba = model.predict_proba(Xh)[:, 1]
        auc, pr = _auc_pr(yh, proba)
        results["held_out"][name] = {
            "roc_auc": round(auc, 4), "pr_auc": round(pr, 4),
            "cv_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_auc_std": round(float(cv_auc.std()), 4),
        }

    # ---- run-scale ablation: does the supervised win survive without the two
    #      collection-size-dependent features? (the audit caveat, made rigorous) ----
    RUN_SCALE = ["graph_component_size", "asn_domain_count"]
    per_domain = [c for c in MODEL_B_FEATURES if c not in RUN_SCALE]
    Xc7, Xh7 = Xc[per_domain], Xh[per_domain]
    ablation = {}
    for name, model in {
        "logreg_l2": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=400, random_state=args.seed, n_jobs=-1),
    }.items():
        model.fit(Xc7, yc)
        auc, pr = _auc_pr(yh, model.predict_proba(Xh7)[:, 1])
        ablation[name] = {"roc_auc": round(auc, 4), "pr_auc": round(pr, 4)}
    results["held_out_per_domain_only"] = {"features_dropped": RUN_SCALE, **ablation}

    # ---- per-feature single-feature AUC (held-out) ----
    single = {}
    for c in MODEL_B_FEATURES:
        a = roc_auc_score(yh, Xh[c])
        single[c] = round(float(max(a, 1 - a)), 4)
    results["single_feature_auc_heldout"] = dict(sorted(single.items(), key=lambda kv: -kv[1]))

    # ---- random-forest importances ----
    rf = models["random_forest"]
    results["rf_importances"] = dict(sorted(
        {c: round(float(v), 4) for c, v in zip(MODEL_B_FEATURES, rf.feature_importances_)}.items(),
        key=lambda kv: -kv[1]))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ---- console summary ----
    ho = results["held_out"]
    print("=== Held-out AUC: supervised vs unsupervised (same 9 infra features) ===")
    base = ho["s_infra_unsupervised"]["roc_auc"]
    print(f"  s_infra (unsupervised, as fused) : ROC {base:.4f}  PR {ho['s_infra_unsupervised']['pr_auc']:.4f}")
    for name in ("logreg_l2", "random_forest"):
        m = ho[name]
        delta = m["roc_auc"] - base
        print(f"  {name:24s}         : ROC {m['roc_auc']:.4f}  PR {m['pr_auc']:.4f}  "
              f"(cv {m['cv_auc_mean']:.3f}±{m['cv_auc_std']:.3f})  Δvs s_infra {delta:+.4f}")

    print("\n--- single-feature AUC (held-out, top 5) ---")
    for c, a in list(results["single_feature_auc_heldout"].items())[:5]:
        print(f"  {c:26s} {a:.4f}")

    print("\n--- random-forest importances (top 5) ---")
    for c, v in list(results["rf_importances"].items())[:5]:
        print(f"  {c:26s} {v:.4f}")

    pdo = results["held_out_per_domain_only"]
    best_pd = max(pdo[n]["roc_auc"] for n in ("logreg_l2", "random_forest"))
    print(f"\n--- run-scale ablation (drop {RUN_SCALE}) ---")
    print(f"  per-domain-only supervised ROC {best_pd:.4f}  (full 9-feat {max(ho[n]['roc_auc'] for n in ('logreg_l2','random_forest')):.4f})")

    best = max(ho[n]["roc_auc"] for n in ("logreg_l2", "random_forest"))
    print(f"\nVERDICT: supervised infra head reaches ROC {best:.4f} vs unsupervised {base:.4f} "
          f"(+{best - base:.4f} full; +{best_pd - base:.4f} using per-domain features only). "
          + ("Advantage survives the run-scale ablation — a supervised infra head is worth adding to fusion."
             if best_pd - base > 0.03 else
             "Advantage collapses once run-scale features are dropped — likely won't generalize."))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
