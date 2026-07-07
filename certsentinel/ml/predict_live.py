"""
predict_live.py — Stage 4B combiner / live inference.

Emits a single infra_score per domain from the two-model split:

    infra_score = alpha * p_lex + (1 - alpha) * s_infra          (alpha = 0.7)

  * p_lex   — Model A (supervised threat-intel classifier). Each live host is
              first reduced to its registrable domain via the SHARED
              ml.build_model_a_corpus_v2.to_registrable (the exact function
              the v2 corpus was built with), THEN the 10 features are
              recomputed via features.feature_builder.build_model_a_features.
              Both the normalization and the featurization are byte-identical
              to training, so the string the model scores matches what it
              learned on (no raw-hostname vs registrable skew).
  * s_infra — Model B (unsupervised cert/graph anomaly) over the 9 live
              cert/graph columns. Batches >= 200 rows are self-calibrated
              (anomaly within the batch population); smaller batches score
              against the stored live baseline and are only meaningful when
              drawn from the same stream it was fit on (model_b_anomaly.py).

For each domain it also emits explanations consistent across both models:
Model A SHAP top-3 signed contributions, and Model B top per-feature z-scores.
Fails loudly on schema drift; applies no silent backfill.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from features.feature_builder import build_model_a_features  # noqa: E402
from ml.feature_contract import MODEL_A_FEATURES, MODEL_B_FEATURES  # noqa: E402
from ml.model_b_anomaly import ModelB  # noqa: E402
from ml.build_model_a_corpus_v2 import to_registrable  # noqa: E402

MODEL_DIR = os.path.join(_ROOT, "data", "models")

# Canonical Model A variant used for inference. "v2_tld" is the
# string-normalized, confound-controlled model: both the source-format
# artifact (URL-derived hostnames vs bare registrables) and the TLD shortcut
# are removed, so its accuracy (AUC ~0.70; ~0.62 with length also matched in
# the v2_tld_len variant) is the honest, defensible number rather than a
# measurement of preprocessing. It trains on REGISTRABLE domains, so inference
# must normalize each live host to its registrable first (see predict()).
# Override with env MODEL_A_TAG ("v2_tld_len" for the conservative floor,
# "matched" for the deprecated format-inflated v1 model) if needed.
MODEL_A_TAG = os.environ.get("MODEL_A_TAG", "v2_tld")
_suffix = f"_{MODEL_A_TAG}" if MODEL_A_TAG else ""
MODEL_A_PATH = os.path.join(MODEL_DIR, f"model_a{_suffix}.json")
MODEL_A_CONTRACT = os.path.join(MODEL_DIR, f"model_a{_suffix}_contract.json")

DEFAULT_ALPHA = 0.7


def _load_model_a() -> xgb.Booster:
    with open(MODEL_A_CONTRACT, encoding="utf-8") as fh:
        contract = json.load(fh)
    if contract["features"] != MODEL_A_FEATURES:
        raise ValueError(
            "Model A contract drift: saved feature order != feature_contract."
            f"\n saved: {contract['features']}\n code:  {MODEL_A_FEATURES}"
        )
    booster = xgb.Booster()
    booster.load_model(MODEL_A_PATH)
    return booster


def predict(df: pd.DataFrame, alpha: float = DEFAULT_ALPHA, explain: bool = True) -> pd.DataFrame:
    if "domain" not in df.columns:
        raise ValueError("input must contain a 'domain' column")
    missing_b = [c for c in MODEL_B_FEATURES if c not in df.columns]
    if missing_b:
        raise ValueError(f"input missing Model B cert/graph columns: {missing_b}")

    domains = df["domain"].astype(str)

    # ---- Model A: normalize host -> registrable, then featurize + predict ----
    # v2 models train on registrable domains, so we must reduce each live host
    # the same way before featurizing. Fall back to the stripped host if a host
    # has no registrable (raw IP, single-label) so we never crash / skip a row.
    registrable = domains.map(lambda h: to_registrable(h) or h.strip().lower())
    A = registrable.apply(build_model_a_features).apply(pd.Series)[MODEL_A_FEATURES]
    booster = _load_model_a()
    dmat = xgb.DMatrix(A.to_numpy(), feature_names=MODEL_A_FEATURES)
    p_lex = booster.predict(dmat)  # binary:logistic -> P(phishing)

    # ---- Model B: s_infra ----
    mb = ModelB.load(MODEL_DIR)
    b_scored = mb.score(df)
    s_infra = b_scored["s_infra"].to_numpy()

    infra_score = alpha * p_lex + (1.0 - alpha) * s_infra

    out = pd.DataFrame({
        "domain": domains.values,
        "registrable": registrable.values,  # what Model A actually scored
        "p_lex": np.round(p_lex, 4),
        "s_infra": np.round(s_infra, 4),
        "infra_score": np.round(infra_score, 4),
        "model_b_method": b_scored["method"].values,
        "model_b_reasons": b_scored["reasons"].values,
    })

    if explain:
        out["model_a_reasons"] = _model_a_reasons(booster, A)

    return out


def _model_a_reasons(booster: xgb.Booster, A: pd.DataFrame) -> list:
    """Top-3 signed SHAP contributions per row for Model A."""
    try:
        import shap
        expl = shap.TreeExplainer(booster)
        sv = expl.shap_values(A)
        if isinstance(sv, list):
            sv = sv[1]
        reasons = []
        for i in range(sv.shape[0]):
            order = np.argsort(-np.abs(sv[i]))[:3]
            reasons.append([
                {"feature": MODEL_A_FEATURES[j], "shap": round(float(sv[i, j]), 3)}
                for j in order if abs(sv[i, j]) > 1e-6
            ])
        return reasons
    except Exception as e:  # pragma: no cover
        return [f"(shap unavailable: {e})"] * len(A)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Stage 4B combiner: emit infra_score per domain.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "raw", "ct_live_features.csv"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "processed", "infra_scores.csv"))
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--no-explain", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    print(f"scoring {len(df)} domains | alpha={args.alpha} (infra = {args.alpha}*p_lex + {1-args.alpha:.1f}*s_infra)")
    scored = predict(df, alpha=args.alpha, explain=not args.no_explain)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # serialise reason lists as JSON strings for CSV
    to_write = scored.copy()
    for col in ("model_b_reasons", "model_a_reasons"):
        if col in to_write.columns:
            to_write[col] = to_write[col].apply(lambda v: json.dumps(v, ensure_ascii=False))
    to_write.to_csv(args.out, index=False)
    print(f"wrote {args.out}")

    s = scored["infra_score"]
    print(f"\ninfra_score: min={s.min():.3f} median={s.median():.3f} "
          f"p90={s.quantile(0.9):.3f} p99={s.quantile(0.99):.3f} max={s.max():.3f}")
    corr = scored[["p_lex", "s_infra"]].corr().iloc[0, 1]
    print(f"corr(p_lex, s_infra) = {corr:.3f}  (low = the two models are decorrelated, as intended)")

    top = scored.sort_values("infra_score", ascending=False).head(8)
    print("\ntop-8 by infra_score:")
    for _, r in top.iterrows():
        print(f"  infra={r['infra_score']:.3f}  p_lex={r['p_lex']:.3f}  s_infra={r['s_infra']:.3f}  {str(r['domain'])[:42]}")


if __name__ == "__main__":
    main()
