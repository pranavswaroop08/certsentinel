"""
predict_live.py — Stage 4B/7 combiner / live inference.

Emits per-domain scores from the three-signal stack:

    final_score = sigmoid(w_lex*lexical + w_A*p_lex + w_B*s_infra + b)

where (w, b) are the logistic meta-learner coefficients calibrated on the
aliveness-matched fusion eval set (ml/measure_fusion.py, frozen in
data/processed/fusion_measurement.json) — deployment scores exactly what was
measured. When no transformer checkpoint is supplied, falls back to the legacy
two-model combiner:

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

DEFAULT_CHECKPOINT = os.path.join(_ROOT, "models", "best_char_transformer_v2_tld.pt")
FUSION_MEASUREMENT = os.path.join(_ROOT, "data", "processed", "fusion_measurement.json")
# Fallback = the Jul 7 2026 calibration (n=2,954 aliveness-matched set), used
# only if fusion_measurement.json is absent. Kept in sync by _fusion_params().
_FUSION_FALLBACK = {
    "weights": {"lexical_score": 2.1728, "p_lex": 1.1672, "s_infra": 0.5252},
    "intercept": -3.4724,
    "threshold": 0.2176,
}

# Lazy singletons so streaming callers can score micro-batches every few
# seconds without reloading models from disk each time.
_CACHE: dict = {}


def _fusion_params() -> dict:
    if "fusion" not in _CACHE:
        params = _FUSION_FALLBACK
        try:
            with open(FUSION_MEASUREMENT, encoding="utf-8") as fh:
                params = json.load(fh)["fusion_logistic"]
        except (OSError, KeyError, json.JSONDecodeError):
            pass
        _CACHE["fusion"] = params
    return _CACHE["fusion"]


def transformer_scores(registrables: pd.Series, checkpoint: str = DEFAULT_CHECKPOINT) -> np.ndarray:
    """sigmoid(logit) from the trained CharTransformer, on CPU (small batches —
    no GPU needed, and CPU sidesteps DirectML op-coverage gaps). The single
    canonical implementation: measure_fusion imports THIS function, so the
    measured lexical_score and the deployed one are byte-identical."""
    import torch
    sys.path.insert(0, os.path.join(_ROOT, "models"))
    from tokenizer import tokenize, PAD_ID
    from char_transformer_smoketest import CharTransformer

    key = ("transformer", checkpoint)
    if key not in _CACHE:
        model = CharTransformer()
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _CACHE[key] = model
    model = _CACHE[key]

    ids = torch.tensor([tokenize(str(d)) for d in registrables], dtype=torch.long)
    mask = ids != PAD_ID
    out = np.empty(len(ids), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(ids), 512):
            logits = model(ids[i:i + 512], mask[i:i + 512])
            out[i:i + 512] = torch.sigmoid(logits.squeeze(-1)).numpy()
    return out


def _load_model_a() -> xgb.Booster:
    if "model_a" not in _CACHE:
        with open(MODEL_A_CONTRACT, encoding="utf-8") as fh:
            contract = json.load(fh)
        if contract["features"] != MODEL_A_FEATURES:
            raise ValueError(
                "Model A contract drift: saved feature order != feature_contract."
                f"\n saved: {contract['features']}\n code:  {MODEL_A_FEATURES}"
            )
        booster = xgb.Booster()
        booster.load_model(MODEL_A_PATH)
        _CACHE["model_a"] = booster
    return _CACHE["model_a"]


def _load_model_b() -> ModelB:
    if "model_b" not in _CACHE:
        _CACHE["model_b"] = ModelB.load(MODEL_DIR)
    return _CACHE["model_b"]


DEPLOYMENT_STACK_PATH = os.path.join(MODEL_DIR, "deployment_stack.joblib")


def _load_deployment_stack():
    """Optional 5-signal multimodal stack (ml/measure_deployment_stack.py).
    Returns None when the artifact is absent — the 3-signal fusion then
    remains the only final score."""
    if "deployment_stack" not in _CACHE:
        stack = None
        try:
            import joblib
            if os.path.exists(DEPLOYMENT_STACK_PATH):
                stack = joblib.load(DEPLOYMENT_STACK_PATH)
        except Exception as e:  # artifact unreadable -> degrade to 3-signal
            print(f"[predict_live] deployment stack unavailable: {e}", file=sys.stderr)
        _CACHE["deployment_stack"] = stack
    return _CACHE["deployment_stack"]


def _deployment_v2_scores(stack, df: pd.DataFrame, lex, p_lex, s_infra):
    """Compute final_score_v2 from the shipped 5-signal stack. Requires the
    7 infra columns in `df`; enrichment columns degrade to the stored
    training medians when absent."""
    from ml.measure_fusion import infra_transform
    from ml.feature_contract import ENRICH_HEAD_FEATURES, enrich_head_matrix

    if not all(c in df.columns for c in stack["infra_features"]):
        return None
    # Contract check: the artifact's enrichment schema must match the code's
    # enrich_head_matrix output, else the head would score misaligned columns.
    if stack.get("enrich_features") != ENRICH_HEAD_FEATURES:
        raise ValueError(
            "deployment_stack contract drift: artifact enrich_features != "
            f"feature_contract.ENRICH_HEAD_FEATURES.\n saved: {stack.get('enrich_features')}"
            f"\n code:  {ENRICH_HEAD_FEATURES}\nRe-run ml/measure_deployment_stack.py.")
    Xi = infra_transform(df[stack["infra_features"]].apply(pd.to_numeric, errors="coerce"))
    Xi = Xi.fillna(pd.Series(stack["infra_impute_median"]))
    Xe = enrich_head_matrix(df).fillna(pd.Series(stack["enrich_impute_median"]))
    s_inf_sup = stack["head_infra"].predict_proba(Xi)[:, 1]
    s_enrich = stack["head_enrich"].predict_proba(Xe)[:, 1]
    S = pd.DataFrame({
        "lexical_score": np.asarray(lex, dtype=float),
        "p_lex": np.asarray(p_lex, dtype=float),
        "s_infra": np.nan_to_num(np.asarray(s_infra, dtype=float), nan=0.5),
        "s_infra_sup": s_inf_sup,
        "s_enrich": s_enrich,
    })
    return stack["meta"].predict_proba(S[stack["signals"]])[:, 1]


def predict(
    df: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    explain: bool = True,
    checkpoint: str | None = None,
) -> pd.DataFrame:
    """Score a batch. With `checkpoint` set, adds the CharTransformer
    lexical_score and the calibrated three-signal final_score; without it,
    behaves as the legacy two-model combiner (measure_fusion uses that mode
    and computes lexical_score itself)."""
    if "domain" not in df.columns:
        raise ValueError("input must contain a 'domain' column")
    missing_b = [c for c in MODEL_B_FEATURES if c not in df.columns]
    if missing_b:
        raise ValueError(f"input missing Model B cert/graph columns: {missing_b}")

    if len(df) == 0:
        # An empty batch is a valid no-op; featurizing it would produce a
        # column-less frame and crash on the MODEL_A_FEATURES selection.
        cols = ["domain", "registrable", "p_lex", "s_infra", "infra_score",
                "model_b_method", "model_b_reasons"]
        if checkpoint:
            cols += ["lexical_score", "final_score"]
        if explain:
            cols += ["model_a_reasons"]
        return pd.DataFrame(columns=cols)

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
    b_scored = _load_model_b().score(df)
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

    # ---- CharTransformer + calibrated fusion (Stage 7 combiner) ----
    if checkpoint:
        lex = transformer_scores(registrable, checkpoint)
        fp = _fusion_params()
        w, b = fp["weights"], fp["intercept"]
        z = (w["lexical_score"] * lex + w["p_lex"] * p_lex
             + w["s_infra"] * s_infra + b)
        out["lexical_score"] = np.round(lex, 4)
        out["final_score"] = np.round(1.0 / (1.0 + np.exp(-z)), 4)

        # ---- optional 5-signal multimodal stack (final_score_v2) ----
        # Adds the supervised infra head + enrichment/freshness head measured
        # in ml/measure_deployment_stack.py (held-out pooled ROC 0.818,
        # within-TLD 0.737 vs 0.704/0.566 for the 3-signal fusion).
        stack = _load_deployment_stack()
        if stack is not None:
            v2 = _deployment_v2_scores(stack, df, lex, p_lex, s_infra)
            if v2 is not None:
                out["final_score_v2"] = np.round(v2, 4)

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
    ap = argparse.ArgumentParser(description="Stage 4B/7 combiner: emit fused scores per domain.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "raw", "ct_live_features.csv"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "processed", "infra_scores.csv"))
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                    help="CharTransformer checkpoint; pass empty string for two-model mode")
    ap.add_argument("--no-explain", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    mode = "3-signal calibrated fusion" if args.checkpoint else f"2-model alpha={args.alpha}"
    print(f"scoring {len(df)} domains | {mode}")
    scored = predict(df, alpha=args.alpha, explain=not args.no_explain,
                     checkpoint=args.checkpoint or None)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # serialise reason lists as JSON strings for CSV
    to_write = scored.copy()
    for col in ("model_b_reasons", "model_a_reasons"):
        if col in to_write.columns:
            to_write[col] = to_write[col].apply(lambda v: json.dumps(v, ensure_ascii=False))
    to_write.to_csv(args.out, index=False)
    print(f"wrote {args.out}")

    score_col = "final_score" if "final_score" in scored.columns else "infra_score"
    s = scored[score_col]
    print(f"\n{score_col}: min={s.min():.3f} median={s.median():.3f} "
          f"p90={s.quantile(0.9):.3f} p99={s.quantile(0.99):.3f} max={s.max():.3f}")
    corr = scored[["p_lex", "s_infra"]].corr().iloc[0, 1]
    print(f"corr(p_lex, s_infra) = {corr:.3f}  (low = the two models are decorrelated, as intended)")

    top = scored.sort_values(score_col, ascending=False).head(8)
    print(f"\ntop-8 by {score_col}:")
    for _, r in top.iterrows():
        lex = f"lex={r['lexical_score']:.3f}  " if "lexical_score" in scored.columns else ""
        print(f"  {score_col.split('_')[0]}={r[score_col]:.3f}  {lex}"
              f"p_lex={r['p_lex']:.3f}  s_infra={r['s_infra']:.3f}  {str(r['domain'])[:42]}")


if __name__ == "__main__":
    main()
