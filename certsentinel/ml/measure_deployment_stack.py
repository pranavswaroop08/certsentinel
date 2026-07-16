"""
measure_deployment_stack.py — measure and ship the full multimodal live stack.

Motivation (2026-07-15): the 3-signal fusion tops out at pooled ROC ~0.70 and
within-TLD ~0.57 because the domain STRING carries limited signal — that is
the paper's confound finding and it cannot be engineered away. But the live
pipeline already computes signals nobody consumes:

  * the 7 per-domain cert/graph features (supervised head measured +0.067
    pooled AUC in measure_fusion.py §4 — "headroom")
  * enrichment: domain_age_hours (standalone AUC ~0.8 on the eval set),
    registrar_risk_score, registrant_country_risk, current_ip_count, ASN
    reputation — all present in every live feature row emitted by
    datasets/collect_ct_live.py.

This script measures, with the SAME leakage-safe protocol as measure_fusion
(calibration/held-out split, out-of-fold head stacking, sentinel->NaN,
calibration-only median imputation), the graduated series:

    stack3 = lexical + p_lex + s_infra              (current deployment)
    stack4 = stack3 + supervised infra head
    stack5 = stack4 + enrichment/freshness head

and reports pooled ROC (95% CI), WITHIN-TLD macro AUC (the number that decides
whether the gain is real detection or TLD echo), OpenPhish-only ROC, and
paired deltas. It then ships a deployment artifact
(data/models/deployment_stack.joblib + .json) with heads refit on the full
eval set and the 5-signal meta-learner, for ml/predict_live.py to consume.

HONESTY CAVEATS (also stored in the artifact):
  * The heads are trained on the aliveness-matched eval set — in-distribution
    by construction. The measured numbers are achievable-headroom estimates;
    live validation (alert-rate re-quote + labeling) is still required.
  * domain_age_hours partially encodes source composition (established benign
    sites vs fresh phishing). On live CT traffic, benign skews newer than in
    the eval set, so live discrimination from age will be lower than measured.
    Per-feature single AUCs are printed so nothing hides inside the head.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ml.predict_live import predict as predict_ab, transformer_scores  # noqa: E402
from ml.measure_fusion import (  # noqa: E402
    SCORES, INFRA_SUP_FEATURES, infra_transform, tld_stratified_auc,
    eval_block, with_cis, paired_delta_ci, best_f1_threshold,
)
from ml.feature_contract import ENRICH_HEAD_FEATURES as ENRICH_FEATURES  # noqa: E402
from ml.feature_contract import enrich_head_matrix as enrich_matrix  # noqa: E402
from ml.build_model_a_corpus_v2 import _EXTRACT  # noqa: E402

MODEL_DIR = os.path.join(_ROOT, "data", "models")
ARTIFACT_JOBLIB = os.path.join(MODEL_DIR, "deployment_stack.joblib")
ARTIFACT_JSON = os.path.join(MODEL_DIR, "deployment_stack.json")

# Deployment-degenerate feature exclusions (2026-07-15 live audit). The SHIPPED
# supervised head may only consume PER-DOMAIN-INTRINSIC features whose live
# distribution is commensurable with the eval distribution:
#
#   * hours_since_issuance — varies on the eval set (median 902h; phishing 679h
#     vs benign 951h -> "younger cert = phishing-ward") but the live scorer
#     reads certs AT ISSUANCE (live median 2.1h for every row): in deployment
#     it is a constant injecting the eval-learned bias into all traffic.
#   * ns_degree / shared_ip_count / cert_reuse_partner_count — tracker-context
#     graph counts. Eval p95 = 10 / 12 / 0; live p95 = 90 / 956 / 11. The head
#     learned "any cert reuse -> anomaly" from a context where reuse was ~never
#     observed, then scored normal cloud platforms (amazon.com s_infra_sup
#     0.997) as extreme anomalies. Same population-scale argument that already
#     excludes graph_component_size / asn_domain_count (measure_fusion) and
#     run-global stats (feature_contract, Model B): a frozen supervised head
#     cannot self-calibrate the way Model B does, so these cannot ship.
#
# All of them REMAIN in Model B (self-calibrated within the live population)
# and in measure_fusion's frozen §4 headroom measurement. What ships is the
# certificate-profile head: issuer_is_letsencrypt, validity_days,
# wildcard_present.
_INFRA_DEPLOY_EXCLUDE = {
    "hours_since_issuance",
    "ns_degree", "shared_ip_count", "cert_reuse_partner_count",
}
INFRA_DEPLOY_FEATURES = [f for f in INFRA_SUP_FEATURES if f not in _INFRA_DEPLOY_EXCLUDE]


def oof_head(Xc, Xh, yc, seed, folds=5):
    """Leakage-safe stacking head (same protocol as measure_fusion):
    out-of-fold predictions on calibration, full-calibration fit for held-out."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cal_oof = cross_val_predict(make(), Xc, yc, cv=skf, method="predict_proba")[:, 1]
    fitted = make().fit(Xc, yc)
    return cal_oof, fitted.predict_proba(Xh)[:, 1], fitted


def measure_stack(name, cal_scores, ho_scores, y_cal, y_ho, tld_ho, op_mask,
                  n_boot, seed, prev_ho_fused=None):
    """Fit meta-learner on calibration, evaluate held-out. Returns
    (results_block, ho_fused, meta_model)."""
    cols = list(cal_scores.columns)
    lr = LogisticRegression(max_iter=1000).fit(cal_scores, y_cal)
    cal_fused = lr.predict_proba(cal_scores)[:, 1]
    ho_fused = lr.predict_proba(ho_scores)[:, 1]
    thr = best_f1_threshold(y_cal, cal_fused)

    block = {
        "signals": cols,
        "weights": dict(zip(cols, [round(float(w), 4) for w in lr.coef_[0]])),
        "intercept": round(float(lr.intercept_[0]), 4),
        "threshold": round(float(thr), 4),
        "held_out": with_cis(eval_block(y_ho, ho_fused, thr), y_ho, ho_fused, n_boot, seed),
        "within_tld": tld_stratified_auc(y_ho, ho_fused, tld_ho),
    }
    if (y_ho[op_mask] == 1).sum() >= 10:
        block["openphish_only_roc"] = round(float(
            roc_auc_score(y_ho[op_mask], ho_fused[op_mask])), 4)
    if prev_ho_fused is not None:
        block["roc_delta_vs_prev_ci95"] = paired_delta_ci(
            y_ho, ho_fused, prev_ho_fused, roc_auc_score, n_boot, seed)
    return block, ho_fused, lr


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Measure + ship the multimodal deployment stack.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "processed", "fusion_eval_multimodal.csv"))
    ap.add_argument("--checkpoint", default=os.path.join(_ROOT, "models", "best_char_transformer_v2_tld.pt"))
    ap.add_argument("--calib-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-ship", action="store_true", help="measure only; do not write the artifact")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    y = df["label"].astype(int).to_numpy()
    print(f"Loaded {len(df):,} rows ({int(y.sum())} phishing / {int((y == 0).sum())} benign)")

    # ---- base signals (deterministic given frozen models) ------------------
    print("Scoring base signals (Model A + Model B + CharTransformer) ...")
    ab = predict_ab(df, explain=False)
    lex = transformer_scores(ab["registrable"], args.checkpoint)
    S = pd.DataFrame({"lexical_score": lex,
                      "p_lex": ab["p_lex"].to_numpy(),
                      "s_infra": ab["s_infra"].to_numpy()})
    tld_all = ab["registrable"].map(lambda d: _EXTRACT(str(d)).suffix).to_numpy()
    source = df["source"].to_numpy()

    # ---- transparency: single-feature AUCs of every enrichment input -------
    E_all = enrich_matrix(df)
    print("\nEnrichment inputs, single-feature AUC (NaN rows dropped per feature):")
    singles = {}
    for c in ENRICH_FEATURES:
        m = E_all[c].notna()
        auc = roc_auc_score(y[m], E_all.loc[m, c]) if m.sum() > 50 and len(set(y[m])) > 1 else float("nan")
        auc = max(auc, 1 - auc)  # direction-free
        singles[c] = {"auc": round(float(auc), 4), "coverage": round(float(m.mean()), 3)}
        print(f"  {c:<26} AUC {auc:.3f}   coverage {m.mean():5.1%}")

    # ---- split + heads ------------------------------------------------------
    idx = np.arange(len(df))
    cal_i, ho_i = train_test_split(idx, test_size=1 - args.calib_frac,
                                   stratify=y, random_state=args.seed)
    y_cal, y_ho = y[cal_i], y[ho_i]
    tld_ho = tld_all[ho_i]
    op_mask = (source[ho_i] == "openphish") | (y_ho == 0)

    # infra head (identical inputs/protocol to measure_fusion §4)
    Xinf = infra_transform(df[INFRA_DEPLOY_FEATURES].apply(pd.to_numeric, errors="coerce"))
    med_inf = Xinf.iloc[cal_i].median()
    cal_inf_oof, ho_inf, _ = oof_head(Xinf.iloc[cal_i].fillna(med_inf),
                                      Xinf.iloc[ho_i].fillna(med_inf), y_cal, args.seed)

    # enrichment head
    med_enr = E_all.iloc[cal_i].median()
    cal_enr_oof, ho_enr, _ = oof_head(E_all.iloc[cal_i].fillna(med_enr),
                                      E_all.iloc[ho_i].fillna(med_enr), y_cal, args.seed)

    print(f"\nhead standalone held-out ROC:  infra {roc_auc_score(y_ho, ho_inf):.4f}   "
          f"enrichment {roc_auc_score(y_ho, ho_enr):.4f}")

    # ---- graduated stacks ---------------------------------------------------
    results = {"n_total": len(df), "n_phish": int(y.sum()), "seed": args.seed,
               "enrichment_single_feature_auc": singles,
               "infra_head_standalone_heldout_roc": round(float(roc_auc_score(y_ho, ho_inf)), 4),
               "enrich_head_standalone_heldout_roc": round(float(roc_auc_score(y_ho, ho_enr)), 4)}

    cal3, ho3 = S.iloc[cal_i].copy(), S.iloc[ho_i].copy()
    b3, f3, _ = measure_stack("stack3", cal3, ho3, y_cal, y_ho, tld_ho, op_mask,
                              args.n_boot, args.seed)
    cal4 = cal3.assign(s_infra_sup=cal_inf_oof)
    ho4 = ho3.assign(s_infra_sup=ho_inf)
    b4, f4, _ = measure_stack("stack4", cal4, ho4, y_cal, y_ho, tld_ho, op_mask,
                              args.n_boot, args.seed, prev_ho_fused=f3)
    cal5 = cal4.assign(s_enrich=cal_enr_oof)
    ho5 = ho4.assign(s_enrich=ho_enr)
    b5, f5, _ = measure_stack("stack5", cal5, ho5, y_cal, y_ho, tld_ho, op_mask,
                              args.n_boot, args.seed, prev_ho_fused=f4)

    results["stack3_current"] = b3
    results["stack4_plus_infra"] = b4
    results["stack5_plus_infra_enrich"] = b5

    def _row(name, b):
        wt = b["within_tld"]["macro_auc"]
        op = b.get("openphish_only_roc", float("nan"))
        ho = b["held_out"]
        print(f"  {name:<28} pooled {ho['roc_auc']:.4f}  CI [{ho['roc_auc_ci95'][0]:.3f}, "
              f"{ho['roc_auc_ci95'][1]:.3f}]   within-TLD {wt:.4f}   openphish {op:.4f}   "
              f"PR {ho['pr_auc']:.4f}")

    print("\n=== Graduated deployment stacks (held-out) ===")
    _row("3-signal (current)", b3)
    _row("4-signal (+infra head)", b4)
    _row("5-signal (+enrichment)", b5)
    for name, b in (("4v3", b4), ("5v4", b5)):
        d = b["roc_delta_vs_prev_ci95"]
        sig = "SIGNIFICANT" if d[1] > 0 else "not significant"
        print(f"  paired ΔROC {name}: {d[0]:+.4f}  95% CI [{d[1]:+.3f}, {d[2]:+.3f}]  -> {sig}")

    # ---- seed variance on the 5-signal stack (cheap: heads + logreg only) --
    print("\nSeed variance (5-signal), seeds 42-46 ...")
    sv = []
    for s in (42, 43, 44, 45, 46):
        ci_, hi_ = train_test_split(idx, test_size=1 - args.calib_frac,
                                    stratify=y, random_state=s)
        yc_, yh_ = y[ci_], y[hi_]
        mi = Xinf.iloc[ci_].median()
        me = E_all.iloc[ci_].median()
        co_i, ho_i_, _ = oof_head(Xinf.iloc[ci_].fillna(mi), Xinf.iloc[hi_].fillna(mi), yc_, s)
        co_e, ho_e_, _ = oof_head(E_all.iloc[ci_].fillna(me), E_all.iloc[hi_].fillna(me), yc_, s)
        c5 = S.iloc[ci_].assign(s_infra_sup=co_i, s_enrich=co_e)
        h5 = S.iloc[hi_].assign(s_infra_sup=ho_i_, s_enrich=ho_e_)
        lr = LogisticRegression(max_iter=1000).fit(c5, yc_)
        hf = lr.predict_proba(h5)[:, 1]
        sv.append({"seed": s,
                   "pooled": round(float(roc_auc_score(yh_, hf)), 4),
                   "within_tld": tld_stratified_auc(yh_, hf, tld_all[hi_])["macro_auc"],
                   "pr": round(float(average_precision_score(yh_, hf)), 4)})
    pool = np.array([r["pooled"] for r in sv]); wtl = np.array([r["within_tld"] for r in sv])
    results["stack5_seed_variance"] = {
        "runs": sv,
        "pooled": {"mean": round(float(pool.mean()), 4), "std": round(float(pool.std(ddof=1)), 4)},
        "within_tld": {"mean": round(float(wtl.mean()), 4), "std": round(float(wtl.std(ddof=1)), 4)},
    }
    print(f"  pooled {pool.mean():.4f} ± {pool.std(ddof=1):.4f}   "
          f"within-TLD {wtl.mean():.4f} ± {wtl.std(ddof=1):.4f}")

    # ---- ship the deployment artifact --------------------------------------
    results["caveats"] = [
        "heads trained on the aliveness-matched eval set: in-distribution by construction; "
        "live validation via alert labeling still required",
        "domain_age_hours partially encodes source composition; live benign traffic skews "
        "newer than eval benign, so live age discrimination will be lower than measured",
    ]
    if not args.no_ship:
        if joblib is None:
            print("joblib unavailable — cannot ship artifact")
        else:
            # refit heads on ALL rows (OOF for the meta-learner so it is not fed
            # in-sample-inflated head scores), meta on all rows
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
            mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            med_inf_full = Xinf.median()
            med_enr_full = E_all.median()
            Xi_full = Xinf.fillna(med_inf_full)
            Xe_full = E_all.fillna(med_enr_full)
            oof_i = cross_val_predict(mk(), Xi_full, y, cv=skf, method="predict_proba")[:, 1]
            oof_e = cross_val_predict(mk(), Xe_full, y, cv=skf, method="predict_proba")[:, 1]
            head_inf = mk().fit(Xi_full, y)
            head_enr = mk().fit(Xe_full, y)
            Sfull = S.assign(s_infra_sup=oof_i, s_enrich=oof_e)
            meta = LogisticRegression(max_iter=1000).fit(Sfull, y)
            thr_full = best_f1_threshold(y, meta.predict_proba(Sfull)[:, 1])
            joblib.dump({
                "signals": list(Sfull.columns),
                "infra_features": INFRA_DEPLOY_FEATURES,
                "enrich_features": ENRICH_FEATURES,
                "infra_impute_median": med_inf_full.to_dict(),
                "enrich_impute_median": med_enr_full.to_dict(),
                "head_infra": head_inf,
                "head_enrich": head_enr,
                "meta": meta,
                "threshold_max_f1": float(thr_full),
                "trained_on": os.path.basename(args.input),
                "n_train": len(df),
            }, ARTIFACT_JOBLIB)
            with open(ARTIFACT_JSON, "w", encoding="utf-8") as fh:
                json.dump({
                    "signals": list(Sfull.columns),
                    "meta_weights": dict(zip(Sfull.columns,
                                             [round(float(w), 4) for w in meta.coef_[0]])),
                    "meta_intercept": round(float(meta.intercept_[0]), 4),
                    "threshold_max_f1": round(float(thr_full), 4),
                    "measured": {"stack5_heldout": b5["held_out"],
                                 "stack5_within_tld": b5["within_tld"],
                                 "seed_variance": results["stack5_seed_variance"]},
                    "caveats": results["caveats"],
                }, fh, indent=2)
            print(f"\nshipped deployment artifact -> {ARTIFACT_JOBLIB}")

    out_path = os.path.join(_ROOT, "data", "processed", "deployment_stack_measurement.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
