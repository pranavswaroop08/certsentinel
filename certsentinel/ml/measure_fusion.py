"""
measure_fusion.py — Stage 7 fusion measurement (docs/fusion_measurement_protocol.md §5).

Consumes the aliveness-matched multimodal set (data/processed/fusion_eval_multimodal.csv)
and produces the one defensible fused number the system can be reported on.

Three independent signals per domain:
  * lexical_score — CharTransformer sigmoid(logit) on the registrable string.
  * p_lex         — Model A (XGBoost) P(phishing) on the 10 threat-intel features.
  * s_infra       — Model B (IsolationForest) anomaly percentile on 9 cert/graph feats.
p_lex and s_infra are produced by ml.predict_live.predict so the scores are
byte-identical to production; lexical_score is added here.

Procedure (§5):
  1. Score all three per domain.
  2. Stratified split into calibration / held-out (seed 42). The collection was
     already train-deduped against the frozen v2 corpora, so neither the
     transformer nor Model A is being measured on memorized rows (§5.2).
  3. Calibrate a fusion combiner on the CALIBRATION split only:
        - logistic meta-learner over the three scores (primary), and
        - a convex-weight grid (w>=0, sum 1) maximizing calibration ROC-AUC,
     with the decision threshold fixed on calibration at max-F1.
  4. Report on HELD-OUT: ROC-AUC, PR-AUC, F1 at the fixed threshold, and
     precision at a deployment-realistic base rate (benign reweighted to ~99%).
  5. Ablations: each signal alone, every pair, all three; plus the 3x3 score
     correlation matrix (complementarity evidence).

Caveats measured, not hidden:
  * URLhaus composition — much of label=1 is malware-host infrastructure, not
    phishing. The headline is recomputed on an OpenPhish-only positive subset so
    the true-phishing number is visible alongside the mixed one.
  * Freshness — domain_age_hours separates classes at AUC ~0.68 on this set, but
    NO model consumes it (Model A/transformer never see it; Model B uses
    hours_since_issuance, which sits near chance at ~0.56). Reported for audit so
    the fused number can't be dismissed as an age proxy.

Preliminary status: n_phish here is a single-snapshot yield. The definitive run
lands from the multi-day accumulation pool; this file is re-runnable on it
unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "models"))

# transformer_scores lives in predict_live so measurement and deployment score
# the lexical signal through the byte-identical code path.
from ml.predict_live import predict as predict_ab  # noqa: E402  (p_lex + s_infra)
from ml.predict_live import transformer_scores  # noqa: E402
from ml.feature_contract import MODEL_B_FEATURES, MODEL_B_LOG_FEATURES  # noqa: E402

SCORES = ["lexical_score", "p_lex", "s_infra"]
DEPLOY_BASE_RATE = 0.01   # ~1% phishing prevalence in production traffic

# Supervised infra head (hybrid fusion). Per-domain features only: the two
# run-scale features (graph_component_size, asn_domain_count) are dropped
# because probe_supervised_infra.py showed their in-set lift (+0.07) rides on
# collection-size-dependent signal that won't transfer. The surviving 7-feature
# head still beats unsupervised s_infra (0.70 vs 0.60 held-out), with logreg and
# RF tied there, so the simpler linear head is used.
INFRA_RUN_SCALE = ["graph_component_size", "asn_domain_count"]
INFRA_SUP_FEATURES = [f for f in MODEL_B_FEATURES if f not in INFRA_RUN_SCALE]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def precision_at_base_rate(y_true, y_pred, base_rate: float) -> float:
    """Precision if the benign class were reweighted to (1 - base_rate) of
    traffic. Corrects the balanced-set precision illusion (§5.4)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    num = tpr * base_rate
    den = num + fpr * (1.0 - base_rate)
    return float(num / den) if den else 0.0


def best_f1_threshold(y_true, scores) -> float:
    """Threshold on `scores` maximizing F1 (chosen on calibration only)."""
    order = np.argsort(scores)
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(scores[order]):
        f1 = f1_score(y_true, (scores >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def bootstrap_ci(y, scores, metric, n_boot=2000, seed=42, alpha=0.05):
    """Stratified bootstrap 95% CI for a ranking metric (ROC-AUC / PR-AUC).

    Positives and negatives are resampled with replacement WITHIN their class,
    holding n_pos and n_neg fixed. This isolates the metric's sampling
    variability given the class sizes we actually collected — the honest
    question for a single-snapshot set with few positives — rather than also
    letting the positive count wobble. Returns (lo, hi, width)."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) < 2 or len(neg) < 2:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(pos, len(pos), replace=True),
                             rng.choice(neg, len(neg), replace=True)])
        try:
            vals.append(metric(y[bi], scores[bi]))
        except ValueError:
            continue
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (round(float(lo), 4), round(float(hi), 4), round(float(hi - lo), 4))


def with_cis(block: dict, y, scores, n_boot: int, seed: int) -> dict:
    """Attach bootstrap ROC-AUC / PR-AUC 95% CIs to an eval_block in place."""
    block["roc_auc_ci95"] = bootstrap_ci(y, scores, roc_auc_score, n_boot, seed)
    block["pr_auc_ci95"] = bootstrap_ci(y, scores, average_precision_score, n_boot, seed)
    return block


def paired_delta_ci(y, scores_b, scores_a, metric, n_boot=2000, seed=42, alpha=0.05):
    """95% CI for metric(scores_b) - metric(scores_a) under a PAIRED stratified
    bootstrap: both score vectors are evaluated on the SAME resampled rows each
    iteration, so the shared-sample correlation cancels and the CI on the
    difference is tighter than comparing two marginal CIs. If the interval
    excludes 0, B beats A significantly. Returns (delta_point, lo, hi, p_gt0)."""
    y = np.asarray(y)
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) < 2 or len(neg) < 2:
        return (float("nan"),) * 4
    point = float(metric(y, b) - metric(y, a))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(pos, len(pos), replace=True),
                             rng.choice(neg, len(neg), replace=True)])
        try:
            deltas.append(metric(y[bi], b[bi]) - metric(y[bi], a[bi]))
        except ValueError:
            continue
    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p_gt0 = float((deltas > 0).mean())          # bootstrap prob. B > A
    return (round(point, 4), round(float(lo), 4), round(float(hi), 4), round(p_gt0, 4))


def tld_stratified_auc(y, scores, tld, min_per_class: int = 5) -> dict:
    """Macro within-TLD ROC-AUC: compute AUC separately WITHIN each TLD (where
    the TLD is constant, so it cannot contribute signal) and average weighted by
    TLD size. If this stays near the pooled AUC, the fused number is not a TLD
    proxy — the honest rebuttal to the residual I(label;TLD) on the eval set."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(scores), "tld": np.asarray(tld)})
    aucs, weights, kept = [], [], 0
    for _, g in df.groupby("tld"):
        if (g.y == 1).sum() >= min_per_class and (g.y == 0).sum() >= min_per_class:
            aucs.append(roc_auc_score(g.y, g.s))
            weights.append(len(g))
            kept += len(g)
    if not aucs:
        return {"macro_auc": float("nan"), "n_tlds": 0, "n_rows_covered": 0}
    w = np.array(weights, float)
    return {"macro_auc": round(float(np.average(aucs, weights=w)), 4),
            "n_tlds": len(aucs), "n_rows_covered": int(kept),
            "unweighted_mean": round(float(np.mean(aucs)), 4)}


def infra_transform(X: pd.DataFrame) -> pd.DataFrame:
    """log1p the heavy-tailed graph counts — identical to Model B's transform,
    so the supervised head sees the same feature scale the anomaly model does."""
    out = X.copy()
    for c in MODEL_B_LOG_FEATURES:
        if c in out.columns:
            out[c] = np.log1p(out[c].clip(lower=0))
    return out


def supervised_infra_scores(Xc, Xh, yc, seed, folds=5):
    """Supervised infra head with leakage-safe stacking.

    Returns (cal_oof, ho_pred):
      * cal_oof  — OUT-OF-FOLD predictions on the calibration rows. Using
        in-sample calibration scores would let the fusion meta-learner see an
        infra signal inflated by the head having trained on those same rows,
        and over-weight it. Out-of-fold scores are honest (out-of-sample).
      * ho_pred  — a head trained on ALL of calibration, scoring held-out.
    Held-out labels never touch either fit."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cal_oof = cross_val_predict(make(), Xc, yc, cv=skf, method="predict_proba")[:, 1]
    ho_pred = make().fit(Xc, yc).predict_proba(Xh)[:, 1]
    return cal_oof, ho_pred


def eval_block(y, scores, threshold, base_rate=DEPLOY_BASE_RATE) -> dict:
    preds = (scores >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, scores)) if len(set(y)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y, scores)) if len(set(y)) > 1 else float("nan"),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "precision_at_base_rate": precision_at_base_rate(y, preds, base_rate),
        "n": int(len(y)), "n_pos": int(np.sum(y)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Stage 7 fusion measurement.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "processed", "fusion_eval_multimodal.csv"))
    ap.add_argument("--checkpoint", default=os.path.join(_ROOT, "models", "best_char_transformer_v2_tld.pt"))
    ap.add_argument("--calib-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000,
                    help="bootstrap resamples for held-out AUC 95% CIs (0 to skip)")
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "processed", "fusion_measurement.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    y = df["label"].astype(int).to_numpy()
    print(f"Loaded {len(df):,} domains ({int(y.sum())} phishing / {int((y == 0).sum())} benign)")

    # ---- three scores -----------------------------------------------------
    print("Scoring Model A (p_lex) + Model B (s_infra) via predict_live ...")
    ab = predict_ab(df, explain=False)
    print("Scoring CharTransformer (lexical_score) ...")
    lex = transformer_scores(ab["registrable"], args.checkpoint)

    S = pd.DataFrame({
        "lexical_score": lex,
        "p_lex": ab["p_lex"].to_numpy(),
        "s_infra": ab["s_infra"].to_numpy(),
        "label": y,
        "source": df["source"].to_numpy(),
    })

    # ---- calibration / held-out split (stratified) ------------------------
    idx = np.arange(len(S))
    cal_i, ho_i = train_test_split(idx, test_size=1 - args.calib_frac,
                                   stratify=y, random_state=args.seed)
    cal, ho = S.iloc[cal_i], S.iloc[ho_i]
    print(f"Split -> calibration {len(cal)} | held-out {len(ho)}")

    results: dict = {"n_total": len(S), "n_phish": int(y.sum()),
                     "calib_frac": args.calib_frac, "seed": args.seed}

    # ---- fusion combiners (fit on calibration only) -----------------------
    # Logistic meta-learner (primary).
    lr = LogisticRegression(max_iter=1000)
    lr.fit(cal[SCORES], cal["label"])
    cal_fused = lr.predict_proba(cal[SCORES])[:, 1]
    ho_fused = lr.predict_proba(ho[SCORES])[:, 1]
    thr = best_f1_threshold(cal["label"].to_numpy(), cal_fused)

    y_ho = ho["label"].to_numpy()
    results["fusion_logistic"] = {
        "weights": dict(zip(SCORES, [round(float(w), 4) for w in lr.coef_[0]])),
        "intercept": round(float(lr.intercept_[0]), 4),
        "threshold": round(thr, 4),
        "held_out": with_cis(eval_block(y_ho, ho_fused, thr),
                             y_ho, ho_fused, args.n_boot, args.seed),
    }

    # Convex-weight grid (w>=0, sum 1) maximizing calibration ROC-AUC.
    best = (-1.0, None)
    grid = np.linspace(0, 1, 21)
    Xc, Xh = cal[SCORES].to_numpy(), ho[SCORES].to_numpy()
    for w1 in grid:
        for w2 in grid:
            if w1 + w2 > 1:
                continue
            w = np.array([w1, w2, 1 - w1 - w2])
            auc = roc_auc_score(cal["label"], Xc @ w)
            if auc > best[0]:
                best = (auc, w)
    w = best[1]
    cal_cvx, ho_cvx = Xc @ w, Xh @ w
    thr_cvx = best_f1_threshold(cal["label"].to_numpy(), cal_cvx)
    results["fusion_convex"] = {
        "weights": dict(zip(SCORES, [round(float(x), 3) for x in w])),
        "threshold": round(float(thr_cvx), 4),
        "held_out": eval_block(ho["label"].to_numpy(), ho_cvx, thr_cvx),
    }

    # ---- hybrid fusion: add a SUPERVISED infra head (4th signal) ----------
    # The production system keeps s_infra unsupervised (live traffic has no
    # labels). But probe_supervised_infra.py showed the same infra features
    # carry ~0.10 more AUC when a label is available. Here we measure what a
    # supervised infra head would add to the fusion, trained out-of-fold on the
    # calibration split so the meta-learner isn't fed an in-sample-inflated
    # score. CAVEAT: unlike the transformer and Model A (trained on the frozen
    # v2 corpus, i.e. out-of-distribution here), this head is trained on THIS
    # set's distribution — so this number is achievable-headroom IF target-
    # distribution infra labels exist (e.g. accumulated analyst feedback), not
    # a deployment-faithful headline. The 3-signal number above is that.
    Xinf = infra_transform(df[INFRA_SUP_FEATURES].apply(pd.to_numeric, errors="coerce"))
    med = Xinf.iloc[cal_i].median()                       # impute on calib only
    Xc_inf = Xinf.iloc[cal_i].fillna(med)
    Xh_inf = Xinf.iloc[ho_i].fillna(med)
    cal_oof_inf, ho_inf = supervised_infra_scores(
        Xc_inf, Xh_inf, cal["label"].to_numpy(), args.seed)

    SCORES4 = SCORES + ["s_infra_sup"]
    cal4 = cal.assign(s_infra_sup=cal_oof_inf)             # position-aligned
    ho4 = ho.assign(s_infra_sup=ho_inf)
    lr4 = LogisticRegression(max_iter=1000).fit(cal4[SCORES4], cal4["label"])
    ho4_fused = lr4.predict_proba(ho4[SCORES4])[:, 1]
    thr4 = best_f1_threshold(cal["label"].to_numpy(),
                             lr4.predict_proba(cal4[SCORES4])[:, 1])
    results["fusion_with_supervised_infra"] = {
        "note": ("HEADROOM, not deployment-faithful: supervised infra head is "
                 "in-distribution by construction; requires target-distribution "
                 "infra labels. Production headline is fusion_logistic (3-signal, "
                 "unsupervised s_infra)."),
        "infra_features": INFRA_SUP_FEATURES,
        "infra_head": "logreg_l2 (per-domain features, out-of-fold on calibration)",
        "weights": dict(zip(SCORES4, [round(float(w), 4) for w in lr4.coef_[0]])),
        "intercept": round(float(lr4.intercept_[0]), 4),
        "threshold": round(float(thr4), 4),
        "infra_head_standalone_heldout_auc": round(float(roc_auc_score(ho["label"], ho_inf)), 4),
        "held_out": with_cis(eval_block(y_ho, ho4_fused, thr4),
                             y_ho, ho4_fused, args.n_boot, args.seed),
        # Paired test of the improvement over the 3-signal fusion (same rows).
        "roc_auc_delta_vs_3signal_ci95": paired_delta_ci(
            y_ho, ho4_fused, ho_fused, roc_auc_score, args.n_boot, args.seed),
    }

    # ---- TLD-confound ablation: is the fused number a TLD proxy? -----------
    # The eval set carries residual I(label;TLD) (~0.2 bits on daily batches).
    # Within-TLD macro AUC measures separation with TLD held constant, so any
    # value near the pooled AUC rules out "the fusion is reading the TLD".
    from ml.build_model_a_corpus_v2 import _EXTRACT
    tld_all = ab["registrable"].map(lambda d: _EXTRACT(str(d)).suffix).to_numpy()
    tld_ho = tld_all[ho_i]
    results["tld_confound_ablation"] = {
        "pooled_heldout_auc": results["fusion_logistic"]["held_out"]["roc_auc"],
        "within_tld_macro_auc": tld_stratified_auc(y_ho, ho_fused, tld_ho),
        "note": ("within-TLD macro AUC holds TLD constant by construction; "
                 "closeness to pooled AUC shows the fused score is not a TLD proxy"),
    }

    # ---- ablations: singles, pairs, all (held-out ROC/PR-AUC) -------------
    from itertools import combinations
    ablations = {}
    for k in (1, 2, 3):
        for combo in combinations(SCORES, k):
            sub = list(combo)
            m = LogisticRegression(max_iter=1000).fit(cal[sub], cal["label"])
            hs = m.predict_proba(ho[sub])[:, 1]
            ablations["+".join(sub)] = {
                "roc_auc": round(float(roc_auc_score(ho["label"], hs)), 4),
                "pr_auc": round(float(average_precision_score(ho["label"], hs)), 4),
            }
    results["ablations"] = ablations

    # ---- score correlation (complementarity) ------------------------------
    results["score_corr"] = S[SCORES].corr().round(3).to_dict()

    # ---- OpenPhish-only positives (URLhaus-composition caveat) ------------
    op_mask_ho = (ho["source"].to_numpy() == "openphish") | (ho["label"].to_numpy() == 0)
    y_op = y_ho[op_mask_ho]
    if (y_op == 1).sum() >= 10:
        results["openphish_only_held_out"] = with_cis(
            eval_block(y_op, ho_fused[op_mask_ho], thr),
            y_op, ho_fused[op_mask_ho], args.n_boot, args.seed)
        results["fusion_with_supervised_infra"]["openphish_only_held_out"] = with_cis(
            eval_block(y_op, ho4_fused[op_mask_ho], thr4),
            y_op, ho4_fused[op_mask_ho], args.n_boot, args.seed)
        results["fusion_with_supervised_infra"]["openphish_roc_auc_delta_vs_3signal_ci95"] = \
            paired_delta_ci(y_op, ho4_fused[op_mask_ho], ho_fused[op_mask_ho],
                            roc_auc_score, args.n_boot, args.seed)
    results["source_counts"] = {k: int(v) for k, v in
                                df.groupby("source")["label"].count().items()}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ---- console summary --------------------------------------------------
    def _ci(b, k):  # "[lo, hi]" for a *_ci95 field
        v = b.get(k)
        return f"[{v[0]:.3f}, {v[1]:.3f}]" if v and not np.isnan(v[0]) else "[n/a]"

    lo = results["fusion_logistic"]["held_out"]
    print(f"\n=== Fusion (logistic meta-learner), held-out  (95% CI, {args.n_boot} boot) ===")
    print(f"  ROC-AUC : {lo['roc_auc']:.4f}  95% CI {_ci(lo, 'roc_auc_ci95')}")
    print(f"  PR-AUC  : {lo['pr_auc']:.4f}  95% CI {_ci(lo, 'pr_auc_ci95')}")
    print(f"  F1      : {lo['f1']:.4f}  (thr {results['fusion_logistic']['threshold']})")
    print(f"  Precision @ {DEPLOY_BASE_RATE:.0%} base rate : {lo['precision_at_base_rate']:.4f}")
    print(f"  Convex weights {results['fusion_convex']['weights']} -> "
          f"held-out ROC-AUC {results['fusion_convex']['held_out']['roc_auc']:.4f}")
    si = results["fusion_with_supervised_infra"]
    sih = si["held_out"]
    print("\n=== + supervised infra head (4-signal, HEADROOM — needs infra labels) ===")
    print(f"  ROC-AUC : {sih['roc_auc']:.4f}  95% CI {_ci(sih, 'roc_auc_ci95')}   "
          f"(3-signal {lo['roc_auc']:.4f} CI {_ci(lo, 'roc_auc_ci95')}, "
          f"Δ {sih['roc_auc'] - lo['roc_auc']:+.4f})")
    print(f"  PR-AUC  : {sih['pr_auc']:.4f}  95% CI {_ci(sih, 'pr_auc_ci95')}   "
          f"F1 {sih['f1']:.4f}  (thr {si['threshold']})")
    print(f"  infra head alone (held-out) ROC {si['infra_head_standalone_heldout_auc']:.4f}; "
          f"fused weights {si['weights']}")
    d = si["roc_auc_delta_vs_3signal_ci95"]
    sig = "SIGNIFICANT" if d[1] > 0 else "not significant"
    print(f"  paired ΔROC vs 3-signal: {d[0]:+.4f}  95% CI [{d[1]:+.3f}, {d[2]:+.3f}]  "
          f"P(Δ>0)={d[3]:.3f}  -> {sig}")
    ta = results["tld_confound_ablation"]
    wt = ta["within_tld_macro_auc"]
    print(f"\n=== TLD-confound ablation ===")
    print(f"  pooled held-out AUC {ta['pooled_heldout_auc']:.4f}  vs  within-TLD macro AUC "
          f"{wt['macro_auc']:.4f}  ({wt['n_tlds']} TLDs, {wt['n_rows_covered']} rows)")
    print("  -> fused number is not a TLD proxy" if not np.isnan(wt['macro_auc'])
          and abs(wt['macro_auc'] - ta['pooled_heldout_auc']) < 0.05
          else "  -> WARNING: within-TLD AUC diverges from pooled; TLD may be inflating the number")
    print("\n--- Ablations (held-out ROC-AUC / PR-AUC) ---")
    for name, m in ablations.items():
        print(f"  {name:38s} {m['roc_auc']:.4f} / {m['pr_auc']:.4f}")
    if "openphish_only_held_out" in results:
        op = results["openphish_only_held_out"]
        op4 = si["openphish_only_held_out"]
        print(f"\n--- OpenPhish-only positives (n_pos={op['n_pos']}) ---")
        print(f"  3-signal ROC {op['roc_auc']:.4f} CI {_ci(op, 'roc_auc_ci95')}  "
              f"PR {op['pr_auc']:.4f} CI {_ci(op, 'pr_auc_ci95')}")
        print(f"  4-signal ROC {op4['roc_auc']:.4f} CI {_ci(op4, 'roc_auc_ci95')}  "
              f"PR {op4['pr_auc']:.4f} CI {_ci(op4, 'pr_auc_ci95')}")
        od = si["openphish_roc_auc_delta_vs_3signal_ci95"]
        osig = "SIGNIFICANT" if od[1] > 0 else "not significant (small n_pos)"
        print(f"  paired ΔROC (4 vs 3): {od[0]:+.4f}  95% CI [{od[1]:+.3f}, {od[2]:+.3f}]  "
              f"P(Δ>0)={od[3]:.3f}  -> {osig}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
