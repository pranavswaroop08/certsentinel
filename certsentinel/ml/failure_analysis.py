"""
failure_analysis.py — failure-mode analysis on the LABELLED eval set
(paper should-have #11).

The deployment analysis (ml/deployment_analysis.py) characterises live alerts
where no ground truth exists. This complements it on the aliveness-matched eval
set, where labels DO exist, so we can inspect both error directions honestly:

  * False negatives — phishing the fused system scores below the operating
    threshold. Which phishing does it miss, and WHICH signal let it through?
  * False positives — benign domains scored above threshold. What do they look
    like (the confound signature: long/random benign infrastructure)?

For each error direction we break down by feed source, hosting suffix, and
registrable length, and attribute blame by comparing the three per-signal scores
(lexical / p_lex / s_infra) on errors vs correct detections — showing which leg
of the fusion is responsible.

Operating threshold defaults to the fusion measurement's max-F1 logistic
threshold. Output: data/processed/failure_analysis.json + console.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "models"))

from ml.predict_live import predict, DEFAULT_CHECKPOINT  # noqa: E402
from ml.deployment_analysis import infra_type  # noqa: E402

SIGNALS = ["lexical_score", "p_lex", "s_infra"]


def _load_threshold() -> float:
    p = os.path.join(_ROOT, "data", "processed", "fusion_measurement.json")
    try:
        return json.load(open(p, encoding="utf-8"))["fusion_logistic"]["threshold"]
    except Exception:
        return 0.2176


def _breakdown(sub: pd.DataFrame, full: pd.DataFrame, col: str) -> dict:
    """Share of `sub` by category vs the base rate in `full`, to surface
    over-represented categories (lift > 1 = over-represented among errors)."""
    if not len(sub):
        return {}
    s = sub[col].value_counts(normalize=True)
    f = full[col].value_counts(normalize=True)
    out = {}
    for k, v in s.head(6).items():
        base = float(f.get(k, 1e-9))
        out[str(k)] = {"error_share": round(float(v), 3), "lift_vs_base": round(float(v / base), 2)}
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Failure-mode analysis on the labelled eval set.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "processed", "fusion_eval_multimodal.csv"))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()
    thr = args.threshold if args.threshold is not None else _load_threshold()

    df = pd.read_csv(args.input)
    scored = predict(df, explain=False, checkpoint=args.checkpoint)
    scored["label"] = df["label"].to_numpy()
    scored["source"] = df["source"].to_numpy()
    scored["reg_len"] = scored["registrable"].astype(str).str.len()
    scored["infra_type"] = scored["registrable"].map(infra_type)
    scored["pred"] = (scored["final_score"] >= thr).astype(int)

    tp = scored[(scored.label == 1) & (scored.pred == 1)]
    fn = scored[(scored.label == 1) & (scored.pred == 0)]
    fp = scored[(scored.label == 0) & (scored.pred == 1)]
    tn = scored[(scored.label == 0) & (scored.pred == 0)]
    n_phish = int((scored.label == 1).sum())
    n_benign = int((scored.label == 0).sum())

    results = {
        "threshold": thr,
        "confusion": {"tp": len(tp), "fn": len(fn), "fp": len(fp), "tn": len(tn)},
        "recall": round(len(tp) / max(n_phish, 1), 4),
        "false_positive_rate": round(len(fp) / max(n_benign, 1), 4),
    }

    # ---- false negatives: which signal let phishing through? --------------
    phish = scored[scored.label == 1]
    results["false_negatives"] = {
        "n": len(fn),
        "signal_means_fn_vs_tp": {
            s: {"fn": round(float(fn[s].mean()), 3), "tp": round(float(tp[s].mean()), 3),
                "drop": round(float(tp[s].mean() - fn[s].mean()), 3)}
            for s in SIGNALS},
        "by_source": _breakdown(fn, phish, "source"),
        "by_infra_type": _breakdown(fn, phish, "infra_type"),
        "reg_len_mean_fn": round(float(fn["reg_len"].mean()), 1),
        "reg_len_mean_tp": round(float(tp["reg_len"].mean()), 1),
    }
    # Blame: the signal with the biggest TP->FN drop is the leg that failed.
    drops = {s: tp[s].mean() - fn[s].mean() for s in SIGNALS}
    results["false_negatives"]["weakest_signal"] = max(drops, key=drops.get)

    # ---- false positives: the confound signature? -------------------------
    benign = scored[scored.label == 0]
    results["false_positives"] = {
        "n": len(fp),
        "signal_means_fp_vs_tn": {
            s: {"fp": round(float(fp[s].mean()), 3), "tn": round(float(tn[s].mean()), 3)}
            for s in SIGNALS},
        "by_infra_type": _breakdown(fp, benign, "infra_type"),
        "reg_len_mean_fp": round(float(fp["reg_len"].mean()) if len(fp) else 0, 1),
        "reg_len_mean_tn": round(float(tn["reg_len"].mean()), 1),
        "examples": fp.sort_values("final_score", ascending=False)["registrable"].head(6).tolist(),
    }
    drivers = {s: fp[s].mean() - tn[s].mean() for s in SIGNALS} if len(fp) else {}
    if drivers:
        results["false_positives"]["strongest_driver"] = max(drivers, key=drivers.get)

    with open(os.path.join(_ROOT, "data", "processed", "failure_analysis.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ---- console -----------------------------------------------------------
    c = results["confusion"]
    print(f"=== Failure-mode analysis (threshold {thr}) ===")
    print(f"  TP {c['tp']}  FN {c['fn']}  FP {c['fp']}  TN {c['tn']}  |  "
          f"recall {results['recall']:.3f}  FPR {results['false_positive_rate']:.3f}")

    fnb = results["false_negatives"]
    print(f"\n--- FALSE NEGATIVES (missed phishing, n={fnb['n']}) ---")
    print(f"  per-signal mean (TP vs FN, and drop):")
    for s in SIGNALS:
        m = fnb["signal_means_fn_vs_tp"][s]
        print(f"    {s:14s} TP {m['tp']:.3f}  FN {m['fn']:.3f}  drop {m['drop']:+.3f}")
    print(f"  weakest signal on misses: {fnb['weakest_signal']}")
    print(f"  reg length: FN {fnb['reg_len_mean_fn']} vs TP {fnb['reg_len_mean_tp']} chars")
    print(f"  over-represented sources: "
          + ", ".join(f"{k}(x{v['lift_vs_base']})" for k, v in fnb['by_source'].items()))

    fpb = results["false_positives"]
    print(f"\n--- FALSE POSITIVES (flagged benign, n={fpb['n']}) ---")
    if fpb["n"]:
        print(f"  reg length: FP {fpb['reg_len_mean_fp']} vs TN {fpb['reg_len_mean_tn']} chars")
        print(f"  strongest driver: {fpb.get('strongest_driver')}")
        print(f"  over-represented infra: "
              + ", ".join(f"{k}(x{v['lift_vs_base']})" for k, v in fpb['by_infra_type'].items()))
        print(f"  examples: {', '.join(e[:40] for e in fpb['examples'][:4])}")
    print(f"\nWrote data/processed/failure_analysis.json")


if __name__ == "__main__":
    main()
