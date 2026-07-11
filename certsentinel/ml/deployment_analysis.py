"""
deployment_analysis.py — live-stream deployment / false-positive analysis
(paper items #4 reframed + #11 failure-mode analysis).

The live CT-stream pipeline raised 104 unique-registrable alerts at fusion
threshold 0.5. Neither VirusTotal (1/104) nor five independent phishing feeds
(0/104; see ml/label_alerts.py --crosscheck) corroborated them, so we do NOT
assign per-domain phishing labels. Instead we characterise the alerts by
INFRASTRUCTURE TYPE — a verifiable property of the host suffix, not a
subjective phishing judgement — and quantify two deployment failures the paper
argues are general:

  1. Base-rate / threshold transfer. The fusion threshold was calibrated on an
     eval set that is ~17% positive; the CT stream is ~0.1% positive. A fixed
     score threshold cannot preserve precision across that gap. We sweep the
     threshold over the live scores to show how the alert set shrinks and how
     its infrastructure composition shifts.
  2. Residual-confound false positives. The same length/randomness residual the
     char-CNN baseline exposed drives most alerts onto benign infrastructure
     with long/random subdomains: device remote-access services (Western
     Digital remotewd.com, Synology quickconnect, Home Assistant nabu.casa) and
     PaaS auto-generated URLs (Heroku, Cloudflare pages.dev / workers.dev).
     These host patterns are not themselves indicative of phishing, so a
     registrable-level alert on them is a near-certain false positive.

Inputs : output/live_scores.jsonl  (all scored records, deduped to registrable)
         output/alert_labels.csv    (VT + feed-crosscheck results, if present)
Output : output/deployment_analysis.json + console tables.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCORES_IN = os.path.join(_ROOT, "output", "live_scores.jsonl")
LABELS_CSV = os.path.join(_ROOT, "output", "alert_labels.csv")
OUT_JSON = os.path.join(_ROOT, "output", "deployment_analysis.json")

# Infrastructure categories keyed on host suffix/pattern. Each is a verifiable
# statement about the hosting service, NOT a phishing label. Order matters:
# first match wins.
INFRA_PATTERNS = [
    ("device_remote_access", r"\.(remotewd\.com|remotewd\.co|direct\.quickconnect\.(cn|to)|ui\.nabu\.casa)$"),
    ("paas_auto_url",        r"\.(pages\.dev|workers\.dev|herokuapp\.com|now\.sh|vercel\.app|netlify\.app)$"),
    ("cloud_infra_rdns",     r"\.(ip\.linodeusercontent\.com|amazonaws\.com|compute\.internal)$"),
]
INFRA_BENIGN_TYPES = {"device_remote_access", "cloud_infra_rdns"}  # host pattern alone ~ benign


def infra_type(registrable: str) -> str:
    for name, pat in INFRA_PATTERNS:
        if re.search(pat, registrable):
            return name
    return "custom_domain"      # small business OR genuine phishing — undetermined here


def load_scores() -> pd.DataFrame:
    """All live-scored records, deduped to one row per registrable (max score)."""
    rows = []
    with open(SCORES_IN, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    df = pd.DataFrame(rows)
    df = df.sort_values("final_score", ascending=False).drop_duplicates("registrable", keep="first")
    return df.reset_index(drop=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Live-stream deployment / FP analysis.")
    ap.add_argument("--threshold", type=float, default=0.5, help="alert threshold used live")
    args = ap.parse_args()

    df = load_scores()
    df["infra_type"] = df["registrable"].map(infra_type)
    n_total = len(df)
    alerts = df[df["final_score"] >= args.threshold].copy()
    n_alerts = len(alerts)

    results: dict = {
        "n_unique_registrables_scored": n_total,
        "alert_threshold": args.threshold,
        "n_alerts": n_alerts,
        "alert_rate": round(n_alerts / n_total, 5) if n_total else None,
    }

    # ---- oracle corroboration (from label_alerts outputs) -----------------
    if os.path.exists(LABELS_CSV):
        lab = pd.read_csv(LABELS_CSV)
        vt_mal = pd.to_numeric(lab.get("vt_malicious"), errors="coerce").fillna(0)
        feed = lab.get("feed_confirmed", pd.Series([""] * len(lab))).fillna("").astype(str)
        results["oracle"] = {
            "n_labeled_alerts": int(len(lab)),
            "vt_confirmed_malicious": int((vt_mal >= 2).sum()),
            "feed_confirmed": int((feed.str.len() > 0).sum()),
        }

    # ---- infrastructure breakdown of the alert set ------------------------
    infra = defaultdict(lambda: {"n": 0, "mean_score": 0.0, "examples": []})
    for r in alerts.itertuples():
        b = infra[r.infra_type]
        b["n"] += 1
        b["mean_score"] += r.final_score
        if len(b["examples"]) < 3:
            b["examples"].append(r.registrable[:60])
    for b in infra.values():
        b["mean_score"] = round(b["mean_score"] / b["n"], 4)
    results["alert_infra_breakdown"] = dict(sorted(infra.items(), key=lambda kv: -kv[1]["n"]))
    n_benign_infra = sum(v["n"] for k, v in infra.items() if k in INFRA_BENIGN_TYPES)
    results["alerts_on_benign_infra_patterns"] = n_benign_infra

    # ---- threshold sweep: alert count + composition -----------------------
    sweep = {}
    for t in [round(x, 3) for x in [0.50, 0.52, 0.54, 0.56, 0.58]]:
        sub = df[df["final_score"] >= t]
        by_infra = sub["infra_type"].value_counts().to_dict()
        n_benign = sum(v for k, v in by_infra.items() if k in INFRA_BENIGN_TYPES)
        sweep[str(t)] = {
            "n_alerts": int(len(sub)),
            "n_custom_domain": int(by_infra.get("custom_domain", 0)),
            "n_benign_infra_pattern": int(n_benign),
            "pct_benign_infra": round(100 * n_benign / max(len(sub), 1), 1),
        }
    results["threshold_sweep"] = sweep

    # ---- base-rate framing -------------------------------------------------
    results["base_rate_note"] = {
        "eval_set_positive_rate": 0.171,      # 506 / 2954
        "ct_stream_positive_rate_est": 0.001,  # ~0.1% typical CT phishing prevalence
        "implication": ("fusion threshold calibrated at 17% positives cannot hold "
                        "precision at ~0.1% live prevalence; alert set is dominated "
                        "by benign infrastructure with long/random subdomains"),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ---- console -----------------------------------------------------------
    print(f"=== Live CT-stream deployment analysis (threshold {args.threshold}) ===")
    print(f"  unique registrables scored : {n_total:,}")
    print(f"  alerts                     : {n_alerts}  (rate {results['alert_rate']:.4%})")
    if "oracle" in results:
        o = results["oracle"]
        print(f"  VT-confirmed / feed-confirmed : {o['vt_confirmed_malicious']} / "
              f"{o['feed_confirmed']}  of {o['n_labeled_alerts']}")

    print(f"\n--- alert infrastructure type (host suffix is verifiable, not a phishing label) ---")
    for k, v in results["alert_infra_breakdown"].items():
        tag = "  (benign host pattern)" if k in INFRA_BENIGN_TYPES else ""
        print(f"  {k:22s} n={v['n']:<3d} mean_score={v['mean_score']:.3f}{tag}")
    print(f"  -> {n_benign_infra}/{n_alerts} alerts are on host patterns not indicative of phishing")

    print(f"\n--- threshold sweep (alert count + composition) ---")
    print(f"  {'thr':>5s} {'alerts':>7s} {'custom':>7s} {'benign-infra':>13s} {'%benign':>8s}")
    for t, s in sweep.items():
        print(f"  {t:>5s} {s['n_alerts']:>7d} {s['n_custom_domain']:>7d} "
              f"{s['n_benign_infra_pattern']:>13d} {s['pct_benign_infra']:>7.1f}%")

    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
