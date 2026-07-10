"""
ablate_confounds.py — the confound ablation (paper item: "quantify dishonest").

The paper's methodological claim is that most phishing-detection numbers are
inflated by dataset construction: benign and phishing domains differ in TLD mix
and length long before any "phishing signal" is involved, and a model (or a
single feature) can score high by exploiting that. The v2 corpus builder
produced a graduated series of three corpora from the SAME sources, seed, and
feature extractor, differing ONLY in confound control:

    naive    — random benign vs phishing pairing (how most prior work samples)
    tld      — TLD-matched pairing (I(label;TLD) = 0 by construction)
    tld_len  — TLD- AND length-matched pairing

This script measures, at each level, three layers of apparent signal:
  1. STRUCTURAL confounds — single-feature AUC of properties with no phishing
     semantics at all (registrable length, character entropy, digit ratio,
     hyphen count) plus I(label;TLD) in bits. If these separate classes, the
     corpus — not the detector — is doing the work.
  2. MODEL A FEATURES — single-feature AUC of each engineered threat-intel
     feature. Features that look strong on `naive` and collapse on `tld_len`
     were riding the confound.
  3. TRAINED MODEL — Model A's own held-out test AUC per level, read from the
     existing data/models/model_a_v2_{level}_metrics.json (each was trained
     and evaluated on its level; no retraining here).

The output table IS the methodology argument: reading any column left to right
shows how much of the "detection" evaporates as the evaluation gets honest.
n ≈ 80–100k per level, so AUC standard errors are < 0.005 and CIs are omitted.

Output: data/processed/confound_ablation.json + console table.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

LEVELS = [
    ("naive",   "random pairing (typical prior-work sampling)"),
    ("tld",     "TLD-matched (I(label;TLD)=0)"),
    ("tld_len", "TLD + length matched"),
]

# The 10 Model A features, minus the categorical tld_category (no scalar AUC).
MODEL_A_NUMERIC = [
    "tld_risk_score", "brand_keyword_present", "brand_in_subdomain",
    "edit_distance", "brand_edit_min_normalized", "char_substitution_count",
    "homograph_confusable_count", "suspicious_keyword_count",
    "registrable_domain_in_wordlist",
]


# ---------------------------------------------------------------------------
# Structural confound features (computed from the domain string alone)
# ---------------------------------------------------------------------------

def char_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def structural_features(domains: pd.Series) -> pd.DataFrame:
    d = domains.astype(str)
    return pd.DataFrame({
        "registrable_length": d.str.len(),
        "char_entropy": d.map(char_entropy),
        "digit_ratio": d.str.count(r"\d") / d.str.len().clip(lower=1),
        "hyphen_count": d.str.count("-"),
    })


def mutual_info_label_tld(domains: pd.Series, y: np.ndarray) -> float:
    """I(label; TLD) in bits — how much the TLD alone tells you the label.

    Delegates to the corpus builder's own _EXTRACT / _mi_label_tld so the gauge
    is byte-identical to the manifest's. The builder includes PSL PRIVATE
    suffixes (pages.dev, blogspot.com, ...) as TLDs — that matters: phishing
    concentrates on free-hosting private suffixes, so a last-dot or public-only
    split understates the confound (0.23 vs the true 0.41 bits on naive)."""
    from ml.build_model_a_corpus_v2 import _EXTRACT, _mi_label_tld
    df = pd.DataFrame({"tld": domains.astype(str).map(lambda d: _EXTRACT(d).suffix),
                       "label": y})
    return _mi_label_tld(df)


def sf_auc(y: np.ndarray, x: pd.Series) -> float:
    """Direction-agnostic single-feature AUC (max of AUC, 1-AUC)."""
    x = pd.to_numeric(x, errors="coerce")
    ok = x.notna()
    if ok.sum() < 100 or len(set(y[ok])) < 2:
        return float("nan")
    a = roc_auc_score(y[ok], x[ok])
    return float(max(a, 1 - a))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Confound ablation across corpus-control levels.")
    ap.add_argument("--data-dir", default=os.path.join(_ROOT, "data", "processed"))
    ap.add_argument("--models-dir", default=os.path.join(_ROOT, "data", "models"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "processed", "confound_ablation.json"))
    args = ap.parse_args()

    results: dict = {"levels": {}, "feature_auc_decay": {}, "structural_auc_decay": {},
                     "model_a_test_auc": {}}

    for level, desc in LEVELS:
        path = os.path.join(args.data_dir, f"model_a_v2_{level}_dataset.csv")
        df = pd.read_csv(path)
        y = df["label"].astype(int).to_numpy()
        print(f"[{level}] {len(df):,} rows ({desc})")

        block: dict = {"description": desc, "rows": int(len(df)),
                       "dataset": os.path.basename(path)}

        # 1. structural confounds
        sf = structural_features(df["domain"])
        block["structural"] = {c: round(sf_auc(y, sf[c]), 4) for c in sf.columns}
        block["structural"]["I_label_tld_bits"] = round(mutual_info_label_tld(df["domain"], y), 4)

        # 2. Model A engineered features
        block["model_a_features"] = {c: round(sf_auc(y, df[c]), 4)
                                     for c in MODEL_A_NUMERIC if c in df.columns}

        # 3. trained Model A (existing per-level metrics; no retraining)
        mpath = os.path.join(args.models_dir, f"model_a_v2_{level}_metrics.json")
        with open(mpath, encoding="utf-8") as f:
            m = json.load(f)
        block["model_a_trained"] = {"test_auc": round(m["auc"], 4),
                                    "test_f1": round(m["f1"], 4),
                                    "n_test": m["n_test"],
                                    "com_only_auc": round(m["com_only"]["auc"], 4)}

        results["levels"][level] = block

    # Pivot into decay tables (feature -> [naive, tld, tld_len])
    order = [lv for lv, _ in LEVELS]
    for c in list(results["levels"]["naive"]["structural"].keys()):
        results["structural_auc_decay"][c] = [results["levels"][lv]["structural"][c] for lv in order]
    for c in MODEL_A_NUMERIC:
        results["feature_auc_decay"][c] = [results["levels"][lv]["model_a_features"][c] for lv in order]
    results["model_a_test_auc"] = {lv: results["levels"][lv]["model_a_trained"]["test_auc"] for lv in order}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ---- console table -----------------------------------------------------
    W = 30
    hdr = f"{'':{W}s} {'naive':>8s} {'tld':>8s} {'tld_len':>8s}   {'Δ naive→tld_len':>16s}"
    def row(name, vals, fmt="{:8.4f}"):
        cells = "  ".join(fmt.format(v) if not (isinstance(v, float) and math.isnan(v)) else "     n/a"
                          for v in vals)
        delta = vals[0] - vals[-1] if not any(isinstance(v, float) and math.isnan(v) for v in (vals[0], vals[-1])) else float("nan")
        return f"{name:{W}s} {cells}   {delta:+16.4f}"

    print("\n=== STRUCTURAL confounds (single-feature AUC; no phishing semantics) ===")
    print(hdr)
    for c, vals in results["structural_auc_decay"].items():
        if c == "I_label_tld_bits":
            print(row(c + " (bits)", vals))
        else:
            print(row(c, vals))

    print("\n=== MODEL A engineered features (single-feature AUC) ===")
    print(hdr)
    for c, vals in sorted(results["feature_auc_decay"].items(), key=lambda kv: -(kv[1][0] or 0)):
        print(row(c, vals))

    print("\n=== TRAINED Model A (held-out test AUC, per level) ===")
    print(hdr)
    print(row("model_a_xgboost", [results['model_a_test_auc'][lv] for lv in order]))

    naive_auc = results["model_a_test_auc"]["naive"]
    honest_auc = results["model_a_test_auc"]["tld_len"]
    print(f"\nVERDICT: the same features + model + sources score {naive_auc:.3f} under naive "
          f"sampling and {honest_auc:.3f} once TLD and length confounds are controlled — "
          f"{naive_auc - honest_auc:.3f} AUC ({100*(naive_auc-honest_auc)/(naive_auc-0.5):.0f}% of the "
          f"apparent above-chance signal) was dataset construction, not phishing detection.")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
