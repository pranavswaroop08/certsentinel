"""
build_model_a_dataset.py — build the Model A training matrix from the labelled
corpus.

The labelled CSVs (url/phishing.csv, url/benign.csv) are used ONLY for their
`domain` and `label` columns. All 10 Model A features are recomputed fresh from
the domain string via features.feature_builder.build_model_a_features — the
exact function the live inference path will use — so training and inference can
never drift, and no stale old-builder columns leak in.

No network access. Certificate, graph and enrichment columns are ignored:
cert/graph belong to Model B; enrichment is dead or leaky in this corpus.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from features.feature_builder import build_model_a_features  # noqa: E402
from ml.feature_contract import MODEL_A_FEATURES  # noqa: E402

DEFAULT_PHISH = os.path.join(_ROOT, "url", "phishing.csv")
DEFAULT_BENIGN = os.path.join(_ROOT, "url", "benign.csv")
DEFAULT_OUT = os.path.join(_ROOT, "data", "processed", "model_a_dataset.csv")


def build(phish_csv: str, benign_csv: str) -> pd.DataFrame:
    frames = []
    for path in (phish_csv, benign_csv):
        if not os.path.exists(path):
            raise FileNotFoundError(f"labelled file not found: {path}")
        f = pd.read_csv(path, usecols=lambda c: c in ("domain", "label"))
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)

    if "domain" not in df.columns or "label" not in df.columns:
        raise ValueError("labelled data must contain 'domain' and 'label' columns")

    df = df.dropna(subset=["domain"]).copy()
    df["domain"] = df["domain"].astype(str)
    df["label"] = df["label"].astype(int)

    feats = df["domain"].apply(build_model_a_features).apply(pd.Series)
    # enforce contract order
    feats = feats[MODEL_A_FEATURES]

    out = pd.concat([df[["domain", "label"]].reset_index(drop=True), feats], axis=1)
    return out


def _report(df: pd.DataFrame) -> None:
    n = len(df)
    pos = int((df["label"] == 1).sum())
    neg = int((df["label"] == 0).sum())
    print(f"rows: {n}  (phishing={pos}, benign={neg}, pos_rate={pos / n:.3f})")
    print(f"columns: {df.shape[1]} ({len(MODEL_A_FEATURES)} features + domain + label)")
    print("\nper-feature class separation:")
    print(f"  {'feature':<32}{'mean_phish':>12}{'mean_benign':>12}{'|diff|':>10}")
    gp = df[df["label"] == 1]
    gb = df[df["label"] == 0]
    for c in MODEL_A_FEATURES:
        mp, mb = gp[c].mean(), gb[c].mean()
        print(f"  {c:<32}{mp:>12.3f}{mb:>12.3f}{abs(mp - mb):>10.3f}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build the Model A training matrix.")
    ap.add_argument("--phishing", default=DEFAULT_PHISH)
    ap.add_argument("--benign", default=DEFAULT_BENIGN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    df = build(args.phishing, args.benign)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}")
    _report(df)


if __name__ == "__main__":
    main()
