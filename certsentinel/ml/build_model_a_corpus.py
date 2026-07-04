"""
build_model_a_corpus.py — assemble a TLD-confound-controlled Model A corpus.

Motivation (journal-grade): in the naive PhishTank-vs-Tranco pairing the TLD is
a confounder — benign is .com-heavy, phishing spans cheap TLDs — so a classifier
can shortcut "unusual TLD => phishing" (I(label;TLD) ~= 13% of label entropy)
without learning brand/typosquat signal. We do NOT delete the TLD features
(TLD abuse rate is a real, literature-backed signal); instead we remove TLD's
SPURIOUS predictive power from the training distribution via within-TLD matched
sampling, so P(phishing | TLD) ~= const across TLDs and the model is forced onto
content features. We report I(label;TLD) before and after to prove it.

Pipeline:
  1. ingest phishing + benign domain lists (label already present),
  2. normalise to hostname, drop IPs / invalid / www-variant + cross-class dupes,
  3. bucket by TLD; within each shared TLD sample min(n_phish, n_benign) * ratio,
  4. report I(label;TLD) and per-TLD counts before vs after,
  5. compute the 10 Model A features via the shared builder,
  6. write the feature matrix (for train_model_a) + a plain domain,label corpus
     (for the char-transformer).

No enrichment / network. Deterministic (seeded).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from urllib.parse import urlparse

import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from features.feature_builder import build_model_a_features  # noqa: E402
from ml.feature_contract import MODEL_A_FEATURES  # noqa: E402

DEFAULT_SOURCES = [
    os.path.join(_ROOT, "data", "raw", "domains_raw.csv"),
    os.path.join(_ROOT, "data", "raw", "domains.csv"),
]
OUT_FEATURES = os.path.join(_ROOT, "data", "processed", "model_a_dataset_matched.csv")
OUT_CORPUS = os.path.join(_ROOT, "data", "processed", "model_a_corpus_matched.csv")


def _normalise(d: str) -> str | None:
    d = str(d).strip().lower()
    if not d:
        return None
    if "://" in d:
        d = urlparse(d).hostname or d
    d = d.split("/")[0].split(":")[0]
    if d.startswith("www."):
        d = d[4:]
    if not d or "." not in d:
        return None
    if d.replace(".", "").isdigit():  # IPv4
        return None
    return d


def _tld(d: str) -> str:
    return d.rsplit(".", 1)[-1]


def _mutual_info_label_tld(df: pd.DataFrame) -> float:
    """I(label; TLD) in bits."""
    n = len(df)
    if n == 0:
        return 0.0
    p_y = df["label"].value_counts(normalize=True).to_dict()
    mi = 0.0
    for tld, grp in df.groupby("tld"):
        p_t = len(grp) / n
        p_y_given_t = grp["label"].value_counts(normalize=True).to_dict()
        for y, p_yt in p_y_given_t.items():
            if p_yt > 0 and p_y.get(y, 0) > 0:
                mi += p_t * p_yt * math.log2(p_yt / p_y[y])
    return mi


def _label_entropy(df: pd.DataFrame) -> float:
    p = df["label"].value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum())


def load_pool(sources: list[str]) -> pd.DataFrame:
    frames = []
    for f in sources:
        if not os.path.exists(f):
            print(f"  (skip missing source {f})")
            continue
        frames.append(pd.read_csv(f, usecols=lambda c: c in ("domain", "label")))
    df = pd.concat(frames, ignore_index=True).dropna(subset=["domain", "label"])
    df["label"] = df["label"].astype(int)
    df["domain"] = df["domain"].map(_normalise)
    df = df.dropna(subset=["domain"])
    # dedup within class; drop cross-class ambiguous domains
    df = df.drop_duplicates(subset=["domain", "label"])
    ambiguous = df["domain"][df.duplicated("domain", keep=False)].unique()
    df = df[~df["domain"].isin(ambiguous)].copy()
    df["tld"] = df["domain"].map(_tld)
    return df


def match_within_tld(df: pd.DataFrame, ratio: float, seed: int) -> pd.DataFrame:
    """For each shared TLD, keep min(n_phish, n_benign) phishing and
    ratio*that many benign (capped at available)."""
    rng = np.random.default_rng(seed)
    keep = []
    for tld, grp in df.groupby("tld"):
        p = grp[grp.label == 1]
        b = grp[grp.label == 0]
        if len(p) == 0 or len(b) == 0:
            continue  # phishing-only / benign-only TLD -> excluded
        n_p = min(len(p), len(b))
        n_b = min(len(b), int(round(n_p * ratio)))
        keep.append(p.sample(n=n_p, random_state=int(rng.integers(1 << 31))))
        keep.append(b.sample(n=n_b, random_state=int(rng.integers(1 << 31))))
    return pd.concat(keep, ignore_index=True) if keep else df.iloc[:0]


def sample_naive(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Draw `per_class` phishing and `per_class` benign at RANDOM — natural,
    cross-class-imbalanced TLD distributions preserved (the confound is left
    in). Same size & class balance as the matched corpus so M1-vs-M3 isolates
    the effect of within-TLD matching alone."""
    p = df[df.label == 1]
    b = df[df.label == 0]
    n = min(per_class, len(p), len(b))
    return pd.concat([
        p.sample(n=n, random_state=seed),
        b.sample(n=n, random_state=seed + 1),
    ], ignore_index=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build a Model A corpus (TLD-matched or naive).")
    ap.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--mode", choices=["matched", "naive"], default="matched",
                    help="matched = within-TLD confound control; naive = random (confound left in)")
    ap.add_argument("--per-class", type=int, default=0,
                    help="naive mode: domains per class (0 = match the matched-corpus size)")
    ap.add_argument("--ratio", type=float, default=1.0, help="benign:phishing per TLD (matched mode)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-features", default="")
    ap.add_argument("--out-corpus", default="")
    args = ap.parse_args()

    out_features = args.out_features or os.path.join(
        _ROOT, "data", "processed", f"model_a_dataset_{args.mode}.csv")
    out_corpus = args.out_corpus or os.path.join(
        _ROOT, "data", "processed", f"model_a_corpus_{args.mode}.csv")

    print("loading pool ...")
    pool = load_pool(args.sources)
    Hy = _label_entropy(pool)
    mi_before = _mutual_info_label_tld(pool)
    print(f"pool: {len(pool)} domains "
          f"({int((pool.label==1).sum())} phish / {int((pool.label==0).sum())} benign)")
    print(f"I(label;TLD) in full pool = {mi_before:.4f} bits "
          f"= {100*mi_before/Hy:.1f}% of H(label)={Hy:.3f}")

    if args.mode == "matched":
        corpus = match_within_tld(pool, args.ratio, args.seed)
    else:
        # size-match to the matched corpus so M1-vs-M3 differs ONLY in matching
        per_class = args.per_class or int((match_within_tld(pool, args.ratio, args.seed).label == 1).sum())
        corpus = sample_naive(pool, per_class, args.seed)

    Hy_m = _label_entropy(corpus)
    mi_after = _mutual_info_label_tld(corpus)
    print(f"\n{args.mode} corpus: {len(corpus)} domains "
          f"({int((corpus.label==1).sum())} phish / {int((corpus.label==0).sum())} benign)")
    print(f"I(label;TLD) in corpus = {mi_after:.4f} bits "
          f"= {100*mi_after/max(Hy_m,1e-9):.1f}% of H(label)={Hy_m:.3f}")
    if args.mode == "matched":
        print(f"  -> TLD confound reduced {mi_before/max(mi_after,1e-9):.0f}x")
    else:
        print(f"  -> TLD confound RETAINED (naive baseline)")

    matched = corpus  # reuse downstream naming
    print(f"\ntop TLDs in corpus (phish/benign per TLD):")
    tab = matched.groupby(["tld", "label"]).size().unstack(fill_value=0)
    tab["total"] = tab.sum(axis=1)
    for tld, row in tab.sort_values("total", ascending=False).head(10).iterrows():
        print(f"  {tld:<10} phish={int(row.get(1,0)):>6}  benign={int(row.get(0,0)):>6}")

    # feature-ize
    print(f"\ncomputing {len(MODEL_A_FEATURES)} features for {len(matched)} domains ...")
    feats = matched["domain"].apply(build_model_a_features).apply(pd.Series)[MODEL_A_FEATURES]
    out = pd.concat([matched[["domain", "label"]].reset_index(drop=True), feats], axis=1)

    os.makedirs(os.path.dirname(os.path.abspath(out_features)), exist_ok=True)
    out.to_csv(out_features, index=False)
    matched[["domain", "label"]].to_csv(out_corpus, index=False)
    print(f"\nwrote feature matrix -> {out_features}")
    print(f"wrote plain corpus  -> {out_corpus}  (for the char-transformer)")


if __name__ == "__main__":
    main()
