"""
build_model_a_corpus_v2.py — string-normalized, confound-controlled Model A corpus.

v1 (build_model_a_corpus.py) removed the TLD confound (I(label;TLD) -> 0) but
left a bigger one untouched: the benign side (Tranco) is bare registrable
domains while the phishing side (openphish/urlhaus/phishstats) kept full
URL-derived hostnames and even concatenated multi-hostname garbage. On v1
corpora, domain_length alone scored AUC 0.887 — the features were separating
SOURCE FORMATTING, not phishing. Under eSLD normalization that collapses to
0.579 (char_substitution_count: 0.658 -> 0.525).

v2 applies the same matching discipline one level down:

  1. NORMALIZE — strip scheme/path/port; reduce BOTH classes to the
     registrable domain via the Public Suffix List (tldextract, bundled
     snapshot only, network fetch disabled for reproducibility).
     PSL PRIVATE section is INCLUDED deliberately: the attacker's unit of
     control is the registrable under the private suffix (evil.github.io
     stays evil.github.io; benign rows that ARE private suffixes, like
     blogspot.com, resolve to nothing and are filtered).
  2. FILTER — one pass, counted: no registrable (IPs, single-label,
     suffix-only), non-LDH labels.
  3. DEDUP — unique registrables per class; cross-class ambiguous dropped.
  4. MATCH — three modes so the matching-on-confound trap is measurable:
        naive    : random balanced (no matching; natural post-norm skews kept)
        tld      : within-TLD matched (v1 protocol on normalized strings)
        tld_len  : within (TLD x SLD-length-bin) matched (also kills length)
  5. DIAGNOSE — I(label;TLD) + single-feature AUC of length/entropy on the
     final corpus (the residual-confound gauges).
  6. FREEZE — manifest with sha256 of outputs, PSL/tldextract provenance,
     parameters, filter counts, seed.

Scope consequence (deliberate): after eSLD reduction there is no subdomain
information, so Model A trained on v2 detects REGISTRABLE-DOMAIN-INTRINSIC
phishing signal only. Subdomain-abuse (paypal.login.evil.com) is a different
model with a different (full-hostname) corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from features.feature_builder import build_model_a_features  # noqa: E402
from ml.feature_contract import MODEL_A_FEATURES  # noqa: E402

import tldextract  # noqa: E402

DEFAULT_SOURCES = [
    os.path.join(_ROOT, "data", "raw", "domains_raw.csv"),
    os.path.join(_ROOT, "data", "raw", "domains.csv"),
]
OUT_DIR = os.path.join(_ROOT, "data", "processed")

# Offline, reproducible PSL: bundled snapshot only, PRIVATE section included.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

_LDH = set("abcdefghijklmnopqrstuvwxyz0123456789-.")


# ---------------------------------------------------------------------------
# Stage 1+2: normalize + filter (single pass, counted)
# ---------------------------------------------------------------------------

def to_registrable(raw: str, counters: Counter | None = None) -> str | None:
    """Reduce a raw host/URL to its registrable domain via the PSL.

    This is the SHARED normalization used at both corpus-build time and live
    inference (ml/predict_live.py), so the string a model trains on and the
    string it scores are produced by byte-identical code. Pass `counters` at
    build time for the filtered-row diagnostics; omit it at inference.
    """
    s = str(raw).strip().lower()
    if not s:
        if counters is not None:
            counters["empty"] += 1
        return None
    if "://" in s:
        s = s.split("://", 1)[1]
    s = s.split("/")[0].split("?")[0].split(":")[0]
    ext = _EXTRACT(s)
    reg = ext.top_domain_under_public_suffix
    if not reg:
        if counters is not None:
            counters["no_registrable"] += 1  # IPs, single-label, suffix-only
        return None
    if not set(reg) <= _LDH or reg.startswith("-") or ".." in reg:
        if counters is not None:
            counters["non_ldh"] += 1
        return None
    if counters is not None:
        counters["kept"] += 1
    return reg


# Back-compat alias: the corpus build calls this with a required counters arg,
# so the frozen manifest's filter_counts reproduce byte-for-byte.
def normalize_registrable(raw: str, counters: Counter) -> str | None:
    return to_registrable(raw, counters)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _entropy(s: str) -> float:
    s = s.replace(".", "")
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _label_entropy(y: pd.Series) -> float:
    p = y.value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum())


def _mi_label_tld(df: pd.DataFrame) -> float:
    n = len(df)
    if n == 0:
        return 0.0
    p_y = df["label"].value_counts(normalize=True).to_dict()
    mi = 0.0
    for _, grp in df.groupby("tld"):
        p_t = len(grp) / n
        for y_val, p_yt in grp["label"].value_counts(normalize=True).items():
            if p_yt > 0 and p_y.get(y_val, 0) > 0:
                mi += p_t * p_yt * math.log2(p_yt / p_y[y_val])
    return mi


def confound_gauges(df: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score
    y = df["label"].values
    L = df["domain"].str.len().values
    E = df["domain"].map(_entropy).values
    hy = _label_entropy(df["label"])
    mi = _mi_label_tld(df)
    return {
        "I_label_tld_bits": round(mi, 4),
        "I_label_tld_pct_of_H": round(100 * mi / max(hy, 1e-9), 2),
        "auc_domain_length": round(float(roc_auc_score(y, L)), 4),
        "auc_char_entropy": round(float(roc_auc_score(y, E)), 4),
    }


# ---------------------------------------------------------------------------
# Stage 4: matching modes
# ---------------------------------------------------------------------------

def _sld_len_bin(reg: str, suffix: str, width: int = 2, cap: int = 20) -> int:
    sld_len = len(reg) - (len(suffix) + 1)
    return min(max(sld_len, 1), cap) // width


def build_corpus(pool: pd.DataFrame, mode: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if mode == "naive":
        p = pool[pool.label == 1]
        b = pool[pool.label == 0]
        n = min(len(p), len(b))
        return pd.concat([
            p.sample(n=n, random_state=seed),
            b.sample(n=n, random_state=seed + 1),
        ], ignore_index=True)

    if mode == "tld":
        keys = ["tld"]
    elif mode == "tld_len":
        keys = ["tld", "len_bin"]
    else:
        raise ValueError(mode)

    keep = []
    for _, grp in pool.groupby(keys):
        p = grp[grp.label == 1]
        b = grp[grp.label == 0]
        if len(p) == 0 or len(b) == 0:
            continue
        n = min(len(p), len(b))
        keep.append(p.sample(n=n, random_state=int(rng.integers(1 << 31))))
        keep.append(b.sample(n=n, random_state=int(rng.integers(1 << 31))))
    return pd.concat(keep, ignore_index=True) if keep else pool.iloc[:0]


# ---------------------------------------------------------------------------
# Stage 6: freeze
# ---------------------------------------------------------------------------

def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _psl_provenance() -> dict:
    prov = {"tldextract_version": tldextract.__version__,
            "private_section_included": True,
            "suffix_list_source": "bundled snapshot (network fetch disabled)"}
    try:  # hash the bundled snapshot for pinning
        import tldextract as te
        pkg_dir = os.path.dirname(te.__file__)
        snap = os.path.join(pkg_dir, ".tld_set_snapshot")
        for cand in (snap, snap + ".json"):
            if os.path.exists(cand):
                prov["bundled_snapshot_sha256"] = _sha256(cand)
                break
    except Exception:
        pass
    return prov


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build the v2 normalized Model A corpora.")
    ap.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--modes", nargs="*", default=["naive", "tld", "tld_len"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # ---- load + normalize + filter (one pass) ----
    counters = Counter()
    frames = []
    for f in args.sources:
        if not os.path.exists(f):
            print(f"(skip missing {f})")
            continue
        frames.append(pd.read_csv(f, usecols=lambda c: c in ("domain", "label")))
    raw = pd.concat(frames, ignore_index=True).dropna(subset=["domain", "label"])
    raw["label"] = raw["label"].astype(int)
    print(f"raw rows: {len(raw)}")

    raw["domain"] = raw["domain"].map(lambda d: normalize_registrable(d, counters))
    pool = raw.dropna(subset=["domain"])
    print(f"filter counts: {dict(counters)}")

    # dedup per class at the REGISTRABLE level; drop cross-class ambiguous
    pool = pool.drop_duplicates(subset=["domain", "label"])
    amb = pool["domain"][pool.duplicated("domain", keep=False)].unique()
    pool = pool[~pool["domain"].isin(amb)].copy()
    ext = pool["domain"].map(_EXTRACT)
    pool["tld"] = ext.map(lambda e: e.suffix)
    pool["len_bin"] = [
        _sld_len_bin(d, s) for d, s in zip(pool["domain"], pool["tld"])
    ]
    print(f"normalized pool: {len(pool)} unique registrables "
          f"({int((pool.label==1).sum())} phish / {int((pool.label==0).sum())} benign), "
          f"cross-class ambiguous dropped: {len(amb)}")
    print(f"pool gauges: {confound_gauges(pool)}")

    manifest = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "sources": args.sources,
        "filter_counts": dict(counters),
        "cross_class_ambiguous_dropped": int(len(amb)),
        "psl": _psl_provenance(),
        "scope_note": "registrable-domain-intrinsic signal only; subdomain "
                      "information deliberately removed (see module docstring)",
        "corpora": {},
    }

    for mode in args.modes:
        corpus = build_corpus(pool[["domain", "label", "tld", "len_bin"]], mode, args.seed)
        gauges = confound_gauges(corpus)
        print(f"\n[{mode}] {len(corpus)} rows "
              f"({int((corpus.label==1).sum())} phish / {int((corpus.label==0).sum())} benign)")
        print(f"[{mode}] gauges: {gauges}")

        feats = corpus["domain"].apply(build_model_a_features).apply(pd.Series)[MODEL_A_FEATURES]
        out = pd.concat([corpus[["domain", "label"]].reset_index(drop=True), feats], axis=1)

        f_feat = os.path.join(OUT_DIR, f"model_a_v2_{mode}_dataset.csv")
        f_corp = os.path.join(OUT_DIR, f"model_a_v2_{mode}_corpus.csv")
        os.makedirs(OUT_DIR, exist_ok=True)
        out.to_csv(f_feat, index=False)
        corpus[["domain", "label"]].to_csv(f_corp, index=False)

        manifest["corpora"][mode] = {
            "rows": int(len(corpus)),
            "per_class": int((corpus.label == 1).sum()),
            "gauges": gauges,
            "dataset_csv": os.path.basename(f_feat),
            "dataset_sha256": _sha256(f_feat),
            "corpus_csv": os.path.basename(f_corp),
            "corpus_sha256": _sha256(f_corp),
        }
        print(f"[{mode}] wrote {f_feat}")

    man_path = os.path.join(OUT_DIR, "model_a_v2_manifest.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nfroze manifest -> {man_path}")


if __name__ == "__main__":
    main()
