"""
collect_fusion_eval.py — build the aliveness-matched multimodal measurement set
(docs/fusion_measurement_protocol.md).

One row per surviving domain carrying ALL THREE signals: the registrable string
(transformer + Model A), live cert metadata (Model B cert side), and live
enrichment/graph features (Model B infra side), plus a label from source
membership.

The design constraint that shapes everything here is §2 of the protocol: both
classes pass the SAME liveness gate (DNS resolves AND a TLS handshake returns a
parseable cert), so "is it alive" carries zero class information. Dead domains
are DROPPED from both classes — never silently degraded into distinctive
default feature values (the aliveness leak that killed naive enrichment).

Pipeline:
  1. CANDIDATES  — phishing: recent OpenPhish + URLhaus *online* feeds (never a
                   stale local dump); benign: Tranco sampled beyond the head.
  2. NORMALIZE   — to_registrable (byte-identical to corpus build + live
                   inference), dedup per class, drop cross-class ambiguous.
  3. TRAIN-DEDUP — drop registrables present in the frozen v2 corpora so fusion
                   is never measured on rows the models may have memorized (§5.2).
  4. GATE        — DNS then TLS, identically for both classes, drop reason
                   logged per candidate (auditable per-class pass rates, §3.2).
  5. EXTRACT     — two passes: first record every survivor's cert + enrichment
                   into the RuntimeTracker, then build the 38-col FeatureVector.
                   Two passes matter: graph features (shared_ip_count, ns_degree,
                   component size) must see the WHOLE collected population, not
                   just the rows processed so far.
  6. DIAGNOSE    — §4 gauges: per-class pass rates, I(label;TLD), single-feature
                   AUC of the freshness proxies (domain_age_hours,
                   hours_since_issuance) — if freshness separates classes it is
                   a new confound to bin on, not a feature.
  7. FREEZE      — manifest with feed snapshot dates, counts, timeouts, seed,
                   sha256 of the output CSV.

Politeness: one TLS handshake per host (hosts are unique), fixed timeouts,
bounded worker pools; RDAP enrichment runs on a smaller pool with jitter so
per-TLD registry endpoints aren't hammered.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

from features.feature_builder import build_features  # noqa: E402
from features.runtime_tracker import RuntimeTracker  # noqa: E402
from features.enrichment import EnrichmentProvider  # noqa: E402
from parsing.live_cert import probe  # noqa: E402
from parsing.x509_parser import parse_certificate  # noqa: E402
from ml.build_model_a_corpus_v2 import to_registrable  # noqa: E402

# Phishing feeds must be ONLINE/recent (§3.1): stale dumps are mostly dead and
# would fail the gate en masse, collapsing the phishing side.
OPENPHISH_URL = "https://openphish.com/feed.txt"
URLHAUS_ONLINE_URL = "https://urlhaus.abuse.ch/downloads/text_online/"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"

OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

# Frozen training corpora to dedup against (§5.2 — no registrable overlap
# between model training data and this measurement set).
TRAIN_CORPORA = [
    os.path.join(OUT_DIR, "model_a_v2_naive_corpus.csv"),
    os.path.join(OUT_DIR, "model_a_v2_tld_corpus.csv"),
    os.path.join(OUT_DIR, "model_a_v2_tld_len_corpus.csv"),
]


# ---------------------------------------------------------------------------
# Stage 1: candidates
# ---------------------------------------------------------------------------

def fetch_phishing_candidates(session: requests.Session, cap: int) -> tuple[list[tuple[str, str]], dict]:
    """Recent phishing URLs from OpenPhish + URLhaus online feeds.
    Returns [(raw_url, source)], plus per-feed fetch metadata for the manifest."""
    entries: list[tuple[str, str]] = []
    meta: dict = {}

    for name, url in [("openphish", OPENPHISH_URL), ("urlhaus_online", URLHAUS_ONLINE_URL)]:
        fetched_at = datetime.now(timezone.utc).isoformat()
        try:
            r = session.get(url, timeout=30)
            r.raise_for_status()
            lines = [ln.strip() for ln in r.text.splitlines()
                     if ln.strip() and not ln.startswith("#")]
            entries.extend((ln, name) for ln in lines)
            meta[name] = {"url": url, "fetched_at": fetched_at, "raw_lines": len(lines)}
            print(f"  {name}: {len(lines):,} URLs")
        except Exception as e:
            meta[name] = {"url": url, "fetched_at": fetched_at, "error": str(e)}
            print(f"  {name}: FAILED ({e})")

    if cap and len(entries) > cap:
        entries = entries[:cap]  # feeds are newest-first; keep the freshest
    return entries, meta


def fetch_benign_candidates(session: requests.Session, n: int, min_rank: int,
                            max_rank: int, seed: int) -> tuple[list[tuple[str, str]], dict]:
    """Tranco domains sampled uniformly from ranks [min_rank, max_rank] —
    beyond the head to avoid only-giants infrastructure bias (§3.1)."""
    fetched_at = datetime.now(timezone.utc).isoformat()
    print(f"  downloading Tranco top-1M ...")
    r = session.get(TRANCO_URL, timeout=120)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        with zf.open(zf.namelist()[0]) as f:
            df = pd.read_csv(f, names=["rank", "domain"])

    window = df[(df["rank"] >= min_rank) & (df["rank"] <= max_rank)]
    sample = window.sample(n=min(n, len(window)), random_state=seed)
    meta = {"url": TRANCO_URL, "fetched_at": fetched_at, "total_rows": len(df),
            "rank_window": [min_rank, max_rank], "sampled": len(sample), "seed": seed}
    print(f"  tranco: {len(sample):,} sampled from ranks {min_rank}-{max_rank}")
    return [(d, "tranco") for d in sample["domain"].astype(str)], meta


# ---------------------------------------------------------------------------
# Stage 2+3: normalize, dedup, train-dedup
# ---------------------------------------------------------------------------

def normalize_candidates(phish_raw, benign_raw) -> tuple[pd.DataFrame, dict]:
    counters = {"phish": Counter(), "benign": Counter()}

    def norm(entries, cls):
        out = {}
        for raw, source in entries:
            reg = to_registrable(raw, counters[cls])
            if reg and reg not in out:
                out[reg] = source
        return out

    phish = norm(phish_raw, "phish")
    benign = norm(benign_raw, "benign")

    ambiguous = set(phish) & set(benign)
    for reg in ambiguous:
        del phish[reg]
        del benign[reg]

    rows = ([{"registrable": r, "label": 1, "source": s} for r, s in phish.items()]
            + [{"registrable": r, "label": 0, "source": s} for r, s in benign.items()])
    df = pd.DataFrame(rows)

    stats = {
        "filter_counts": {k: dict(v) for k, v in counters.items()},
        "cross_class_ambiguous_dropped": len(ambiguous),
        "unique_phish": len(phish), "unique_benign": len(benign),
    }
    return df, stats


def dedup_against_training(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    train_regs: set[str] = set()
    used = []
    for path in TRAIN_CORPORA:
        if os.path.exists(path):
            train_regs |= set(pd.read_csv(path)["domain"].astype(str))
            used.append(os.path.basename(path))
    before = len(df)
    df = df[~df["registrable"].isin(train_regs)].reset_index(drop=True)
    stats = {"train_corpora": used, "train_registrables": len(train_regs),
             "dropped_overlap": before - len(df)}
    print(f"  train-dedup: dropped {before - len(df):,} overlapping registrables "
          f"({len(df):,} candidates remain)")
    return df, stats


# ---------------------------------------------------------------------------
# Stage 4: the liveness gate (identical for both classes, reasons logged)
# ---------------------------------------------------------------------------

def gate_one(reg: str, enricher: EnrichmentProvider, timeout: float) -> tuple[str, str, bytes | None]:
    """Apply the two-step gate to one registrable. Returns (reg, outcome, der).
    Outcome is 'pass', 'dns_fail', or 'tls_fail' — the §3.2 audit record."""
    dns = enricher.get_dns_info(reg)
    if not dns.get("ips"):
        return reg, "dns_fail", None
    res = probe(reg, timeout=timeout)
    if not res.alive:
        return reg, "tls_fail", None
    return reg, "pass", res.cert_der


def run_gate(df: pd.DataFrame, enricher: EnrichmentProvider, timeout: float,
             workers: int) -> tuple[pd.DataFrame, dict[str, bytes]]:
    print(f"\nLiveness gate: {len(df):,} candidates, {workers} workers, "
          f"timeout {timeout}s ...")
    outcomes: dict[str, str] = {}
    certs: dict[str, bytes] = {}
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(gate_one, reg, enricher, timeout): reg
                   for reg in df["registrable"]}
        for i, fut in enumerate(as_completed(futures), 1):
            reg, outcome, der = fut.result()
            outcomes[reg] = outcome
            if der:
                certs[reg] = der
            if i % 200 == 0 or i == len(futures):
                print(f"  gated {i}/{len(futures)} ({time.time() - t0:.0f}s)")

    df = df.copy()
    df["gate"] = df["registrable"].map(outcomes)
    return df, certs


# ---------------------------------------------------------------------------
# Stage 5: extraction (two passes over the survivors)
# ---------------------------------------------------------------------------

class _CertView:
    """ParsedCertificate is a frozen dataclass, so the `cert_serial` name that
    build_features/RuntimeTracker expect can't be assigned onto it. This adapter
    exposes exactly the fields build_features reads, with None-safe defaults."""

    def __init__(self, p):
        self.issuer_cn = p.issuer_cn or ""
        self.issuer_org = p.issuer_org or ""
        self.validity_days = p.validity_days or 0
        self.san_count = p.san_count
        self.wildcard_present = p.wildcard_present
        self.not_before = p.not_before
        self.cert_serial = p.serial_number


def enrich_one(reg: str, enricher: EnrichmentProvider, jitter: float) -> tuple[str, dict]:
    time.sleep(random.random() * jitter)  # politeness toward per-TLD RDAP endpoints
    return reg, enricher.enrich_domain(reg)


def extract_features(survivors: pd.DataFrame, certs: dict[str, bytes],
                     enricher: EnrichmentProvider, enrich_workers: int,
                     jitter: float) -> pd.DataFrame:
    # Parse certs (local, fast)
    parsed = {}
    for reg in survivors["registrable"]:
        try:
            parsed[reg] = _CertView(parse_certificate(certs[reg]))
        except Exception as e:
            print(f"  cert parse failed for {reg}: {e}")

    # Enrichment (network, bounded pool)
    print(f"\nEnrichment (RDAP/DNS/ASN): {len(parsed):,} survivors, "
          f"{enrich_workers} workers ...")
    enrichments: dict[str, dict] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=enrich_workers) as ex:
        futures = {ex.submit(enrich_one, reg, enricher, jitter): reg for reg in parsed}
        for i, fut in enumerate(as_completed(futures), 1):
            reg, enrich = fut.result()
            enrichments[reg] = enrich
            if i % 100 == 0 or i == len(futures):
                print(f"  enriched {i}/{len(futures)} ({time.time() - t0:.0f}s)")

    # Pass 1 — record the whole population into the tracker so graph features
    # are computed against the full collected set, not a prefix of it.
    tracker = RuntimeTracker()
    for reg, p in parsed.items():
        tracker.record_cert(reg, p.cert_serial, p.issuer_cn or "", "live_fetch")
        tracker.record_first_seen(reg)
        enrich = enrichments.get(reg, {})
        for ip in enrich.get("ips", []):
            tracker.record_ip(reg, ip)
        for ns in enrich.get("nameservers", []):
            tracker.record_ns(reg, ns)
        if enrich.get("asn"):
            tracker.record_asn(reg, enrich["asn"])

    # Pass 2 — build the 38-col FeatureVector per survivor.
    rows = []
    label_by_reg = dict(zip(survivors["registrable"], survivors["label"]))
    source_by_reg = dict(zip(survivors["registrable"], survivors["source"]))
    for reg, p in parsed.items():
        enrich = enrichments.get(reg, {})
        e = {
            "asn": enrich.get("asn"),
            "registrar": enrich.get("registrar", ""),
            "registrant_country": enrich.get("country", ""),
            "nameservers": enrich.get("nameservers", []),
            "ip_diversity": len(enrich.get("ips", [])),
            "historical_ip_count": len(enrich.get("ips", [])),
            # Everything here passed the gate, so current_ip_count >= 1 by
            # construction and carries no aliveness signal (the leak §1 warns of).
            "current_ip_count": len(enrich.get("ips", [])),
        }
        creation = enrich.get("creation_date")
        if creation:
            e["domain_age_hours"] = (datetime.now(timezone.utc) - creation).total_seconds() / 3600.0

        fv = build_features(domain=reg, parsed_cert=p, enrichment=e,
                            graph_features={}, tracker=tracker)
        row = fv.to_dict()
        row["domain"] = reg
        row["registrable"] = reg
        row["label"] = label_by_reg[reg]
        row["source"] = source_by_reg[reg]
        rows.append(row)

    df = pd.DataFrame(rows)
    front = ["domain", "registrable", "label", "source"]
    df = df[front + [c for c in df.columns if c not in front]]
    return df


# ---------------------------------------------------------------------------
# Stage 6: §4 diagnostics
# ---------------------------------------------------------------------------

def _mi_label_tld(df: pd.DataFrame) -> float:
    n = len(df)
    if n == 0:
        return 0.0
    tld = df["registrable"].str.rsplit(".", n=1).str[-1]
    p_y = df["label"].value_counts(normalize=True).to_dict()
    mi = 0.0
    for _, grp in df.groupby(tld):
        p_t = len(grp) / n
        for y_val, p_yt in grp["label"].value_counts(normalize=True).items():
            if p_yt > 0 and p_y.get(y_val, 0) > 0:
                mi += p_t * p_yt * math.log2(p_yt / p_y[y_val])
    return float(mi)


def diagnostics(gated: pd.DataFrame, features: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score

    diag: dict = {}

    # Per-class gate pass-rates (survivorship record for the paper).
    rates = {}
    for label, name in [(1, "phishing"), (0, "benign")]:
        sub = gated[gated["label"] == label]
        rates[name] = {
            "candidates": int(len(sub)),
            **{k: int(v) for k, v in sub["gate"].value_counts().items()},
            "pass_rate": float((sub["gate"] == "pass").mean()) if len(sub) else 0.0,
        }
    diag["gate_pass_rates"] = rates

    if len(features) and features["label"].nunique() > 1:
        diag["mi_label_tld_bits"] = _mi_label_tld(features)
        # Freshness proxies: if these separate classes strongly, freshness is a
        # NEW confound to bin on (§4) — the aliveness fix does not cover it.
        y = features["label"]
        for col in ["domain_age_hours", "hours_since_issuance"]:
            if col in features.columns:
                x = pd.to_numeric(features[col], errors="coerce").fillna(-1.0)
                auc = roc_auc_score(y, x)
                diag[f"freshness_auc_{col}"] = float(max(auc, 1 - auc))
    return diag


# ---------------------------------------------------------------------------
# Accumulation (multi-day pool via --append)
# ---------------------------------------------------------------------------

def load_collected(output_path: str) -> tuple[pd.DataFrame | None, set[str]]:
    """Existing multimodal rows + the set of registrables already in the pool.
    In --append mode these are dropped from the day's candidates so we never
    re-gate/re-extract a domain (and never double-count it)."""
    if os.path.exists(output_path):
        try:
            existing = pd.read_csv(output_path)
            return existing, set(existing["registrable"].astype(str))
        except Exception as e:
            print(f"  (could not read existing pool {output_path}: {e})")
    return None, set()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Collect the aliveness-matched fusion measurement set.")
    ap.add_argument("--phish-candidates", type=int, default=6000,
                    help="Cap on phishing feed URLs taken (freshest first).")
    ap.add_argument("--benign-candidates", type=int, default=3000,
                    help="Tranco domains sampled.")
    ap.add_argument("--benign-min-rank", type=int, default=1000)
    ap.add_argument("--benign-max-rank", type=int, default=200000)
    ap.add_argument("--limit", type=int, default=0,
                    help="Smoke-test mode: cap candidates per class AFTER normalization.")
    ap.add_argument("--timeout", type=float, default=5.0, help="Gate timeout (s).")
    ap.add_argument("--gate-workers", type=int, default=16)
    ap.add_argument("--enrich-workers", type=int, default=8)
    ap.add_argument("--enrich-jitter", type=float, default=0.2,
                    help="Max random pre-request sleep per enrichment call (s).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=os.path.join(OUT_DIR, "fusion_eval_multimodal.csv"))
    ap.add_argument("--gate-log", default=os.path.join(RAW_DIR, "fusion_gate_log.csv"))
    ap.add_argument("--append", action="store_true",
                    help="Multi-day accumulation: drop already-collected registrables, "
                         "gate+extract only new ones, append survivors to --output. "
                         "Run daily (e.g. via scheduler) to grow the phishing side while "
                         "each day's domains are still alive.")
    args = ap.parse_args()

    random.seed(args.seed)
    manifest: dict = {
        "protocol": "docs/fusion_measurement_protocol.md",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "params": vars(args).copy(),
    }

    session = requests.Session()
    session.headers["User-Agent"] = "certsentinel-research-collector"

    print("Fetching phishing feeds (online/recent only) ...")
    phish_raw, phish_meta = fetch_phishing_candidates(session, args.phish_candidates)
    print("Fetching benign candidates ...")
    benign_raw, benign_meta = fetch_benign_candidates(
        session, args.benign_candidates, args.benign_min_rank,
        args.benign_max_rank, args.seed)
    manifest["feeds"] = {**phish_meta, "tranco": benign_meta}

    if not phish_raw:
        print("No phishing candidates fetched — aborting.")
        sys.exit(1)

    print("\nNormalizing to registrables ...")
    cand, norm_stats = normalize_candidates(phish_raw, benign_raw)
    manifest["normalization"] = norm_stats
    print(f"  {norm_stats['unique_phish']:,} phish / {norm_stats['unique_benign']:,} benign "
          f"unique registrables ({norm_stats['cross_class_ambiguous_dropped']} ambiguous dropped)")

    cand, dedup_stats = dedup_against_training(cand)
    manifest["train_dedup"] = dedup_stats

    # --append: drop domains already in the pool so we only gate/extract new ones.
    existing_df = None
    if args.append:
        existing_df, collected_regs = load_collected(args.output)
        if collected_regs:
            before = len(cand)
            cand = cand[~cand["registrable"].isin(collected_regs)].reset_index(drop=True)
            print(f"  append-dedup: dropped {before - len(cand):,} already in pool "
                  f"({len(cand):,} new candidates; pool has {len(collected_regs):,})")
            manifest["append_dedup"] = {"pool_size": len(collected_regs),
                                        "dropped_already_collected": before - len(cand)}

    if args.limit > 0:
        cand = cand.groupby("label").head(args.limit).reset_index(drop=True)
        print(f"  --limit {args.limit}: {len(cand):,} candidates kept")

    if len(cand) == 0:
        print("No new candidates to process — pool unchanged.")
        return

    enricher = EnrichmentProvider()
    gated, certs = run_gate(cand, enricher, args.timeout, args.gate_workers)

    os.makedirs(RAW_DIR, exist_ok=True)
    gated.to_csv(args.gate_log, index=False)

    survivors = gated[gated["gate"] == "pass"].reset_index(drop=True)
    n_phish = int((survivors["label"] == 1).sum())
    n_benign = int((survivors["label"] == 0).sum())
    print(f"\nGate survivors: {n_phish:,} phishing / {n_benign:,} benign")

    features = extract_features(survivors, certs, enricher,
                                args.enrich_workers, args.enrich_jitter)

    # Stamp when each survivor entered the pool — provenance + lets a later
    # freshness analysis know which collection day a row came from.
    run_date = datetime.now(timezone.utc).date().isoformat()
    features["first_collected"] = run_date

    os.makedirs(OUT_DIR, exist_ok=True)
    n_new_phish = int((features["label"] == 1).sum())
    n_new_benign = int((features["label"] == 0).sum())

    if args.append and existing_df is not None and len(existing_df):
        if "first_collected" not in existing_df.columns:
            existing_df["first_collected"] = "pre-accumulation"
        pool = pd.concat([existing_df, features], ignore_index=True)
        pool = pool.drop_duplicates(subset="registrable", keep="first").reset_index(drop=True)
        print(f"\nAppend: +{n_new_phish} phish / +{n_new_benign} benign survivors -> "
              f"pool now {len(pool):,} rows "
              f"({int((pool['label'] == 1).sum())} phish / {int((pool['label'] == 0).sum())} benign)")
    else:
        pool = features
        print(f"\nWrote {len(pool):,} rows -> {args.output}")
    pool.to_csv(args.output, index=False)

    manifest["diagnostics"] = diagnostics(gated, features)  # this run's batch
    manifest["output"] = {
        "path": os.path.relpath(args.output, PROJECT_ROOT),
        "rows": len(pool),
        "phishing": int((pool["label"] == 1).sum()),
        "benign": int((pool["label"] == 0).sum()),
        "sha256": hashlib.sha256(open(args.output, "rb").read()).hexdigest(),
    }
    manifest["this_run"] = {"new_phishing": n_new_phish, "new_benign": n_new_benign,
                            "run_date": run_date}

    manifest_path = os.path.join(OUT_DIR, "fusion_eval_manifest.json")
    # In append mode, keep an audit trail of every collection day.
    if args.append and os.path.exists(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as f:
                runs = json.load(f).get("runs", [])
        except Exception:
            runs = []
        manifest["runs"] = runs + [{"run_date": run_date,
                                    "new_phishing": n_new_phish,
                                    "new_benign": n_new_benign,
                                    "diagnostics": manifest["diagnostics"]}]
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"Manifest -> {manifest_path}")

    d = manifest["diagnostics"]
    print("\n--- §4 gauges ---")
    for name, r in d.get("gate_pass_rates", {}).items():
        print(f"  {name}: {r.get('pass', 0)}/{r['candidates']} pass "
              f"({r['pass_rate']:.1%})")
    if "mi_label_tld_bits" in d:
        print(f"  I(label;TLD)          : {d['mi_label_tld_bits']:.4f} bits")
    for col in ["domain_age_hours", "hours_since_issuance"]:
        key = f"freshness_auc_{col}"
        if key in d:
            print(f"  freshness AUC {col}: {d[key]:.4f}")


if __name__ == "__main__":
    main()
