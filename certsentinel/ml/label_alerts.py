"""
label_alerts.py — ground-truth labeling of live-stream alerts (paper item #4).

Turns the CT-stream alerts into a real deployment-precision number by
cross-checking each alerted registrable against VirusTotal's ~70-engine
consensus, then letting a human adjudicate the ambiguous ones.

SECURITY: the VirusTotal API key is read from the VT_API_KEY environment
variable and never written to disk, logged, or embedded in output. Set it in
YOUR shell before running; it is never seen by anything but the HTTPS request:
    PowerShell:  $env:VT_API_KEY = "your_key_here"
    bash:        export VT_API_KEY=your_key_here

Two phases:

  --fetch  Read output/live_scores.jsonl, keep alert==true, dedup to unique
           registrables (highest final_score per registrable), and query VT
           (v3 GET /domains/{d}) for each. Results are cached incrementally to
           output/alert_vt_cache.jsonl so an interrupted run RESUMES (free tier
           is 4 lookups/min). Then (re)build output/alert_labels.csv, preserving
           any 'label' values a human already filled in.

  --score  Read the adjudicated CSV and report deployment precision:
           precision = phishing / (phishing + benign), excluding 'unknown',
           with a Wilson 95% CI, plus the VT-confirmed-malicious rate as a
           conservative lower bound.

METHODOLOGICAL CAVEAT baked into the output: the alerts were generated when the
domains were ALIVE; by labeling time many are taken down. VT retains historical
detections, so "VT malicious" is a strong positive — but "VT clean" does NOT
mean benign: it may be a phishing host too new/ephemeral for scanners to have
caught. That is exactly why a human adjudicates the clean/ambiguous rows
(auto-suggested label = 'review'), and why the VT-confirmed rate is reported
separately as a floor.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from urllib.parse import urlparse

import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
ALERTS_IN = os.path.join(_ROOT, "output", "live_scores.jsonl")
VT_CACHE = os.path.join(_ROOT, "output", "alert_vt_cache.jsonl")
LABELS_CSV = os.path.join(_ROOT, "output", "alert_labels.csv")

# Independent (non-VT) phishing oracles for cross-check. All host/URL lists,
# no API key. URLhaus recent (~30d) and online match our alert timeframe;
# Phishing.Database aggregates many feeds including PhishTank/OpenPhish history.
CROSSCHECK_FEEDS = {
    "urlhaus_recent": "https://urlhaus.abuse.ch/downloads/csv_recent/",
    "urlhaus_online": "https://urlhaus.abuse.ch/downloads/text_online/",
    "openphish": "https://openphish.com/feed.txt",
    "phishdb_domains": "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-domains-ACTIVE.txt",
    "phishdb_links": "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt",
}

VT_URL = "https://www.virustotal.com/api/v3/domains/{d}"
CSV_COLS = ["registrable", "final_score_v2", "final_score", "lexical_score", "p_lex", "s_infra",
            "vt_malicious", "vt_suspicious", "vt_harmless", "vt_undetected",
            "vt_reputation", "vt_categories", "vt_status", "suggested_label", "label"]


def _alert_score(r: dict) -> float:
    """The score the alert decision was made on: the 5-signal final_score_v2
    when present (current deployment stack), else the 3-signal final_score.
    Keeps dedup/sort consistent with what score_live_stream.py alerted on."""
    v2 = r.get("final_score_v2")
    return float(v2) if v2 is not None else float(r["final_score"])


# ---------------------------------------------------------------------------
# Alert loading / dedup
# ---------------------------------------------------------------------------

def unique_alerts(path: str) -> dict:
    """Alert records deduped to one per registrable (highest alert score)."""
    uniq: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("alert"):
                continue
            k = r["registrable"]
            if k not in uniq or _alert_score(r) > _alert_score(uniq[k]):
                uniq[k] = r
    return uniq


# ---------------------------------------------------------------------------
# VirusTotal
# ---------------------------------------------------------------------------

def vt_lookup(domain: str, api_key: str, session) -> dict:
    """One VT v3 domain lookup -> compact dict. Never returns the api key."""
    try:
        resp = session.get(VT_URL.format(d=domain),
                           headers={"x-apikey": api_key}, timeout=30)
    except Exception as e:
        return {"registrable": domain, "vt_status": f"error:{type(e).__name__}"}

    if resp.status_code == 401:
        raise SystemExit("VT rejected the API key (401). Check $env:VT_API_KEY.")
    if resp.status_code == 429:
        return {"registrable": domain, "vt_status": "rate_limited"}
    if resp.status_code == 404:
        return {"registrable": domain, "vt_status": "not_found"}
    if resp.status_code != 200:
        return {"registrable": domain, "vt_status": f"http_{resp.status_code}"}

    attr = resp.json().get("data", {}).get("attributes", {})
    stats = attr.get("last_analysis_stats", {})
    cats = attr.get("categories", {}) or {}
    # Distinct category strings across vendors (dedup, cap for CSV readability).
    cat_str = ";".join(sorted({str(v).lower() for v in cats.values()}))[:200]
    return {
        "registrable": domain,
        "vt_status": "ok",
        "vt_malicious": int(stats.get("malicious", 0)),
        "vt_suspicious": int(stats.get("suspicious", 0)),
        "vt_harmless": int(stats.get("harmless", 0)),
        "vt_undetected": int(stats.get("undetected", 0)),
        "vt_reputation": int(attr.get("reputation", 0)),
        "vt_categories": cat_str,
    }


def suggested_label(rec: dict) -> str:
    """Auto-suggestion; the human confirms/overrides. Conservative: a VT-clean
    domain is 'review', NOT 'benign', because ephemeral phishing often isn't in
    VT yet (see module caveat)."""
    if rec.get("vt_status") != "ok":
        return "review"
    mal, susp = rec.get("vt_malicious", 0), rec.get("vt_suspicious", 0)
    cats = rec.get("vt_categories", "") or ""
    if mal >= 2 or "phishing" in cats or "malicious" in cats:
        return "phishing"
    if mal == 0 and susp == 0:
        return "review"          # clean OR too-new — human must look
    return "review"              # 1 malicious hit is noisy — human decides


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

def load_cache() -> dict:
    if not os.path.exists(VT_CACHE):
        return {}
    out = {}
    with open(VT_CACHE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                out[r["registrable"]] = r
            except Exception:
                continue
    return out


def do_fetch(args) -> None:
    api_key = os.environ.get("VT_API_KEY")
    if not api_key:
        raise SystemExit("Set VT_API_KEY in your environment first "
                         '(PowerShell: $env:VT_API_KEY = "...").')
    import requests

    alerts = unique_alerts(ALERTS_IN)
    cache = load_cache()
    todo = [d for d in alerts if d not in cache or
            cache[d].get("vt_status") in (None, "rate_limited", "error", "error:ConnectionError")]
    print(f"{len(alerts)} unique alert registrables; {len(cache)} cached; "
          f"{len(todo)} to fetch (~{len(todo) * args.delay / 60:.0f} min at {args.delay}s spacing)")

    session = requests.Session()
    with open(VT_CACHE, "a", encoding="utf-8") as cf:
        for i, domain in enumerate(todo, 1):
            rec = vt_lookup(domain, api_key, session)
            cache[domain] = rec
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()
            m = rec.get("vt_malicious", "-")
            print(f"  [{i}/{len(todo)}] {domain[:55]:<57} status={rec['vt_status']} mal={m}")
            if i < len(todo):
                time.sleep(args.delay)

    build_csv(alerts, cache)


def build_csv(alerts: dict, cache: dict) -> None:
    """Build/refresh alert_labels.csv from alerts+cache, preserving any human
    'label' edits already present in the existing CSV."""
    existing_labels = {}
    if os.path.exists(LABELS_CSV):
        prev = pd.read_csv(LABELS_CSV)
        if "label" in prev.columns:
            existing_labels = {r.registrable: r.label for r in prev.itertuples()
                               if isinstance(getattr(r, "label", None), str) and r.label.strip()}

    rows = []
    for d, a in alerts.items():
        vt = cache.get(d, {"vt_status": "not_fetched"})
        sug = suggested_label(vt)
        rows.append({
            "registrable": d,
            "final_score_v2": round(a["final_score_v2"], 4) if a.get("final_score_v2") is not None else "",
            "final_score": round(a["final_score"], 4),
            "lexical_score": round(a["lexical_score"], 4),
            "p_lex": round(a["p_lex"], 4),
            "s_infra": round(a["s_infra"], 4),
            "vt_malicious": vt.get("vt_malicious", ""),
            "vt_suspicious": vt.get("vt_suspicious", ""),
            "vt_harmless": vt.get("vt_harmless", ""),
            "vt_undetected": vt.get("vt_undetected", ""),
            "vt_reputation": vt.get("vt_reputation", ""),
            "vt_categories": vt.get("vt_categories", ""),
            "vt_status": vt.get("vt_status", ""),
            "suggested_label": sug,
            # Preserve human edits; else seed with the suggestion.
            "label": existing_labels.get(d, sug),
        })
    df = pd.DataFrame(rows, columns=CSV_COLS)
    # sort by the effective alert score (v2 when present, else 3-signal)
    _sort = pd.to_numeric(df["final_score_v2"], errors="coerce").fillna(
        pd.to_numeric(df["final_score"], errors="coerce"))
    df = df.assign(_s=_sort).sort_values("_s", ascending=False).drop(columns="_s")
    df.to_csv(LABELS_CSV, index=False)
    n_auto = sum(1 for r in rows if r["suggested_label"] == "phishing")
    n_review = sum(1 for r in rows if r["suggested_label"] == "review")
    print(f"\nWrote {LABELS_CSV}  ({len(df)} rows: {n_auto} VT-auto phishing, "
          f"{n_review} need review)")
    print("Next: open the CSV, set 'label' to phishing / benign / unknown per row "
          "(review the 'review' rows manually), then run --score.")


def _registrable(line: str, extract) -> str | None:
    """Reduce a feed line (bare host or full URL) to a PSL-aware registrable,
    the same key the alert pipeline uses, so both sides collapse identically
    (e.g. mafiajudi77.pages.dev stays whole; a/path on foo.com -> foo.com)."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    host = line
    if "://" in line or line.startswith("/"):
        host = urlparse(line if "://" in line else "http://" + line).hostname or ""
    elif "/" in line:                       # host/path with no scheme
        host = line.split("/", 1)[0]
    host = host.strip().strip(".").lower()
    if not host or "." not in host:
        return None
    ext = extract(host)
    reg = ext.registered_domain or (f"{ext.domain}.{ext.suffix}" if ext.suffix else "")
    return reg or None


def do_crosscheck(args) -> None:
    """Match alerted registrables against independent phishing feeds. A match is
    corroboration from a source other than VirusTotal — valuable precisely
    because VT lags on ephemeral CT-stream phishing."""
    import requests
    from ml.build_model_a_corpus_v2 import _EXTRACT

    alerts = unique_alerts(ALERTS_IN)
    alert_regs = set(alerts)

    hits: dict[str, list[str]] = {d: [] for d in alert_regs}
    session = requests.Session()
    for name, url in CROSSCHECK_FEEDS.items():
        try:
            resp = session.get(url, timeout=90,
                               headers={"User-Agent": "certsentinel-research/1.0"})
            resp.raise_for_status()
        except Exception as e:
            print(f"  [{name}] FETCH FAILED ({type(e).__name__}) — skipped")
            continue
        feed_regs = set()
        for line in resp.text.splitlines():
            # URLhaus CSV rows are quoted, comma-separated; the URL is col 2.
            if name == "urlhaus_recent" and line and not line.startswith("#"):
                parts = [p.strip('"') for p in line.split('","')]
                cand = parts[2] if len(parts) > 2 else line
            else:
                cand = line
            reg = _registrable(cand, _EXTRACT)
            if reg:
                feed_regs.add(reg)
        n_new = 0
        for d in alert_regs:
            if d in feed_regs:
                hits[d].append(name)
                n_new += 1
        print(f"  [{name}] {len(feed_regs):,} feed registrables; {n_new} alert match(es)")

    confirmed = {d: fs for d, fs in hits.items() if fs}
    print(f"\nFeed-confirmed phishing: {len(confirmed)} / {len(alert_regs)} alerts")
    for d, fs in sorted(confirmed.items()):
        print(f"  {d[:60]:<62} <- {', '.join(fs)}")

    # Fold results into the CSV: add feed_confirmed column; promote hits to
    # label=phishing (independent corroboration overrides 'review').
    cache = load_cache()
    build_csv(alerts, cache)                 # ensure CSV exists / fresh
    df = pd.read_csv(LABELS_CSV)
    df["feed_confirmed"] = df["registrable"].map(lambda d: ";".join(hits.get(d, [])))
    promote = df["feed_confirmed"].astype(bool) & df["registrable"].isin(confirmed)
    lab = df["label"].astype(str).str.strip().str.lower()
    mask = df["registrable"].isin(confirmed) & ~lab.isin(["phishing", "benign"])
    df.loc[mask, "label"] = "phishing"
    df.to_csv(LABELS_CSV, index=False)
    print(f"\nUpdated {LABELS_CSV}: {int(mask.sum())} rows set to phishing via feed "
          f"confirmation (manual review still needed for the rest).")


def wilson_ci(k: int, n: int, z: float = 1.96):
    """Wilson score 95% CI for a binomial proportion (robust at small n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(center - half, 4), round(center + half, 4))


def do_score(args) -> None:
    if not os.path.exists(LABELS_CSV):
        raise SystemExit(f"{LABELS_CSV} not found — run --fetch first.")
    df = pd.read_csv(LABELS_CSV)
    lab = df["label"].astype(str).str.strip().str.lower()

    n_total = len(df)
    n_phish = int((lab == "phishing").sum())
    n_benign = int((lab == "benign").sum())
    n_unknown = int((~lab.isin(["phishing", "benign"])).sum())
    n_adj = n_phish + n_benign

    precision = n_phish / n_adj if n_adj else float("nan")
    lo, hi = wilson_ci(n_phish, n_adj)

    # VT-confirmed floor: rows VT independently flagged malicious>=2.
    vt_mal = pd.to_numeric(df["vt_malicious"], errors="coerce").fillna(0)
    n_vt_conf = int((vt_mal >= 2).sum())
    vt_floor = n_vt_conf / n_total

    out = {
        "n_alerts": n_total, "n_phishing": n_phish, "n_benign": n_benign,
        "n_unknown": n_unknown, "n_adjudicated": n_adj,
        "precision": round(precision, 4) if n_adj else None,
        "precision_wilson_ci95": [lo, hi],
        "vt_confirmed_malicious": n_vt_conf,
        "vt_confirmed_floor": round(vt_floor, 4),
    }
    with open(os.path.join(_ROOT, "output", "alert_precision.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== Live-stream alert precision ===")
    print(f"  alerts (unique registrables) : {n_total}")
    print(f"  adjudicated                  : {n_adj}  ({n_phish} phishing / {n_benign} benign)")
    print(f"  unknown / unlabeled          : {n_unknown}")
    if n_adj:
        print(f"  PRECISION                    : {precision:.3f}  95% Wilson CI [{lo:.3f}, {hi:.3f}]")
    print(f"  VT-confirmed floor (mal>=2)  : {n_vt_conf}/{n_total} = {vt_floor:.3f} "
          f"(conservative lower bound)")
    if n_unknown:
        print(f"\n  NOTE: {n_unknown} rows still unknown/unlabeled — precision is over the "
              f"{n_adj} adjudicated only.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Label live-stream alerts against VirusTotal.")
    ap.add_argument("--fetch", action="store_true", help="query VT for each alert, build CSV")
    ap.add_argument("--crosscheck", action="store_true",
                    help="match alerts against independent phishing feeds (2nd oracle)")
    ap.add_argument("--score", action="store_true", help="compute precision from adjudicated CSV")
    ap.add_argument("--delay", type=float, default=16.0,
                    help="seconds between VT calls (free tier = 4/min -> 16s)")
    ap.add_argument("--input", default=None,
                    help="alerts JSONL to read (default: output/live_scores.jsonl, which is "
                         "append-mode across every collection session). Point this at an "
                         "isolated single-run file to avoid mixing history into the label set.")
    args = ap.parse_args()

    if args.input:
        global ALERTS_IN
        ALERTS_IN = os.path.abspath(args.input)

    if args.fetch:
        do_fetch(args)
    elif args.crosscheck:
        do_crosscheck(args)
    elif args.score:
        do_score(args)
    else:
        ap.error("pass --fetch, --crosscheck, or --score")


if __name__ == "__main__":
    main()
