"""
score_live_stream.py — live CT-stream scoring, end to end, no CSV round-trip.

Wires the CT-log collector (datasets/collect_ct_live.py) directly into the
Stage 7 three-signal combiner (ml/predict_live.py):

    CT logs (Google/Cloudflare, RFC 6962 polling)
      -> parse cert + filter infra domains          (collector, unchanged)
      -> enrich + build 38-col FeatureVector        (collector, unchanged)
      -> SUBSCRIBER hook: feature rows queue here   (in-process, no CSV read)
      -> micro-batch every --interval seconds
      -> predict(): lexical_score (CharTransformer) + p_lex (Model A)
                    + s_infra (Model B) -> final_score (calibrated logistic
                    fusion, frozen in fusion_measurement.json)
      -> append JSONL + print EVERY scored registrable with its final score
         (dim grey), tagging [ALERT] in red at/above --alert-threshold

The collector's raw CSV logs KEEP being written (they feed the Model B
baseline refits and the multi-day accumulation pool); what changed is that
scoring no longer waits for a CSV to exist — every new cert is scored within
one batch interval of hitting the CT log.

Model B note: micro-batches are far below RECALIBRATE_MIN, so s_infra is
scored against the stored live baseline — the designed streaming mode, and
commensurable here because these batches come from the SAME CT stream the
baseline was fit on.

Alert threshold: the measured max-F1 threshold (0.2176) was chosen on a 17%
phishing-rate eval set. On live CT traffic the base rate is orders of
magnitude lower, so that threshold would fire constantly at terrible
precision (measured Prec@1% ~= 0.02). Default is deliberately stricter (0.5);
treat alerts as a triage feed, not verdicts.

Run:  python ml/score_live_stream.py                  (stream forever, Ctrl+C to stop)
      python ml/score_live_stream.py --max-batches 4  (smoke test: 4 batches then exit)
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import sys
import time
from datetime import datetime, timezone

import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from ml.predict_live import predict, DEFAULT_CHECKPOINT, _fusion_params  # noqa: E402
from ml.feature_contract import MODEL_B_FEATURES  # noqa: E402
import datasets.collect_ct_live as collector  # noqa: E402

GRN, YEL, RED, GREY, RST, BOLD = "\033[92m", "\033[93m", "\033[91m", "\033[90m", "\033[0m", "\033[1m"

_q: "queue.Queue[dict]" = queue.Queue(maxsize=10000)
_running = True


def _subscriber(feat_dict: dict) -> None:
    """Collector-side hook: enqueue the feature row; drop (counted) if the
    scorer can't keep up rather than blocking cert collection."""
    try:
        _q.put_nowait(feat_dict)
    except queue.Full:
        _subscriber.dropped += 1


_subscriber.dropped = 0


def _drain() -> list[dict]:
    rows = []
    try:
        while True:
            rows.append(_q.get_nowait())
    except queue.Empty:
        pass
    return rows


def _collapse_to_registrable(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per registrable per batch.

    A single certificate lists many SANs that share one registrable
    (foo.com, www.foo.com, *.foo.com, login.foo.com), and they all arrive in
    the same drain interval. Model A and the CharTransformer score the
    REGISTRABLE, so those rows carry identical lexical signal and previously
    emitted duplicate alerts (the www.foo.com + foo.com double-alert bug).

    Keep the apex row (domain == registrable) when present, else the shortest
    domain, as the canonical representative — and record how many raw SAN
    domains collapsed into it so that information isn't lost."""
    scored = scored.copy()
    scored["_is_apex"] = (scored["domain"] == scored["registrable"]).astype(int)
    scored["_dlen"] = scored["domain"].astype(str).str.len()
    scored = scored.sort_values(["_is_apex", "_dlen"], ascending=[False, True])
    scored["domains_in_batch"] = scored.groupby("registrable")["domain"].transform("size")
    collapsed = scored.drop_duplicates(subset="registrable", keep="first")
    return collapsed.drop(columns=["_is_apex", "_dlen"]).reset_index(drop=True)


def main() -> None:
    global _running
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="Score the live CT stream with the fused three-signal stack.")
    ap.add_argument("--interval", type=float, default=30.0,
                    help="seconds between scoring micro-batches")
    ap.add_argument("--alert-threshold", type=float, default=0.5,
                    help="final_score at/above which a console alert fires")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--out", default=os.path.join(_ROOT, "output", "live_scores.jsonl"))
    ap.add_argument("--max-batches", type=int, default=0,
                    help="stop after N scoring batches (0 = run forever)")
    ap.add_argument("--explain", action="store_true",
                    help="include Model A SHAP reasons (slower per batch)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fusion = _fusion_params()

    print(f"{BOLD}{'=' * 60}{RST}")
    print(f"{BOLD}  CertSentinel — live CT stream scoring (3-signal fusion){RST}")
    print(f"{'=' * 60}")
    print(f"  fusion    : logistic {fusion['weights']}  b={fusion['intercept']}")
    from ml.predict_live import _load_deployment_stack
    _stack = _load_deployment_stack()
    if _stack is not None:
        # read the measured within-TLD number from the artifact's JSON sidecar
        # so the banner can never drift from the shipped model (was hardcoded)
        _wtld = None
        try:
            _side = os.path.join(_ROOT, "data", "models", "deployment_stack.json")
            with open(_side, encoding="utf-8") as _fh:
                _wtld = json.load(_fh)["measured"]["stack5_within_tld"]["macro_auc"]
        except Exception:
            _wtld = None
        _n = f"measured within-TLD {_wtld:.3f} vs 0.566 3-signal" if _wtld else \
             "final_score_v2 (transfer-safe cert-profile + enrichment heads)"
        print(f"  stack     : 5-signal multimodal (final_score_v2 drives alerts; {_n})")
    else:
        print(f"  stack     : 3-signal only (no deployment_stack artifact)")
    print(f"  interval  : {args.interval:.0f}s   alert >= {args.alert_threshold}")
    print(f"  output    : {args.out}")
    print(f"{'-' * 60}\n")

    # Warm the model caches BEFORE the stream starts so the first batch
    # doesn't stack model loading on top of scoring.
    print(f"{GREY}warming model caches ...{RST}")
    warm = pd.DataFrame({"domain": ["example.com"],
                         **{c: [0] for c in MODEL_B_FEATURES}})
    predict(warm, explain=False, checkpoint=args.checkpoint)

    # Start the collector: CSV logs keep appending; the subscriber feeds us.
    collector.QUIET = True
    collector.SUBSCRIBERS.append(_subscriber)
    collector.init_outputs()
    collector.start_polling()
    print(f"{GREY}CT pollers started (Google x4, Cloudflare x2). "
          f"First entries typically arrive within ~15-60s.{RST}\n")

    def _stop(sig=None, frame=None):
        global _running
        _running = False

    signal.signal(signal.SIGINT, _stop)

    n_batches = n_scored = n_alerts = 0
    t_start = time.time()

    with open(args.out, "a", encoding="utf-8") as sink:
        while _running:
            time.sleep(args.interval)
            rows = _drain()
            if not rows:
                print(f"{GREY}[{datetime.now(timezone.utc):%H:%M:%S}] no new domains this interval{RST}")
                continue

            df = pd.DataFrame(rows)
            try:
                scored = predict(df, explain=args.explain, checkpoint=args.checkpoint)
            except Exception as e:
                print(f"{RED}[SCORE_ERR]{RST} batch of {len(df)} failed: {e}")
                continue

            n_raw = len(scored)
            scored = _collapse_to_registrable(scored)

            ts = datetime.now(timezone.utc).isoformat()
            n_batches += 1
            n_scored += len(scored)

            has_v2 = "final_score_v2" in scored.columns
            for _, r in scored.iterrows():
                # the 5-signal multimodal score drives alerting when the
                # deployment stack artifact is present (measured within-TLD
                # 0.737 vs 0.566 for the 3-signal score); the 3-signal
                # final_score is always recorded alongside for comparison.
                alert_score = float(r["final_score_v2"]) if has_v2 else float(r["final_score"])
                alert = bool(alert_score >= args.alert_threshold)
                n_alerts += int(alert)
                rec = {
                    "ts": ts,
                    "domain": r["domain"],
                    "registrable": r["registrable"],
                    "lexical_score": r["lexical_score"],
                    "p_lex": r["p_lex"],
                    "s_infra": r["s_infra"],
                    "final_score": r["final_score"],
                    "model_b_method": r["model_b_method"],
                    "model_b_reasons": r["model_b_reasons"],
                    "domains_in_batch": int(r["domains_in_batch"]),
                    "alert": alert,
                }
                if has_v2:
                    rec["final_score_v2"] = r["final_score_v2"]
                if args.explain and "model_a_reasons" in scored.columns:
                    rec["model_a_reasons"] = r["model_a_reasons"]
                sink.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

                v2s = f" v3sig={r['final_score']:.3f}" if has_v2 else ""
                if alert:
                    reasons = ", ".join(
                        f"{x['feature']} p{x['percentile']}" for x in (r["model_b_reasons"] or [])
                    ) or "-"
                    print(f"  {RED}[ALERT]{RST} {str(r['domain'])[:50]:<52} "
                          f"final={alert_score:.3f}{v2s}  lex={r['lexical_score']:.3f} "
                          f"p_lex={r['p_lex']:.3f} s_infra={r['s_infra']:.3f}  {GREY}{reasons}{RST}")
                else:
                    # every scored registrable is displayed, not just alerts —
                    # non-alert rows in dim grey so [ALERT] lines stand out
                    print(f"  {GREY}[  ok ] {str(r['domain'])[:50]:<52} "
                          f"final={alert_score:.3f}{v2s}  lex={r['lexical_score']:.3f} "
                          f"p_lex={r['p_lex']:.3f} s_infra={r['s_infra']:.3f}{RST}")
            sink.flush()

            top = scored["final_score_v2"].max() if has_v2 else scored["final_score"].max()
            print(f"{GREY}[{datetime.now(timezone.utc):%H:%M:%S}] batch {n_batches}: "
                  f"{len(scored)} registrables scored ({n_raw} raw SANs), max final={top:.3f}, "
                  f"alerts so far {n_alerts}, dropped {_subscriber.dropped}{RST}")

            if args.max_batches and n_batches >= args.max_batches:
                break

    elapsed = max(time.time() - t_start, 1)
    print(f"\n{BOLD}stopped{RST} — {n_scored:,} registrables scored in {n_batches} batches "
          f"({elapsed:.0f}s), {n_alerts} alerts, {_subscriber.dropped} dropped")
    print(f"scores appended to {args.out}")


if __name__ == "__main__":
    main()
