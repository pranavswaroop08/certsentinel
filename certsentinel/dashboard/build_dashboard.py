"""
build_dashboard.py — zero-dependency live-scores dashboard for CertSentinel.

Reads a live-scores JSONL (as written by ml/score_live_stream.py) and renders a
single self-contained HTML file: KPIs, score distribution, alert timeline, the
sortable/filterable alert feed, and the objective campaign clusters. No server,
no database, no third-party dashboard dependency — everything (data + inline
SVG charts + a little vanilla JS) is baked into one .html you open in a browser.

Usage:
    python dashboard/build_dashboard.py                       # one-shot from the default file
    python dashboard/build_dashboard.py --input output/live_scores.jsonl
    python dashboard/build_dashboard.py --watch 30            # regenerate every 30s; the
                                                              # page meta-refreshes to match,
                                                              # so an open browser tab stays live

Why not Grafana: Grafana needs a time-series DB + server and a JSONL->DB feed.
This tool targets the same monitoring need at the scale CertSentinel actually
runs at, with zero infrastructure.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_IN = os.path.join(_ROOT, "output", "live_scores_fixed.jsonl")
DEFAULT_OUT = os.path.join(_ROOT, "dashboard", "dashboard.html")

# Gambling/betting lexical markers (same set as ml/label_alerts campaign analysis).
_GAMBLE_KW = ["jingcai", "zuqiu", "bifen", "zhibo", "lanqiu", "caizu", "daletou",
              "zhishu", "zhuye", "caijing", "casino", "toto", "caibi", "bet", "wager"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_records(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def score_of(r: dict) -> float:
    """The score the alert decision is made on: v2 (5-signal) when present."""
    v = r.get("final_score_v2")
    return float(v) if v is not None else float(r.get("final_score", 0.0))


def dedup_alerts(records: list[dict]) -> list[dict]:
    """One row per registrable, keeping the highest-scoring alert."""
    best: dict[str, dict] = {}
    for r in records:
        if not r.get("alert"):
            continue
        k = r.get("registrable", r.get("domain", ""))
        if k not in best or score_of(r) > score_of(best[k]):
            best[k] = r
    return sorted(best.values(), key=score_of, reverse=True)


def _template(reg: str) -> str:
    parts = reg.split(".")
    return re.sub(r"\d+", "#", parts[0]) + "." + ".".join(parts[1:])


def campaign_clusters(alerts: list[dict]) -> dict:
    regs = [a.get("registrable", "") for a in alerts]
    groups: dict[str, list[str]] = defaultdict(list)
    for r in regs:
        groups[_template(str(r))].append(str(r))
    templated = {t: sorted(g) for t, g in groups.items() if len(g) >= 3}
    gamble = sorted({r for r in regs
                     if any(k in str(r).lower() for k in _GAMBLE_KW)})
    in_cluster = {m for g in templated.values() for m in g} | set(gamble)
    return {"templated": templated, "gambling": gamble,
            "n_in_cluster": len(in_cluster)}


def kpis(records: list[dict], alerts: list[dict], threshold: float) -> dict:
    scores = [score_of(r) for r in records]
    ts = [r.get("ts", "") for r in records if r.get("ts")]
    return {
        "n_scored": len(records),
        "n_alerts": len(alerts),
        "alert_rate": (len(alerts) / len(records)) if records else 0.0,
        "max_score": max(scores) if scores else 0.0,
        "median_score": sorted(scores)[len(scores) // 2] if scores else 0.0,
        "first_ts": min(ts) if ts else "",
        "last_ts": max(ts) if ts else "",
        "threshold": threshold,
        "using_v2": any("final_score_v2" in r for r in records),
    }


def histogram(records: list[dict], bins: int = 20) -> list[int]:
    counts = [0] * bins
    for r in records:
        s = min(max(score_of(r), 0.0), 0.999999)
        counts[int(s * bins)] += 1
    return counts


def timeline(records: list[dict], buckets: int = 40) -> tuple[list[int], list[int]]:
    """Per-time-bucket (scored, alerts). Buckets span first..last ts uniformly."""
    stamped = [(r.get("ts", ""), bool(r.get("alert"))) for r in records if r.get("ts")]
    if not stamped:
        return [], []

    def parse(t):
        try:
            return datetime.fromisoformat(t).timestamp()
        except Exception:
            return None
    times = [(parse(t), a) for t, a in stamped]
    times = [(t, a) for t, a in times if t is not None]
    if not times:
        return [], []
    t0 = min(t for t, _ in times)
    t1 = max(t for t, _ in times)
    span = max(t1 - t0, 1.0)
    scored = [0] * buckets
    alerts = [0] * buckets
    for t, a in times:
        b = min(int((t - t0) / span * buckets), buckets - 1)
        scored[b] += 1
        if a:
            alerts[b] += 1
    return scored, alerts


# ---------------------------------------------------------------------------
# SVG helpers (inline, no chart library)
# ---------------------------------------------------------------------------

def svg_bars(counts: list[int], w=640, h=160, color="#4f9dff") -> str:
    if not counts:
        return "<div class='empty'>no data</div>"
    n = len(counts)
    mx = max(counts) or 1
    bw = w / n
    bars = []
    for i, c in enumerate(counts):
        bh = (c / mx) * (h - 20)
        x = i * bw
        y = h - bh
        bars.append(
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw - 1.5:.1f}' height='{bh:.1f}' "
            f"rx='1.5' fill='{color}'><title>{c}</title></rect>")
    return (f"<svg viewBox='0 0 {w} {h}' preserveAspectRatio='none' "
            f"class='chart'>{''.join(bars)}</svg>")


def svg_dual_timeline(scored: list[int], alerts: list[int], w=640, h=160) -> str:
    if not scored:
        return "<div class='empty'>no timeline yet</div>"
    n = len(scored)
    mx = max(scored) or 1
    bw = w / n
    parts = []
    for i in range(n):
        sh = (scored[i] / mx) * (h - 20)
        parts.append(f"<rect x='{i*bw:.1f}' y='{h-sh:.1f}' width='{bw-1:.1f}' "
                     f"height='{sh:.1f}' fill='#2b3d5c'><title>{scored[i]} scored</title></rect>")
    for i in range(n):
        ah = (alerts[i] / mx) * (h - 20)
        if ah > 0:
            parts.append(f"<rect x='{i*bw:.1f}' y='{h-ah:.1f}' width='{bw-1:.1f}' "
                         f"height='{ah:.1f}' fill='#ff5a5a'><title>{alerts[i]} alerts</title></rect>")
    return (f"<svg viewBox='0 0 {w} {h}' preserveAspectRatio='none' "
            f"class='chart'>{''.join(parts)}</svg>")


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render(records: list[dict], threshold: float, refresh: int, src_name: str) -> str:
    alerts = dedup_alerts(records)
    k = kpis(records, alerts, threshold)
    clusters = campaign_clusters(alerts)
    hist = histogram(records)
    tl_scored, tl_alerts = timeline(records)

    # alert-feed rows for the JS table (cap at 500 for page weight)
    feed = [{
        "d": a.get("domain", ""),
        "r": a.get("registrable", ""),
        "v2": round(score_of(a), 4),
        "f3": round(float(a.get("final_score", 0)), 4),
        "lex": round(float(a.get("lexical_score", 0)), 4),
        "pl": round(float(a.get("p_lex", 0)), 4),
        "si": round(float(a.get("s_infra", 0)), 4),
        "ts": (a.get("ts", "") or "")[:19].replace("T", " "),
    } for a in alerts[:500]]

    score_label = "final_score_v2" if k["using_v2"] else "final_score"
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    meta_refresh = f"<meta http-equiv='refresh' content='{refresh}'>" if refresh else ""

    def cluster_html():
        if not clusters["templated"] and not clusters["gambling"]:
            return "<div class='empty'>no clusters yet</div>"
        out = []
        for t, g in sorted(clusters["templated"].items(), key=lambda x: -len(x[1])):
            ex = ", ".join(html.escape(x) for x in g[:4])
            out.append(f"<div class='cl'><span class='badge'>{len(g)}×</span>"
                       f"<code>{html.escape(t)}</code><span class='ex'>{ex}"
                       f"{'…' if len(g) > 4 else ''}</span></div>")
        if clusters["gambling"]:
            ex = ", ".join(html.escape(x) for x in clusters["gambling"][:6])
            out.append(f"<div class='cl'><span class='badge gm'>{len(clusters['gambling'])}×</span>"
                       f"<code>gambling / betting spam</code><span class='ex'>{ex}…</span></div>")
        return "".join(out)

    return f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>{meta_refresh}
<title>CertSentinel — live scores</title>
<style>
:root {{ --bg:#0e1420; --panel:#161f2f; --panel2:#1d2942; --ink:#e6edf7; --dim:#8fa2be;
  --line:#26344f; --accent:#4f9dff; --alert:#ff5a5a; --ok:#3ecf8e; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }}
header {{ display:flex; align-items:baseline; gap:16px; padding:16px 22px;
  border-bottom:1px solid var(--line); flex-wrap:wrap; }}
header h1 {{ font-size:17px; margin:0; letter-spacing:.3px; }}
header .sub {{ color:var(--dim); font-size:12.5px; }}
.wrap {{ padding:18px 22px; max-width:1180px; margin:0 auto; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }}
.kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
.kpi .v {{ font-size:24px; font-weight:650; }}
.kpi .l {{ color:var(--dim); font-size:11.5px; text-transform:uppercase; letter-spacing:.6px; margin-top:2px; }}
.kpi.alert .v {{ color:var(--alert); }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:16px; }}
@media (max-width:820px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
.panel {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
.panel h2 {{ font-size:12.5px; text-transform:uppercase; letter-spacing:.7px; color:var(--dim);
  margin:0 0 10px; font-weight:600; }}
.chart {{ width:100%; height:160px; display:block; }}
.axis {{ display:flex; justify-content:space-between; color:var(--dim); font-size:11px; margin-top:4px; }}
.cl {{ display:flex; align-items:center; gap:9px; padding:5px 0; border-bottom:1px solid var(--line); }}
.cl:last-child {{ border-bottom:0; }}
.badge {{ background:var(--panel2); color:var(--accent); border-radius:6px; padding:1px 8px;
  font-weight:650; font-size:12px; min-width:34px; text-align:center; }}
.badge.gm {{ color:#ffb454; }}
.cl code {{ color:var(--ink); }}
.cl .ex {{ color:var(--dim); font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.tablewrap {{ margin-top:16px; background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
.tbar {{ display:flex; gap:10px; align-items:center; padding:12px 16px; border-bottom:1px solid var(--line); }}
.tbar input {{ background:var(--bg); border:1px solid var(--line); color:var(--ink);
  border-radius:7px; padding:7px 11px; width:260px; font-size:13px; }}
.tbar .count {{ color:var(--dim); font-size:12.5px; margin-left:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ text-align:left; padding:8px 16px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ color:var(--dim); font-size:11.5px; text-transform:uppercase; letter-spacing:.5px; cursor:pointer; user-select:none; }}
th:hover {{ color:var(--ink); }}
td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
tbody tr:hover {{ background:var(--panel2); }}
.sbar {{ display:inline-block; height:7px; border-radius:4px; background:var(--accent); vertical-align:middle; margin-right:7px; }}
.v2 {{ color:var(--alert); font-weight:650; font-variant-numeric:tabular-nums; }}
.dim {{ color:var(--dim); }}
.empty {{ color:var(--dim); padding:22px 0; text-align:center; }}
footer {{ color:var(--dim); font-size:11.5px; padding:16px 22px; border-top:1px solid var(--line); }}
</style></head><body>
<header>
  <h1>🛰️ CertSentinel — live CT scores</h1>
  <span class='sub'>source <code>{html.escape(src_name)}</code> · scoring on <b>{score_label}</b>
   · alert ≥ {threshold} · updated {updated}{' · auto-refresh ' + str(refresh) + 's' if refresh else ''}</span>
</header>
<div class='wrap'>
  <div class='kpis'>
    <div class='kpi'><div class='v'>{k['n_scored']:,}</div><div class='l'>registrables scored</div></div>
    <div class='kpi alert'><div class='v'>{k['n_alerts']:,}</div><div class='l'>unique alerts</div></div>
    <div class='kpi'><div class='v'>{k['alert_rate']*100:.2f}%</div><div class='l'>alert rate</div></div>
    <div class='kpi'><div class='v'>{k['max_score']:.3f}</div><div class='l'>max score</div></div>
    <div class='kpi'><div class='v'>{k['median_score']:.3f}</div><div class='l'>median score</div></div>
    <div class='kpi'><div class='v'>{clusters['n_in_cluster']}</div><div class='l'>in campaign cluster</div></div>
  </div>

  <div class='grid2'>
    <div class='panel'><h2>Score distribution ({score_label})</h2>
      {svg_bars(hist)}<div class='axis'><span>0.0</span><span>0.5</span><span>1.0</span></div></div>
    <div class='panel'><h2>Timeline — scored (blue) vs alerts (red)</h2>
      {svg_dual_timeline(tl_scored, tl_alerts)}
      <div class='axis'><span>{(k['first_ts'] or '')[:16].replace('T',' ')}</span>
        <span>{(k['last_ts'] or '')[:16].replace('T',' ')}</span></div></div>
  </div>

  <div class='panel' style='margin-top:16px'>
    <h2>Objective campaign clusters (templated DGA + gambling spam)</h2>
    {cluster_html()}
  </div>

  <div class='tablewrap'>
    <div class='tbar'>
      <input id='q' placeholder='filter domains…' oninput='render()'>
      <span class='count' id='count'></span>
    </div>
    <table><thead><tr>
      <th onclick='sortBy("v2")'>score (v2)</th>
      <th onclick='sortBy("d")'>domain</th>
      <th onclick='sortBy("lex")'>lexical</th>
      <th onclick='sortBy("pl")'>p_lex</th>
      <th onclick='sortBy("si")'>s_infra</th>
      <th onclick='sortBy("f3")'>3-sig</th>
      <th onclick='sortBy("ts")'>time (UTC)</th>
    </tr></thead><tbody id='rows'></tbody></table>
  </div>
</div>
<footer>Zero-dependency snapshot from {html.escape(src_name)} · regenerate with
  <code>python dashboard/build_dashboard.py --watch 30</code> for a live view ·
  scores are model outputs, not verdicts (see docs/RESULTS.md §7).</footer>
<script>
const DATA = {json.dumps(feed)};
let sortKey='v2', sortAsc=false;
function sortBy(k){{ if(sortKey===k) sortAsc=!sortAsc; else {{sortKey=k; sortAsc=(k==='d'||k==='ts');}} render(); }}
function render(){{
  const q=(document.getElementById('q').value||'').toLowerCase();
  let rows=DATA.filter(r=>!q||r.d.toLowerCase().includes(q)||r.r.toLowerCase().includes(q));
  rows.sort((a,b)=>{{const x=a[sortKey],y=b[sortKey];
    let c = (typeof x==='number')?x-y:String(x).localeCompare(String(y)); return sortAsc?c:-c;}});
  const tb=document.getElementById('rows');
  tb.innerHTML=rows.map(r=>{{
    const bw=Math.round(r.v2*46);
    return `<tr><td class='num'><span class='sbar' style='width:${{bw}}px'></span>`+
      `<span class='v2'>${{r.v2.toFixed(3)}}</span></td>`+
      `<td>${{r.d===r.r?r.d:`${{r.d}} <span class='dim'>· ${{r.r}}</span>`}}</td>`+
      `<td class='num'>${{r.lex.toFixed(3)}}</td><td class='num'>${{r.pl.toFixed(3)}}</td>`+
      `<td class='num'>${{r.si.toFixed(3)}}</td><td class='num dim'>${{r.f3.toFixed(3)}}</td>`+
      `<td class='dim'>${{r.ts}}</td></tr>`;
  }}).join('');
  document.getElementById('count').textContent=`${{rows.length}} of ${{DATA.length}} alerts`;
}}
render();
</script></body></html>"""


def build_once(inp: str, out: str, threshold: float, refresh: int) -> int:
    records = load_records(inp)
    htmlout = render(records, threshold, refresh, os.path.basename(inp))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(htmlout)
    return len(records)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-dependency CertSentinel live-scores dashboard.")
    ap.add_argument("--input", default=DEFAULT_IN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--watch", type=int, default=0,
                    help="regenerate every N seconds (page auto-refreshes to match)")
    args = ap.parse_args()

    if args.watch:
        print(f"watching {args.input} -> {args.out} every {args.watch}s (Ctrl+C to stop)")
        try:
            while True:
                n = build_once(args.input, args.out, args.threshold, args.watch)
                print(f"  [{datetime.now():%H:%M:%S}] rebuilt from {n:,} rows")
                time.sleep(args.watch)
        except KeyboardInterrupt:
            print("\nstopped.")
    else:
        n = build_once(args.input, args.out, args.threshold, 0)
        print(f"wrote {args.out} from {n:,} rows. Open it in a browser.")


if __name__ == "__main__":
    main()
