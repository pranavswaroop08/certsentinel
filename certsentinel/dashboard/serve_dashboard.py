"""
serve_dashboard.py — LIVE self-updating CertSentinel dashboard (zero dependency).

Unlike build_dashboard.py (which writes a static snapshot), this runs a tiny
stdlib HTTP server. The page polls a JSON endpoint every few seconds, and the
server reads the three pipeline outputs FRESH on every poll:

    output/live_scores*.jsonl   <- ml/score_live_stream.py  (per-domain scores)
    output/alert_labels.csv     <- ml/label_alerts.py --fetch (VT status + label)
    output/alert_precision.json <- ml/label_alerts.py --score (deployment precision)

So the moment label_alerts.py writes a VT verdict or the --score precision, the
open browser tab reflects it — no re-run, no full-page reload, no server infra
(pure http.server from the standard library; nothing to pip install).

Usage:
    python dashboard/serve_dashboard.py                 # http://127.0.0.1:8787
    python dashboard/serve_dashboard.py --port 9000 --poll 5
    python dashboard/serve_dashboard.py --input output/live_scores.jsonl

Bound to localhost only — it is a local research monitor, not a public service.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Pure compute helpers are shared with the static generator so the two views
# can never disagree about what a score / alert / cluster is.
from build_dashboard import (
    campaign_clusters, dedup_alerts, histogram, kpis, load_records,
    score_of, svg_bars, svg_dual_timeline,
)

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_IN = os.path.join(_ROOT, "output", "live_scores_fixed.jsonl")
LABELS_CSV = os.path.join(_ROOT, "output", "alert_labels.csv")
PRECISION_JSON = os.path.join(_ROOT, "output", "alert_precision.json")

_CFG: dict = {}  # populated in main(); read by the request handler


# ---------------------------------------------------------------------------
# label_alerts.py outputs
# ---------------------------------------------------------------------------

def load_labels(path: str) -> dict:
    """registrable -> {vt_status, vt_malicious, label, feed_confirmed} from the
    adjudication CSV (whatever exists so far; may be empty / absent)."""
    out: dict[str, dict] = {}
    if not os.path.exists(path):
        return out
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                reg = (row.get("registrable") or "").strip()
                if reg:
                    out[reg] = {
                        "vt_status": row.get("vt_status", ""),
                        "vt_malicious": row.get("vt_malicious", ""),
                        "label": (row.get("label") or "").strip(),
                        "feed": (row.get("feed_confirmed") or "").strip(),
                    }
    except Exception:
        pass
    return out


def load_precision(path: str) -> dict | None:
    """The --score output: deployment precision + Wilson CI + VT floor."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------

def build_payload() -> dict:
    inp = _CFG["input"]
    threshold = _CFG["threshold"]
    records = load_records(inp)
    alerts = dedup_alerts(records)
    labels = load_labels(LABELS_CSV)
    precision = load_precision(PRECISION_JSON)
    k = kpis(records, alerts, threshold)
    clusters = campaign_clusters(alerts)

    n_labeled = sum(1 for a in alerts
                    if labels.get(a.get("registrable", ""), {}).get("label"))
    n_vt_ok = sum(1 for a in alerts
                  if labels.get(a.get("registrable", ""), {}).get("vt_status") == "ok")

    feed = []
    for a in alerts[:800]:
        reg = a.get("registrable", "")
        lab = labels.get(reg, {})
        feed.append({
            "d": a.get("domain", ""), "r": reg,
            "v2": round(score_of(a), 4),
            "lex": round(float(a.get("lexical_score", 0)), 4),
            "pl": round(float(a.get("p_lex", 0)), 4),
            "si": round(float(a.get("s_infra", 0)), 4),
            "ts": (a.get("ts", "") or "")[:19].replace("T", " "),
            "vt": lab.get("vt_status", ""),
            "vm": lab.get("vt_malicious", ""),
            "lab": lab.get("label", ""),
            "feed": lab.get("feed", ""),
        })

    def clusters_html() -> str:
        rows = []
        for t, g in sorted(clusters["templated"].items(), key=lambda x: -len(x[1])):
            ex = ", ".join(g[:4])
            rows.append(f"<div class='cl'><span class='badge'>{len(g)}x</span>"
                        f"<code>{t}</code><span class='ex'>{ex}"
                        f"{'…' if len(g) > 4 else ''}</span></div>")
        if clusters["gambling"]:
            ex = ", ".join(clusters["gambling"][:6])
            rows.append(f"<div class='cl'><span class='badge gm'>{len(clusters['gambling'])}x</span>"
                        f"<code>gambling / betting spam</code><span class='ex'>{ex}…</span></div>")
        return "".join(rows) or "<div class='empty'>no clusters yet</div>"

    return {
        "kpis": {**k, "n_in_cluster": clusters["n_in_cluster"],
                 "n_labeled": n_labeled, "n_vt_ok": n_vt_ok},
        "hist_svg": svg_bars(histogram(records)),
        "timeline_svg": svg_dual_timeline(*__import__("build_dashboard").timeline(records)),
        "clusters_html": clusters_html(),
        "precision": precision,
        "feed": feed,
        "score_label": "final_score_v2" if k["using_v2"] else "final_score",
        "updated": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        "src": os.path.basename(inp),
    }


# ---------------------------------------------------------------------------
# Page shell (rendered once; data arrives via /data.json polling)
# ---------------------------------------------------------------------------

def page_shell(poll: int) -> str:
    return f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>CertSentinel — live</title><style>
:root {{ --bg:#0e1420; --panel:#161f2f; --panel2:#1d2942; --ink:#e6edf7; --dim:#8fa2be;
  --line:#26344f; --accent:#4f9dff; --alert:#ff5a5a; --ok:#3ecf8e; --warn:#ffb454; }}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);
  font:14px/1.5 -apple-system,Segoe UI,Roboto,Arial,sans-serif}}
header{{display:flex;align-items:baseline;gap:14px;padding:15px 22px;border-bottom:1px solid var(--line);flex-wrap:wrap}}
header h1{{font-size:17px;margin:0}} .sub{{color:var(--dim);font-size:12.5px}}
.live{{display:inline-flex;align-items:center;gap:6px;color:var(--ok);font-size:12px}}
.dot{{width:8px;height:8px;border-radius:50%;background:var(--ok);animation:p 1.6s infinite}}
@keyframes p{{0%,100%{{opacity:1}}50%{{opacity:.25}}}}
.wrap{{padding:18px 22px;max-width:1180px;margin:0 auto}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}}
.kpi{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:13px 15px}}
.kpi .v{{font-size:23px;font-weight:650}} .kpi.al .v{{color:var(--alert)}}
.kpi .l{{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.5px;margin-top:2px}}
.prec{{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);
  border-radius:10px;padding:14px 16px;margin-top:16px}}
.prec h2{{margin:0 0 8px;font-size:12.5px;text-transform:uppercase;letter-spacing:.6px;color:var(--warn)}}
.prec .big{{font-size:26px;font-weight:700}} .prec .row{{display:flex;gap:26px;flex-wrap:wrap;align-items:baseline}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}}
@media(max-width:820px){{.grid2{{grid-template-columns:1fr}}}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.panel h2{{font-size:12.5px;text-transform:uppercase;letter-spacing:.6px;color:var(--dim);margin:0 0 10px}}
.chart{{width:100%;height:160px;display:block}}
.axis{{display:flex;justify-content:space-between;color:var(--dim);font-size:11px;margin-top:4px}}
.cl{{display:flex;align-items:center;gap:9px;padding:5px 0;border-bottom:1px solid var(--line)}}
.cl:last-child{{border-bottom:0}} .cl .ex{{color:var(--dim);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.badge{{background:var(--panel2);color:var(--accent);border-radius:6px;padding:1px 8px;font-weight:650;min-width:34px;text-align:center}}
.badge.gm{{color:var(--warn)}}
.tablewrap{{margin-top:16px;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.tbar{{display:flex;gap:10px;align-items:center;padding:11px 16px;border-bottom:1px solid var(--line)}}
.tbar input{{background:var(--bg);border:1px solid var(--line);color:var(--ink);border-radius:7px;padding:7px 11px;width:260px}}
.count{{color:var(--dim);font-size:12.5px;margin-left:auto}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{text-align:left;padding:8px 15px;border-bottom:1px solid var(--line);white-space:nowrap}}
th{{color:var(--dim);font-size:11px;text-transform:uppercase;cursor:pointer;user-select:none}} th:hover{{color:var(--ink)}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
tbody tr:hover{{background:var(--panel2)}}
.sbar{{display:inline-block;height:7px;border-radius:4px;background:var(--accent);vertical-align:middle;margin-right:7px}}
.v2{{color:var(--alert);font-weight:650}} .dim{{color:var(--dim)}}
.pill{{border-radius:5px;padding:1px 7px;font-size:11.5px;font-weight:600}}
.pill.ph{{background:rgba(255,90,90,.16);color:var(--alert)}} .pill.be{{background:rgba(62,207,142,.15);color:var(--ok)}}
.pill.rev{{background:var(--panel2);color:var(--dim)}} .pill.mal{{background:rgba(255,90,90,.16);color:var(--alert)}}
.empty{{color:var(--dim);padding:22px 0;text-align:center}}
footer{{color:var(--dim);font-size:11.5px;padding:15px 22px;border-top:1px solid var(--line)}}
</style></head><body>
<header><h1>🛰️ CertSentinel — live</h1>
  <span class='sub'>source <code id='src'>…</code> · scoring on <b id='slabel'>…</b> · alert ≥ {_CFG['threshold']}</span>
  <span class='live' style='margin-left:auto'><span class='dot'></span><span id='upd'>connecting…</span></span>
</header>
<div class='wrap'>
  <div class='kpis' id='kpis'></div>
  <div id='precwrap'></div>
  <div class='grid2'>
    <div class='panel'><h2>Score distribution</h2><div id='hist'></div>
      <div class='axis'><span>0.0</span><span>0.5</span><span>1.0</span></div></div>
    <div class='panel'><h2>Timeline — scored (blue) vs alerts (red)</h2><div id='tl'></div></div>
  </div>
  <div class='panel' style='margin-top:16px'><h2>Objective campaign clusters (DGA + gambling)</h2>
    <div id='clusters'></div></div>
  <div class='tablewrap'>
    <div class='tbar'><input id='q' placeholder='filter domains…' oninput='draw()'>
      <span class='count' id='count'></span></div>
    <table><thead><tr>
      <th onclick='sortBy("v2")'>score</th><th onclick='sortBy("d")'>domain</th>
      <th onclick='sortBy("lex")'>lex</th><th onclick='sortBy("pl")'>p_lex</th>
      <th onclick='sortBy("si")'>s_infra</th><th onclick='sortBy("vm")'>VT</th>
      <th onclick='sortBy("lab")'>label</th><th onclick='sortBy("ts")'>time</th>
    </tr></thead><tbody id='rows'></tbody></table>
  </div>
</div>
<footer>Live via local stdlib HTTP server · polling every {poll}s · scores are model
  outputs, not verdicts (docs/RESULTS.md §7).</footer>
<script>
let DATA=[], sortKey='v2', sortAsc=false, P=null;
function sortBy(k){{ if(sortKey===k) sortAsc=!sortAsc; else {{sortKey=k; sortAsc=(k==='d'||k==='ts'||k==='lab');}} draw(); }}
function pill(lab){{ const l=(lab||'').toLowerCase();
  if(l==='phishing') return `<span class='pill ph'>phishing</span>`;
  if(l==='benign') return `<span class='pill be'>benign</span>`;
  if(l) return `<span class='pill rev'>${{lab}}</span>`; return `<span class='dim'>—</span>`; }}
function vtcell(r){{ if(r.vt==='ok'){{ const m=parseInt(r.vm||0);
    return m>=2?`<span class='pill mal'>mal ${{m}}</span>`:`<span class='dim'>ok ${{m||0}}</span>`; }}
  return r.vt?`<span class='dim'>${{r.vt}}</span>`:`<span class='dim'>—</span>`; }}
function draw(){{
  const q=(document.getElementById('q').value||'').toLowerCase();
  let rows=DATA.filter(r=>!q||r.d.toLowerCase().includes(q)||r.r.toLowerCase().includes(q));
  rows.sort((a,b)=>{{const x=a[sortKey],y=b[sortKey];
    let c=(typeof x==='number')?x-y:String(x).localeCompare(String(y)); return sortAsc?c:-c;}});
  document.getElementById('rows').innerHTML=rows.map(r=>{{
    const bw=Math.round(r.v2*44);
    return `<tr><td class='num'><span class='sbar' style='width:${{bw}}px'></span><span class='v2'>${{r.v2.toFixed(3)}}</span></td>`+
      `<td>${{r.d===r.r?r.d:`${{r.d}} <span class='dim'>· ${{r.r}}</span>`}}</td>`+
      `<td class='num'>${{r.lex.toFixed(3)}}</td><td class='num'>${{r.pl.toFixed(3)}}</td><td class='num'>${{r.si.toFixed(3)}}</td>`+
      `<td>${{vtcell(r)}}</td><td>${{pill(r.lab)}}</td><td class='dim'>${{r.ts}}</td></tr>`;}}).join('');
  document.getElementById('count').textContent=`${{rows.length}} of ${{DATA.length}} alerts`;
}}
function kpi(v,l,al){{ return `<div class='kpi${{al?' al':''}}'><div class='v'>${{v}}</div><div class='l'>${{l}}</div></div>`; }}
function apply(p){{
  DATA=p.feed; P=p.precision;
  document.getElementById('src').textContent=p.src;
  document.getElementById('slabel').textContent=p.score_label;
  document.getElementById('upd').textContent='updated '+p.updated;
  const k=p.kpis;
  document.getElementById('kpis').innerHTML=
    kpi(k.n_scored.toLocaleString(),'scored')+kpi(k.n_alerts.toLocaleString(),'alerts',1)+
    kpi((k.alert_rate*100).toFixed(2)+'%','alert rate')+kpi(k.max_score.toFixed(3),'max score')+
    kpi(k.n_in_cluster,'in cluster')+kpi(k.n_vt_ok+' / '+k.n_labeled,'VT / labeled');
  // precision panel appears only once label_alerts.py --score has published it
  const pw=document.getElementById('precwrap');
  if(P){{ const ci=P.precision_wilson_ci95||[null,null];
    pw.innerHTML=`<div class='prec'><h2>Deployment precision (label_alerts.py --score)</h2>
      <div class='row'><span class='big'>${{P.precision!=null?(P.precision*100).toFixed(1)+'%':'—'}}</span>
      <span class='dim'>Wilson 95% CI [${{ci[0]!=null?(ci[0]*100).toFixed(1):'—'}}%, ${{ci[1]!=null?(ci[1]*100).toFixed(1):'—'}}%]</span>
      <span>adjudicated <b>${{P.n_adjudicated}}</b> (${{P.n_phishing}} phishing / ${{P.n_benign}} benign)</span>
      <span class='dim'>unknown ${{P.n_unknown}}</span>
      <span>VT-confirmed floor <b>${{(P.vt_confirmed_floor*100).toFixed(1)}}%</b> (${{P.vt_confirmed_malicious}}/${{P.n_alerts}})</span>
      </div></div>`; }}
  else {{ pw.innerHTML=`<div class='prec'><h2>Deployment precision</h2>
      <span class='dim'>run <code>python ml\\\\label_alerts.py --fetch --input output\\\\${{p.src}}</code>,
      adjudicate the CSV, then <code>--score</code> — the precision appears here live.</span></div>`; }}
  document.getElementById('hist').innerHTML=p.hist_svg;
  document.getElementById('tl').innerHTML=p.timeline_svg;
  document.getElementById('clusters').innerHTML=p.clusters_html;
  draw();
}}
async function tick(){{ try{{ const r=await fetch('/data.json',{{cache:'no-store'}}); apply(await r.json());
    document.querySelector('.dot').style.background='var(--ok)'; }}
  catch(e){{ document.querySelector('.dot').style.background='var(--alert)';
    document.getElementById('upd').textContent='reconnecting…'; }} }}
tick(); setInterval(tick, {poll*1000});
</script></body></html>"""


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/data.json"):
            try:
                payload = json.dumps(build_payload()).encode("utf-8")
            except Exception as e:  # never let one bad poll kill the page
                payload = json.dumps({"error": str(e), "feed": [], "kpis": {}}).encode("utf-8")
            self._send(payload, "application/json")
        elif self.path in ("/", "/index.html"):
            self._send(page_shell(_CFG["poll"]).encode("utf-8"), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def log_message(self, *a):  # silence per-request console spam
        return


def main() -> None:
    ap = argparse.ArgumentParser(description="Live self-updating CertSentinel dashboard (stdlib only).")
    ap.add_argument("--input", default=DEFAULT_IN)
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--poll", type=int, default=5, help="browser poll interval (seconds)")
    ap.add_argument("--threshold", type=float, default=0.9)
    args = ap.parse_args()
    _CFG.update(input=os.path.abspath(args.input), poll=args.poll, threshold=args.threshold)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"live dashboard: {url}")
    print(f"  reading  {_CFG['input']}")
    print(f"           {LABELS_CSV} (VT labels, when present)")
    print(f"           {PRECISION_JSON} (precision, when --score has run)")
    print(f"  browser polls every {args.poll}s — leave this running; Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
        srv.shutdown()


if __name__ == "__main__":
    main()
