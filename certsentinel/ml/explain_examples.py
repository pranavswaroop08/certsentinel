"""
explain_examples.py — worked explanation cards for the paper (should-have #10).

The pipeline already emits per-domain explanations (ml/predict_live.py):
Model A gives signed SHAP top-3 feature contributions, Model B gives the
per-feature percentiles that drove its anomaly score, and the CharTransformer
gives the lexical probability. This script assembles them into human-readable
"why did the system score this domain?" cards for a handful of representative
examples, so the paper can show the fusion is interpretable rather than a black
box.

Examples are drawn from the aliveness-matched eval set (real, labelled rows with
full cert/graph features): the highest-confidence phishing detections (diversified
across distinct hosting suffixes), plus a benign contrast the system correctly
scores low. Homoglyph robustness is evaluated separately in ml/homoglyph_test.py
(not illustrated here, since the per-domain [UNI] effect is noisy).

Output: docs/explanation_examples.md + output/explanation_examples.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "models"))

from ml.predict_live import predict, DEFAULT_CHECKPOINT  # noqa: E402

OUT_MD = os.path.join(_ROOT, "docs", "explanation_examples.md")
OUT_JSON = os.path.join(_ROOT, "output", "explanation_examples.json")


def _fmt_a(reasons) -> str:
    if not isinstance(reasons, list):
        return "-"
    parts = []
    for r in reasons:
        if isinstance(r, dict):
            arrow = "toward phishing" if r["shap"] > 0 else "toward benign"
            parts.append(f"`{r['feature']}` ({r['shap']:+.2f}, {arrow})")
    return ", ".join(parts) or "-"


def _fmt_b(reasons) -> str:
    if not isinstance(reasons, list):
        return "-"
    parts = [f"`{r['feature']}` (pctl {r['percentile']})"
             for r in reasons if isinstance(r, dict)]
    return ", ".join(parts) or "-"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build explanation cards.")
    ap.add_argument("--input", default=os.path.join(_ROOT, "data", "processed", "fusion_eval_multimodal.csv"))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--n-phish", type=int, default=3)
    ap.add_argument("--n-benign", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    scored = predict(df, explain=True, checkpoint=args.checkpoint)
    scored["label"] = df["label"].to_numpy()

    # DIVERSE phishing picks: highest-confidence detection per distinct PSL
    # suffix, so the cards don't all show one hosting pattern (e.g. *.r2.dev).
    def _suffix(reg: str) -> str:
        parts = str(reg).split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else reg
    phish_all = scored[scored["label"] == 1].sort_values("final_score", ascending=False)
    seen, rows = set(), []
    for r in phish_all.itertuples():
        s = _suffix(r.registrable)
        if s in seen:
            continue
        seen.add(s)
        rows.append(r.Index)
        if len(rows) >= args.n_phish:
            break
    phish = phish_all.loc[rows]
    # Benign contrast: a benign row the system (correctly) scores LOW.
    benign = scored[scored["label"] == 0].sort_values("final_score").head(args.n_benign)
    picks = pd.concat([phish, benign])

    cards = []
    for r in picks.itertuples():
        cards.append({
            "domain": r.registrable,
            "true_label": "phishing" if r.label == 1 else "benign",
            "final_score": float(r.final_score),
            "lexical_score": float(r.lexical_score),
            "p_lex": float(r.p_lex),
            "s_infra": float(r.s_infra),
            "model_a_shap": r.model_a_reasons,
            "model_b_percentiles": r.model_b_reasons,
        })

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"cards": cards}, f, indent=2)

    # ---- markdown ----------------------------------------------------------
    lines = ["# Explanation examples (worked cards)", "",
             "Per-domain explanations from the three fused signals. Model A gives signed",
             "SHAP contributions (+ pushes toward phishing); Model B gives the percentiles of",
             "the cert/graph features that drove its anomaly score; the CharTransformer gives",
             "the lexical probability. All rows are from the aliveness-matched eval set.", ""]
    for c in cards:
        lines += [
            f"## `{c['domain']}`  --  true label: **{c['true_label']}**", "",
            f"- **Fused final score:** {c['final_score']:.3f}",
            f"- **Lexical (CharTransformer):** {c['lexical_score']:.3f}",
            f"- **Model A p_lex:** {c['p_lex']:.3f} -- top SHAP: {_fmt_a(c['model_a_shap'])}",
            f"- **Model B s_infra:** {c['s_infra']:.3f} -- drivers: {_fmt_b(c['model_b_percentiles'])}", "",
        ]
    lines += [
        "## Note on homoglyph attacks", "",
        "The [UNI]-token homoglyph mechanism is evaluated systematically (with a",
        "random-ASCII control and bootstrap CIs) in `ml/homoglyph_test.py`; a single",
        "worked example is omitted here because the per-domain effect is noisy (for some",
        "domains substituting informative brand characters with [UNI] *lowers* the score),",
        "so only the aggregate paired shift is meaningful.", "",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote {OUT_MD} and {OUT_JSON}  ({len(cards)} cards)")
    for c in cards:
        print(f"  {c['true_label']:8s} {c['domain'][:45]:<47} final={c['final_score']:.3f} "
              f"(lex {c['lexical_score']:.2f} / pA {c['p_lex']:.2f} / sB {c['s_infra']:.2f})")


if __name__ == "__main__":
    main()
