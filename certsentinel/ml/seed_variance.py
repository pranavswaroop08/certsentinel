"""Seed-variance sweep for the paper's headline numbers.

Model A: full retrain per seed (split + XGBoost RNG), byte-identical protocol
to ml/train_model_a.py (calls its train() directly, temp tag).

Fusion: three scores computed ONCE (they are deterministic given the frozen
models); per seed we replay measure_fusion.py's exact calibration/held-out
split + logistic fit, and report pooled ROC/PR, within-TLD macro AUC, and
OpenPhish-only ROC.

Output: data/processed/seed_variance.json + console table.
"""
import sys, os, json
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

SEEDS = [42, 43, 44, 45, 46]

# ---------------- Model A sweep ----------------
from ml.train_model_a import train as train_a, _paths

a_rows = []
for seed in SEEDS:
    print(f"\n########## Model A v2_tld seed={seed} ##########")
    m = train_a("data/processed/model_a_v2_tld_dataset.csv", tag="seedvar_tmp", seed=seed)
    a_rows.append({"seed": seed, "auc": m["auc"], "f1": m["f1"],
                   "precision": m["precision"], "recall": m["recall"],
                   "com_only_auc": m.get("com_only", {}).get("auc")})

# remove the temp artifacts so they can't be mistaken for real models
for p in _paths("seedvar_tmp").values():
    if os.path.exists(p):
        os.remove(p)

# ---------------- Fusion sweep ----------------
from ml.predict_live import predict as predict_ab, transformer_scores
from ml.measure_fusion import tld_stratified_auc, SCORES
from ml.build_model_a_corpus_v2 import _EXTRACT

df = pd.read_csv("data/processed/fusion_eval_multimodal.csv")
y = df["label"].astype(int).to_numpy()
print(f"\nScoring fusion eval set once ({len(df)} rows) ...")
ab = predict_ab(df, explain=False)
lex = transformer_scores(ab["registrable"], os.path.join("models", "best_char_transformer_v2_tld.pt"))
S = pd.DataFrame({"lexical_score": lex,
                  "p_lex": ab["p_lex"].to_numpy(),
                  "s_infra": ab["s_infra"].to_numpy()})
tld_all = ab["registrable"].map(lambda d: _EXTRACT(str(d)).suffix).to_numpy()
source = df["source"].to_numpy()

f_rows = []
idx = np.arange(len(S))
for seed in SEEDS:
    cal_i, ho_i = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)
    lr = LogisticRegression(max_iter=1000)
    lr.fit(S.iloc[cal_i][SCORES], y[cal_i])
    ho_fused = lr.predict_proba(S.iloc[ho_i][SCORES])[:, 1]
    y_ho = y[ho_i]
    pooled = roc_auc_score(y_ho, ho_fused)
    pr = average_precision_score(y_ho, ho_fused)
    wt = tld_stratified_auc(y_ho, ho_fused, tld_all[ho_i])
    op_mask = (source[ho_i] == "openphish") | (y_ho == 0)
    op_roc = roc_auc_score(y_ho[op_mask], ho_fused[op_mask]) if (y_ho[op_mask] == 1).sum() >= 10 else float("nan")
    f_rows.append({"seed": seed,
                   "pooled_roc_auc": round(float(pooled), 4),
                   "pr_auc": round(float(pr), 4),
                   "within_tld_macro_auc": wt["macro_auc"],
                   "within_tld_n_tlds": wt["n_tlds"],
                   "openphish_only_roc": round(float(op_roc), 4)})

# ---------------- summarize ----------------
def stats(rows, key):
    v = np.array([r[key] for r in rows if r[key] is not None and not np.isnan(r[key])])
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}

out = {
    "seeds": SEEDS,
    "protocol": {
        "model_a": "full retrain per seed (train/test split + XGBoost RNG), "
                   "same code path as ml/train_model_a.py",
        "fusion": "scores computed once (deterministic given frozen models); "
                  "per-seed calibration/held-out split + logistic fit replays "
                  "ml/measure_fusion.py exactly (test_size=0.5, stratified)",
    },
    "model_a_v2_tld": {"runs": a_rows,
                       "auc": stats(a_rows, "auc"),
                       "f1": stats(a_rows, "f1"),
                       "com_only_auc": stats(a_rows, "com_only_auc")},
    "fusion_3signal": {"runs": f_rows,
                       "pooled_roc_auc": stats(f_rows, "pooled_roc_auc"),
                       "pr_auc": stats(f_rows, "pr_auc"),
                       "within_tld_macro_auc": stats(f_rows, "within_tld_macro_auc"),
                       "openphish_only_roc": stats(f_rows, "openphish_only_roc")},
}

path = os.path.join("data", "processed", "seed_variance.json")
with open(path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)

print("\n=============== SEED VARIANCE SUMMARY ===============")
print(f"{'metric':<28}{'mean':>8}{'std':>8}{'min':>8}{'max':>8}")
for name, block, key in [
    ("Model A AUC", out["model_a_v2_tld"], "auc"),
    ("Model A F1", out["model_a_v2_tld"], "f1"),
    ("Model A .com-only AUC", out["model_a_v2_tld"], "com_only_auc"),
    ("Fusion pooled ROC-AUC", out["fusion_3signal"], "pooled_roc_auc"),
    ("Fusion PR-AUC", out["fusion_3signal"], "pr_auc"),
    ("Fusion within-TLD AUC", out["fusion_3signal"], "within_tld_macro_auc"),
    ("Fusion OpenPhish-only ROC", out["fusion_3signal"], "openphish_only_roc"),
]:
    s = block[key]
    print(f"{name:<28}{s['mean']:>8.4f}{s['std']:>8.4f}{s['min']:>8.4f}{s['max']:>8.4f}")
print(f"\nwrote {path}")
