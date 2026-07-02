"""
model_b_anomaly.py — unsupervised cert/graph anomaly scorer (Model B).

The 11 certificate/graph features are constant defaults in the labelled corpus,
so they cannot be learned supervised. On the live CT stream they carry real,
varied signal, so Model B scores them as an anomaly against the live baseline
and emits s_infra in [0, 1].

Design (per the Stage 4B spec):
  * Primary — Isolation Forest over the 11-feature vectors. The raw anomaly
    score is mapped to [0,1] via its empirical percentile against the training
    (live-baseline) distribution, so s_infra is bounded and calibrated.
  * Fallback/guardrail — per-feature robust z-scores (median / MAD). Used when
    the forest is unavailable (mid-refit / not yet fit). Model B never goes
    dark: if the forest can't score, the z-aggregate carries s_infra.
  * Explanation — the top per-feature |z| values are always surfaced as the
    human-readable reason ("validity_days at 3.1sigma, asn_domain_count 2.8"),
    giving Model B a SHAP-equivalent so Stage 9's explanation package is
    consistent with Model A.

Higher s_infra = more anomalous = more suspicious.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from ml.feature_contract import MODEL_B_FEATURES  # noqa: E402

MODEL_DIR = os.path.join(_ROOT, "data", "models")
ISO_OUT = os.path.join(MODEL_DIR, "model_b_isoforest.joblib")
BASELINE_OUT = os.path.join(MODEL_DIR, "model_b_baseline.json")

_MAD_SCALE = 1.4826  # makes MAD a consistent estimator of sigma for normal data
_TOP_REASONS = 3


def _matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce the Model B feature columns to numeric, in contract order."""
    out = pd.DataFrame(index=df.index)
    for c in MODEL_B_FEATURES:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    return out


def _robust_baseline(X: pd.DataFrame) -> dict:
    """Per-feature median and MAD-derived sigma (floored to avoid div-by-zero
    on near-constant boolean features)."""
    base = {}
    for c in MODEL_B_FEATURES:
        col = X[c].dropna()
        med = float(col.median()) if len(col) else 0.0
        mad = float((col - med).abs().median()) if len(col) else 0.0
        sigma = _MAD_SCALE * mad
        if sigma <= 1e-9:  # constant / near-constant feature
            std = float(col.std()) if len(col) else 0.0
            sigma = std if std > 1e-9 else 1.0
        base[c] = {"median": med, "sigma": sigma}
    return base


def _zscores(X: pd.DataFrame, baseline: dict) -> pd.DataFrame:
    z = pd.DataFrame(index=X.index)
    for c in MODEL_B_FEATURES:
        med = baseline[c]["median"]
        sigma = baseline[c]["sigma"]
        z[c] = (X[c].fillna(med) - med) / sigma
    return z


def _z_aggregate_to_unit(max_abs_z: np.ndarray) -> np.ndarray:
    """Squash the max per-row |z| into [0,1] with a smooth saturating curve
    (z=3 -> 0.63, z=6 -> 0.86, z=9 -> 0.95)."""
    return 1.0 - np.exp(-np.clip(max_abs_z, 0, None) / 3.0)


class ModelB:
    def __init__(self, iso, baseline: dict, anomaly_support: np.ndarray | None):
        self.iso = iso
        self.baseline = baseline
        # sorted training anomaly-raw scores, for empirical-percentile mapping
        self.anomaly_support = anomaly_support

    # -- fit ----------------------------------------------------------------
    @classmethod
    def fit(cls, df: pd.DataFrame, contamination="auto", random_state=42) -> "ModelB":
        X = _matrix(df)
        baseline = _robust_baseline(X)
        Xi = X.fillna(pd.Series({c: baseline[c]["median"] for c in MODEL_B_FEATURES}))
        iso = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        iso.fit(Xi)
        anomaly_raw = -iso.score_samples(Xi)  # higher = more anomalous
        support = np.sort(anomaly_raw)
        return cls(iso, baseline, support)

    # -- score --------------------------------------------------------------
    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        X = _matrix(df)
        z = _zscores(X, self.baseline)
        abs_z = z.abs()
        max_abs_z = abs_z.max(axis=1).to_numpy()

        if self.iso is not None and self.anomaly_support is not None:
            Xi = X.fillna(pd.Series({c: self.baseline[c]["median"] for c in MODEL_B_FEATURES}))
            anomaly_raw = -self.iso.score_samples(Xi)
            # empirical percentile of this anomaly score vs the training support
            ranks = np.searchsorted(self.anomaly_support, anomaly_raw, side="right")
            s_infra = ranks / max(len(self.anomaly_support), 1)
            method = "isolation_forest"
        else:
            s_infra = _z_aggregate_to_unit(max_abs_z)
            method = "zscore_fallback"

        # human-readable reasons: top |z| features per row
        reasons = []
        znp = z.to_numpy()
        for i in range(len(df)):
            order = np.argsort(-np.abs(znp[i]))[:_TOP_REASONS]
            reasons.append([
                {"feature": MODEL_B_FEATURES[j], "sigma": round(float(znp[i, j]), 2)}
                for j in order if abs(znp[i, j]) >= 1.0
            ])

        out = pd.DataFrame(index=df.index)
        out["s_infra"] = np.round(s_infra, 4)
        out["method"] = method
        out["max_abs_z"] = np.round(max_abs_z, 2)
        out["reasons"] = reasons
        return out

    # -- persistence --------------------------------------------------------
    def save(self, model_dir: str = MODEL_DIR) -> None:
        os.makedirs(model_dir, exist_ok=True)
        if joblib is not None and self.iso is not None:
            joblib.dump(
                {"iso": self.iso, "anomaly_support": self.anomaly_support},
                os.path.join(model_dir, "model_b_isoforest.joblib"),
            )
        with open(os.path.join(model_dir, "model_b_baseline.json"), "w", encoding="utf-8") as fh:
            json.dump({"features": MODEL_B_FEATURES, "baseline": self.baseline}, fh, indent=2)

    @classmethod
    def load(cls, model_dir: str = MODEL_DIR) -> "ModelB":
        with open(os.path.join(model_dir, "model_b_baseline.json"), encoding="utf-8") as fh:
            baseline = json.load(fh)["baseline"]
        iso, support = None, None
        iso_path = os.path.join(model_dir, "model_b_isoforest.joblib")
        if joblib is not None and os.path.exists(iso_path):
            blob = joblib.load(iso_path)
            iso, support = blob.get("iso"), blob.get("anomaly_support")
        return cls(iso, baseline, support)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Fit Model B on the live cert/graph baseline.")
    ap.add_argument("--live", default=os.path.join(_ROOT, "data", "raw", "ct_live_features.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.live)
    print(f"fitting Model B on {len(df)} live rows, {len(MODEL_B_FEATURES)} features")
    mb = ModelB.fit(df)
    mb.save()
    print(f"saved isolation forest + baseline to {MODEL_DIR}")

    scored = mb.score(df)
    s = scored["s_infra"]
    print(f"\ns_infra distribution: min={s.min():.3f} median={s.median():.3f} "
          f"p90={s.quantile(0.9):.3f} p99={s.quantile(0.99):.3f} max={s.max():.3f}")
    print(f"method: {scored['method'].iloc[0]}")

    top = scored.sort_values("s_infra", ascending=False).head(5)
    print("\ntop-5 most anomalous live domains:")
    for idx, row in top.iterrows():
        dom = df.loc[idx, "domain"] if "domain" in df.columns else idx
        reason = ", ".join(f"{r['feature']} {r['sigma']:+.1f}s" for r in row["reasons"]) or "(no >1s feature)"
        print(f"  s_infra={row['s_infra']:.3f}  {str(dom)[:45]:<45}  {reason}")


if __name__ == "__main__":
    main()
