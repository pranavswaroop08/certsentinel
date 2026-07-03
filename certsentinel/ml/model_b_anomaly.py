"""
model_b_anomaly.py — unsupervised cert/graph anomaly scorer (Model B).

The 10 certificate/graph features are constant defaults in the labelled corpus,
so they cannot be learned supervised. On the live CT stream they carry real,
varied signal, so Model B scores them as an anomaly against the live baseline
and emits s_infra in [0, 1].

Design (per the Stage 4B spec, revised after review):
  * Inputs are RAW features only — no hand-built composites. A pre-composited
    boolean (like the old free_cert_risk_combo) defeats the Isolation Forest's
    job of discovering multivariate interactions itself and pollutes the
    per-feature explanation layer. See ml.feature_contract for the rationale.
  * Heavy-tailed graph features (ns_degree, shared_ip_count, ...) follow
    power-law-ish distributions, so they are log1p-transformed BEFORE any
    statistic is computed. A raw "+11 sigma" on a power-law feature is not a
    calibrated statement; on the log scale the robust z is defensible, and
    user-facing explanations avoid sigma entirely (see below).
  * Primary — Isolation Forest over the transformed 10-feature vectors. The
    raw anomaly score is mapped to [0,1] via its empirical percentile against
    the training (live-baseline) distribution, so s_infra is bounded and
    calibrated.
  * Fallback/guardrail — per-feature robust z-scores (median / MAD on the
    transformed scale). Used when the forest is unavailable (mid-refit / not
    yet fit). Model B never goes dark: if the forest can't score, the
    z-aggregate carries s_infra.
  * Explanation — the top per-feature deviations are surfaced as empirical
    PERCENTILES vs the live baseline ("graph_component_size at p99.9"), not
    sigma. Percentiles are calibrated regardless of the feature's shape and
    give Model B a SHAP-equivalent consistent with Model A's explanations.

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

from ml.feature_contract import MODEL_B_FEATURES, MODEL_B_LOG_FEATURES  # noqa: E402

MODEL_DIR = os.path.join(_ROOT, "data", "models")

_MAD_SCALE = 1.4826  # makes MAD a consistent estimator of sigma for normal data
_TOP_REASONS = 3
# A feature only appears in the explanation if it sits in the outer tails of
# the live baseline (beyond p95 / below p5).
_REASON_PCT_HI = 95.0
_REASON_PCT_LO = 5.0


def _matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce the Model B feature columns to numeric, in contract order."""
    out = pd.DataFrame(index=df.index)
    for c in MODEL_B_FEATURES:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    return out


def _transform(X: pd.DataFrame) -> pd.DataFrame:
    """log1p the heavy-tailed graph features; leave the rest on their scale."""
    out = X.copy()
    for c in MODEL_B_LOG_FEATURES:
        if c in out.columns:
            out[c] = np.log1p(out[c].clip(lower=0))
    return out


def _robust_baseline(Xt: pd.DataFrame) -> dict:
    """Per-feature median and MAD-derived sigma on the TRANSFORMED scale
    (floored to avoid div-by-zero on near-constant boolean features)."""
    base = {}
    for c in MODEL_B_FEATURES:
        col = Xt[c].dropna()
        med = float(col.median()) if len(col) else 0.0
        mad = float((col - med).abs().median()) if len(col) else 0.0
        sigma = _MAD_SCALE * mad
        if sigma <= 1e-9:  # constant / near-constant feature
            std = float(col.std()) if len(col) else 0.0
            sigma = std if std > 1e-9 else 1.0
        base[c] = {"median": med, "sigma": sigma}
    return base


def _zscores(Xt: pd.DataFrame, baseline: dict) -> pd.DataFrame:
    z = pd.DataFrame(index=Xt.index)
    for c in MODEL_B_FEATURES:
        med = baseline[c]["median"]
        sigma = baseline[c]["sigma"]
        z[c] = (Xt[c].fillna(med) - med) / sigma
    return z


def _z_aggregate_to_unit(max_abs_z: np.ndarray) -> np.ndarray:
    """Squash the max per-row |z| into [0,1] with a smooth saturating curve
    (z=3 -> 0.63, z=6 -> 0.86, z=9 -> 0.95). Fallback path only."""
    return 1.0 - np.exp(-np.clip(max_abs_z, 0, None) / 3.0)


class ModelB:
    def __init__(
        self,
        iso,
        baseline: dict,
        anomaly_support: np.ndarray | None,
        feature_support: dict | None,
    ):
        self.iso = iso
        self.baseline = baseline
        # sorted training anomaly-raw scores, for empirical-percentile mapping
        self.anomaly_support = anomaly_support
        # per-feature sorted transformed training values, for percentile
        # explanations ("this domain's graph_component_size is at p99.9")
        self.feature_support = feature_support or {}

    # -- fit ----------------------------------------------------------------
    @classmethod
    def fit(cls, df: pd.DataFrame, contamination="auto", random_state=42) -> "ModelB":
        Xt = _transform(_matrix(df))
        baseline = _robust_baseline(Xt)
        Xi = Xt.fillna(pd.Series({c: baseline[c]["median"] for c in MODEL_B_FEATURES}))
        iso = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        iso.fit(Xi)
        anomaly_raw = -iso.score_samples(Xi)  # higher = more anomalous
        support = np.sort(anomaly_raw)
        feature_support = {
            c: np.sort(Xt[c].dropna().to_numpy()) for c in MODEL_B_FEATURES
        }
        return cls(iso, baseline, support, feature_support)

    # -- score --------------------------------------------------------------
    def _feature_percentiles(self, Xt: pd.DataFrame) -> pd.DataFrame:
        """Empirical percentile of each transformed value vs the live baseline.
        NaN values get percentile NaN (they never appear in explanations)."""
        pct = pd.DataFrame(index=Xt.index)
        for c in MODEL_B_FEATURES:
            sup = self.feature_support.get(c)
            if sup is None or len(sup) == 0:
                pct[c] = np.nan
                continue
            vals = Xt[c].to_numpy()
            # midpoint of left/right ranks handles ties (booleans) sanely:
            # a value equal to 92% of the baseline lands near its mass centre
            # instead of p100.
            left = np.searchsorted(sup, vals, side="left")
            right = np.searchsorted(sup, vals, side="right")
            pct[c] = 100.0 * (left + right) / (2.0 * len(sup))
            pct.loc[Xt[c].isna(), c] = np.nan
        return pct

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        Xt = _transform(_matrix(df))
        z = _zscores(Xt, self.baseline)
        max_abs_z = z.abs().max(axis=1).to_numpy()
        pct = self._feature_percentiles(Xt)

        if self.iso is not None and self.anomaly_support is not None:
            Xi = Xt.fillna(pd.Series({c: self.baseline[c]["median"] for c in MODEL_B_FEATURES}))
            anomaly_raw = -self.iso.score_samples(Xi)
            # empirical percentile of this anomaly score vs the training support
            ranks = np.searchsorted(self.anomaly_support, anomaly_raw, side="right")
            s_infra = ranks / max(len(self.anomaly_support), 1)
            method = "isolation_forest"
        else:
            s_infra = _z_aggregate_to_unit(max_abs_z)
            method = "zscore_fallback"

        # human-readable reasons: features in the outer tails of the baseline,
        # reported as percentiles (calibrated for any distribution shape)
        reasons = []
        pnp = pct.to_numpy()
        for i in range(len(df)):
            row = pnp[i]
            # distance from the median percentile ranks the most extreme first
            extremity = np.abs(np.nan_to_num(row, nan=50.0) - 50.0)
            order = np.argsort(-extremity)[:_TOP_REASONS]
            reasons.append([
                {"feature": MODEL_B_FEATURES[j], "percentile": round(float(row[j]), 1)}
                for j in order
                if not np.isnan(row[j])
                and (row[j] >= _REASON_PCT_HI or row[j] <= _REASON_PCT_LO)
            ])

        out = pd.DataFrame(index=df.index)
        out["s_infra"] = np.round(s_infra, 4)
        out["method"] = method
        out["reasons"] = reasons
        return out

    # -- persistence --------------------------------------------------------
    def save(self, model_dir: str = MODEL_DIR) -> None:
        os.makedirs(model_dir, exist_ok=True)
        if joblib is not None and self.iso is not None:
            joblib.dump(
                {
                    "iso": self.iso,
                    "anomaly_support": self.anomaly_support,
                    "feature_support": self.feature_support,
                    "features": MODEL_B_FEATURES,
                },
                os.path.join(model_dir, "model_b_isoforest.joblib"),
            )
        with open(os.path.join(model_dir, "model_b_baseline.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "features": MODEL_B_FEATURES,
                    "log_features": sorted(MODEL_B_LOG_FEATURES),
                    "baseline": self.baseline,
                },
                fh,
                indent=2,
            )

    @classmethod
    def load(cls, model_dir: str = MODEL_DIR) -> "ModelB":
        with open(os.path.join(model_dir, "model_b_baseline.json"), encoding="utf-8") as fh:
            blob = json.load(fh)
        if blob.get("features") != MODEL_B_FEATURES:
            raise ValueError(
                "Model B contract drift: saved features != feature_contract. Refit "
                f"required.\n saved: {blob.get('features')}\n code:  {MODEL_B_FEATURES}"
            )
        baseline = blob["baseline"]
        iso, support, feature_support = None, None, None
        iso_path = os.path.join(model_dir, "model_b_isoforest.joblib")
        if joblib is not None and os.path.exists(iso_path):
            saved = joblib.load(iso_path)
            if saved.get("features") == MODEL_B_FEATURES:
                iso = saved.get("iso")
                support = saved.get("anomaly_support")
                feature_support = saved.get("feature_support")
        return cls(iso, baseline, support, feature_support)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Fit Model B on the live cert/graph baseline.")
    ap.add_argument("--live", default=os.path.join(_ROOT, "data", "raw", "ct_live_features.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.live)
    print(f"fitting Model B on {len(df)} live rows, {len(MODEL_B_FEATURES)} features "
          f"({len(MODEL_B_LOG_FEATURES)} log1p-transformed)")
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
        reason = ", ".join(
            f"{r['feature']} p{r['percentile']:.1f}" for r in row["reasons"]
        ) or "(no tail feature)"
        print(f"  s_infra={row['s_infra']:.3f}  {str(dom)[:45]:<45}  {reason}")


if __name__ == "__main__":
    main()
