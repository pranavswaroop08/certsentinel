"""
ml/test_model_b_anomaly.py
==========================

Unit + regression suite for ``ml/model_b_anomaly.py`` (Model B).

Born from the Jul 2026 Model B audit, which found the production score
inverted (raw AUC 0.39 vs labels) on the fusion eval set. The root causes are
pinned here as synthetic regressions so they cannot silently return:

  * run-global features must stay out of the contract (issuer_diversity_score);
  * run-scale graph counts make a frozen baseline incommensurable with foreign
    batches — large batches must self-calibrate;
  * string booleans must map to 1/0, not die to NaN;
  * contract drift must raise on BOTH persisted artifacts;
  * degenerate inputs must fail loudly, never score as "perfectly normal".

All populations are generated in-memory with a seeded RNG — no network, no
dependence on the repo's data files. Two integration checks against the saved
artifacts / collected eval set run only when those files exist.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ml.feature_contract import MODEL_B_FEATURES  # noqa: E402
from ml.model_b_anomaly import (  # noqa: E402
    MODEL_DIR,
    RECALIBRATE_MIN,
    ModelB,
    _matrix,
)

joblib = pytest.importorskip("joblib")


# ---------------------------------------------------------------------------
# Synthetic population helpers
# ---------------------------------------------------------------------------

def make_population(
    n: int,
    rng: np.random.RandomState,
    component_size: int | None = None,
    n_weird: int = 0,
) -> pd.DataFrame:
    """A plausible cert/graph population. ``component_size`` pins that column
    to a single run-wide value (the mega-component effect of a big crawl);
    the last ``n_weird`` rows get per-domain extreme infrastructure."""
    df = pd.DataFrame({
        "issuer_is_letsencrypt": rng.binomial(1, 0.4, n),
        "validity_days": rng.choice([90, 90, 365], n),
        "wildcard_present": rng.binomial(1, 0.2, n),
        "hours_since_issuance": rng.lognormal(6.0, 1.0, n),
        "ns_degree": rng.poisson(2, n),
        "shared_ip_count": rng.poisson(1, n),
        "cert_reuse_partner_count": rng.poisson(1, n),
        "graph_component_size": (np.full(n, component_size)
                                 if component_size is not None
                                 else rng.poisson(4, n) + 1),
        "asn_domain_count": rng.poisson(10, n) + 1,
    })
    if n_weird:
        idx = df.index[-n_weird:]
        df.loc[idx, "ns_degree"] = 200
        df.loc[idx, "shared_ip_count"] = 100
        df.loc[idx, "cert_reuse_partner_count"] = 50
        df.loc[idx, "hours_since_issuance"] = 1.0
        df.loc[idx, "validity_days"] = 3650
    return df


@pytest.fixture(scope="module")
def baseline_model() -> ModelB:
    """A ModelB fit on a small, ordinary population (a stand-in for the
    CT-stream live baseline)."""
    rng = np.random.RandomState(7)
    return ModelB.fit(make_population(250, rng))


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

def test_contract_has_nine_per_domain_features():
    assert len(MODEL_B_FEATURES) == 9


def test_contract_excludes_run_global_statistic():
    # issuer_diversity_score is constant within a collection run (the tracker
    # method takes no domain argument) — re-adding it would put a zero-signal,
    # batch-shifting constant back into the forest and the explanations.
    assert "issuer_diversity_score" not in MODEL_B_FEATURES


# ---------------------------------------------------------------------------
# Core scoring behavior
# ---------------------------------------------------------------------------

def test_score_bounds_and_determinism(baseline_model):
    rng = np.random.RandomState(11)
    batch = make_population(80, rng)
    a = baseline_model.score(batch)["s_infra"]
    b = baseline_model.score(batch)["s_infra"]
    valid = a.dropna()
    assert ((valid >= 0) & (valid <= 1)).all()
    assert (a.fillna(-1) == b.fillna(-1)).all()


def test_recalibration_triggers_by_batch_size(baseline_model):
    rng = np.random.RandomState(13)
    small = make_population(RECALIBRATE_MIN - 1, rng)
    large = make_population(RECALIBRATE_MIN, rng)
    assert (baseline_model.score(small)["method"] == "isolation_forest").all()
    assert (baseline_model.score(large)["method"] == "isolation_forest_recalibrated").all()


def test_recalibrated_scoring_is_deterministic(baseline_model):
    rng = np.random.RandomState(17)
    batch = make_population(RECALIBRATE_MIN + 50, rng)
    a = baseline_model.score(batch)["s_infra"]
    b = baseline_model.score(batch)["s_infra"]
    assert (a == b).all()


def test_midpoint_percentile_centres_in_sample_scores(baseline_model):
    # In-sample self-score: every anomaly value IS in the support, so with the
    # midpoint tie convention the batch must centre near 0.5 and nothing can
    # pile up at exactly 1.0 (the old side='right' convention biased upward).
    rng = np.random.RandomState(7)
    pop = make_population(250, rng)
    s = baseline_model.score(pop, recalibrate=False)["s_infra"].dropna()
    assert abs(s.median() - 0.5) < 0.05
    assert (s == 1.0).mean() < 0.005


# ---------------------------------------------------------------------------
# The audit regressions: run-scale incommensurability
# ---------------------------------------------------------------------------

def test_mega_component_batch_does_not_saturate_by_default(baseline_model):
    # A big crawl unions everything into one huge component: every row carries
    # graph_component_size far beyond anything in a small frozen baseline.
    # Default (self-calibrated) scoring must treat that shared value as the
    # batch norm, not as per-row anomaly. This is the exact mechanism that
    # saturated 76% of the fusion eval set >= 0.95 and inverted s_infra.
    rng = np.random.RandomState(19)
    foreign = make_population(400, rng, component_size=5000)
    s = baseline_model.score(foreign)["s_infra"].dropna()
    assert (s >= 0.95).mean() < 0.15
    assert abs(s.median() - 0.5) < 0.10


def test_forced_frozen_baseline_documents_the_failure_mode(baseline_model):
    # Same foreign batch, recalibration forced OFF: the run-scale artifact is
    # back and the batch reads blanket-anomalous. This test exists so the
    # failure mode stays visible (and so someone "simplifying" score() by
    # removing recalibration breaks the suite).
    rng = np.random.RandomState(19)
    foreign = make_population(400, rng, component_size=5000)
    s = baseline_model.score(foreign, recalibrate=False)["s_infra"].dropna()
    assert s.median() > 0.6


def test_weird_minority_ranks_high_under_recalibration(baseline_model):
    rng = np.random.RandomState(23)
    n_weird = 15
    batch = make_population(300, rng, n_weird=n_weird)
    s = baseline_model.score(batch)["s_infra"]
    weird, normal = s.iloc[-n_weird:], s.iloc[:-n_weird]
    assert weird.median() > 0.9
    assert weird.median() > normal.median() + 0.3


# ---------------------------------------------------------------------------
# Input hygiene
# ---------------------------------------------------------------------------

def test_string_booleans_map_to_numeric():
    probe = pd.DataFrame({c: [0, 1] for c in MODEL_B_FEATURES})
    probe["issuer_is_letsencrypt"] = ["True", "False"]
    probe["wildcard_present"] = ["false", "TRUE"]
    m = _matrix(probe)
    assert m["issuer_is_letsencrypt"].tolist() == [1, 0]
    assert m["wildcard_present"].tolist() == [0, 1]


def test_string_booleans_survive_end_to_end(baseline_model):
    rng = np.random.RandomState(29)
    batch = make_population(30, rng)
    batch["issuer_is_letsencrypt"] = np.where(
        batch["issuer_is_letsencrypt"] == 1, "True", "False")
    s = baseline_model.score(batch)["s_infra"]
    assert s.notna().all()


def test_non_numeric_garbage_warns_loudly(capfd):
    probe = pd.DataFrame({c: [1, 2] for c in MODEL_B_FEATURES})
    probe["ns_degree"] = ["lots", "few"]
    _matrix(probe)
    err = capfd.readouterr().err
    assert "coerced to NaN" in err and "ns_degree" in err


def test_frame_without_any_contract_feature_raises(baseline_model):
    with pytest.raises(ValueError, match="none of the contract features"):
        baseline_model.score(pd.DataFrame({"domain": ["x.com"]}))


def test_all_nan_row_scores_nan_not_normal(baseline_model):
    # Median-imputing a fully-missing row used to yield a confident "very
    # normal" score — a broken upstream pipeline must be visible downstream.
    row = pd.DataFrame({c: [np.nan] for c in MODEL_B_FEATURES})
    out = baseline_model.score(row)
    assert np.isnan(out["s_infra"].iloc[0])


def test_negative_inputs_do_not_crash(baseline_model):
    row = pd.DataFrame({c: [-5] for c in MODEL_B_FEATURES})
    s = baseline_model.score(row)["s_infra"].iloc[0]
    assert 0.0 <= s <= 1.0


# ---------------------------------------------------------------------------
# Persistence + contract drift
# ---------------------------------------------------------------------------

def test_save_load_roundtrip_preserves_scores(tmp_path, baseline_model):
    rng = np.random.RandomState(31)
    batch = make_population(60, rng)
    baseline_model.save(str(tmp_path))
    reloaded = ModelB.load(str(tmp_path))
    a = baseline_model.score(batch)["s_infra"].to_numpy()
    b = reloaded.score(batch)["s_infra"].to_numpy()
    assert np.allclose(a, b, equal_nan=True)


def test_baseline_json_drift_raises(tmp_path, baseline_model):
    baseline_model.save(str(tmp_path))
    path = tmp_path / "model_b_baseline.json"
    blob = json.loads(path.read_text(encoding="utf-8"))
    blob["features"] = blob["features"][:-1]
    path.write_text(json.dumps(blob), encoding="utf-8")
    with pytest.raises(ValueError, match="contract drift"):
        ModelB.load(str(tmp_path))


def test_joblib_drift_raises_not_silent_fallback(tmp_path, baseline_model):
    # The old behavior silently dropped the forest and degraded to the z-score
    # fallback — half the contract failed open.
    baseline_model.save(str(tmp_path))
    jpath = tmp_path / "model_b_isoforest.joblib"
    blob = joblib.load(jpath)
    blob["features"] = blob["features"][:-1]
    joblib.dump(blob, jpath)
    with pytest.raises(ValueError, match="contract drift"):
        ModelB.load(str(tmp_path))


# ---------------------------------------------------------------------------
# Integration (only when the repo artifacts / collected set are present)
# ---------------------------------------------------------------------------

_EVAL_CSV = os.path.join(_ROOT, "data", "processed", "fusion_eval_multimodal.csv")
_ARTIFACT = os.path.join(MODEL_DIR, "model_b_baseline.json")


@pytest.mark.skipif(not os.path.exists(_ARTIFACT), reason="no saved Model B artifact")
def test_saved_artifact_loads_under_current_contract():
    mb = ModelB.load(MODEL_DIR)
    assert mb.iso is not None


@pytest.mark.skipif(
    not (os.path.exists(_ARTIFACT) and os.path.exists(_EVAL_CSV)),
    reason="no saved artifact / collected eval set",
)
def test_s_infra_not_inverted_on_fusion_eval_set():
    # The audit's headline regression: on the aliveness-matched eval set the
    # frozen-baseline score came out INVERTED (raw AUC 0.39 — higher anomaly
    # predicted benign). Self-calibrated scoring must stay on the honest side.
    from sklearn.metrics import roc_auc_score
    ev = pd.read_csv(_EVAL_CSV)
    mb = ModelB.load(MODEL_DIR)
    scored = mb.score(ev)
    assert (scored["method"] == "isolation_forest_recalibrated").all()
    auc = roc_auc_score(ev["label"], scored["s_infra"])
    assert auc >= 0.5, f"s_infra inverted again: AUC {auc:.3f}"
    assert (scored["s_infra"] >= 0.95).mean() < 0.15
