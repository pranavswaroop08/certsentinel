"""
feature_contract.py — single source of truth for the Stage 4B two-model split.

Everything downstream (dataset builder, trainer, live predictor, Model B
anomaly scorer) imports its column lists and transforms from here so that
training and inference can never drift apart.

Design decisions encoded here (do not change one side without the other):

  * MODEL_A_FEATURES are the 10 "threat-intelligence" features: the ONLY
    inputs to the supervised Stage 4B classifier. Two constraints drove the
    selection, and both must hold:

      1. Honesty — every feature is learnable from the labelled corpus and
         reproduces identically at live inference. This rules out ALL
         enrichment features: in the labelled corpus they are dead (constant
         / ~99% missing) or leak domain-aliveness (`current_ip_count` teaches
         "doesn't resolve => phishing", false for freshly-caught live certs).

      2. Non-redundancy with the char-transformer — Model A carries no pattern
         statistic (entropy, digit_ratio, length, hyphen_count, vowel_ratio,
         subdomain_depth, max_consonant_run, subdomain_entropy, ...). Those are
         learnable from raw characters and are routed to the transformer as
         side features instead. Model A only holds signal that requires an
         EXTERNAL list/table (brand list, TLD abuse stats, confusable set,
         English wordlist) which the transformer cannot derive from characters.

    Every Model A feature is a pure function of the domain string, computed by
    features.feature_builder.build_model_a_features (shared by training and
    inference).

  * MODEL_B_FEATURES are the 9 certificate/graph features. In the labelled
    corpus they are constant defaults (no cert parsed, no graph pass), so a
    supervised model cannot learn from them; on the LIVE stream they carry
    real, varied signal and are scored by an unsupervised anomaly model
    instead (see ml/model_b_anomaly.py). Every Model B feature must be a
    PER-DOMAIN property: a run-global statistic (identical for every row of a
    collection) carries zero discriminative information and shifts the whole
    batch's anomaly score by the accident of run size — that is how
    issuer_diversity_score was removed (2026-07-07 Model B audit).

  * The 5 enrichment features and the pattern statistics are computed and
    stored in the on-disk FeatureVector for downstream campaign clustering /
    the transformer, but are NOT inputs to Model A.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Model A — supervised (threat-intelligence features)
# ---------------------------------------------------------------------------
# Order is the model's input contract; keep it stable.

MODEL_A_FEATURES: list[str] = [
    "tld_risk_score",                 # external TLD abuse statistics
    "tld_category",                   # TLD bucketed by class (cc/legacy/new/free)
    "brand_keyword_present",          # brand-list lookup
    "brand_in_subdomain",             # brand list + positional context
    "edit_distance",                  # Levenshtein to nearest brand
    "brand_edit_min_normalized",      # edit_distance / len(nearest_brand)
    "char_substitution_count",        # curated leetspeak substitutions
    "homograph_confusable_count",     # curated ASCII shape confusables
    "suspicious_keyword_count",       # phishing lure keywords
    "registrable_domain_in_wordlist", # SLD vs English wordlist
]

# ---------------------------------------------------------------------------
# Model B — unsupervised (certificate metadata + graph)
# ---------------------------------------------------------------------------

MODEL_B_FEATURES: list[str] = [
    # certificate metadata (raw only — NO hand-built composites)
    "issuer_is_letsencrypt",
    "validity_days",
    "wildcard_present",
    "hours_since_issuance",
    # graph-derived (per-domain; see run-scale caveat in model_b_anomaly.py)
    "ns_degree",
    "shared_ip_count",
    "cert_reuse_partner_count",
    "graph_component_size",
    "asn_domain_count",
]

# issuer_diversity_score is deliberately NOT a Model B input: it is a run-GLOBAL
# tracker statistic (RuntimeTracker.get_issuer_diversity_score takes no domain),
# so within one collection it is a constant — zero per-domain information — while
# ACROSS collections it moves the entire batch's anomaly score by run
# composition. In the Jul 2026 audit it appeared at p97+ as the top "reason" for
# nearly every domain in infra_scores.csv. It remains in the on-disk
# FeatureVector for analysts; it must not re-enter this list.

# Rationale for excluding `free_cert_risk_combo`: it is the hand-built boolean
# (is_letsencrypt AND wildcard AND tld_risk>=0.7). Feeding a pre-composited
# feature to an Isolation Forest defeats the point of the model — the forest's
# job is to *discover* multivariate interactions itself; a baked-in composite
# adds a near-constant boolean that also produces a meaningless value in the
# per-feature explanation layer. Its two certificate ingredients
# (issuer_is_letsencrypt, wildcard_present) remain as raw features so the forest
# can rediscover the interaction; its third ingredient (tld_risk_score) stays in
# Model A only, so Model A and Model B remain independent.

# Heavy-tailed / power-law features: log1p-transform before any distance,
# z-score or percentile computation so a fat right tail doesn't make the
# statistics uninterpretable (a raw "+11 sigma" on a power-law is meaningless).
MODEL_B_LOG_FEATURES: set[str] = {
    "ns_degree",
    "shared_ip_count",
    "cert_reuse_partner_count",
    "graph_component_size",
    "asn_domain_count",
}

# ---------------------------------------------------------------------------
# Char-transformer side features (pattern statistics)
# ---------------------------------------------------------------------------
# Routed to the character-level transformer, concatenated to its [CLS]
# embedding — NOT to Model A. These are learnable-from-characters statistics;
# giving them to Model A would duplicate the transformer's signal and
# correlate the two models' outputs, which is what Stage 7 fusion must avoid.
# Computed by features.feature_builder.build_transformer_side_features.

TRANSFORMER_SIDE_FEATURES: list[str] = [
    "entropy",
    "digit_ratio",
    "domain_length",
    "hyphen_count",
    "vowel_ratio",
    "subdomain_depth",
    "digit_letter_transitions",
    "max_consonant_run",
    "subdomain_entropy",
]

# ---------------------------------------------------------------------------
# ASN reputation table
# ---------------------------------------------------------------------------
# Raw ASN integers are meaningless to a tree; map them to a [0,1] risk score.
# Curated by hosting category — NOT target-encoded against the label (that
# would leak). Unknown / unmapped / sentinel ASNs return NaN so the model
# routes them as missing rather than assuming "average risk".

# Low risk: major cloud, CDN and reputable transit.
_ASN_LOW: dict[int, float] = {
    15169: 0.10,  # Google
    16509: 0.15,  # Amazon AWS
    8075:  0.15,  # Microsoft
    32934: 0.15,  # Facebook
    714:   0.10,  # Apple
    20940: 0.15,  # Akamai
    54113: 0.20,  # Fastly
    2906:  0.15,  # Netflix
    13335: 0.30,  # Cloudflare — heavily used by both legit and phishing fronts
    16625: 0.20,  # Akamai
}

# Elevated risk: budget VPS / registrars frequently seen fronting phishing.
_ASN_MEDIUM: dict[int, float] = {
    16276: 0.55,  # OVH
    24940: 0.50,  # Hetzner
    14061: 0.55,  # DigitalOcean
    20473: 0.60,  # Vultr / Choopa
    63949: 0.55,  # Linode
    47583: 0.65,  # Hostinger
    197695: 0.65, # Reg.ru / Domenshop
}

# High risk: networks with persistent bulletproof / abuse reputation.
_ASN_HIGH: dict[int, float] = {
    204601: 0.90,  # commonly abused hosting
    50673:  0.85,  # Serverius
    9009:   0.85,  # M247 (mixed, leans abused)
    202425: 0.90,  # IP Volume (bulletproof lineage)
    174:    0.60,  # Cogent (large transit, mixed)
}

_ASN_REP: dict[int, float] = {**_ASN_LOW, **_ASN_MEDIUM, **_ASN_HIGH}


def asn_rep_score(asn) -> float:
    """Map a raw ASN to a curated [0,1] reputation score.

    Returns NaN for unknown / unmapped / sentinel (-1, None, NaN) ASNs so the
    downstream model treats them as missing rather than fabricating a value.
    """
    if asn is None:
        return np.nan
    try:
        asn_i = int(float(asn))
    except (TypeError, ValueError):
        return np.nan
    if asn_i <= 0:  # -1 sentinel used by the labelled CSVs for "unknown"
        return np.nan
    return _ASN_REP.get(asn_i, np.nan)


# ---------------------------------------------------------------------------
# Sentinel → NaN normalisation
# ---------------------------------------------------------------------------
# Applied identically at train and inference time.
#
# domain_age_hours: -1.0 encodes "RDAP unknown" — a real 0-hour-old domain is
#   the strongest phishing signal, so -1 must NOT be read as "very fresh".
# registrar_risk_score: 0.3 is the builder's unknown default and no real
#   registrar maps to exactly 0.3, so it is unambiguously "missing".
# registrant_country_risk: 0.3 is left AS-IS on purpose — India also maps to
#   0.3, so the value is genuinely ambiguous and we don't null it.

_AGE_UNKNOWN = -1.0
_REGISTRAR_DEFAULT = 0.3


def apply_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with Model A sentinel encodings replaced by NaN."""
    out = df.copy()
    if "domain_age_hours" in out.columns:
        out.loc[out["domain_age_hours"] == _AGE_UNKNOWN, "domain_age_hours"] = np.nan
    if "registrar_risk_score" in out.columns:
        out.loc[out["registrar_risk_score"] == _REGISTRAR_DEFAULT, "registrar_risk_score"] = np.nan
    return out


# ---------------------------------------------------------------------------
# Enrichment head (deployment stack)
# ---------------------------------------------------------------------------
# Input contract for the supervised enrichment head measured/shipped by
# ml/measure_deployment_stack.py and consumed at inference by
# ml/predict_live.py. Shared here so measurement and deployment can never
# drift. All five inputs are present in every live collector feature row.

ENRICH_HEAD_FEATURES: list[str] = [
    "domain_age_hours",
    "age_known",              # 1.0 when RDAP age resolved; live coverage is ~26%
    "registrar_risk_score",   # vs 73% on the eval set, so the head must be able
    "registrant_country_risk",  # to discount imputed-age rows (2026-07-15 audit:
    "current_ip_count",       # missing age imputed to the eval median made
    "asn_rep",                # amazon.com score as a median-age domain)
]
_ENRICH_LOG = {"domain_age_hours", "current_ip_count"}  # heavy-tailed


def enrich_head_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build the enrichment head's numeric matrix: sentinels -> NaN
    (apply_sentinels), raw ASN -> curated reputation score, log1p on the
    heavy-tailed columns. Missing source columns become all-NaN columns so the
    caller's median imputation handles them uniformly."""
    src = apply_sentinels(df)
    out = pd.DataFrame(index=df.index)
    out["domain_age_hours"] = pd.to_numeric(
        src.get("domain_age_hours", pd.Series(index=df.index, dtype=float)), errors="coerce")
    # indicator BEFORE imputation: age resolved (post-sentinel non-NaN) -> 1.0
    out["age_known"] = out["domain_age_hours"].notna().astype(float)
    out["registrar_risk_score"] = pd.to_numeric(
        src.get("registrar_risk_score", pd.Series(index=df.index, dtype=float)), errors="coerce")
    out["registrant_country_risk"] = pd.to_numeric(
        src.get("registrant_country_risk", pd.Series(index=df.index, dtype=float)), errors="coerce")
    out["current_ip_count"] = pd.to_numeric(
        src.get("current_ip_count", pd.Series(index=df.index, dtype=float)), errors="coerce")
    out["asn_rep"] = df.get("asn", pd.Series(index=df.index, dtype=float)).map(asn_rep_score)
    for c in _ENRICH_LOG:
        out[c] = np.log1p(out[c].clip(lower=0))
    return out[ENRICH_HEAD_FEATURES]
