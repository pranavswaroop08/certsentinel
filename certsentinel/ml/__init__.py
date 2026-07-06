"""
ml — CertSentinel Stage 4B supervised + unsupervised scoring.

Two-model design (see feature_contract for the rationale):

  * Model A ("lexical + enrichment"): supervised XGBoost trained on the
    PhishTank+Tranco labelled corpus. Uses only features that populate
    identically in the labelled set and the live CT stream. Outputs p_lex.

  * Model B ("cert + graph anomaly"): unsupervised anomaly score over the
    13 certificate/graph features that the labelled corpus cannot teach
    (they are constant defaults there). Fit on the live distribution.
    Outputs s_infra.

  * Stage 4B emits a single infra_score = alpha*p_lex + (1-alpha)*s_infra.
"""
