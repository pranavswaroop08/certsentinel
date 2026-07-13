# Explanation examples (worked cards)

Per-domain explanations from the three fused signals. Model A gives signed
SHAP contributions (+ pushes toward phishing); Model B gives the percentiles of
the cert/graph features that drove its anomaly score; the CharTransformer gives
the lexical probability. All rows are from the aliveness-matched eval set.

## `pub-364c6b3011ca492cab2354176cfaf3f0.r2.dev`  --  true label: **phishing**

- **Fused final score:** 0.577
- **Lexical (CharTransformer):** 0.979
- **Model A p_lex:** 0.975 -- top SHAP: `char_substitution_count` (+3.91, toward phishing), `edit_distance` (-0.43, toward benign), `tld_risk_score` (+0.35, toward phishing)
- **Model B s_infra:** 0.980 -- drivers: `cert_reuse_partner_count` (pctl 98.7)

## `gh6i7th5g4c38s82a70aeeb2b0e7u4d.vercel.app`  --  true label: **phishing**

- **Fused final score:** 0.568
- **Lexical (CharTransformer):** 0.970
- **Model A p_lex:** 0.976 -- top SHAP: `char_substitution_count` (+3.88, toward phishing), `tld_risk_score` (+0.34, toward phishing), `edit_distance` (-0.31, toward benign)
- **Model B s_infra:** 0.955 -- drivers: `graph_component_size` (pctl 0.9), `cert_reuse_partner_count` (pctl 98.1)

## `bafybeibh6u74fuvyazqu2q7y6pginkxprjurxchgfshwigrs5y77qcbj6i.ipfs.dweb.link`  --  true label: **phishing**

- **Fused final score:** 0.559
- **Lexical (CharTransformer):** 0.971
- **Model A p_lex:** 0.956 -- top SHAP: `char_substitution_count` (+3.30, toward phishing), `tld_risk_score` (+0.33, toward phishing), `edit_distance` (-0.23, toward benign)
- **Model B s_infra:** 0.920 -- drivers: `cert_reuse_partner_count` (pctl 97.1)

## `potia.com`  --  true label: **benign**

- **Fused final score:** 0.054
- **Lexical (CharTransformer):** 0.113
- **Model A p_lex:** 0.286 -- top SHAP: `edit_distance` (-0.48, toward benign), `registrable_domain_in_wordlist` (-0.13, toward benign), `char_substitution_count` (-0.10, toward benign)
- **Model B s_infra:** 0.062 -- drivers: -

## Note on homoglyph attacks

The [UNI]-token homoglyph mechanism is evaluated systematically (with a
random-ASCII control and bootstrap CIs) in `ml/homoglyph_test.py`; a single
worked example is omitted here because the per-domain effect is noisy (for some
domains substituting informative brand characters with [UNI] *lowers* the score),
so only the aggregate paired shift is meaningful.
