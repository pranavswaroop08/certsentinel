# Model A — The XGBoost Classifier (Complete Reference)

> ⚠️ **PARTIALLY SUPERSEDED (mechanism valid, numbers stale).** The XGBoost
> *mechanism*, configuration, and feature descriptions below still hold. The
> **performance numbers and corpus description do not** — they describe the
> deprecated v1 model (`model_a.json`, 2,001 URL-derived domains, AUC 0.863,
> TLD ≈ 62% of gain), which was later shown to be inflated by a source-format
> confound. The canonical model is now **`model_a_v2_tld.json`** trained on
> normalized registrable domains: **AUC 0.696** (0.616 with length also matched),
> TLD ≈ 8% of gain. Inference now normalizes each host to its registrable
> first. For the honest numbers, the confound and its removal, and the
> registrable-scope consequence, read
> [`confound_control_study.md`](confound_control_study.md) first. Sections 7
> (results) and 10 (inference) below are the stale parts.

This document explains the XGBoost model in CertSentinel Stage 4B end to end:
what it is, how gradient boosting actually works, the exact configuration, the
10 features it reads, how it's trained, what it learned, how it makes a single
prediction, and how it's used at inference. The **v1** numbers here come from
`data/models/model_a.json` (seed 42); see the banner above for the canonical v2
figures.

> Model A is one half of the Stage 4B two-model split. It outputs `p_lex`
> (phishing probability). The other half, Model B, is an unsupervised
> cert/graph anomaly scorer (`s_infra`). They combine as
> `infra_score = 0.7·p_lex + 0.3·s_infra`. For the split rationale and Model B,
> see [`stage4b_model_architecture.md`](stage4b_model_architecture.md). This
> doc is Model A only.

---

## 1. What Model A is and what it's for

Model A is a **supervised binary classifier**: given a domain, it outputs a
probability in [0, 1] that the domain is phishing. It is trained on the
labelled corpus of ~2001 domains (986 PhishTank phishing + 1015 Tranco
benign).

It only reads **10 "threat-intelligence" features** — each one requires an
external list or table (brand names, TLD abuse stats, a confusable set, an
English wordlist) that a character-level model could not derive from raw
characters alone. This is deliberate: pattern statistics (entropy, length,
digit ratio, …) are handed to the character transformer instead, so Model A
and the transformer read **disjoint inputs** and produce **decorrelated**
signals. On the live data, `corr(p_lex, s_infra) = -0.117` — the models are
independent, which is the precondition for combining them to add value.

**Framing that matters:** Model A's standalone metrics (AUC 0.863) are for a
*component*, not the whole detector. It was deliberately stripped of the
easiest, most-separable signal (pattern statistics), so it is not expected to
hit the system-level targets (F1 > 0.88, AUC > 0.96) on its own — those are
for Stage 7 fusion.

---

## 2. How XGBoost works (the mechanism)

XGBoost = **eXtreme Gradient Boosting**. It builds an **additive ensemble of
shallow decision trees**, where each new tree corrects the errors of all the
trees before it. The final prediction is the sum of every tree's output,
passed through a logistic (sigmoid) function to become a probability.

### 2.1 Gradient boosting, step by step

1. **Start** with a constant prediction — roughly the log-odds of the base
   phishing rate across the training set.
2. **Measure the error.** For every training row, compute the gradient of the
   loss (here, logistic loss) with respect to the current prediction. This is
   how wrong, and in which direction, the current model is for that row.
3. **Fit one shallow tree** (max depth 6) to predict *that error* — not the
   label. The tree asks a handful of yes/no questions on the features
   (*"is `tld_risk_score` ≥ 0.7?"* → *"is `edit_distance` < 3?"*) and puts a
   small correction value in each leaf.
4. **Shrink and add.** Multiply the tree's output by the learning rate (0.05)
   and add it to the running prediction. Small steps prevent any single tree
   from dominating and overfitting.
5. **Repeat.** Recompute the errors with the updated model, fit another tree
   to the *new* errors, add it in. Each tree specialises in a different slice
   of the remaining mistakes.
6. **Stop** when held-out AUC stops improving (early stopping, patience 20).

No single tree is strong. But a stack of them — each cleaning up what the
previous ones missed — is. For Model A this converged very fast: **7 trees**
(see §6).

### 2.2 Why trees (and why this suits our features)

Decision trees split on thresholds, so they:
- handle features on wildly different scales (a 0–1 risk score next to an
  edit distance of 0–15) with no normalisation,
- capture non-linear cutoffs (risk jumps at a specific TLD-risk threshold),
- learn **interactions** for free (a path down a tree is literally
  "feature A above X *and* feature B below Y"),
- route **missing values** natively — each split learns a default direction
  for NaN, so we can feed "unknown" as NaN instead of a fake number.

That last point is why the pipeline converts sentinels to NaN rather than
encoding "unknown" as, say, `-1`.

---

## 3. Exact configuration

From [`ml/train_model_a.py`](../ml/train_model_a.py), using the modern
XGBoost 3.x sklearn API:

```python
XGBClassifier(
    n_estimators        = 500,     # max trees (early stopping cuts this short)
    max_depth           = 6,       # each tree asks up to 6 nested questions
    learning_rate       = 0.05,    # shrink each tree's contribution (small steps)
    subsample           = 0.8,     # each tree sees 80% of rows (row bagging)
    colsample_bytree    = 0.8,     # each tree sees 80% of features (feature bagging)
    scale_pos_weight    = neg/pos, # class-imbalance correction (≈1.03 here)
    eval_metric         = "auc",   # what early stopping watches
    early_stopping_rounds = 20,    # stop if val AUC doesn't improve for 20 rounds
    tree_method         = "hist",  # fast histogram-based split finding
    device              = "cpu",
    random_state        = 42,      # deterministic
)
```

| Setting | Why this value |
|---|---|
| `n_estimators=500` | An upper bound; early stopping decides the real count (7). |
| `max_depth=6` | Deep enough for 6-way interactions, shallow enough to resist overfitting on 1600 rows. |
| `learning_rate=0.05` | Small steps + many trees generalise better than few big steps. |
| `subsample`/`colsample=0.8` | Randomising rows and features per tree decorrelates the ensemble and reduces variance. |
| `scale_pos_weight=neg/pos` | Computed from the actual split (≈1.03 — the corpus is nearly balanced). On a realistic 99%-benign live stream this would matter a lot; here it barely moves anything, but it's computed rather than hardcoded so it stays correct if the corpus changes. |
| `eval_metric="auc"` | Threshold-free ranking quality — the right thing to early-stop on for an imbalance-sensitive detector. |

---

## 4. The 10 features (input contract)

Defined and frozen in order by
[`ml/feature_contract.py`](../ml/feature_contract.py) `MODEL_A_FEATURES`;
computed by `features.feature_builder.build_model_a_features(domain)`, the
**same function used at training and inference** so the two can't drift.

| # | Feature | Type | What it measures | External knowledge it needs |
|---|---|---|---|---|
| 1 | `tld_risk_score` | float 0–1 | Abuse propensity of the TLD | Curated TLD risk table |
| 2 | `tld_category` | int 0–5 | TLD class bucket (0 ccTLD → 1 legacy gTLD → 2 new-gTLD-low → 3 new-gTLD-high → 4 free → 5 other) | Same table, coarser |
| 3 | `brand_keyword_present` | 0/1 | A known brand name appears anywhere in the domain | ~40-brand list |
| 4 | `brand_in_subdomain` | 0/1 | Brand appears in a *subdomain* label, not the registrable name (`paypal.evil.com`) | Brand list + label position |
| 5 | `edit_distance` | float | Levenshtein distance from the SLD to the nearest brand | Brand list |
| 6 | `brand_edit_min_normalized` | float | `edit_distance / len(nearest_brand)` — distinguishes a 1-typo of a long brand from a 1-diff short unrelated string | Brand list |
| 7 | `char_substitution_count` | int | Count of leetspeak chars (`0 1 3 4 5 7 @ $`) standing in for letters | Curated leet set |
| 8 | `homograph_confusable_count` | int | Count of ASCII shape-confusable bigrams (`rn`→m, `vv`→w, `cl`→d, …) | Curated confusable list |
| 9 | `suspicious_keyword_count` | int | Count of phishing-lure words (`secure`, `verify`, `login`, `wallet`, …) | Curated keyword list |
| 10 | `registrable_domain_in_wordlist` | 0/1 | Is the SLD (or a hyphen token of it) a real English word? | 370k-word English wordlist (`data/wordlists/words_alpha.txt`) |

Notes:
- `char_substitution_count` is **leet-only**; multi-character shape
  confusables are a separate feature (`homograph_confusable_count`), so the
  two carry non-overlapping signal.
- `registrable_domain_in_wordlist` behaves *opposite* to naive intuition:
  phishing domains embed dictionary words (`secure`, `login`) while Tranco
  brands are coined non-words (`google`, `ebay`) — so phishing tends to score
  1 here more often. Trees handle direction fine.

---

## 5. The data pipeline that feeds it

```
url/phishing.csv  ─┐
                   ├─►  ml/build_model_a_dataset.py  ─►  data/processed/model_a_dataset.csv  ─►  ml/train_model_a.py
url/benign.csv    ─┘        (recompute 10 features                (domain, label, 10 features)      (train + evaluate)
                            fresh from the domain
                            string; carry only
                            domain + label from CSV)
```

The critical design choice: the dataset builder uses the labelled CSVs **only
for `domain` and `label`** and recomputes all 10 features from scratch via
`build_model_a_features`. It never trusts the feature columns already in those
CSVs (which came from an older builder). This guarantees the training features
are byte-for-byte what live inference will compute.

---

## 6. Training procedure and what happened

- **Split:** 80/20 stratified train/test → 1600 train (788 phishing, 812
  benign), 401 test. `random_state=42`.
- **Imbalance:** `scale_pos_weight = 812/788 = 1.030`.
- **Early stopping:** validation AUC stopped improving after **7 boosting
  rounds** — so the final model is just 7 shallow trees. Fast convergence
  means the signal in these 10 features is real but simple; there isn't much
  deep interaction structure for more trees to exploit.

---

## 7. What it learned — results

### 7.1 Held-out metrics (401 test domains)

| Metric | Value | Meaning |
|---|---|---|
| AUC | **0.863** | Ranking quality — P(random phishing scored above random benign) |
| F1 | 0.761 | Harmonic mean of precision & recall at threshold 0.5 |
| Precision | 0.846 | Of domains flagged phishing, 85% were |
| Recall | 0.692 | Of actual phishing, 69% were caught |
| FPR | 0.123 | 12% of benign domains flagged (high for standalone — fusion tightens this) |
| Confusion | tn=178, fp=25, fn=61, tp=137 | at threshold 0.5 |

### 7.2 Two importance views (they disagree — that's expected)

**Gain** (how much each feature reduced training error when used to split):

```
tld_risk_score                   33.91
tld_category                     28.20
char_substitution_count           8.16
edit_distance                     6.32
suspicious_keyword_count          5.62
brand_edit_min_normalized         3.91
registrable_domain_in_wordlist    3.37
homograph_confusable_count        2.30
brand_keyword_present             2.29
brand_in_subdomain                0.00   (never used as a split)
```

**mean|SHAP|** (average magnitude of each feature's contribution to actual
predictions on the test set):

```
tld_category                     0.1505
tld_risk_score                   0.1397
edit_distance                    0.0598
brand_edit_min_normalized        0.0373
char_substitution_count          0.0282
registrable_domain_in_wordlist   0.0124
homograph_confusable_count       0.0009
suspicious_keyword_count         0.0008
brand_keyword_present            0.0000
brand_in_subdomain               0.0000
```

Why they differ: **gain** measures training-time split usefulness;
**SHAP** measures per-prediction marginal effect on held-out data.
`suspicious_keyword_count` has decent gain (5.6) but tiny SHAP — it splits a
handful of training rows cleanly but rarely moves a *test* prediction because
the pattern is rare. Both agree on the headline: **TLD features dominate**
(~62% of gain), which is limitation L1 (§9).

`brand_in_subdomain` is zero in both — only ~15 positive rows exist in the
corpus, too few for a 7-tree model to split on. It stays in the contract
because it's a real phishing pattern that needs live-collected positives to
activate.

---

## 8. A single prediction, concretely

Take `paypa1-login.tk` → `build_model_a_features` yields (abridged):
`tld_risk_score=1.0`, `tld_category=4` (free), `edit_distance=1`,
`brand_edit_min_normalized=0.17` (1 edit from "paypal", length 6),
`char_substitution_count=1` (the `1`), `suspicious_keyword_count=1` ("login").

Each of the 7 trees routes this vector down its questions to a leaf value; the
7 leaf values are summed to a **raw score (log-odds)**, then squashed:

```
p_lex = 1 / (1 + e^(−raw_score))
```

Here the free TLD + close-brand-typo + leet char push several trees toward
"phishing", giving a high `p_lex`. The explanation layer reports the top-3
signed SHAP contributions so an analyst sees *why* (e.g. `tld_category`,
`tld_risk_score`, `brand_edit_min_normalized` all pushing up).

---

## 9. Named limitations

- **L1 — TLD shortcut (the big one).** `tld_risk_score` + `tld_category`
  carry ~62% of gain. Part is genuine (cheap/free TLDs attract abuse), part
  is corpus composition: Tranco benign is overwhelmingly `.com`/legacy while
  PhishTank phishing spans many TLDs, so the model can shortcut "unusual TLD
  ⇒ phishing." **Fix in the next corpus: match TLD distribution across
  classes** (stratify benign by TLD, or pair each phishing domain with a
  same-TLD benign one) so TLD stops being a class giveaway and the
  brand/typosquat features have to earn the accuracy.
- **L2 — `brand_in_subdomain` inert.** Real pattern, too rare in this corpus
  (~15 rows) to be used. Needs live positives.
- **L3 — `homograph_confusable_count` is noisy.** Substring counting means
  the `rn` in "mode**rn**" counts like the `rn` in "**rn**icrosoft"; correctly
  a low-gain weak signal.
- **L4 — standalone metrics ≠ system metrics.** By design; judge Model A as a
  fusion component, not a standalone detector.

---

## 10. Inference & artifacts

At inference ([`ml/predict_live.py`](../ml/predict_live.py)):
1. Load `data/models/model_a.json` as an `xgboost.Booster`.
2. **Validate the contract** — the saved feature order in
   `model_a_contract.json` must equal `MODEL_A_FEATURES`, else it fails loudly
   (no silent column misalignment).
3. Recompute the 10 features from each domain via `build_model_a_features`
   (never read from a possibly-stale CSV).
4. `booster.predict(DMatrix)` → `p_lex` (binary:logistic returns P(phishing)
   directly).
5. Attach top-3 SHAP reasons per domain.

**Artifacts written by training** (`data/models/`):

| File | Contents |
|---|---|
| `model_a.json` | The trained booster (7 trees) |
| `model_a_contract.json` | Feature order + threshold — the inference validation contract |
| `model_a_metrics.json` | Held-out metrics + confusion + `best_iteration` |
| `model_a_feature_importance.json` | Gain + mean\|SHAP\| per feature |

---

## 11. How to retrain

```bash
python ml/build_model_a_dataset.py   # url/*.csv -> data/processed/model_a_dataset.csv
python ml/train_model_a.py           # -> data/models/model_a.* (deterministic, seed 42)
```

Retraining is required after any change to `build_model_a_features`, the
brand/keyword/TLD/confusable tables, the wordlist, or the labelled corpus.
Because features are recomputed from the domain string, you do **not** need to
regenerate the labelled CSVs unless you're adding new labelled domains.
