# Stage 4B: How Model A and Model B Work

Stage 4B turns a domain into a single `infra_score` in [0, 1]. It is built from
two models with different jobs, combined at the end. This doc explains how
XGBoost (Model A) works, how the unsupervised anomaly scorer (Model B) works,
and how they're combined.

```
domain string  ──────────────► Model A (XGBoost, supervised)  ──► p_lex
cert/graph features ─────────► Model B (IsolationForest, unsupervised) ──► s_infra

infra_score = 0.7 * p_lex + 0.3 * s_infra
```

---

## 1. Why two models instead of one

A single model trained on the labelled corpus (`url/phishing.csv` +
`url/benign.csv`, ~2001 domains from PhishTank + Tranco) would have to use
every column in the file. But when we inspected that corpus, 13 of its
columns — every certificate field and every graph field — turned out to be
**frozen at constant default values** (no certificate was ever parsed for
these domains, no graph pass was ever run). A tree model can't learn
anything from a column that never varies, and worse: at live inference time
those same columns are *not* constant — real certs and real graph
structure exist. Training on dead columns and scoring on live ones is a
train/inference mismatch that would quietly break the model.

Five more columns (`asn`, `current_ip_count`, `domain_age_hours`,
`registrar_risk_score`, `registrant_country_risk`) looked usable at first but
turned out to **leak the label through domain aliveness**: PhishTank domains
are mostly dead by the time they're collected, so their DNS/WHOIS enrichment
fails and comes back empty. Live phishing domains, caught fresh via
Certificate Transparency, resolve just fine. A model trained on "doesn't
resolve" as a phishing signal would be right on this dataset and wrong in
production.

So the columns split cleanly into two groups by how they can honestly be
learned:

| Group | Columns | Can a supervised model learn it here? |
|---|---|---|
| **Threat-intel / lexical** | brand lists, TLD risk, typosquat patterns, edit distance | Yes — pure functions of the domain string, identical in training and live data |
| **Certificate + graph** | cert issuer, validity, wildcard, cert reuse, shared IPs, ASN clustering | No — constant in the labelled data, real everywhere else |

That split *is* Model A and Model B.

---

## 2. Model A — the supervised XGBoost classifier

### 2.1 What XGBoost is doing, conceptually

XGBoost ("eXtreme Gradient Boosting") builds a **sequence of small decision
trees**, where each new tree is trained to correct the mistakes of all the
trees built before it.

1. Start with a trivial prediction (roughly: "the base phishing rate").
2. Look at how wrong that prediction is for every training row (the
   *residual*/*gradient* of the loss function).
3. Grow one shallow decision tree (here, max depth 6) whose job is to predict
   *that error*, not the label directly.
4. Add a small, shrunk fraction of that tree's prediction to the running
   total (`learning_rate = 0.05` — take small, careful steps).
5. Repeat: look at the *new* residual errors, grow another tree, add it in
   again.
6. Stop when adding more trees stops improving held-out performance
   (`early_stopping_rounds = 20`) — in our run this happened at iteration 7.

Each individual tree only asks a handful of yes/no questions like
*"is `tld_risk_score` above 0.7?"* → *"is `edit_distance` below 3?"* → predict.
No single tree is powerful, but 7 trees stacked together, each specializing
in a different slice of mistakes, produce a strong combined score. The final
output is squashed through a logistic function so it reads as a probability
`p_lex` = P(this domain is phishing).

Two settings matter for our specific problem:

- **`scale_pos_weight`** — computed as `negatives / positives` on the
  training split (≈1.03 here, since the corpus is nearly balanced 986
  phishing / 1015 benign). This tells the loss function how much more to
  penalize missed phishing vs. missed benign; irrelevant here because the
  classes are balanced, but it would matter a lot on a realistic
  99%-benign live stream.
- **`tree_method="hist"`** — trees are grown using pre-binned histograms of
  each feature instead of scanning every possible split point. Purely a
  speed optimization; doesn't change what's learned.

### 2.2 What Model A is allowed to see

Model A only receives the **10 threat-intelligence features** — every one
requires an external list or table the model couldn't invent from raw
characters alone. This is deliberate: the project also has a
character-level transformer that reads the domain string directly, so
pattern statistics (entropy, length, digit ratio, vowel ratio...) are routed
to *that* model instead. Feeding the same pattern statistics to both models
would make their outputs correlated and waste the benefit of combining two
models later.

| # | Feature | What it measures | Where the "knowledge" comes from |
|---|---|---|---|
| 1 | `tld_risk_score` | Abuse rate of the TLD | Curated TLD table (APWG/Spamhaus-derived) |
| 2 | `tld_category` | TLD bucketed 0–5 (ccTLD → legacy → new-gTLD-low → new-gTLD-high → free → other) | Same table, coarser view |
| 3 | `brand_keyword_present` | Brand name appears anywhere in the domain | ~40-brand list (paypal, amazon, microsoft, ...) |
| 4 | `brand_in_subdomain` | Brand name appears specifically in a *subdomain* label, not the real registrable name | Same brand list + label-position logic |
| 5 | `edit_distance` | Levenshtein distance from the SLD to the nearest brand | Same brand list |
| 6 | `brand_edit_min_normalized` | `edit_distance` divided by the brand's length | Distinguishes "1 typo on a long brand" from "1 typo that's just a short unrelated word" |
| 7 | `char_substitution_count` | Count of leetspeak swaps (`0`,`1`,`3`,`4`,`5`,`7`,`@`,`$`) | Curated substitution character set |
| 8 | `homograph_confusable_count` | Count of ASCII shape-confusable bigrams (`rn`→m, `vv`→w, `cl`→d, ...) | Curated confusable list |
| 9 | `suspicious_keyword_count` | Count of phishing lure words (`secure`, `verify`, `login`, `wallet`, ...) | Curated keyword list |
| 10 | `registrable_domain_in_wordlist` | Is the SLD (or a hyphenated token of it) a real English word? | 370k-word English wordlist |

All 10 are computed by one function,
`features.feature_builder.build_model_a_features(domain)`, used by both the
training-set builder and live inference — so there's no way for training
and inference to compute a feature differently by accident.

### 2.3 What it actually learned

Held out 20% of the 2001 labelled domains, trained on the rest:

| Metric | Value |
|---|---|
| AUC | 0.863 |
| F1 | 0.761 |
| Precision | 0.846 |
| Recall | 0.692 |
| False positive rate | 0.123 |

Feature importance (XGBoost "gain" — how much a feature reduced error when
it was used to split):

```
tld_risk_score                   33.9   ███████████████████████████
tld_category                     28.2   ███████████████████████
char_substitution_count           8.2   ███████
edit_distance                     6.3   █████
suspicious_keyword_count          5.6   █████
brand_edit_min_normalized         3.9   ███
registrable_domain_in_wordlist     3.4   ███
homograph_confusable_count        2.3   ██
brand_keyword_present              2.3   ██
brand_in_subdomain                 0.0   (never used as a split)
```

Two features (TLD risk + category) dominate — about 62% of total gain. This
is partly genuine (phishing really does cluster on cheap/abusable TLDs like
`.tk`, `.xyz`, `.top`), and partly a quirk of this specific dataset (Tranco
benign domains are almost all `.com`; PhishTank phishing domains span many
TLDs). Expect this balance to shift once the model is retrained on real
live-collected phishing traffic instead of the PhishTank snapshot.

`brand_in_subdomain` never got used — only ~15 rows in the whole corpus have
it set to true, too rare for a tree with only 7 boosting rounds to bother
with. It stays in the feature set because it's a real phishing pattern
(`paypal.evil-login.com`); it just needs more positive examples to earn a
split.

**Important framing:** Model A's metrics above are for the *component
alone*. The project's target metrics (F1 > 0.88, AUC > 0.96) are for the
whole fused system (Model A + Model B + the character transformer at Stage
7), not for Model A by itself — Model A was deliberately stripped of the
easiest, most separable signal (pattern statistics) so it wouldn't
duplicate the transformer's job.

---

## 3. Model B — the unsupervised cert/graph anomaly scorer

The 9 features Model A never sees:

- **Certificate metadata (4):** `issuer_is_letsencrypt`, `validity_days`,
  `wildcard_present`, `hours_since_issuance`
- **Graph-derived (5):** `ns_degree`, `shared_ip_count`,
  `cert_reuse_partner_count`, `graph_component_size`, `asn_domain_count`

> `issuer_diversity_score` was removed from Model B in the Jul 2026 audit. It
> is a run-global tracker statistic (`get_issuer_diversity_score()` takes no
> domain argument), so it is constant across every row of a collection run:
> zero per-domain information, but it shifted whole batches' anomaly scores by
> run composition and appeared as the top "reason" for nearly every domain.
> It remains in the on-disk FeatureVector for analyst use only. The same audit
> added batch self-calibration to `ModelB.score` because the remaining graph
> counts scale with run size (see `ml/model_b_anomaly.py` docstring).

Model B takes **raw features only — no hand-built composites**. The on-disk
schema also carries `free_cert_risk_combo` (Let's Encrypt AND wildcard AND
risky TLD), but it is deliberately excluded from Model B: pre-compositing an
interaction defeats the Isolation Forest's entire advantage (discovering
multivariate interactions itself) and injects a near-constant boolean into the
per-feature explanation layer where its "percentile" would be meaningless. Its
two certificate ingredients stay in Model B as raw features so the forest can
rediscover the interaction; its third ingredient (`tld_risk_score`) stays in
Model A only, preserving the two models' independence.

`san_count` (SAN-list size, a cert-packing signal) is computed by the parser
and now stored in the on-disk vector again — it had been silently dropped at
the FeatureVector boundary — but it can only join Model B after the live
dataset is re-collected with the column present.

These can't be learned from labels because the labelled corpus never
recorded real values for them. But on the live Certificate Transparency
stream, they're fully populated and meaningful — a domain that shares its
certificate, IP, nameservers, and ASN with dozens of other freshly-minted
domains is a strong campaign signal, whether or not we have a label for it.

So instead of classification, Model B does **anomaly detection**: it asks
"how unusual is this domain's cert/graph fingerprint compared to everything
else we've seen on the live stream?" with no notion of phishing/benign at
all.

### 3.1 Log-transform first: heavy tails break naive statistics

The five graph features (`ns_degree`, `shared_ip_count`,
`cert_reuse_partner_count`, `graph_component_size`, `asn_domain_count`)
follow power-law-ish distributions — most domains sit at 0–2, a few sit in
the hundreds. On a distribution like that, a raw "+11σ" is not a calibrated
statement: sigma assumes the tail thins out the way a bell curve does, and a
power-law tail doesn't. So all five are `log1p`-transformed **before any
statistic is computed** — before the Isolation Forest sees them, and before
any z-score or percentile. On the log scale, the spread statistics become
defensible.

### 3.2 Isolation Forest (the primary method)

An Isolation Forest works by repeatedly picking a random feature and a
random split value, and seeing how many random splits it takes to isolate
one data point all by itself.

- Normal, "typical" points sit in dense clusters — it takes many random
  splits to separate them from their neighbors.
- Outliers sit off on their own — a handful of random splits isolates them
  almost immediately.

The model builds 300 of these random trees; a point's *average path length*
across all 300 trees is its anomaly score. Short average path → anomalous
→ high score. This score is converted into `s_infra ∈ [0, 1]` by ranking it
against the training distribution (an empirical percentile: "this domain is
more anomalous than 92% of the live baseline").

### 3.3 Percentile explanations, robust z-score fallback

For the analyst-facing explanation, each feature's value is reported as its
**empirical percentile against the live baseline** — e.g.
*"ns_degree at p99.7, graph_component_size at p99.5"*. A percentile is
calibrated no matter what shape the feature's distribution has, which sigma
is not; only features in the outer tails (beyond p95 / below p5) make it
into the explanation. This gives Model B a plain-English equivalent of
Model A's SHAP values, so both halves of the system justify their scores to
an analyst in the same way.

Internally, each feature also gets a robust z-score on the log scale:

```
z = (value - median) / (1.4826 * median_absolute_deviation)
```

(median and MAD instead of mean/std, so a handful of extreme domains can't
drag the baseline around). This is the **fallback path**: if the Isolation
Forest hasn't been fit yet or is mid-refit, Model B still produces `s_infra`
from the z-aggregate, squashed into [0,1]. Model B never goes silent.

### 3.4 What it found on the live data

Fit on 895 live-collected domains (`data/raw/ct_live_features.csv`), the
top anomalies were domains bundled into large shared-infrastructure
clusters — e.g. a domain whose nameserver reuse (`ns_degree`) and connected
component size sat above the 99.5th percentile of the live baseline,
sharing nameservers and ASN with many other domains. That's exactly the
"many freshly-registered domains behind one hosting footprint" pattern a
campaign-detection layer should surface, independent of any phishing label.

---

## 4. Combining the two into `infra_score`

```
infra_score = 0.7 * p_lex + 0.3 * s_infra
```

`p_lex` (Model A's phishing probability) gets the larger weight because it's
a calibrated, label-grounded probability; `s_infra` (Model B's anomaly
percentile) contributes a smaller but independent correction from
infrastructure signal the labelled data could never teach.

On the live data:

```
corr(p_lex, s_infra) = -0.117
```

Close to zero **confirms independence — the precondition for fusion to add
value**. If the two scores were highly correlated, Model B would just be a
noisy copy of Model A and wouldn't be worth computing separately. Because
they're decorrelated, a domain can score high on `infra_score` for two
genuinely different reasons — worth checking in the `model_a_reasons` /
`model_b_reasons` explanation fields output by `ml/predict_live.py` before
acting on any single high score.

Be precise about what this number does and doesn't establish: it shows the
inputs are independent, **not that the fusion is accurate**. Validating
fusion accuracy would require labels (or confirmed outcomes) on domains
scored by the cert/graph side, which we don't have — the labelled corpus is
exactly the data that carries no real cert/graph signal. Until live-collected
phishing with known outcomes exists, the 0.7/0.3 weighting is a reasoned
default, not a fitted or validated parameter.

---

## 5. Named limitations

**L1 — TLD shortcut (the big one).** `tld_risk_score` + `tld_category`
carry ~62% of Model A's total gain. Part of that is real phishing behavior
(cheap/free TLDs genuinely attract abuse), but part is corpus composition:
the benign class (Tranco) is overwhelmingly `.com`/legacy-gTLD while the
phishing class (PhishTank) spans many TLDs, so the model can shortcut
"unusual TLD ⇒ phishing" without learning much else. **Fix for the next
corpus build: match the TLD distribution across classes** — sample benign
domains stratified by TLD (or pair each phishing domain with a benign one
from the same TLD) so that TLD stops being a class giveaway and the model
is forced to earn its accuracy from the brand/typosquat features.

**L2 — Fusion weights are unvalidated.** See §4: `0.7/0.3` is a reasoned
default. There is no labelled data on which the cert/graph side's
contribution to accuracy can be measured yet.

**L3 — `homograph_confusable_count` fires on legitimate words.** Substring
counting means the `rn` in "mode**rn**" counts the same as the `rn` in
"**rn**icrosoft". It is correctly a weak, low-gain signal; don't promote it
without pairing it with brand proximity.

**L4 — `brand_in_subdomain` has never been used by the model.** Only ~15
positive rows exist in the current corpus — too rare to earn a split. It
stays in the contract because it's a real, documented phishing pattern
(`paypal.evil-login.com`); it needs live-collected positives to activate.

**L5 — `san_count` is stored but not yet scored.** Restored to the on-disk
vector after being silently dropped; joins Model B only after a live
re-collection includes the column.

---

## 6. Where the code lives

| File | Role |
|---|---|
| `ml/feature_contract.py` | Single source of truth: 10 Model A features, 10 Model B features (+ which get log1p), 9 transformer side features, ASN reputation table |
| `features/feature_builder.py` | The 38-field on-disk `FeatureVector`, plus the two shared builders: `build_model_a_features()` and `build_transformer_side_features()` — computed identically for training and live inference |
| `ml/build_model_a_dataset.py` | Builds the training matrix from `url/phishing.csv` + `url/benign.csv` |
| `ml/train_model_a.py` | Trains and saves the XGBoost model, metrics, and SHAP importances |
| `ml/model_b_anomaly.py` | Fits/loads the Isolation Forest (on log-transformed features) + robust z-score baseline, scores `s_infra`, explains via percentiles |
| `ml/predict_live.py` | Loads both models, computes `p_lex` + `s_infra` on live data, combines into `infra_score`, attaches explanations |
| `models/dataset.py` | Char-transformer data path; `use_side_features=True` adds the 9-dim pattern-statistic tensor per domain (head-side LayerNorm + [CLS] concat still to come) |

Run order for a fresh training pass:

```bash
python ml/build_model_a_dataset.py   # -> data/processed/model_a_dataset.csv
python ml/train_model_a.py           # -> data/models/model_a.*
python ml/model_b_anomaly.py         # -> data/models/model_b_*
python ml/predict_live.py            # -> data/processed/infra_scores.csv
```
