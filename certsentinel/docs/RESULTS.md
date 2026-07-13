# CertSentinel — consolidated results (paper results-section scaffold)

This document ties every experiment together into one narrative. It is the
source of truth for the paper's results section. All numbers are reproducible
from the scripts named in each subsection. **The eval pool is mid-accumulation
(696 phishing / 4,239 benign as of 2026-07-11); numbers on it are preliminary
and will be re-run for the definitive set.** The findings, however, are already
stable and mutually reinforcing.

---

## Thesis

Phishing-detector evaluations in the literature are inflated by **dataset
construction**: benign and phishing samples differ in trivial, non-semantic ways
(domain length, character entropy, TLD mix) before any "phishing signal" is
involved. A model — or a single feature — scores high by reading those
confounds. When the confounds are controlled, most of the apparent detection
evaporates, and sophisticated architectures collapse to the level of a length
ruler. The contribution is a **methodology** for honest evaluation
(aliveness-matched collection + confound-controlled corpora + confound-aware
metrics), not a state-of-the-art detector.

---

## 1. Confounds carry most of the naive signal  (`ml/ablate_confounds.py`)

On a graduated corpus series (same sources/seed/extractor; only the
benign/phishing pairing changes): naive random pairing → TLD-matched →
TLD+length-matched.

| | naive | tld | tld_len |
|---|---|---|---|
| **Trained Model A (test AUC)** | 0.851 | 0.695 | **0.616** |
| registrable_length alone | 0.831 | 0.705 | 0.504 |
| char_entropy alone | 0.809 | 0.670 | 0.510 |
| I(label; TLD) (bits) | 0.408 | 0 | 0 |

- **A length ruler ≈ the full model** under naive sampling (0.831 vs 0.851).
- **67%** of the naive above-chance signal is dataset construction.
- Partial control can *manufacture* signal: `edit_distance` rises 0.51→0.58 under
  TLD-only matching, then collapses under full matching — matching must be
  complete, not token.

## 2. Architecture is nearly irrelevant once data is honest  (`ml/eval_baseline.py`)

URLNet-style char-CNN vs our CharTransformer, identical protocol, scored on the
aliveness-matched eval set:

| Model | Own test | Eval mixed | Eval OpenPhish |
|---|---|---|---|
| CNN (naive-trained) | 0.933 | 0.731 | 0.854 |
| CNN (tld-trained) | 0.832 | 0.667 | 0.760 |
| CharTransformer (tld) | ~0.76 | 0.645 | 0.731 |

- The naive-trained CNN **looks best but is exploiting the eval set's residual
  length confound** (eval registrable_length AUC 0.63). Confound-exploitation is
  a *deployment* liability, not just a training artifact.
- Confound-controlled CNN ≈ transformer (CIs overlap). **Our transformer is not
  meaningfully better than a simple CNN once training data is honest.**

## 3. The honest fused number — and its residual confounds  (`ml/measure_fusion.py`)

Three-signal logistic fusion (lexical / p_lex / s_infra), held-out, current pool:

- **Pooled ROC-AUC 0.704** [95% CI 0.672–0.738]; OpenPhish-only **0.807**.
- Single signals: lexical 0.695, p_lex 0.628, s_infra 0.565.
- **TLD-confound ablation:** within-TLD macro AUC **0.566** vs pooled 0.704. With
  TLD held constant, the fusion separates no better than its *weakest* single
  signal (s_infra 0.565). **A large part of the headline is the eval set's TLD
  imbalance** (I(label;TLD) ≈ 0.2 bits on daily batches), most likely via Model
  A's `tld_risk_score` / `tld_category`. The fused AUC must be reported paired
  with this number, never naked.
- Freshness `domain_age_hours` AUC ~0.8 on the set, but **no model consumes it**
  (reported so the number can't be dismissed as an age proxy).

## 4. Supervised infra head — measurable headroom, with a caveat  (`ml/measure_fusion.py`)

Adding a leakage-safe (out-of-fold) supervised head on the 7 per-domain
cert/graph features as a 4th signal:

- 3-signal → 4-signal ROC **0.704 → 0.771**, paired Δ **+0.067** [CI 0.048–0.087],
  significant. OpenPhish-only reaches ~0.81.
- The supervised head **subsumes** the unsupervised s_infra (its fused weight
  collapses to ~0). 
- **Caveat:** this head is in-distribution by construction, so the 4-signal
  number is *achievable headroom if target-distribution infra labels exist*
  (e.g. accumulated analyst feedback), **not** a deployment-faithful headline.
  Production headline stays the 3-signal number.

## 5. Failure modes are the confound  (`ml/failure_analysis.py`) — capstone

At the max-F1 threshold (recall 0.53, FPR 0.21), **both error directions are
length-driven via the lexical signal**:

- **False negatives** (missed phishing): weakest signal is lexical (TP 0.79 → FN
  0.38). Missed phishing is **short (12.7 chars)** vs caught (25.0).
- **False positives** (flagged benign): strongest driver is lexical. Flagged
  benign is **long (18.1 chars)** vs correct benign (12.0). Examples:
  `frigidaireapplianceparts.com`, `1914-1918-online.net`.
- **The system did not learn "phishing"; it learned "long/complex string,"** and
  both failure modes are that confound biting — closing the loop with §1–§3.

## 6. Adversarial: homoglyph `[UNI]` — validated but weak  (`ml/homoglyph_test.py`)

Paired attack on benign domains, with a random-ASCII control:

- Full-homoglyph score shift **+0.073**; random-ASCII control **+0.033** →
  [UNI]-specific increment ~**+0.040** (direction + specificity confirmed).
- **Single-char homoglyph +0.010** — a stealthy one-character swap is largely
  undetected. The [UNI] mechanism works but is weak; minimal-substitution evasion
  is a stated limitation.

## 7. Live deployment — an honest null  (`ml/deployment_analysis.py`, `ml/label_alerts.py`)

104 unique CT-stream alerts at threshold 0.5:

- **No automated ground truth:** VirusTotal 1/104, five independent phishing
  feeds 0/104 (matching verified correct — feeds contain same-format domains).
- **Base-rate ceiling:** alert rate 2.0% at ~0.1% CT phishing prevalence caps
  precision near **~5%** even at perfect recall.
- **The fusion score cannot separate infrastructure types** — mean alert score
  ~0.52–0.53 for device-access services, PaaS, and custom domains alike. Fixed
  thresholds do not transfer from a 17%-positive eval set to a ~0.1% live base
  rate.
- Reported as a false-positive / base-rate analysis; no fabricated precision.

## 8. Not pursued, with reason

- **Side-feature transformer head (#7)** — footnote only
  (`docs/side_features_footnote.md`): the 9 side features collapse to chance on
  length-matched data (max AUC 0.557; entropy corr r=+0.72 with length), so
  wiring them would re-import the length confound.

---

## Honesty ledger (what we report that most papers omit)

- Bootstrap 95% CIs + paired-delta significance on every headline number.
- The within-TLD ablation showing our *own* fused number is TLD-inflated.
- Freshness AUC reported despite no model consuming it.
- Architecture parity between our model and a simple CNN.
- A live-deployment null result (feeds 0/104) rather than a cherry-picked demo.
- The supervised-infra-head number labelled headroom, not headline.

## Open / remaining

- **Definitive n:** finish multi-day accumulation (~1000 phishing target), re-run
  `measure_fusion.py` (all ablations run automatically).
- **Ethics/provenance:** `docs/ethics_and_provenance.md` (confirm IRB determination
  with institution; re-verify source ToS at submission).
- **Writing:** related-work survey (~40–60 papers) and the paper itself.
- **Venue:** methodology + honest-null framing suits a security venue / workshop;
  the contribution is explicitly not a SOTA detector.
