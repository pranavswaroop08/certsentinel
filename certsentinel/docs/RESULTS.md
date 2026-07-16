# CertSentinel — consolidated results (paper results-section scaffold)

This document ties every experiment together into one narrative. It is the
source of truth for the paper's results section. All numbers are reproducible
from the scripts named in each subsection. **The eval pool is mid-accumulation
(696 phishing / 4,239 benign as of 2026-07-11); numbers on it are preliminary
and will be re-run for the definitive set.** The findings, however, are already
stable and mutually reinforcing.

**2026-07-15 regeneration:** every number in §1 and §3 was regenerated after an
8-bug correctness audit (§9). Headline metrics moved by **< 0.005 AUC**, and
seed variance over 5 seeds is now reported alongside the point estimates (§3) —
the findings are robust to both the bug fixes and the choice of seed.

---

## Thesis

The contribution is two-part, and the second half depends on the first being
told honestly.

**Part 1 — most reported phishing-detection accuracy is dataset construction.**
Benign and phishing samples differ in trivial, non-semantic ways (domain length,
character entropy, TLD mix) before any "phishing signal" is involved. A model —
or a single feature — scores high by reading those confounds. When they are
controlled (aliveness-matched collection + confound-controlled corpora +
confound-aware metrics), most of the apparent detection evaporates and
sophisticated architectures collapse to the level of a length ruler: honest
**string-only** detection caps at within-TLD AUC ≈ 0.57 (§1–§3, §5).

**Part 2 — honest detection capacity exists, but it is not in the string.** The
signal that survives holding the confounds constant lives in registration and
infrastructure *evidence* — domain age, registrar/ASN reputation, and
certificate profile. Fusing those with the string signals lifts within-TLD AUC
from 0.566 to **0.700** and pooled ROC from 0.704 to **0.804** (§4b,
transfer-safe feature set), and the gain *survives holding TLD constant*, so it
is real evidence-based separation rather than confound echo. The practical reading:
character-level phishing detection was never going to work alone; the discipline
of honest evaluation is what makes it possible to say *where* the detectable
signal actually is.

This is not a claim of state-of-the-art absolute accuracy — the multimodal heads
are in-distribution by construction and await live validation (§7) — but of a
correctly-measured, confound-robust account of what phishing detection from CT
telemetry can and cannot do.

---

## 1. Confounds carry most of the naive signal  (`ml/ablate_confounds.py`)

On a graduated corpus series (same sources/seed/extractor; only the
benign/phishing pairing changes): naive random pairing → TLD-matched →
TLD+length-matched.

| | naive | tld | tld_len |
|---|---|---|---|
| **Trained Model A (test AUC)** | 0.851 | 0.694 | **0.618** |
| registrable_length alone | 0.831 | 0.705 | 0.504 |
| char_entropy alone | 0.809 | 0.670 | 0.510 |
| I(label; TLD) (bits) | 0.408 | 0 | 0 |

- **A length ruler ≈ the full model** under naive sampling (0.831 vs 0.851).
- **66%** of the naive above-chance signal is dataset construction.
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

## 3. The honest fused number — within-TLD is the headline  (`ml/measure_fusion.py`)

Three-signal logistic fusion (lexical / p_lex / s_infra), held-out, current pool.

**The primary number is the within-TLD macro AUC: 0.569 ± 0.009** (mean ± std
over 5 split seeds; single-seed 0.566). That is the separation with TLD held
constant — what the fusion detects that is *not* the TLD itself. The pooled
ROC-AUC **0.705 ± 0.004** [95% CI 0.672–0.738 at seed 42] is reported as the
TLD-confounded comparison, not as the headline, because the eval set carries
residual I(label;TLD) ≈ 0.2 bits:

- With TLD held constant the fusion separates no better than its *weakest*
  single signal (s_infra 0.565) — the pooled−within gap (~0.14 AUC) is the
  eval set's TLD imbalance being read back, most likely via Model A's
  `tld_risk_score` / `tld_category`. The pooled number must never be quoted
  naked.
- OpenPhish-only pooled ROC **0.802 ± 0.012**.
- Single signals: lexical 0.695, p_lex 0.628, s_infra 0.565.
- Freshness `domain_age_hours` AUC ~0.8 on the set, but **no model consumes it**
  (reported so the number can't be dismissed as an age proxy).

### Seed variance (seeds 42–46, `data/processed/seed_variance.json`)

| metric | mean ± std | min–max |
|---|---|---|
| Model A AUC (v2_tld, full retrain per seed) | 0.694 ± 0.003 | 0.692–0.698 |
| Model A F1 | 0.610 ± 0.006 | 0.601–0.615 |
| Model A .com-only AUC | 0.713 ± 0.003 | 0.710–0.716 |
| Fusion pooled ROC-AUC | 0.705 ± 0.004 | 0.701–0.712 |
| Fusion PR-AUC | 0.383 ± 0.019 | 0.356–0.404 |
| **Fusion within-TLD macro AUC** | **0.569 ± 0.009** | 0.560–0.581 |
| Fusion OpenPhish-only ROC | 0.802 ± 0.012 | 0.786–0.816 |

Protocol: Model A is fully retrained per seed (train/test split + XGBoost RNG);
the fusion scores are computed once (deterministic given the frozen models) and
the calibration/held-out split + logistic fit are replayed per seed, exactly
mirroring `measure_fusion.py`. Every headline claim is stable across seeds; the
widest variance is PR-AUC (±0.019), driven by the still-small positive count.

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

### 4b. The deployed multimodal stack (`ml/measure_deployment_stack.py`, 2026-07-15)

The headroom was cashed in: a 5-signal stack (3 base signals + a supervised
infra head + an **enrichment/freshness head** over `domain_age_hours` (+ an
age-known indicator), registrar/country risk, IP count, and curated ASN
reputation — signals the live collector already computed but no model
consumed) is measured and shipped (`data/models/deployment_stack.joblib`),
driving `final_score_v2` in `ml/predict_live.py` / `ml/score_live_stream.py`.

**Deployment exposed two distribution shifts the eval measurement could not
see** — found by scoring a real 13,361-registrable live run and diagnosing why
platform apexes (amazon.com, cloud.microsoft, `*.azure-api.net`) topped the
alerts at 0.94–0.98:

1. **Issuance-time degeneracy.** `hours_since_issuance` varies on the eval set
   (median 902 h; phishing 679 h vs benign 951 h → "younger cert =
   phishing-ward"), but the live scorer reads certs *at issuance* — live median
   2.1 h for every row — so in deployment the feature is a constant injecting
   the eval-learned bias into all traffic.
2. **Population-scale graph counts.** `cert_reuse_partner_count` has eval
   p95 = 0 vs live p95 = 11 (`shared_ip_count`: 12 vs 956): the head learned
   "any cert reuse → anomaly" from a context where reuse was never observed,
   then scored normal cloud platforms (amazon.com s_infra_sup = 0.997) as
   extreme anomalies. Relatedly, `domain_age_hours` coverage collapses live
   (73% → 26%; RDAP cannot keep stream rate), so imputed rows must be
   discountable (hence the age-known indicator).

The shipped head therefore consumes only **per-domain-intrinsic,
distribution-commensurable features** (certificate profile: issuer, validity,
wildcard; enrichment with the explicit age-known indicator). Every excluded
feature remains in Model B, which self-calibrates within the live population.

| stack (held-out) | pooled ROC | **within-TLD macro** | OpenPhish-only | PR-AUC |
|---|---|---|---|---|
| 3-signal (string-only fusion) | 0.704 | 0.566 | 0.807 | 0.404 |
| 4-signal (+cert-profile head) | 0.737 | 0.614 | 0.819 | 0.399 |
| **5-signal (+enrichment), transfer-safe** | **0.804** | **0.700** | **0.914** | 0.511 |
| (5-signal incl. non-transferable features) | (0.825) | (0.733) | (0.927) | (0.606) |

Both step-ups significant (paired Δ 4v3 +0.033 [CI +0.020, +0.046]; 5v4 +0.068
[CI +0.049, +0.087]). Seed variance (5 seeds): pooled 0.799 ± 0.009, within-TLD
0.701 ± 0.014. The bracketed row is what the stack scores when allowed to keep
the non-transferable features — ~0.03 within-TLD of *apparent* accuracy that is
actually deployment-context leakage, reported to show the honest cost of
transfer-safety. **The within-TLD gain (0.566 → 0.700) survives holding TLD
constant AND survives the transfer-safety pruning, so it is real evidence-based
detection (registration age, registrar/ASN reputation, cert profile), not
confound echo.** This *strengthens* the thesis: the string alone was never
enough (§1–§3, §5); context signals are where honest detection capacity lives.
Enrichment single-feature AUCs are reported for transparency (age 0.746 at
72.6% coverage; the rest ≤ 0.61).

**Counterfactual validation on the live run** (same 13,361 registrables,
re-scored offline with the recorded base signals): every platform apex fell
out of the alert set (amazon.com 0.96 → 0.24; temporary.site 0.92 → 0.06)
while phish-style alerts got hotter (bramej-*.shop 0.92–0.94 → 0.97); alert
volume 376 → 317. The two shifts and their fix are themselves a finding:
*in-distribution headroom does not transfer until the feature set is audited
against the deployment distribution.*

**Caveats (stored in the artifact):** the heads remain in-distribution by
construction (trained on the aliveness-matched eval set); live benign CT
traffic skews newer than eval benign, so age discrimination is weaker live and
the alert threshold requires live calibration. VT-labeling of the corrected
alert set is the remaining §7 task (only 67/317 of the corrected alerts are in
the existing VT cache).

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

## 7. Live deployment — an honest null, with campaign-structure evidence  (`ml/score_live_stream.py`, `ml/label_alerts.py`)

Post-fix live run: transfer-safe 5-signal stack (§4b), 40 min, 4,711
registrables scored, **101 unique alerts** at `final_score_v2 ≥ 0.9`
(`output/live_scores_fixed.jsonl`, analysis in
`output/alert_campaign_analysis.json`).

**Automated ground truth is unavailable for freshly-issued CT domains — a
replicated null.** VirusTotal **0/101** confirmed-malicious (mal ≥ 2; 2 rows at
mal = 1), and five independent phishing feeds (URLhaus ×2, OpenPhish,
Phishing.Database ×2) **0/101**. This is not the detector failing: the alerts
are certs issued *minutes earlier*, so they predate feed/scanner ingestion —
catching them at issuance is precisely the CT value proposition and, on the same
coin, why blocklist-based validation cannot reach them. Registrable-level
precision therefore cannot be established via automated oracles on this
population (the base-rate ceiling of the original 104-alert run — ~5% precision
at ~0.1% CT prevalence — still bounds any threshold operating point).

**But the alert set is not noise — it carries objective coordinated-abuse
structure** (computable, no subjective labeling):

- **Templated DGA cert-issuance clusters — 15/101:** `mm99m{1..9}.com` (9) and
  `aqsmimg40{18,20,35,48,54,86}.sbs` (6) — sequential/algorithmic siblings all
  issuing certs inside one 40-min window.
- **Gambling/betting-spam campaign — 13/101:** a Chinese illegal sports-betting
  operation (`jingcai` 竞彩 lottery, `zuqiu` 足球 football, `zhibo` 直播
  livestream, `lanqiu` 篮球 basketball, `daletou` 大乐透 lottery) plus casino/
  toto domains on `.asia`/`.xyz`/`.cyou`.
- **28/101 (28%) sit in one of these objective clusters; 0/101 are cloud-platform
  apexes** — the contamination that dominated the pre-fix run (§4b) is gone,
  which independently validates the transfer-safe feature pruning.

These clusters are **suspicious/abusive, not proven credential-phishing** — the
honest label for what a CT-registrable stream surfaces is *coordinated abuse
infrastructure caught ahead of blocklists*, not "phishing" in the narrow sense.
No manual precision point-estimate is reported: the domains are unlabelable by
automated oracles, and hand-labels on plausible-small-business alerts (`.shop`,
`.store` personal sites) would be subjective. The defensible deliverables are
the VT-confirmed floor (0), the independent-feed floor (0), the base-rate
ceiling, and the objective campaign structure.

## 8. Not pursued, with reason

- **Side-feature transformer head (#7)** — footnote only
  (`docs/side_features_footnote.md`): the 9 side features collapse to chance on
  length-matched data (max AUC 0.557; entropy corr r=+0.72 with length), so
  wiring them would re-import the length confound.

## 9. Post-audit fixes and result stability (2026-07-14/15)

A full-codebase correctness audit found and fixed 8 bugs; all headline numbers
were then regenerated. **The findings survived unchanged** — the strongest
robustness evidence this study has:

| # | Fix (commit) | Result impact |
|---|---|---|
| 1 | CT collector skipped ~88–95% of certs — cursor advanced by requested batch size while logs cap `get-entries` responses (`6971e7e`) | Live-collection sections (§7, Model B) only; pre-fix live data is a biased subsample, flagged inline |
| 2 | Tokenizer homoglyph bypass — Unicode chars that case-fold to ASCII (U+212A → `k`) evaded `[UNI]` (`6971e7e`) | §6 hardened; ASCII tokenization byte-identical, checkpoints unaffected |
| 3 | `_split_domain` not PSL-aware — `paypal.co.uk` split as sld=`co` (`729f7a6`) | Legacy path metadata only; v2 corpus path already PSL-correct |
| 4 | `max_consonant_run` computed on leftmost label, not the SLD (`729f7a6`) | On-disk analyst vector only; no trained model consumes side features |
| 5 | Pivot decay compounded to `decay^(1+2+…+n)` instead of `decay^hops` (`c86955a`) | Campaign pivot module; not part of §1–§7 numbers |
| 6 | `issuer_org=None` crash in feature builder (`c86955a`) | Robustness only |
| 7 | Naive-substring brand/keyword features fired on interior word fragments — `blogindex`→"login", `shopdefine`→"defi", `purchase`→"chase" (`c86955a`) | **Corpora rebuilt from unchanged frozen corpus files, Model A retrained, fusion re-measured.** v2_tld AUC 0.6955→0.6942; fusion pooled 0.7044→0.7040; graduated series 0.851/0.694/0.618 (was 0.851/0.695/0.616). The substring hits were corpus noise, not signal — while live benign FPs on the affected patterns drop to the benign baseline |
| 8 | Append-mode CSV header drift corrupted `ct_live_features.csv` when the schema grew (`4030060`) | Live collection integrity; schema now reconciled on open |

Provenance: the frozen corpus files (`*_corpus.csv`) are byte-identical
throughout — only derived feature datasets changed, and
`model_a_v2_manifest.json` records the old→new dataset hashes with the fix
commits in a `revisions` entry. The Model B baseline was refit on post-fix
live data (`a11e0b0`).

For an artifact evaluation, this section is the claim: **the numbers are not
an artifact of the specific bugs present at measurement time.** A 0.001–0.004
AUC movement under 8 correctness fixes, plus ±0.003–0.009 seed variance (§3),
brackets the results' sensitivity to implementation details.

---

## Honesty ledger (what we report that most papers omit)

- Bootstrap 95% CIs + paired-delta significance on every headline number.
- Seed variance (5 seeds, mean ± std) on every headline number (§3).
- The within-TLD ablation **as the headline**, showing our *own* pooled number
  is TLD-inflated (§3).
- A post-audit regeneration showing the results are stable under 8 bug fixes (§9).
- Freshness AUC reported despite no model consuming it.
- Architecture parity between our model and a simple CNN.
- A live-deployment null result (VT + feeds 0/101 on the post-fix run) rather
  than a cherry-picked demo — reported alongside the objective campaign
  structure instead of a fabricated precision number.
- The supervised-infra-head number labelled headroom, not headline.

## Open / remaining

- **Definitive n:** finish multi-day accumulation (~1000 phishing target), re-run
  `measure_fusion.py` (all ablations run automatically).
- **Live re-quote:** ✓ done — §7 re-run on the post-fix transfer-safe stack
  (101 alerts, VT + feeds 0-confirmed, 28% in objective abuse clusters, 0
  platform FPs). Remaining optional: a larger multi-day accumulation to
  strengthen the campaign-structure statistics.
- **Ethics/provenance:** `docs/ethics_and_provenance.md` (confirm IRB determination
  with institution; re-verify source ToS at submission).
- **Writing:** related-work survey (~40–60 papers) and the paper itself.
- **Venue:** methodology + confound-correction framing (Part 1) plus the
  where-the-signal-lives result (Part 2, §4b) suits a security venue / workshop;
  the contribution is a correctly-measured account, not a SOTA-accuracy claim.
- **Reproduction:** [`docs/REPRODUCE.md`](REPRODUCE.md) gives the exact command
  order (offline chain fully deterministic from frozen inputs; live chain
  method-reproducible). Test suite green (`pytest parsing ml features`).
