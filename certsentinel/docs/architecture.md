# CertSentinel — Architecture & Technical Deep Dive (v2)

**Project:** Secure Cloud-Based Proactive Phishing Detection Using Certificate
Transparency Log Stream Mining and Confound-Controlled Multimodal Fusion
**Author:** Naveen Karthikeyan · PES University Bangalore · SRN: PES2UG24CS306
**Version:** v2 — post-confound-control refactor (supersedes June 2026 spec)
**Branch:** `model-a-model-b`

---

## What changed since v1 (June 2026)

The v1 spec targeted **F1 > 0.88, AUC > 0.96** as Stage 4B outputs, treating
labelled corpus accuracy as the deliverable. Between v1 and v2, four things
forced a serious rewrite:

1. **The labelled corpus turned out to be doubly confounded.** Both the TLD
   distribution and the raw string field (a source-format artifact between the
   URL-derived phishing feed and Tranco's bare-registrable benign set) leaked
   the class. A single feature — `domain_length` — scored AUC **0.887** on the
   raw domain field, i.e. higher than the whole trained Model A. Everything
   above ~AUC 0.70 was measuring preprocessing, not phishing.
2. **The corpus was rebuilt with matched controls** (registrable normalization
   via the Public Suffix List; within-TLD and within-TLD-plus-length matching).
   Honest Model A now brackets at **AUC 0.62–0.70** — the defensible number.
3. **Stage 4B was split into two decorrelated models** (`Model A` supervised
   threat-intel + `Model B` unsupervised cert/graph anomaly), because the
   labelled corpus cannot supervise cert/graph signals and the two knowledge
   sources should not be fused in one model.
4. **The v1 F1/AUC targets are still aspirational** but now apply to the
   *fused* system only, which we cannot yet measure — no dataset carries labels
   *and* cert/graph features. A collection protocol
   ([`fusion_measurement_protocol.md`](fusion_measurement_protocol.md)) is
   defined but not yet executed.

Everything below reflects the v2 state.

---

## Table of Contents

1.  [System Overview](#1-system-overview)
2.  [Build Status Legend](#2-build-status-legend)
3.  [Full Data Flow Diagram](#3-full-data-flow-diagram)
4.  [Stage 0 — CT Log Ingestion](#4-stage-0--ct-log-ingestion) `[PLANNED]`
5.  [Stage 1 — Parse and Filter Layer](#5-stage-1--parse-and-filter-layer) `[PARTIAL]`
6.  [Stage 2 — Parallel Enrichment Pipeline](#6-stage-2--parallel-enrichment-pipeline) `[PARTIAL]`
7.  [Stage 3 — Feature Engineering](#7-stage-3--feature-engineering) `[BUILT]`
8.  [Confound Control Methodology](#8-confound-control-methodology) `[BUILT — headline]`
9.  [Stage 4A — Character-Level Transformer](#9-stage-4a--character-level-transformer) `[PARTIAL]`
10. [Stage 4B — Two-Model Split](#10-stage-4b--two-model-split) `[BUILT]`
11. [Stage 5 — Fast Path Alert](#11-stage-5--fast-path-alert) `[PLANNED]`
12. [Stage 6 — Campaign Intelligence Module](#12-stage-6--campaign-intelligence-module) `[PLANNED]`
13. [Stage 7 — Fusion Layer](#13-stage-7--fusion-layer) `[PLANNED, protocol built]`
14. [Stage 8 — Infrastructure Pivot Engine](#14-stage-8--infrastructure-pivot-engine) `[PLANNED]`
15. [Stage 9 — Output and Alert Layer](#15-stage-9--output-and-alert-layer) `[PLANNED]`
16. [In-Memory Graph Layer](#16-in-memory-graph-layer) `[PARTIAL]`
17. [Fusion Measurement Protocol](#17-fusion-measurement-protocol)
18. [Evaluation Plan (Honest Brackets)](#18-evaluation-plan-honest-brackets)
19. [Cloud Infrastructure Map](#19-cloud-infrastructure-map) `[PLANNED]`
20. [Novelty Claims vs Prior Work](#20-novelty-claims-vs-prior-work)
21. [Named Limitations](#21-named-limitations)
22. [Remaining Roadmap](#22-remaining-roadmap)
23. [How to Reproduce](#23-how-to-reproduce)

---

## 1. System Overview

CertSentinel detects phishing infrastructure **before any victim can visit it**,
by streaming Certificate Transparency (CT) logs in real time and scoring every
newly-issued domain at the moment its SSL certificate appears.

### 1.1 Core insight — detection timeline advantage

```
Hour 0:00  Attacker registers domain: paypa1-secure.com
Hour 0:03  Requests SSL cert from Let's Encrypt (automated, free)
Hour 0:04  ★ CT LOG ENTRY PUBLISHED  ← CertSentinel detects here
Hour 0:05  Phishing page goes live
Hour 0:30  Attacker sends phishing emails
Hour 2:00  First victims click
Hour 6:00  First PhishTank report
Hour 18:00 PhishTank verified + blacklisted
Hour 24:00 Google Safe Browsing updates
```

CertSentinel fires an alert around **Hour 0:04**; reactive lists fire around
**Hour 18–24**. This is a system-latency advantage independent of any accuracy
claim.

### 1.2 What makes v2 novel (vs. prior work)

| Prior Work | Limitation | CertSentinel v2 contribution |
|---|---|---|
| PhishTank / GSB | Reactive, 12–48h lag | Pre-live, <60s from cert issuance |
| `phishing_catcher` | Regex-only, no ML, no campaign detection | Two-model decorrelated split + confound control |
| PhishBERT | BERT subword tokenizer destroys typosquat signal | Character-level transformer on *normalized registrables* |
| WPN / CertStream papers | No confound control on labelled-vs-benign corpus | **First measure-and-remove protocol for source-format leakage in a domain-string corpus** (§8) |
| PhishLumos | LLM-controlled, no probabilistic scorer | Deterministic ML + explicit fusion protocol + decorrelated signals |
| PhishBERT / URLBERT | Reported metrics on likely-confounded corpora | Honest bracketed baselines (AUC 0.62–0.70) after both TLD and format confounds removed |

### 1.3 The methodological contribution (headline)

The strongest paper contribution isn't the character transformer or the graph
features — it is the **confound control study** (§8). Both prior confounds
(TLD, string format) are quantified with information-theoretic gauges,
demonstrably removed, and the residual honest signal is bracketed. The system
is then built on top of that bracket, not against an inflated baseline.

---

## 2. Build Status Legend

| Marker | Meaning |
|---|---|
| `[BUILT]` | Working code, tested end-to-end, artifacts frozen on disk. |
| `[PARTIAL]` | Local implementation exists; cloud/production form is planned. |
| `[PLANNED]` | Designed only. Not blocking any current claim. |

Every stage below carries its marker so the honest state of the pipeline is
visible at a glance.

---

## 3. Full Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        CERTSENTINEL v2 PIPELINE                              │
└─────────────────────────────────────────────────────────────────────────────┘

[CT LOG STREAM]                                                    [PLANNED]
  Certstream WebSocket
        │
        ▼
[STAGE 0 — INGESTION]                                              [PLANNED]
  AWS SQS / local queue
        │
        ▼
[STAGE 1 — PARSE + FILTER]                                         [PARTIAL]
  X.509 DER/PEM parse (built) → SAN extract (built)
  → to_registrable() via PSL (built) → allowlist filter (planned)
        │
        ▼
[STAGE 2 — PARALLEL ENRICHMENT]                                    [PARTIAL]
  ├── DNS (A, NS) via dnspython           [BUILT — sync]
  ├── RDAP / WHOIS                        [BUILT — sync]
  ├── ASN lookup (Team Cymru)             [BUILT — sync]
  └── async cloud fan-out                 [PLANNED]
        │
        ▼
[STAGE 3 — FEATURE ENGINEERING]                                    [BUILT]
  38-field FeatureVector (features/feature_builder.py)
  Model A features + Model B features + transformer side-features
        │
        ├─────────────────────┐
        ▼                     ▼
[STAGE 4A]              [STAGE 4B — TWO-MODEL SPLIT]
Char Transformer        ├── Model A (XGBoost, supervised)    [BUILT]
[PARTIAL]               │   → p_lex  (v2_tld corpus, AUC 0.696)
train.py repointed      └── Model B (IsoForest, unsupervised) [BUILT]
at v2_tld corpus            → s_infra (percentile anomaly)
training pending
        │                     │
        └──────────┬──────────┘
                   ▼
          registrable normalization
          applied at inference boundary                        [BUILT]
                   ▼
[STAGE 5 — FAST PATH ALERT]                                    [PLANNED]
  currently: predict_live.py combiner
    infra_score = 0.7·p_lex + 0.3·s_infra
    corr(p_lex, s_infra) = 0.039 on live data
                   │
                   ▼
[STAGE 6 — CAMPAIGN INTELLIGENCE]                              [PLANNED]
                   ▼
[STAGE 7 — FUSION LAYER]                                       [PLANNED]
  logistic over {lexical, p_lex, s_infra}, trained on
  aliveness-matched multimodal set                             [PROTOCOL BUILT]
                   ▼
[STAGE 8 — INFRASTRUCTURE PIVOT]                               [PLANNED]
                   ▼
[STAGE 9 — OUTPUT + ALERT]                                     [PLANNED]
```

---

## 4. Stage 0 — CT Log Ingestion `[PLANNED]`

### 4.1 What CT logs are

Every HTTPS certificate issued by a trusted CA must be submitted to at least
two public CT logs before browsers will trust it. Logs are append-only,
Merkle-verifiable, and publicly streamable — the ideal early-warning surface
for phishing infrastructure.

### 4.2 Certstream ingestion (planned)

```python
import certstream

def callback(message, context):
    if message['message_type'] == 'certificate_update':
        for domain in message['data']['leaf_cert']['all_domains']:
            enqueue(domain, cert_der=message['data']['leaf_cert'].get('as_der'))

certstream.listen_for_events(callback, url='wss://certstream.calidog.io/')
```

Local prototyping will run this in a single Python process; the cloud form
(SQS, 6 shards, brand-keyword-hash partitioning) is in §19.

### 4.3 Why brand-keyword hash partitioning, not TLD

TLD partitioning would collocate `paypal-login.com` and `paypa1-login.com`
but separate `paypal-login.xyz`, breaking the Stage 6 campaign windowing.
Hash the *nearest brand* (if any) so all `paypal`-targeting domains land in
one shard.

---

## 5. Stage 1 — Parse and Filter Layer `[PARTIAL]`

### 5.1 X.509 parse — [BUILT]

- `parsing/x509_parser.py::parse_certificate(bytes)` — auto-detects PEM or DER,
  returns a `ParsedCertificate` with issuer, subject, SAN list, validity_days,
  san_count, wildcard_present, key algorithm, signature algorithm, and
  parsing warnings.
- `parsing/live_cert.py::fetch_live_cert_der(host)` — opens a **non-verifying**
  TLS connection (phishing certs are routinely self-signed / expired /
  hostname-mismatched, and must be captured regardless of validity), sends
  SNI, returns DER bytes or `None`. `probe(host).alive` is the class-blind
  liveness gate used by the fusion measurement protocol (§17).

Verified end-to-end: `github.com` → alive, 1010 DER bytes → parsed to full
cert feature set; a nonexistent host → `alive=False`, no hang.

### 5.2 Registrable-domain normalization — [BUILT]

Reduces any raw host/URL to its registrable via the Public Suffix List
(`tldextract` 5.3.1, **bundled snapshot only**, network fetch disabled for
reproducibility; snapshot SHA-256 pinned in the corpus manifest).

**PRIVATE section is included deliberately** — the attacker's unit of
control is the registrable under a private suffix (so `evil.github.io` stays
`evil.github.io`, while a benign row that *is* a private suffix, like
`blogspot.com`, resolves to nothing and is filtered).

The **same function** (`ml/build_model_a_corpus_v2.py::to_registrable`) is
called at corpus-build time *and* at live inference in
`ml/predict_live.py`, so the string a model trains on is byte-identical to
what it later scores.

### 5.3 Allowlist filter — [PLANNED]

Before scoring, check the domain against a Tranco Top-1M allowlist cached in
Redis. Known-good domains drop immediately. Not yet implemented locally; a
naive in-memory set would work for a single-node prototype.

---

## 6. Stage 2 — Parallel Enrichment Pipeline `[PARTIAL]`

Current implementation (`features/enrichment.py`) is **synchronous** and
Windows-compatible; the async cloud fan-out is planned.

### 6.1 Signals produced

| Signal | Source | Feature it feeds |
|---|---|---|
| A / AAAA records | `dns.resolver` | `current_ip_count`, feeds graph layer |
| Nameservers | `dns.resolver` | `ns_degree` (graph-derived) |
| Domain age | RDAP (`https://data.iana.org/rdap/dns.json` bootstrap) | `domain_age_hours` |
| Registrar / country | RDAP | `registrar_risk_score`, `registrant_country_risk` |
| ASN | Team Cymru DNS TXT (`.origin.asn.cymru.com`) | `asn`, feeds `asn_domain_count` |

### 6.2 Aliveness — the confound that lives here

`enrichment.py` currently **degrades features silently** for dead domains
(empty nameservers, no `creation_date`, no ASN via failed DNS). If phishing
feeds are mostly dead and Tranco benign is mostly alive, Model B would
separate classes on aliveness, not maliciousness — the same species of leak as
the string-format artifact (§8).

The fusion measurement protocol (§17) gates **both classes** on the same
liveness check to eliminate this before collection begins.

---

## 7. Stage 3 — Feature Engineering `[BUILT]`

### 7.1 The 38-field FeatureVector

Defined in [`features/feature_builder.py`](../features/feature_builder.py).
Every feature is either recomputed deterministically from the domain string or
extracted from the parsed cert / enrichment. Live extraction:
[`features/extract_live_features.py`](../features/extract_live_features.py).

### 7.2 Feature routing — the decorrelation contract

Frozen in [`ml/feature_contract.py`](../ml/feature_contract.py). Three
disjoint sets go to three consumers so no signal double-counts:

| Group | Consumer | Contents (10 + 9 + 9 = 28 active + 10 unused freeze) |
|---|---|---|
| `MODEL_A_FEATURES` (10) | Model A (XGBoost) | Threat-intel signals that need an external list to compute: `tld_risk_score`, `tld_category`, `brand_keyword_present`, `brand_in_subdomain`, `edit_distance`, `brand_edit_min_normalized`, `char_substitution_count`, `homograph_confusable_count`, `suspicious_keyword_count`, `registrable_domain_in_wordlist` |
| `MODEL_B_FEATURES` (9) | Model B (IsolationForest) | Raw cert + graph observations: `issuer_is_letsencrypt`, `validity_days`, `wildcard_present`, `hours_since_issuance`, `ns_degree`, `shared_ip_count`, `cert_reuse_partner_count`, `graph_component_size`, `asn_domain_count`. (`issuer_diversity_score` was removed in the Jul 2026 audit: it is a run-global tracker statistic — constant within a collection — so it carried no per-domain signal and dominated explanations spuriously.) |
| `TRANSFORMER_SIDE_FEATURES` (9) | Char-transformer `[CLS]` head | Pattern statistics computable from characters alone: `entropy`, `digit_ratio`, `domain_length`, `hyphen_count`, `vowel_ratio`, `subdomain_depth`, `digit_letter_transitions`, `max_consonant_run`, `subdomain_entropy` |

The remaining FeatureVector columns (e.g. `san_count`, `asn`,
`registrant_country_risk`) are reserved for downstream / Stage 6/7 use.

### 7.3 Why the split matters

- **A supervised classifier cannot honestly learn cert/graph features** on the
  current labelled corpus, because those features are largely absent from
  Tranco benign (dead / not enriched) — so labelled cert/graph mostly encodes
  aliveness. Making Model B unsupervised (density on the live distribution)
  side-steps the leak.
- **The transformer eats side-features raw** (LayerNormed at the head, not
  standardised at the boundary) — details in §9.
- The three signals are then **decorrelated by construction**, which is
  exactly the precondition for a small, honest fusion layer (§13).

---

## 8. Confound Control Methodology `[BUILT — headline contribution]`

Full study: [`confound_control_study.md`](confound_control_study.md). Summary
here because this is the paper's spine.

### 8.1 Two confounds, one species

Model A pairs phishing feeds (PhishTank / OpenPhish / URLhaus) against Tranco
benign. That pairing carries two leaks a classifier can exploit without
learning phishing:

1. **TLD shortcut.** Tranco benign is `.com`/legacy-heavy; phishing spans
   cheap and free TLDs → shortcut "unusual TLD ⇒ phishing."
2. **Source-format artifact (the larger one).** Tranco supplies **bare
   registrable domains** (`google.com`); the phishing feeds supply **full
   URL-derived hostnames** and, in places, concatenated multi-hostname garbage
   (`mail7.sspl.com.auwww.mail7.sspl.com.au…`).

Both are the same species of leak: a feature that separates the two **sources**
by preprocessing, masquerading as one that separates the two **classes**.

### 8.2 Measure, don't assert (the two gauges)

- `I(label; TLD)` in bits, reported as a fraction of `H(label) = 1 bit`.
- Single-feature AUC of `domain_length` and `char_entropy`.

**The format artifact isolated** (raw domain field vs. eSLD-normalized):

| single-feature AUC | RAW field | NORMALIZED (eSLD) |
|---|---|---|
| `domain_length` | **0.887** | 0.579 |
| `char_entropy` | 0.855 | 0.577 |
| `char_substitution_count` | 0.658 | 0.525 |

`domain_length` alone scores **higher than the entire trained Model A** on the
raw field. Under normalization every string proxy collapses toward random.
67% of raw phishing had ≥3 dot-labels vs. 8% of benign — that gap **is** the
artifact.

### 8.3 The fix — normalize, then match both ways

Both-ways matching removes each confound *and* measures the cost of removing
it. Three corpora, all frozen with SHA-256 in
[`data/processed/model_a_v2_manifest.json`](../data/processed/model_a_v2_manifest.json):

| mode | matched on | isolates |
|---|---|---|
| `naive` | nothing | both confounds left in — the inflated ceiling |
| `tld` | within-TLD | TLD shortcut removed; length left in |
| `tld_len` | within (TLD × SLD-length-bin) | TLD *and* length removed — conservative floor |

**Filter pass (single, counted):** 491,894 raw rows → 485,730 kept, 6,154
no-registrable (IPs / single-label / suffix-only), 10 non-LDH, 772 cross-class
ambiguous. Result: 335,317 unique registrables (285,197 phishing / 50,120
benign).

### 8.4 Results — the honest bracket

| corpus | rows | `I(label;TLD)` | `domain_length` AUC | Model A AUC | .com-only AUC | TLD % gain |
|---|---|---|---|---|---|---|
| naive | 100,240 | 0.408 bits (40.8%) | 0.831 | **0.851** | 0.740 | 37.0% |
| **tld** | 89,332 | **0.000** | 0.705 | **0.696** | 0.717 | 7.9% |
| tld_len | 79,934 | **0.000** | **0.504** | **0.616** | 0.630 | 8.3% |
| tld, TLD feats ablated | 89,332 | 0.000 | 0.705 | 0.678 | 0.713 | 0.0% |

Reading:

- **The honest number is a bracket: AUC 0.62–0.70.** `tld` is the ceiling
  (length left in, mixing real signal with Tranco's short-popular-domain
  sampling); `tld_len` is the conservative floor. The 0.08 gap is the length
  term isolated.
- **The confound was worth 0.16–0.23 AUC of inflation** (naive 0.851 → tld
  0.696 → tld_len 0.616).
- **TLD carried the naive model, not content** (37% of gain → ~8% after
  matching; ablating TLD features from the matched model costs only 0.02).
- **The stratified `.com`-only check is not immune** — the format artifact
  contaminates the `.com` subset too. The v1 `.com`-only 0.812 was itself
  format-inflated.

### 8.5 Scope consequence (deliberate)

Reducing both classes to the registrable **discards all subdomain
information**. Therefore Model A trained on this corpus detects
**registrable-domain-intrinsic phishing signal only** — typosquats, DGA-ish
SLDs, risky TLDs. It cannot see subdomain-abuse (`paypal.login.evil.com`),
because there is no benign subdomain data to match against (Tranco has none).
That is a *different model* with a different corpus and is out of scope for
this build.

### 8.6 Residual confounds we cannot remove here

- **Popularity vs. attacker vocabulary.** Tranco benign is popular /
  brandable; phishing registrables are attacker-coined. "Registrable
  randomness" may be real signal or a popularity-sampling difference — the
  two are entangled without a popularity-matched benign source. Any model
  (including the char-transformer) beating the 0.62–0.70 bracket must be
  checked against this.
- **Feed formatting we didn't catch.** Encoding / casing / feed-specific
  lexical tells beyond length + TLD.

---

## 9. Stage 4A — Character-Level Transformer `[PARTIAL]`

### 9.1 Why character-level

BERT WordPiece destroys typosquat signal (`paypa1` → `["pay","##pa","##1"]`
loses the `l→1` substitution). A char-level model sees every character; every
substitution survives.

### 9.2 Architecture — [BUILT]

[`models/char_transformer_smoketest.py`](../models/char_transformer_smoketest.py):

```
Input: registrable domain string (post-to_registrable)
       ↓
Character tokenization (vocab a-z, 0-9, '-', '.')
       ↓
Character embedding (dim 64) + positional encoding
       ↓
4× Transformer encoder blocks (4 heads, FFN 256, dropout 0.1, prenorm)
       ↓
[CLS] representation (dim 64)
       ↓
(optional) LayerNorm(side_features) concatenated                 [head extension planned]
       ↓
Linear → sigmoid → phishing probability

Total parameters: ~202k  (v1 spec said "6M" for a larger config; we use a
                          small model matched to a small corpus)
```

Side-feature data path is already wired in
[`models/dataset.py`](../models/dataset.py) (`use_side_features=True` returns
a 4-tuple `(input_ids, attention_mask, side, label)`); the head itself
currently ignores it. Wiring the LayerNorm+concat into the classifier is a
future step gated on the pure-sequence AUC.

### 9.3 Training pipeline — [BUILT, GPU RUN PENDING]

- Data source **repointed** from `data/raw/domains_balanced.csv` (contaminated:
  benign mean length 12.3 vs phishing 27.2) to the **frozen
  `model_a_v2_tld_corpus.csv`** (89,332 registrables, mean-length gap +3.7 —
  real, not artifact).
- `models/train.py`:
  - AdamW `lr=3e-4`, `weight_decay=0.01`, batch 256, up to 20 epochs.
  - Cosine schedule with 500 warmup steps.
  - `roc_auc_score` computed every epoch (not just F1/FPR).
  - Checkpoint selected on **val AUC** (threshold-free, comparable to Model A).
  - Early stopping patience 4 (stops the CPU run on plateau instead of grinding
    all 20 epochs).
- Checkpoint file: `best_char_transformer_v2_tld.pt`.

### 9.4 The question the transformer answers

Not "beat 0.82" (which was the v1 target, but that AUC was inflated by
formatting). Instead:

> *Does character-sequence structure over the normalized registrable recover
> signal that the 10 hand-features cannot?*

Reading the test AUC against Model A's honest bracket:

- **~0.70** → sequence ties hand-features → lexical track is capped → infra
  (Model B) has to carry the system.
- **~0.75+** → sequence recovers real signal → transformer earns a fusion slot.
- **~0.90+** → treat as evidence of a *residual* artifact (popularity vs.
  attacker vocab) and hunt it before believing it.

Every outcome is publishable because the question is framed correctly.

### 9.5 BERT ablation (planned)

Fine-tune `bert-base-uncased` on the same registrable corpus and compare on a
typosquat-heavy held-out slice. Expected: char-level wins on the leet/homograph
cases where subword tokenizers collapse the substitution.

---

## 10. Stage 4B — Two-Model Split `[BUILT]`

Deep-dive: [`stage4b_model_architecture.md`](stage4b_model_architecture.md).
See also [`model_a_xgboost.md`](model_a_xgboost.md) (mechanism valid; v1
performance numbers there are superseded by §8.4 above).

### 10.1 Why two models, not one

The labelled corpus honestly supervises the *domain string* (Model A). It
does **not** honestly supervise cert/graph — those features live only on the
live CT distribution, and enriching the labelled feeds re-imports the
aliveness leak (§6.2). So the split is:

| Model | Kind | Reads | Emits | Trained on |
|---|---|---|---|---|
| **A** | Supervised XGBoost | 10 threat-intel features | `p_lex` | v2_tld frozen registrable corpus |
| **B** | Unsupervised IsolationForest | 10 cert/graph features (5 log1p-transformed) | `s_infra` | Live CT distribution |

### 10.2 Model A (XGBoost) — canonical `v2_tld`

`XGBClassifier(n_estimators=500, max_depth=6, lr=0.05, subsample=0.8,
colsample_bytree=0.8, tree_method="hist", scale_pos_weight=neg/pos,
eval_metric="auc", early_stopping_rounds=20, random_state=42)`.

Held-out metrics on the v2_tld corpus (17,867 test rows):

| Metric | v2_tld (canonical) | v2_tld_len (floor) | Comment |
|---|---|---|---|
| AUC | **0.696** | 0.616 | The honest bracket |
| F1 | 0.605 | 0.444 | at threshold 0.5 |
| Precision | 0.664 | 0.644 | of flagged, this many are true phishing |
| Recall | 0.555 | 0.339 | of true phishing, this many are caught |
| FPR | 0.280 | 0.187 | tune at deployment |
| .com-only AUC | 0.717 | 0.630 | TLD held constant → content-driven |
| Top feature (gain) | `char_substitution_count` (~34%) | `char_substitution_count` (~34%) | see §8 for full breakdown |
| TLD gain share | 7.9% | 8.3% | (was 37% pre-matching) |

**Threshold and base-rate caveat.** The 0.5-threshold F1 is a component
diagnostic. In the pipeline Model A emits a continuous `p_lex` that feeds
Stage 7 fusion; the operating threshold is calibrated at the *system* level
against the realistic ~99%-benign base rate, not at 0.5 on a 50/50 held-out
set.

Contract file: `data/models/model_a_v2_tld_contract.json` — inference validates
feature order matches `MODEL_A_FEATURES` on load or fails loudly.

### 10.3 Model B (IsolationForest) — `[BUILT]`

[`ml/model_b_anomaly.py`](../ml/model_b_anomaly.py):

- **5 heavy-tailed graph features `log1p`-transformed** before the forest sees
  them (`ns_degree`, `shared_ip_count`, `cert_reuse_partner_count`,
  `graph_component_size`, `asn_domain_count`) — the raw distributions are
  power-law and Isolation Forest splits are meaningless on them.
- **Percentile-based explanations**, not sigmas. Reported as "`ns_degree`
  p99.7" rather than "+11.5σ" (the σ statement is uncalibrated on power-law
  features).
- **Fallback path**: if Isolation Forest is unavailable, robust z-score
  anomaly on the log1p-transformed features.
- **No composite features** — `free_cert_risk_combo` was deliberately removed
  from Model B because a composite defeats Isolation Forest's advantage
  (finding raw outliers) and corrupts the explanation layer.

### 10.4 Combiner — `predict_live.py` `[BUILT]`

```
p_lex        = Model A(build_model_a_features(to_registrable(host)))
s_infra      = Model B(cert/graph features for host)
infra_score  = 0.7 · p_lex + 0.3 · s_infra
```

- Boundary normalization: **each live host is reduced to its registrable
  before featurizing**, using the same `to_registrable` function as corpus
  build — no train/inference skew.
- Output CSV includes both `domain` and `registrable` columns so an analyst
  sees exactly what was scored.

**Verified on 895 live domains:** 607 collapsed to their registrable
(subdomains of one registrable now share a `p_lex` — e.g. `www.1333nh.com`,
`1333nh.com`, `cpanel.1333nh.com` all get `p_lex=0.914`, as they should).
`corr(p_lex, s_infra) = 0.039` — the two signals are decorrelated, which is
the precondition for meaningful fusion.

The `0.7 / 0.3` weights are placeholders — final fusion weights are
calibrated on the aliveness-matched multimodal set (§17), not chosen by hand.

---

## 11. Stage 5 — Fast Path Alert `[PLANNED]`

Design target: <10s from CT log entry to a preliminary combined score. Uses
the current `infra_score` as the fast-path number.

Alert thresholds (placeholder — calibrated post-fusion):

```
score > 0.70 → analyst review (Slack)
score > 0.85 → PhishTank auto-submit (dry-run at first)
Always       → write to DynamoDB / local DB + graph layer
```

**Base-rate honesty.** The 50/50 held-out precision/recall do not translate
to production 99%+ benign traffic. Any deployment threshold is calibrated on
a held-out slice with reweighted base rates, and the paper reports precision
at both the balanced and reweighted rates so the base-rate trap is explicit.

---

## 12. Stage 6 — Campaign Intelligence Module `[PLANNED]`

Design rationale unchanged from v1: LSTM burst detection is replaced by the
three-signal boundary (similarity + infra + time) that the literature agrees
on.

### 12.1 Campaign boundary

Two domains `d1, d2` are in the same campaign iff:

```
cosine(char_emb(d1), char_emb(d2)) > SIM_THRESHOLD  [lexical similarity]
AND shared ≥ 1 infra node (IP, NS, cert)             [infrastructure reuse]
AND |t(d1) - t(d2)| < W hours                        [temporal proximity]
```

Where `char_emb` is the `[CLS]` embedding from the trained char-transformer.
This stage is **blocked on Stage 4A actually being trained** — a `[CLS]`
embedding from an untrained (or format-confounded) transformer would not
cluster meaningfully.

### 12.2 Ablation targets

- `SIM_THRESHOLD ∈ {0.75, 0.80, 0.85, 0.90}`
- `W ∈ {24h, 48h, 72h, 168h}`

Ground truth for the temporal window is infra-co-membership proxy labels
(shared cert / NS / IP), since per-campaign ground-truth timestamps are not
available in the feeds.

---

## 13. Stage 7 — Fusion Layer `[PLANNED — protocol built]`

### 13.1 Design decision — logistic, not cross-attention

The v1 spec described a `MultiheadAttention` over 3 scalar scores (~50k
parameters). For 3 scalars, **that is architectural theater** — it hides an
inflated parameter budget behind a fashionable name, is not more expressive
than a small MLP or logistic model, and is harder to defend under review.

**v2 recommendation: logistic regression on
`[lexical_score, p_lex, s_infra]`**:

```python
from sklearn.linear_model import LogisticRegression
fusion = LogisticRegression(C=1.0, class_weight="balanced")
fusion.fit(X_cal, y_cal)   # X_cal = [lex, p_lex, s_infra], y_cal = label
final_score = fusion.predict_proba(X_holdout)[:, 1]
```

Three parameters. Interpretable weights (which signal is doing the work).
Trivially calibratable. If a paper reviewer wants a "learned fusion," this
still is one — it is just the honest smallest form.

The `models/fusion_layer.py` scaffold will be built once we have the
aliveness-matched dataset (§17) and the trained transformer, so it can be
implemented *once*, against real inputs, instead of twice.

### 13.2 Cross-attention is kept as a fallback ablation

If reviewers insist, we also fit a small `MultiheadAttention` fusion for the
ablation table and show the two agree to within noise on 3 scalars. Then keep
logistic as the deployed head.

---

## 14. Stage 8 — Infrastructure Pivot Engine `[PLANNED]`

Trigger logic (v1 design retained):

```python
def should_pivot(record) -> bool:
    return any([
        record.get("stage1_score", 0.0)  > 0.70,
        record.get("domain_age_hours", 1e9) < 1,
        record.get("brand_detected", False),
        record.get("campaign_assigned", False),
        record.get("ns_degree", 0)      > NS_DEGREE_THRESHOLD,
    ])
```

Execution: query the graph for infra neighbors (IP / NS / cert), enqueue each
new seed through the pipeline, expand campaigns if boundary criteria are met.

The **`ns_degree` etc. features already exist** as `MODEL_B_FEATURES` inputs,
so the pivot's *inputs* are built; the pivot *engine* is not.

---

## 15. Stage 9 — Output and Alert Layer `[PLANNED]`

Alert tiers (from v1; thresholds calibrated post-fusion):

```
stage1_score  > 0.70  → Slack (analyst review)
stage1_score  > 0.85  → PhishTank auto-submit (dry-run initially)
final_score   > 0.90  → MISP / STIX export
final_score   > 0.95  → Sigma rule generation
All scores            → time-series DB → Grafana dashboard
```

Explanation package JSON (unchanged from v1 design) attaches SHAP top-3 for
Model A, percentile top-3 for Model B, cert facts, graph evidence, and
campaign metadata to every alert. Currently built at component level
(Model A SHAP + Model B percentiles are computed per row in
`predict_live.py`); the packaging step is not.

---

## 16. In-Memory Graph Layer `[PARTIAL]`

**Built:** [`features/runtime_tracker.py`](../features/runtime_tracker.py)
maintains the graph of Domain ↔ IP ↔ NS ↔ Cert ↔ ASN observations across the
live stream and derives the 5 graph features Model B consumes (`ns_degree`,
`shared_ip_count`, `cert_reuse_partner_count`, `graph_component_size`,
`asn_domain_count`).

**Planned:** the richer NetworkX schema (Campaign nodes, provenance-preserving
merge operator from PhishLumos) and the pivot-time graph query in §14. Neptune
/ managed graph DB is deliberately out of scope — the v1 note holds:
NetworkX in-memory + adjacency-list-on-DynamoDB gives 80% of the value for
20% of the ops complexity.

---

## 17. Fusion Measurement Protocol

Full protocol: [`fusion_measurement_protocol.md`](fusion_measurement_protocol.md).
Summary here because the system-level metric depends on it.

### 17.1 The gap

- v2 labelled corpus has labels + domain strings but **no cert/graph**.
- Live CT stream has cert/graph but **no labels**; cross-referencing yields
  only **34 of 490 unique live registrables labelable** (6.9%) — no
  statistical power.
- Naively enriching the labelled feeds re-imports the aliveness leak.

### 17.2 The protocol (aliveness-matched)

1. Collect *recent* live phishing (OpenPhish / URLhaus online feed) and Tranco
   benign candidates.
2. Reduce to registrables (`to_registrable`), dedup, drop cross-class ambiguous.
3. **Liveness gate applied identically to both classes:** DNS resolves *and*
   `probe(host).alive` (TLS handshake retrievable cert). Log pass-rate per
   class so survivorship is auditable.
4. For surviving domains, extract **all three signals** (lexical, Model A
   features, cert/graph) → the multimodal set.
5. Verify the match with the same gauges as §8: aliveness proxy AUC ≈ 0.5;
   `I(label; TLD)` on the collected set; if not yet 0, apply within-TLD
   matching again before measuring fusion.
6. Calibrate fusion weights on a stratified split, **without registrable
   overlap** between training corpora and this measurement set.
7. Report ROC-AUC **and PR-AUC**, F1 at the calibrated threshold, and
   **precision at a deployment-realistic base rate** (benign side reweighted
   to ~99%).

Target size: ≥ 400–500 phishing survivors + comparable benign, to bound F1 at
±0.03 CI.

Prerequisite checklist in the protocol file; the hardest one (live cert
fetcher) is already built and smoke-tested (§5.1).

---

## 18. Evaluation Plan (Honest Brackets)

### 18.1 Reported metrics — honest by default

- **Model A (standalone):** AUC 0.62–0.70 bracket on registrable corpus. F1,
  precision, recall at threshold 0.5 as component diagnostics only. .com-only
  same-TLD AUC as content-driven check.
- **Model B (standalone):** cannot report classification metrics (no labels).
  Instead report score distribution + top-anomaly explanations, and later
  precision@k when the aliveness-matched set exists.
- **Char-transformer (standalone):** AUC on the frozen v2_tld held-out. Read
  against Model A's honest bracket (§9.4).
- **Fused system:** ROC-AUC + PR-AUC + F1 + precision-at-base-rate on the
  aliveness-matched multimodal set (§17). This is the number the v1 F1 > 0.88
  / AUC > 0.96 target *should have applied to* — we commit to measuring it
  under the protocol rather than to hitting it before we have measured it.

### 18.2 Ablations

| Ablation | Purpose |
|---|---|
| Char-transformer vs BERT baseline | Confirm char-level wins on typosquat-heavy slice |
| Model A alone vs +Model B vs +transformer | Show each signal contributes |
| Fusion: logistic vs cross-attention | Justify the simpler head |
| Campaign window sweep (24 / 48 / 72 / 168 h) | Campaign module tuning |
| SIM_THRESHOLD sweep (0.75 / 0.80 / 0.85 / 0.90) | Campaign module tuning |
| Confound-control triad (naive / tld / tld_len) | Methodology headline (already done, §8.4) |
| Boundary normalization on vs off | Prove the train/inference skew fix matters |

### 18.3 Datasets

| Source | Purpose | State |
|---|---|---|
| PhishTank / OpenPhish / URLhaus feeds | Positive labels | Local snapshot, will refresh for aliveness collection |
| Tranco Top-1M | Negative labels | Local snapshot |
| Frozen v2_tld corpus | Model A + transformer training | Frozen with SHA-256 in manifest |
| Live CT stream | Model B fit + fusion multimodal (post-collection) | 895 domains collected; aliveness-matched collection pending |
| Aliveness-matched multimodal set | Fusion measurement | To be collected per §17 |

---

## 19. Cloud Infrastructure Map `[PLANNED]`

Retained from v1 as the target production topology. Current implementation is
local Windows dev only — this is the cutover plan.

| Component | AWS Service | Config |
|---|---|---|
| CT log ingestion | SQS Data Streams | 6 shards, brand-keyword hash partitioning, Enhanced Fan-Out |
| Parse workers | Lambda | 1000 concurrent, Provisioned Concurrency on hot paths |
| Feature store | DynamoDB | On-demand capacity, TTL on stale entries |
| Allowlist cache | ElastiCache Redis | Tranco Top-1M + brand DB |
| Enrichment queue | SQS | Fan-out to DNS / RDAP / ASN workers |
| ML inference | SageMaker Real-Time Endpoint | g4dn.xlarge, micro-batching |
| Campaign module | EventBridge + Lambda | Sliding-window state in ElastiCache |
| Time series | InfluxDB (EC2) | Latency, FPR, alert rate |
| Dashboard | Grafana | Connected to InfluxDB |
| Alert fan-out | SNS | → Slack / PhishTank / MISP |
| Threat intel export | S3 | STIX bundles |

**Target SLA:** CT log entry published → alert fired < 60 seconds e2e.

**MVP fallback (from v1, still relevant):** if cloud deployment is out of
time budget, run the pipeline as a local single-node simulation over recorded
`crt.sh` batches. The methodology contributions (§8, §17) hold regardless.

---

## 20. Novelty Claims vs Prior Work

| Claim | Prior work gap | v2 contribution |
|---|---|---|
| **Confound-controlled phishing corpus with an information-theoretic + AUC-gauge protocol** | Prior work reports metrics on likely-confounded corpora; no measure-and-remove protocol for source-format leakage | First quantified I(label; TLD) + both-ways-matching protocol for a domain-string phishing dataset, with the honest bracket reported |
| **Two-model decorrelated Stage 4B split** | Prior work uses a single classifier or manually engineered fusion; does not deliberately route features to decorrelate | Feature contract enforces disjoint inputs; measured `corr(p_lex, s_infra) = 0.04` on live data |
| **Character-level transformer on *normalized* registrables** | PhishBERT trains on raw URLs / hostnames; format artifact contaminates its labels | Character transformer trained on the frozen v2_tld registrable corpus with matched controls |
| **Aliveness-matched multimodal collection protocol** | Prior fusion papers train and eval on the union of labelled sources without an explicit aliveness gate | Explicit class-blind liveness gate as a precondition of the fusion evaluation set |
| **Percentile-calibrated Isolation Forest explanations** | Anomaly-scoring papers often report σ on power-law features (uncalibrated) | log1p on heavy-tailed features + empirical-percentile explanations |
| **Pre-live cloud-native detection SLA** | Academic papers do offline batch analysis | Real-time AWS pipeline with a measured < 60 s e2e latency target (§19) |

**Claims deliberately NOT made** (prior work covers them or the corpus does
not support them):

- "First ML on CT log domains" (PhishBERT).
- "First phishing detection from CT logs" (multiple papers).
- "Detects subdomain-abuse" — out of scope by construction (§8.5).
- "F1 > 0.88 / AUC > 0.96 on the labelled corpus" — the corpus does not
  honestly support it once confounds are removed. The target is retained for
  the *fused* system only, measured under §17.

---

## 21. Named Limitations

- **L1 — Registrable-only scope.** Model A cannot see subdomain-abuse phishing
  (`paypal.login.evil.com`). Deliberate; §8.5.
- **L2 — Popularity vs. attacker vocabulary residual.** Tranco benign is
  popular / brandable; phishing registrables are attacker-coined. This
  residual is not removed; §8.6.
- **L3 — Fusion metric is unmeasured.** No dataset currently carries labels
  *and* cert/graph features; the aliveness-matched collection is designed but
  not run.
- **L4 — Enrichment aliveness leak in labelled feeds.** Naively enriching the
  labelled corpus would re-import the leak; explicitly gated in §17.
- **L5 — Sync enrichment.** Local implementation is synchronous; the async
  cloud fan-out is planned.
- **L6 — Campaign & pivot stages unbuilt.** They depend on the trained
  transformer's `[CLS]` embeddings, which are gated on the GPU training run.
- **L7 — Threshold + base rate.** Reported component F1/FPR are on 50/50
  held-outs. The deployment threshold is calibrated at the system level on
  reweighted realistic base rates (§18.1).

---

## 22. Remaining Roadmap

| Phase | Deliverable | Blockers |
|---|---|---|
| **Next** — Transformer training | AUC on v2_tld held-out | GPU access (college machine); code + corpus ready |
| **Then** — Aliveness-matched collection | Multimodal labelled set + freeze | Trained transformer (to score `lexical_score`) + network + fresh phishing feed |
| **Then** — Fusion layer + measurement | `fusion_layer.py` (logistic) + fused ROC-AUC / PR-AUC | Aliveness-matched set |
| **Then** — Campaign module | Ablated `SIM_THRESHOLD` + `W`; campaign score wired | Trained `[CLS]` embeddings |
| **Then** — Fast-path & pivot | Alert thresholds calibrated on multimodal set | Fusion metric |
| **Optional / stretch** — Cloud deployment | AWS SQS + Lambda + SageMaker, < 60 s e2e | Time budget; §19 |
| **Docs** — v1 stale-number sweep | Update `model_a_xgboost.md` results section, `stage4b_model_architecture.md` corr number to 0.04 | None |
| **Paper draft** | Workshop paper spine with confound-control study as headline | Trained transformer + fusion metric |

---

## 23. How to Reproduce

Deterministic (seed 42) unless otherwise noted.

### 23.1 Build the frozen v2 corpora + confound gauges

```powershell
python ml/build_model_a_corpus_v2.py
```

Writes `data/processed/model_a_v2_{naive,tld,tld_len}_dataset.csv` +
`model_a_v2_manifest.json` (SHA-256 per file, PSL provenance, filter counts).

### 23.2 Train the Model A triad + ablation

```powershell
python ml/train_model_a.py --data data/processed/model_a_v2_naive_dataset.csv   --tag v2_naive
python ml/train_model_a.py --data data/processed/model_a_v2_tld_dataset.csv     --tag v2_tld
python ml/train_model_a.py --data data/processed/model_a_v2_tld_len_dataset.csv --tag v2_tld_len
python ml/train_model_a.py --data data/processed/model_a_v2_tld_dataset.csv `
    --drop-features "tld_risk_score,tld_category" --tag v2_tld_noTLD
```

Canonical model: `data/models/model_a_v2_tld.*` (loaded by `predict_live.py`).

### 23.3 Fit Model B on the live distribution

```powershell
python ml/model_b_anomaly.py
```

### 23.4 Score live domains end-to-end (registrable-boundary normalized)

```powershell
python ml/predict_live.py
```

Outputs `data/processed/infra_scores.csv` with `domain, registrable, p_lex,
s_infra, infra_score, model_a_reasons, model_b_reasons`.

### 23.5 Train the char-transformer (on the GPU machine)

```powershell
cd models
python train.py
```

Trains on the frozen `model_a_v2_tld_corpus.csv`, reports val AUC per epoch,
saves best-by-val-AUC checkpoint to `best_char_transformer_v2_tld.pt`, then
prints the test AUC labeled against the 0.70 Model A baseline.

### 23.6 Run the aliveness-matched collection (protocol §17)

Pending. Prerequisites in `docs/fusion_measurement_protocol.md` §6; live cert
fetcher already built and smoke-tested.

---

*Document version: v2 (post-confound-control refactor).*
*Supersedes: v1 (June 2026, `~/Downloads/CertSentinel_Architecture.md`).*
*Working branch: `model-a-model-b`.*
