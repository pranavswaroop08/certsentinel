# Confound Control for the Model A Lexical Corpus

**What this documents:** how we turned an inflated, confounded phishing-vs-benign
accuracy (AUC 0.82–0.89) into a *defensible* one (AUC 0.62–0.70) by identifying
and removing two independent confounds — the TLD shortcut and, larger, a
source-format artifact — and how we *measured* each removal rather than asserting
it. Every number below is reproduced from frozen artifacts
(`data/processed/model_a_v2_manifest.json`, `data/models/model_a_v2_*_metrics.json`),
seed 42.

> **One-line result.** Most of the apparent lexical separability between
> PhishTank/OpenPhish/URLhaus phishing and Tranco benign is an artifact of how
> the two sources are *formatted*, not of what the domains *are*. After both
> confounds are removed, the honest registrable-domain-intrinsic signal is
> **AUC 0.62–0.70**.

---

## 1. The problem: two sources, two confounds

Model A learns `p_lex` (phishing probability) from the domain string plus curated
threat-intel lists. Its corpus pairs phishing feeds against Tranco benign. That
pairing carries two confounds a classifier can exploit *without learning
phishing*:

1. **TLD shortcut.** Tranco benign is `.com`/legacy-heavy; phishing spans cheap
   and free TLDs. A model can shortcut "unusual TLD ⇒ phishing."
2. **Source-format artifact (the larger one).** Tranco supplies **bare
   registrable domains** (`google.com`); the phishing feeds supply **full
   URL-derived hostnames** and, in places, concatenated multi-hostname garbage
   (`mail7.sspl.com.auwww.mail7.sspl.com.au…`). So the phishing strings are
   systematically longer and multi-labelled — a property of the *feed*, not the
   *domain*.

Both are the same species of leak: a feature that separates the two **sources**
by preprocessing, masquerading as one that separates the two **classes**.

---

## 2. How large is each confound? (measure, don't assert)

We use two gauges throughout, both on the corpus itself:

- **`I(label; TLD)`** — mutual information between the label and the TLD, in
  bits, reported as a fraction of the label entropy `H(label)=1 bit`. This is
  the TLD confound magnitude.
- **Single-feature AUC of `domain_length` and `char_entropy`** — how well a
  *format* proxy alone separates the classes. High values here mean formatting,
  not content, is doing the work.

### 2.1 The format artifact, isolated

Computed fresh from the raw `domain` field vs. after reducing both classes to
the registrable domain (eSLD):

| single-feature AUC | RAW field | NORMALIZED (eSLD) |
|---|---|---|
| `domain_length` | **0.887** | 0.579 |
| `char_entropy` | 0.855 | 0.577 |
| `char_substitution_count` | 0.658 | 0.525 |

`domain_length` *alone* scores 0.887 on the raw field — higher than the entire
trained Model A. Under normalization every string proxy collapses toward random.
The phishing side averaged 2.95 dot-labels vs. 2.08 benign; 67% of phishing had
≥3 labels vs. 8% of benign. That gap **is** the artifact.

---

## 3. Method: normalize, then match both ways

The fix is the matching discipline applied at two levels.

### 3.1 Normalize both classes to the registrable domain

`ml/build_model_a_corpus_v2.py::to_registrable` — the **same function used at
live inference** (`ml/predict_live.py`), so the string a model trains on is
produced by byte-identical code to the string it later scores.

- Strip scheme/path/port; resolve the registrable via the **Public Suffix List**
  (`tldextract` 5.3.1, **bundled snapshot only**, network fetch disabled for
  reproducibility; snapshot SHA-256 pinned in the manifest).
- **PRIVATE section included, deliberately:** the attacker's unit of control is
  the registrable *under* a private suffix, so `evil.github.io` stays
  `evil.github.io`, while a benign row that *is* a private suffix (`blogspot.com`)
  resolves to nothing and is filtered. This is a conscious choice, not a library
  default.

**Filter pass (single, counted):** from 491,894 raw rows → 485,730 kept,
6,154 no-registrable (IPs / single-label / suffix-only), 10 non-LDH; then 772
cross-class-ambiguous registrables dropped. Result: **335,317 unique
registrables** (285,197 phishing / 50,120 benign).

### 3.2 Match three ways (the "both-ways" protocol)

Matching removes a confound but *also* discards any real signal correlated with
the matched variable — over-matching can push honest AUC *below* the truth. So
we build three corpora and report all three, making the trade-off measurable
rather than hidden:

| mode | matched on | what it isolates |
|---|---|---|
| **naive** | nothing (random balanced) | both confounds left in — the inflated ceiling |
| **tld** | within-TLD | TLD shortcut removed; length left in |
| **tld_len** | within (TLD × SLD-length-bin) | TLD *and* length removed — conservative floor |

All corpora are frozen with per-file SHA-256 in the manifest, so downstream
models (and the transformer) train against a fixed hash or not at all.

---

## 4. Results

### 4.1 Confound gauges per corpus

| corpus | rows | `I(label;TLD)` | `domain_length` AUC | `char_entropy` AUC |
|---|---|---|---|---|
| naive | 100,240 | 0.408 bits (40.8%) | 0.831 | 0.810 |
| tld | 89,332 | **0.000** | 0.705 | 0.672 |
| tld_len | 79,934 | **0.000** | **0.504** | 0.510 |

Within-TLD matching drives `I(label;TLD)` to exactly 0. Adding the length bin
drives the length proxy to 0.504 (random). The gauges confirm each knob does
what it claims.

### 4.2 Trained Model A (XGBoost) on each corpus

| corpus | AUC | F1 | Precision | Recall | `.com`-only AUC | TLD % of gain |
|---|---|---|---|---|---|---|
| naive | 0.851 | 0.749 | 0.842 | 0.675 | 0.740 | 37.0% |
| **tld** | **0.696** | 0.605 | 0.664 | 0.555 | 0.717 | 7.9% |
| tld_len | 0.616 | 0.444 | 0.644 | 0.339 | 0.630 | 8.3% |
| tld, TLD feats ablated | 0.678 | 0.607 | 0.651 | 0.568 | 0.713 | 0.0% |

### 4.3 Reading the table

- **The honest number is a bracket: AUC 0.62–0.70.** `tld` (0.696) is the
  ceiling — length left in, carrying an unresolvable mix of real signal and
  Tranco's short-popular-domain sampling. `tld_len` (0.616) is the conservative
  floor — length neutralized, at the risk of discarding real signal with the
  artifact. **The 0.08 gap between them is the length term itself, now measured
  rather than argued.**
- **The confound was worth ~0.16–0.23 AUC of inflation.** naive 0.851 → tld
  0.696 → tld_len 0.616.
- **TLD carried the naive model, not content.** 37% of gain in naive vs ~8% once
  matched; ablating the TLD features from the matched model costs only
  0.696 → 0.678, confirming they hold little *marginal* signal after matching
  (they contribute mostly through interactions).
- **The stratified `.com`-only check is not immune.** Even holding TLD constant,
  the naive `.com`-only AUC (0.740) exceeds the matched one (0.717) — because the
  format artifact contaminates the `.com` subset too (long URL-ish phishing
  `.com` strings vs short benign `.com`). The v1 predecessor's `.com`-only 0.812,
  which we had once called "the honest number," was itself format-inflated.

---

## 5. Scope consequence (deliberate, and a finding in itself)

Reducing both classes to the registrable is the only way to make Tranco (bare
domains) and the URL feeds (full hostnames) comparable — but it **discards all
subdomain information**. Therefore:

> **Model A trained on this corpus detects *registrable-domain-intrinsic*
> phishing signal only** — typosquats, DGA-ish SLDs, risky TLDs. It cannot see
> subdomain-abuse (`paypal.login.evil.com`), because there is no benign
> subdomain data to match against (Tranco has none). Subdomain-abuse detection
> is a *different model* with a full-hostname corpus, which this dataset cannot
> supply.

Naming this precisely is what lets the triad make an honest claim.

---

## 6. Residual confounds we cannot remove here

- **Popularity vs. attacker vocabulary.** Tranco benign is popular, brandable,
  memorable strings; phishing registrables are whatever attackers coined (often
  random/hyphenated). "Registrable randomness" may be genuine phishing signal
  *or* a popularity-sampling difference — the two are entangled without a
  popularity-matched benign source. Any model (including the char-transformer)
  that beats the 0.62–0.70 bracket should be checked against this before the gain
  is believed.
- **Feed formatting we didn't catch.** We filtered concatenated-hostname garbage,
  but the feeds may carry subtler per-source lexical tells (encoding, casing
  conventions) not captured by length/TLD.

---

## 7. What this buys the downstream system

- Model A is a **weak-but-clean component** (AUC ~0.70), not a standalone
  detector. Its value is being a *decorrelated* input to fusion
  (`corr(p_lex, s_infra) ≈ 0.04` on live data).
- It correctly reframes the char-transformer's job: **not** "beat 0.82" (a fake
  target that measured preprocessing) but "does character-sequence structure over
  the *normalized* registrable recover signal the bag-of-features cannot?" That
  question is now asked against a frozen, de-confounded corpus.
- It tells the system-level story honestly: if the lexical track is capped near
  0.70, the detection power the system needs (F1 > 0.88, AUC > 0.96) must come
  from **infrastructure** (Model B cert/graph) and **fusion**, not from squeezing
  the domain string harder.

---

## 8. Reproduce

```bash
python ml/build_model_a_corpus_v2.py            # builds naive/tld/tld_len + freezes manifest
python ml/train_model_a.py --data data/processed/model_a_v2_naive_dataset.csv   --tag v2_naive
python ml/train_model_a.py --data data/processed/model_a_v2_tld_dataset.csv     --tag v2_tld
python ml/train_model_a.py --data data/processed/model_a_v2_tld_len_dataset.csv --tag v2_tld_len
python ml/train_model_a.py --data data/processed/model_a_v2_tld_dataset.csv \
       --drop-features "tld_risk_score,tld_category" --tag v2_tld_noTLD
```

All deterministic (seed 42). The manifest records filter counts, per-corpus
SHA-256, and the pinned PSL snapshot hash so the frozen corpora are verifiable.
