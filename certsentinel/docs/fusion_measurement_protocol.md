# Stage 7 Fusion — Measurement Protocol (aliveness-matched multimodal set)

**Purpose.** Define how to build the one dataset the fused system can honestly be
measured on: labeled domains carrying **all three signals** — the domain string
(for the char-transformer `lexical_score` and Model A `p_lex`) *and* live
cert/graph features (for Model B `s_infra`). No current dataset has both; this
protocol produces it.

**Status.** Design spec. Collection runs on a GPU/network-capable machine (not
the dev laptop). Nothing here needs the transformer to be trained first.

---

## 1. Why the naive versions fail

- **v2 labeled corpus** has labels + domain strings but **no cert/graph** → can't
  produce `s_infra`.
- **Live CT stream** (`ct_live_features.csv`) has cert/graph but **no labels**;
  cross-referencing it to the feeds yields only **34/490 labelable** (10 phishing,
  24 benign) — no statistical power.
- **Naively enriching the labeled feeds** re-introduces the **aliveness leak**:
  `enrichment.py` returns empty nameservers / no `creation_date` / no ASN when a
  domain fails to resolve. PhishTank/URLhaus phishing is frequently **dead**, so
  Model B would separate classes on "does it resolve," not on infrastructure
  maliciousness. This is the same species of confound as the string-format
  artifact — a preprocessing/collection property masquerading as class signal.

---

## 2. The core principle: match on aliveness

> Both classes must be **alive at collection time**, gated identically, so that
> "is it alive" carries **zero** class information — exactly as within-TLD
> matching drove `I(label;TLD)` to 0 and length-binning drove the length proxy
> to AUC 0.5.

Concretely: a domain enters the set **only if** it passes the *same* liveness
gate for both classes. Dead domains are dropped from *both* classes, not
silently degraded into distinctive feature values.

---

## 3. Collection procedure

### 3.1 Candidates (freshness matters)
- **Phishing (label 1):** *recent* OpenPhish / URLhaus entries (last few days), so
  a meaningful fraction is still live. Do **not** use stale PhishTank dumps — they
  are mostly dead and would fail the gate en masse, shrinking the phishing side.
- **Benign (label 0):** Tranco top-N (sample beyond the head to avoid only-giants
  bias), plus optionally mid-rank domains to widen the infrastructure diversity.
- Reduce both to the registrable via `to_registrable` (same normalization as
  Model A) and dedup; drop cross-class ambiguous.

### 3.2 The liveness gate (applied identically to both classes)
For each candidate, in order, with fixed timeouts:
1. **DNS resolves** — at least one A/AAAA record (reuse `enrichment.get_dns_info`).
2. **TLS cert retrievable** — a live handshake returns a parseable X.509 (the
   `parsing/` x509 live path; verify it exists and works — see §6).
3. Keep the domain **iff both succeed.** Log the drop reason for both classes so
   the gate's pass-rate per class is auditable.

> If the phishing pass-rate is much lower than benign (expected), that is fine —
> we keep only the survivors of *both*, so the surviving sets are aliveness-
> matched by construction. Record the pass-rates; they belong in the paper.

### 3.3 Feature extraction (all three signals, one row per domain)
For each surviving domain:
- **Lexical:** the registrable string → `build_model_a_features` (Model A) and raw
  chars (transformer). Already deterministic, no network.
- **Cert:** parse the live X.509 → issuer, validity_days, san_count, wildcard, etc.
- **Graph/infra:** `extract_live_features.py` with enrichment **ON** → ns_degree,
  shared_ip_count, ASN, cert-reuse, component size (the Model B inputs).
- **Label:** from source membership (1 phishing / 0 benign).
- Emit the 38-column FeatureVector schema + `label`.

### 3.4 Target size (for statistical power)
Aim for **≥ 400–500 phishing survivors** and a comparable-or-larger benign set.
Rationale: measuring F1 ≈ 0.88 with a ±0.03 CI needs a few hundred positives.
Because phishing pass-rate is low, over-provision candidates (collect several
thousand recent phishing URLs to net a few hundred live ones).

---

## 4. Verify the match worked (measure, don't assume)

Reuse the confound-study gauge discipline on the collected set:
- **Aliveness proxy AUC → ~0.5.** By construction everything is alive, so any
  residual "freshness" proxy (e.g. `domain_age_hours`, `hours_since_issuance`)
  should be checked: if it still separates classes strongly, freshness (not
  aliveness) is a *new* confound to bin on, the same way we binned length.
- **Per-class gate pass-rates recorded.** These quantify survivorship and go in
  the limitations section.
- **`I(label; TLD)` on the collected set** — if it's high, apply within-TLD
  matching here too before measuring fusion, so we don't re-import the TLD
  shortcut through the infra side.

---

## 5. How fusion is then measured

On the aliveness-matched multimodal set:
1. **Compute the three scores** per domain: `lexical_score` (transformer),
   `p_lex` (Model A), `s_infra` (Model B).
2. **Split** into calibration / held-out (stratified, seed 42). Model A and the
   transformer were trained on the v2 corpus — ensure **no registrable overlap**
   between their training data and this measurement set (dedup against the frozen
   corpora) so fusion isn't measured on memorized rows.
3. **Calibrate fusion weights** on the calibration split only
   (`final = w_lex·lexical + w_A·p_lex + w_infra·s_infra`, weights ≥ 0, sum 1;
   grid or logistic meta-learner).
4. **Report on held-out:** ROC-AUC **and PR-AUC** (PR matters under imbalance),
   F1 at the calibrated threshold, and precision at a **deployment-realistic base
   rate** (reweight the benign side to ~99% to show real-world precision, not the
   balanced-set illusion — the base-rate caveat from the Model A analysis).
5. **Ablations:** each signal alone vs. pairs vs. all three, to show fusion adds
   value and the signals are complementary (`corr` matrix of the three scores).

---

## 6. Prerequisites to verify before collecting (tomorrow, quick)

- [x] A working **live X.509 fetch+parse** path — **built and verified**:
      `parsing/live_cert.py::fetch_live_cert_der` (non-verifying TLS, SNI,
      timeout-bounded) → `x509_parser.parse_certificate`. Smoke-tested on a live
      host (returns issuer/validity/SAN) and a dead host (`alive=False`, no hang).
      `probe(host).alive` is the class-blind liveness gate for §3.2.
- [ ] `extract_live_features.py` runs end-to-end with enrichment ON on a small
      custom input list (not just the CT stream) — `--limit 50` smoke test.
- [ ] A recent phishing feed source wired (OpenPhish/URLhaus **online** feed, not
      a stale local CSV).
- [ ] Rate-limit / politeness on the TLS + RDAP calls (don't hammer hosts).

---

## 7. What this set does and doesn't license

- **Does:** a single, defensible fused F1/AUC at a stated base rate, with each
  confound (aliveness, TLD, format) measured-and-controlled.
- **Doesn't:** generalize beyond "domains alive at collection with a fetchable
  cert." Freshly-alive phishing is a specific slice; long-dormant or cert-less
  phishing is out of scope — state this plainly, as with the registrable-only
  scope of Model A.

---

## 8. Output artifact

`data/processed/fusion_eval_multimodal.csv` — one row per surviving domain:
`domain, registrable, label, <38 FeatureVector cols>`, plus a companion
`fusion_eval_manifest.json` recording candidate counts, per-class gate
pass-rates, timeouts, feed snapshot dates, and seed — frozen the same way the
Model A v2 corpus is, so the fused number is reproducible.
