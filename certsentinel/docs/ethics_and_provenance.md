# Ethics and Data Provenance

This document is the source material for the paper's Ethics / Provenance section
(a hard requirement at security venues). Every claim below is grounded in the
code path that produces the corresponding data. Licenses and terms should be
re-verified against each source's current published terms at submission time —
feed operators change terms, and the statements here reflect terms as understood
during the study (July 2026).

---

## 1. Data sources, roles, and licensing

| Source | Role in study | Access | Terms / license (as understood) | Compliance basis |
|---|---|---|---|---|
| **Certificate Transparency logs** (Google Argon/Xenon, Cloudflare Nimbus) | Live-stream domain candidates; certificate features | Public `get-entries` RFC 6962 API, read-only | Public append-only logs; reading is the intended, documented use | Reading public logs; no auth, no writes |
| **OpenPhish** community feed | Phishing-labelled candidates (training corpora + fusion eval) | `openphish.com/feed.txt`, HTTPS GET | Free community feed; free tier is **non-commercial / research** use | Academic, non-commercial |
| **URLhaus** (abuse.ch) | Phishing/malware-host-labelled candidates | `urlhaus.abuse.ch/downloads/…`, HTTPS GET | Data published under **CC0** (public domain dedication) | CC0 permits research use |
| **Phishing.Database** (github.com/mitchellkrogza) | Independent cross-check oracle ONLY (§ label_alerts `--crosscheck`); never used for training | Raw GitHub HTTPS GET | Open-source aggregate of public feeds (PhishTank/OpenPhish/etc.) | Read-only, non-redistributed |
| **VirusTotal** v3 API | Independent alert-labelling oracle | `virustotal.com/api/v3/domains/{d}` with per-user key | **Free public API: explicitly not for commercial products/services**; academic research permitted | Non-commercial research; rate + daily quota respected (16 s spacing, ≤500/day) |
| **Tranco** list | Benign candidates (aliveness-matched control) | `tranco-list.eu/top-1m.csv.zip` | Research-oriented top-list, free for research; citable permanent list ID (Le Pochat et al., NDSS 2019) | Academic; cite the list ID used |
| **Cisco Umbrella** top-1m | Benign candidate fallback if Tranco unavailable | `s3-…/umbrella-static/top-1m.csv.zip` | Publicly downloadable top-list | Read-only public data |

Notes for the writeup:
- **No raw phishing list is redistributed.** We store derived per-domain feature
  vectors plus the domain string (which is itself already public in CT). The
  released artifacts are corpora of `(registrable, label, features)`, not
  verbatim copies of any vendor feed.
- **Benign labels are top-list membership, not a certification of safety.** Stated
  as a limitation, not an ethical issue.
- Cite Tranco by its **permanent list ID** for reproducibility, not "top-1M on
  date X".

---

## 2. Interaction with live (potentially malicious) infrastructure

The aliveness-matching protocol probes candidate domains — some of which are live
phishing hosts — to decide class-blind whether each is reachable at collection
time. The interaction is deliberately minimal and is worth stating precisely, as
reviewers scrutinise any contact with malicious infrastructure:

- **The liveness gate performs exactly one TLS handshake per unique host on port
  443** (`parsing/live_cert.py::fetch_live_cert_der`): open a TCP connection,
  complete the TLS handshake, read the **leaf certificate** (`getpeercert`), close.
- **No application-layer data is ever sent.** No HTTP request, no path/query, no
  form submission, no credentials, no payloads. We never fetch page content.
- The certificate we read is **already public** — the same object the domain
  published to Certificate Transparency logs.
- Fixed **5 s timeout**, one connection per unique host (hosts are deduplicated),
  bounded worker pool. No retries-to-exhaustion, no port scanning, no
  vulnerability probing, no crawling.
- Enrichment (RDAP / DNS / ASN) queries **third-party registries and resolvers**
  about the domain, not the phishing host itself; these are standard WHOIS/DNS
  lookups of public records.

This is passive, single-handshake reachability measurement of public
certificates — the lowest-impact interaction that still establishes liveness. We
do not interact with any content a victim would see, and we take no action that
could damage, overload, or alter the probed host.

---

## 3. Human subjects, personal data, and IRB position

- **No human subjects.** The unit of study is a domain string and its
  certificate/graph features; no person is enrolled, surveyed, or tracked.
- **No PII is collected or stored beyond already-public data.** Domains are public
  by construction (they appear in CT logs). A small number of alerted domains
  embed what look like personal names (e.g. `firstname-lastname.workers.dev`);
  we neither de-anonymise, profile, nor contact any individual, and we classify
  the domain string, not a person.
- **IRB position:** the work uses only public data (CT logs, public blocklists,
  public top-lists) and involves no human-subjects research, so it is expected to
  be IRB-exempt / not-human-subjects-research. Confirm the specific determination
  with the host institution's board before submission and state it explicitly.

---

## 4. VirusTotal and third-party query disclosure

- We submit **domain names only** (already public in CT) to VirusTotal to retrieve
  aggregate engine verdicts. No user data, page content, or sample is uploaded.
- The **API key is read from an environment variable and never written to disk,
  logged, or committed** (`ml/label_alerts.py`). It is transmitted only in the
  request header over HTTPS.
- We respect the free-tier rate (4/min → 16 s spacing) and daily quota (≤500),
  and use the results strictly for **non-commercial research** labelling, per the
  free public API terms.

---

## 5. Dual-use, harm, and responsible-disclosure posture

- **Defensive purpose.** The system detects phishing; its intended use is
  protective. The paper's central contribution is *methodological* — exposing
  how dataset construction inflates phishing-detector evaluations — which
  strengthens defensive evaluation practice rather than enabling attacks.
- **Misuse surface is low.** The confound findings help build *fairer benchmarks*,
  not more evasive phishing. The homoglyph analysis uses synthetic inputs and
  discloses a known attack class, not a novel one.
- **No vendor vulnerability is disclosed.** The critique targets a community
  methodology (naive benign/phishing sampling), not a specific product defect, so
  no coordinated vulnerability disclosure applies.
- **Against overclaiming.** We deliberately report the live deployment result
  honestly (§ deployment analysis: 1/104 VT-confirmed, base-rate precision
  ceiling, score fails to separate benign infrastructure) rather than presenting
  a deployable detector. Publishing an inflated "ready to deploy" claim would be
  the greater ethical risk.

---

## 6. Reproducibility and honest reporting

- Corpora are built by frozen scripts with pinned seeds and a manifest recording
  feed snapshot dates, counts, timeouts, and SHA-256 hashes
  (`data/processed/*_manifest.json`).
- Headline numbers are reported with **bootstrap 95% confidence intervals** and
  paired-delta significance tests, not point estimates.
- Known confounds (residual TLD mutual information, freshness AUC) are **measured
  and reported alongside** the headline, not omitted.
- Negative and null results (feed cross-check 0/104; architecture parity between
  our transformer and a simple CNN once data is honest) are reported rather than
  suppressed.

---

## Checklist for the paper's Ethics section

- [ ] Data sources enumerated with licenses/terms (§1)
- [ ] Non-commercial research compliance for OpenPhish + VirusTotal stated (§1, §4)
- [ ] Tranco cited by permanent list ID (§1)
- [ ] Live-infrastructure interaction disclosed as single passive TLS handshake, no payloads (§2)
- [ ] CT logs framed as public, read-only (§1)
- [ ] IRB / human-subjects determination confirmed with institution and stated (§3)
- [ ] API-key handling (env var, never stored) disclosed (§4)
- [ ] Dual-use / no-overclaim posture stated (§5)
- [ ] CIs, confound gauges, and null results reported (§6)
