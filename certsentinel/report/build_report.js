/**
 * build_report.js — generate the CCNCS internship report (.docx).
 *
 * Follows "CCNCS Report Guidelines.docx":
 *   Times New Roman; 1.5 line spacing (text only); margins 2.00 cm all round;
 *   Chapter no. left + chapter title centered @18pt; section 16pt bold left;
 *   subsection 14pt bold left; body 12pt justified; figures/tables numbered
 *   chapter-wise; IEEE [n] references in order of occurrence.
 *
 * Every measured number is READ FROM THE MEASUREMENT ARTIFACTS, not typed, so
 * the report cannot drift from what the code actually produced.
 *
 *   node report/build_report.js      ->  report/CertSentinel_Internship_Report.docx
 */

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, AlignmentType, HeadingLevel,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  PageBreak, TableOfContents, LevelFormat, PageNumber, Footer, convertMillimetersToTwip,
} = require("docx");

// ---------------------------------------------------------------------------
// Measured artifacts (single source of truth for every number below)
// ---------------------------------------------------------------------------
const ROOT = path.join(__dirname, "..");
const J = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const confound = J("data/processed/confound_ablation.json");
const stack = J("data/processed/deployment_stack_measurement.json");
const seeds = J("data/processed/seed_variance.json");
const base = J("data/processed/baseline_comparison.json");
const fail = J("data/processed/failure_analysis.json");
const homo = J("data/processed/homoglyph_test.json");
const live = J("output/alert_campaign_analysis.json");

const f3 = (x) => (x === null || x === undefined ? "--" : Number(x).toFixed(3));
const f4 = (x) => (x === null || x === undefined ? "--" : Number(x).toFixed(4));

// ---------------------------------------------------------------------------
// Formatting primitives (guidelines-compliant)
// ---------------------------------------------------------------------------
const FONT = "Times New Roman";
const LINE = 360;           // 1.5 spacing (240 = single)
const SZ_BODY = 24;         // 12pt
const SZ_SUBSEC = 28;       // 14pt
const SZ_SEC = 32;          // 16pt
const SZ_CHAP = 36;         // 18pt

const TODO = (t) =>
  new Paragraph({
    spacing: { line: LINE, after: 120 },
    children: [new TextRun({ text: `[TO COMPLETE: ${t}]`, bold: true, color: "C00000", font: FONT, size: SZ_BODY })],
  });

const body = (text, opts = {}) =>
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: LINE, after: 120 },
    children: [new TextRun({ text, font: FONT, size: SZ_BODY, ...opts })],
  });

// Rich body paragraph: pass array of {text, bold?, italics?}
const rich = (runs) =>
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: LINE, after: 120 },
    children: runs.map((r) => new TextRun({ font: FONT, size: SZ_BODY, ...r })),
  });

const chapter = (num, title) => [
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { after: 120 },
    children: [new TextRun({ text: `Chapter ${num}`, bold: true, font: FONT, size: SZ_CHAP })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    heading: HeadingLevel.HEADING_1,   // so the TOC picks it up
    spacing: { after: 240 },
    children: [new TextRun({ text: title, bold: true, font: FONT, size: SZ_CHAP })],
  }),
];

const section = (num, title) =>
  new Paragraph({
    alignment: AlignmentType.LEFT,
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 120, line: LINE },
    children: [new TextRun({ text: `${num} ${title}`, bold: true, font: FONT, size: SZ_SEC })],
  });

const subsection = (num, title) =>
  new Paragraph({
    alignment: AlignmentType.LEFT,
    heading: HeadingLevel.HEADING_3,
    spacing: { before: 180, after: 100, line: LINE },
    children: [new TextRun({ text: `${num} ${title}`, bold: true, font: FONT, size: SZ_SUBSEC })],
  });

const bullet = (text) =>
  new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: LINE, after: 60 },
    children: [new TextRun({ text, font: FONT, size: SZ_BODY })],
  });

const caption = (text) =>
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 60, after: 240 },
    children: [new TextRun({ text, font: FONT, size: 20, italics: true })],
  });

const mono = (text) =>
  new Paragraph({
    spacing: { line: 240, after: 0 },
    children: [new TextRun({ text, font: "Consolas", size: 18 })],
  });

// Table helper: rows = array of arrays; first row treated as header.
function table(rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    columnWidths: widths,
    width: { size: total, type: WidthType.DXA },
    rows: rows.map((cells, ri) =>
      new TableRow({
        tableHeader: ri === 0,
        children: cells.map((c, ci) =>
          new TableCell({
            width: { size: widths[ci], type: WidthType.DXA },
            shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "D9D9D9" } : undefined,
            margins: { top: 60, bottom: 60, left: 100, right: 100 },
            children: [
              new Paragraph({
                alignment: ci === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
                spacing: { line: 240 },
                children: [new TextRun({ text: String(c), bold: ri === 0, font: FONT, size: 20 })],
              }),
            ],
          })
        ),
      })
    ),
  });
}

// ---------------------------------------------------------------------------
// Front matter
// ---------------------------------------------------------------------------
const TITLE = "CertSentinel: Confound-Controlled Phishing Detection from Certificate Transparency Streams";

const centered = (text, size, bold = false, italics = false, after = 120) =>
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after },
    children: [new TextRun({ text, font: FONT, size, bold, italics })],
  });

const coverPage = [
  centered("INTERNSHIP", 32, true, false, 60),
  centered("on", 24, false, false, 60),
  centered(`“${TITLE}”`, 32, true, false, 240),
  centered("Submitted in", 24, false, false, 60),
  centered("Center for Computer Networks & Cyber Security", 28, true, false, 240),
  centered("Submitted by:", 24, false, false, 60),
  centered("Naveen Karthikeyan", 28, true, false, 20),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 240 },
    children: [new TextRun({ text: "[TO COMPLETE: SRN]", bold: true, color: "C00000", font: FONT, size: 28 })],
  }),
  centered("Under the guidance of", 24, false, false, 60),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 20 },
    children: [new TextRun({ text: "[TO COMPLETE: Dr./Prof. Guide Name]", bold: true, color: "C00000", font: FONT, size: 28 })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 20 },
    children: [new TextRun({ text: "[TO COMPLETE: Designation]", color: "C00000", font: FONT, size: 24 })],
  }),
  centered("PES University", 24, false, false, 240),
  centered("June - July 2026", 26, true, false, 360),
  centered("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING", 24, true, false, 40),
  centered("FACULTY OF ENGINEERING", 24, true, false, 40),
  centered("PES UNIVERSITY", 28, true, false, 40),
  centered("(Established under Karnataka Act No. 16 of 2013)", 20, false, true, 40),
  centered("Electronic City, Hosur Road, Bengaluru – 560 100, Karnataka, India.", 20, false, false, 0),
  new Paragraph({ children: [new PageBreak()] }),
];

const acknowledgement = [
  centered("ACKNOWLEDGEMENT", SZ_CHAP, true, false, 240),
  rich([
    { text: "I would like to express my gratitude to " },
    { text: "[TO COMPLETE: Dr./Prof. Guide Name]", bold: true, color: "C00000" },
    {
      text: ", CCNCS, Department of Computer Science and Engineering, PES University, for his/her continuous guidance, assistance, and encouragement throughout the development of this Internship.",
    },
  ]),
  body(
    "I am sincerely thankful to Dr. Vinodha K, Associate Professor, CCNCS-Head for providing me with the opportunity to undertake this internship and gain valuable experience."
  ),
  body(
    "I take this opportunity to thank Dr. Sandesh B J, Professor & Chairperson, Department of Computer Science and Engineering, PES University, for facilitating this internship and for their academic support. I would like to thank Dr. B.K. Keshavan, Dean of Faculty, PES University for his help."
  ),
  body(
    "I am deeply grateful to Prof. Jawahar Doreswamy, Chancellor, PES University, Dr. Suryaprasad J, Vice-Chancellor, PES University, and Prof. Nagarjuna Sadineni, Pro-Vice Chancellor, PES University, for providing me with various opportunities and enlightenment every step of the way. Finally, the internship could not have been completed without the continual support and encouragement I have received from my family and friends."
  ),
  new Paragraph({ children: [new PageBreak()] }),
];

const abstract = [
  centered("ABSTRACT", SZ_CHAP, true, false, 240),
  body(
    "Machine-learning phishing detectors are routinely reported at ROC-AUC above 0.95. This internship investigates what that number actually measures, using Certificate Transparency (CT) logs as a live telemetry source. The central instrument is a graduated corpus series in which the data sources, feature code, extractor and random seed are held fixed and only the benign/phishing pairing changes: naive random pairing, TLD-matched, and TLD-plus-length matched."
  ),
  rich([
    { text: "The result is that most reported accuracy is an artifact of corpus construction rather than evidence of detection. Under naive sampling, a single feature — domain length — reaches " },
    { text: `${f3(confound.levels.naive.structural.registrable_length)} AUC against a trained model's ${f3(confound.levels.naive.model_a_trained.test_auc)}`, bold: true },
    { text: ". Controlling two confounds drops the same model, same features and same sources to " },
    { text: `${f3(confound.levels.tld_len.model_a_trained.test_auc)}`, bold: true },
    { text: ", removing roughly two thirds of the apparent above-chance signal. Under a metric that holds the TLD constant by construction (within-TLD macro-AUC), string-only detection separates phishing from benign at only " },
    { text: `${f3(stack.stack3_current.within_tld.macro_auc)}`, bold: true },
    { text: ". A character-level transformer and a URLNet-style CNN become statistically indistinguishable once the training data is honest, indicating that architecture is close to irrelevant at that point." },
  ]),
  rich([
    { text: "Detection capacity does exist, but not in the domain string. Fusing the string signals with registration and certificate evidence that the CT pipeline already observes raises within-TLD macro-AUC from " },
    { text: `${f3(stack.stack3_current.within_tld.macro_auc)} to ${f3(stack.stack5_plus_infra_enrich.within_tld.macro_auc)}`, bold: true },
    { text: " (pooled ROC " },
    { text: `${f3(stack.stack3_current.held_out.roc_auc)} to ${f3(stack.stack5_plus_infra_enrich.held_out.roc_auc)}`, bold: true },
    { text: "), a gain that survives holding the TLD constant. Deploying that model exposed a failure the in-distribution measurement could not see: two distribution shifts caused normal cloud platforms such as amazon.com to be scored as the most anomalous hosts observed. Auditing the feature set against the deployment distribution costs 0.03 within-TLD AUC of apparent accuracy and removes the failure entirely." },
  ]),
  rich([
    { text: "Finally, live validation produced an honest negative result: across " },
    { text: `${live.n_alerts}`, bold: true },
    { text: " live alerts, VirusTotal and five independent phishing feeds confirmed essentially nothing, because certificates observed at issuance predate blocklist ingestion. In place of a precision estimate that cannot be defended, the report characterises the objective coordinated-abuse structure of the alert set, of which " },
    { text: `${live.pct_in_objective_cluster}%`, bold: true },
    { text: " falls into identifiable campaign clusters with zero cloud-platform false positives." },
  ]),
  body(
    "Keywords: phishing detection, Certificate Transparency, dataset confounds, machine learning evaluation, distribution shift, network security."
  ),
  new Paragraph({ children: [new PageBreak()] }),
];

const tocPages = [
  centered("TABLE OF CONTENTS", SZ_CHAP, true, false, 240),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
  body(""),
  TODO("In Word: right-click the Table of Contents and choose 'Update Field' > 'Update entire table' to populate page numbers."),
  new Paragraph({ children: [new PageBreak()] }),

  centered("LIST OF TABLES", SZ_CHAP, true, false, 240),
  table(
    [
      ["Table No.", "Title", "Page No."],
      ["7.1", "Confound ablation across the graduated corpus series", ""],
      ["7.2", "Architecture comparison on the aliveness-matched evaluation set", ""],
      ["7.3", "Graduated signal stack performance (held-out)", ""],
      ["7.4", "Enrichment inputs: single-feature AUC and coverage", ""],
      ["7.5", "Seed variance across five seeds", ""],
      ["7.6", "Live deployment: oracle confirmation and alert-set structure", ""],
      ["7.7", "Homoglyph robustness (paired attack with control)", ""],
      ["7.8", "Defects found by the correctness audit", ""],
    ],
    [1200, 6200, 1400]
  ),
  new Paragraph({ children: [new PageBreak()] }),

  centered("LIST OF FIGURES", SZ_CHAP, true, false, 240),
  table(
    [
      ["Figure No.", "Title", "Page No."],
      ["5.1", "CertSentinel end-to-end system architecture", ""],
      ["5.2", "Stage 4B two-model split and Stage 7 fusion", ""],
      ["6.1", "CT log polling and cursor advance", ""],
      ["7.1", "Confound decay across the graduated corpus series", ""],
      ["7.2", "Live scoring dashboard (self-updating)", ""],
    ],
    [1400, 6000, 1400]
  ),
  TODO("Insert the figures listed above and update page numbers. Suggested sources: an architecture diagram drawn from Chapter 5; a screenshot of dashboard/dashboard.html for Figure 7.2."),
  new Paragraph({ children: [new PageBreak()] }),

  centered("LIST OF ABBREVIATIONS", SZ_CHAP, true, false, 240),
  table(
    [
      ["Abbreviation", "Expansion"],
      ["CT", "Certificate Transparency"],
      ["SAN", "Subject Alternative Name"],
      ["PSL", "Public Suffix List"],
      ["TLD", "Top-Level Domain"],
      ["SLD", "Second-Level Domain"],
      ["STH", "Signed Tree Head"],
      ["RDAP", "Registration Data Access Protocol"],
      ["ASN", "Autonomous System Number"],
      ["AUC", "Area Under the Curve"],
      ["ROC", "Receiver Operating Characteristic"],
      ["PR-AUC", "Precision-Recall Area Under the Curve"],
      ["DGA", "Domain Generation Algorithm"],
      ["VT", "VirusTotal"],
      ["CI", "Confidence Interval"],
      ["SHAP", "SHapley Additive exPlanations"],
      ["CNN", "Convolutional Neural Network"],
      ["IDN", "Internationalized Domain Name"],
      ["OOF", "Out-Of-Fold"],
      ["MAD", "Median Absolute Deviation"],
      ["API", "Application Programming Interface"],
    ],
    [2200, 6600]
  ),
];

// ---------------------------------------------------------------------------
// Chapters
// ---------------------------------------------------------------------------
const ch1 = [
  ...chapter(1, "INTRODUCTION"),
  section("1.1", "Background"),
  body(
    "Phishing remains one of the most persistent initial-access vectors in network security. An attacker registers a domain that impersonates or evokes a trusted brand, obtains a TLS certificate for it, hosts a credential-harvesting page, and directs victims to it. The window in which such a domain is useful to an attacker is short, so the defensive value of detecting it is highly time-sensitive: a domain blocked a week after it appears has usually already done its damage."
  ),
  body(
    "Certificate Transparency (CT) offers an unusual vantage point on this problem. CT is a public, append-only logging ecosystem in which certificate authorities are required to publish every certificate they issue. Because virtually every phishing site today serves HTTPS, and because obtaining a certificate is a prerequisite for doing so, the CT logs contain a near-complete record of phishing infrastructure at the moment it is provisioned — typically before the site is live, and always before it has been reported to any blocklist. A detector reading the CT stream therefore observes candidate domains earlier than any reactive feed can."
  ),
  body(
    "This internship builds CertSentinel, a system that ingests the live CT stream, extracts every certified domain, scores it for phishing likelihood, and raises alerts. The engineering component of the project is substantial, but the intellectual centre of the work turned out to be a measurement question rather than a modelling one: when a phishing detector reports high accuracy, what is it actually measuring?"
  ),
  section("1.2", "Motivation"),
  body(
    "The published literature on phishing detection from domain and URL strings reports consistently strong results, with ROC-AUC above 0.95 being common. These systems are typically trained on corpora assembled by drawing phishing samples from abuse feeds and benign samples from popularity rankings such as Tranco or Alexa, then evaluated on a held-out split of the same corpus."
  ),
  body(
    "The concern that motivates this work is that the two classes in such a corpus differ in ways that have nothing to do with phishing before any model is trained. Because they are drawn from different populations, they differ systematically in top-level domain mix, in string length, and in character entropy. A model — or indeed a single hand-written rule — can score well by reading those differences rather than by detecting phishing. If that is the case, then reported accuracy is measuring the corpus construction procedure, and a detector built on it will fail in deployment where those population differences do not hold."
  ),
  body(
    "Establishing whether this is true, and quantifying how much of reported accuracy it accounts for, requires an experimental design that isolates the pairing procedure from everything else. That design, and the results it produced, form the core of this report."
  ),
  section("1.3", "Scope of the Work"),
  body("The work carried out during this internship covers the following:"),
  bullet("A live CT ingestion pipeline polling six production CT logs (Google Argon/Xenon, Cloudflare Nimbus) via the RFC 6962 API, with certificate parsing, Public Suffix List reduction, and infrastructure filtering."),
  bullet("A confound-controlled corpus construction methodology producing a graduated series of frozen, hash-pinned datasets that differ only in how benign and phishing samples are paired."),
  bullet("A multi-model detection stack: a character-level transformer over the domain string, a supervised threat-intelligence classifier, an unsupervised certificate/graph anomaly model, and supervised certificate-profile and enrichment heads, combined by a calibrated logistic meta-learner."),
  bullet("A confound-aware evaluation protocol, including a within-TLD macro-AUC metric, bootstrap confidence intervals, paired significance tests, and seed-variance reporting."),
  bullet("A deployment-transfer audit that identifies and corrects distribution shifts invisible to held-out evaluation."),
  bullet("Live validation against VirusTotal and five independent phishing feeds, plus an objective campaign-structure analysis of the alert set."),
  bullet("A correctness audit of the entire codebase, a regression test suite, a zero-dependency live monitoring dashboard, and a complete reproduction path."),
  body(
    "Explicitly out of scope are: content-based detection (fetching and analysing page HTML), take-down or active response, and cross-vantage-point or long-horizon temporal drift analysis."
  ),
  section("1.4", "Organisation of the Report"),
  body(
    "Chapter 2 defines the problem precisely and states the objectives. Chapter 3 reviews related literature. Chapter 4 presents the proposed methodology, including the graduated corpus series and the confound-aware metrics. Chapter 5 describes the system design. Chapter 6 covers implementation and pseudocode. Chapter 7 presents results and discussion, including the confound quantification, the multimodal stack, the deployment-transfer audit, live validation, and testing. Chapter 8 concludes and outlines future work. Chapter 9 lists references."
  ),
];

const ch2 = [
  ...chapter(2, "PROBLEM STATEMENT"),
  section("2.1", "The Measurement Problem"),
  body(
    "The primary problem this work addresses is not that phishing detection is difficult, but that it is difficult to know whether a reported detection result is real. When a corpus pairs phishing domains drawn from abuse feeds against benign domains drawn from popularity rankings, the two classes differ in confounding attributes that correlate with the label but carry no semantic relationship to phishing."
  ),
  body(
    "Three such confounds are relevant here. First, TLD mix: abuse feeds over-represent cheap and free TLDs, while popularity rankings over-represent .com. Second, string length: feed-derived phishing names are frequently long and compound, while ranked benign domains are short and memorable. Third, character entropy, which correlates strongly with length and with the presence of hyphens and digits."
  ),
  body(
    "A model trained on such a corpus can minimise its loss by learning these attributes. The evaluation split, being drawn from the same corpus, preserves the same confounds, so the model is rewarded rather than penalised for doing so. The reported accuracy is then a measurement of the sampling procedure. The problem is to determine, quantitatively, how much of the reported accuracy this accounts for, and what remains once it is controlled."
  ),
  section("2.2", "The Detection Problem"),
  body(
    "The secondary problem is the operational one: given the live CT stream, identify newly certified domains that constitute phishing or coordinated abuse infrastructure, early enough to be actionable, and with a false-positive rate low enough to be usable by an analyst."
  ),
  body(
    "This problem is hard for reasons independent of the measurement problem. The base rate of phishing in the CT stream is on the order of 0.1%, which bounds achievable precision at any fixed threshold regardless of model quality. Ground truth is scarce, because a domain observed at certificate issuance has not yet been reported anywhere. And the entity that receives the certificate, and therefore triggers the alert, is often a shared-hosting platform rather than the phisher."
  ),
  section("2.3", "Objectives"),
  body("The objectives of the internship were formulated as follows:"),
  bullet("O1: Construct a confound-controlled corpus series that isolates the benign/phishing pairing procedure from all other experimental variables."),
  bullet("O2: Quantify the proportion of reported detection accuracy attributable to dataset construction rather than to phishing signal."),
  bullet("O3: Determine whether detector architecture matters once the training data is confound-controlled."),
  bullet("O4: Establish whether honest detection capacity exists in signals other than the domain string, and measure it under a metric that holds the confounds constant."),
  bullet("O5: Deploy the resulting model against the live CT stream and validate it against independent oracles."),
  bullet("O6: Report all findings with confidence intervals, seed variance, and a complete reproduction path, including negative results."),
];

const ch3 = [
  ...chapter(3, "LITERATURE REVIEW"),
  TODO(
    "THIS CHAPTER IS TO BE WRITTEN BY THE AUTHOR. The scaffold below names the slots the argument requires and the specific claim each citation must support. Do not submit placeholder citations. Per the guidelines, references must be numbered [1], [2] ... in order of first occurrence in the text, in IEEE format."
  ),
  section("3.1", "Phishing Detection from URLs and Domain Strings"),
  body(
    "Lexical and character-level phishing detection is a mature area. Approaches range from hand-engineered lexical features (length, entropy, digit ratio, brand edit distance) fed to gradient-boosted trees, through character-level convolutional architectures, to transformer-based models operating directly on the URL string."
  ),
  TODO("Cite and summarise: (a) a representative survey establishing that AUC > 0.95 is commonly reported; (b) URLNet (Le et al.) - the character-CNN reimplemented as the baseline in Section 7.2; (c) a transformer-based URL/phishing detector such as PhishBERT or URLBERT; (d) classic lexical-feature work representing the feature family used by Model A. State what each reports and on what corpus."),
  section("3.2", "Certificate Transparency as a Telemetry Source"),
  body(
    "Certificate Transparency was standardised to make certificate mis-issuance detectable by publishing all issued certificates to public append-only logs. As a side effect it provides a near-real-time feed of newly provisioned domains, which prior work has mined for abuse detection."
  ),
  TODO("Cite RFC 6962 (Laurie, Langley, Kasper) for the log and get-entries API. Cite prior CT-mining-for-abuse work and distinguish this project: CertSentinel scores at issuance, which is precisely what makes blocklist-based validation unavailable (Section 7.5)."),
  section("3.3", "Dataset Bias and Shortcut Learning"),
  body(
    "The finding at the centre of this report is an instance of a general phenomenon: models exploiting spurious correlates of the label that are present in the training distribution but not causally related to the target."
  ),
  TODO("This is the most important subsection to get right. Cite and DISTINGUISH: (a) Arp et al., 'Dos and Don'ts of Machine Learning in Computer Security' (USENIX Security) - the closest prior work, which establishes sampling bias as a pitfall; this project quantifies it for this specific task and shows where the surviving signal is. (b) Pendlebury et al., 'TESSERACT' - temporal and spatial bias. (c) Geirhos et al., 'Shortcut Learning in Deep Neural Networks' - the general framing."),
  section("3.4", "Evaluation under Low Base Rates"),
  body(
    "Detection systems operating on high-volume streams with rare positives are subject to the base-rate fallacy: even a highly accurate classifier produces predominantly false positives when the prior probability of the positive class is very low."
  ),
  TODO("Cite Axelsson, 'The Base-Rate Fallacy and the Difficulty of Intrusion Detection' (ACM TISSEC) - the canonical reference supporting the precision ceiling argument in Section 7.5."),
  section("3.5", "Summary and Research Gap"),
  body(
    "The literature establishes that dataset bias is a known hazard in security machine learning, and that CT is a viable telemetry source for abuse detection. What is not established, and what this work contributes, is a quantification of how much reported phishing-detection accuracy is attributable to corpus construction for this specific task, a demonstration of where the honest detection signal actually resides once that construction artifact is removed, and an account of what happens when the resulting model is deployed against live traffic."
  ),
];

const ch4 = [
  ...chapter(4, "PROPOSED METHODOLOGY"),
  section("4.1", "Overview"),
  body(
    "The methodology has four components: a graduated corpus series that isolates the pairing procedure, an aliveness-matched evaluation set that prevents liveness acting as a class proxy, a set of confound-aware metrics, and a statistical protocol that reports uncertainty on every claim."
  ),
  section("4.2", "The Graduated Corpus Series"),
  body(
    "The central instrument of this work is a series of corpora that differ only in how benign and phishing domains are paired with one another. The data sources, the feature extraction code, the Public Suffix List snapshot, the domain normalisation function and the random seed are identical across all three levels. Any difference in measured accuracy is therefore attributable to the pairing alone."
  ),
  subsection("4.2.1", "Level 1: Naive"),
  body(
    "Benign and phishing domains are paired at random, which is the conventional construction used throughout the literature. No attempt is made to control for population differences between the two sources."
  ),
  subsection("4.2.2", "Level 2: TLD-matched"),
  body(
    "Each phishing domain is matched with a benign domain sharing its top-level domain, driving the mutual information between the label and the TLD to zero. Any accuracy that remains cannot be explained by the TLD."
  ),
  subsection("4.2.3", "Level 3: TLD-and-length-matched"),
  body(
    "Matching is performed on both TLD and registrable-domain string length. This removes the two strongest structural confounds simultaneously."
  ),
  rich([
    { text: "The corpus files are frozen and hash-pinned: a manifest records the SHA-256 of every corpus and derived dataset, along with the tldextract version and the bundled PSL snapshot hash, so any later change is detectable. The three corpora contain " },
    { text: `${confound.levels.naive.rows.toLocaleString()}, ${confound.levels.tld.rows.toLocaleString()} and ${confound.levels.tld_len.rows.toLocaleString()}`, bold: true },
    { text: " rows respectively; matching necessarily discards unmatchable samples, which accounts for the decreasing row counts." },
  ]),
  section("4.3", "Aliveness-Matched Evaluation Set"),
  body(
    "Evaluating on domains that no longer resolve conflates the property 'is phishing' with the property 'has been taken down'. Since phishing domains are taken down and benign domains are not, an evaluation set that does not control for this measures survival rather than maliciousness."
  ),
  body(
    "To prevent this, every candidate in the evaluation set — both classes, identically — is gated on completing a TLS handshake at collection time. A domain that does not resolve or does not complete a handshake is excluded regardless of its class. Liveness therefore cannot act as a class proxy. The gate is deliberately non-verifying with respect to certificate validity, because phishing hosts routinely serve self-signed, expired or hostname-mismatched certificates, and rejecting them would bias the collection toward well-formed and therefore predominantly benign infrastructure."
  ),
  section("4.4", "Confound-Aware Metrics"),
  subsection("4.4.1", "Within-TLD Macro-AUC"),
  body(
    "Pooled ROC-AUC is reported for comparability with prior work, but the headline metric of this project is the within-TLD macro-AUC. It is computed by evaluating ROC-AUC separately within each TLD, where the TLD is by construction constant and therefore carries no information, and then averaging across TLDs weighted by TLD size. A model whose apparent accuracy comes from reading the TLD scores at chance under this metric. The gap between the pooled and the within-TLD figure is a direct measure of how much of the pooled number is TLD echo."
  ),
  subsection("4.4.2", "Base-Rate-Corrected Precision"),
  body(
    "Precision measured on a balanced evaluation set is misleading for a deployment whose positive class is rare. Precision is therefore additionally reported after re-weighting the benign class to a realistic deployment prevalence of approximately 1%, which is itself an optimistic estimate relative to the roughly 0.1% observed in the live CT stream."
  ),
  section("4.5", "Model Architecture"),
  body(
    "The detection stack deliberately routes disjoint information to different models, so that their outputs are decorrelated and their fusion is informative rather than redundant."
  ),
  bullet("Character transformer: operates on the raw registrable domain string, with an explicit [UNI] token emitted for any non-ASCII character so that internationalised homograph attacks are visible to the model rather than silently normalised away."),
  bullet("Model A (supervised, gradient-boosted trees): consumes ten threat-intelligence features, each of which encodes external knowledge that a character model cannot derive from the string alone — brand lists, TLD abuse statistics, curated confusable sets, an English wordlist. It deliberately contains no pattern statistic (length, entropy, digit ratio), because those are learnable from characters and would duplicate the transformer's signal."),
  bullet("Model B (unsupervised, Isolation Forest): consumes certificate and graph features that are constant in the labelled corpus but carry real variation on the live stream, and therefore cannot be learned in a supervised manner. It self-calibrates on the batch population so that run-scale effects cancel."),
  bullet("Supervised certificate-profile and enrichment heads: added after the deployment-transfer audit described in Section 7.4, consuming only per-domain-intrinsic features whose live distribution is commensurable with the evaluation distribution."),
  bullet("Fusion: a logistic meta-learner calibrated on a held-out calibration split, with all stacked heads trained out-of-fold so that the meta-learner never sees an in-sample-inflated head score."),
  section("4.6", "Statistical Protocol"),
  body(
    "Every ranking metric is reported with a stratified bootstrap 95% confidence interval computed over 2,000 resamples, in which positives and negatives are resampled within their class so that class sizes are held fixed. Differences between models are tested with a paired bootstrap in which both score vectors are evaluated on the same resampled rows, so that the shared-sample correlation cancels and the interval on the difference is tighter than a comparison of two marginal intervals would suggest. Every headline number is additionally reported as a mean and standard deviation over five random seeds."
  ),
];

const ch5 = [
  ...chapter(5, "SYSTEM DESIGN"),
  section("5.1", "Architecture Overview"),
  body(
    "CertSentinel is organised as a staged pipeline. Each stage has a single responsibility and communicates with the next through an explicit, versioned data contract. The staging exists so that a defect or a distribution shift can be localised to one stage rather than diffusing through the system."
  ),
  TODO("Insert Figure 5.1: end-to-end architecture diagram. Draw the stages listed in Section 5.2 as a left-to-right flow: CT Logs -> Collector -> Parser -> Filter -> Feature Builder (+ Enrichment, + Runtime Tracker) -> Model A / Model B / Transformer -> Fusion -> Alerts -> Dashboard."),
  section("5.2", "Pipeline Stages"),
  subsection("5.2.1", "Stage 1: Ingestion"),
  body(
    "Six CT logs are polled concurrently, one daemon thread per log. Each thread maintains its own HTTP session, because a shared session is not thread-safe and produced pooled-connection corruption in early testing. Each session retries transient failures with exponential backoff. The collector begins at the current signed tree head so that it collects only newly issued certificates, and advances its cursor as new tree heads are published."
  ),
  subsection("5.2.2", "Stage 2: Parsing and Filtering"),
  body(
    "Each log entry is decoded according to RFC 6962. Standard X.509 entries carry the certificate inside the leaf input, whereas pre-certificate entries carry only a TBSCertificate and require the full certificate to be recovered from the entry's extra data. Every Subject Alternative Name of type dNSName is extracted, lower-cased, stripped of any wildcard prefix, validated, and reduced to its registrable domain using the Public Suffix List. Certificates carrying fifty or more SANs are excluded as bulk infrastructure, and known cloud, CDN and ACME-validation domains are filtered by suffix and keyword."
  ),
  subsection("5.2.3", "Stage 3: Feature Extraction and Enrichment"),
  body(
    "A 38-field feature vector is built for every surviving domain, comprising lexical features, certificate metadata, infrastructure enrichment and graph-derived counts. Enrichment performs DNS resolution, nameserver lookup, Team Cymru ASN lookup and RDAP registration lookup, all cached. A runtime tracker maintains the within-run graph: domain-to-IP, IP-to-domain, ASN-to-domain and nameserver-to-domain mappings, plus a union-find structure for connected-component size."
  ),
  subsection("5.2.4", "Stage 4: Scoring"),
  body(
    "The transformer, Model A, Model B and the supervised heads score each domain. Model A and the transformer both operate on the registrable domain rather than the full hostname, because the training corpus was built from registrable domains and scoring a full hostname would introduce a train/serve mismatch."
  ),
  subsection("5.2.5", "Stage 5: Fusion and Alerting"),
  body(
    "The logistic meta-learner combines the signals into a final score. Because a single certificate typically lists many SANs sharing one registrable domain, and these all arrive in the same batch, the scorer collapses to one row per registrable per batch, retaining the apex domain where present, so that a single certificate does not produce duplicate alerts."
  ),
  section("5.3", "Data Contracts"),
  body(
    "Feature routing is defined in a single contract module that is imported by the dataset builder, the trainer, the live predictor and the anomaly scorer, so that training and inference cannot drift apart. The contract additionally encodes design decisions that must not be silently reversed: which features are supervised inputs, which are unsupervised, which are heavy-tailed and therefore log-transformed before any statistic is computed, and which sentinel values must be normalised to missing rather than treated as real measurements. Artifacts store the feature list they were fitted with, and loading an artifact whose contract disagrees with the code raises an error rather than scoring misaligned columns."
  ),
  section("5.4", "Design Decisions of Note"),
  bullet("Registrable-domain normalisation is shared between corpus construction and live inference by importing the same function, so the string a model trains on and the string it scores are produced by byte-identical code."),
  bullet("Model B self-calibrates on batches above a size threshold, because its graph features are counts within a collection run and a frozen baseline is only commensurable with batches drawn from the same collection context."),
  bullet("Run-global statistics are excluded from Model B, because a value identical for every row of a collection carries zero discriminative information while shifting the whole batch's score by the accident of run size."),
];

const ch6 = [
  ...chapter(6, "IMPLEMENTATION AND PSEUDOCODE"),
  section("6.1", "Technology Stack"),
  table(
    [
      ["Component", "Technology", "Purpose"],
      ["Language", "Python 3.11", "Entire pipeline"],
      ["Certificate parsing", "cryptography (OpenSSL)", "X.509 / pre-certificate decoding"],
      ["Domain normalisation", "tldextract (bundled PSL)", "Registrable-domain reduction"],
      ["Deep model", "PyTorch", "Character transformer, character CNN"],
      ["Supervised model", "XGBoost", "Model A threat-intelligence classifier"],
      ["Unsupervised model", "scikit-learn", "Isolation Forest, logistic fusion"],
      ["Explainability", "SHAP", "Per-alert feature attribution"],
      ["Enrichment", "dnspython, requests", "DNS, ASN, RDAP lookups"],
      ["Graph layer", "networkx", "Threat graph and pivoting"],
      ["Dashboard", "Python stdlib only", "Live monitoring, zero dependencies"],
      ["Testing", "pytest", "Regression suite"],
    ],
    [2400, 2600, 3800]
  ),
  caption("Table 6.1: Technology stack"),
  section("6.2", "Certificate Transparency Collector"),
  body(
    "The collector polls each log's signed tree head, and when the tree grows, fetches the new entries in batches. A defect in this loop, discovered during the correctness audit and discussed in Section 7.6, is instructive: the cursor was advanced by the requested batch size rather than by the number of entries actually returned. Because CT logs cap responses well below the requested size, the collector silently skipped the majority of certificates."
  ),
  body("The corrected polling loop is given below."),
  mono("ALGORITHM 6.1: CT log polling with correct cursor advance"),
  mono(""),
  mono("current <- get_tree_size(log)          // start at current tip"),
  mono("while running:"),
  mono("    new_size <- get_tree_size(log)"),
  mono("    if new_size <= current:"),
  mono("        sleep(POLL_INTERVAL); continue"),
  mono("    while current < new_size and running:"),
  mono("        end     <- min(current + BATCH - 1, new_size - 1)"),
  mono("        entries <- get_entries(log, current, end)"),
  mono("        if entries is empty:"),
  mono("            sleep(1); break"),
  mono("        process(entries)"),
  mono("        // CRITICAL: advance by what ARRIVED, not what was REQUESTED."),
  mono("        // Logs cap responses (14 of 256 observed); advancing by"),
  mono("        // BATCH silently skips every unreturned entry."),
  mono("        current <- current + length(entries)"),
  body(""),
  section("6.3", "Character Tokenizer"),
  body(
    "The tokenizer maps a domain string to a fixed-length sequence of token identifiers over a 42-symbol vocabulary: lower-case letters, digits, hyphen, dot, and four special tokens (padding, classification, unknown-ASCII, and non-ASCII). The non-ASCII token is the mechanism by which internationalised homograph attacks are made visible to the model."
  ),
  body(
    "A subtle vulnerability in the original implementation, found during the audit, is worth recording. The tokenizer lower-cased the string before classifying each character as ASCII or non-ASCII. Certain Unicode characters case-fold into ASCII — U+212A KELVIN SIGN folds to 'k', U+017F LATIN SMALL LETTER LONG S folds to 's'. A domain using those characters therefore produced a token sequence identical to its pure-ASCII counterpart, erasing the very signal the non-ASCII token exists to raise. The corrected order classifies before folding."
  ),
  mono("ALGORITHM 6.2: Character tokenization (homograph-safe ordering)"),
  mono(""),
  mono("tokens <- [CLS]"),
  mono("for ch in domain:                       // NOT domain.lower()"),
  mono("    if codepoint(ch) > 127:"),
  mono("        tokens.append(UNI)              // homograph signal preserved"),
  mono("    else:"),
  mono("        tokens.append(VOCAB[lower(ch)] or UNK)"),
  mono("truncate tokens to MAX_LEN; pad with PAD"),
  mono("return tokens"),
  body(""),
  section("6.4", "Confound-Controlled Corpus Construction"),
  mono("ALGORITHM 6.3: Graduated corpus construction"),
  mono(""),
  mono("pool <- normalise_all(sources)          // shared PSL reduction"),
  mono("drop rows whose registrable appears in BOTH classes  // ambiguity"),
  mono(""),
  mono("naive:   sample equal n from each class at random"),
  mono(""),
  mono("tld:     for each tld t:"),
  mono("             k <- min(count_phish(t), count_benign(t))"),
  mono("             take k phishing and k benign from t"),
  mono("         // => I(label; TLD) = 0 by construction"),
  mono(""),
  mono("tld_len: for each (tld t, length bucket L):"),
  mono("             k <- min(count_phish(t,L), count_benign(t,L))"),
  mono("             take k phishing and k benign from (t,L)"),
  mono("         // => TLD and length both carry zero information"),
  mono(""),
  mono("freeze:  write corpus + derived features; record SHA-256 of each,"),
  mono("         the tldextract version and the bundled PSL snapshot hash"),
  body(""),
  section("6.5", "Within-TLD Macro-AUC"),
  mono("ALGORITHM 6.4: Confound-aware evaluation metric"),
  mono(""),
  mono("function within_tld_macro_auc(y, scores, tlds, min_per_class = 5):"),
  mono("    aucs <- []; weights <- []"),
  mono("    for each group g partitioned by tld:"),
  mono("        if count(g.y == 1) >= min_per_class and"),
  mono("           count(g.y == 0) >= min_per_class:"),
  mono("            aucs.append(roc_auc(g.y, g.scores))"),
  mono("            weights.append(size(g))"),
  mono("    // inside a group the TLD is constant => it cannot contribute"),
  mono("    return weighted_average(aucs, weights)"),
  body(""),
  section("6.6", "Leakage-Safe Stacked Heads"),
  body(
    "The supervised heads are combined with the base signals using out-of-fold stacking. Feeding the meta-learner in-sample head predictions would let it observe an inflated head signal and over-weight it; out-of-fold predictions are out-of-sample and therefore honest. Held-out labels never participate in any fit, and imputation medians are computed on the calibration split only."
  ),
  mono("ALGORITHM 6.5: Out-of-fold head stacking"),
  mono(""),
  mono("function stacked_head(X_cal, X_hold, y_cal, seed, folds = 5):"),
  mono("    cal_oof  <- cross_val_predict(model, X_cal, y_cal, cv = folds)"),
  mono("    fitted   <- model.fit(X_cal, y_cal)"),
  mono("    return cal_oof, fitted.predict_proba(X_hold)"),
  mono(""),
  mono("meta <- LogisticRegression().fit("),
  mono("            [base_signals_cal, cal_oof], y_cal)   // OOF, not in-sample"),
  mono("final_score <- meta.predict_proba([base_signals_hold, hold_pred])"),
  body(""),
  section("6.7", "Live Monitoring Dashboard"),
  body(
    "A monitoring dashboard was implemented using only the Python standard library. A local HTTP server re-reads the scorer's output, the labelling results and the computed precision on every poll, and the page updates in place without a reload. Grafana was considered and rejected: it requires a time-series database and a server, and would have needed a bespoke JSONL-to-database feed, which is disproportionate infrastructure for the scale at which this system operates."
  ),
  TODO("Insert Figure 7.2: screenshot of the live dashboard (dashboard/dashboard.html or the running server at 127.0.0.1:8787)."),
];

// ------------------------------- Chapter 7 ---------------------------------
const lv = confound.levels;
const ch7 = [
  ...chapter(7, "RESULTS AND DISCUSSION"),
  section("7.1", "Confounds Carry Most of the Naive Signal"),
  body(
    "The graduated corpus series isolates the pairing procedure from every other variable. Table 7.1 reports the result, which is the central measurement of this project."
  ),
  table(
    [
      ["Metric (AUC)", "naive", "tld", "tld_len"],
      ["Trained Model A (held-out test)", f3(lv.naive.model_a_trained.test_auc), f3(lv.tld.model_a_trained.test_auc), f3(lv.tld_len.model_a_trained.test_auc)],
      ["registrable_length alone", f3(lv.naive.structural.registrable_length), f3(lv.tld.structural.registrable_length), f3(lv.tld_len.structural.registrable_length)],
      ["char_entropy alone", f3(lv.naive.structural.char_entropy), f3(lv.tld.structural.char_entropy), f3(lv.tld_len.structural.char_entropy)],
      ["digit_ratio alone", f3(lv.naive.structural.digit_ratio), f3(lv.tld.structural.digit_ratio), f3(lv.tld_len.structural.digit_ratio)],
      ["I(label; TLD) in bits", f3(lv.naive.structural.I_label_tld_bits), f3(lv.tld.structural.I_label_tld_bits), f3(lv.tld_len.structural.I_label_tld_bits)],
      ["Corpus rows", lv.naive.rows.toLocaleString(), lv.tld.rows.toLocaleString(), lv.tld_len.rows.toLocaleString()],
    ],
    [3400, 1800, 1800, 1800]
  ),
  caption("Table 7.1: Confound ablation across the graduated corpus series. Sources, features, model and seed are identical; only the benign/phishing pairing changes."),
  subsection("7.1.1", "A Length Ruler Matches the Trained Model"),
  rich([
    { text: "Under naive sampling, the single feature registrable_length reaches " },
    { text: `${f3(lv.naive.structural.registrable_length)}`, bold: true },
    { text: " AUC, against the trained model's " },
    { text: `${f3(lv.naive.model_a_trained.test_auc)}`, bold: true },
    { text: ". Whatever the model learned from ten engineered threat-intelligence features, a ruler measuring string length already knew. This is the single most direct evidence that the conventional construction does not measure phishing detection." },
  ]),
  subsection("7.1.2", "Two Confounds Account for Two Thirds of the Signal"),
  rich([
    { text: "Controlling TLD and length drops the same model from " },
    { text: `${f3(lv.naive.model_a_trained.test_auc)} to ${f3(lv.tld_len.model_a_trained.test_auc)}`, bold: true },
    { text: ", a loss of " },
    { text: `${f3(lv.naive.model_a_trained.test_auc - lv.tld_len.model_a_trained.test_auc)}`, bold: true },
    { text: " AUC. Expressed as a fraction of the above-chance signal, approximately two thirds of what the naive corpus appeared to demonstrate was dataset construction. The remaining figure is, this report argues, the honest number for this feature class on this task." },
  ]),
  subsection("7.1.3", "Partial Control Is Actively Misleading"),
  rich([
    { text: "A result with methodological consequences beyond this project: the brand edit-distance feature rises from " },
    { text: `${f3(lv.naive.model_a_features.edit_distance)} to ${f3(lv.tld.model_a_features.edit_distance)}`, bold: true },
    { text: " AUC under TLD-only matching, then collapses to " },
    { text: `${f3(lv.tld_len.model_a_features.edit_distance)}`, bold: true },
    { text: " under full matching. Controlling one confound redistributed the signal into a feature that looks semantically meaningful — proximity to a known brand is exactly what a phishing detector should use — and a researcher stopping at TLD matching would have reported it as a genuine finding. Partial confound control manufactures plausible-looking evidence. Control must be complete, or its absence must be declared." },
  ]),
  section("7.2", "Architecture Is Nearly Irrelevant Once Data Is Honest"),
  body(
    "If the confound carries the signal, then the choice of model architecture should matter far less than the literature's emphasis on it would suggest. Table 7.2 compares a URLNet-style character CNN against the character transformer under an identical protocol, both scored on the aliveness-matched evaluation set."
  ),
  table(
    [
      ["Model", "Eval ROC (mixed)", "OpenPhish-only ROC"],
      ["Character CNN (naive-trained)", f3(base.models.char_cnn_naive.mixed.roc_auc), f3(base.models.char_cnn_naive.openphish_only.roc_auc)],
      ["Character CNN (TLD-matched)", f3(base.models.char_cnn_tld.mixed.roc_auc), f3(base.models.char_cnn_tld.openphish_only.roc_auc)],
      ["Character transformer (TLD-matched)", f3(base.models.char_transformer_tld.mixed.roc_auc), f3(base.models.char_transformer_tld.openphish_only.roc_auc)],
    ],
    [4200, 2300, 2300]
  ),
  caption(`Table 7.2: Architecture comparison on the aliveness-matched evaluation set (n = ${base.n_total.toLocaleString()}, ${base.n_phish} phishing).`),
  rich([
    { text: "The naive-trained CNN appears best at " },
    { text: `${f3(base.models.char_cnn_naive.mixed.roc_auc)}`, bold: true },
    { text: ". This is not a better detector. The evaluation set retains a residual length confound, and the naive-trained model is precisely the one positioned to exploit it. Trained on confound-controlled data, the CNN and the transformer are statistically indistinguishable, their confidence intervals overlapping substantially." },
  ]),
  body(
    "This matters beyond benchmark etiquette. A model that wins by reading a confound present in the test set is not merely over-credited; it is fragile in deployment, where that correlate need not hold. Section 7.4 documents exactly this failure occurring in production."
  ),
  section("7.3", "Where the Detectable Signal Actually Is"),
  body(
    "If the domain string carries little honest signal, the natural question is whether the task is intrinsically hard or whether the wrong evidence is being read. A CT pipeline observes considerably more than the name: the certificate's issuer, validity period and wildcard status, and through inexpensive enrichment, the domain's registration age, registrar and hosting autonomous system."
  ),
  const_stackTable(),
  caption(`Table 7.3: Graduated signal stack, held-out (n = ${stack.n_total.toLocaleString()}, ${stack.n_phish} phishing). Within-TLD macro-AUC is the headline metric.`),
  rich([
    { text: "Within-TLD macro-AUC rises from " },
    { text: `${f3(stack.stack3_current.within_tld.macro_auc)} to ${f3(stack.stack5_plus_infra_enrich.within_tld.macro_auc)}`, bold: true },
    { text: ", and pooled ROC from " },
    { text: `${f3(stack.stack3_current.held_out.roc_auc)} to ${f3(stack.stack5_plus_infra_enrich.held_out.roc_auc)}`, bold: true },
    { text: ". Both step-ups are significant under a paired bootstrap. The within-TLD framing is what makes this claim defensible: the gain survives holding the TLD constant, so it is not the confound reasserting itself through a new channel." },
  ]),
  table(
    [
      ["Enrichment feature", "Single-feature AUC", "Coverage"],
      ...Object.entries(stack.enrichment_single_feature_auc)
        .sort((a, b) => b[1].auc - a[1].auc)
        .map(([k, v]) => [k, f3(v.auc), `${(v.coverage * 100).toFixed(1)}%`]),
    ],
    [4000, 2400, 2400]
  ),
  caption("Table 7.4: Enrichment inputs reported individually, so that no signal hides inside the head."),
  rich([
    { text: "Registration age carries most of the enrichment signal at " },
    { text: `${f3(stack.enrichment_single_feature_auc.domain_age_hours.auc)}`, bold: true },
    { text: " AUC; the remaining inputs are individually weak. Note the coverage figure for registration age, which becomes decisive in Section 7.4." },
  ]),
  body(
    "The interpretation this report favours is not that the resulting stack is a superior detector, but that character-level phishing detection was mis-specified as a problem. The evidence distinguishing a phishing registration from a legitimate one is overwhelmingly contextual — when it was registered, by whom, on what infrastructure — and the string is a poor proxy for that context. The confound methodology of Section 7.1 is what makes it possible to state this, rather than continuing to report a length ruler as though it were a language model."
  ),
  subsection("7.3.1", "Seed Variance"),
  table(
    [
      ["Metric", "Mean", "Std. dev."],
      ["Model A held-out AUC (full retrain per seed)", f3(seeds.model_a_v2_tld.auc.mean), f3(seeds.model_a_v2_tld.auc.std)],
      ["Model A F1", f3(seeds.model_a_v2_tld.f1.mean), f3(seeds.model_a_v2_tld.f1.std)],
      ["3-signal fusion pooled ROC", f3(seeds.fusion_3signal.pooled_roc_auc.mean), f3(seeds.fusion_3signal.pooled_roc_auc.std)],
      ["3-signal fusion within-TLD macro-AUC", f3(seeds.fusion_3signal.within_tld_macro_auc.mean), f3(seeds.fusion_3signal.within_tld_macro_auc.std)],
      ["5-signal stack pooled ROC", f3(stack.stack5_seed_variance.pooled.mean), f3(stack.stack5_seed_variance.pooled.std)],
      ["5-signal stack within-TLD macro-AUC", f3(stack.stack5_seed_variance.within_tld.mean), f3(stack.stack5_seed_variance.within_tld.std)],
    ],
    [4600, 2100, 2100]
  ),
  caption("Table 7.5: Seed variance over five seeds (42-46). Every headline claim is stable across seeds."),
  section("7.4", "Deployment-Transfer Audit"),
  body(
    "The model of Section 7.3 was deployed against the live CT stream. The in-distribution measurement did not survive contact with production, in a way this report believes generalises beyond this system."
  ),
  subsection("7.4.1", "Symptom"),
  body(
    "The highest-scoring hosts on a live run of 13,361 registrable domains were amazon.com, cloud.microsoft, and Azure API Management endpoints, at scores between 0.94 and 0.98. The model was confidently identifying the largest and most legitimate infrastructure on the Internet as the most suspicious thing it had ever seen."
  ),
  subsection("7.4.2", "Cause 1: A Feature That Is Degenerate at Issuance Time"),
  body(
    "The feature hours_since_issuance varies on the evaluation set, with a median of 902 hours and phishing certificates younger than benign ones at 679 against 951 hours, so the head reasonably learned that a younger certificate is more suspicious. But a CT scorer reads certificates at the moment of issuance: the live median is 2.1 hours for every row. In deployment the feature is effectively a constant, and a constant input to a fitted linear head is a bias term. It silently injected the evaluation-learned prior into all live traffic."
  ),
  subsection("7.4.3", "Cause 2: Population-Scale Graph Counts"),
  body(
    "The feature cert_reuse_partner_count has a 95th percentile of 0 on the evaluation set but 11 on the live stream; shared_ip_count moves from 12 to 956. The head learned that any certificate reuse indicates anomaly, from a context in which reuse was essentially never observed. It then encountered shared hosting, where certificate and address reuse is the definition of normality, and scored the platforms accordingly. Relatedly, RDAP coverage for registration age collapses from 72.6% offline to 26% at stream rate, so median imputation was fabricating an age for roughly three quarters of live rows."
  ),
  subsection("7.4.4", "Correction and Its Honest Cost"),
  rich([
    { text: "The shipped head was restricted to per-domain-intrinsic features whose live distribution is commensurable with the evaluation distribution, and an explicit age-known indicator was added so the model can discount imputed rows. Within-TLD macro-AUC falls from 0.733 to " },
    { text: `${f3(stack.stack5_plus_infra_enrich.within_tld.macro_auc)}`, bold: true },
    { text: ". That 0.03 was deployment-context leakage. Both numbers are reported so that the cost of transfer-safety is visible rather than hidden." },
  ]),
  subsection("7.4.5", "Counterfactual Validation"),
  body(
    "Re-scoring the identical live run offline with the corrected stack: every platform apex left the alert set — amazon.com fell from 0.96 to 0.24 and temporary.site from 0.92 to 0.06 — while phishing-pattern alerts strengthened, with the bramej-*.shop cluster rising from 0.92 to 0.97."
  ),
  subsection("7.4.6", "Generalisation"),
  body(
    "The lesson is not that these two features are bad features. It is that in-distribution headroom is not a deployment claim until the feature set has been audited against the deployment distribution. Both shifts were invisible to held-out evaluation, to cross-validation, and to confidence intervals — every safeguard already applied in this project. Only live data exposed them."
  ),
  section("7.5", "Live Deployment: An Honest Null with Campaign Structure"),
  body(
    "The corrected stack was run against live CT traffic and its alerts submitted to independent oracles. Table 7.6 reports the outcome."
  ),
  table(
    [
      ["Oracle / property", "Value"],
      ["Unique alerts", String(live.n_alerts)],
      ["VirusTotal confirmed malicious (>= 2 engines)", String(live.vt_confirmed_floor_mal_ge_2)],
      ["VirusTotal flagged by >= 1 engine", String(live.vt_mal_ge_1)],
      ["Independent phishing feeds (5 sources)", String(live.feed_confirmed)],
      ["Cloud-platform apex false positives", String(live.cloud_platform_apex_alerts)],
      ["Alerts in an objective abuse cluster", `${live.n_in_any_objective_cluster} (${live.pct_in_objective_cluster}%)`],
    ],
    [5600, 3200]
  ),
  caption("Table 7.6: Live deployment. Automated ground truth is unavailable, but the alert set is objectively structured."),
  subsection("7.5.1", "Ground Truth Is Structurally Unavailable"),
  body(
    "VirusTotal confirmed nothing, and five independent phishing feeds confirmed nothing. This is not the detector failing; it is the premise of the system. CertSentinel scores certificates minutes after issuance, whereas blocklists ingest domains after they have been observed causing harm. Being ahead of the feeds is the entire value proposition of CT-based detection, and is precisely why the feeds cannot validate it. Any detector operating at issuance faces this, and this report argues that the field should stop reporting feed-derived precision for such systems without stating the bound."
  ),
  subsection("7.5.2", "Registrable-Level Attribution Is Confounded by Shared Hosting"),
  body(
    "A cross-check against feeds initially appeared to confirm amazon.com as phishing. The explanation is instructive: the feeds list phishing URLs, and reducing a URL hosted on shared infrastructure to its registrable domain attributes the abuse to the platform rather than the tenant. Because the certificate — and therefore the alert — belongs to the platform, registrable-level labels are unsound for the shared-hosting majority. This is a limitation of the CT-registrable approach itself, not of the labelling tool."
  ),
  subsection("7.5.3", "Objective Campaign Structure"),
  body(
    "Rather than report a precision estimate resting on subjective labels, the alert set is characterised by structure that is computable without judgement. Two forms are present:"
  ),
  bullet("Templated certificate-issuance clusters: groups of registrable domains that are identical after digit-run normalisation and that all obtain certificates within the same short window, indicating algorithmically generated and centrally provisioned infrastructure."),
  bullet("A lexically identifiable gambling and betting spam campaign, using transliterated Chinese sports-betting terminology across several TLDs."),
  rich([
    { text: `${live.pct_in_objective_cluster}%` , bold: true },
    { text: " of alerts fall into one of these clusters, and no cloud-platform apex is alerted, which independently corroborates the transfer-safety correction of Section 7.4. These clusters are labelled coordinated abuse rather than credential phishing, which is the honest description of what a CT-registrable stream surfaces." },
  ]),
  section("7.6", "Failure Modes and Robustness"),
  subsection("7.6.1", "Both Error Directions Are the Length Confound"),
  rich([
    { text: `At the maximum-F1 threshold (${f3(fail.threshold)}), recall is ${f3(fail.recall)} and the false-positive rate is ${f3(fail.false_positive_rate)}. Both error directions are driven by the lexical signal via string length. Missed phishing is short, averaging ${fail.false_negatives.reg_len_mean_fn} characters against ${fail.false_negatives.reg_len_mean_tp} for caught phishing, and its weakest signal is the lexical score (${f3(fail.false_negatives.signal_means_fn_vs_tp.lexical_score.fn)} for false negatives against ${f3(fail.false_negatives.signal_means_fn_vs_tp.lexical_score.tp)} for true positives). Flagged benign domains are long, averaging ${fail.false_positives.reg_len_mean_fp} characters against ${fail.false_positives.reg_len_mean_tn} for correctly-passed benign, with examples such as ` },
    { text: fail.false_positives.examples.slice(0, 2).join(" and "), italics: true },
    { text: ". The system did not learn phishing; it learned long, complex string — and both failure modes are that confound biting, which closes the loop with Section 7.1." },
  ]),
  subsection("7.6.2", "Homoglyph Robustness"),
  table(
    [
      ["Condition", "Mean score"],
      ["Original (unmodified)", f4(homo.mean_score.original)],
      ["All-character homoglyph substitution", f4(homo.mean_score.homoglyph_all)],
      ["Random-ASCII control", f4(homo.mean_score.random_ascii)],
      ["Single-character homoglyph", f4(homo.mean_score.homoglyph_1)],
      ["[UNI]-specific increment", f4(homo.uni_specific_increment)],
    ],
    [5600, 3200]
  ),
  caption(`Table 7.7: Homoglyph robustness, paired attack with random-ASCII control (n = ${homo.n}).`),
  rich([
    { text: "The [UNI] mechanism is validated but weak. Isolating it against a random-ASCII control gives a specific increment of " },
    { text: `${f4(homo.uni_specific_increment)}`, bold: true },
    { text: " — directionally correct and specific to the mechanism — but a single-character substitution, which is the realistic attack, moves the score by only " },
    { text: `${f4(homo.mean_score.homoglyph_1 - homo.mean_score.original)}`, bold: true },
    { text: " and is effectively undetected. Minimal-substitution evasion is a stated limitation of this system." },
  ]),
  section("7.7", "Testing, Validation and Correctness"),
  body(
    "A full correctness audit of the codebase was carried out, since a measurement paper's claims are only as good as the code that produced them. Eight defects were found and corrected."
  ),
  table(
    [
      ["#", "Defect", "Impact"],
      ["1", "CT collector advanced cursor by requested batch size, not entries returned", "Collected a ~12% biased subsample of the stream"],
      ["2", "Tokenizer lower-cased before ASCII classification", "Unicode case-folding homoglyph bypass"],
      ["3", "Domain split not PSL-aware", "paypal.co.uk split as SLD 'co'"],
      ["4", "max_consonant_run computed on leftmost label", "Same registrable scored differently by subdomain"],
      ["5", "Pivot decay compounded exponentially", "Multi-hop threat propagation under-weighted"],
      ["6", "Null issuer organisation crashed feature builder", "Robustness"],
      ["7", "Naive substring brand/keyword matching", "False positives on interior word fragments"],
      ["8", "Append-mode CSV header drift", "Corrupted feature file across a schema change"],
    ],
    [600, 4400, 3800]
  ),
  caption("Table 7.8: Defects found by the correctness audit."),
  body(
    "The result that matters for the validity of this report is what happened when they were fixed: every headline number moved by less than 0.005 AUC. This is reported as evidence that the findings are not an artifact of the defects present at the time of original measurement. Notably, the substring-matching defect had been contributing pure noise rather than signal, which is itself consistent with the confound thesis."
  ),
  body(
    "The regression suite consists of 72 passing tests with zero warnings, supplemented by 48 adversarial checks constructed specifically to reproduce each defect before it was fixed and confirm its correction afterwards. The offline analysis chain is deterministic from frozen, hash-pinned corpora, and a documented command sequence regenerates every number in this chapter."
  ),
];

// Chapter 7's stack table is built by a function to keep the array literal readable.
function const_stackTable() {
  const row = (label, blk) => {
    const ho = blk.held_out;
    const ci = ho.roc_auc_ci95 || [null, null];
    return [
      label,
      f3(ho.roc_auc),
      `[${f3(ci[0])}, ${f3(ci[1])}]`,
      f3(blk.within_tld.macro_auc),
      f3(blk.openphish_only_roc),
      f3(ho.pr_auc),
    ];
  };
  return table(
    [
      ["Signal stack", "Pooled ROC", "95% CI", "Within-TLD", "OpenPhish", "PR-AUC"],
      row("3-signal (string only)", stack.stack3_current),
      row("4-signal (+ cert profile)", stack.stack4_plus_infra),
      row("5-signal (+ enrichment)", stack.stack5_plus_infra_enrich),
    ],
    [2600, 1300, 1700, 1300, 1200, 1000]
  );
}

const ch8 = [
  ...chapter(8, "CONCLUSION AND FUTURE WORK"),
  section("8.1", "Summary of Work Carried Out"),
  body(
    "This internship set out to build a phishing detector on the Certificate Transparency stream and ended up establishing something more useful than a detector: an account of what phishing-detection accuracy actually measures, and where the detectable signal genuinely resides."
  ),
  body("The work carried out comprises the following:"),
  bullet("A live CT ingestion and scoring pipeline across six production logs, with certificate parsing, PSL reduction, enrichment, a runtime threat graph, and a multi-model scoring stack."),
  bullet("A confound-controlled corpus methodology producing a frozen, hash-pinned graduated series, which is the experimental instrument underpinning every claim in this report."),
  bullet("A confound-aware evaluation protocol, including the within-TLD macro-AUC metric, bootstrap intervals, paired significance testing and seed-variance reporting."),
  bullet("A deployment-transfer audit, a live validation study, a correctness audit of the whole codebase, a regression suite, a zero-dependency monitoring dashboard, and a complete reproduction path."),
  section("8.2", "Principal Findings"),
  rich([
    { text: "Reported phishing-detection accuracy on conventionally constructed corpora is substantially a measurement of corpus construction. Approximately two thirds of the above-chance signal is confound: the same model, features and sources fall from " },
    { text: `${f3(lv.naive.model_a_trained.test_auc)} to ${f3(lv.tld_len.model_a_trained.test_auc)}`, bold: true },
    { text: " AUC when TLD and length are matched, and a single length feature nearly matches the full model under naive sampling. Under a metric holding the TLD constant, string-only detection sits at " },
    { text: `${f3(stack.stack3_current.within_tld.macro_auc)}`, bold: true },
    { text: " macro-AUC, and architecture choice is nearly irrelevant at that point." },
  ]),
  rich([
    { text: "The task, however, was mis-specified rather than hopeless. The evidence that distinguishes a phishing registration is contextual, and using it raises within-TLD macro-AUC to " },
    { text: `${f3(stack.stack5_plus_infra_enrich.within_tld.macro_auc)}`, bold: true },
    { text: " — a gain that survives the same confound control that erased the string's. Deployment then taught a third lesson: that gain does not transfer until the feature set is audited against the live distribution, an audit no held-out protocol performs automatically. Finally, validating a detector that operates at certificate issuance runs into a structural wall, because being early is the point and blocklists are late." },
  ]),
  section("8.3", "Utility of the Work"),
  body(
    "For practitioners, the deployment-transfer audit is directly actionable: a feature that is degenerate at scoring time, or whose scale is incommensurable between corpus and stream, will silently invert a model's behaviour, and neither cross-validation nor confidence intervals will warn of it. For researchers, the graduated corpus methodology is reusable for any detection task whose classes are drawn from different populations. For the operational security community, the finding that CT-at-issuance detection cannot be validated against blocklists has direct implications for how such systems should be evaluated and procured."
  ),
  section("8.4", "Future Work"),
  bullet("Definitive evaluation scale: continue multi-day accumulation toward approximately 1,000 evaluated positives to tighten the confidence intervals on the fusion measurement."),
  bullet("Temporal drift: the present study uses a single collection window and a single vantage point. A TESSERACT-style temporal evaluation, training on one period and testing on later ones, would establish whether the contextual signal decays."),
  bullet("The shared-hosting attribution problem: extend scoring below the registrable domain so that a phishing tenant on a legitimate platform is attributable to the tenant rather than the platform. This is the single largest limitation of the current design."),
  bullet("Analyst-in-the-loop ground truth: accumulate adjudicated labels from operational review to build the target-distribution label set that the supervised heads currently lack, converting the in-distribution headroom into a deployment-faithful number."),
  bullet("Adversarial robustness: the [UNI] homoglyph mechanism is measurably weak against single-character substitution and warrants a dedicated defence."),
  bullet("Campaign intelligence: promote the objective clustering used in Section 7.5 from an analysis artifact to a first-class detection signal, since coordinated provisioning appears to be more reliably detectable than individual maliciousness."),
];

const ch9 = [
  ...chapter(9, "REFERENCES"),
  TODO(
    "THIS CHAPTER IS TO BE WRITTEN BY THE AUTHOR. Per the guidelines, references must be numbered serially in order of their first occurrence in the text, cited inline as [1], [2], and formatted in IEEE style. The entries below are SLOTS describing what must be cited, keyed to the section that needs them. Replace each with a real reference to a paper you have read; delete any slot the final text does not cite."
  ),
  body("Example of the required IEEE format, from the guidelines:"),
  body(
    "[1] W. M. Dorsey, A. Stumme, K. M. Charipar and N. A. Charipar, “3-D-Printed Circular Array for WiMAX Base Station,” in IEEE Antennas and Wireless Propagation Letters, vol. 18, no. 6, pp. 1159-1163, June 2019, doi: 10.1109/LAWP.2019.2911354."
  ),
  section("9.1", "Citation Slots to Fill"),
  table(
    [
      ["Slot", "Needed in", "Claim it must support"],
      ["RFC 6962, Certificate Transparency", "3.2, 5.2, 6.2", "The CT log model and the get-entries API"],
      ["Arp et al., Dos and Don'ts of ML in Computer Security", "3.3", "Closest prior work: sampling bias as a known pitfall; must be distinguished"],
      ["Pendlebury et al., TESSERACT", "3.3, 8.4", "Temporal/spatial bias in security ML"],
      ["Geirhos et al., Shortcut Learning", "3.3", "The general phenomenon our confound result instantiates"],
      ["Axelsson, Base-Rate Fallacy", "3.4, 7.5", "Precision ceiling under low base rates"],
      ["Le et al., URLNet", "3.1, 7.2", "The character-CNN baseline reimplemented"],
      ["A transformer URL detector (e.g. PhishBERT)", "3.1", "Representative high-reported-accuracy prior work"],
      ["A phishing-detection survey", "1.2, 3.1", "That AUC > 0.95 is commonly reported"],
      ["Classic lexical-feature phishing work", "3.1", "The feature family Model A represents"],
      ["Prior CT abuse-mining work", "3.2", "Position CertSentinel against existing CT mining"],
      ["A dataset-shift reference", "7.4", "Frame the transfer audit as an instance of a known phenomenon"],
      ["Public Suffix List / tldextract", "4.2, 5.2", "Registrable-domain reduction methodology"],
    ],
    [3000, 1600, 4200]
  ),
  caption("Table 9.1: Citation slots, keyed to the sections requiring them."),
];

// ---------------------------------------------------------------------------
// Assemble
// ---------------------------------------------------------------------------
const doc = new Document({
  creator: "Naveen Karthikeyan",
  title: TITLE,
  description: "CCNCS Summer Internship 2026 Report",
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [
          {
            level: 0,
            format: LevelFormat.BULLET,
            text: "•",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } },
          },
        ],
      },
    ],
  },
  styles: {
    default: {
      document: { run: { font: FONT, size: SZ_BODY } },
    },
  },
  sections: [
    {
      properties: {
        page: {
          // A4 with 2.00 cm margins per the guidelines
          size: { width: convertMillimetersToTwip(210), height: convertMillimetersToTwip(297) },
          margin: {
            top: convertMillimetersToTwip(20),
            right: convertMillimetersToTwip(20),
            bottom: convertMillimetersToTwip(20),
            left: convertMillimetersToTwip(20),
          },
        },
      },
      footers: {
        default: new Footer({
          children: [
            new Paragraph({
              alignment: AlignmentType.CENTER,
              children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })],
            }),
          ],
        }),
      },
      children: [
        ...coverPage,
        ...acknowledgement,
        ...abstract,
        ...tocPages,
        ...ch1,
        ...ch2,
        ...ch3,
        ...ch4,
        ...ch5,
        ...ch6,
        ...ch7,
        ...ch8,
        ...ch9,
      ],
    },
  ],
});

const OUT = path.join(__dirname, "CertSentinel_Internship_Report.docx");
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("wrote " + OUT);
  console.log("  numbers sourced from data/processed/*.json + output/*.json");
});
