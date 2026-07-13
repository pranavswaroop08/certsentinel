# Footnote: why the CharTransformer side-feature head was not pursued

The Stage 4B architecture doc describes a variant in which nine pattern-statistic
"side features" (`ml.feature_contract.TRANSFORMER_SIDE_FEATURES`: entropy,
digit_ratio, domain_length, hyphen_count, vowel_ratio, subdomain_depth,
digit_letter_transitions, max_consonant_run, subdomain_entropy) are LayerNorm'd
and concatenated to the `[CLS]` embedding before the classifier. The data loader
(`models/dataset.py`, `use_side_features=True`) already computes them; the
CharTransformer head never consumed them.

**We deliberately did not complete this head, and report it as a footnote rather
than an experiment, because the side features are dominated by the very
length/entropy confound this paper is about.** Feeding them to the model would
hand it the confound directly — making our own detector do the thing we
criticise in prior work.

This is measured, not asserted. Single-feature AUC of each side feature across
the graduated corpus-control levels (same series as the confound ablation;
`ml/ablate_confounds.py`):

| side feature | naive | tld | tld_len |
|---|---|---|---|
| domain_length | 0.831 | 0.705 | 0.504 |
| entropy | 0.810 | 0.672 | 0.510 |
| subdomain_entropy | 0.717 | 0.501 | 0.500 |
| subdomain_depth | 0.704 | 0.500 | 0.500 |
| hyphen_count | 0.673 | 0.576 | 0.532 |
| digit_ratio | 0.624 | 0.534 | 0.557 |
| digit_letter_transitions | 0.605 | 0.530 | 0.547 |
| max_consonant_run | 0.575 | 0.530 | 0.519 |
| vowel_ratio | 0.573 | 0.526 | 0.530 |

On **length-matched** data (`tld_len`) every side feature collapses to
chance (max 0.557), and the strongest, `entropy`, is correlated `r = +0.72` with
`domain_length`. In other words: on the naive corpus the side features look
informative purely because of the length/entropy confound; once length is
controlled they carry essentially no signal. A side-feature head could therefore
only "help" on non-length-matched data, by re-importing the confound — which is
exactly the failure mode the paper documents (see the CNN baseline and the
failure-mode analysis, where both error directions are length-driven).

Had we pursued it rigorously, the honest experiment would train the side-feature
head on the length-inert `tld_len` corpus and run a 2×2 (with/without side
features × `tld`/`tld_len`); the predicted and self-consistent outcome is "side
features help on `tld` but not on `tld_len`," which is evidence for the confound
thesis rather than a model improvement. We record that reasoning here and leave
the retrain out of scope.

Reproduce the table: the per-level side-feature AUCs above are produced by the
same `build_transformer_side_features` used at training time, over
`data/processed/model_a_v2_{naive,tld,tld_len}_dataset.csv`.
