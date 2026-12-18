# Changelog

## 2026-12-18

- The within-ADHD reversal of 2026-10-30 (boundary tracks variability −0.63
  more than accuracy 0.54) re-read: the raw order rests on one child —
  without the child at drift 0.13 it is 0.66 against −0.63 — and neither
  correlation differs from the controls' by more than chance (permutation
  p = 0.09 and 0.30). What does hold inside the ADHD group is the partial
  correlation with variability given accuracy, −0.47 [−0.71, −0.13] on all
  35 (−0.36 [−0.64, −0.05] without that child), where the controls read −0.04
  [−0.39, +0.32]; the group difference in it is p = 0.10.
- Correction of the 2026-10-30 "identity": w = v·a is not logit(accuracy) up
  to scatter — regressed on it, w = 1.94·logit(accuracy) − 1.22 (slope
  bootstrap 1.81–2.10); sigmoid(w) sits above accuracy for all 39 children
  above the median accuracy and below it for 31 of the 40 at or below; the
  0.0002 mean deviation is the crossing point (accuracy 0.82). Given accuracy
  the stretch correlates −0.38 with RT variability and +0.30 with the KS
  misfit; it classifies at 0.62 alone and lowers accuracy's 0.729 to 0.719.
- Bootstrap intervals on the 10-30 "accuracy + one parameter" table: adding
  the boundary is +0.001 [−0.032, +0.032] (helps in 47 % of resamples);
  adding the drift never helps (accuracy ahead or level in 4 990 of 5 000);
  the drift alone is behind accuracy by +0.025 [+0.001, +0.053] and t₀ alone
  by +0.123 [+0.008, +0.244] — the two parameter-vs-accuracy comparisons on
  the page whose intervals clear zero (the three-parameter set's did not).
- New section "Within the ADHD group, and what the identity hides";
  `results/within_group_check.json`, `tests/test_within_group.py`; three
  sentences of the 2026-10-30 section qualified in place.

## 2026-10-30

- Correction: the page said the boundary *a* "correlates with reaction-time
  variability (−0.55) and not primarily with accuracy". By the repository's
  own `added_value.json` it correlates 0.67 with accuracy; the partial
  correlation with variability given accuracy is −0.20 (p = 0.07), and the
  boundary's group effect size falls from −0.82 to −0.23 once accuracy is
  residualised out (drift −0.87 → +0.08, t₀ −0.55 → −0.11). Accuracy + a
  classifies at 0.729, the same as accuracy alone. New section "What the
  boundary restates"; the drift correlates 0.98 with logit(accuracy).
- The four unmedicated ADHD children, with numbers: drift p = 0.18 against
  the 44 controls (three at the 30th–52nd control percentile, one below every
  control), boundary p = 0.020 and RT variability p = 0.028 (exact
  Mann-Whitney, ten measures, uncorrected); power of 4 vs 44 at d = 0.87 is
  0.37. Age-residualised LOO AUCs added (accuracy 0.729 → 0.715, model
  parameters 0.703 → 0.700; order kept).
- `results/boundary_check.json`, `tests/test_boundary_check.py`.

## 2026-10-19

- LICENSE now holds the standard CC BY 4.0 legal text, so GitHub recognises the licence (it showed "Other" before). The terms are unchanged; the note on what each licence covers moved to `NOTICE.md`.

## 2026-09-29

- Added "Who is being compared": 31 of 35 ADHD children were medicated, no
  control was, so every group contrast is medicated-ADHD vs unmedicated-control;
  age is matched (d = −0.19) and age adjustment moves the effect sizes by ≤0.03;
  usable trials are 555 (ADHD) vs 672 (control). Bootstrap CIs on the LOO AUC
  table: the model parameters' 0.027 gap to accuracy is −0.021 to +0.078, so
  "worse" is corrected to "no better".
- Published `results/` (per-child fits, group comparison, added-value AUCs,
  the new `confounds_check.json`) and `tests/test_readme_numbers.py` (7 tests
  pinning the README numbers to the result files).
