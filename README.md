# Reaction times, ADHD, and a solver that refuses to flatter itself

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23529566.svg)](https://doi.org/10.5281/zenodo.23529566)

**A physics-informed solver for the decision equation, applied to 79 children, and a plain account of what it does not buy you.**

![Validation](figures/01_validation.png)

---

> ### Source code is not public
>
> The repository holding the code is private. **The source is available for
> technical review under NDA.** Contact me through the links at the end of
> this page.

---

## Games first

This work started with games. In 2022 I published a game-based method for
identifying digital biomarkers of Parkinson's disease (*Journal of
Intelligent Learning Systems and Applications*): the way a person plays
carries clinical signal. The same idea went into attention-training games
for children, built with clinical and commercial partners. A game session
produces a stream of reaction times, and the usual summary throws most of it
away. This repository is the mathematics underneath: one equation for how a
decision forms, solved properly, tested on open data, and reported with the
result it actually gave.

## In one paragraph

A reaction time is the first time a noisy accumulation of evidence reaches a
decision boundary. That first-passage time obeys a differential equation. This
repository solves that equation with a neural network, fits the solution to
every child in an open dataset, and then asks the question most papers of this
kind skip. **Does any of it classify better than counting correct answers?**
The answer, on these data, is no. That result is the point of the repository,
not a footnote in it.

## The model

Evidence accumulates with drift *v* until it reaches one of two boundaries
separated by *a*. The probability of having reached the correct boundary by
time *t* satisfies the backward Kolmogorov equation

    ∂U/∂t = v ∂U/∂x + ½ ∂²U/∂x²,   U(0,t) = 0,  U(a,t) = 1,  U(x,0) = 0.

Substituting *x = a·u* and *t = a²·τ* turns it into

    ∂U/∂τ = (v·a) ∂U/∂u + ½ ∂²U/∂u².

The two parameters collapse into one, **w = v·a**. A single network
*N(u, τ, w)* is therefore the solution for every drift rate and every boundary
separation at once. It is trained once, then evaluated for any child in
microseconds, with gradients.

The reaction-time density is ∂U/∂τ, the same derivative the residual already
contains. The likelihood a child is fitted with comes out of the differential
equation itself.

### Checks on the solver

Two checks, in order. The exact series (Navarro & Fuss, 2009) is verified
against a brute-force simulation of the stochastic process. Mean absolute error
is 0.014 on densities that peak near 2, and the share of correct responses is
0.862 simulated against 0.858 from the series. Then the network is checked
against that series across its whole parameter range: **median relative error
5.2 % at the density peak, worst case 6.4 %.**

![Recovery](figures/02_recovery.png)

Parameter recovery on data generated with known values, fitted exactly as a
child is fitted:

| Trials | drift *v* | boundary *a* | non-decision *t₀* |
|---|---|---|---|
| 50 | 0.97 | 0.93 | 0.96 |
| 200 | 0.98 | 0.98 | 0.99 |
| 800 | 0.99 | 0.99 | 1.00 |

Fifty trials are enough. None of the 79 fits ended against a parameter bound.

## Numbers

Open data: 79 children, 35 with an ADHD diagnosis (31 of them medicated at
testing; no control was), n-back tasks, a median of 639 usable correct trials
each (555 in the ADHD group, 672 in controls).

![Groups](figures/03_groups.png)

| Measure | ADHD | Control | Cohen's *d* | *p* |
|---|---|---|---|---|
| drift rate *v* | 0.92 ± 0.60 | 1.48 ± 0.68 | **−0.87** | <0.001 |
| boundary *a* | 1.46 ± 0.16 | 1.66 ± 0.29 | **−0.82** | 0.001 |
| non-decision *t₀* | 0.184 ± 0.058 | 0.216 ± 0.060 | −0.55 | 0.013 |
| mean reaction time | 0.623 ± 0.086 | 0.641 ± 0.063 | −0.24 | 0.194 |
| reaction-time variability | 0.300 ± 0.055 | 0.269 ± 0.042 | +0.64 | 0.008 |
| slow tail | 0.085 ± 0.044 | 0.083 ± 0.034 | +0.03 | 0.577 |

Mean reaction time separates nothing. The model parameters separate strongly,
and they say what kind of difference it is. Evidence accumulates more slowly,
and less of it is demanded before answering.

That is the result a paper would report. Here is the part a paper usually
leaves out.

### Accuracy alone classifies better

Leave-one-out cross-validated AUC for telling the two groups apart:

| Features | AUC |
|---|---|
| **accuracy alone** | **0.729** |
| accuracy + reaction-time variability | 0.712 |
| four classical summary measures | 0.712 |
| three model parameters | 0.703 |
| model parameters + accuracy | 0.713 |
| mean reaction time alone | 0.492 |

The drift rate correlates **0.95** with plain accuracy. It is very nearly a
restatement of it. Solving a partial differential equation with a neural
network, fitting three parameters per child and recovering them at r ≥ 0.93
produces a classifier that is no better than the proportion of correct answers.
(An earlier version of this page said *worse*. The gap is 0.027 with a 95 %
bootstrap interval of −0.021 to +0.078, and the model parameters come out
ahead in 14 % of resamples; see "Who is being compared" below. "No better" is
what 79 children can support.)

This is worth stating in full because the literature on decision models in
ADHD reports reduced drift rate as a finding in its own right. On these data it
carries no information that accuracy did not already carry.

What the model might add is separation of causes rather than discrimination.
Accuracy alone cannot tell you whether a child is slower at accumulating
evidence or simply demands less of it before committing; the model can, at
the cost of assuming the model. An earlier version of this page claimed the
boundary *a* "correlates with reaction-time variability (−0.55) and not
primarily with accuracy". That was wrong by the repository's own numbers:
*a* correlates 0.67 with accuracy, more than with variability, and its group
difference goes with accuracy (see "What the boundary restates" below).

### What the boundary restates

Read from the per-child fits in
[`results/cohort_fits.json`](results/cohort_fits.json)
(`results/boundary_check.json`; computed 2026-10-30).

**The identity first.** The likelihood pins the probability of a correct
response, sigmoid(*v*·*a*), to each child's share of correct answers, so
*w* = *v*·*a* is logit(accuracy) by construction, up to what the timing adds:
sigmoid(*w*) differs from accuracy by 0.0002 on average over the 79 children,
sd 0.064, at most 0.138. The "0.95" above is the correlation on the wrong
scale: the drift correlates **0.98 with logit(accuracy)** (*w* 0.97). The
drift is not a finding about accuracy; it is accuracy, transformed. (*Re-read
2026-12-18:* the transform is not the identity — *w* runs at 1.94 times
logit(accuracy), and the 0.0002 is where the two lines cross; see "Within
the ADHD group, and what the identity hides" below.)

**The boundary.** The correlation with reaction-time variability is real
(−0.55) but the one with accuracy is larger (0.67; Spearman 0.79 against
−0.63), and accuracy and variability correlate −0.65 with each other, so the
two are mostly one correlation. Holding accuracy, the boundary's partial
correlation with variability is **−0.20** (95 % CI −0.41 to +0.02, *p* =
0.07); holding variability, its partial correlation with accuracy is **+0.49**
(+0.30 to +0.64). Accuracy explains 45 % of the variance of *a*, variability
31 %, both together 47 % — variability adds two points. Within the ADHD group
alone the order reverses (variability −0.63, accuracy 0.54; controls 0.71 and
−0.49), so the claim survives as a statement about 35 children and fails for
the 79. (*Re-read 2026-12-18:* the reversal of the raw order rests on one
child — without the child at drift 0.13 it is 0.66 against −0.63 — and the
difference from the controls is within chance; what does hold inside the
ADHD group is the partial correlation with variability, −0.47, where the
controls read −0.04. Next section.)

**The group difference in *a* is carried by accuracy.** Residualised on
accuracy across all 79 children, the boundary's Cohen's *d* goes from −0.82 to
**−0.23** (*p* = 0.68). The other two parameters go the same way: drift
−0.87 → +0.08, non-decision time −0.55 → −0.11, and reaction-time
variability itself +0.64 → +0.05. Nothing in the three-parameter description
separates the groups once the share of correct answers is taken out.

| Features | LOO AUC |
|---|---|
| accuracy alone | 0.729 |
| accuracy + boundary *a* | 0.729 |
| accuracy + drift *v* | 0.726 |
| accuracy + non-decision *t₀* | 0.710 |
| *w* = *v*·*a* alone | 0.715 |
| drift *v* alone | 0.704 |
| boundary *a* alone | 0.679 |
| boundary *a* + RT variability | 0.681 |
| RT variability alone | 0.640 |
| non-decision *t₀* alone | 0.606 |

Same pipeline as the table above (standardised logistic regression,
leave-one-out). Adding the boundary to accuracy changes the AUC in the fourth
decimal (0.7292 → 0.7286). The boundary on its own classifies at 0.68, below
accuracy, and adding variability to it buys 0.001.

**What this does not show.** It does not show that the boundary measures
nothing — within the ADHD group it tracks variability once accuracy is held
(the partial, not the raw order; next section), and a task with accuracy at
ceiling would be the place to see what is left. It does not test the model's
fit (see Caveats: the median child is a poor fit). Partial correlations are
linear; the residualising is a least-squares line on all 79 children, groups
pooled. The LOO AUCs here have the same two-tenths intervals as the table in
"Who is being compared"; the *differences* from accuracy alone are much
narrower — the next section has them.

### Within the ADHD group, and what the identity hides

Three things the section above left open, read from the same per-child fits
(`results/within_group_check.json`; computed 2026-12-18). Intervals are
child-level bootstraps (5 000 resamples); the permutation tests shuffle the
diagnosis labels (20 000).

**1. The within-ADHD reversal is one child; the partial is not.**

| group | *n* | *a* ~ accuracy | *a* ~ variability | partial: variability, given accuracy | partial: accuracy, given variability |
|---|---|---|---|---|---|
| ADHD, all 35 | 35 | +0.54 [+0.30, +0.77] | −0.63 [−0.80, −0.43] | −0.47 [−0.71, −0.13] | +0.29 [−0.07, +0.62] |
| ADHD, the 31 medicated | 31 | +0.59 [+0.32, +0.83] | −0.63 [−0.80, −0.38] | −0.46 [−0.71, −0.04] | +0.39 [+0.03, +0.74] |
| ADHD without the child at drift 0.13 | 34 | +0.66 [+0.52, +0.79] | −0.63 [−0.80, −0.43] | −0.36 [−0.64, −0.05] | +0.42 [+0.11, +0.68] |
| controls, 44 | 44 | +0.71 [+0.61, +0.80] | −0.49 [−0.69, −0.23] | −0.04 [−0.39, +0.32] | +0.59 [+0.39, +0.76] |

On all 35 the raw order does reverse (0.54 against −0.63), as the section
above says. Leave one child out at a time and the accuracy correlation runs
0.51 to 0.66; the far end is the child with drift 0.13 (sub-01: accuracy
0.53, the lowest in the cohort), and without that one child the two are
level, **0.66 against −0.63**. The 31 medicated read 0.59 against −0.63. So
the reversal of the raw order is a statement about one child's position in a
scatter of 35. Against the controls, neither raw correlation differs by more
than chance:

| quantity | ADHD − control | permutation *p* |
|---|---|---|
| *a* ~ accuracy | −0.17 | 0.09 |
| *a* ~ variability | −0.14 | 0.30 |
| partial, variability given accuracy | −0.43 | 0.10 |
| partial, accuracy given variability | −0.31 | 0.06 |

What does sit in the ADHD group and not in the controls is the partial:
holding accuracy, the boundary still tracks variability at **−0.47 [−0.71,
−0.13]** on all 35, −0.46 on the medicated and −0.36 [−0.64, −0.05] without
the one child — clear of zero every way — where the controls read **−0.04
[−0.39, +0.32]**. In the controls the boundary is accuracy and nothing else
(partial with accuracy +0.59 [+0.39, +0.76]); in the ADHD group it carries a
second thing. Whether the two groups really differ in this is a
35-against-44 question the data answer at *p* = 0.10 — plausible, not shown.
Accuracy is not more compressed in the ADHD group (sd 0.090 against 0.074),
so range restriction does not explain the controls' zero.

**2. The identity is a stretch.** The section above says *w* = *v*·*a* is
logit(accuracy) "by construction, up to what the timing adds", with
sigmoid(*w*) within 0.0002 of accuracy on average. The average hides the
shape. Regressed on logit(accuracy), **w = 1.94 · logit(accuracy) − 1.22**
(slope bootstrap 1.81 to 2.10), and sigmoid(*w*) on accuracy has slope 1.55,
crossing the identity at accuracy 0.82. Every child in the upper half of the
accuracy range (39 of 39 above the median) has sigmoid(*w*) *above* accuracy,
and only 9 of the 40 at or below the median do; by accuracy tercile the mean
deviation is −0.081 / +0.028 / +0.053; 22 children are more than 0.05 above,
21 more than 0.05 below. The error count pins *w* to logit(accuracy) in the
likelihood; the correct-response times pull it outward, about twice as far
from zero as the error count alone would put it. So "accuracy, transformed"
is right about the correlation (0.97) and wrong about the transform: what the
timing adds is systematic, not scatter. Raw, the deviation correlates −0.69
with variability and +0.64 with the trial count, but both are accuracy by
another route (it correlates +0.77 with accuracy itself); holding accuracy:

| correlate of sigmoid(*w*) − accuracy, given accuracy | partial *r* [95 % CI] |
|---|---|
| reaction-time variability | −0.38 [−0.57, −0.14] |
| mean reaction time | +0.34 [+0.08, +0.53] |
| KS misfit of the child's fit | +0.30 [−0.03, +0.56] |
| usable trials | +0.13 [−0.08, +0.34] |
| non-decision time | +0.11 [−0.07, +0.28] |

A child with more variable reaction times gets a *w* nearer logit(accuracy)
or below it; a slower child a *w* further out; the worse the child's
distributional fit, the further out as well (+0.30, interval touching zero) —
the stretch is at least partly misfit, and the data do not say how much. By
group, the deviation is lower in the ADHD group (−0.020 against +0.016,
*d* = −0.58, *p* = 0.011), but holding accuracy *d* = +0.19 — the group
difference is the accuracy difference, again. As a classifier the deviation
alone scores LOO AUC 0.62, and accuracy + deviation 0.719, below accuracy
alone (0.729): the stretch carries no diagnosis.

**3. The intervals the 10-30 table did not have.** Same bootstrap as "How
wide the AUC table is" below (5 000 stratified resamples, paired across
feature sets):

| Features | LOO AUC | 95 % CI | accuracy − this | 95 % CI | resamples where this beats accuracy |
|---|---|---|---|---|---|
| accuracy alone | 0.729 | 0.61 – 0.83 | — | — | — |
| accuracy + boundary *a* | 0.729 | 0.61 – 0.83 | +0.001 | −0.032 – +0.032 | 47 % |
| accuracy + drift *v* | 0.726 | 0.61 – 0.83 | +0.003 | +0.000 – +0.010 | 0 % |
| accuracy + non-decision *t₀* | 0.710 | 0.59 – 0.82 | +0.019 | −0.006 – +0.049 | 7 % |
| *w* = *v*·*a* alone | 0.715 | 0.60 – 0.82 | +0.014 | −0.010 – +0.040 | 13 % |
| drift *v* alone | 0.704 | 0.58 – 0.82 | +0.025 | +0.001 – +0.053 | 2 % |
| boundary *a* alone | 0.679 | 0.56 – 0.79 | +0.050 | −0.034 – +0.136 | 12 % |
| boundary *a* + RT variability | 0.681 | 0.56 – 0.79 | +0.049 | −0.025 – +0.123 | 10 % |
| RT variability alone | 0.640 | 0.51 – 0.76 | +0.089 | −0.009 – +0.191 | 4 % |
| non-decision *t₀* alone | 0.606 | 0.48 – 0.73 | +0.123 | +0.008 – +0.244 | 2 % |

The AUCs are all two tenths wide, as the section above said. The differences
are not: adding the boundary to accuracy is +0.001 with an interval of
±0.03, and the boundary helps in 47 % of resamples — a coin; adding the drift
leaves accuracy alone ahead or level in 4 990 of 5 000 resamples, by 0.000 to
0.010; and the drift *alone* is behind accuracy in 98 % of resamples with an
interval clear of zero (+0.001 to +0.053), as is non-decision time alone
(behind by 0.12 [0.01, 0.24]) — the two comparisons in either table where a
model parameter loses to accuracy reliably, where the three-parameter set did
not (−0.021 to +0.078). The boundary alone, *w* alone, variability alone and
boundary + variability all straddle zero.

**What this does not show.** It does not show that the boundary's second
correlation in the ADHD group is a property of ADHD rather than of
medication (31 of the 35) or of these 35 children; the group difference in
the partial is *p* = 0.10. The stretch is read from the fitted *w*, not from a
re-fit — whether it survives across-trial variability or error reaction
times in the likelihood is the question the Caveats already ask. The
bootstrap resamples the out-of-fold probabilities, not the fits. All
intervals are percentile intervals on 35, 44 or 79 children.

### Who is being compared

Three things the group table above does not say, read from the per-child
fits in [`results/cohort_fits.json`](results/cohort_fits.json)
(`results/confounds_check.json`; computed 2026-09-29).

**Medication.** 31 of the 35 children in the ADHD group were on medication at
the time of testing; none of the 44 controls were. The contrast in every row
of the table is therefore *medicated ADHD versus unmedicated control*, and the
data cannot separate the diagnosis from the drug. The four unmedicated ADHD
children have a mean drift of 1.04 against 0.90 for the medicated 31, a
boundary of 1.38 against 1.47 — the same direction as the group difference,
but four children decide nothing. Stimulant medication is known to change
reaction-time distributions, so "reduced drift rate in ADHD" here may as
easily read "drift rate under medication".

*Added 2026-10-30, from `results/boundary_check.json`.* "Decide nothing" with
numbers: the four unmedicated children's drifts are 1.12, 0.13, 1.32 and
1.58, which sit at the 30th, 0th, 34th and 52nd percentiles of the 44
controls — three near the control median and one below every control, so
the mean of 1.04 is pulled down by one child. Exact Mann-Whitney against the controls: drift
*p* = 0.18, non-decision time 0.36, accuracy 0.24. The two measures on which
the four do sit together are the **boundary (1.33, 1.33, 1.52, 1.34 — three at
the 7th percentile of controls; *p* = 0.020)** and reaction-time variability
(95th, 100th, 59th, 77th percentiles; *p* = 0.028), the two the boundary
section above ties together — on ten measures tested, with no correction.
Medicated against unmedicated inside the ADHD group: *p* ≥ 0.19 on every
measure. Four against 44 has a power of **0.37** to find the published drift
effect (*d* = 0.87) and needs *d* = 1.49 for 80 %; sixteen unmedicated
children would give 0.84. The smallest two-sided *p* the exact test can
return at 4 vs 44 is 1 in 97 290, so the test is not what limits it.

**Age is not the explanation.** The groups are matched: 10.3 ± 0.9 years
(ADHD) against 10.5 ± 1.0 (control), *d* = −0.19, *p* = 0.44. Residualising
every measure on age across all 79 children moves the effect sizes by at most
0.03: drift −0.87 → −0.85, boundary −0.82 → −0.79, non-decision −0.55 → −0.56.
Drift rises with age (*r* = 0.32) but the groups are the same age.

**Trial counts differ by group.** "A median of 639 usable correct trials" is
555 for the ADHD group and 672 for controls (*p* = 0.003). Usable trials are
correct trials, so this is accuracy by another route (*r* = 0.76 between the
two), and the drift rate correlates 0.75 with the trial count for the same
reason. It is not a separate confound, but a reader comparing fit quality
across groups should know that the ADHD fits rest on fewer trials.

**How wide the AUC table is.** Out-of-fold probabilities resampled over
children (5 000 stratified draws, paired across feature sets):

| Features | LOO AUC | 95 % CI | accuracy − this | 95 % CI |
|---|---|---|---|---|
| accuracy alone | 0.729 | 0.61 – 0.83 | — | — |
| accuracy + RT variability | 0.712 | 0.59 – 0.82 | +0.017 | +0.002 – +0.036 |
| four classical measures | 0.712 | 0.60 – 0.82 | +0.017 | −0.032 – +0.066 |
| three model parameters | 0.703 | 0.59 – 0.81 | +0.027 | −0.021 – +0.078 |
| model parameters + accuracy | 0.713 | 0.60 – 0.82 | +0.016 | −0.029 – +0.064 |

Every interval is two tenths wide. The only difference that clears zero is
the one where adding reaction-time variability to accuracy *hurts*, and it
clears it by 0.002. The claim the table supports is that none of the richer
feature sets beats accuracy; it does not support ranking them.

*Added 2026-10-30.* The age adjustment above was given for the effect sizes
only. With every feature residualised on age (least-squares line, all 79
children) the LOO AUCs are: accuracy alone 0.729 → **0.715**, accuracy +
RT variability 0.712 → 0.701, four classical measures 0.712 → 0.700, three
model parameters 0.703 → 0.700, model + accuracy 0.713 → 0.705. The order is
kept, every set moves by ≤ 0.015, and the gap between accuracy and the
model parameters narrows from 0.027 to 0.015. Age on its own classifies at
0.43 — below chance — and adding it as a feature lowers every set
(0.687–0.709).

## Caveats

![Example fits](figures/04_example_fit.png)

The fitted density peaks earlier and decays more slowly than the data.
Quantified as a Kolmogorov-Smirnov distance between the empirical and model
distributions, the median child sits at **0.204**. That is a poor fit, not a
marginal one.

The obvious suspect was that each child's trials pool eight task conditions of
different difficulty, and that a mixture of eight decision processes is not a
decision process. That was tested by refitting the largest single condition per
child. **The misfit got worse, not better.** The median went 0.204 → 0.235, and
the fit improved for only 30 % of children. The explanation was wrong. The
extra parameters of a fuller model, across-trial variability in drift and
starting point, which Ratcliff's complete formulation includes and this one
omits, are the more likely cause.

The parameters above are therefore fitted with a model that demonstrably does
not describe these reaction-time distributions well. They should be read as a
three-number summary of distribution shape, not as measurements of a child's
cognition.

### What would make this worth more

- Across-trial variability in drift and starting point. This is the standard
  extension, and the one the misfit points at.
- Error reaction times, which this dataset has and this analysis discards. They
  identify the starting point, which is fixed at the midpoint here.
- A dataset where the model beats accuracy. That would need a task on which
  accuracy is near ceiling and all the information is in the timing.
- An unmedicated ADHD sample, or the same children on and off medication. With
  31 of 35 medicated here, the group differences above are as much a
  measurement of the drug as of the diagnosis.

## Page history

This page replaced an earlier description that framed the same work as games
for children with ADHD. It is not a game. It is a solver that reads
ADHD-relevant parameters out of reaction times, and I wanted the page to say
so.

Two errors of my own are recorded in the private repository and belong here
too. The first fit used correct-response times only. That left the boundary
unidentified, and every child ended up pinned at the upper bound of the
boundary parameter. The fix was to put the error count into the likelihood:
the probability of a correct response, sigmoid(v·a), pins the drift-boundary
product.

The second error was optimising the drift rate directly. That let the product
*w* run well beyond the range the solver was trained on, into a region where no
solution exists. The fix was to fit (*w*, *a*) and derive *v = w/a*. Parameter
recovery rose to the values in the table above only after that change.

The refuted explanation for the poor fit, pooled task conditions, is kept in
the repository as well and is described under Caveats.

## Sources

Data: OpenNeuro **ds002424**, working memory and reward in children with and
without ADHD. 79 children, trial-level onset, accuracy and response time.
Only the behavioural event files are used.

Model: Ratcliff (1978) for the two-boundary accumulation model; Navarro & Fuss
(2009) for the exact first-passage density used as the reference the solver is
checked against. The probability of a correct response from the midpoint,
sigmoid(v·a), is the standard gambler's-ruin result and is what lets accuracy
identify the drift-boundary product.

## Licence and contact

Documentation, figures and result files in this repository: CC BY 4.0. Source
code is held in a private repository, all rights reserved, and is available
under NDA.

**Prof. Dr. Dmitry Mikhaylov**, Abu Dhabi, UAE

[LinkedIn](https://www.linkedin.com/in/dmitry-mikhaylov) ·
[ORCID](https://orcid.org/0009-0009-2108-6820) ·
[Substack](https://dmitrymikhaylov.substack.com)
