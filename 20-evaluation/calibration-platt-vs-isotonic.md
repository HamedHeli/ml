# Platt scaling vs. isotonic regression: graphical and practical comparison

**Beyond the slides; builds on CPSC 340 L18–L19 (linear classifiers, logistic loss) and CPSC 440 lecture 4** ·
[back to 20 Evaluation](README.md)

A classifier is **calibrated** when, among all cases it scores `p`, a fraction `p` are positive:
`P(y = 1 | p̂(x) = p) = p`. Ranking quality (AUC) and calibration are separate properties: a model can rank
perfectly and still say 0.9 when the truth is 0.3 (the unit bug in [`skew.py`](skew.py) is an example).
Calibration matters whenever the probability itself is used: thresholds chosen from costs, expected-value
decisions, risk scores shown to people, or probabilities fed into another model.

Both methods below are **post-hoc**: freeze the model, take its score `s` on a **held-out calibration set**, and
learn a monotone map `s ↦ p`. Monotone means the ranking is kept (up to ties), so AUC barely moves while the
probabilities get fixed.

Code: [`calibration.py`](calibration.py) (both calibrators from scratch, all numbers and figures below).
Run `python 20-evaluation/calibration.py --plot` (about 15 s).

## The two methods

| | **Platt scaling** (Platt 1999) | **Isotonic regression** (Zadrozny & Elkan 2002) |
| --- | --- | --- |
| Map | `p = σ(a·z + b)`, with `z` the model's margin or `logit(s)` | any non-decreasing step function `p = g(s)` |
| Parameters | 2 | up to one level per block (often 10–50) |
| Fit | logistic regression of `y` on `z` (Newton's method on log loss) | **pool adjacent violators** (PAV): least squares under the order constraint |
| Assumption | the distortion is a sigmoid in `z` (equivalently, `logit p` is linear in `z`) | only monotonicity |
| Bias / variance | high bias if the shape is wrong, low variance | no shape bias, high variance on small sets |
| Ranking | strictly monotone (if `a > 0`): AUC unchanged | flat steps create ties: AUC can drop a little |
| Ends of the range | never outputs exactly 0 or 1 | outputs the empirical frequency of the end blocks, often exactly 0 or 1 |
| Multi-class | one-vs-rest, or its one-parameter cousin **temperature scaling** for softmax networks | one-vs-rest, then renormalise |

**Platt details.** Platt replaces the 0/1 targets with `t₊ = (N₊ + 1)/(N₊ + 2)` and `t₋ = 1/(N₋ + 2)`, a small
prior that keeps `a, b` finite when the calibration set is tiny or separable. Fit on the **margin** (SVM decision
value, log-odds) rather than on a probability that has already been squashed: naive Bayes, for example, outputs
probabilities within 10⁻⁶ of 0 or 1 for 7.5% of the test cases below (0.1% are exactly 0.0 or 1.0 in floating point),
so `logit(s)` hits the clipping value and those cases tie. `calibration.py` fits naive Bayes on its log-odds.

**PAV in one paragraph.** Sort by score, start with one block per point, and walk left to right: whenever a block's
mean is not below the next block's mean, merge them into one block whose value is their weighted mean, and keep
merging backwards until the sequence is increasing. The result is the exact least-squares monotone fit, in `O(n)`
after sorting. Prediction interpolates linearly between the fitted points and is clipped outside the range seen in
calibration. Because isotonic regression only uses the order of `s`, fitting on `s`, `logit(s)` or the margin gives
the same calibrated probabilities.

## Graphically: what each method can represent

![Platt and isotonic maps against two true calibration maps](figures/calibration_maps.png)

Each panel draws 2,000 calibration points from a known truth (dashed): `s ~ Beta(1.2, 1.2)` and
`y ~ Bernoulli(true_map(s))`.

- **Left: sigmoid-shaped distortion**, `logit p = logit(s)/2.5 − 0.3`, a model that is over-confident by a
  factor 2.5. This is exactly a Platt map, and Platt recovers `a = 0.44, b = −0.34` (truth `0.4, −0.3`). Isotonic
  follows the same curve with 22 steps: right on average, noisy in detail.
- **Right: plateau distortion**, `p = 0.15 + 0.7·σ((s − 0.6)/0.04)`, a sharp rise with label noise at both ends.
  Platt's curve is forced through 0 and 1 at the extremes and cannot bend twice, so it misses the plateaus and the
  steep part at the same time. Isotonic tracks it. Note its **end effects**: the first and last blocks sit at 0.0 and
  1.0, because a handful of extreme points happened to be all negative or all positive.

## Practically: how much data each method needs

![Excess log loss vs. calibration-set size](figures/calibration_learning_curves.png)

Excess test log loss over the true probability, 40 repeats per size (`calibration.py`, experiment 2):

| calibration points | sigmoidal: Platt | sigmoidal: isotonic | plateau: Platt | plateau: isotonic |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.019 | 0.309 | **0.066** | 0.328 |
| 200 | 0.004 | 0.102 | **0.052** | 0.097 |
| 500 | 0.002 | 0.047 | 0.049 | 0.048 |
| 1,000 | 0.001 | 0.023 | 0.048 | **0.021** |
| 5,000 | 0.0002 | 0.005 | 0.047 | **0.005** |
| 20,000 | 0.0001 | 0.001 | 0.046 | **0.001** |

- When Platt's assumption is right, it wins at **every** size: it estimates 2 numbers, isotonic estimates a whole
  curve.
- When the assumption is wrong, Platt's error **stops falling** at its bias (0.046 here). Isotonic keeps improving
  and crosses over around **500 points** in this example. This
  is the source of the common rule of thumb (Niculescu-Mizil & Caruana 2005; the scikit-learn docs) that isotonic
  needs on the order of 1,000 calibration points.
- Isotonic's small-sample log loss is dominated by **exact 0 and 1 outputs**: one wrong label at a predicted 0.0
  costs `−log(10⁻⁶) ≈ 14` nats with the clipping used here. Brier score and ECE punish this far less, so check log
  loss if the probabilities feed anything downstream.

**Known distortions, 2,000 calibration points, 200,000 test points** (experiment 1):

| | sigmoidal: log loss | ECE | plateau: log loss | ECE |
| --- | ---: | ---: | ---: | ---: |
| uncalibrated | 0.718 | 0.130 | 0.537 | 0.119 |
| Platt | **0.641** | **0.011** | 0.519 | 0.103 |
| isotonic | 0.646 | 0.016 | **0.487** | **0.019** |
| true probability | 0.641 | 0.003 | 0.470 | 0.003 |

**Ties** (experiment 3): with 300 calibration points, isotonic collapses the score into 9 levels, test AUC goes from
0.659 to 0.652, and 3.5% of test cases get a probability of exactly 0 or 1. Platt leaves AUC at 0.659.

## On real models

![Reliability diagrams for naive Bayes and a random forest](figures/calibration_real_models.png)

`make_classification` with 20 features (4 informative, 10 redundant, 5% flipped labels): train on 10,000 rows,
calibrate on 5,000 held-out rows, test on 25,000 (experiment 4).

| model | calibration | log loss | Brier | ECE | AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Gaussian naive Bayes | none | 0.999 | 0.230 | 0.208 | 0.808 |
| | Platt | 0.543 | 0.181 | 0.046 | 0.808 |
| | isotonic | **0.530** | **0.177** | **0.022** | 0.809 |
| random forest | none | 0.244 | 0.066 | 0.033 | 0.961 |
| | Platt | 0.239 | 0.065 | 0.017 | 0.961 |
| | isotonic | **0.236** | **0.064** | **0.012** | 0.961 |

- **Naive Bayes** double-counts the 10 redundant features, so its probabilities are pushed to 0 and 1
  (over-confident). The distortion is not a clean sigmoid in the log-odds, so with 5,000 points isotonic does better.
- **Random forests** average votes from trees, and it is hard for every tree to agree on 0 or 1, so the forest's
  probabilities are pulled toward the middle (under-confident at the ends, the sigmoid-like shape Niculescu-Mizil &
  Caruana describe for bagged trees and boosting). Both calibrators help; the differences are small because the
  forest was nearly calibrated to begin with.
- AUC is unchanged by Platt and moves by at most 0.001 with isotonic: calibration fixes the probabilities, not the
  ranking.

## Which one to use

| Situation | Use |
| --- | --- |
| fewer than a few hundred calibration points | **Platt** (or temperature scaling); isotonic will overfit |
| SVMs, boosted trees, a single overconfident or underconfident network: sigmoid-shaped distortion | **Platt** |
| thousands of calibration points and an unknown or irregular distortion (naive Bayes, rule-based scores, plateaus) | **isotonic** |
| the ranking must stay strictly unchanged (ties are a problem, e.g. top-k selection) | **Platt** |
| multi-class softmax network | **temperature scaling** (Guo et al. 2017), then check per-class reliability |
| in between, or you want both properties | **beta calibration** (Kull et al. 2017, 3 parameters, includes the identity map), **smoothed or spline isotonic**, or **Venn–Abers** (Vovk & Petej 2014, isotonic with validity guarantees) |

When unsure, fit both on the calibration set and compare **log loss and a reliability diagram on a separate test
set**, not on the calibration set itself.

## If you used isotonic regression in a project: what to check

1. **Was it fit on data the model never trained on?** A model's scores on its own training set are too confident
   (a random forest's are close to 0/1), so the calibrator learns the wrong map. Use a held-out split, or
   cross-fitting: scikit-learn's `CalibratedClassifierCV(method="isotonic", cv=5)` fits one calibrator per fold on
   out-of-fold scores and averages them.
2. **How many calibration points, and how many positives?** What matters is the number of positives and negatives in
   the range where decisions are made. With rare positives, the top blocks are estimated from a few cases.
3. **Exact 0 or 1 outputs.** Count them. If downstream code takes logs or odds, clip to `[ε, 1 − ε]` or use a
   smoothed variant.
4. **Ties.** Count distinct output levels. If the probabilities are used to rank or to pick the top k, the flat steps
   decide the order arbitrarily inside each block; keep the raw score as a tie-breaker.
5. **Shift.** The calibrator maps scores to frequencies **in the calibration population**. When the base rate
   changes (label shift; see the drift material in this folder), calibration is the first thing to break, while AUC
   may stay fine. Monitor mean predicted vs. observed rate, and refit the calibrator on recent labelled data; that is
   much cheaper than retraining the model.
6. **Report it properly.** Reliability diagram with equal-count bins, ECE, and log loss or Brier score with a
   bootstrap interval. ECE depends on the binning, so quote the number of bins.

## Measuring calibration

- **Reliability diagram**: bin by predicted probability, plot the mean prediction against the observed frequency.
  Equal-width bins leave some bins nearly empty when scores cluster; equal-count bins (used in the real-model figure)
  avoid that.
- **ECE** `= Σ_b (n_b/n) |ȳ_b − p̄_b|`: easy to read, but depends on the bins and is biased upward on small test
  sets (the true probability scores 0.003, not 0, above).
- **Log loss and Brier score** are proper scoring rules: both are minimised by the true probability, both mix
  calibration and sharpness. Brier decomposes into reliability − resolution + uncertainty (Murphy 1973).

## References

- J. Platt (1999). *Probabilistic outputs for support vector machines and comparisons to regularized likelihood
  methods.*
- B. Zadrozny, C. Elkan (2002). *Transforming classifier scores into accurate multiclass probability estimates.* KDD.
- A. Niculescu-Mizil, R. Caruana (2005). *Predicting good probabilities with supervised learning.* ICML.
- C. Guo, G. Pleiss, Y. Sun, K. Weinberger (2017). *On calibration of modern neural networks.* ICML.
- M. Kull, T. Silva Filho, P. Flach (2017). *Beta calibration.* AISTATS.
- V. Vovk, I. Petej (2014). *Venn–Abers predictors.* UAI.
- scikit-learn user guide, *Probability calibration* (`CalibratedClassifierCV`, `calibration_curve`).
