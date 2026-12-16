# Platt scaling vs. isotonic regression: graphical and practical comparison, and how to check calibration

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
6. **Report it properly**: see [the checks below](#checking-a-models-calibration-the-metrics).

## Checking a model's calibration: the metrics

Calibration checks compare the predicted probability with the observed event rate. None of them measures ranking:
in the figure below all four forecasts have **the same AUC (0.809)**, because each is a monotone transform of the same
score, yet only one is calibrated. Code: `calibration_report(y, p)` in [`calibration.py`](calibration.py) returns
every number below (experiments 5–7).

![Reliability diagram and Brier decomposition for four forecasts with a known truth](figures/calibration_metrics.png)

The four forecasts: the **true probability** `p = σ(z)` on 25,000 cases with `z ~ N(−0.5, 1.5²)`, an
**over-confident** model `σ(2z)`, an **under-confident** one `σ(z/2)` and one with the **base rate off** `σ(z − 0.7)`.

### 1. Reliability diagram (calibration curve)

Bin the predictions, and for each bin plot the mean predicted probability (x) against the observed event rate (y).
A calibrated model lies on the 45° diagonal.

- **Reading it.** Below the diagonal at high `p` and above it at low `p` (a curve flatter than the diagonal): the
  model is **over-confident**, its probabilities are too extreme (blue). Steeper than the diagonal: **under-confident**
  (orange). Shifted up or down everywhere: the **base rate** is wrong (green, which predicts too few events).
- **Bins.** **Equal-width** bins (`[0, 0.1), [0.1, 0.2), …`) are easy to read but leave bins nearly empty when the
  scores cluster, and an empty-ish bin is pure noise. **Equal-count** (quantile) bins give every point the same
  precision; the figures here use them. Show the number of cases per bin (a histogram under the plot, or point size),
  and add bootstrap bands if decisions depend on it.
- **Smooth alternative.** A LOESS or spline fit of `y` on `p` (the "smoothed calibration curve" of the clinical
  prediction literature, Austin & Steyerberg 2014) avoids choosing bins.

### 2. ECE and MCE

With bins `B_1, …, B_M`, `acc(B_m)` = the observed event rate in bin `m` and `conf(B_m)` = its mean predicted
probability (the names come from multi-class top-label calibration, Guo et al. 2017; in the binary case they are the
y and x of the reliability diagram):

- **ECE** `= Σ_m (|B_m| / n) · |acc(B_m) − conf(B_m)|`: the weighted mean vertical distance to the diagonal.
- **MCE** `= max_m |acc(B_m) − conf(B_m)|`: the worst bin, unweighted. Relevant when any region of the scale is
  used for high-stakes decisions, but very noisy because a bin of 20 cases counts as much as a bin of 20,000.

| forecast | ECE (equal-width) | ECE (equal-count) | MCE (equal-width) |
| --- | ---: | ---: | ---: |
| true probability | 0.006 | 0.006 | 0.015 |
| over-confident | 0.102 | 0.102 | 0.137 |
| under-confident | 0.097 | 0.097 | 0.143 |
| base rate off | 0.113 | 0.113 | 0.177 |

**ECE depends on the binning and is biased upward.** For the *true* probability, which has zero calibration error by
construction, ECE grows with the number of bins because each bin has fewer cases and its noise does not average out:

| bins | 5 | 10 | 15 | 20 | 50 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ECE of the true probability (25,000 cases) | 0.005 | 0.006 | 0.009 | 0.008 | 0.014 | 0.019 |

So quote the number and type of bins, compare models only with the same binning and test set, and treat an ECE near
this noise floor as "calibrated within the noise." ECE also lets errors in opposite directions inside one bin cancel.

### 3. Brier score decomposition

The Brier score `(1/N) Σ (p_i − y_i)²` is a proper scoring rule. Murphy (1973) splits it, over groups `k` of
forecasts with `n_k` cases, mean forecast `p̄_k`, event rate `ȳ_k`, and overall rate `ȳ`:

```
Brier = reliability − resolution + uncertainty
reliability = Σ_k (n_k/N) (p̄_k − ȳ_k)²     calibration error: 0 is best
resolution  = Σ_k (n_k/N) (ȳ_k − ȳ)²       how much the groups' event rates differ from the base rate: higher is better
uncertainty = ȳ (1 − ȳ)                    fixed by the data: the Brier score of always predicting ȳ
```

- **Reliability** is the calibration part (it is a squared, weighted ECE). **Resolution** is the discrimination
  part: a model that always predicts the base rate is perfectly calibrated (reliability 0) and useless
  (resolution 0). **Uncertainty** does not depend on the model, so it only sets the scale: `1 − Brier/uncertainty`
  is the **Brier skill score**.
- In the figure, the four forecasts have almost the same resolution (0.066–0.068: same ranking, same information)
  and differ only in reliability (0.000 vs. 0.011–0.015). That is the separation of ranking from probability accuracy
  the decomposition is for.
- The identity is exact when the groups are the distinct forecast values. With bins, forecasts that differ inside a
  bin leave a small remainder (Stephenson et al. 2008); `brier_decomposition` returns it as `within_bin`
  (here about −0.001, against a Brier score of 0.17–0.19).
- **Recalibration can only reduce reliability.** A monotone recalibration keeps the ranking, so resolution moves
  little; for naive Bayes, isotonic took reliability from 0.047 to 0.001 and resolution only from 0.065 to 0.073.

### 4. Logistic recalibration: calibration intercept and slope

Fit a logistic regression of the outcome on the logit of the prediction (Cox 1958):

```
logit P(y = 1 | p̂) = α + β · logit(p̂)
```

A calibrated model has `α = 0, β = 1`. This is the Platt map, used as a test instead of a fix.

- **Calibration slope** `β` (from the joint fit). `β < 1`: predictions too extreme, **over-confident**, the usual
  sign of an overfit model; `β > 1`: too moderate, under-confident. Recovered here: 0.49 for the `logit × 2` model
  (truth 0.5), 1.96 for `logit × 0.5` (truth 2), 0.98 for the true probability.
- **Calibration-in-the-large (CITL)**: refit the intercept with `β` fixed at 1 (`logit p̂` as an offset). It asks
  whether the average prediction matches the average outcome. `α > 0` means the model predicts **too few** events;
  `< 0`, too many. Recovered: +0.69 for the `logit − 0.7` model (truth +0.7), −0.01 for the true probability. (The
  intercept of the joint fit is not CITL: it depends on where `logit p̂ = 0` sits relative to the data.)
- **Test.** A likelihood-ratio test of `α = 0, β = 1` jointly (2 df) or of the intercept alone (1 df). The true
  probability gives LR 2.5, p = 0.29; each distorted model gives LR > 1,600.
- **Large samples reject small misfits.** On 25,000 test cases the joint test rejects even the recalibrated models
  (random forest after Platt: slope 0.98, CITL +0.08, p = 0.001). Report the estimates of `α` and `β` with
  confidence intervals, and judge whether the size of the miscalibration matters, rather than relying on the p-value.
  The Hosmer–Lemeshow test has the same problem and also depends on the bins (see
  [goodness-of-fit tests](#goodness-of-fit-tests-does-the-model-fit) below).
- This is the standard check for clinical prediction models (Van Calster et al. 2016, 2019: "weak calibration" means
  `α = 0, β = 1`; "moderate" means the calibration curve is on the diagonal).

### The checks on the two real models (25,000 test cases, 10 bins)

| model | calibration | AUC | ECE | MCE | Brier reliability | resolution | slope | CITL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| naive Bayes | none | 0.808 | 0.208 | 0.353 | 0.047 | 0.065 | **0.23** | **+1.63** |
| | Platt | 0.808 | 0.038 | 0.141 | 0.003 | 0.070 | 0.95 | +0.03 |
| | isotonic | 0.809 | 0.023 | 0.053 | 0.001 | 0.073 | 0.91 | +0.04 |
| random forest | none | 0.961 | 0.032 | 0.103 | 0.002 | 0.186 | **1.20** | +0.04 |
| | Platt | 0.961 | 0.011 | 0.066 | 0.0005 | 0.186 | 0.98 | +0.08 |
| | isotonic | 0.961 | 0.011 | 0.068 | 0.0003 | 0.186 | 0.96 | +0.09 |

The slope gives the diagnosis in one number: naive Bayes is badly over-confident (0.23), the forest mildly
under-confident (1.20), matching the reliability diagrams above. The naive Bayes CITL of +1.63 is not only its base
rate (mean prediction 0.40 against an event rate of 0.50): with a slope this far from 1, forcing `β = 1` leaves the
intercept to absorb the misfit, so read CITL as a clean summary only once the slope is near 1. The isotonic slope of
0.91 is partly its exact 0/1 outputs (0.8% of cases), but it is still 0.92 without them: a step function is not
linear in logit space, so one slope summarises it only roughly.

### Which checks to report

1. A **reliability diagram** with equal-count bins and the count per bin, on a held-out test set.
2. **Calibration slope and CITL** with confidence intervals: the most informative two numbers, and they say which
   way the model is wrong.
3. **Log loss or Brier score** (proper scores, with a bootstrap interval), plus the Brier decomposition to show how
   much is calibration and how much is discrimination.
4. **ECE** (and MCE where the worst region matters), with the binning stated.
5. A **goodness-of-fit test** (Cox's joint test; Hosmer–Lemeshow if a reviewer expects it), read together with the
   estimates in 2, never alone.
6. **AUC separately**, for ranking. None of the above replaces it, and it replaces none of them.

## Goodness-of-fit tests: does the model fit?

A goodness-of-fit (GOF) test asks whether the data are consistent with the model's own probabilities:

```
H₀:  P(y = 1 | x) = p̂(x)   for every x       (one sample of pairs (p̂ᵢ, yᵢ); the model supplies the expected values)
```

Rejecting says the model's probabilities are wrong somewhere. Not rejecting does not say the model is good: the test
may lack power, and a model that always predicts the base rate fits perfectly. Two tests are standard for binary
outcomes.

### Cox's logistic recalibration test

The intercept / slope fit of [section 4](#4-logistic-recalibration-calibration-intercept-and-slope) is also a test:
a likelihood-ratio test of `α = 0, β = 1` (2 df). It tests one specific, two-parameter kind of misfit (wrong base
rate, wrong spread), so it is powerful against those and blind to everything else, such as a curve that crosses the
diagonal twice.

**It is useless in-sample for logistic regression.** The maximum-likelihood score equations of a logistic model with
an intercept force `Σ p̂ᵢ = Σ yᵢ` and `Σ p̂ᵢ zᵢ = Σ yᵢ zᵢ` for its own linear predictor `zᵢ`, so on the training data
the recalibration fit returns exactly `α = 0, β = 1` (checked in experiment 8: slope 1.000, p = 1.0, for a model
that is badly misspecified). It is a test for **validation** data or for a model fit by something else.

### Hosmer–Lemeshow test

Hosmer & Lemeshow (1980): sort the cases by `p̂`, cut them into `g` groups of equal size (usually deciles), and
compare observed with expected event counts in each group with a Pearson `χ²`:

```
H = Σ_g (O_g − E_g)² / (E_g (1 − E_g/n_g)),    E_g = Σ_{i in g} p̂ᵢ,   O_g = Σ_{i in g} yᵢ
H ~ χ²(g − 2)  on the data the model was fit on;   χ²(g)  on independent validation data
```

`hosmer_lemeshow(y, p, groups, external)` in [`calibration.py`](calibration.py). The `χ²` here compares observed
counts with counts **the model predicts**; it is a goodness-of-fit `χ²`, not the homogeneity `χ²` that compares two
observed samples.

**In-sample, where HL was designed to work** (experiment 8): a logistic regression on `x` when the truth has an `x²`
term, 5,000 cases.

| model | HL (10 groups, 8 df) | p | Cox slope, p | mean p̂ vs. mean y |
| --- | ---: | ---: | --- | --- |
| logistic on `x` (misspecified) | 554.3 | 10⁻¹¹⁴ | 1.000, p = 1.0 | 0.367 vs. 0.367 |
| logistic on `x, x²` (correct) | 7.0 | 0.54 | 1.000, p = 1.0 | 0.367 vs. 0.367 |

Both models are calibrated in the large and Cox cannot tell them apart; HL sees the missing curvature because it
compares counts across the whole range of `p̂`.

**Its weaknesses**:

- **It depends on the grouping.** One sample of 1,500 cases from a mildly over-confident model (true logit =
  0.85 × the model's), tested on validation data:

  | groups | 5 | 8 | 10 | 12 | 15 | 20 | 30 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | HL p-value | 0.011 | 0.018 | 0.006 | 0.031 | **0.060** | 0.008 | **0.154** |

  The verdict at 5% changes with an arbitrary choice; Cox's test on the same sample gives p = 0.006. Ties in `p̂` make
  the groups depend on the sort order as well (Hosmer et al. 1997).
- **Power grows with n, so large samples reject everything.** Rejection rate at 5%, 200 repeats:

  | n | HL, slope-0.85 model | Cox, slope-0.85 model | HL, calibrated | Cox, calibrated |
  | ---: | ---: | ---: | ---: | ---: |
  | 500 | 0.23 | 0.27 | 0.04 | 0.06 |
  | 2,000 | 0.59 | 0.79 | 0.05 | 0.05 |
  | 10,000 | 1.00 | 1.00 | 0.03 | 0.03 |
  | 50,000 | 1.00 | 1.00 | 0.05 | 0.07 |

  Both tests hold their 5% level on a calibrated model. Against this two-parameter misfit Cox is more powerful, as
  expected; HL spends 10 degrees of freedom looking for any shape. With small samples neither finds a real misfit;
  with 10,000 cases both find a misfit that may not matter. Report effect sizes (slope, CITL, ECE, the reliability
  diagram) next to any p-value.
- **One number, no direction.** `H` says the fit is off, not where; the table of `O_g` and `E_g` (returned by the
  function) and the reliability diagram do.

Alternatives: Spiegelhalter's `z` test (one df, based on the Brier score), the le Cessie–van Houwelingen smoothed
residual test, and for in-sample logistic models the Osius–Rojek or Stukel tests (Hosmer et al. 1997 compare them).

## Goodness of fit is not a comparison of two distributions

The drift tests in [the distribution-shift note](distribution-shift-tests.md) (KS, Anderson–Darling, the
homogeneity `χ²`, MMD, C2ST, PSI) answer a different question:

| | **Goodness of fit** (this note) | **Two-sample test** (distribution-shift note) |
| --- | --- | --- |
| Question | are the model's probabilities right? | did a distribution change? |
| H₀ | `P(y = 1 \| x) = p̂(x)` | `P_reference = P_new` |
| Data | one sample of pairs `(p̂ᵢ, yᵢ)`, **labels needed** | two samples of the same variable (features, scores, labels); labels not needed for input drift |
| Role of the model | supplies the expected values | none (it is just one more variable you can monitor) |
| Examples | Cox recalibration test, Hosmer–Lemeshow, Spiegelhalter, reliability diagram | KS, AD, `χ²` homogeneity, MMD, C2ST, PSI |
| Rejection means | the model is wrong for this population | this population differs from the reference |

The two can disagree in both directions. A model trained on reference data (`x ~ N(0, 1)`,
`P(y | x) = σ(x − 1)`), scored on three new samples of 20,000 (experiment 9):

| new sample | KS on `x` (two-sample) | HL (GOF) | Cox (GOF) | slope | CITL | mean p̂ / mean y |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| no change | p = 0.46 | p = 0.37 | p = 0.63 | 1.01 | +0.01 | 0.30 / 0.31 |
| **covariate shift**: `x ~ N(1, 1)`, same `P(y \| x)` | **p ≈ 0** | p = 0.08 | p = 0.62 | 0.99 | +0.01 | 0.50 / 0.50 |
| **concept drift**: same `x`, `P(y \| x) = σ(0.4x − 0.2)` | p = 0.57 | **p ≈ 0** | **p ≈ 0** | 0.41 | +0.77 | 0.30 / 0.45 |

- **Covariate shift**: the inputs moved, so the two-sample test fires, but the model is still correct for every `x`,
  so the GOF tests pass. Nothing needs fixing (though the operating threshold may need revisiting, since the
  positive rate went from 0.30 to 0.50).
- **Concept drift**: the inputs did not move, so every input-drift test is silent; only a GOF test on newly
  labelled data finds that the model is wrong (slope 0.41: the model is now over-confident).
- So **monitor both**: two-sample tests on inputs and scores (cheap, no labels, early warning), and GOF tests on
  labelled data as it arrives (the only way to see `P(y | x)` change). A two-sample test on `p̂` alone is a check on
  the score distribution, not on calibration: it cannot tell a shifted population with a correct model from a wrong
  model.

## References

- J. Platt (1999). *Probabilistic outputs for support vector machines and comparisons to regularized likelihood
  methods.*
- B. Zadrozny, C. Elkan (2002). *Transforming classifier scores into accurate multiclass probability estimates.* KDD.
- A. Niculescu-Mizil, R. Caruana (2005). *Predicting good probabilities with supervised learning.* ICML.
- C. Guo, G. Pleiss, Y. Sun, K. Weinberger (2017). *On calibration of modern neural networks.* ICML.
- M. Kull, T. Silva Filho, P. Flach (2017). *Beta calibration.* AISTATS.
- V. Vovk, I. Petej (2014). *Venn–Abers predictors.* UAI.
- A. H. Murphy (1973). *A new vector partition of the probability score.* J. Applied Meteorology.
- D. W. Hosmer, S. Lemeshow (1980). *Goodness of fit tests for the multiple logistic regression model.*
  Communications in Statistics: Theory and Methods.
- D. W. Hosmer, T. Hosmer, S. le Cessie, S. Lemeshow (1997). *A comparison of goodness-of-fit tests for the logistic
  regression model.* Statistics in Medicine.
- D. J. Spiegelhalter (1986). *Probabilistic prediction in patient management and clinical trials.* Statistics in
  Medicine.
- D. R. Cox (1958). *Two further applications of a model for binary regression.* Biometrika.
- D. B. Stephenson, C. A. S. Coelho, I. T. Jolliffe (2008). *Two extra components in the Brier score decomposition.*
  Weather and Forecasting.
- P. C. Austin, E. W. Steyerberg (2014). *Graphical assessment of internal and external calibration of logistic
  regression models by using loess smoothers.* Statistics in Medicine.
- B. Van Calster et al. (2016). *A calibration hierarchy for risk models was defined: from utopia to empirical data.*
  J. Clinical Epidemiology; and (2019) *Calibration: the Achilles heel of predictive analytics.* BMC Medicine.
- scikit-learn user guide, *Probability calibration* (`CalibratedClassifierCV`, `calibration_curve`).
