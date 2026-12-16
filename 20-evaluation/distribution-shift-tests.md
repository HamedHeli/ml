# Detecting distribution shift: shift types, divergences, statistical tests and PSI

[back to the folder](README.md) · code that implements and compares every test below: [`shift_tests.py`](shift_tests.py) ·
related: [training-serving skew and PSI in practice](README.md#training-serving-skew),
[KL, cross-entropy and deviance](../06-linear-classifiers-and-kernels/logistic-loss-deviance-kl.md),
[kernels](../06-linear-classifiers-and-kernels/README.md)

**Where this comes from.** A summary from Hamed's chat on drift monitoring, organized by role: what can shift, how to
measure the gap between two distributions, and which test turns that gap into a p-value. This page keeps it, adds the
Population Stability Index, checks every formula in code, and fixes the places where the summary was wrong or loose
(listed in [Corrections](#corrections-to-the-original-summary)).

**The short version.** Decide *what* you suspect changed (`P(X)`, `P(Y)` or `P(Y | X)`), then pick a test that can see
that kind of change. No single detector sees all of them: in the experiment [below](#what-each-test-catches), the
marginal tests miss a correlation change, every input test misses concept drift, and only a labelled performance check
catches the latter.

## 1. Drift and shift types

Write the joint as `P(X, Y) = P(Y | X) P(X) = P(X | Y) P(Y)`. Each named shift says which factor moves and which stays
fixed (in the idealized case).

| Term | What shifts | What stays fixed (idealized) | Practical meaning |
| --- | --- | --- | --- |
| **Covariate shift** | inputs `P(X)` | the rule `P(Y \| X)` | the feature mix changes (e.g. the age distribution shifts); the learned mapping still holds where the supports overlap |
| **Label shift** (prior shift) | the target `P(Y)` | features within a class, `P(X \| Y)` | the base rate changes (e.g. prevalence rises) while what each class looks like stays put. `P(X)` shifts too, as a mixture with new weights |
| **Concept drift** | the rule `P(Y \| X)` | nothing is guaranteed; may come with or without a change in `P(X)` or `P(Y)` | the relationship between predictors and target changes, including when an omitted variable that affects `Y` changes its distribution |

What to do about each differs. Covariate shift: importance-weight the training loss by `p_new(x) / p_ref(x)` (the
C2ST classifier's odds estimate this ratio) or just retrain on recent data. Label shift: re-weight the predicted
probabilities by `π_new(y) / π_ref(y)` and renormalize; `π_new` can be estimated without labels from the confusion
matrix (black-box shift estimation). Concept drift: only new labels help, so retrain.

## 2. Distributions, divergences and distances

**CDF vs. ECDF.** The CDF is `F(x) = P(X ≤ x)`. The ECDF from a sample of size `n` is the step function
`F̂ₙ(x) = (1/n) Σᵢ 1(xᵢ ≤ x)`. At each `x`, `n F̂ₙ(x) ~ Binomial(n, F(x))`, so `Var F̂ₙ(x) = F(x)(1 − F(x)) / n`, which is
largest at the median and goes to 0 in the tails. Glivenko–Cantelli: `sup |F̂ₙ − F| → 0`.

**KL divergence.** `D_KL(P ‖ Q) = H(P, Q) − H(P) = Σₓ P(x) log(P(x) / Q(x))`: the extra nats paid for coding
samples of `P` with a code built for `Q`. It is asymmetric. **Forward** KL `D_KL(P ‖ Q)`, with `P` the data, blows up
wherever `Q` misses mass that `P` has, so fitting `Q` to it is **mode-covering**. **Reverse** KL `D_KL(Q ‖ P)` blows
up wherever `Q` puts mass that `P` lacks, so it is **mode-seeking**. As a drift score it has three practical problems:
it is infinite when a bin is empty in `Q` (smooth the counts), the plug-in estimate from binned data is biased upward
by about `(k − 1) / (2n)`, and it has no universal p-value. Use a permutation test, or its scaled version, the G-test.

**Wasserstein-1 (earth mover's) distance.** The minimum cost (mass × distance) of moving one distribution onto the
other. In 1D it is the area between the CDFs, `W₁ = ∫ |F(x) − G(x)| dx`. It is a true metric (symmetric, triangle
inequality), stays finite on disjoint supports (KL is infinite there), and is in the units of the feature, which makes
it a readable effect size: "the age distribution moved by 2.3 years". Get p-values by permutation.

**Deviance.** For counts compared with a reference distribution `P₀`, the likelihood-ratio statistic is
`2 [ℓ(P̂) − ℓ(P₀)] = 2N · D_KL(P̂ ‖ P₀)`. The factor 2 (not 1) is what makes it asymptotically `χ²` (Wilks). The
word "deviance" is used for related but different things in other places: GLM deviance is `2(ℓ_saturated − ℓ_model)`,
and the Bayesian DIC uses `−2 log p(y | θ)`. See the [logistic-loss note](../06-linear-classifiers-and-kernels/logistic-loss-deviance-kl.md).

### Population Stability Index (PSI)

PSI is the workhorse drift score in credit scoring and industry model monitoring. Bin a feature (or the model score)
using the **reference** sample, usually into 10 quantile bins so each holds 10% of the reference data. With `eᵦ` the
reference share and `aᵦ` the current share in bin `b`:

```
PSI = Σᵦ (aᵦ − eᵦ) ln(aᵦ / eᵦ) = D_KL(a ‖ e) + D_KL(e ‖ a)
```

So PSI is the **symmetrized KL** (Jeffreys divergence) between the two binned distributions. Every term is ≥ 0,
because `aᵦ − eᵦ` and `ln(aᵦ / eᵦ)` always have the same sign.

| PSI | Conventional reading |
| --- | --- |
| < 0.1 | no meaningful shift |
| 0.1 to 0.25 | moderate shift, investigate |
| > 0.25 | significant shift, act (retrain or recalibrate) |

Things to know before trusting those thresholds:

- **They ignore sample size.** With no shift at all, `(n m / (n + m)) · PSI` is asymptotically `χ²` with `k − 1`
  degrees of freedom when the reference has `n` rows and the current window `m`, so the mean null PSI is about
  `(k − 1)(1/n + 1/m)`. The simulation in [`shift_tests.py`](shift_tests.py) with 10 bins: mean null PSI is
  **0.20 at n = m = 100** (above the "moderate" threshold with nothing changed), 0.034 at 500 and 0.004 at 5000.
  For small windows, use a permutation or `χ²` p-value, not the fixed cut-offs.
- **Empty bins** make it infinite; add a small constant or merge bins.
- **It is 1D and binned.** It cannot see changes in correlation between features, or changes inside a bin. Binning
  by reference quantiles also gives the tails little resolution.
- **It measures change, not harm.** A large PSI on a feature the model barely uses does not matter. PSI of the
  **score** is the more direct check that predictions moved, and the README's `skew.py` shows PSI firing on real
  drift when the model is still fine, and staying at 0.00 on a stale cache that is badly wrong.
- Characteristic Stability Index (CSI) is the same formula applied to an input feature rather than the score.

## 3. Statistical tests and diagnostics

| Test / method | Best for | Key idea and output |
| --- | --- | --- |
| **Two-sample Kolmogorov–Smirnov (KS)** | 1D continuous shift | largest vertical gap between the ECDFs, `D = supₓ \|F̂₁(x) − F̂₂(x)\|`; distribution-free p-value from the Kolmogorov distribution with effective size `nm / (n + m)`. It weights every `x` equally, and null ECDF gaps are largest near the median, so it is most sensitive there and weak in the tails |
| **Anderson–Darling (AD), k-sample** | 1D continuous shift where tails matter | sums the squared ECDF gaps weighted by `1 / (H(x)(1 − H(x)))`, with `H` the pooled ECDF. That weight is the inverse of the null variance of an ECDF, so a gap in the tails counts more than the same gap at the median |
| **Chi-squared (`χ²`)** | categorical features, binned features, label proportions | `X² = Σ (O − E)² / E` against `χ²` with `k − 1` degrees of freedom (goodness of fit to fixed probabilities) or `(r − 1)(c − 1)` (homogeneity of two samples, a 2 × k table). Needs expected counts of about 5 or more; otherwise use exact or Monte Carlo p-values |
| **G-test** (log-likelihood ratio, `G²`) | the same settings as `χ²` | `G = 2 Σᵢ Oᵢ ln(Oᵢ / Eᵢ) = 2N · D_KL(P̂ ‖ P₀)`; asymptotically `χ²` and close to Pearson's `X²` when counts are large (`X²` is its second-order Taylor expansion) |
| **Permutation / bootstrap test** (with KL, `W₁`, PSI, …) | any statistic without a known null distribution | under H₀ the "reference" / "current" labels are exchangeable: shuffle them, recompute the statistic many times, and report `p = (1 + #{null ≥ observed}) / (1 + reps)` |
| **Classifier two-sample test (C2ST)** | multivariate covariate shift (the joint `P(X)`) | train a classifier to tell reference (0) from current (1) rows; out-of-fold AUC significantly above 0.5 (by permutation) means shift. Feature importances say *where*, and `p̂/(1 − p̂)` estimates the density ratio for reweighting. It only sees shifts the classifier can represent |
| **Maximum mean discrepancy (MMD)** | multivariate or nonlinear shift | distance between kernel mean embeddings, `MMD² = E k(x, x′) + E k(y, y′) − 2E k(x, y)`. With a characteristic kernel (e.g. Gaussian) `MMD = 0 ⟺ P = Q`. Bandwidth by the median heuristic; p-value by permutation |
| **AUC (c-statistic) comparison** (DeLong) | concept drift, performance monitoring (needs labels) | compare the model's ranking ability across time windows or strata. DeLong's paired test is for two AUCs on the **same** rows (e.g. two models); for two independent windows, compare with `z = (AUC₁ − AUC₂) / √(Var₁ + Var₂)` using DeLong's or Hanley–McNeil's variances |

**Two habits that apply to all of them.**

- **Significance is not importance.** With 10⁶ rows every test rejects for shifts nobody cares about; with 50 rows it
  misses large ones. Report an effect size next to the p-value (`W₁`, PSI, KS's `D`, C2ST AUC − 0.5).
- **Multiple testing.** Testing 200 features at α = 0.05 gives about 10 false alarms per check when nothing changed.
  Use Bonferroni (family-wise) or Benjamini–Hochberg (false discovery rate), or test one multivariate statistic.

## What each test catches

`python 20-evaluation/shift_tests.py` (about 20 s). Reference and current windows of 500 rows each, two standard normal
features, a logistic label with weights `(1.5, −1)`. The deployed model's score is `1.5 x₁ − x₂`. Per-feature
p-values are Bonferroni-corrected over the 2 features; `*` marks p < 0.05.

| Scenario (what changed) | KS | AD | label `χ²` | C2ST (AUC, p) | MMD | model AUC ref → new (p) | max PSI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mean of `x₁` + 0.3 (covariate) | **0.000** | **0.010** | **0.000** | 0.58, **0.010** | **0.005** | 0.83 → 0.88 (0.06) | 0.12 |
| `x₁` heavier tails, same mean and variance (covariate) | **0.001** | **0.010** | 0.26 | 0.53, 0.069 | **0.005** | 0.83 → 0.81 (0.38) | 0.20 |
| 70% positives, `P(X \| Y)` fixed (label shift) | **0.000** | **0.010** | **0.000** | 0.58, **0.010** | **0.005** | 0.83 → 0.85 (0.60) | 0.12 |
| correlation 0 → 0.7, same marginals (covariate) | 0.58 | 0.93 | 0.41 | 0.70, **0.010** | **0.005** | 0.83 → **0.72 (0.000)** | 0.04 |
| weights `(1.5, −1)` → `(0.3, −1)`, `P(X)` fixed (concept drift) | 0.52 | 1.00 | 0.38 | 0.46, 0.86 | 0.88 | 0.83 → **0.71 (0.000)** | 0.06 |

(AD and C2ST p-values bottom out at 0.010 because of the number of permutations.)

What to take from it:

- **Marginal tests cannot see a correlation change.** KS, AD and PSI test one feature at a time, and every marginal
  is still `N(0, 1)`. C2ST (with quadratic features) and MMD test the joint distribution and catch it.
- **Input tests cannot see concept drift.** `P(X)` did not change, so KS, AD, C2ST, MMD and PSI are all silent. Only
  the labelled AUC check catches it, and labels often arrive late.
- **An AUC drop does not prove concept drift.** The correlation-only shift is pure covariate shift, with `P(Y | X)`
  unchanged, yet the AUC fell from 0.83 to 0.72: the new population is harder to rank (the score `1.5 x₁ − x₂` has
  less spread when `x₁` and `x₂` move together). Shifts in case mix change discrimination on their own.
- **Label shift looks like covariate shift from the inputs.** `P(X)` is a mixture of the class-conditionals, so its
  weights moving shifts every input test. The label-proportion test identifies the cause, once labels are in.
- **The C2ST is only as good as its classifier.** A logistic regression on `x`, `x²` and `x₁x₂` missed the
  heavier tails (p = 0.069); a richer classifier or MMD catches them.

**KS vs. AD on a tail-only change.** `N(0, 1)` against a Student-`t₃` rescaled to variance 1 (same mean and variance,
heavier tails). Rejection rate at α = 0.05 over 300 repeats:

| n per sample | KS | AD |
| --- | --- | --- |
| 100 | 0.28 | **0.39** |
| 200 | 0.53 | **0.69** |
| 300 | 0.75 | **0.93** |

## Corrections to the original summary

1. **KS uses an absolute value.** The summary wrote `‖F̂₁(x) − F̂₂(x)‖`; for a scalar at each `x` it is `|·|`, and
   the sup over `x` makes it the sup-norm of the difference function.
2. **AD's weight is not a "pooled variance".** `1 / (H(1 − H))` is the *inverse* of the null variance of an ECDF at
   that point (up to `1/n`), with `H` the pooled ECDF. That is why tail gaps get up-weighted.
3. **`χ²` for two samples is a homogeneity test.** "Observed vs. expected counts" describes goodness of fit to known
   probabilities. When comparing a reference window with a current window, both are samples: use the 2 × k
   contingency table (or the G-test version), not the reference proportions as if they were exact, unless the
   reference is much larger than the current window.
4. **DeLong's test is for paired AUCs.** It compares two AUCs computed on the same rows and uses their covariance.
   Across independent time windows, the covariance is zero and the test becomes a two-sample z-test on AUCs.
5. **An AUC drop is not specific to concept drift.** Covariate shift alone can change the AUC (in either
   direction), as the correlation-only row above shows. To attribute a drop to `P(Y | X)`, check calibration within
   strata or compare against a model refit on the new window.
6. **Plug-in KL is biased and can be infinite.** Not having a universal p-value is one problem with KL as a drift
   metric; the upward bias of about `(k − 1)/(2n)` for `k` bins and the infinity from empty bins are the others. PSI
   inherits both.

## Further reading

- Rabanser, Günnemann, Lipton (2019), *Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift*.
  Compares univariate tests with Bonferroni, MMD, C2ST and dimensionality reduction before testing.
- Lipton, Wang, Smola (2018), *Detecting and Correcting for Label Shift with Black Box Predictors* (BBSE).
- Gretton et al. (2012), *A Kernel Two-Sample Test* (MMD).
- Lopez-Paz, Oquab (2017), *Revisiting Classifier Two-Sample Tests* (C2ST).
- DeLong, DeLong, Clarke-Pearson (1988), *Comparing the Areas under Two or More Correlated ROC Curves*.
- Yurdakul (2018), *Statistical Properties of Population Stability Index* (PSI's `χ²` null distribution).
- Quiñonero-Candela et al. (2009), *Dataset Shift in Machine Learning*.
