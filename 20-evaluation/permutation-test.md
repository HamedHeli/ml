# Permutation test for a difference in means (A/B test)

**Question.** Write `permutation_test(x, y, n_perm, seed)` that tests whether the mean of a metric differs between
treatment (`x`) and control (`y`) with a two-sided permutation test, returning the observed difference in means and
the p-value. State the null hypothesis, explain why it lets you shuffle the group labels, and say how you handle using
a finite number of random permutations.

Code: [`permutation_test.py`](permutation_test.py) · [back to 20 Evaluation](README.md)

## The algorithm

```
permutation_test(x, y, n_perm, seed):
    pooled = concat(x, y);  n_x = len(x);  N = len(pooled)
    T_obs  = mean(x) - mean(y)
    rng    = RNG(seed)
    hits   = 0
    repeat n_perm times:
        shuffle pooled with rng                # a random relabeling
        T_b = mean(first n_x) - mean(rest)
        if |T_b| >= |T_obs|: hits += 1         # two-sided: as extreme in either direction
    p = (1 + hits) / (1 + n_perm)
    return T_obs, p
```

The implementation is vectorized: it shuffles a batch of rows at once with `rng.permuted(..., axis=1)`, and since the
control sum is `total - treatment sum`, each relabeling only needs the sum of its first `n_x` values. Comparisons use
a tiny tolerance (`|T_b| >= |T_obs| - 1e-9·scale`) because the same split summed in a different order can differ in
the last bits, and a tie must count as a hit.

```python
from permutation_test import permutation_test
diff, p = permutation_test(x, y, n_perm=9999, seed=0)
```

## The null hypothesis

**H0: the treatment has no effect on any unit.** In potential-outcome terms, each unit `i` would have produced the
same metric under either arm, `Y_i(treatment) = Y_i(control)` (Fisher's *sharp* null). The population version is
that `x` and `y` are draws from the **same distribution** `F`.

**H1 (two-sided):** the metric differs between arms, in either direction. The statistic `mean(x) - mean(y)` makes the
test most sensitive to a shift in the mean.

Note what H0 says and what it doesn't: it is "the labels don't matter", which is stronger than "the means are equal".
That difference matters below.

## Why H0 lets you shuffle the labels

Under the sharp null, the `N` numbers you observed are fixed: they would be the same whatever assignment the
randomization had drawn. The only random thing is **which** `n_x` of them got the label "treatment". In a randomized
experiment with fixed group sizes, every one of the `C(N, n_x)` assignments was equally likely, so:

1. Recomputing `T` for every possible relabeling gives the **exact distribution of `T` under H0**. No normality, no
   large-sample approximation: the randomization itself generates the null distribution.
2. The observed `T_obs` is one draw from that distribution. The p-value is the share of relabelings that are at least
   as extreme: `p = #{splits with |T| >= |T_obs|} / C(N, n_x)`.

Without a randomized design, the same step is justified by **exchangeability**: if `x` and `y` are i.i.d. from one `F`,
the joint distribution of the pooled sample is invariant to permutation, so every relabeling is equally likely.

What this requires in practice:
- **The shuffle must mirror how labels were assigned.** Shuffle at the unit of randomization (user, not page view),
  within strata if randomization was stratified, and within pairs for a paired design (there you flip signs of the
  within-pair differences instead).
- **Units must be independent**, or at least exchangeable. Repeated rows per user, or interference between users,
  break it: aggregate to one value per randomized unit first.

### Caveat: "same distribution" vs. "same mean"

If the arms have equal means but different variances (a treatment that makes some users spend much more and others
much less), H0 is false, but the null you probably care about ("equal means") is true. The raw difference in means is
then **not** a valid test of equal means when group sizes differ: in the demo, equal means with sd 3 (n = 20) vs.
sd 1 (n = 200) are rejected **39%** of the time at α = 0.05. Permuting a **studentized** statistic (Welch's
`t = (x̄ - ȳ) / sqrt(s_x²/n_x + s_y²/n_y)`) fixes this asymptotically (Janssen 1997; Chung and Romano 2013): exact
under the sharp null, and about the right level for equal means otherwise (**6.1%** in the same demo). Use
`permutation_test(x, y, studentize=True)` when you want the test to be about means only. With balanced arms of
similar size, the two statistics give nearly the same answer.

## Using a finite number of random permutations

`C(N, n_x)` is astronomically large for any real A/B test (`C(8000, 4000) ≈ 10^2406`), so we sample `n_perm` random
relabelings instead. This is a **Monte Carlo estimate** of the exact permutation p-value. Three choices handle it:

**1. Add one to the numerator and the denominator.**

```
p = (1 + #{b : |T_b| >= |T_obs|}) / (1 + n_perm)
```

The observed labeling is itself a valid relabeling, so we count it. With it, `T_obs` and the `n_perm` random
`T_b` are `n_perm + 1` exchangeable draws under H0, the rank of `T_obs` among them is uniform, and
`P(p ≤ α) ≤ α` holds **exactly, for every `n_perm`**, not only as `n_perm → ∞`. The naive `hits / n_perm` can return
`p = 0`, which is impossible for a permutation test, and is anti-conservative: with small `n_perm` it rejects too
often (Phipson and Smyth 2010). The cost is a tiny conservative bias of order `1/n_perm`. In the demo, A/A tests with
only **99** permutations reject 5.2% of the time at α = 0.05 (2000 replicates, s.e. 0.5%).

**2. Choose `n_perm` from the Monte Carlo error you can tolerate.** Each `T_b` exceeds `|T_obs|` with probability
`p` (the exact p-value), so the estimate has standard error

```
se ≈ sqrt(p (1 - p) / n_perm)          e.g. p = 0.05, n_perm = 9999  ->  se ≈ 0.0022
```

The smallest p you can report is `1 / (n_perm + 1)`; to resolve `p ≈ 0.001` you need tens of thousands of
permutations, and more if you then correct for multiple tests. Taking `n_perm + 1` a multiple of `1/α`
(999, 9999) makes `α` a value `p` can hit exactly. In the demo, 50 seeds with 999 permutations give p-values with sd
**0.0115** around the exact **0.1535** (enumerating all 92,378 splits), against **0.0114** predicted by the formula.
If the p-value lands near `α`, add permutations rather than reading the third digit.

**3. Fix the seed and report it.** The p-value is random through the permutations, so `seed` makes it reproducible
and lets a reader rerun it. Do not rerun with new seeds until `p < α`: that is p-hacking on Monte Carlo noise.

Two details: the permutations are drawn independently, **with replacement** from the set of relabelings (the same one
can appear twice); the `+1` rule is valid for exactly this sampling scheme. And for small samples, enumerate all splits
instead (`exact_permutation_test`), which removes Monte Carlo error.

## Results (`python 20-evaluation/permutation_test.py`)

| Check | Result |
| --- | --- |
| Revenue A/B, 4000 users per arm, 5% buy, log-normal spend, +50% spend in treatment | diff **1.232** (control mean 2.378); permutation p **0.034**, Welch t p 0.037 |
| Monte Carlo spread, n = 10 vs 9, 50 seeds × 999 permutations | exact p 0.1535; mean 0.1550, sd **0.0115** (predicted 0.0114) |
| A/A tests (no effect), 99 permutations, 2000 replicates | rejection rate **0.052** at α = 0.05 |
| Equal means, sd 3 (n = 20) vs sd 1 (n = 200), 1000 replicates | rejection rate: raw diff **0.387**, studentized **0.061** |

The test also matches `scipy.stats.permutation_test` (exact, `|T|` as the statistic, `alternative="greater"`) to every
digit (see `tests/test_models.py`). Note that SciPy's own `alternative="two-sided"` doubles the smaller one-sided
p-value, a different convention from `|T_b| ≥ |T_obs|`; they agree when the null distribution is symmetric
(equal group sizes) and can differ otherwise.

## Permutation test vs. t-test in A/B testing

- **Large balanced A/B tests:** the permutation p and the Welch t p are close (row 1), because by the CLT the
  difference in means is nearly normal. The permutation test is the check that does not depend on that.
- **Small samples, heavy tails, many zeros, or metrics like medians and trimmed means** with no simple standard error:
  the permutation test still has exact level under H0; a t-test may not.
- **It tests, it does not estimate.** For a confidence interval on the lift, invert the test (shift `x` by `δ` and
  keep the `δ` values not rejected) or bootstrap the difference in means.
- The same shuffling idea with other statistics gives the drift tests (KS, MMD, classifier two-sample) used for
  distribution-shift monitoring.

## References

- Fisher, R. A. (1935). *The Design of Experiments*: randomization as the basis of the test.
- Phipson, B. and Smyth, G. K. (2010). Permutation p-values should never be zero. *Stat. Appl. Genet. Mol. Biol.* 9(1).
- Janssen, A. (1997). Studentized permutation tests for non-i.i.d. hypotheses and the generalized Behrens-Fisher
  problem. *Statist. Probab. Lett.* 36.
- Chung, E. and Romano, J. P. (2013). Exact and asymptotically robust permutation tests. *Ann. Statist.* 41(2).
- Good, P. (2005). *Permutation, Parametric and Bootstrap Tests of Hypotheses*, 3rd ed. Springer.
