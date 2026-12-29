"""Two-sample permutation test for a difference in means (treatment x vs. control y).

permutation_test(x, y, n_perm, seed) -> (observed difference in means, two-sided Monte Carlo p-value)

H0 (what the shuffle assumes): the treatment label has no effect on the metric, so the pooled values were going to be
what they are whichever units got which label. Every relabeling of the pooled sample into n_x "treatment" and n_y
"control" values is then equally likely, and the observed split is just one of them. See permutation-test.md.

Finite number of permutations: we draw n_perm random relabelings and report
    p = (1 + #{b : |T_b| >= |T_obs|}) / (1 + n_perm),
which counts the observed labeling as one of the draws. That p-value is exactly valid (P(p <= alpha) <= alpha under
H0) for every n_perm, and never 0. Its Monte Carlo standard error around the exact p is sqrt(p (1 - p) / n_perm).

`python 20-evaluation/permutation_test.py` runs four checks:
1. a revenue A/B test (most users spend 0, spenders are log-normal), permutation vs. Welch t;
2. how much the Monte Carlo p-value moves with the seed, against the exact p computed by enumeration on a small case;
3. A/A tests: rejection rate at alpha = 0.05 with only 99 permutations;
4. equal means but unequal variances and group sizes: the raw difference in means is not a valid test of
   "equal means", the studentized (Welch) statistic is close.
"""
from itertools import combinations
from math import comb

import numpy as np
from scipy import stats


def _as_1d(a):
    a = np.asarray(a, dtype=float).ravel()
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("samples must be non-empty and finite")
    return a


def _stat(sx, sxx, total, total_sq, nx, ny, studentize):
    """Difference in means (or Welch t) from the treatment group's sum and sum of squares.

    The control group is the rest of the pooled sample, so one sum per permutation is enough.
    Works elementwise on arrays of permutations.
    """
    mx, my = sx / nx, (total - sx) / ny
    d = mx - my
    if not studentize:
        return d
    vx = np.maximum(sxx - nx * mx**2, 0.0) / (nx - 1)
    vy = np.maximum((total_sq - sxx) - ny * my**2, 0.0) / (ny - 1)
    se = np.sqrt(vx / nx + vy / ny)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, d / se, np.sign(d) * np.inf)


def permutation_test(x, y, n_perm=9999, seed=0, studentize=False, batch=2000):
    """Two-sided permutation test of H0: treatment labels are exchangeable with control labels.

    x: metric for treatment units, y: metric for control units (one value per randomized unit).
    n_perm: number of random relabelings. 9999 gives a Monte Carlo s.e. of about 0.002 at p = 0.05.
    seed: for numpy's default_rng, so the p-value is reproducible.
    studentize: use Welch's t as the statistic instead of the raw difference (see the note: makes the test
        asymptotically valid for "equal means" even when variances differ). Default False = what was asked.

    Returns (observed mean(x) - mean(y), p-value).
    """
    x, y = _as_1d(x), _as_1d(y)
    nx, ny = len(x), len(y)
    if studentize and min(nx, ny) < 2:
        raise ValueError("studentize needs at least 2 values per group")
    if n_perm < 1:
        raise ValueError("n_perm must be >= 1")
    pooled = np.concatenate([x, y])
    N = nx + ny
    total, total_sq = pooled.sum(), (pooled**2).sum()

    diff = x.mean() - y.mean()
    t_obs = _stat(x.sum(), (x**2).sum(), total, total_sq, nx, ny, studentize)
    # Recomputing the same split in another summation order can change the last bits; without a tolerance a
    # permutation that ties the observed value can be miscounted. 1e-9 relative is far below any real difference.
    scale = np.abs(pooled).mean() if not studentize else 1.0
    tol = 1e-9 * max(scale, np.abs(t_obs) if np.isfinite(t_obs) else 0.0, 1e-300)

    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        shuffled = rng.permuted(np.broadcast_to(pooled, (b, N)), axis=1)   # each row: one relabeling
        tx = shuffled[:, :nx]                                              # first nx values get "treatment"
        t = _stat(tx.sum(1), (tx**2).sum(1), total, total_sq, nx, ny, studentize)
        hits += int(np.sum(np.abs(t) >= np.abs(t_obs) - tol))
        done += b
    p = (1 + hits) / (1 + n_perm)
    return diff, p


def exact_permutation_test(x, y, studentize=False):
    """Same test, enumerating all C(N, n_x) splits. Only for small samples (used to check the Monte Carlo version)."""
    x, y = _as_1d(x), _as_1d(y)
    nx, ny = len(x), len(y)
    pooled = np.concatenate([x, y])
    N = nx + ny
    if comb(N, nx) > 2_000_000:
        raise ValueError(f"C({N},{nx}) splits is too many to enumerate; use permutation_test")
    total, total_sq = pooled.sum(), (pooled**2).sum()
    idx = np.array(list(combinations(range(N), nx)))
    tx = pooled[idx]
    t = _stat(tx.sum(1), (tx**2).sum(1), total, total_sq, nx, ny, studentize)
    t_obs = _stat(x.sum(), (x**2).sum(), total, total_sq, nx, ny, studentize)
    scale = np.abs(pooled).mean() if not studentize else 1.0
    tol = 1e-9 * max(scale, np.abs(t_obs) if np.isfinite(t_obs) else 0.0, 1e-300)
    return x.mean() - y.mean(), float(np.mean(np.abs(t) >= np.abs(t_obs) - tol))


def mc_standard_error(p, n_perm):
    """Monte Carlo s.e. of the estimated p-value around the exact permutation p-value."""
    return np.sqrt(p * (1 - p) / n_perm)


def n_perm_for(se, p=0.05):
    """Permutations needed for a Monte Carlo s.e. of `se` when the true p-value is near `p`."""
    return int(np.ceil(p * (1 - p) / se**2))


# ------------------------------------------------------------------ demos
def revenue(n, lift, rng, p_buy=0.05):
    """Revenue per user: 0 for most users, log-normal for buyers. `lift` scales the spend."""
    buys = rng.random(n) < p_buy
    return np.where(buys, rng.lognormal(3.0, 1.2, n) * (1 + lift), 0.0)


def demo_revenue(n=4000, lift=0.5, seed=0):
    rng = np.random.default_rng(seed)
    x, y = revenue(n, lift, rng), revenue(n, 0.0, rng)
    d, p = permutation_test(x, y, n_perm=9999, seed=1)
    welch = stats.ttest_ind(x, y, equal_var=False).pvalue
    return dict(diff=d, p_perm=p, p_welch=welch, mean_y=y.mean())


def demo_seed_spread(seeds=50, n_perm=999):
    rng = np.random.default_rng(3)
    x, y = rng.normal(0.9, 1, 10), rng.normal(0, 1, 9)              # C(19, 10) = 92,378 splits
    _, p_exact = exact_permutation_test(x, y)
    ps = np.array([permutation_test(x, y, n_perm=n_perm, seed=s)[1] for s in range(seeds)])
    return dict(p_exact=p_exact, mean=ps.mean(), sd=ps.std(ddof=1),
                predicted_sd=mc_standard_error(p_exact, n_perm), n_splits=comb(19, 10))


def demo_aa(reps=2000, n=50, n_perm=99, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    ps = np.array([permutation_test(revenue(n, 0, rng, 0.3), revenue(n, 0, rng, 0.3), n_perm=n_perm, seed=r)[1]
                   for r in range(reps)])
    return dict(reject_rate=np.mean(ps <= alpha), smallest_possible_p=1 / (n_perm + 1))


def demo_unequal_variance(reps=1000, alpha=0.05, seed=0):
    """Equal means, sd 3 in a small treatment group vs. sd 1 in a big control group."""
    rng = np.random.default_rng(seed)
    raw = stud = 0
    for r in range(reps):
        x, y = rng.normal(0, 3, 20), rng.normal(0, 1, 200)
        raw += permutation_test(x, y, n_perm=499, seed=r)[1] <= alpha
        stud += permutation_test(x, y, n_perm=499, seed=r, studentize=True)[1] <= alpha
    return dict(raw=raw / reps, studentized=stud / reps)


def main():
    r = demo_revenue()
    print(f"1. revenue A/B (4000/arm, 5% buy, +50% spend): diff {r['diff']:.3f} on a control mean of "
          f"{r['mean_y']:.3f}; permutation p {r['p_perm']:.4f}, Welch t p {r['p_welch']:.4f}")
    r = demo_seed_spread()
    print(f"2. exact p over all {r['n_splits']:,} splits {r['p_exact']:.4f}; 50 seeds x 999 perms: mean "
          f"{r['mean']:.4f}, sd {r['sd']:.4f} (predicted {r['predicted_sd']:.4f})")
    r = demo_aa()
    print(f"3. A/A, 99 permutations: rejection rate at 0.05 = {r['reject_rate']:.3f} "
          f"(smallest possible p = {r['smallest_possible_p']:.2f})")
    r = demo_unequal_variance()
    print(f"4. equal means, sd 3 (n=20) vs sd 1 (n=200): rejection rate raw diff {r['raw']:.3f}, "
          f"studentized {r['studentized']:.3f}")
    print(f"   permutations for s.e. 0.002 at p=0.05: {n_perm_for(0.002):,}")


if __name__ == "__main__":
    main()
