"""Distribution-shift tests from scratch: which detector sees which kind of shift.

Companion code for `distribution-shift-tests.md`. Every statistic is written out in NumPy (SciPy is used only for
reference distributions and in the tests):

- 1D, continuous:   two-sample Kolmogorov-Smirnov, two-sample Anderson-Darling (permutation p-value), Wasserstein-1
- 1D, categorical:  Pearson chi-squared and the G-test, with G = 2 N KL(observed || expected)
- multivariate:     classifier two-sample test (C2ST) and maximum mean discrepancy (MMD), both with permutation p-values
- concept drift:    AUC of a fixed model in two windows, compared with DeLong's variance

`main()` runs five scenarios (mean shift, tail shift, label shift, a correlation-only shift, concept drift) and prints
which test fires on which.
"""
import numpy as np
from scipy import stats


# ------------------------------------------------------------------ 1D continuous
def ecdf(sample, at):
    """F_n(at) = (1/n) * #{x_i <= at}."""
    return np.searchsorted(np.sort(sample), at, side="right") / len(sample)


def ks_statistic(x, y):
    """D = sup_t |F_x(t) - F_y(t)|; the sup is attained at one of the pooled sample points."""
    pts = np.concatenate([x, y])
    return np.max(np.abs(ecdf(x, pts) - ecdf(y, pts)))


def ks_pvalue(x, y):
    """Asymptotic Kolmogorov p-value with the effective sample size n m / (n + m)."""
    n, m = len(x), len(y)
    return stats.kstwobign.sf(ks_statistic(x, y) * np.sqrt(n * m / (n + m)))


def ad_statistic(x, y):
    """Two-sample Anderson-Darling (Pettitt 1976 form, no ties):

    A^2 = (n m / N) * sum over pooled points z_j (except the largest) of (F_x - F_y)^2 / (H (1 - H)),
    with H the pooled ECDF. The weight 1 / (H(1 - H)) is the inverse null variance of an ECDF at that point, so gaps
    in the tails (H near 0 or 1) count far more than gaps of the same size in the middle.
    """
    n, m = len(x), len(y)
    z = np.sort(np.concatenate([x, y]))[:-1]
    H = ecdf(np.concatenate([x, y]), z)
    d = ecdf(x, z) - ecdf(y, z)
    return n * m / (n + m) ** 2 * np.sum(d ** 2 / (H * (1 - H)))


def wasserstein1(x, y):
    """W1 in 1D = integral of |F_x(t) - F_y(t)| dt (area between the two ECDFs), in the units of x."""
    pts = np.sort(np.concatenate([x, y]))
    return np.sum(np.abs(ecdf(x, pts[:-1]) - ecdf(y, pts[:-1])) * np.diff(pts))


def permutation_pvalue(stat, x, y, reps=500, seed=0):
    """Null: x and y are draws from one distribution, so labels are exchangeable. Shuffle and recompute."""
    rng = np.random.default_rng(seed)
    pooled, n = np.concatenate([x, y]), len(x)
    obs = stat(x, y)
    null = np.empty(reps)
    for r in range(reps):
        p = rng.permutation(len(pooled))
        null[r] = stat(pooled[p[:n]], pooled[p[n:]])
    return (1 + np.sum(null >= obs)) / (1 + reps)          # +1: the observed split is one of the permutations


# ------------------------------------------------------------------ 1D categorical
def chi2_and_g(observed, expected_probs):
    """Goodness of fit of counts to fixed probabilities.

    Pearson X^2 = sum (O - E)^2 / E;  G = 2 sum O ln(O / E) = 2 N KL(p_hat || p0).  Both ~ chi^2_{k-1} under H0.
    """
    O = np.asarray(observed, float)
    N = O.sum()
    E = N * np.asarray(expected_probs, float)
    x2 = np.sum((O - E) ** 2 / E)
    nz = O > 0
    g = 2 * np.sum(O[nz] * np.log(O[nz] / E[nz]))
    df = len(O) - 1
    return dict(chi2=x2, g=g, p_chi2=stats.chi2.sf(x2, df), p_g=stats.chi2.sf(g, df))


def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    nz = p > 0
    return np.sum(p[nz] * np.log(p[nz] / q[nz]))


def two_sample_counts_test(counts_ref, counts_new):
    """Two samples of counts (no fixed reference probabilities): chi-squared test of homogeneity on the 2 x k table."""
    table = np.vstack([counts_ref, counts_new])
    x2, p, df, _ = stats.chi2_contingency(table, correction=False)
    g, pg, _, _ = stats.chi2_contingency(table, correction=False, lambda_="log-likelihood")
    return dict(chi2=x2, p_chi2=p, g=g, p_g=pg, df=df)


# ------------------------------------------------------------------ population stability index
def psi(expected, actual, bins=10, eps=1e-6):
    """PSI = sum_b (a_b - e_b) ln(a_b / e_b) over quantile bins of the expected (reference) sample.

    It equals KL(a || e) + KL(e || a), the symmetrised (Jeffreys) divergence of the two binned distributions.
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.
    """
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + eps
    a = np.histogram(actual, edges)[0] / len(actual) + eps
    return float(np.sum((a - e) * np.log(a / e)))


def psi_null(n_ref, n_new, bins=10, reps=500, seed=0):
    """Mean and 95th percentile of PSI when nothing changed. Approximately (bins - 1)(1/n_ref + 1/n_new) on average,
    because (n_ref n_new / (n_ref + n_new)) * PSI is asymptotically chi^2 with bins - 1 degrees of freedom."""
    rng = np.random.default_rng(seed)
    v = np.array([psi(rng.normal(size=n_ref), rng.normal(size=n_new), bins) for _ in range(reps)])
    return v.mean(), np.quantile(v, 0.95), (bins - 1) * (1 / n_ref + 1 / n_new)


# ------------------------------------------------------------------ multivariate
def _fit_logreg(X, y, iters=300, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        w -= lr * Z.T @ (1 / (1 + np.exp(-Z @ w)) - y) / len(y)
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w


def auc(y, s):
    """Mann-Whitney form: P(score of a random positive > score of a random negative), ties count 1/2."""
    r = stats.rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def quadratic_features(X):
    """x, x^2 and pairwise products, so a linear classifier can see variance and correlation changes."""
    i, j = np.triu_indices(X.shape[1], 1)
    return np.c_[X, X ** 2, X[:, i] * X[:, j]]


def c2st_auc(X_ref, X_new, folds=5, seed=0, features=quadratic_features):
    """Label reference rows 0 and current rows 1, return the out-of-fold AUC of a logistic regression."""
    rng = np.random.default_rng(seed)
    X = features(np.vstack([X_ref, X_new]))
    y = np.r_[np.zeros(len(X_ref)), np.ones(len(X_new))].astype(int)
    fold = rng.permutation(len(X)) % folds
    s = np.empty(len(X))
    for k in range(folds):
        s[fold == k] = _fit_logreg(X[fold != k], y[fold != k])(X[fold == k])
    return auc(y, s)


def c2st(X_ref, X_new, reps=100, seed=0):
    """C2ST with a permutation p-value: shuffle which rows are 'reference' and refit."""
    obs = c2st_auc(X_ref, X_new, seed=seed)
    rng = np.random.default_rng(seed + 1)
    pooled, n = np.vstack([X_ref, X_new]), len(X_ref)
    null = []
    for _ in range(reps):
        p = rng.permutation(len(pooled))
        null.append(c2st_auc(pooled[p[:n]], pooled[p[n:]], seed=seed))
    return obs, (1 + np.sum(np.array(null) >= obs)) / (1 + reps)


def mmd2(X, Y, bandwidth):
    """Unbiased MMD^2 with a Gaussian (characteristic) kernel k(a, b) = exp(-|a - b|^2 / (2 h^2))."""
    def k(A, B):
        d2 = np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None] - 2 * A @ B.T
        return np.exp(-d2 / (2 * bandwidth ** 2))
    n, m = len(X), len(Y)
    Kxx, Kyy, Kxy = k(X, X), k(Y, Y), k(X, Y)
    return ((Kxx.sum() - np.trace(Kxx)) / (n * (n - 1)) + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
            - 2 * Kxy.mean())


def median_bandwidth(Z):
    d2 = np.sum((Z[:, None] - Z[None]) ** 2, -1)
    return np.sqrt(np.median(d2[np.triu_indices(len(Z), 1)]) / 2)


def mmd_test(X, Y, reps=300, seed=0):
    h = median_bandwidth(np.vstack([X, Y]))
    return mmd2(X, Y, h), permutation_pvalue(lambda a, b: mmd2(a, b, h), X, Y, reps=reps, seed=seed)


# ------------------------------------------------------------------ concept drift: AUC in two windows
def delong_auc_var(y, s):
    """AUC and DeLong's variance estimate from the structural components (placement values)."""
    pos, neg = s[y == 1], s[y == 0]
    psi = (pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])
    a = psi.mean()
    v10, v01 = psi.mean(1), psi.mean(0)                     # per-positive and per-negative placement values
    return a, v10.var(ddof=1) / len(pos) + v01.var(ddof=1) / len(neg)


def compare_auc_independent(y1, s1, y2, s2):
    """Two *independent* windows: z = (AUC1 - AUC2) / sqrt(var1 + var2). (The paired DeLong test, with a covariance
    term, is for two models scored on the *same* rows.)"""
    a1, v1 = delong_auc_var(y1, s1)
    a2, v2 = delong_auc_var(y2, s2)
    z = (a1 - a2) / np.sqrt(v1 + v2)
    return a1, a2, 2 * stats.norm.sf(abs(z))


# ------------------------------------------------------------------ tail-only shift: KS vs. AD power
def tail_power(n=200, df=3, reps=300, seed=0, alpha=0.05):
    """N(0,1) vs. a Student-t scaled to variance 1: same mean and variance, heavier tails. Rejection rates."""
    import warnings
    rng = np.random.default_rng(seed)
    ks = ad = 0
    for _ in range(reps):
        x, y = rng.normal(size=n), rng.standard_t(df, size=n) / np.sqrt(df / (df - 2))
        ks += stats.ks_2samp(x, y).pvalue < alpha
        with warnings.catch_warnings():                   # scipy clips AD p-values to [0.001, 0.25] and warns
            warnings.simplefilter("ignore")
            ad += stats.anderson_ksamp([x, y]).pvalue < alpha
    return ks / reps, ad / reps


# ------------------------------------------------------------------ scenarios
def scenarios(n=500, seed=0):
    """Reference vs. current samples for five kinds of change. 2D features, binary label."""
    rng = np.random.default_rng(seed)
    w = np.array([1.5, -1.0])

    def labelled(X, w_):
        return X, (rng.random(len(X)) < 1 / (1 + np.exp(-(X @ w_)))).astype(int)

    ref = labelled(rng.normal(size=(n, 2)), w)
    out = {}
    out["mean shift (covariate)"] = labelled(rng.normal(size=(n, 2)) + [0.3, 0.0], w)
    t = rng.standard_t(3, size=(n, 1)) / np.sqrt(3)         # same mean and variance as N(0,1), heavier tails
    out["heavier tails (covariate)"] = labelled(np.c_[t, rng.normal(size=n)], w)
    # label shift: P(X | Y) fixed, P(Y) changes. Resample the reference so 70% of rows are positive.
    Xp, yp = labelled(rng.normal(size=(8 * n, 2)), w)
    idx = np.r_[rng.choice(np.flatnonzero(yp == 1), int(0.7 * n)), rng.choice(np.flatnonzero(yp == 0), n - int(0.7 * n))]
    out["label shift"] = (Xp[idx], yp[idx])
    rho = 0.7                                                # same N(0,1) marginals, new correlation
    out["correlation only (covariate)"] = labelled(rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n), w)
    out["concept drift"] = labelled(rng.normal(size=(n, 2)), np.array([0.3, -1.0]))  # P(X) fixed, P(Y|X) changes
    return ref, out


def run(n=500, seed=0, reps=200):
    (X0, y0), cases = scenarios(n, seed)
    score = lambda X: X @ np.array([1.5, -1.0])               # the deployed model, fit on reference data
    rows = []
    for name, (X1, y1) in cases.items():
        ks = [ks_pvalue(X0[:, j], X1[:, j]) for j in range(2)]
        ad = [permutation_pvalue(ad_statistic, X0[:, j], X1[:, j], reps=reps, seed=seed) for j in range(2)]
        lab = two_sample_counts_test(np.bincount(y0, minlength=2), np.bincount(y1, minlength=2))
        c_auc, c_p = c2st(X0, X1, reps=reps // 2, seed=seed)
        m, m_p = mmd_test(X0, X1, reps=reps, seed=seed)
        a0, a1, auc_p = compare_auc_independent(y0, score(X0), y1, score(X1))
        ps = max(psi(X0[:, j], X1[:, j]) for j in range(2))
        rows.append(dict(name=name, psi=ps, ks=min(ks) * 2, ad=min(min(ad) * 2, 1.0), label=lab["p_chi2"],
                         c2st_auc=c_auc, c2st=c_p, mmd=m_p, auc0=a0, auc1=a1, auc_p=auc_p,
                         w1=wasserstein1(X0[:, 0], X1[:, 0])))
    return rows


def main():
    rows = run()
    print("p-values (per-feature tests Bonferroni-corrected over the 2 features); * = p < 0.05")
    hdr = f"{'scenario':32s} {'KS':>7s} {'AD':>7s} {'label chi2':>10s} {'C2ST':>13s} {'MMD':>7s} {'AUC ref->new':>17s} {'W1(x1)':>7s} {'max PSI':>7s}"
    print(hdr)
    f = lambda p: f"{p:6.3f}{'*' if p < 0.05 else ' '}"
    for r in rows:
        print(f"{r['name']:32s} {f(r['ks'])} {f(r['ad'])} {f(r['label']):>10s} "
              f"{r['c2st_auc']:.2f} {f(r['c2st'])} {f(r['mmd'])} {r['auc0']:.2f}->{r['auc1']:.2f} {f(r['auc_p'])} "
              f"{r['w1']:7.3f} {r['psi']:7.3f}")
    print("\ntail-only shift (N(0,1) vs. unit-variance t_3), rejection rate at alpha = 0.05 over 300 repeats")
    for n in (100, 200, 300):
        k, a = tail_power(n)
        print(f"  n = {n}:  KS {k:.2f}   AD {a:.2f}")
    print("\nPSI with no shift at all (10 quantile bins): mean, 95th percentile, (bins-1)(1/n+1/m)")
    for n in (100, 500, 5000):
        m, q, approx = psi_null(n, n)
        print(f"  n = m = {n:5d}:  {m:.3f}  {q:.3f}  {approx:.3f}")


if __name__ == "__main__":
    main()
