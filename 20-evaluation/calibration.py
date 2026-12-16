"""Probability calibration: Platt scaling vs. isotonic regression, from scratch.

A classifier is calibrated when, among the cases it scores p, a fraction p are positive. Both methods learn a
monotone map from the model's score s to a probability on a held-out calibration set:

- Platt scaling:      p = sigmoid(a * z + b), with z = logit(s) (or a raw margin).  Two parameters, fit by Newton's
                      method on the log loss, with Platt's smoothed targets.
- Isotonic regression: p = the non-decreasing step function that minimises squared error, found by
                      pool-adjacent-violators (PAV).  Any monotone shape, about as many parameters as there are blocks.

Experiments (run `python 20-evaluation/calibration.py`, about 10 s; add `--plot` to redraw the figures):

1. two known distortions of a true probability: one that a sigmoid can undo exactly, one that it cannot;
2. learning curves: excess log loss vs. calibration-set size, which is where the "isotonic needs about 1000 points"
   rule comes from;
3. ties: isotonic turns a continuous score into a few levels, which can lower AUC; Platt never changes the ranking;
4. two real models on the same data: Gaussian naive Bayes (over-confident) and a random forest (under-confident at
   the extremes), before and after each calibrator;
5-7. calibration checks (`calibration_report`): ECE and MCE, the Murphy Brier decomposition, and the logistic
   recalibration intercept / slope test, on forecasts with a known truth and on the real models; ECE vs. bin count;
8-9. goodness-of-fit tests (Hosmer-Lemeshow, Cox): in-sample on a misspecified logistic model, dependence on the
   number of groups, power vs. n; and how they differ from a two-sample test (KS) under covariate shift and concept
   drift.
"""
from __future__ import annotations

import os
import sys

import numpy as np

EPS = 1e-6


# ------------------------------------------------------------------ the two calibrators
def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Platt:
    """p = sigmoid(a * x + b) fit by Newton's method on the (smoothed-target) log loss.

    `smooth=True` replaces the 0/1 targets with Platt's (1999) t+ = (N+ + 1) / (N+ + 2), t- = 1 / (N- + 2), a
    Bayesian prior that keeps a and b finite when the calibration set is separable or tiny.
    """

    def __init__(self, smooth=True):
        self.smooth = smooth

    def fit(self, x, y, iters=100):
        x, y = np.asarray(x, float), np.asarray(y, float)
        t = y
        if self.smooth:
            n_pos, n_neg = y.sum(), len(y) - y.sum()
            t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
        X = np.column_stack([x, np.ones_like(x)])

        def loss(w):                                             # stable log(1 + e^z) - t z
            z = X @ w
            return np.sum(np.logaddexp(0, z) - t * z)

        w = np.array([1.0, logit(np.clip(t.mean(), 0.01, 0.99))])
        f = loss(w)
        for _ in range(iters):
            p = sigmoid(X @ w)
            g = X.T @ (p - t)
            H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-12 * np.eye(2)
            step, lr = np.linalg.solve(H, g), 1.0
            while loss(w - lr * step) > f and lr > 1e-10:      # backtrack: plain Newton can overshoot
                lr /= 2
            w, f_old = w - lr * step, f
            f = loss(w)
            if f_old - f < 1e-12 * max(1.0, abs(f)):
                break
        self.a, self.b = w
        return self

    def predict(self, x):
        return sigmoid(self.a * np.asarray(x, float) + self.b)


def pav(y, w):
    """Pool adjacent violators: the non-decreasing fit minimising sum w (y - f)^2, for y already in x order."""
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); sizes.append(1)
        while len(vals) > 1 and vals[-2] >= vals[-1]:          # merge equal blocks too: fewer, wider steps
            v2, w2, s2 = vals.pop(), wts.pop(), sizes.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2)
            wts[-1] += w2
            sizes[-1] += s2
    return np.repeat(vals, sizes)


class Isotonic:
    """Isotonic regression of y on x; predictions interpolate linearly between the fitted points and are clipped
    outside the training range (the same conventions as sklearn's IsotonicRegression(out_of_bounds="clip"))."""

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        xu, inv = np.unique(x, return_inverse=True)            # average tied scores first
        cnt = np.bincount(inv)
        ym = np.bincount(inv, weights=y) / cnt
        self.x_, self.y_ = xu, pav(ym, cnt)
        return self

    def predict(self, x):
        return np.interp(np.asarray(x, float), self.x_, self.y_)

    @property
    def n_levels(self):
        return len(np.unique(self.y_))


# ------------------------------------------------------------------ metrics
def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)                                 # isotonic can output exactly 0 or 1
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(y, p):
    return np.mean((p - y) ** 2)


def ece(y, p, bins=15):
    """Expected calibration error with equal-width bins: sum_b (n_b / n) |mean(y_b) - mean(p_b)|."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    gap = np.abs(np.bincount(idx, y, bins) - np.bincount(idx, p, bins))
    return gap.sum() / len(y)


def auc(y, s):
    """Mann-Whitney AUC with tied scores counted as one half."""
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):                                            # average ranks over ties
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def reliability(y, p, bins=10, quantile=False):
    """Points of a reliability diagram: (mean predicted, observed frequency, count) per bin. Equal-width bins leave
    some bins nearly empty when scores cluster; `quantile=True` uses equal-count bins instead."""
    if quantile:
        edges = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])
        idx = np.searchsorted(edges, p, side="right")
    else:
        idx = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(idx, minlength=bins)
    keep = n > 0
    return (np.bincount(idx, p, bins)[keep] / n[keep], np.bincount(idx, y, bins)[keep] / n[keep], n[keep])


def _bin_index(p, bins, quantile):
    if quantile:
        return np.searchsorted(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]), p, side="right")
    return np.minimum((p * bins).astype(int), bins - 1)


def mce(y, p, bins=15, quantile=False):
    """Maximum calibration error: the worst |mean(y_b) - mean(p_b)| over non-empty bins (unweighted, so a bin of
    three cases counts as much as a bin of three thousand)."""
    idx = _bin_index(p, bins, quantile)
    n = np.bincount(idx, minlength=bins)
    keep = n > 0
    gap = np.abs(np.bincount(idx, y, bins)[keep] - np.bincount(idx, p, bins)[keep]) / n[keep]
    return gap.max()


def brier_decomposition(y, p, bins=None):
    """Murphy (1973): Brier = reliability - resolution + uncertainty.

    reliability  = sum_k (n_k/N) (pbar_k - ybar_k)^2   calibration error, 0 is best
    resolution   = sum_k (n_k/N) (ybar_k - ybar)^2      how far the groups' event rates spread from the base rate
    uncertainty  = ybar (1 - ybar)                       the Brier score of always predicting the base rate

    The identity is exact when the groups are the distinct forecast values (`bins=None`). With bins, forecasts that
    differ inside a bin leave a remainder, returned as `within_bin` (Stephenson et al. 2008), so that
    brier = reliability - resolution + uncertainty + within_bin always holds."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if bins is None:
        _, idx = np.unique(p, return_inverse=True)
    else:
        idx = _bin_index(p, bins, quantile=False)
    n = np.bincount(idx)
    keep = n > 0
    pk = np.bincount(idx, p)[keep] / n[keep]
    yk = np.bincount(idx, y)[keep] / n[keep]
    w = n[keep] / len(y)
    ybar = y.mean()
    rel, res, unc = np.sum(w * (pk - yk) ** 2), np.sum(w * (yk - ybar) ** 2), ybar * (1 - ybar)
    b = brier(y, p)
    return dict(brier=b, reliability=rel, resolution=res, uncertainty=unc, within_bin=b - (rel - res + unc))


def calibration_intercept_slope(y, p):
    """Logistic recalibration (Cox 1958): logit P(y = 1 | p) = alpha + beta * logit(p).

    - slope beta from the joint fit: 1 is ideal; < 1 means the predictions are too extreme (over-confident, typical
      of an overfit model), > 1 too moderate.
    - calibration-in-the-large: the intercept refit with beta fixed at 1 (logit(p) as an offset); 0 is ideal,
      < 0 means the model predicts too many events on average.
    - a likelihood-ratio test of alpha = 0, beta = 1 jointly (2 df) and of the intercept alone (1 df).
    """
    from scipy.stats import chi2

    y = np.asarray(y, float)
    z = logit(p)
    joint = Platt(smooth=False).fit(z, y)
    a = logit(np.clip(y.mean(), EPS, 1 - EPS)) - logit(np.clip(np.mean(sigmoid(z)), EPS, 1 - EPS))
    for _ in range(50):                                          # 1-D Newton for the intercept with offset z
        q = sigmoid(a + z)
        step = np.sum(q - y) / max(np.sum(q * (1 - q)), 1e-12)
        a -= step
        if abs(step) < 1e-12:
            break

    def nll(q):
        q = np.clip(q, 1e-15, 1 - 1e-15)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    base, cil, full = nll(sigmoid(z)), nll(sigmoid(a + z)), nll(joint.predict(z))
    lr_joint, lr_int = 2 * (base - full), 2 * (base - cil)
    return dict(slope=joint.a, intercept_joint=joint.b, intercept_in_the_large=a,
                lr_joint=lr_joint, p_joint=chi2.sf(lr_joint, 2), lr_intercept=lr_int, p_intercept=chi2.sf(lr_int, 1))


def calibration_report(y, p, bins=10):
    """Every calibration check in one dict: ECE and MCE (equal-width and equal-count), the Brier decomposition
    (10 equal-width bins) and the logistic intercept / slope test."""
    out = dict(ece=ece(y, p, bins), ece_quantile=ece_quantile(y, p, bins), mce=mce(y, p, bins),
               mce_quantile=mce(y, p, bins, quantile=True), log_loss=log_loss(y, p), auc=auc(y, p))
    out.update(brier_decomposition(y, p, bins))
    out.update(calibration_intercept_slope(y, p))
    hl = hosmer_lemeshow(y, p, 10, external=True)
    out.update(hl=hl["statistic"], hl_p=hl["p_value"])
    return out


def ece_quantile(y, p, bins=15):
    idx = _bin_index(p, bins, quantile=True)
    return np.abs(np.bincount(idx, y, bins) - np.bincount(idx, p, bins)).sum() / len(y)


def ece_vs_bins(y, p, bin_counts=(5, 10, 15, 20, 50, 100)):
    """ECE depends on the binning: more bins mean fewer cases per bin and a larger noise floor."""
    return {b: (ece(y, p, b), ece_quantile(y, p, b)) for b in bin_counts}


def metrics_demo(seed=0, n=25_000):
    """The checks on four forecasts with a known truth, so each one's verdict can be compared with the answer:
    the true probability, an over-confident model (logit doubled), an under-confident one (logit halved) and a
    model whose base rate is off (logit shifted by -0.7). All four have the same AUC."""
    rng = np.random.default_rng(seed)
    z_true = rng.normal(-0.5, 1.5, n)
    y = (rng.random(n) < sigmoid(z_true)).astype(float)
    cases = dict(true_probability=sigmoid(z_true), over_confident=sigmoid(2 * z_true),
                 under_confident=sigmoid(0.5 * z_true), shifted_base_rate=sigmoid(z_true - 0.7))
    return y, cases, {k: calibration_report(y, p) for k, p in cases.items()}


def hosmer_lemeshow(y, p, groups=10, external=False):
    """Hosmer-Lemeshow goodness-of-fit test (1980).

    Sort by p, cut into `groups` groups of (about) equal size, and compare observed with expected counts of events
    and non-events in each group:  H = sum_g (O_g - E_g)^2 / (E_g (1 - E_g / n_g)),  E_g = sum of p in group g.
    Under H0 (the model's probabilities are right) H ~ chi2 with groups - 2 df when the model was fit on these same
    data (Hosmer & Lemeshow's simulations), and groups df on independent validation data (nothing was estimated)."""
    from scipy.stats import chi2

    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="mergesort")
    idx = np.empty(len(p), int)
    idx[order] = np.arange(len(p)) * groups // len(p)
    n = np.bincount(idx, minlength=groups)
    o = np.bincount(idx, y, groups)
    e = np.bincount(idx, p, groups)
    h = np.sum((o - e) ** 2 / (e * (1 - e / n)))
    df = groups if external else groups - 2
    return dict(statistic=h, df=df, p_value=chi2.sf(h, df), observed=o, expected=e, n=n)


def hl_vs_groups(y, p, groups=(5, 8, 10, 12, 15, 20, 30), external=True):
    """The same data can pass at one number of groups and fail at another."""
    return {g: hosmer_lemeshow(y, p, g, external)["p_value"] for g in groups}


def hl_groups_demo(n=1500, seed=0):
    """One sample from a mildly over-confident model (true logit = 0.85 x the model's), tested at several group counts."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-0.5, 1.5, n)
    y = (rng.random(n) < sigmoid(0.85 * z)).astype(float)
    return hl_vs_groups(y, sigmoid(z)), calibration_intercept_slope(y, sigmoid(z))["p_joint"]


def gof_power(sizes=(500, 2000, 10_000, 50_000), reps=200, seed=0):
    """Share of rejections at 5% for a mildly over-confident model (true logit = 0.85 x the model's) and for a
    calibrated one: goodness-of-fit tests answer "is the misfit detectable", which grows with n."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        rej = np.zeros((reps, 4))
        for r in range(reps):
            z = rng.normal(-0.5, 1.5, n)
            y = (rng.random(n) < sigmoid(0.85 * z)).astype(float)
            y_ok = (rng.random(n) < sigmoid(z)).astype(float)
            rej[r] = (hosmer_lemeshow(y, sigmoid(z), external=True)["p_value"] < 0.05,
                      calibration_intercept_slope(y, sigmoid(z))["p_joint"] < 0.05,
                      hosmer_lemeshow(y_ok, sigmoid(z), external=True)["p_value"] < 0.05,
                      calibration_intercept_slope(y_ok, sigmoid(z))["p_joint"] < 0.05)
        out[n] = dict(zip(["hl_misfit", "cox_misfit", "hl_calibrated", "cox_calibrated"], rej.mean(0)))
    return out


def misspecified_logistic(n=5000, seed=0):
    """In-sample goodness of fit, the use HL was designed for: logistic regression on x when the truth has x^2.
    The fitted model is calibrated in the large by construction (the score equations force sum p = sum y), so only a
    test that looks across the range of p sees the missing curvature."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    y = (rng.random(n) < sigmoid(-0.5 + x + 0.8 * x ** 2 - 0.8)).astype(float)
    out = {}
    for name, X in [("linear (misspecified)", x[:, None]), ("with x^2 (correct)", np.column_stack([x, x ** 2]))]:
        w = np.zeros(X.shape[1] + 1)
        Xb = np.column_stack([X, np.ones(n)])
        for _ in range(50):                                      # Newton for the MLE
            q = sigmoid(Xb @ w)
            w -= np.linalg.solve(Xb.T @ (Xb * (q * (1 - q))[:, None]), Xb.T @ (q - y))
        q = sigmoid(Xb @ w)
        out[name] = dict(hl=hosmer_lemeshow(y, q, 10), cox=calibration_intercept_slope(y, q), mean_p=q.mean(),
                         mean_y=y.mean())
    return out


def gof_vs_two_sample(n=20_000, seed=0):
    """Goodness of fit and two-sample tests answer different questions. A model fit on reference data (x ~ N(0,1),
    P(y | x) = sigmoid(x - 1)) is scored on three new samples:
      covariate shift:  x ~ N(1, 1), same P(y | x)       -> the inputs changed, the model is still right
      concept drift:    x ~ N(0, 1), P(y | x) = sigmoid(0.4 x - 0.2) -> the inputs did not change, the model is wrong
      no change.
    KS compares the two samples of x (two-sample); HL and Cox compare y with the model's p on the new sample (GOF)."""
    from scipy.stats import ks_2samp

    rng = np.random.default_rng(seed)
    x_ref = rng.normal(0, 1, n)
    model = lambda x: sigmoid(x - 1)
    scen = dict(no_change=(0.0, lambda x: sigmoid(x - 1)),
                covariate_shift=(1.0, lambda x: sigmoid(x - 1)),
                concept_drift=(0.0, lambda x: sigmoid(0.4 * x - 0.2)))
    out = {}
    for name, (shift, truth) in scen.items():
        x = rng.normal(shift, 1, n)
        y = (rng.random(n) < truth(x)).astype(float)
        p = model(x)
        cs = calibration_intercept_slope(y, p)
        out[name] = dict(ks_p=ks_2samp(x_ref, x).pvalue, hl_p=hosmer_lemeshow(y, p, external=True)["p_value"],
                         cox_p=cs["p_joint"], slope=cs["slope"], citl=cs["intercept_in_the_large"],
                         auc=auc(y, p), mean_p=p.mean(), mean_y=y.mean())
    return out


# ------------------------------------------------------------------ synthetic distortions with a known truth
def true_prob_sigmoidal(s):
    """The model is over-confident by a factor 2.5 in logit space: logit(p) = logit(s) / 2.5 - 0.3.
    Exactly a Platt map (a = 0.4, b = -0.3), so Platt is the right model here."""
    return sigmoid(logit(s) / 2.5 - 0.3)


def true_prob_plateau(s):
    """A map no sigmoid can follow: p rises sharply near s = 0.6 but stays between 0.15 and 0.85 (label noise at
    both ends, the shape a model trained on noisy labels or with a hard threshold produces)."""
    return 0.15 + 0.7 * sigmoid((s - 0.6) / 0.04)


def sample(truth, n, rng):
    s = rng.beta(1.2, 1.2, n)
    y = (rng.random(n) < truth(s)).astype(float)
    return s, y


def fit_both(s, y):
    return Platt().fit(logit(s), y), Isotonic().fit(s, y)


def predict_both(models, s):
    pl, iso = models
    return pl.predict(logit(s)), iso.predict(s)


def distortion_table(n_cal=2000, n_test=200_000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, truth in [("sigmoidal", true_prob_sigmoidal), ("plateau", true_prob_plateau)]:
        s, y = sample(truth, n_cal, rng)
        st, yt = sample(truth, n_test, rng)
        p_pl, p_iso = predict_both(fit_both(s, y), st)
        out[name] = {k: dict(log_loss=log_loss(yt, p), brier=brier(yt, p), ece=ece(yt, p))
                     for k, p in [("raw", st), ("platt", p_pl), ("isotonic", p_iso), ("oracle", truth(st))]}
    return out


def learning_curve(truth, sizes=(50, 100, 200, 500, 1000, 2000, 5000, 20000), reps=40, n_test=50_000, seed=0):
    """Mean excess log loss over the oracle (true probability) for each calibration-set size."""
    rng = np.random.default_rng(seed)
    st, yt = sample(truth, n_test, rng)
    oracle = log_loss(yt, truth(st))
    res = {"platt": [], "isotonic": []}
    for n in sizes:
        acc = np.zeros((reps, 2))
        for r in range(reps):
            s, y = sample(truth, n, rng)
            p_pl, p_iso = predict_both(fit_both(s, y), st)
            acc[r] = log_loss(yt, p_pl) - oracle, log_loss(yt, p_iso) - oracle
        res["platt"].append(acc[:, 0]); res["isotonic"].append(acc[:, 1])
    return np.array(sizes), {k: np.array(v) for k, v in res.items()}


def ties_demo(n_cal=300, n_test=20_000, seed=0):
    """Isotonic on a small calibration set collapses the score to a handful of levels; AUC of the calibrated
    probabilities drops because many test cases now tie. Platt is strictly monotone so AUC is unchanged."""
    rng = np.random.default_rng(seed)
    s, y = sample(true_prob_sigmoidal, n_cal, rng)
    st, yt = sample(true_prob_sigmoidal, n_test, rng)
    pl, iso = fit_both(s, y)
    p_pl, p_iso = predict_both((pl, iso), st)
    return dict(auc_raw=auc(yt, st), auc_platt=auc(yt, p_pl), auc_isotonic=auc(yt, p_iso),
                levels=iso.n_levels, n_cal=n_cal, exact_0_or_1=float(np.mean((p_iso == 0) | (p_iso == 1))))


# ------------------------------------------------------------------ real models
def real_models(seed=0):
    """Naive Bayes and a random forest on the same data, each calibrated on a held-out set (never the training set:
    a forest's training-set scores are near 0/1 and would teach the calibrator nothing)."""
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB

    X, y = make_classification(n_samples=40_000, n_features=20, n_informative=4, n_redundant=10,
                               flip_y=0.05, class_sep=0.8, random_state=seed)
    tr, cal, te = slice(0, 10_000), slice(10_000, 15_000), slice(15_000, None)
    out = {}
    for name, model in [("naive_bayes", GaussianNB()),
                        ("random_forest", RandomForestClassifier(200, min_samples_leaf=3, n_jobs=-1,
                                                                 random_state=seed))]:
        model.fit(X[tr], y[tr])
        p_te = model.predict_proba(X[te])[:, 1]
        # Calibrate on a score that is not saturated. Naive Bayes multiplies many likelihoods, so its
        # probabilities are often exactly 0.0 or 1.0 in floating point; its log-odds are still finite and ordered.
        if name == "naive_bayes":
            margin = lambda A: np.diff(model.predict_joint_log_proba(A), axis=1)[:, 0]
        else:
            margin = lambda A: logit(model.predict_proba(A)[:, 1])
        z_cal, z_te = margin(X[cal]), margin(X[te])
        pl, iso = Platt().fit(z_cal, y[cal]), Isotonic().fit(z_cal, y[cal])
        probs = dict(raw=p_te, platt=pl.predict(z_te), isotonic=iso.predict(z_te))
        out[name] = dict(y=y[te], probs=probs,
                         metrics={k: dict(log_loss=log_loss(y[te], p), brier=brier(y[te], p), ece=ece(y[te], p),
                                          auc=auc(y[te], p))
                                  for k, p in probs.items()})
    return out


# ------------------------------------------------------------------ figures
COL = dict(platt="#257de0", isotonic="#f47230", raw="#00b894", truth="#666666", text="#191919", grid="#e6e6e6")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(color=COL["grid"], lw=0.6)
    ax.set_axisbelow(True)


def plot_all(folder, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.002, 0.998, 600)

    # 1. the fitted maps against the truth
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (title, truth) in zip(axes, [("Sigmoid-shaped distortion (Platt's home turf)", true_prob_sigmoidal),
                                          ("Plateau distortion (no sigmoid fits)", true_prob_plateau)]):
        s, y = sample(truth, 2000, rng)
        pl, iso = fit_both(s, y)
        mp, fy, _ = reliability(y, s, bins=20)
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls=":")
        ax.scatter(mp, fy, s=22, color="#999999", zorder=3, label="observed frequency (20 bins)")
        ax.plot(grid, truth(grid), color=COL["truth"], lw=2, ls="--", label="true map")
        ax.plot(grid, pl.predict(logit(grid)), color=COL["platt"], lw=2, label=f"Platt (a={pl.a:.2f}, b={pl.b:.2f})")
        ax.step(iso.x_, iso.y_, where="post", color=COL["isotonic"], lw=2,
                label=f"isotonic ({iso.n_levels} levels)")
        ax.set(xlim=(0, 1), ylim=(0, 1), title=title)
        ax.title.set_fontsize(10)
        ax.set_xlabel("model score s", fontsize=9); ax.set_ylabel("P(y = 1 | s)", fontsize=9)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        _style(ax)
    fig.suptitle("What each calibrator can represent: 2,000 calibration points", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "calibration_maps.png"), dpi=150)
    plt.close(fig)

    # 2. learning curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (title, truth) in zip(axes, [("Sigmoid-shaped distortion", true_prob_sigmoidal),
                                          ("Plateau distortion", true_prob_plateau)]):
        sizes, res = learning_curve(truth, seed=seed)
        for k in ("platt", "isotonic"):
            m = res[k].mean(1)
            lo, hi = np.percentile(res[k], [10, 90], axis=1)
            ax.fill_between(sizes, lo, hi, color=COL[k], alpha=0.15, lw=0)
            ax.plot(sizes, m, color=COL[k], lw=2, marker="o", ms=4)
            ax.annotate("Platt" if k == "platt" else "isotonic", (sizes[-1], m[-1]), xytext=(6, 0),
                        textcoords="offset points", fontsize=8, color=COL["text"], va="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("calibration-set size", fontsize=9)
        ax.set_ylabel("excess log loss over the true probability", fontsize=9)
        ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 3)
        _style(ax)
    fig.suptitle("Bias vs. variance: mean of 40 repeats, band = 10th to 90th percentile", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "calibration_learning_curves.png"), dpi=150)
    plt.close(fig)

    # 3. reliability diagrams for real models
    rm = real_models(seed)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (name, title) in zip(axes, [("naive_bayes", "Gaussian naive Bayes (over-confident)"),
                                        ("random_forest", "Random forest (under-confident at the ends)")]):
        y, probs, met = rm[name]["y"], rm[name]["probs"], rm[name]["metrics"]
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls=":")
        for k in ("raw", "platt", "isotonic"):
            mp, fy, _ = reliability(y, probs[k], bins=15, quantile=True)
            lab = {"raw": "uncalibrated", "platt": "Platt", "isotonic": "isotonic"}[k]
            ax.plot(mp, fy, color=COL[k], lw=2, marker="o", ms=4,
                    label=f"{lab}  (ECE {met[k]['ece']:.3f}, log loss {met[k]['log_loss']:.3f})")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("mean predicted probability (15 equal-count bins)", fontsize=9)
        ax.set_ylabel("observed frequency", fontsize=9)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        _style(ax)
    fig.suptitle("Reliability diagrams on 25,000 test points, calibrators fit on 5,000 held-out points", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "calibration_real_models.png"), dpi=150)
    plt.close(fig)


    # 4. the four known forecasts: what each check says
    y, cases, rep = metrics_demo(seed)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls=":")
    cols = dict(true_probability=COL["truth"], over_confident=COL["platt"], under_confident=COL["isotonic"],
                shifted_base_rate=COL["raw"])
    names = dict(true_probability="true probability", over_confident="over-confident (logit x 2)",
                 under_confident="under-confident (logit x 0.5)", shifted_base_rate="base rate off (logit - 0.7)")
    for k, prob in cases.items():
        mp, fy, _ = reliability(y, prob, bins=10, quantile=True)
        r = rep[k]
        ax.plot(mp, fy, color=cols[k], lw=2, marker="o", ms=4,
                label=f"{names[k]}: slope {r['slope']:.2f}, CITL {r['intercept_in_the_large']:+.2f}, "
                      f"ECE {r['ece']:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_title("Reliability diagram (10 equal-count bins), AUC 0.809 for all four", fontsize=10)
    ax.set_xlabel("mean predicted probability", fontsize=9); ax.set_ylabel("observed frequency", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.14), ncol=1)
    _style(ax)
    ax = axes[1]
    labels = [names[k].split(" (")[0] for k in cases]
    x = np.arange(len(cases))
    for j, (part, sign, c) in enumerate([("reliability", 1, COL["isotonic"]), ("resolution", -1, COL["platt"])]):
        vals = np.array([rep[k][part] for k in cases])
        ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, color=c, label=part + (" (subtracted)" if sign < 0 else ""))
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.3f}", (xi + (j - 0.5) * 0.36, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color=COL["text"])
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_title("Brier = reliability - resolution + uncertainty (0.242)", fontsize=10)
    ax.set_ylabel("component of the Brier score", fontsize=9)
    ax.set_ylim(0, 0.085)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=2)
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Same ranking, different calibration: what each check reports", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "calibration_metrics.png"), dpi=150)
    plt.close(fig)

# ------------------------------------------------------------------ report
def main():
    np.set_printoptions(precision=4, suppress=True)
    print("1. Known distortions, 2,000 calibration points, 200,000 test points")
    for name, rows in distortion_table().items():
        print(f"   {name}")
        for k, m in rows.items():
            print(f"     {k:9s} log loss {m['log_loss']:.4f}  Brier {m['brier']:.4f}  ECE {m['ece']:.4f}")

    print("\n2. Excess log loss over the truth (mean of 40 repeats)")
    for name, truth in [("sigmoidal", true_prob_sigmoidal), ("plateau", true_prob_plateau)]:
        sizes, res = learning_curve(truth)
        print(f"   {name}")
        for i, n in enumerate(sizes):
            print(f"     n={n:6d}  Platt {res['platt'][i].mean():.4f}  isotonic {res['isotonic'][i].mean():.4f}")

    print("\n3. Ties", ties_demo())

    print("\n4. Real models (test set of 25,000)")
    for name, r in real_models().items():
        print(f"   {name}")
        for k, m in r["metrics"].items():
            print(f"     {k:9s} " + "  ".join(f"{a} {b:.4f}" for a, b in m.items()))

    print("\n5. Calibration checks on forecasts with a known truth (25,000 cases, 10 bins)")
    keys = ["auc", "ece", "ece_quantile", "mce", "mce_quantile", "brier", "reliability", "resolution", "uncertainty",
            "within_bin", "slope", "intercept_in_the_large", "lr_joint", "p_joint", "hl", "hl_p"]
    _, _, rep = metrics_demo()
    for k, r in rep.items():
        print(f"   {k:18s} " + "  ".join(f"{a} {r[a]:.4g}" for a in keys))
    print("\n6. The same checks on the real models' test predictions")
    for name, r in real_models().items():
        for k, p in r["probs"].items():
            c = calibration_report(r["y"], p)
            print(f"   {name:13s} {k:9s} " + "  ".join(f"{a} {c[a]:.4g}" for a in keys))
    y, cases, _ = metrics_demo()
    print("\n7. ECE vs. number of bins for the TRUE probability (equal-width, equal-count)")
    for b, (e1, e2) in ece_vs_bins(y, cases["true_probability"]).items():
        print(f"   bins {b:3d}: {e1:.4f}  {e2:.4f}")

    print("\n8. Goodness of fit")
    for k, r in misspecified_logistic().items():
        print(f"   in-sample logistic {k:22s} HL {r['hl']['statistic']:.1f} on {r['hl']['df']} df, "
              f"p {r['hl']['p_value']:.3g}; Cox slope {r['cox']['slope']:.3f} p {r['cox']['p_joint']:.3g}; mean p {r['mean_p']:.4f} vs mean y {r['mean_y']:.4f}")
    pv, cox = hl_groups_demo()
    print("   one sample, n=1500, slope-0.85 model: HL p-value by number of groups",
          {g: round(float(v), 3) for g, v in pv.items()}, f"; Cox p {cox:.3g}")
    print("   rejection rate at 5% (200 repeats): HL / Cox for a slope-0.85 model, HL / Cox for a calibrated one")
    for n, r in gof_power().items():
        print(f"     n={n:6d}  " + "  ".join(f"{a} {b:.2f}" for a, b in r.items()))
    print("\n9. Goodness of fit vs. two-sample test")
    for k, r in gof_vs_two_sample().items():
        print(f"   {k:16s} " + "  ".join(f"{a} {b:.3g}" for a, b in r.items()))

    if "--plot" in sys.argv:
        plot_all(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
        print("\nfigures written to 20-evaluation/figures/")


if __name__ == "__main__":
    main()
