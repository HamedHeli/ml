"""Summarize the coverage study: bias, empirical SD, mean and median Wald SE, RMSE, 95% coverage per (tau, variant).

usage: python analyze.py results/truth.json results/*.jsonl
"""
import json, sys
from collections import defaultdict
import numpy as np

VARIANTS = ["initial", "common", "common_noclip", "seq", "cf2_common"]


def load(truth_path, paths):
    truth = {int(k): v["truth"] for k, v in json.load(open(truth_path)).items()}
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    seen, uniq = set(), []
    for r in rows:
        if (r["tau"], r["seed"]) not in seen:
            seen.add((r["tau"], r["seed"])); uniq.append(r)
    return truth, uniq


def summarize(truth, rows):
    by = defaultdict(list)
    for r in rows:
        by[r["tau"]].append(r)
    out = {}
    for tau in sorted(by):
        psi = truth[tau]
        for v in VARIANTS:
            rs = [r[v] for r in by[tau] if v in r]
            if not rs:
                continue
            est = np.array([x["est"] for x in rs]); se = np.array([x["se"] for x in rs])
            cover = np.abs(est - psi) <= 1.96 * se
            out[(tau, v)] = dict(
                reps=len(rs), truth=psi, bias=est.mean() - psi, emp_sd=est.std(ddof=1),
                mean_se=se.mean(), median_se=np.median(se), rmse=np.sqrt(((est - psi) ** 2).mean()),
                coverage=cover.mean(), cov_mcse=np.sqrt(cover.mean() * (1 - cover.mean()) / len(rs)),
                # coverage if the interval used the Monte Carlo SD of the estimator (oracle SE):
                # separates "SE too small" from "estimator biased"
                oracle_cov=(np.abs(est - psi) <= 1.96 * est.std(ddof=1)).mean(),
                g_max_med=np.median([x.get("g_max", np.nan) for x in rs]),
                frac_clipped=np.mean([x.get("frac_clipped", np.nan) for x in rs]),
            )
    return out


if __name__ == "__main__":
    truth, rows = load(sys.argv[1], sys.argv[2:])
    s = summarize(truth, rows)
    cols = ["reps", "truth", "bias", "emp_sd", "mean_se", "median_se", "rmse", "coverage", "cov_mcse", "oracle_cov",
            "g_max_med", "frac_clipped"]
    print("| tau | variant | " + " | ".join(cols) + " |")
    print("|" + "---|" * (len(cols) + 2))
    for (tau, v), d in s.items():
        print(f"| {tau} | {v} | " + " | ".join(f"{d[c]:.4f}" if isinstance(d[c], float) else str(d[c]) for c in cols) + " |")
