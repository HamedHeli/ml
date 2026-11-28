# Does Deep LTMLE lose coverage at long horizons? A replication (November 2026)

[back to the survey note](../transformers-for-longitudinal-tmle.md) · [back to the folder](../README.md)

**The question.** In Deep LTMLE's own complex simulation (Shirakawa et al., ICML 2024, Table 1), 95% coverage falls
from 1.00 at τ = 10 to 0.94 at τ = 20 and 0.71 at τ = 30. Why, and what fixes it? This is project idea 1 from the
survey note.

**The short answer, so far.** With the authors' own code and their fully specified survival DGP, we **do not**
reproduce the collapse once the targeting step is run. Targeted Deep LTMLE covers 0.92 / 0.94 / 0.98 at τ = 10 / 20 /
30, and 2-fold cross-fitting gives 0.92 / 0.95 / 0.96. What does undercover is the **untargeted plug-in** (0.85 / 0.84 /
0.89). Its Wald interval uses the EIF variance, but its spread across replications is much larger than that SE
(0.056 vs 0.032 at τ = 30), because a plug-in is not asymptotically linear. The paper's headline 0.71 row is labelled
"initial estimate with TDHT", the untargeted plug-in, so part of the paper's drop is this effect. But the paper's
targeted variants (0.73 and 0.76) also undercover in its complex DGP, so the rest has to come from something our
DGP lacks: harder nuisances, stronger time dependence, or weaker positivity. Weight clipping at 100 hardly changes
coverage, but it prevents rare blow-ups: in one τ = 30 replication the unclipped targeted estimate was 0.674 (truth
0.185) with SE 1.5.

## Setup

| | |
| --- | --- |
| Code | the authors' package [`shirakawatoru/dltmle`](https://github.com/shirakawatoru/dltmle) at commit `2a27886`, MIT; [`dltmle_patched.py`](dltmle_patched.py) is their model file with the weight clip made a parameter |
| DGP | `dltmle.example_dgp`: survival outcome with censoring, W ~ N(0,1), one time-varying L_t, sticky treatment (logit has `5·A_{t−1}`). Close to the paper's "simple synthetic survival" setting (Appendix F.2) plus censoring. The paper's complex DGP (F.3) could not be used: `p`, `L̄_j` and `Ā` are undefined on the page and "tan" looks like a typo for tanh |
| Estimand | `E[Y_τ^{ā=1}]`, risk by τ under always-treat and no censoring |
| Truth | Monte Carlo, n = 10⁶ under the intervention: 0.0664 / 0.1279 / 0.1854 (MC SE ≤ 0.0004), [`truth.py`](truth.py) |
| Sample size, reps | n = 1000; 100 replications at τ = 20, 30 (GitHub Actions); 59 so far at τ = 10 (cloud CPU, still running) |
| Network | fixed, not tuned: embedding 16, time 8, type 8, hidden 32, 2 layers, 4 heads, dropout 0, Adam lr 1e-3, α = β = 0.1, 100 epochs, batch 64. The paper tuned per setting on a 30% validation split; we fixed one setting in advance so the variants are comparable |
| Interval | Wald, estimate ± 1.96 · sqrt(P_n D*² / n), as in the paper |

Variants, all computed on the same simulated data set in each replication ([`run.py`](run.py)):

| Variant | What it is |
| --- | --- |
| `initial` | the TD-trained transformer plug-in, no targeting (the paper's "Deep LTMLE" row) |
| `common` | plus the package's common-ε targeting, cumulative weights clipped at 100 (package default) |
| `common_noclip` | the same fit, clip raised to 10⁶ |
| `seq` | per-time sequential ε targeting (the paper's † variant) |
| `cf2_common` | 2-fold cross-fitting: train on one half, target and evaluate on the other, average the two estimates, pool the centered ICs for the SE |

## Results

From [`analyze.py`](analyze.py) on [`results/`](results/). `emp SD` is the Monte Carlo standard deviation of the
estimates; `oracle cov.` is coverage if the interval used that SD instead of the estimated SE, which separates "the
SE is too small" from "the estimator is biased". Coverage has a Monte Carlo SE of about 0.02–0.04.

| τ | variant | reps | bias | emp SD | mean SE | RMSE | **coverage** | oracle cov. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | initial | 59 | −0.0019 | 0.0174 | 0.0152 | 0.0174 | **0.85** | 0.95 |
| 10 | common | 59 | −0.0016 | 0.0140 | 0.0151 | 0.0139 | **0.92** | 0.97 |
| 10 | seq | 59 | −0.0012 | 0.0145 | 0.0151 | 0.0144 | **0.90** | 0.97 |
| 10 | cf2_common | 59 | −0.0039 | 0.0139 | 0.0169 | 0.0143 | **0.92** | 0.97 |
| 20 | initial | 100 | 0.0066 | 0.0324 | 0.0232 | 0.0329 | **0.84** | 0.95 |
| 20 | common | 100 | −0.0012 | 0.0223 | 0.0230 | 0.0222 | **0.94** | 0.96 |
| 20 | common_noclip | 100 | −0.0013 | 0.0224 | 0.0230 | 0.0223 | **0.94** | 0.96 |
| 20 | seq | 100 | −0.0015 | 0.0228 | 0.0230 | 0.0228 | **0.93** | 0.95 |
| 20 | cf2_common | 100 | −0.0039 | 0.0226 | 0.0251 | 0.0229 | **0.95** | 0.95 |
| 30 | initial | 100 | 0.0169 | 0.0560 | 0.0322 | 0.0583 | **0.89** | 0.98 |
| 30 | common | 100 | −0.0008 | 0.0291 | 0.0321 | 0.0289 | **0.98** | 0.99 |
| 30 | common_noclip | 100 | 0.0030 | 0.0560 | 0.0457 | 0.0558 | **0.98** | 0.99 |
| 30 | seq | 100 | −0.0031 | 0.0280 | 0.0318 | 0.0280 | **0.97** | 0.99 |
| 30 | cf2_common | 100 | −0.0039 | 0.0294 | 0.0349 | 0.0295 | **0.96** | 0.98 |

(At τ = 10 the `common_noclip` row equals `common`, since no weight reached 100.)

What the table says:

1. **Targeting is what makes the intervals valid.** The plug-in's estimated SE is right in size (it is the targeted
   estimator's SE), but the plug-in itself is noisier and biased. At τ = 30 its spread is 0.056 against an SE of 0.032.
   One targeting step halves the RMSE (0.058 → 0.029) and brings coverage to nominal.
2. **Common ε vs per-time ε makes no real difference here** (within Monte Carlo error at every τ).
3. **Cross-fitting costs little and helps a little.** The SE is 5–10% wider, bias is slightly larger in magnitude
   (half the training data), and coverage is the most stable across τ (0.92 / 0.95 / 0.96). Its cost is two extra
   trainings on half the data, about the same wall time as one full fit.
4. **Clipping the cumulative weight at 100 is a safety net.** It binds in under 0.03% of person-time, but without it
   one τ = 30 replication blew up (0.674 ± 1.5), which doubles the empirical SD.
5. **Slight over-coverage at τ = 30** (0.98): the EIF-based SE (0.032) is a bit larger than the actual spread (0.029).

## What this does not show, and next steps

- **The paper's complex DGP is still untested.** It is the one with the 0.71, and its equations are incomplete. Next
  step: email the authors for the simulation script, or rebuild F.3 with stated assumptions (p = 5 covariates, L̄_j and
  Ā as running means over the last h steps, tanh for "tan") and rerun this exact harness on it.
- **Harder positivity.** In this DGP, always-treat has decent support (median max weight 21 / 29 / 56). A DGP that
  makes `∏ 1/g_t` heavier-tailed as τ grows would show whether clipping, cross-fitting or a different estimand is
  needed.
- **Tuning.** We used one fixed architecture. A tuned or larger network can overfit `Q` and shrink the EIF variance;
  that is exactly where cross-fitting should matter more than it does here.
- **More replications.** 100 replications put coverage at ±0.02–0.04; 500 would tighten that to about ±0.01.

## How to rerun

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install --no-deps git+https://github.com/shirakawatoru/dltmle.git@2a27886d030e91b9d53a0d8a7594e11f407dc565
python run.py --tau 10 --seeds 0-9 --out results/my_tau10.jsonl     # about 2 min per replication on one core at τ = 10
python analyze.py results/truth.json results/*.jsonl
```

Long runs go through [`.github/workflows/deep-ltmle-coverage.yml`](../../.github/workflows/deep-ltmle-coverage.yml):
push to the branch `runs/deep-ltmle-coverage`, and 50 jobs run 4 replications each. One τ = 30 replication (all
variants) takes about 14 minutes on one runner core, and the whole τ = 20 + 30 study took 37 minutes of wall time.
