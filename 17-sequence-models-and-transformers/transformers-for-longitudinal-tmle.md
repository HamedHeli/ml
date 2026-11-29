# Transformers as nuisance learners for longitudinal TMLE: what exists, what is missing (November 2026)

[back to the folder](README.md) · Transformer basics: [transformer anatomy Q&A](transformer-anatomy-qa.md) · causal DAGs: [14 Graphical models](../14-graphical-models/)

**The question.** Use attention (causal-masked sequence models, the next-token setup) to fit the nuisances of
longitudinal TMLE for time-varying treatments: the sequential outcome regressions `Q_t` and the propensities `g_t`.
Is anyone already doing this?

**The short answer: yes, the core idea has been published, but the statistics around it are still thin.**
*Deep LTMLE* (Shirakawa et al., van der Laan's group, ICML 2024) does exactly this: one decoder-only transformer with
`Q` and `g` heads, a temporal-difference loss for the `Q` recursion, then a TMLE targeting step and EIF-based
confidence intervals. So "put a transformer inside LTMLE" is not new by itself. What is still open is the part a
statistician cares about: whether the intervals are valid at long horizons (Deep LTMLE's own coverage falls to
0.71 at τ = 30 in its hardest simulation), how to cross-fit a model that shares one backbone across all time points,
what to do when positivity decays over a long horizon, and a benchmark that scores coverage rather than RMSE.

Every paper below was opened and read (abstract plus method and experiments) on 2026-11-28. Where a detail could not
be checked it says so.

## Why the idea fits so well

LTMLE for a regime `d` with data `O = (L_0, A_0, L_1, A_1, …, L_T, A_T, Y)` needs, for each `t`:

| Nuisance | Conditions on | Target |
| --- | --- | --- |
| `g_t(a | h_t)` | history `H_t = (L_0, A_0, …, L_t)` | the observed treatment `A_t` (a classifier) |
| `Q_t(h_t, a_t)` | `H_t` and `A_t` | `Q_{t+1}` evaluated at `A_{t+1} = d(H_{t+1})`, ending at `Q_{T+1} = Y` |

Both are functions of a *prefix* of the sequence, which is what a causal mask gives you: one forward pass over
`L_0, A_0, L_1, A_1, …` produces a representation at every position that sees only the past. Put a `g` head on each
`L_t` token and a `Q` head on each `A_t` token and you get all `2(T+1)` nuisances from one model, with weights
shared across time (unlike classic LTMLE, which fits `T+1` separate regressions with Super Learner).

The catch is that `Q_t` is **not** a next-token prediction. Its target is the next `Q` evaluated under the regime,
which itself is a model output. That is a Bellman-style recursion, which is why Deep LTMLE borrows temporal-difference
learning from RL, and why "train with next-token loss and read off `Q`" does not work on its own.

## The papers

### (a) Deep sequence models for counterfactuals over time (no targeting, no valid CIs)

These are the ML lineage. They predict history-conditional counterfactual outcomes and handle time-varying
confounding by weighting, adversarial balancing or G-computation. None of them reports confidence intervals or coverage.

- **Recurrent Marginal Structural Networks (RMSN).** Lim, Alaa, van der Schaar, NeurIPS 2018.
  [paper](https://papers.nips.cc/paper/2018/hash/56e6a93212e4482d99c84a639d254b67-Abstract.html).
  The first of the line: RNN propensity networks give inverse-probability weights, and a weighted seq2seq RNN
  forecasts outcomes under a planned treatment sequence. IPW-based, so only consistent if the propensity is right; not
  doubly robust, no intervals. (Paper exists; it is cited as the RMSN baseline by every paper in this list. Its body
  was not re-read here.)
- **Counterfactual Recurrent Network (CRN).** Bica, Alaa, Jordon, van der Schaar, ICLR 2020.
  [arXiv 2002.04083](https://arxiv.org/abs/2002.04083). LSTM encoder-decoder for `E[Y_{t+τ}[a_{t:t+τ−1}] | H_t]`.
  Replaces IPW with an adversarial treatment-invariant representation (gradient reversal). Not DR; the paper says
  variational dropout could give uncertainty intervals but reports none.
- **G-Net.** Li, Hu, Lu, Utsumi, Chakraborty, Sow, Madan, Li, Ghalwash, Shahn, Lehman, ML4H 2021 (PMLR 158).
  [paper](https://proceedings.mlr.press/v158/li21a.html). LSTM models of the covariate process plus Monte Carlo
  g-computation for **dynamic** regimes. Plug-in g-formula, so it is only right if every conditional density is
  right; no DR, no intervals (model uncertainty left as future work).
- **Causal Transformer (CT).** Melnychuk, Frauen, Feuerriegel, ICML 2022.
  [arXiv 2204.07258](https://arxiv.org/abs/2204.07258). Three transformer subnetworks (covariates, treatments,
  outcomes) with cross-attention and adversarial "counterfactual domain confusion" balancing, trained end to end for
  τ-step-ahead counterfactual outcomes. The standard transformer baseline. Not DR, RMSE only.
- **TE-CDE.** Seedat, Imrie, Bellot, Qian, van der Schaar, ICML 2022.
  [arXiv 2206.08311](https://arxiv.org/abs/2206.08311). Neural controlled differential equations for
  irregularly sampled, continuous-time data, with adversarial balancing. Not DR, no intervals.
- **Causal CPC.** El Bouchattaoui, Tami, Lepetit, Cournède, NeurIPS 2024.
  [arXiv 2406.00535](https://arxiv.org/abs/2406.00535). GRU encoder trained with contrastive predictive coding and a
  mutual-information balancing term. Not DR, no intervals.
- **G-Transformer (Xiong et al.).** Xiong, Wu, Deng, Su, Shahn, Lehman, 2024.
  [arXiv 2406.05504](https://arxiv.org/abs/2406.05504). The transformer version of G-Net: transformer models of the
  covariate process, Monte Carlo g-computation under fixed and dynamic regimes. Shows calibration plots but no
  coverage; says model uncertainty is future work.
- **IGC-Net (first released as "G-Transformer").** Hess, Frauen, Melnychuk, Feuerriegel, 2024; the current version is
  marked as an ICLR 2026 paper. [arXiv 2405.21012](https://arxiv.org/abs/2405.21012). Note the name clash with the
  previous entry. Regression-based **iterative** G-computation, i.e. the same `Q_t` recursion as LTMLE, with a
  transformer backbone, for conditional average potential outcomes. This is the closest ML paper to "transformer
  `Q_t`", but it has no propensity model and no targeting, so it is a plug-in, not DR.
- **SCIP-Net.** Hess, Feuerriegel, ICLR 2025. [arXiv 2410.03514](https://arxiv.org/abs/2410.03514).
  Continuous-time, neural-CDE networks trained with stabilized inverse-propensity weights. IPW, not DR, no intervals.
- **CausalLongPFN.** Zare, Zare, Rahimi, Salarikia, Kashkooli, arXiv June 2026.
  [arXiv 2606.05797](https://arxiv.org/abs/2606.05797). A prior-fitted network: a Causal-Transformer-style encoder
  pretrained on synthetic temporal structural causal models and used frozen, in-context, at test time. Plug-in, no
  propensity fitting, no intervals. Relevant as the "foundation model" end of the spectrum.

### (b) Sequence learners combined with targeting, influence functions or orthogonal losses

This is the part that answers "has anyone done it?".

- **Deep LTMLE.** Shirakawa, Li, Wu, Qiu, Li, Zhao, Iso, van der Laan, ICML 2024 (PMLR 235).
  [arXiv 2404.04399](https://arxiv.org/abs/2404.04399) ·
  [proceedings](https://proceedings.mlr.press/v235/shirakawa24a.html).
  **This is your idea, already published.** A decoder-only transformer with heterogeneous type embeddings (covariate,
  treatment and outcome tokens are different types) and `Q` and `g` heads; the `Q` heads are trained with a
  temporal-difference loss so the recursion is learned in one model. Then a one-dimensional logistic fluctuation with
  a single ε shared across time (plus a sequential-targeting variant) solves the efficient influence function
  (Theorem 4.1 gives it). Estimand: `E[Y^g]` under a dynamic regime, and cumulative incidence for survival.
  CIs: Wald, estimate ± 1.96·σ̂ from the EIF. Coverage in the complex synthetic survival study (n = 1000):
  1.00 / 0.94 / 0.71 at τ = 10 / 20 / 30, while LTMLE with GLM or Super Learner covers 1.00 everywhere
  (conservatively). In a semi-synthetic study Deep LTMLE covers 1.00 / 0.95 / 1.00 where Super Learner LTMLE drops
  to 0.70 / 0.45 / 0.25. So it beats classic LTMLE on bias when the nuisances are hard, but undercovers at long
  horizons. Double robustness is inherited from TMLE but not stated as a theorem for the deep estimator.
- **DeepACE.** Frauen, Hatt, Melnychuk, Feuerriegel, AAAI 2023.
  [arXiv 2203.01228](https://arxiv.org/abs/2203.01228). The RNN predecessor of Deep LTMLE: an LSTM iterative
  G-computation network with propensity heads and a sequential targeting layer (perturbation ε and a targeting
  regularizer trained jointly). Average causal effect between two
  **static** regimes. Claims double robustness and asymptotic efficiency (Theorem 1). Reports error over 5 runs but
  **no confidence intervals or coverage**.
- **Targeted Deep Architectures (TDA).** Li, McCoy, Gunter, Lee, Schuler, van der Laan, 2025.
  [arXiv 2507.12435](https://arxiv.org/abs/2507.12435). Not longitudinal, but the most useful building block:
  instead of a separate fluctuation model, it freezes most weights and moves a small subset of a trained network
  along the (projected) influence-function direction, so targeting happens *inside* the network. Coverage on IHDP:
  0.92 (vs 0.735 for the plug-in); survival curve under informative censoring: 91% (vs 76% for the initial network).
  Experiments use Dragonnet and a neural hazard model, not a sequence model.
- **DeepBlip.** Ma, Frauen, Feuerriegel, 2025. [arXiv 2511.14545](https://arxiv.org/abs/2511.14545). Structural
  nested mean models ("blip" functions) for CATE over time, with a transformer backbone and a Neyman-orthogonal loss
  (so first-order insensitivity to nuisance error). A different target from LTMLE (conditional effects, not a
  population mean), and no intervals.
- **OrthoGen.** Garriga, Melnychuk, Hess, Serrahima de Cambra, Brando, Sanz, Feuerriegel, arXiv October 2026.
  [arXiv 2610.10210](https://arxiv.org/abs/2610.10210). Orthogonal (Theorem 1) and rate doubly robust (Theorem 2)
  learning of the *distribution* of potential outcomes over time, with a transformer history encoder and
  flow/diffusion heads. No intervals.
- **DR survival effects under time-varying treatment.** Garriga, Mesinovic, De Bretton-Gordon, Sanz, Brando, Zhu,
  arXiv October 2026. [arXiv 2610.26710](https://arxiv.org/abs/2610.26710). Doubly robust, Neyman-orthogonal learner
  for heterogeneous survival effects with history-dependent censoring; model-agnostic nuisances. Intervals were not
  found in the sections read.
- **DR-FRL.** Ran, Shen, Guan, arXiv July 2026. [arXiv 2607.28567](https://arxiv.org/abs/2607.28567). Doubly robust
  estimation of `E[Y^g]` with irregularly sampled histories: Set-Transformer or Deep-Sets encoders turn irregular
  measurements into a state, then `Q`, treatment and censoring heads feed a sequential DR (EIF) recursion, with
  **cross-fitting** and Wald intervals for the mean aggregator. The closest recent paper to Deep LTMLE with
  cross-fitting built in (the encoder is set-based rather than a causal-masked decoder).

### Statistical backbone (non-neural, but you will cite these)

- **Dynamic DML.** Lewis, Syrgkanis, NeurIPS 2021. [arXiv 2002.07285](https://arxiv.org/abs/2002.07285).
  Sequential Neyman-orthogonal moments with cross-fitting for dynamic treatment effects in a partially linear Markov
  model; simulated coverage 91–94.5% at n = 500 and 94–95% at n = 2000.
- **Automatic debiased ML for dynamic treatment effects.** Chernozhukov, Newey, Singh, Syrgkanis, 2022.
  [arXiv 2203.13887](https://arxiv.org/abs/2203.13887). Learns the Riesz representers of the nested functional
  directly (a recursive orthogonal moment), so you never invert products of propensities. Proves double robustness.
  Relevant because long-horizon weights are the main instability in LTMLE.
- **Cross-world weighting under positivity violations.** McClean, Díaz, 2025.
  [arXiv 2507.10774](https://arxiv.org/abs/2507.10774). Defines longitudinal estimands that stay identified when
  positivity fails, with EIF-based estimators that are asymptotically normal. A natural target for long horizons.
- **Foundation models as nuisance learners (point treatment).** Weckstein, Dahabreh, Zitnik, Hernández-Díaz,
  Schneeweiss, 2026, work in progress. [arXiv 2611.11381](https://arxiv.org/abs/2611.11381). Plugs TabPFN and Mitra
  into IPW, g-computation, AIPW and TMLE with and without cross-fitting, and checks coverage. Asks "does better
  prediction mean better causal estimates?" for one time point only.

### Summary table

| Paper | Estimand | Backbone | Propensity | Targeting / DR / orthogonal | CIs + coverage |
| --- | --- | --- | --- | --- | --- |
| RMSN 2018 | cond. outcome | RNN | yes (IPW) | no | no |
| CRN 2020 | cond. outcome | LSTM | adversarial | no | no |
| G-Net 2021 | cond. outcome, dynamic | LSTM | no | no | no |
| Causal Transformer 2022 | cond. outcome | transformer | adversarial | no | no |
| TE-CDE 2022 | cond. outcome, cont. time | neural CDE | adversarial | no | no |
| DeepACE 2023 | ATE, static | LSTM | yes | targeting layer, DR claimed | **no** |
| Deep LTMLE 2024 | `E[Y^g]`, dynamic, survival | **decoder transformer** | yes | **TMLE** | **yes; 0.71 at τ = 30** |
| Causal CPC 2024 | cond. outcome | GRU | MI balancing | no | no |
| G-Transformer (Xiong) 2024 | cond. outcome, dynamic | transformer | no | no | no |
| IGC-Net 2024/26 | CAPO | transformer | no | no (iterative G-comp.) | no |
| SCIP-Net 2025 | CAPO, cont. time | neural CDE | yes (stabilized IPW) | no | no |
| TDA 2025 | ATE, survival curve | Dragonnet, MLP | yes | in-network TMLE | yes (0.92, 0.91) |
| DeepBlip 2025 | CATE over time | transformer | yes | orthogonal | no |
| CausalLongPFN 2026 | cond. outcome | pretrained PFN | no | no | no |
| DR-FRL 2026 | `E[Y^g]` | set encoders | yes | DR + cross-fitting | Wald |
| OrthoGen 2026 | cond. distribution | transformer + flows | yes | orthogonal, DR | no |

## Gap analysis

1. **Valid inference at long horizons is unsolved.** The one paper that puts a transformer inside LTMLE and reports
   coverage loses it as τ grows (0.94 → 0.71 from τ = 20 to 30). The likely causes are the usual ones made worse by
   deep nets: products of `g_t` that get tiny over 30 steps, an overfit `Q` (TMLE's EIF variance is too small when
   the initial fit interpolates), and a single shared ε that cannot fix time-specific bias. Nobody has pulled these
   apart.
2. **Cross-fitting for a shared-backbone sequence model is not worked out.** Classic theory (DML, CV-TMLE) wants
   nuisances fit on folds not used for estimation; splitting by individual is the obvious choice, but training one
   transformer K times is expensive, and the Donsker-free guarantee for a model whose `Q_t` heads are trained on each
   other's outputs (TD targets) has not been proven. DR-FRL cross-fits but with set encoders; the deep-ML papers in
   (a) and most in (b) do not. Whether Deep LTMLE cross-fits should be checked in its appendix; the main text read
   here does not report it.
3. **Positivity over long horizons.** Every method here assumes positivity at each step. With continuous or many-
   valued treatments and long τ, the cumulative weight `∏ 1/g_t` explodes. Attention models make it easy to fit sharp
   (overconfident) propensities, which makes this worse. Estimands that do not need full positivity (stochastic or
   modified treatment policies, McClean–Díaz cross-world weights) have not been paired with transformer nuisances.
4. **Benchmarks score the wrong thing.** Most ML papers in (a) use the synthetic tumour-growth simulator and/or a
   semi-synthetic MIMIC-III set and report RMSE of individual counterfactual trajectories. TMLE cares about bias,
   variance and coverage of a population estimand over many replications. No shared benchmark reports coverage across
   horizon length, positivity strength and sample size.
5. **Theory for the nuisance rate.** TMLE needs roughly `‖Q̂ − Q‖·‖ĝ − g‖ = o_P(n^{-1/2})`. There are no
   convergence rates for transformers fit with TD losses on this kind of data, so the guarantee is borrowed, not
   earned. HAL-based LTMLE has rates; a "transformer + HAL fallback" or a rate-free argument (e.g. via cross-fitting
   and empirical-process-free remainder bounds) is open.
6. **Pretrained sequence models.** CausalLongPFN pretrains on synthetic
   SCMs, but nobody has asked whether a pretrained backbone makes LTMLE *more* or *less* valid. Weckstein et al. ask
   this only for one time point.

## Three concrete project ideas

**1. Why does Deep LTMLE lose coverage at long horizons, and what fixes it?** (closest to existing code, good first
project.) Reproduce the τ = 10 / 20 / 30 coverage table, then ablate one thing at a time: shared vs per-time ε;
cross-fitting by individual (K = 2, 5) vs none; TD-trained `Q` vs iterative fits; propensity truncation; EIF Wald
intervals vs a nonparametric bootstrap. The output is a coverage-vs-horizon plot per variant and a recommended
recipe. A cheap version of cross-fitting worth testing: train the backbone once on all data, then cross-fit only the
heads, and measure how much that loses relative to full cross-fitting.

> **Started:** a first replication of idea 1 is in [deep-ltmle-coverage/](deep-ltmle-coverage/README.md). With the
> authors' code and their simple survival DGP, targeted Deep LTMLE covers 0.92 / 0.94 / 0.98 at τ = 10 / 20 / 30; only
> the untargeted plug-in undercovers. The paper's complex DGP (the one with 0.71) is underspecified and still untested.

**2. Targeting inside the transformer.** Combine Deep LTMLE with Targeted Deep Architectures: instead of a separate
logistic fluctuation per time point, update a small set of weights (say the `Q` heads, or a LoRA adapter on the last
block) along the projected EIF direction for all `t` at once. This gives one network that is both the nuisance model
and the targeted estimator, and it extends naturally to several estimands (several regimes, several horizons) at once.
The research questions are whether the projected-EIF update keeps coverage at long τ and whether it scales better than
`T+1` separate fluctuations.

**3. Positivity-robust estimands with attention nuisances, plus a coverage benchmark.** Pair a transformer with
estimands that stay identified when positivity decays (modified treatment policies, incremental propensity
interventions, or McClean–Díaz cross-world weights), and compare against Deep LTMLE for the static or dynamic regime
on the same data as τ grows. Ship it with a small open benchmark: the tumour-growth and MIMIC semi-synthetic
generators, but scored on bias, variance and 95% coverage over ≥ 500 replications, for τ from 5 to 50 and for weak vs
strong confounding. Even the benchmark alone would be a useful contribution, given gap 4.

## Knowledge gap

- **Prerequisites.** The `Q_t` recursion, the longitudinal EIF and why TMLE needs the product rate: van der Laan and
  Rose, *Targeted Learning in Data Science* (2018), chapters on longitudinal TMLE. Sequential exchangeability and
  g-computation: Hernán and Robins, *Causal Inference: What If*, part III. TD learning: Sutton and Barto, chapter 6.
- **Things to check before starting.** Whether Deep LTMLE's code is public and whether its appendix describes
  cross-fitting; which of the 2026 preprints (DR-FRL, OrthoGen, Garriga et al.) have been accepted anywhere.
- **Not covered here.** Bayesian sequence models (e.g. Bayesian neural CDEs) that give posterior intervals rather
  than frequentist ones, and off-policy evaluation in RL, which estimates the same `E[Y^g]` under a different name.

## References

1. Lim, Alaa, van der Schaar (2018). Forecasting Treatment Responses Over Time Using Recurrent Marginal Structural Networks. NeurIPS. https://papers.nips.cc/paper/2018/hash/56e6a93212e4482d99c84a639d254b67-Abstract.html
2. Bica, Alaa, Jordon, van der Schaar (2020). Estimating Counterfactual Treatment Outcomes over Time through Adversarially Balanced Representations. ICLR. https://arxiv.org/abs/2002.04083
3. Li, Hu, Lu, Utsumi, Chakraborty, Sow, Madan, Li, Ghalwash, Shahn, Lehman (2021). G-Net: a Recurrent Network Approach to G-Computation for Counterfactual Prediction Under a Dynamic Treatment Regime. ML4H, PMLR 158. https://proceedings.mlr.press/v158/li21a.html
4. Melnychuk, Frauen, Feuerriegel (2022). Causal Transformer for Estimating Counterfactual Outcomes. ICML. https://arxiv.org/abs/2204.07258
5. Seedat, Imrie, Bellot, Qian, van der Schaar (2022). Continuous-Time Modeling of Counterfactual Outcomes Using Neural Controlled Differential Equations. ICML. https://arxiv.org/abs/2206.08311
6. Frauen, Hatt, Melnychuk, Feuerriegel (2023). Estimating Average Causal Effects from Patient Trajectories. AAAI. https://arxiv.org/abs/2203.01228
7. Shirakawa, Li, Wu, Qiu, Li, Zhao, Iso, van der Laan (2024). Longitudinal Targeted Minimum Loss-based Estimation with Temporal-Difference Heterogeneous Transformer. ICML. https://arxiv.org/abs/2404.04399
8. El Bouchattaoui, Tami, Lepetit, Cournède (2024). Causal Contrastive Learning for Counterfactual Regression Over Time. NeurIPS. https://arxiv.org/abs/2406.00535
9. Xiong, Wu, Deng, Su, Shahn, Lehman (2024). G-Transformer: Counterfactual Outcome Prediction under Dynamic and Time-varying Treatment Regimes. https://arxiv.org/abs/2406.05504
10. Hess, Frauen, Melnychuk, Feuerriegel (2024; ICLR 2026 version). IGC-Net for Conditional Average Potential Outcome Estimation over Time (first titled "G-Transformer for Conditional Average Potential Outcome Estimation over Time"). https://arxiv.org/abs/2405.21012
11. Hess, Feuerriegel (2025). Stabilized Neural Prediction of Potential Outcomes in Continuous Time. ICLR. https://arxiv.org/abs/2410.03514
12. Li, McCoy, Gunter, Lee, Schuler, van der Laan (2025). Targeted Deep Architectures: A TMLE-Based Framework for Robust Causal Inference in Neural Networks. https://arxiv.org/abs/2507.12435
13. Ma, Frauen, Feuerriegel (2025). DeepBlip: Estimating Conditional Average Treatment Effects Over Time. https://arxiv.org/abs/2511.14545
14. Zare, Zare, Rahimi, Salarikia, Kashkooli (2026). Causal Longitudinal Prior-Fitted Networks for Counterfactual Outcome Prediction. https://arxiv.org/abs/2606.05797
15. Ran, Shen, Guan (2026). Doubly Robust Functional Representation Learning for Longitudinal Causal Inference with Irregular Histories. https://arxiv.org/abs/2607.28567
16. Garriga, Melnychuk, Hess, Serrahima de Cambra, Brando, Sanz, Feuerriegel (2026). OrthoGen: A Generative Orthogonal Learner for Time-Varying Treatments. https://arxiv.org/abs/2610.10210
17. Garriga, Mesinovic, De Bretton-Gordon, Sanz, Brando, Zhu (2026). Doubly Robust Learning of Heterogeneous Survival Treatment Effects under Time-Varying Treatments. https://arxiv.org/abs/2610.26710
18. Lewis, Syrgkanis (2021). Double/Debiased Machine Learning for Dynamic Treatment Effects. NeurIPS. https://arxiv.org/abs/2002.07285
19. Chernozhukov, Newey, Singh, Syrgkanis (2022). Automatic Debiased Machine Learning for Dynamic Treatment Effects and General Nested Functionals. https://arxiv.org/abs/2203.13887
20. McClean, Díaz (2025). Propensity Score Weighting across Counterfactual Worlds: Longitudinal Effects under Positivity Violations. https://arxiv.org/abs/2507.10774
21. Weckstein, Dahabreh, Zitnik, Hernández-Díaz, Schneeweiss (2026). Does Predictive Performance Translate to Causal Performance? Evaluating Tabular Foundation Models as Nuisance Learners for Causal Effect Estimation. https://arxiv.org/abs/2611.11381
