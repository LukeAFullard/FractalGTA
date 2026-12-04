# FGTA Stage 1: Trend and Step Detection for Irregular, Persistent Water-Quality Records

`fgta_stage1` is the Stage 1 core of **Fractal Gauge Trend Attribution (FGTA)**. It provides trend and step-change inference for irregularly sampled environmental time series with persistent 1/f^β ("fractal") noise, such as river and groundwater chemistry.

Standard tools like Mann–Kendall assume weak or short-range correlation and report too many "significant" trends on persistent data. FGTA instead fits a long-memory covariance model directly on the irregular sample times. It carries the uncertainty in the memory parameters into every trend estimate and gives calibrated Bayesian and frequentist answers.

> **Status: research prototype (alpha).** The Stage 0 numerical checks and the Stage 1 core are implemented. The Stage 1 benchmark study has not been run yet, so the method is not yet validated for operational use. See the [plan](docs/fgta_end_to_end_plan_v5.md) for the roadmap and exit gates.

## What it does

- **Linear trends and known-date steps** (Case A), plus **unknown-date steps** (Case B) with date localization.
- **Irregular sampling** with no interpolation or gap filling, including cadence changes and high-frequency bursts.
- **One covariance model across β from 0.02 to 2.9**, stationary and non-stationary alike, with a separate short-scale roughness parameter and a measurement-noise (nugget) term.
- **Two inference modes:**
  - *Bayesian:* posterior median, 95% credible interval, tail probability, and Bayes factors with step-date probabilities.
  - *Frequentist:* profile likelihood-ratio tests with parametric-bootstrap p-values and confidence intervals.
- **Optional flow adjustment:** log-discharge (optionally season-dependent) can be included as a covariate.

## Installation

Requires Python ≥ 3.10, NumPy and SciPy.

```bash
git clone <your-repo-url>
cd <repo>
pip install -e ".[dev]"
```

## Quick start

Times are in **days**. Concentrations should be on a log scale (for example `np.log(no3)`).

```python
import numpy as np
import fgta_stage1 as fg

t = ...         # sample times in days, shape (N,)
y = ...         # log concentration, shape (N,)

# Case A: linear trend (signal in units per year)
ramp = (t - t.mean()) / 365.25

bayes = fg.fit_case_a_bayesian(t, y, ramp)
print(bayes.theta_median, bayes.cri_95, bayes.p_tail)

freq = fg.fit_case_a_frequentist(t, y, ramp, n_boot=1000)
print(freq.theta_hat, freq.p_value_boot, freq.ci_95_boot)

# Case B: step change at an unknown date
step_b = fg.fit_case_b_gprior_bayesian(t, y)
print(step_b["p_m1"], step_b["t0_map"], step_b["theta_cond_m1"]["median"])

step_f = fg.fit_case_b_frequentist(t, y, n_boot=1000)
print(step_f["p_value_boot"], step_f["t0_hat"], step_f["ci_95_simultaneous_t0_hat"])
```

### Flow adjustment

Pass discharge at the sample times (optionally with nonlinear $C$–$Q$ terms, seasonal interactions, and causal antecedent filters from a continuous gauge record):

```python
cov = fg.flow_covariates(
    q_at_sample_times,
    times=t,
    seasonal_interaction=True,
    nonlinear_degree=2,
    antecedent_taus=(7.0, 30.0, 90.0),
    continuous_times=t_daily,
    continuous_discharge=q_daily,
)
res = fg.fit_case_a_frequentist(t, y, ramp, covariates=cov, n_boot=1000)
```

With a flow covariate, θ is a **flow-adjusted** trend or step. If discharge itself trends, that part of the concentration change is attributed to flow. Report adjusted and unadjusted results together. The package warns if the covariate absorbs almost all of the signal being tested.

## Main functions

| Function | Purpose |
| :--- | :--- |
| `fit_case_a_bayesian(t, y, signal)` | Bayesian estimate of a fixed signal (ramp, known-date step) via 2-stage AMIS `rotated_is` (or reference `simpson_gl`) |
| `fit_case_a_gprior_bayesian(t, y, signal)` | Fixed-signal Bayes factor with unit-invariant physically anchored prior (optional Cauchy-JZS) |
| `fit_case_a_frequentist(t, y, signal, n_boot)` | Profile LR test and REML-calibrated LR-inverted bootstrap CI for a fixed signal |
| `fit_case_b_gprior_bayesian(t, y)` | Unknown-date step: Bayes factor (physically anchored prior), step probability, date posterior, amplitude |
| `fit_case_b_frequentist(t, y, n_boot)` | Unknown-date step: burst-safe sup-LR test with bootstrap p-value, conditional CI, and simultaneous post-selection CI |
| `flow_covariates(q, times, ...)` | Standardized log-discharge covariate columns (linear, nonlinear, seasonal, causal antecedent EWMA, rising limb) |

Common options: `harmonics` (seasonal terms, default 2), `seasonality` (`"none"`, `"stationary"`, `"modulated"`), `tau0` (short-scale crossover, default geometry-aware $\min(1.0\text{ d}, 0.25\,\Delta_{q05})$ per Amendment A18), `delta_ref` (nugget reference lag, default 30 days), `integrator` (`"rotated_is"` default, `"simpson_gl"` reference), and `covariates`.

**Reading the results.** The Bayesian outputs (`p_tail`, credible intervals, Bayes factors) are not p-values. The frequentist outputs (`p_value_boot`, confidence intervals) are not posterior probabilities. For unknown-date steps, `ci_95_cond_t0_hat` is conditional on the selected date $\hat{t}_0$, while `ci_95_simultaneous_t0_hat` inverts the null `sup-LR` critical value (guaranteeing exact coherence $0 \in \text{CI} \iff p_{\text{boot}} > 0.05$).

## Performance

With the v5.4 `LagCache` variogram precomputation, compact Householder WY projection ($O(p_0 N^2)$), and 2-stage bijective 3D Rosenblatt Sobol importance integrator (`rotated_is`), Mode A runs in **~0.6–1.0 seconds** at $N = 120$ and **~2–4 minutes** at $N = 1{,}403$ on 2 CPU cores (down from ~75 minutes under dense `simpson_gl`, ~20–30× faster), audited by Pareto-$\hat{k} \le 0.5$, $\text{ESS} \ge 200$, and 4-replicate jackknife tolerances with automatic fallback to `simpson_gl`. For large Monte Carlo sweeps and SBC, see the FP64 Google Colab GPU notebooks in `notebooks/stage1_pilot_and_sbc_colab.ipynb` and `notebooks/stage1_full_benchmark_colab.ipynb`.

## Tests

```bash
pytest -m "not slow"   # 27 Stage 0, generator, competitor, and flow tests (~4 minutes; includes reference simpson_gl cross-checks)
pytest -m slow         # N = 1,403 7-hourly burst convergence check (~3.8 minutes on 2 CPU cores)
```

## Repository layout

```text
src/fgta_stage1/
  variograms.py       covariance model (decoupled-roughness intrinsic variogram, LagCache, physical scale, default_tau0)
  reml.py             compact Householder WY contrast projections, Cholesky solves, optimizers
  quadrature.py       3D Rosenblatt nested Sobol Student-t integrator, PSIS-khat, composite Simpson
  matched_filter.py   Case A / Case A-g / Case B inference (Bayesian and frequentist)
  covariates.py       linear, nonlinear, seasonal, and causal antecedent flow covariates
  diagnostics.py      Layer 1 geometry-normalized Mexican-hat contrast diagnostic (§3.2)
benchmarks/
  generators.py       neutral Stage 1 calibration DGPs (10x-FFT, exact fGn/fBm/OU, FGTA) & 4 masks
  competitors.py      Oracle GLS, A2 REML regime-selection, MK/Hamed-Rao, DFA2, fGn-GLS, SN-Wilcoxon
  run_stage1_mc.py    resumable Stage 1 pilot and 96-cell Monte Carlo harness + §3.4 gate checker
notebooks/
  stage1_pilot_and_sbc_colab.ipynb   FP64 Colab GPU pilot, SBC (Gate 2a), and auto-tau0 check
  stage1_full_benchmark_colab.ipynb  FP64 Colab GPU full 96-cell Stage 1 benchmark (Mode A, Mode B conditional boot, competitors, Gate 1/2b)
tests/
  test_stage0_proofs.py     Stage 0 numerical verification (v5.4)
  test_flow_covariate.py    flow-adjustment & modulated seasonality tests
  test_generators.py        neutral DGP and mask verification
  test_competitors.py       competitor domain and MC runner smoke tests
docs/
  fgta_end_to_end_plan_v5.md   full research and implementation plan (v5.3, Amendments A1–A17)
```

## Documentation

The full methodology, benchmark design, exit gates, and later stages (cross-site "interferometer", censoring, monitoring design) are in [`docs/fgta_end_to_end_plan_v5.md`](docs/fgta_end_to_end_plan_v5.md).

## Changelog

- **0.1.0-alpha.3 (plan v5.3, Amendments A9–A17)**
  - Replaced hardcoded $g = m_0$ with the physically anchored scale-invariant step prior $g_{\text{eff}}(t_0, \boldsymbol{\psi}) = c_\theta^2 s_{\text{ref}}^2(\boldsymbol{\psi}) D_{t_0}(\boldsymbol{\psi})$ + optional zero-Cholesky Cauchy-JZS mixture and unit-invariant Case A-$g$ (A9).
  - Raised $\alpha_{\min}$ to $0.75$ (corner $\beta = 1.70$) and defaulted the nugget prior to $\operatorname{Beta}(0.5, 1.5)$ (A10, A14).
  - Upgraded Case A Mode B CI to REML-calibrated profile-LR inversion (A11).
  - Replaced invalid percentile Case B post-selection CI with `ci_95_cond_t0_hat` + `ci_95_simultaneous_t0_hat` and added burst-safe time-separated peak selection (A12).
  - Added exact $O(p_0 N^2)$ compact Householder WY projection and 2-stage AMIS Sobol `rotated_is` integrator with PSIS-$\hat{k}$ / ESS diagnostics and `simpson_gl` fallback (A13).
  - Added nonlinear & causal antecedent flow covariates, modulated seasonality, and $\Delta_{\text{ref}} < 0.5\Delta_{\min}$ warning (A16).
  - Added neutral Stage 1 DGP generators (`benchmarks/generators.py`) and FP64 Google Colab GPU pilot/SBC notebook (`notebooks/stage1_pilot_and_sbc_colab.ipynb`) (A15, A17).
- **0.1.0-alpha.2 (plan v5.2)**
  - Added flow adjustment (A6).
  - Added the Stage 2 coherence go/no-go test and the flow-reference model (A7–A8) to the plan.
  - Fixed the SciPy `dpocon` call.
  - Made the step-date prior exactly uniform in time.
  - Vectorized the unknown-date Bayesian routine (same results, faster).
  - Made quadrature convergence checks follow the plan.
  - Fixed α_f quadrature nodes that could fall outside the valid parameter range.
- **0.1.0-alpha.1 (plan v5.1)**
  - Initial Stage 0 / Stage 1 implementation.
