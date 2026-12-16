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
print(step_f["p_value_boot"], step_f["t0_hat"], step_f["ci_95_post_selection"])
```

### Flow adjustment

Pass discharge at the sample times, for example interpolated from a continuous gauge record:

```python
cov = fg.flow_covariates(q_at_sample_times, times=t, seasonal_interaction=True)
res = fg.fit_case_a_frequentist(t, y, ramp, covariates=cov, n_boot=1000)
```

With a flow covariate, θ is a **flow-adjusted** trend or step. If discharge itself trends, that part of the concentration change is attributed to flow. Report adjusted and unadjusted results together. The package warns if the covariate absorbs almost all of the signal being tested.

## Main functions

| Function | Purpose |
| :--- | :--- |
| `fit_case_a_bayesian(t, y, signal)` | Bayesian estimate of a fixed signal (ramp, known-date step) |
| `fit_case_a_frequentist(t, y, signal, n_boot)` | Profile LR test and bootstrap CI for a fixed signal |
| `fit_case_b_gprior_bayesian(t, y)` | Unknown-date step: Bayes factor, step probability, date posterior, amplitude |
| `fit_case_b_frequentist(t, y, n_boot)` | Unknown-date step: sup-LR test with bootstrap p-value and post-selection CI |
| `flow_covariates(q, times, ...)` | Standardized log-discharge covariate columns |

Common options: `harmonics` (seasonal terms, default 2), `tau0` (short-scale crossover, default 1 day), `delta_ref` (nugget reference lag, default 30 days), and `covariates`.

**Reading the results.** The Bayesian outputs (`p_tail`, credible intervals, Bayes factors) are not p-values. The frequentist outputs (`p_value_boot`, confidence intervals) are not posterior probabilities. For unknown-date steps, the frequentist interval at the selected date is conditional on that date; `ci_95_post_selection` accounts for the date search.

## Performance

The Bayesian routines evaluate tens of thousands of covariance factorizations. Expect seconds to minutes for N ≈ 100, and an hour or more for N ≈ 1,400 (for example, records with high-frequency bursts). The frequentist routines without bootstrap are fast. Each bootstrap draw repeats the full fit.

## Tests

```bash
pytest -m "not slow"   # fast suite, about 1.5 minutes
pytest -m slow         # N ≈ 1,400 burst-mask quadrature check, about 75 minutes
```

## Water-quality module (`fgta_wq`)

[`fgta_wq`](src/fgta_wq/__init__.py) is the validated successor of the v5 Colab notebooks for monthly grab samples with
optional daily discharge (`numpy` + `scipy` only):

- `estimate_beta`: alias-exact continuous-time REML β (posterior median + profile 95% CI, optional QA-replicate nugget anchor)
- `signal_test`: trend / step / interaction test calibrated by parametric bootstrap (re-estimates β and nugget on every replicate)
- `decompose`: level + seasonal + same-day flow + antecedent-storage "sponge" + trend + kriged 1/f residual + nugget, with a daily reconstruction
- `flow_features`: same-day log Q and causal storage filters (default 90 d and 3 yr) with burn-in checks

Start with [`docs/fgta_wq_guide.md`](docs/fgta_wq_guide.md). [`docs/fgta_wq_decomposition.md`](docs/fgta_wq_decomposition.md) explains each decomposition component and how to test for human-caused change. [`docs/repository_assessment.md`](docs/repository_assessment.md) lists what to keep, develop or retire across the repository. The guide covers usage, simulation benchmarks, the USGS trial, and a
pursue / do-not-pursue list. Evidence scripts are in `studies/fgta_wq/validation/`; the USGS runner is `studies/fgta_wq/usgs/run_usgs_fgta_wq.py`.

## Scaling module (`fgta_scaling`)

The repository also provides [`fgta_scaling`](src/fgta_scaling/__init__.py) as a standalone sibling package (`numpy` + `scipy` only, zero runtime dependency on `fgta_stage1`) for estimating single-slope ($\beta$) and bilinear (convex or concave) spectral scaling directly from irregularly sampled records with no grid interpolation:

```python
import fgta_stage1 as fg
from fgta_scaling import estimate_scaling

cov = fg.flow_covariates(q_at_sample_times, times=t, harmonics=2)
assessment = estimate_scaling(t, y, covariates=cov, robust=True)
print(assessment.summary())
```

`estimate_scaling` pairs the primary calibrated `REML–Bochner GP` estimator (`estimate_reml_bochner_gp`, with optional Student-t `robust=True` / `robust_t_df=4.0` for flood spikes) with the fast `Regularized SF` inversion cross-check (`estimate_regularized_sf`) and returns unified triage diagnostics (`ScalingAssessment`).

- **Plain-English Scientist's Guide:** [`docs/fgta_scaling_guide.md`](docs/fgta_scaling_guide.md) (for non-statistician hydrologists & water-quality scientists)
- **Quick-Start & API Overview:** [`docs/fgta_scaling.md`](docs/fgta_scaling.md)
- **Technical & Mathematical Reference:** [`docs/fgta_scaling_technical.md`](docs/fgta_scaling_technical.md)

## Repository layout

```text
src/fgta_stage1/
  variograms.py       covariance model (decoupled-roughness intrinsic variogram)
  reml.py             contrast projections, Cholesky solves, likelihoods, optimizers
  matched_filter.py   Case A / Case B inference (Bayesian and frequentist)
  covariates.py       flow covariates
src/fgta_scaling/
  workflow.py         high-level estimate_scaling workflow and ScalingAssessment triage
  reml_bochner_gp.py  REML-Bochner GP estimator (Gaussian and Student-t IRLS)
  regularized_sf.py   fast regularized 2nd-order structure-function inversion
  psd_models.py       continuous single/bilinear PSDs & Bochner quadrature grids
  types.py            BilinearScalingResult, design/contrast projections, Kozlowski checks
  mad_haar.py         benchmark comparison estimator (MAD-Haar)
  multitaper_nufft.py benchmark comparison estimator (M2NuFFT)
  synthetic.py        continuous-time PSD simulator & irregular monthly masks
scripts/
  benchmark_scaling.py  326-series synthetic benchmark runner
  validate_usgs.py      real-world USGS water-quality & streamflow validation
tests/
  test_stage0_proofs.py     Stage 0 numerical verification
  test_flow_covariate.py    flow-adjustment tests
  test_fgta_scaling.py      quadrature, gradient, conditioning, and workflow tests
docs/
  fgta_end_to_end_plan_v5.md   full research and implementation plan (v5.2)
  fgta_scaling.md              standalone scaling module quick-start & API hub
  fgta_scaling_guide.md        plain-English guide for non-statistician scientists
  fgta_scaling_technical.md    mathematical specification, proofs, & benchmark reference
```

## Documentation

The full methodology, benchmark design, exit gates, and later stages (cross-site "interferometer", censoring, monitoring design) are in [`docs/fgta_end_to_end_plan_v5.md`](docs/fgta_end_to_end_plan_v5.md). For the standalone scaling module, start with [`docs/fgta_scaling_guide.md`](docs/fgta_scaling_guide.md) (plain-English guide for scientists), [`docs/fgta_scaling.md`](docs/fgta_scaling.md) (API summary), or [`docs/fgta_scaling_technical.md`](docs/fgta_scaling_technical.md) (equations and algorithmic details).

## Changelog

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
