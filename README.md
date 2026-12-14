# FGTA Stage 1: Trend and Step Detection for Irregular, Persistent Water-Quality Records

`fgta_stage1` is the Stage 1 core of **Fractal Gauge Trend Attribution (FGTA)**. It provides trend and step-change inference for irregularly sampled environmental time series with persistent 1/f^β ("fractal") noise, such as river and groundwater chemistry.

Standard tools like Mann–Kendall assume weak or short-range correlation and report too many "significant" trends on persistent data. FGTA instead fits a long-memory covariance model directly on the irregular sample times and carries the uncertainty in the memory parameters into every trend estimate. It is designed to give calibrated Bayesian and frequentist answers. Whether it does is what the Stage 1 benchmark will test.

> **Status: research prototype (alpha).** The Stage 0 numerical checks and the Stage 1 core are implemented. The calibration benchmark has **not** been run, so no result from this package should yet be treated as calibrated. In particular, the Case B post-selection interval is provisional (plan A11). The next step is the calibration pilot and the β studies in [`notebooks/`](notebooks/README.md). See the [plan](docs/fgta_end_to_end_plan_v5.md) (v5.3, with audit Appendix C) for the roadmap and exit gates.

## What it does

- **Linear trends and known-date steps** (Case A), plus **unknown-date steps** (Case B) with date localization.
- **Irregular sampling** with no interpolation or gap filling, including cadence changes and high-frequency bursts.
- **One covariance model across β from 0.02 to 2.9**, stationary and non-stationary alike, with a separate short-scale roughness parameter and a measurement-noise (nugget) term.
- **Two inference modes:**
  - *Bayesian:* posterior median, 95% credible interval, tail probability, and Bayes factors with step-date probabilities.
  - *Frequentist:* profile likelihood-ratio tests with parametric-bootstrap p-values and confidence intervals.
- **Optional flow adjustment:** log-discharge (optionally season-dependent) can be included as a covariate.
- **Scaling exponent β:** `fit_scaling` returns the maximum-likelihood β with a profile-likelihood interval. An experimental broken-power-law model (`fit_broken_scaling`) checks whether β changes at a characteristic time scale.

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
print(step_f["p_value_boot"], step_f["t0_hat"], step_f["ci_95_post_selection"])  # interval: provisional (A11)

# Scaling exponent beta, with an asymptotic 95% profile-likelihood interval
sc = fg.fit_scaling(t, y)
print(sc["beta_hat"], sc["beta_ci_95"], sc["ci_hits_bound"])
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

**Reading the results.** The Bayesian outputs (`p_tail`, credible intervals, Bayes factors) are not p-values. The frequentist outputs (`p_value_boot`, confidence intervals) are not posterior probabilities. For unknown-date steps, the estimate at the selected date is inflated by the date search (winner's curse). `ci_95_post_selection` (percentile) and `ci_95_post_selection_basic` both bootstrap the full search, but neither has validated coverage yet.

**β is an effective exponent.** FGTA fits one β over the time scales the data inform. Most of the information comes from short time scales, especially with high-frequency bursts, while trend uncertainty depends on long time scales. If the true spectrum changes slope at some frequency, the single-β intervals can be too wide (spectrum flattening at low frequency) or too narrow (steepening). See plan A13 and notebook 02.

## Performance

**Use one BLAS thread for typical record sizes.** At N ≈ 150, multithreaded BLAS made each likelihood evaluation about 10× slower (11.6 ms vs 1.1 ms). Set this before importing NumPy, and parallelize over series or replicates instead:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The Bayesian routines evaluate tens of thousands of covariance factorizations. Expect seconds to minutes for N ≈ 100, and an hour or more for N ≈ 1,400 (for example, records with high-frequency bursts). The frequentist routines without bootstrap are fast. Each bootstrap draw repeats the full fit.

## Tests

```bash
pytest -m "not slow"   # fast suite, about 1.5 minutes
pytest -m slow         # N ≈ 1,400 burst-mask quadrature check, about 75 minutes
```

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

For beta itself use `estimate_beta` (also run inside `estimate_scaling`). It returns a likelihood-ratio interval and a `status` (`resolved` / `weak` / `unresolved`); most 10–15 yr monthly records with unknown measurement noise are `unresolved` for beta ≤ 1. For a trend decision that keeps false trends at or below 5% whatever beta (up to 2) and the white-noise share, use `uniform_trend_test(t, y, robust=True)`: an approximately least-favourable test with a slope interval, a tipping-point beta and misfit warnings; `robust=True` replaces outlying points and is calibrated for it, which on dip-prone nitrate records recovers most of the power the dips remove. For more power at the price of validity in some worlds use `trend_test` (GLS trend with the p-value as a function of beta; decide on `p_decision` with `n_boot=499`; beta is capped at 2 by default). Every result also reports the smallest trend the record could have detected (`mdt_known_beta`, `mdt_beta_hi`, `mdt_test`), so a non-significant result says whether the record could have answered the question at all. Classical Seasonal Kendall / OLS p-values flag false trends in about half of persistent (beta ≥ 1) records; `kendall_false_trend_rate(t, y)` estimates how often Mann-Kendall and Seasonal Kendall would do so on your own record. See [`docs/fgta_trend_inference.md`](docs/fgta_trend_inference.md). What co-measured constituents (chloride, conductance, silica, discharge) can add to gradual-trend detection is tested in [`docs/fgta_trend_levers.md`](docs/fgta_trend_levers.md). See [`docs/fgta_scaling_beta.md`](docs/fgta_scaling_beta.md) and the audit [`docs/fgta_scaling_audit.md`](docs/fgta_scaling_audit.md).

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
  scaling.py          beta MLE + profile interval; experimental broken power law (OU mixture)
src/fgta_scaling/
  workflow.py         high-level estimate_scaling workflow and ScalingAssessment triage
  reml_bochner_gp.py  REML-Bochner GP estimator (Gaussian and Student-t IRLS)
  regularized_sf.py   fast regularized 2nd-order structure-function inversion
  psd_models.py       continuous single/bilinear PSDs & Bochner quadrature grids
  types.py            BilinearScalingResult, design/contrast projections, Kozlowski checks
  mad_haar.py         benchmark comparison estimator (MAD-Haar)
  multitaper_nufft.py benchmark comparison estimator (M2NuFFT)
  synthetic.py        continuous-time PSD simulator & irregular monthly masks
benchmarks/
  generators.py       neutral DGPs (spectral synthesis, exact fGn/fBm, OU superposition) and masks
  beta_estimators.py  Lomb-Scargle and Haar-fluctuation slope estimators (comparators)
  competitors.py      Mann-Kendall, Seasonal Kendall, OU/CAR(1)-GLS
  experiments.py      resumable Monte Carlo runners used by the notebooks
scripts/
  benchmark_scaling.py  synthetic benchmark runner for fgta_scaling
  validate_usgs.py      real-world USGS water-quality & streamflow validation
notebooks/            Colab notebooks 00-05 (see notebooks/README.md)
tests/
  test_stage0_proofs.py     Stage 0 numerical verification
  test_flow_covariate.py    flow-adjustment tests
  test_scaling_and_generators.py  generators, beta estimation, broken model, bootstrap draws
  test_fgta_scaling.py      quadrature, gradient, conditioning, and workflow tests
docs/
  fgta_end_to_end_plan_v5.md   full research and implementation plan (v5.3)
  fgta_scaling.md              standalone scaling module quick-start & API hub
  fgta_scaling_guide.md        plain-English guide for non-statistician scientists
  fgta_scaling_technical.md    mathematical specification and benchmark reference
  fgta_scaling_audit.md        audit of fgta_scaling (2026-12-13)
```

## Documentation

The full methodology, benchmark design, exit gates, and later stages (cross-site "interferometer", censoring, monitoring design) are in [`docs/fgta_end_to_end_plan_v5.md`](docs/fgta_end_to_end_plan_v5.md). For the standalone scaling module, start with [`docs/fgta_scaling_guide.md`](docs/fgta_scaling_guide.md) (plain-English guide for scientists), [`docs/fgta_scaling.md`](docs/fgta_scaling.md) (API summary), or [`docs/fgta_scaling_technical.md`](docs/fgta_scaling_technical.md) (equations and algorithmic details).

## Changelog

- **0.1.0-alpha.3 (plan v5.3, audit 2026-12-05)**
  - Added `fit_scaling` (β MLE with profile-likelihood interval) and the experimental `fit_broken_scaling`.
  - Added `benchmarks/` (neutral generators, β estimators, competitors, resumable experiments) and Colab notebooks 00–04.
  - Frequentist routines now return bootstrap draws. Case B also returns a basic post-selection interval; both Case B intervals are marked provisional.
  - README no longer claims calibration. Added the single-thread BLAS performance note.
  - Plan amendments A9–A15: Schlather (2014) prior art, evidence policy, Case B interval, β recovery, scaling breaks, practitioner competitors, compute plan.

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
