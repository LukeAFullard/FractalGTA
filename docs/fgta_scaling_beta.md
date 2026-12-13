# Estimating beta with honest uncertainty: `fgta_scaling.estimate_beta`

This is the recommended way to estimate the single-slope spectral exponent beta of an irregularly
sampled series in FractalGTA. It replaces the point estimate `beta_single` of
`estimate_reml_bochner_gp`, which the audit (`docs/fgta_scaling_audit.md`) found to be
prior-driven and reported without uncertainty.

## What it does

The model is

    y(t) = X b + x(t) + e(t)

- **X** is the nuisance design: intercept, linear trend, annual harmonics, and optional
  covariates such as flow. It is removed exactly by REML contrasts.
- **x(t)** is a Gaussian process whose power spectrum is proportional to f^-beta.
  - Its covariance at the actual sample times comes from the Bochner integral, the same
    verified engine as `reml_bochner_gp`.
  - Power above the resolved band, up to `f_cut_day` = 0.5 per day, is folded into white
    "aliasing" variance.
- **e(t)** is white noise (the nugget): measurement error plus any other uncorrelated
  variability.

The method:
1. **Exact likelihood on a grid.** For every beta on a grid (0, 0.05, ..., 2.9) it does one
   eigendecomposition of the contrast covariance. That gives the likelihood exactly for every
   nugget share on a fine grid. There is no iterative optimizer, so there are no local optima
   or convergence failures.
2. **Frequentist output.**
   - The profile log-likelihood of beta, with the nugget and the scale profiled out.
   - Its maximizer `beta_mle`.
   - The likelihood-ratio intervals `beta_ci95` and `beta_ci68`. `ci95_open` marks an end that
     reaches the grid bound.
3. **Bayesian output.** The marginal posterior of beta with a flat prior on beta, a flat prior
   on the nugget share and the Jeffreys prior on the scale: `beta_median`, `beta_mean`,
   `beta_cri95`, `beta_cri68`.
4. **One-sided bounds** `beta_lower95` and `beta_upper95`. These are the ends of the 90% LR
   interval, so "beta > beta_lower95" and "beta < beta_upper95" each hold with 95% confidence.
   `None` means the data give no bound on that side. `bounds_statement()` turns them into a
   sentence, which `summary()` and `estimate_scaling`'s notes include.
   - A record whose two-sided interval is wide can still firmly exclude white noise
     (beta = 0). That is often the scientific point, as in the literature's "stream chemistry
     is fractal, not white" findings.
5. **`status`.** It says whether the record determines beta:

   | status | 95% LR interval |
   |---|---|
   | `"resolved"` | narrower than 0.8 and closed on both sides |
   | `"weak"` | narrower than 1.6 |
   | `"unresolved"` | anything wider |

   For an `"unresolved"` record, report the interval, not a number.

## Usage

```python
from fgta_scaling import estimate_beta

r = estimate_beta(t_days, log_conc)               # free nugget (default)
print(r.summary())
r.beta_mle, r.beta_ci95, r.status                 # frequentist
r.beta_median, r.beta_cri95                       # Bayesian
r.beta_grid, r.profile_loglik, r.posterior        # full curves (for plotting or for Stage 1)

r_known = estimate_beta(t_days, log_conc, nugget_sd=0.08)   # known white-noise SD (log units): lab error
                                                          # PLUS sub-daily natural variability; see below
r_rob = estimate_beta(t_days, log_conc, robust=True)        # reject outliers, then refit
```

`estimate_scaling` now runs `estimate_beta` by default (`beta_interval=True`):
- its `beta_single` is `estimate_beta`'s MLE;
- the full result is in `assessment.beta`;
- `confidence` is capped by `beta.status`.

## Why most monthly records give wide intervals

From one record with an unknown nugget, monthly sampling cannot tell a weakly persistent
process (beta < 1) from a more persistent one plus white noise. The likelihood is nearly flat
along that ridge. This is a property of the data, not of the estimator. Any method that
reports a sharp beta on such a record gets the sharpness from an assumption, such as a prior or
a fixed crossover scale (the tau0 issue, plan A16).

Only two things narrow the interval for a single site:
1. **Genuinely known white-noise variance** (`nugget_sd`). Here "white" means everything the
   power law does not describe up to `f_cut_day` (default 0.5 per day). That includes lab error
   *and* natural variability faster than about a day: diel cycles, storm flashes, the
   difference between a 10:00 and a 15:00 grab. Lab replicates of one bottle measure only the
   first part. The validation shows that leaving out the second part makes the intervals too
   narrow and biases beta low (coverage 70–85% at beta 0.8–1.0). The option is only trustworthy
   when that variance has been measured independently: from a high-frequency sensor record at
   the same site, or from repeated grabs spread across days. Alternatively, set `f_cut_day` to
   the true bandwidth of the power law, if that is known.
2. **A longer or denser record.**

Pooling sites to borrow precision is deliberately not offered. It would replace missing data
with an assumption that the sites share beta.

## What this means for trend analysis

Trend testing does not need a sharp beta. See [`fgta_trend_inference.md`](fgta_trend_inference.md):
- `trend_test` accounts for persistence.
- `realized_change` gives a calibrated estimate of how much the level actually changed, and is
  insensitive to beta.

## Alternatives considered

- **Periodogram, Lomb-Scargle and multitaper slope fits.** They have aliasing and leakage biases
  on irregular grab samples, and their uncertainty is not calibrated.
- **Haar or structure-function fits.** Their bins are correlated, and detrending biases the
  long lags.
- **DFA and Whittle likelihoods.** They need regular sampling.
- **CARMA / OU-mixture state-space likelihoods.** Like this method, they give an exact Gaussian
  likelihood at the sample times. They face the same identifiability limit and add tuning (the
  model order).

The exact Gaussian likelihood at the sample times is therefore the right engine. What needed
fixing was the inference built on it, and saying plainly when the data do not determine beta.

## Validation

See the tables below (generated by `benchmarks/exploratory/scaling_audit/validate_estimate_beta.py`
with summaries by `analyze_estimate_beta.py`).

### Design

- 300 replicates per cell, 70 cells.
- The raw output is `estimate_beta_validation_300rep.csv.gz`; all tables are in
  `estimate_beta_validation_300rep.md` (both in `benchmarks/exploratory/scaling_audit/`).
- Monte Carlo SE of a 95% coverage estimate: about 1.3 percentage points.

**Data-generating processes (neutral, not the estimator's own model).**
- Spectral synthesis on a 1-hour grid, so it has power up to 12 per day, well above the
  model's cut-off.
- OU superposition for beta < 1.8, and fGn/fBm above that.

**Sampling masks.**

| mask | sampling | N |
|---|---|---|
| `m12` | 12 yr jittered monthly with gaps | about 134 |
| `m4` | 4 yr jittered monthly | about 44 |
| `m30` | 30 yr jittered monthly | about 338 |
| `reg12` | 12 yr regular monthly | 150 |
| `q20` | 20 yr quarterly | 80 |
| `w4` | 4 yr weekly | 208 |

**Data in every cell.**
- An annual cycle of amplitude 0.8.
- White noise of SD 0.3 (in signal SD units of about 1).
- Other variants: no noise, noise SD 1, 3% outliers of 4 SD, t5 noise, and an annual amplitude
  that wanders between years.

### Free nugget (the default): calibrated, and honest about what it cannot see

**Coverage.**
- **95% LR coverage is 95.3–100% in all 44 free-nugget cells.** The 95% credible interval
  covers 93.7–100%. Every DGP, mask, noise level and misspecification tested is included.
- The 68% intervals are conservative (65–92%), as expected for a likelihood ridge that is
  nearly flat.
- Nothing undercovers. The cost is width.

Typical 95% LR interval widths (out of a maximum of 2.9) and the share of records `resolved`:

| record | beta 0.5 | beta 1.0 | beta 1.6 |
|---|---|---|---|
| 4 yr monthly (N about 44) | 2.90 (0%) | 2.90 (0%) | 1.81 (0%) |
| 20 yr quarterly (N 80) | 2.90 (0%) | 2.90 (0%) | 1.56 (0%) |
| 12 yr monthly (N about 134) | 2.90 (0%) | 2.15 (0%) | 1.22 (14%) |
| 12 yr regular monthly (N 150) | 2.90 (0%) | 2.09 (2%) | 1.20 (16%) |
| 4 yr weekly (N 208) | 2.90 (0%) | 1.57 (3%) | 1.07 (19%) |
| 30 yr monthly (N about 338) | 2.90 (0%) | 1.12 (23%) | 0.80 (51%) |

What this means in practice:
- **For beta at or below about 0.8, no monthly, quarterly or weekly design here determines beta
  when the nugget is unknown.** The interval spans essentially the whole grid in 97–100% of
  records. This is the identifiability limit described above, and the module reports it as
  `unresolved`.
- Beta above about 1.3 is bounded on 12 yr monthly records. Precise values need about 30 years.

**Point estimates.**
- On unresolved records the MLE is biased upward: +0.2 to +0.6 at beta ≤ 1.0, with SD about
  0.6–1.0.
- The posterior median is less biased at beta 0.5–0.8 (+0.07 to +0.10).
- Neither is meaningful when the status is `unresolved`. Report the interval instead.

**Coverage given `resolved`.**
- It is 97–100% wherever there are enough resolved records to judge.
- The exception is beta at or above 2.0 on 12 yr records. Only 10 of 300 records were resolved
  at beta = 2.0, and 6 of those 10 covered. At beta = 2.5 one record was resolved and it missed.
- So a rare `resolved` verdict on a very steep, short record should be treated with caution.

**Robustness.**

| case | 95% coverage | width | note |
|---|---|---|---|
| 3% outliers, Gaussian fit, 12 yr | 99% | 2.46 | clean: 2.15 |
| 3% outliers, `robust=True`, 12 yr | 98% | 2.24 | |
| 3% outliers, Gaussian fit, 30 yr | 96% | 1.52 | clean: 1.12 |
| 3% outliers, `robust=True`, 30 yr | 97% | 1.15 | |
| clean data, `robust=True` | 98% | 2.20 | rejection is close to inert |
| t5 measurement noise | 98% | 2.18 | |
| wandering seasonal amplitude, beta 0.5 / 1.0 / 1.6 | 100% / 98% / 99% | | |

Outliers do not break coverage. They inflate the nugget and so widen the interval, and rejection
recovers most of the clean width.

### Known nugget (`nugget_sd`): works only if the white variance really is known

**Matched case.** When the simulated process has no power above the model's cut-off (simulated
on a 1-day grid, `dt1`), or when `f_cut_day` is set to the simulation's true bandwidth (`fc12`):
- 95% coverage is 91.7–98.3% across all 14 such cells.
- The intervals are far narrower than with a free nugget, for example:

  | case | width | coverage |
  |---|---|---|
  | beta 0.5, 12 yr | 0.84 | 98% |
  | beta 1.0, 12 yr | 0.50 | 95% |
  | beta 1.0, 30 yr | 0.28 | 97% |

- A wrong SD is tolerated at 12 yr. With SD 0.2 and 0.45 given against a true 0.3:

  | beta | coverage with 0.2 | coverage with 0.45 |
  |---|---|---|
  | 0.5 | 98% | 96% |
  | 1.0 | 95% | 92% |

  Misspecification on 30 yr records, where the intervals are about half as wide, was not tested.

**Mismatched case.** The process has real power between 0.5 and 12 per day (the 1-hour
simulation), and `nugget_sd` counts only the measurement error. That power aliases into the
samples as extra white noise that the model does not allow for:

| beta | record | 95% coverage | MLE bias |
|---|---|---|---|
| 0.8 | 12 yr | 83% | −0.27 |
| 1.0 | 12 yr | 85% | −0.15 |
| 1.0 | 30 yr | **70%** | −0.11 (width 0.29) |

The longer the record, the more confidently wrong the result.

At beta ≤ 0.5 coverage holds (99–100% at 12 yr, 90% at 30 yr), but beta is still biased low by
about 0.27. At beta ≥ 1.6 there is little sub-daily power and the mismatch does not matter.

**Conclusion.**
- `nugget_sd` is the only route to a sharp beta ≤ 1 from a monthly record.
- It is honest only if the variance not represented by the power law up to `f_cut_day` is known
  from independent data, such as a high-frequency sensor or repeated grabs on different days.
- A lab-replicate SD alone is not enough for beta ≤ 1.
- Without such data, use the default free nugget and report the wide interval.

### One-sided bounds

From `validate_bounds.py`, with 200 replicates per cell, the same simulator and a free nugget:

| cell | beta | P(beta >= lower95) | P(beta <= upper95) | white noise excluded (lower95 > 0) | upper bound exists |
|---|---|---|---|---|---|
| 12 yr monthly | 0.2 | 96% | 100% | 5% | 3% |
| 12 yr monthly | 0.5 | 99% | 100% | 10% | 3% |
| 12 yr monthly (OU) | 0.5 | 99% | 100% | 8% | 4% |
| 12 yr monthly | 1.0 | 95% | 100% | 89% | 50% |
| 12 yr monthly | 1.6 | 97% | 99% | 100% | 89% |
| 12 yr monthly | 2.0 | 97% | 96% | 100% | 63% |
| 30 yr monthly | 0.5 | 99% | 100% | 9% | 4% |
| 30 yr monthly | 1.0 | 97% | 100% | 100% | 97% |
| 30 yr monthly | 1.6 | 96% | 97% | 100% | 100% |
| 4 yr weekly | 1.0 | 97% | 100% | 99% | 82% |

What this shows:
- Both bounds hold at the nominal 95% or better in every cell.
- At beta ≥ 1, "not white noise" is established in 89–100% of records, even where `status` is
  `unresolved`.
- At beta ≤ 0.5 the data almost never bound beta from either side. This is the honest result:
  such a record cannot show that it is close to white noise, and it cannot show that it is
  persistent either.

### Runtime

| record | time per fit |
|---|---|
| 12 yr monthly | 0.17–0.35 s |
| 30 yr monthly | 1 s |
| 30 yr monthly, robust | 3.5 s |
