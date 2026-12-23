# Real placebos: GAMs and a state-space model against fgta_wq — protocol

Written on 23 December 2026, before any code for these tests was written or run.

## Why

The real-placebo test (KENDALL_PLACEBO_PROTOCOL.md) compared fgta_wq with Kendall tests. A reviewer will ask about
the stronger methods in current use for water-quality trends: generalised additive models (GAMs) and state-space
models. This test runs them on the same real records and placebos, with their authors' settings, and measures:

- **size:** how often each calls an unrelated series significant;
- **power:** how often each detects a relation of known size added to the same records.

Power means little for a test that over-reports, so it is also compared at a matched false-positive rate.

## Records and placebos

- **Records:** the 2,705 New Zealand records without non-detects used in the Kendall placebo test: the same
  monthly values, log10 scale.
- **Placebos:** draws 0 and 1 of that test: the same US gauges, start months and placebo values. Each must match
  the gauge and start month recorded there. This gives 5,410 placebo tests per method. Two of the four draws are
  used because the R fits are slow; this is fixed now, before any result.

## Methods

In every method the placebo x enters as one linear term, and the test is of its coefficient: two-sided p, α = 0.05.
Each method keeps its own way of handling trend and season.

1. **G1, GAM with baytrends' settings** (Chesapeake Bay Program, R package baytrends 2.0.14, model gam2; Murphy et
   al. 2019, Environmental Modelling & Software 118:1–13). Taken from the package source:
   - `mgcv::gam(y ~ s(cyear, k = K) + s(doy, bs = "cc") + ti(cyear, doy, bs = c("tp", "cc")) + x,
     knots = list(doy = c(1, 366)), select = TRUE)`;
   - K = max(10, ceiling(2/3 × years)); select = TRUE because the records have no non-detects;
   - mgcv's default smoothing-parameter method, as in baytrends. No term for serial correlation, as in baytrends.
   - doy is the day of year of the sample. cyear = year + (doy − 1)/366, minus the midpoint of the record's range,
     as in baytrends. baytrends uses natural logs; log10 changes no p-value.
   - For records without non-detects, baytrends makes this one fit, with no imputation step.
   - p from mgcv's summary for the parametric term x.
2. **G2, GAM with AR(1) errors** (as in Simpson 2018, Frontiers in Ecology and Evolution 6:149):
   - `mgcv::gamm(y ~ s(cyear, k = K) + s(doy, bs = "cc") + x, knots = list(doy = c(1, 366)),
     correlation = nlme::corCAR1(form = ~ cyear), method = "REML")`, with the same K;
   - continuous-time AR(1), because sampling dates are irregular;
   - the interaction term is left out, because `gamm` fits it poorly;
   - p from the summary of the `gam` part for x.
3. **S1, basic structural model** (Harvey 1989, Forecasting, Structural Time Series Models and the Kalman Filter):
   - statsmodels `UnobservedComponents(y, level = "lltrend", seasonal = 12, exog = x)`: stochastic level and slope,
     stochastic monthly seasonal, irregular noise;
   - fitted by maximum likelihood with statsmodels' defaults, on the monthly grid of the window with missing
     months as gaps;
   - p from the z of the x coefficient.
4. **fgta_wq:** `signal_test` as in the Kendall placebo test, both designs (intercept + 2 harmonics, with and without
   a linear trend), B = 199.

The results at size reuse the fgta_wq results of the Kendall placebo test, for the same draws.

**Failures:** a fit that fails or does not converge is recorded. Rates are given with failures left out and with
failures counted as "not significant". Both are reported, with the number of failures.

## Power

For each record and draw, a known relation is added: y + c × s_y × z.
- z is the placebo standardised to mean 0, SD 1 over the record's samples.
- s_y is the SD of the record's log10 values after removing monthly means.
- c ∈ {0.1, 0.2, 0.4}.

Each method is run on each version. Reported:
- **raw power:** the share significant at α = 0.05;
- **size-adjusted power:** the share with p below that method's 5th percentile of p in the placebo tests (c = 0);
- both overall, for 10 and 20 years, and by placebo smoothness.

## Reported

- **For each method:** false positives at α = 0.05 with 95% intervals (sites resampled), and LAWA categories under
  the placebo.
- **Breakdowns:** 10 and 20 years, placebo smoothness terciles, indicator.
- **Power** as above.
- **Failures** and run times.

## Criteria

- **H4 (size):** each competitor is calibrated if its false-positive rate is within 2.5–7.5% with an interval that
  includes 5%.
- **H5 (power):** a competitor matches fgta_wq if it is calibrated and its size-adjusted power is no more than
  2 points below that of fgta_wq (the better of its two designs), at every c.

**Expectation, stated before any run:**
- G1 over-reports, because it has no term for serial correlation, though less than Kendall: its smooth trend takes
  up slow drift.
- G2 is near the 8% that regression with AR(1) errors gave on US records.
- S1 is near 5% or conservative but has less power than fgta_wq, because its wandering level takes up slow
  variation that a relation could explain.

All results are reported whatever the outcome. If a competitor matches fgta_wq, that is stated in the validation
document and the README. No change to fgta_wq follows from this test.

## Limits, stated in advance

- **Placebo regression, not trend tests.** The test measures how each method's error model handles persistence,
  which also decides trend-test calibration. It is not the same as each method's own trend test: baytrends'
  change between the first and last years, or a change in a structural model's level. Against time, the smoothest
  regressor, rates may differ.
- **Only records without non-detects are used.**
- **S1 is fitted by maximum likelihood.** Bayesian structural models (for example bsts) are not run; with weak
  priors they are expected to be close to the maximum-likelihood fit.
