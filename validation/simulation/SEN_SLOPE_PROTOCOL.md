# Sen slope with an interval and confidence that allow for persistence — protocol

Written before any code for it existed and before any result of it was seen. Stage 1 covers records without
non-detects; censored records are stage 2, with a protocol written after stage 1 is reported.

## Why

In New Zealand (LAWA; Snelder, Fraser and Whitehead 2022; LWP-TRENDS) and elsewhere, trend direction is assessed
with the Mann–Kendall or Seasonal Kendall test, and the rate with the Sen slope (Theil 1950; Sen 1968) or the
seasonal Sen slope (Hirsch, Slack and Smith 1982). Analysts trust the Sen slope for good reasons:

- it is the median of pairwise slopes, so a few outliers cannot move it far;
- it needs no distributional assumption to compute;
- it is familiar and comparable across agencies and years.

Persistence does not bias the Sen slope much. It breaks the uncertainty around it:

- the rank-based Sen interval and the Mann–Kendall confidence in direction assume independent samples;
- under the persistence measured in rivers (β about 0.85 at the median, here and in the LAWA records), Seasonal
  Kendall rejects 59% of trend-free records at α = 0.05 (docs/validation.md §2);
- Hamed's (2008) long-memory correction still rejects 12–30% (same section).

**The goal:** keep the Sen slope exactly as analysts compute it today, and give it an interval, a p-value and a
confidence in direction from the persistence model this package fits. The option is offered for continuity with
current practice. It is not expected to estimate the rate better (see "Expected").

## The option

### Point estimate: unchanged

- **Sen slope:** the median of (y_j − y_i) / (t_j − t_i) over all pairs with t_j ≠ t_i.
- **Seasonal Sen slope:** the same median over the pairs within each calendar month, pooled (Hirsch et al. 1982).
- **Units:** units of y per year. Both slopes are computed on y as given. With log10 concentrations (the package's
  recommendation), 100 × (10^S − 1) is the percent change per year.
- **Compatibility (S4):** for records without non-detects, the slope equals that of MannKS 0.8.0 (`trend_test`;
  `seasonal_trend_test` with `season_type='month'`), the Python implementation of the LWP-TRENDS procedures used
  in New Zealand. Uncensored data always use the exact Sen slope there.

### With or without flow

The package's three trend models (as in `site_report`) are kept:

| Model | Design of the persistence fit | Sen slope computed on |
| :--- | :--- | :--- |
| measured | intercept, 2 harmonics, trend | y |
| flow-adjusted | + flow terms (log Q, (log Q)², log Q × time) | y − X_flow b_flow |
| storage-adjusted | + flow terms + storage terms (90, 1095 days) | y − X_adj b_adj |

- In both adjusted models, b is the GLS coefficient from the fit that includes season and trend. The flow
  adjustment therefore cannot absorb the trend.
- The adjustment is a fixed linear operator: GLS at the fit's REML noise parameters, applied unchanged to the data
  and to every replicate.
- This differs from the LOESS flow adjustment of LWP-TRENDS, which is fitted without the trend; that adjustment is
  not reproduced. The measured model reproduces the MannKS slope.

### Uncertainty: from the persistence model

1. **Fit.** `FractalEngine` is fitted to y with the model's design, trend included: REML over (β, η) with the
   package's grid and priors.
2. **Replicates.** For b = 1..B (B = 499), draw (β, η, σ²) from the fit's posterior (as `decompose_bands` and
   `null="h1post"` do). The Sen slope is not studentised, so parameter uncertainty must enter through the draws.
   Then:
   - simulate the noise on the sample days, e* ~ N(0, σ²(K_β + η I));
   - set y* = X0 b̂0 + e*, the fitted non-trend mean (season and flow terms) with the trend set to 0;
   - compute S* = Sen slope of y* after the model's adjustment.
3. **Pivot.** The Sen slope is regression equivariant: adding c × time to the data adds exactly c to the slope.
   This holds for the seasonal slope too, and after the adjustment, because time is in the design. So Ŝ − s has
   the distribution of S* whatever the true slope s, given the noise model. Then:
   - **interval** (level L): [Ŝ − q_{(1+L)/2}(S*), Ŝ − q_{(1−L)/2}(S*)]; 90% by default, as LWP-TRENDS reports;
   - **two-sided p** for no trend: (1 + #{|S*| ≥ |Ŝ|}) / (B + 1);
   - **confidence that the trend is decreasing:** C_d = P(s < 0) = (1 + #{S* > Ŝ}) / (B + 2). C = max(C_d, 1 − C_d)
     is worded on the package's scales (LWP-TRENDS / LAWA / IPCC).

### Raw values with percent of median (LAWA's percent annual change)

Some reports compute the Sen slope on raw concentrations and divide by the median.

- **Point estimate:** S_raw / median(y_raw) × 100, as MannKS and LWP-TRENDS give it.
- **Noise:** fitted on log10 values. Raw values are not equivariant under that model.
- **p-value:** from replicates simulated under no trend, y*_raw = 10^(X0 b̂0 + e*).
- **Interval and confidence:** from replicates with the fitted trend, by the basic bootstrap
  [2Ŝ − q_{0.95}, 2Ŝ − q_{0.05}].
- Its false-positive rate has a criterion (S1); its coverage is reported without one, because it has no exact
  pivot.

## Expected (stated now so that the result can contradict it)

- **Calibration:** false positives near 5% and intervals near nominal, because the uncertainty comes from the same
  model as `signal_test`, which passes the placebo tests. The β = 0.5 cells are the tightest: `signal_test` itself
  had 8.0% there in the simulation of docs/validation.md §2, from a different design (one plug-in noise draw and
  re-estimation per replicate, where this option draws the noise parameters from the posterior).
- **Gaussian noise:** the Sen slope a few percent less precise than the GLS slope; intervals somewhat wider.
- **Heavy tails or outliers:** the Sen slope more precise than GLS. That is its purpose.
- **Rank-based Sen interval and Mann–Kendall confidence:** far too narrow under persistence.
- **MannKS's own autocorrelation options** (Yue–Wang variance inflation; block bootstrap with an automatic block
  length): better than the rank-based interval, but still too narrow for β near 1 or above. Short blocks cannot
  carry long memory (docs/validation.md §2: 49% false positives for a 200-day block bootstrap).

## Simulation

- **Records:** monthly grabs (day 15 ± a uniform 0–5 days) over 10 and 20 years. The daily series is:
  - a linear trend;
  - an annual cycle, 0.10 cos + 0.08 sin in log10;
  - for the flow model only, 0.25 x(d), where x is standardised log discharge from the synthetic storm-flow
    generator of `load_bands_sim.py`;
  - 1/f^β noise with SD 0.15 within the record, plus a grab-scale nugget making up 20% of the noise variance.
- **Noise families:**
  - **G** (Gaussian): β = 0.5, 1.0, 1.5;
  - **T** (heavy tails): β = 1.0, the nugget drawn from a t distribution with 3 degrees of freedom, scaled to the
    same variance;
  - **C** (contamination): β = 1.0, Gaussian, with 5% of grabs raised by 0.5 log10 (gross errors).
- **Models:** measured on records without a flow effect; flow-adjusted on records with one. Each is fitted with the
  model as specified (the storage model is covered by the real-data test).
- **Trend:** 0 (300 records per cell) and −0.01 log10 per year, about −2.3% per year (150 records per cell).
- **Cells:** G 3 β × 2 lengths × 2 models, plus T and C 2 lengths × 2 models each: 20 cells, 9,000 records.
- **Estimators on every record:** Sen and seasonal Sen; log10 values; raw values with percent of median.
- **Compared on the same records, reported without a criterion:**
  - `signal_test` (the package's GLS slope);
  - MannKS 0.8.0 as delivered: rank-based interval and Mann–Kendall p (`autocorr_method='none'`), `'yue_wang'`,
    and `'block_bootstrap'`. The block bootstrap is run on the first 100 records of each cell, for cost.
- **Seeds:** `zlib.crc32` of the cell and record labels.

## Real data: placebo test

Simulation shows calibration only when the simulator is right. The placebo test of `placebo_calibration.py`
checks real noise:

- **Placebos:** 12 independent synthetic 1/f^b series per record (b = 0.5, 1.0, 1.5; 4 each), sampled on the real
  grab dates. The true slope against a placebo is 0.
- **Test:** the Sen slope (and the seasonal Sen slope, within months) of y against the placebo, replacing time,
  with the three models. The pivot holds for any regressor that is in the design.
- **Records:**
  - **LAWA:** the records of the LAWA placebo set (603 records at gauges not used in the first New Zealand test)
    that have no non-detects. They are fresh for this option: no choice of it was made on them.
  - **USGS:** the 77 development records without non-detects. Reported; these records shaped the package.
- **Replicates:** B = 199, as in the earlier placebo tests.

## Criteria

- **S1, calibration.** False-positive rate at α = 0.05 within 2.5–7.5%:
  - in every null cell of families G and T;
  - for both estimators, both models, and the log10 and raw (percent-of-median) versions.
- **S2, coverage.** The 90% interval of the log10 slope covers the true slope in 85–95% of records, in every trend
  cell of G and T, for both estimators.
- **S3, real noise.** On the LAWA set, the placebo false-positive rate is within 2.5–7.5% for each model and
  estimator. It is reported with a 95% interval from resampling gauges.
- **S4, compatibility.** On every simulated record (measured model) and every real record, the point estimates
  equal MannKS 0.8.0's (`slope_per_second` × 86,400 against our slope per day) to a relative 1e-9.

Family C has the same thresholds. Its result is reported either way, but it does not decide adoption: gross
errors break the noise model of every method here, ours included.

## What follows

- **All of S1–S4 pass:** the option is offered.
  - A function returning the Sen slope, its interval, p and confidence in direction, for the three models.
  - A `site_report` choice of slope estimator, with the GLS slope staying the default.
  - The documentation states the efficiency comparison and the family C result.
- **S4 fails:** it is a coding error. It is fixed, and the test is rerun with the fix disclosed.
- **S1–S3 fail:** the option is not offered and the failure is reported. A coding error found in the attempt is
  fixed and the affected parts rerun, disclosed, as for check I2 of the load-band protocol. No setting is changed
  in response to the results.

## Stage 2 (not part of this protocol)

Records with non-detects; most LAWA E. coli, ammoniacal-N and DRP records have them. The likely route:

- MannKS's Akritas–Theil–Sen estimator, its default for censored data, as the point estimate;
- replicates censored at the data's own limits, as `censored_signal_test` does.

The pivot does not hold under censoring, so it needs its own design and criteria. They will be written after
stage 1 is reported.

## References

- Hamed, K. H. (2008). Trend detection in hydrologic data: the Mann–Kendall trend test under the scaling hypothesis.
  *Journal of Hydrology* 349, 350–363.
- Hirsch, R. M., Slack, J. R. & Smith, R. A. (1982). Techniques of trend analysis for monthly water quality data.
  *Water Resources Research* 18, 107–121.
- Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. *Journal of the American
  Statistical Association* 63, 1379–1389.
- Snelder, T. H., Fraser, C. & Whitehead, A. L. (2022). Continuous measures of confidence in direction of
  environmental trends at site and other spatial scales. *Environmental Challenges* 9, 100601.
- Theil, H. (1950). A rank-invariant method of linear and polynomial regression analysis. *Indagationes
  Mathematicae* 12, 85–91.
