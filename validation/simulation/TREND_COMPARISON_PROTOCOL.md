# Comparing the trends of two sites — protocol

Written before any code or result of this study.

## The question

Two sites measure the same variable. Is one improving (or worsening) faster than the other? `fgta_wq` tests a trend
at one site, calibrated on real rivers. Two trend intervals laid side by side are not a test of a difference. This
study builds that test and checks its false-positive rate, power and interval coverage before it goes into the
package.

## Why this test, and why it may work

- **A trend is a coefficient of the mean model**, like the C–Q elasticity. The flow-effect comparison (§22 T2), a
  bootstrap-t on the difference of two such coefficients, passed both its simulation and its real-design checks. The
  two failed comparisons (β and the slow wander) were of noise parameters, which a short record pins down poorly.
- **Each site's trend estimate is already calibrated.** The single-site trend test (`signal_test`: posterior-averaged
  GLS coefficient and SD, bootstrap from the site's own fit) holds its level on real rivers. The comparison only
  combines two such estimates.
- **What may go wrong.** A trend's SD depends strongly on persistence: the slow wander that a trend has to stand out
  from. If either site's SD is badly estimated, the studentised difference is too. The bootstrap null re-estimates
  everything in each replicate, as the single-site test does, which is what made that test hold.
- **Power will be lower than at one site.** The difference of two estimates has about √2 times the SD of one.

## The test

Notation: y is log10 concentration (or the variable on its own scale), t time in years.

- **Common period.** A trend is specific to its period. Both records are cut to the years they share (the latest
  first sample to the earliest last sample), so that the comparison is of the same years. At least 10 years of
  overlap are required; otherwise the comparison is not made.
- **The trend models are the three of `site_report`**, each fitted at each site on the common period:
  - **measured:** intercept, 2 seasonal harmonics; the trend in what was measured.
  - **flow:** as measured plus log Q, (log Q)² and log Q × centred time (the default `trend_flow="drift"`); the
    trend at a given flow.
  - **storage:** as flow plus the two storage filters of log Q (τ 90 and 1,095 days); the trend beyond what wet
    and dry years explain.

  Each model is tested and scored separately. The user picks the model that answers their question, as for one site.
- **Statistic.** Each site's trend θ̂ and SD s are the posterior-averaged GLS coefficient and SD (stat "bma"), as
  `signal_test` reports them. t = (θ̂_A − θ̂_B) / √(s_A² + s_B²).
- **Null: bootstrap-t** (Davison and Hinkley 1997, ch. 5), as in §22 T2. Each site is simulated from its own REML fit
  with the trend in the model (β, nugget, scale), trend set to 0, B = 199. In each replicate t* is computed exactly
  as t. Because θ̂ − θ and the posterior weights depend only on the residuals, the null distribution of t is the
  same whatever the common trend.
- **p** = (1 + #{|t*| ≥ |t|}) / (B + 1), two-sided, as for one site.
- **Interval for θ_A − θ_B:** [d − q_hi s_d, d − q_lo s_d], q the α/2 and 1 − α/2 quantiles of t*. Reported in the
  data's units per year and, for log10 data, as the ratio of the two sites' rates of change in % per decade.
- **Sites are simulated independently.** Shared weather makes the two sites' slow wander, and so their trend
  errors, move together: the difference then varies less than the null assumes, so the test should be conservative.
  The correlated cells check this.
- **α.** Scored at α = 0.05. Rates at α = 0.10 are reported, and the documentation says whether they hold.

## Simulation

### Generator

The generator of SITE_COMPARISON_PROTOCOL.md (flow, sampling, seasonal and flow terms with b = 0.3, noise variance
0.34 with nugget share 0.25 and 10 years of flow burn-in), plus a linear trend in y at each site, θ_A and θ_B in
log10 per year. A trend of p% per decade is θ = log10(1 + p/100) / 10. Seeds: `zlib.crc32` of "trend-compare "
plus the cell label and record number; none is shared with earlier studies.

### Null cells (θ_A = θ_B), 400 pairs each

All monthly, β 1.0 and 20 years unless stated; θ_A = θ_B = 0 unless stated.

| Label | What differs | Role |
| :--- | :--- | :--- |
| base-b{0.5,1.0,1.5}-y{10,20} | β at both sites × record length (6 cells) | model |
| dbeta-y{10,20} | β 0.5 at A, 1.5 at B | model |
| bothtrend | both sites +30% per decade | model |
| nugget | nugget share 0.10 at A, 0.50 at B | model |
| quarterly | B sampled quarterly | model |
| shorter | B sampled only in the last 10 years: both cut to those 10 years | model |
| scale | B's noise SD doubled and its flow varies half as much | model |
| flowtrendA | A's log flow falls by 1 SD over the record; its concentration follows through b | model (flow, storage); measured not scored |
| coh0.5, coh0.9 | coherence 0.5 / 0.9 of the fractal parts, shared flow | correlated |
| t3 | nugget from t with 3 df at both sites | robustness |
| bpl | broken power law at both sites, as in §22 | robustness |
| storeA | A has a flow store (g 0.3, τ 60 d) that the flow design leaves out | robustness |

In flowtrendA the measured trends differ (A's concentration falls with its flow, about −14% per decade), while the
trends at a given flow are equal. It is a null cell for the flow and storage models only. The measured model's
rejection rate there is reported as power, and shows the two questions giving different answers by design.

### Power cells, 200 pairs each

β 1.0 at both sites, θ_B = 0, θ_A of +25, +50, +100 and +200% per decade × 10 / 20 years (8 cells), all three models.

### Scoring rules, fixed now

- **Level, at α = 0.05, per model and cell:** the exact binomial test of a 5% rate at 0.05 / K, K the number of
  scored (model, cell) combinations (model and correlated roles). Model cells fail if the rate is too high or too
  low; correlated cells fail only if too high. Robustness cells are reported with the same rule and do not decide.
- **Intervals, every cell and model:** the interval for θ_A − θ_B fails a cell if its coverage of the true difference
  is too low by the exact binomial test of 95% at 0.05 / K', one-sided, K' the number of (model, cell) combinations
  checked, robustness excluded. Over-coverage is reported and does not fail.
- **Power** (reported, does not decide): the difference in % per decade detected with 80% power at 10 and 20 years,
  interpolated between cells and marked as interpolated, if reached.

## Real data

The 273 pairs of §22 (Chesapeake development records, same species, at least 10 calendar years in common), each cut
to its common period. Pairs with less than 10 years of overlap after the cut are dropped and counted.

### R1: level on the real designs (scored, per model)

For each pair and model, 10 null datasets on the real sample dates and flows:
- Each site's fitted mean is the OLS fit of its design with the trend, and its trend coefficient is replaced by the
  pair's common trend: the inverse-variance-weighted mean of the two sites' θ̂.
- Each site's noise is drawn from its own REML fit (β, nugget, scale) with the trend in the model.
- The fractal parts are drawn jointly, with the annual-mean residual coherence of §22 amendment 1 (clipped to 0–0.9).
- The test is run on each null dataset exactly as on data.

**Pass, per model:** the pooled false-positive rate lies within 2.5–7.5%.

### R2: the real comparisons (exploratory, not scored)

For each model: the share of pairs whose trends differ at p ≤ 0.05, and the distribution of the differences in % per
decade. Descriptive only.

## Decisions, fixed now

1. **A model passes** if all its scored simulation cells pass (level and interval) and it passes R1. A model that
   passes goes into `compare_sites` as the trend comparison for that model.
2. **A model that fails is not added.** Each site's trend is then shown side by side, labelled not tested for a
   difference, as β is.
3. **No tuning.** B, α, the designs, the 10-year minimum overlap and the common-period rule are as stated. Anything
   changed after a result is an amendment below, with its reason.

## What this does not claim

- Trends over different periods are not compared; the common-period cut is part of the test.
- A difference in the measured trend can come from a difference in flow trends (cell flowtrendA). The flow and
  storage models remove that part.
- Different variables, more than two sites (see `regional_test`), and records with more than 40% censored values
  are not covered.

## References

- Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and their Application.* Cambridge University Press.

## Amendments

1. **Before any run: how the 10-year overlap is counted.** Read as a time span, "at least 10 years of overlap" would
   exclude every 10-year simulated record (monthly samples over 10 years span about 9.9 years) and real pairs that
   §22 kept. It is counted as §22 selects its pairs: at least 10 calendar years (365.25-day bins) with samples at
   both sites, within the common period. Found while writing the code, before any simulation or real-data run.
2. **Before any run: power translated to real-record wander.** The §22 generator's noise wanders more than the real
   records: its 2-year Haar SD at β 1.0 is 0.290 log10 over 10 years and 0.278 over 20 (computed from the model
   covariance), against a median of 0.0997 over the 61 log10 development records (SLOW_WANDER_PROTOCOL amendment 1).
   Level and coverage do not depend on this: the statistic depends only on the residual contrasts, the noise
   variance is profiled and the nugget enters as a ratio, so multiplying the noise and the trend difference by the
   same constant leaves t and p unchanged. For the same reason a difference Δ at the generator's wander has the
   power of Δ × 0.0997 / h_gen at the real median wander. Power is reported both as simulated and translated in this
   way (h_gen 0.290 at 10 years, 0.278 at 20). The cells are unchanged; power still does not decide.
3. **After the simulation result: outcome, decision, and R1 not run.** All three models failed by the rules above
   (`trend_comparison_output.txt`). In the cell with β 0.5 at one site and 1.5 at the other over 20 years, the
   measured and flow models rejected 11.5% and 9.5% of true nulls, and the interval covered 88–90.5% in all three
   models; the storage model also rejected only 1.3% of true nulls when both sites shared a trend. Every other
   scored cell passed. By decision 2 no trend comparison is added; each site's trend is shown side by side,
   labelled not tested for a difference. R1 and R2 were not run: the simulation fixed the decision, and they could
   not change it. This choice was made after seeing the simulation result. Power was very low in any case: over 20
   years a difference of +200% per decade in the generator (about +48% per decade at the real median wander, by
   amendment 2, which assumes β 1.0) was found in 16–17% of pairs, and over 10 years no difference up to that size
   was found in more than 5% of pairs, the rate under a true null. Found afterwards and not tested: each site's posterior-averaged SD
   overstates the actual spread of its trend estimate by a factor that depends on β (actual/stated 0.64–0.84), and
   the mismatch differs between the two sites when their β differ, which the bootstrap from each site's REML fit
   did not fully reproduce. The bootstrap-t is kept private as `_trend_difference`, only to reproduce this study.
