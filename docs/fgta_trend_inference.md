# Trend determination under fractal persistence: `trend_test`

**The question.** Is an apparent trend in an irregularly sampled water-quality series real, or the
product of the series' own slow random wandering?

**Why it is hard.**
- A persistent (1/f^beta) process produces long excursions that look like trends.
- `estimate_beta` shows that one 10–15 yr monthly record rarely determines beta, and beta
  decides how much wandering to expect.
- This document describes the test and reports simulation studies of how often it calls a trend
  "real" when there is none (false-positive rate) and when there is one (power).

## The test

The trend is a fixed effect in the REML-Bochner model used by `estimate_beta`:

    y = seasonal terms [+ covariates] + slope * t + x(t) + e,   x with PSD ~ f^-beta,   e white

**Computation.**
- For every beta on a grid it computes the GLS slope and its standard error (nugget profiled)
  and the two-sided p-value (nugget fraction integrated out; study 7).
- The slope's variance includes the analytic "random trend" contribution from power below the
  quadrature's lowest frequency.
- A unit test checks the algebra against dense GLS solves to 1e-8.

| output | meaning |
|---|---|
| `p_plugin` | p-value at the REML beta (the same likelihood as `estimate_beta`) |
| `p_decision` (`n_boot=499`) | **The recommended decision p-value**: `p_boot_null` if the fitted nugget fraction is at least 0.2 (`diagnostics["noise_dominated"]`), otherwise `p_boot` (study 7). |
| `p_boot` | Monte Carlo-calibrated p-value. It simulates trend-free series from the fitted model (beta, nugget and the low-frequency random-trend part) and repeats the whole procedure on each, including estimating beta. It is the "how often does wandering like this produce a slope this steep" test. The per-beta eigendecompositions do not depend on the data and are reused, so 499 simulations cost about one fit. Valid when the wandering dominates the white noise; anti-conservative when the white noise is large (study 7). |
| `p_boot_null` | The same, with the null series drawn from the fit with the slope fixed at 0. Less power (study 7). False trends 0–7.5% in nearly every case tested, but 10.5% for a random walk hidden in 82% white noise (study 10). |
| `p_by_beta`, `significant_up_to_beta` | the sensitivity curve, e.g. "significant for any beta up to 1.4" |
| `slope_per_yr`, `slope_ci95` | trend rate and its interval at the REML beta |
| `mdt_known_beta`, `mdt_beta_hi`, `mdt_test` | **The smallest trend the record could have detected** (80% power at the 5% level): if beta were known; at the most persistent beta the data allow; and for the Monte Carlo test actually used (`n_boot`). A non-significant result with a large `mdt_test` means the record could not have answered the question (study 8). |
| `beta_grid` | beta values considered; **0 to 2 by default** (study 7). Pass a wider grid if stronger persistence is plausible; it costs power. |
| `robust=True` | removes outliers first (the leave-one-out rejection of `estimate_beta`) |
| `covariates` | nuisance regressors such as log flow, removed exactly |
| `p_robust`, `p_marginal` | Berger–Boos worst case and the beta-integrated p-value. Valid, but almost powerless at beta ≥ 1 (below); kept for transparency only |

```python
from fgta_scaling import trend_test
r = trend_test(t_days, log_conc, n_boot=499, robust=True, random_state=0)
print(r.summary())
r.p_decision, r.slope_per_yr, r.slope_ci95, r.significant_up_to_beta
r.mdt_test  # smallest trend (per yr) this record could have detected 80% of the time
```

## Simulation studies

**Setup (all studies).**
- Spectral synthesis on a 1-hour grid, white noise SD 0.3, annual cycle 0.8.
- A linear trend whose total change over the record is DELTA process SDs.
- 12 yr jittered monthly records (N about 134) unless stated.
- 300 replicates per cell; Monte Carlo SE about 1.3 points at 5%.
- `oracle` is the GLS test at the true beta. It is the most power any method can have once the
  wandering has to be allowed for.

Raw outputs and tables are in `benchmarks/exploratory/scaling_audit/`:
- `trend_power_300rep.*` (study 1);
- `trend_power2_300rep.*` (studies 2 and 3);
- `trend_stress_300rep.*` and `trend_power3_300rep.*` (study 4);
- `two_slope_300rep.*` (study 5);
- `record_length_200rep.*` (study 6);
- `trend_nugget_fix_200rep.*` (study 7);
- `uniform_grid_L*`, `uniform_refine_L*`, `uniform_wap_L*`, `uniform_worlds_s*`,
  `uniform_villain.csv`, `uniform_confirm_L20.csv` (study 11);
- `robust_grid_L*`, `robust_refine_L*`, `robust_contam_L*`, `flow_uniform.csv.gz`,
  `usgs_uniform.csv`, `usgs_nongaussian.csv`, `usgs_transform_*.csv` (study 12);
- `uniform_summary.txt`: the tables of studies 11 and 12 (`uniform_summary.py`).

### 1. Classical tests are invalid for persistent series

False-positive rate with no trend, by test:

| record | beta | Seasonal Kendall | plug-in | Monte Carlo | oracle |
|---|---|---|---|---|---|
| 12 yr | 0.3 | 4.7% | 1.7% | 2.7% | 3.7% |
| 12 yr | 0.6 | 7.7% | 3.7% | 6.0% | 5.7% |
| 12 yr | 1.0 | **45%** | 6.3% | 4.3% | 8.3% |
| 12 yr (OU generator) | 1.0 | **49%** | 11.3% | 5.7% | 9.7% |
| 12 yr | 1.6 | **84%** | 8.3% | 6.7% | 5.0% |
| 12 yr | 2.2 | **89%** | 15.7% | 8.7% | 5.7% |
| 30 yr | 1.0 | **63%** | 6.3% | 4.7% | 5.3% |
| 30 yr | 1.6 | **86%** | 6.3% | 3.7% | 3.7% |

All values are from study 2. Study 1 used other seeds and also ran naive OLS, which was as bad
as Seasonal Kendall (53–90% at beta ≥ 1). At beta = 2.2, study 1 found 9.7% for the plug-in
against 15.7% here: the plug-in is somewhere around 10–16% at that beta.

**At beta ≥ 1, the typical value for stream solutes, Seasonal Kendall finds a "significant
trend" in 45–89% of trend-free records.** Longer records make it worse.

### 2. Monte Carlo calibration

- The plug-in test is too liberal at high beta: 8–16% false positives at beta 1.6–2.2, and 11%
  for the OU generator.
- `p_boot` brings all cells to 2.7–8.7%. The only cell above 7% is beta = 2.2.
- The price is a little power:

| beta | DELTA | plug-in | Monte Carlo | oracle |
|---|---|---|---|---|
| 0.3 | 1 | 65% | 65% | 88% |
| 0.3 | 2 | 84% | 80% | 100% |
| 1.0 | 1 | 15% | 10% | 21% |
| 1.0 | 2 | 52% | 42% | 64% |
| 1.6 | 1 | 9% | 7% | 8% |
| 1.6 | 2 | 16% | 13% | 16% |

**The oracle shows the real limit.** Knowing beta exactly, a 12 yr monthly record at beta = 1.6
detects a trend of 2 process SDs only 16% of the time. A trend about the size of the series' own
natural swings cannot be told apart from wandering using one record. Monte Carlo does not change
this, because many trend-free simulated series show slopes just as steep.

### 3. Does a flow covariate restore power?

**Setup.**
- Concentration wandering = sqrt(s) g(q) + sqrt(1 − s) x, where log flow q and the residual x are
  independent persistent processes.
- s = 0.7: flow explains 70% of the wandering variance.
- DELTA is in units of the total wandering SD.
- `trend_test` is run without and with q as a linear covariate (`cv_`).
- The flow has no trend of its own here. If it does, adjusting for flow removes that part of the
  trend; that is an attribution choice.

| flow persistence | C–Q relation | DELTA | Monte Carlo, no covariate | Monte Carlo, with flow | oracle, with flow |
|---|---|---|---|---|---|
| beta_q 1.6 | linear | 0 | 3.3% | 7.3% | 8.7% |
| beta_q 1.6 | linear | 1 | 5.7% | 9.7% | 14.7% |
| beta_q 1.6 | linear | 2 | 10.7% | **20.3%** | 30.3% |
| beta_q 0.5 | linear | 0 | 10.3% | 9.0% | 5.3% |
| beta_q 0.5 | linear | 2 | 19.7% | 13.7% | 28.3% |
| beta_q 1.6 | convex (exp), fitted as linear | 0 | 5.3% | 6.3% | 0.7% |
| beta_q 1.6 | convex (exp), fitted as linear | 2 | 8.7% | **23.7%** | 23.0% |

**What the flow covariate does.**
- **It roughly doubles power** (11% to 20–24% at DELTA = 2) when flow carries the long-timescale
  wandering (persistent flow, beta_q = 1.6). This holds even when the C–Q relation is nonlinear
  but fitted as linear.
- **It does not help when flow wandering is short-term** (beta_q = 0.5). There the slow wandering
  is in the residual, which the covariate cannot remove. Kirchner & Neal (2013) found discharge
  non-fractal at timescales of months and longer, so in catchments like Plynlimon flow adjustment
  would not remove the long-term wandering.
- **Power stays modest**, because the residual (30% of the variance) is still strongly
  persistent. With the covariate the false-positive rate rises slightly (7–10%), since a
  persistent covariate is partly collinear with time.

**Conclusion.** Covariates help exactly in proportion to how much of the long-timescale wandering
they explain.

### 4. Robustness

**Perturbations tested** (`trend_stress_300rep.txt` with the plug-in only; `trend_power3_300rep.txt`
with the Monte Carlo p-value):

| case (12 yr monthly) | Seasonal Kendall | plug-in | Monte Carlo |
|---|---|---|---|
| 3% outliers (±4 SD), beta 1.0, no trend | 45% | 8.3% | 6.0% |
| same, `robust=True` | 47% | 9.0% | 7.0% |
| 3% outliers, beta 1.6, no trend | 82% | 10.3% | 6.7% |
| same, `robust=True` | 79% | 9.0% | 7.7% |
| 3% outliers, beta 1.0, DELTA 2 (power) | 91% | 41% | 31% |
| same, `robust=True` (power) | 93% | 47% | 36% |
| clean, beta 1.0, `robust=True` (no trend / DELTA 2) | 44% / 93% | 8.0% / 47% | 6.7% / 35% |
| t3 noise, beta 1.0, no trend | 47% | 8.3% | n/a |
| broken spectrum: steep short-term, flat long-term (1.8 to 0.4 at 1 yr), no trend | 35% | 0.0% | n/a |
| **broken spectrum: flat short-term, steep long-term (0.4 to 1.8 at 1 yr), no trend** | 39% | **19.7%** | **21.3%** |
| 1-SD step mid-record, beta 0.3 / 1.0 / 1.6 | 97% / 75% / 76% | 37% / 18% / 9% | n/a |

**Outliers.** With the Monte Carlo p-value, outliers do not inflate false positives (6–8%).
`robust=True` removes about 3–4 of the 4 planted outliers, recovers most of the lost power (31%
to 36%, against 35% on clean data), and is inert on clean data (0.1 points removed on average).
Use it.

**Heavy-tailed noise** (t3) is harmless.

**Steps** are not trends. A mid-record step inflates beta-hat and is only partly picked up as a
trend. Step changes need a step test (FGTA Stage 1).

**The main limitation is a spectrum that steepens at long timescales.** When persistence is weak
at short timescales but strong beyond about a year, the single-slope model fits the short
timescales. It then underestimates the wandering at the record scale, and 14–21% of
trend-free 12 yr records are called significant (across studies 4 and 5). Monte Carlo calibration cannot fix this, because it
simulates from the same single-slope model. The audit found that such concave breaks are almost
never detectable on 12 yr records (0–9%), so the record cannot warn you.

The protection is outside knowledge. If longer nearby records or the physics suggest stronger
long-term persistence, read the p-value at that beta from `p_by_beta`. Using a single slope equal
to the long-term slope overstates the short-term persistence, which is conservative.
(The opposite break, flat at long timescales, makes the test conservative.)

### 5. A two-slope model does not fix the steep-long-term case

`two_slope_trend.py` (in `benchmarks/exploratory/scaling_audit/`, deliberately not in the package)
fits a broken power law. It has slope beta_hi above and beta_lo below a 1-yr crossover, and it
uses the same Monte Carlo calibration. 300 replicates per cell; results in `two_slope_300rep.txt`.

| truth | record | false trends (single slope, Monte Carlo) | false trends (two slope, Monte Carlo) | median beta_lo-hat | width of 95% set for beta_lo |
|---|---|---|---|---|---|
| single, beta 1.0 | 12 yr | 3.7% | 9.7% | 1.0 | 2.2 |
| single, beta 1.6 | 12 yr | 7.3% | 5.3% | 1.6 | 1.4 |
| steep long-term (0.4 / 1.8) | 12 yr | 13.7% | 16.0% | 1.0 | 2.8 |
| steep long-term (0.4 / 1.8) | 30 yr | 12.0% | 12.3% | 1.6 | 2.2 |

The long-timescale slope is not constrained by the record: its 95% set spans most of the grid
even at 30 yr. The extra parameter therefore makes the test worse on single-power-law data
without fixing the case it was meant for. It is not offered in the package.

### 6. How long must the record be?

**Design.**
- Each replicate simulates one 40-yr jittered monthly record (5 multi-month gaps), and the test is
  run on its first 10, 15, 20, 30 and 40 years.
- Every length therefore sees the same process and the same trend rate.
- The rate is in SD per decade, where SD is the standard deviation of the persistent component
  over 40 yr (excluding measurement noise and the seasonal cycle). As an example, with a
  log-concentration SD of 0.3, 1 SD/decade is about 35% per decade.
- `trend_test(n_boot=199)`.
- The power table uses the default settings (beta capped at 2; study 7): 100 replicates per cell,
  `mdt_validate_100rep.*`. In brackets: the same seeds with beta allowed up to 2.9
  (`record_length_fixed_100rep.txt`) and the oracle (GLS at the true beta). Monte Carlo SE about
  2 points at 5% and 5 points at 50%. The original 200-replicate run of an earlier version is in
  `record_length_200rep.txt`.

**Power** of `p_decision` (in brackets: uncapped; oracle):

| beta | rate (SD/decade) | 10 yr | 15 yr | 20 yr | 30 yr | 40 yr |
|---|---|---|---|---|---|---|
| 0.5 | 0 (false trends) | 1% (2) | 3% (2) | 3% (2) | 0% (0) | 4% (3) |
| 0.5 | 0.5 | 11% (10; 22) | 30% (28; 65) | 43% (32; 92) | 69% (37; 100) | 72% (47; 100) |
| 0.5 | 1.0 | 39% (28; 75) | 63% (38; 100) | 69% (47; 100) | 82% (45; 100) | 90% (45; 100) |
| 1.0 | 0 (false trends) | 2% (3) | 3% (3) | 4% (4) | 3% (3) | 3% (3) |
| 1.0 | 0.5 | 4% (3; 12) | 7% (6; 13) | 9% (9; 21) | 24% (26; 42) | 46% (47; 76) |
| 1.0 | 1.0 | 13% (9; 26) | 22% (17; 39) | 35% (33; 70) | 58% (57; 97) | **85%** (83; 100) |
| 1.6 | 0 (false trends) | 6% (6) | 4% (5) | 7% (5) | 5% (6) | 7% (8) |
| 1.6 | 0.5 | 5% (6; 8) | 7% (5; 8) | 6% (5; 6) | 5% (6; 10) | 10% (9; 16) |
| 1.6 | 1.0 | 6% (7; 16) | 19% (19; 20) | 17% (15; 27) | 29% (24; 35) | 35% (37; 39) |

**Precision of beta itself** (uncapped run; median width of the 99% likelihood-ratio set; 2.9
means undetermined):

| beta | 10 yr | 15 yr | 20 yr | 30 yr | 40 yr |
|---|---|---|---|---|---|
| 0.5 | 2.9 | 2.9 | 2.9 | 2.9 | 2.9 |
| 1.0 | 2.6 | 2.2 | 1.95 | 1.4 | 1.1 |
| 1.6 | 1.7 | 1.5 | 1.2 | 0.9 | 0.8 |

**The steep-long-term case improves with length** (original run, earlier version; not re-run).
False trends with the single-slope Monte Carlo test fall from 21% at 20 yr to 7.3% at 40 yr. By 40 yr the long timescales dominate the
likelihood and beta-hat moves to the long-term slope (median 1.8). The two-slope model is no
better: 24% and 15%.

**What the record-length results say.**
- **Weak persistence (beta about 0.5).**
  - With the default cap, `p_decision` detects 1 SD/decade 39% of the time at 10 yr, 69% at
    20 yr and 90% at 40 yr. Allowing beta up to 2.9 cut this to 28–47%, no better at 40 yr than
    at 20 yr (study 7 explains why).
  - Beta itself is never determined, even at 40 yr. The tests stay valid.
- **Typical stream solutes (beta about 1).**
  - 1 SD/decade: 58% at **30 yr** and 85% at **40 yr**. Below 20 yr the power is at most about a
    third.
  - 0.5 SD/decade: under 50% even at 40 yr.
- **Strong persistence (beta about 1.6).** Even 40 yr gives only about a third power for
  1 SD/decade (the oracle gets 39%). Here a single record cannot separate trends of this size
  from wandering within decades.
- **In these worlds false trends stay at 0–7% at every length** with `p_decision`. That is not
  a guarantee: study 10 finds trend-free worlds where `p_decision` reports 10–16%.

### 7. When white noise dominates: a calibration flaw and its fix

**How it was found.** In the same-bottle control study
([`fgta_trend_levers.md`](fgta_trend_levers.md)), covariates that removed most of the wandering
raised false trends to 8–11%, even for the test at the true beta. The covariates themselves are
not the cause: unrelated covariates change nothing. What matters is that removing the wandering
leaves a residual dominated by white noise. The same happens without covariates. At the true
beta 1.6, false trends rise from 6.8% to 10.7% as the wandering variance falls from 1 to 0.05
(noise SD 0.3).

**Two causes.**
1. **The nugget fraction was plugged in.** At a fixed beta the slope SE depends on the nugget
   fraction f, and f is poorly determined when the wandering is weak. Simulating from the
   test's own model at the true beta 1.6, the profiled-f t-test rejected 4.5%, 7%, 15% and
   17.5% at f = 0.08, 0.3, 0.65 and 0.9.
   - **Fix:** every p-value at a fixed beta now integrates f out (flat prior). This gives 5%,
     6%, 7% and 1.5%.
2. **beta itself is not identified.** With much white noise the record cannot tell strong
   persistence plus noise from weak persistence plus less noise. The fitted beta comes out too
   low (median 0.9 when the truth is 1.6, at f = 0.9), and `p_boot` simulates its null series
   from that fit. It rejected 10–17% at f ≥ 0.65.
   - **Fix:** `p_boot_null` draws the null series from the fit with the slope fixed at 0 (the
     null imposed, the standard recommendation for bootstrap tests). A trend-like excursion must
     then be explained as wandering. It is valid everywhere tested, but it also explains part of
     a real trend as persistence and so loses power.
   - `p_decision` uses `p_boot_null` when the fitted nugget fraction is at least 0.2, otherwise
     `p_boot`.

**Validation** (`trend_nugget_fix.py`; 200 replicates per cell, `n_boot=199`, 12-yr monthly).
False-positive rates at 5%:

| world | old plug-in | `p_boot` | `p_boot_null` | **`p_decision`** |
|---|---|---|---|---|
| model, beta 1.6, f = 0.08 | 8.0% | 3.5% | 2.5% | **3.5%** |
| model, beta 1.6, f = 0.3 | 13% | 10% | 4.0% | **8.5%** |
| model, beta 1.6, f = 0.65 | 16% | 12.5% | 1.5% | **10.5%** |
| model, beta 1.6, f = 0.9 | 17.5% | 17% | 0.5% | **9.5%** |
| synthetic, beta 1.6, wandering var 1 / 0.2 / 0.05 | 7.5 / 13 / 12% | 5.0 / 7.5 / 9.5% | 2.5 / 6.0 / 0.5% | **4.0 / 6.5 / 7.0%** |
| synthetic, beta 1.0, wandering var 1 / 0.2 / 0.05 | 9.5 / 6.5 / 10.5% | 6.5 / 4.5 / 10.5% | 2.0 / 0.5 / 0% | **5.0 / 2.5 / 6.5%** |
| synthetic, beta 0.6 / 2.2, var 1 | 6.0 / 12% | 7.5 / 5.0% | 0 / 2.5% | **5.5 / 4.5%** |

("Model" draws from the test's own covariance; "synthetic" is the spectral synthesis used in
the other studies, with white noise SD 0.3.)

**Power for a 2-SD trend:**

| world | `p_boot` | `p_boot_null` | `p_decision` | oracle |
|---|---|---|---|---|
| beta 1.0, var 1 | 34.5% | 15.5% | 29.5% | 64% |
| beta 1.6, var 1 | 12% | 9.5% | 11% | 16.5% |
| beta 1.6, var 0.2 | 13% | 8.0% | 11.5% | 21% |

**What this changes.**
- **`p_decision` is the decision p-value.** It keeps false trends at or below 7% in all
  synthetic cells. It reaches about 10% in model worlds where 65–90% of the monthly variance is
  white noise. Study 10 later found a worse world: a random walk (beta 2) hidden in 82–93% white
  noise, where it reports 10.5–16%.
- **The rule cannot catch every bad case.** At f = 0.9 a quarter of records fit with no nugget
  at all and a low beta. They look like weakly persistent series, which no data-based rule can
  tell apart. Where white noise is known to dominate (flashy constituents, monthly grab samples
  of event-driven loads), decide on `p_boot_null`.
- **The price is power.** At beta 1 the decision rule gives 29.5% against 34.5% for `p_boot`,
  because half of such records have a fitted nugget fraction ≥ 0.2. The Berger–Boos and
  beta-integrated p-values are valid, but find under 10% of 2-SD trends.
- **Studies 1–6 used the earlier version.** That version profiled the nugget and had only
  `p_boot`.
  - Null rates: the earlier `p_boot` gave 6.7% and 8.7% at beta 1.6 and 2.2 (study 2); the new
    `p_decision` gives 4.0% and 4.5%.
  - Power for a 2-SD trend at beta 1: the earlier `p_boot` gave 42% (study 2), the new
    `p_boot` 34.5% and `p_decision` 29.5%. The difference between the two `p_boot` figures is
    within about 2 Monte Carlo SEs.
  - So read the power figures of studies 2–6 as upper bounds, optimistic by roughly 5–12
    points at beta 1 and by a few points at beta 1.6.

**The price is larger for weakly persistent records** (found in the study 6 re-run).
- At beta 0.5, `p_decision` detects a 1 SD/decade trend only 28–47% of the time, against
  52–86% for `p_boot`, and no better at 40 yr than at 20 yr.
- `p_boot` is valid there: 1–7% false trends.
- The cause is that the switch fires in 47–65% of beta 0.5 and beta 1 records, although the
  white noise is small (SD 0.3 against a wandering SD of 1). At low beta, monthly samples cannot separate weak
  persistence from white noise, so the fitted nugget fraction is often large.
- `p_boot_null` then has almost no power, because its null fit explains the trend as strong
  persistence plus noise. The record cannot rule that out: at beta 0.5 the beta set spans the
  whole grid even at 40 yr.
- The fitted beta cannot tell these records from the bad case either. In the worst world
  (f = 0.9), 13 of the 15 false rejections by `p_boot` come from records fitted as pure white
  noise (beta-hat 0).

**Two remedies tried.**
1. **A likelihood-ratio statistic: no gain** (`lr_experiment.patch`, `lr_experiment_*`).
   - The statistic is 2 × (max log-likelihood with slope free − max with slope 0) over beta and
     f, calibrated by the same null-restricted replicates. It is the textbook parametric
     bootstrap test and needs no switching rule.
   - It is valid: 0–3% false trends.
   - Power for a 2-SD trend at beta 1 is 21% (`p_decision` 32%, `p_boot_null` 20%). At beta 0.5
     it finds a 1 SD/decade trend 2–39% of the time, below `p_decision`.
   - Not adopted.
2. **An upper bound on beta: most of the power comes back. Adopted as the default.** With
   `beta_grid` capped at 2.0, the null fit can no longer turn a trend into near-random-walk
   wandering.

   | case (100 replicates) | uncapped | capped at 2.0 |
   |---|---|---|
   | beta 0.5, 1 SD/decade, 10 / 20 / 40 yr | 28 / 47 / 45% | 39 / 69 / 92% |
   | beta 0.5, no trend, 10–40 yr | 0–3% | 0–3% |
   | beta 1.0, 1 SD/decade, 10 / 20 / 40 yr | 9 / 33 / 83% | 12 / 35 / 85% |
   | beta 1.6, 10–40 yr: false trends / power for 1 SD/decade | 5–8% / 7–37% | 5–8% / 7–37% |
   | worst worlds (beta 1.6, f = 0.65 / 0.9; synthetic, wandering var 0.05), false trends | 11 / 7 / 8% | 11 / 7 / 8% |
   | beta 2.2, no trend (the cap is wrong) | 4.5% (200 replicates) | 3% (plug-in 16%) |

   (`beta_cap_*` files; `p_decision`; the worst-world and beta 2.2 rows are 12-yr records.)

   - The cap is a prior assumption, not something the record can check. Beta 2 is a random
     walk; a bounded concentration cannot wander like that for decades. Published spectral
     slopes of stream solute concentrations are mostly 0.5–1.5, and the twelve USGS nitrate
     records used in `fgta_trend_levers.md` gave 0.8–1.7. Longer nearby records of the same
     constituent can also support it.
   - When a record's 95% beta interval reaches the cap, `summary()` says that the data do not
     rule out beta at 2, so the cap is doing work there.
   - With a wrong cap the Monte Carlo p-values held in the one case tested, but the plug-in
     p-value did not, and nothing guarantees the rest.

### 8. How small a trend could the record have detected?

A p-value above 0.05 does not say whether there is no trend or whether the record could not have
seen one. Every result therefore reports the smallest trend (absolute slope per year) the record
would detect with 80% probability at the 5% level (`mdt_power`, `alpha`):

| output | how it is computed | what it means |
|---|---|---|
| `mdt_known_beta` | (t₀.₉₇₅ + z₀.₈) × slope SE at beta-hat | the floor: what this record could do if beta and the noise were known |
| `mdt_beta_hi` | the same at the top of the 95% beta interval | the floor if persistence is as strong as the data allow |
| `mdt_test` (`n_boot`) | slopes of 0–15 SE are added to the Monte Carlo series from the slope-free fit; each is tested with the same statistic; power is the share whose p-value falls below the 5% quantile of the null p-values used by `p_decision` | the detectable trend of the test actually used, including the cost of estimating beta and the nugget |

The power curve behind `mdt_test` is in `diagnostics["power_curve"]`. It reuses the Monte Carlo
draws of `p_boot` (a slope only shifts the projected data linearly), so it adds little time.

**Validation** (`mdt_validate.py`, `mdt_validate_100rep.*`). These are the study 6 records, with
default settings and 100 per cell. For each record, the power its own curve predicts at the true
slope was averaged over the 100 records. That average was then compared with how often the test
actually found the trend.

| beta | rate (SD/decade) | predicted / found, 10 yr | 20 yr | 40 yr |
|---|---|---|---|---|
| 0.5 | 0.5 | 17 / 11% | 43 / 43% | 77 / 72% |
| 0.5 | 1.0 | 32 / 39% | 71 / 69% | 90 / 90% |
| 1.0 | 0.5 | 10 / 4% | 16 / 9% | 47 / 46% |
| 1.0 | 1.0 | 19 / 13% | 40 / 35% | 82 / 85% |
| 1.6 | 0.5 | 8 / 5% | 10 / 6% | 15 / 10% |
| 1.6 | 1.0 | 12 / 6% | 21 / 17% | 42 / 35% |

With no trend the curves predict 4–7% at slope 0, against 0–7% found.

**What a trend-free record reports** (medians over the no-trend cells, in SD of natural
variability per decade):

| beta | `mdt_known_beta`, 10 / 20 / 40 yr | `mdt_beta_hi` | `mdt_test` |
|---|---|---|---|
| 0.5 | 1.0 / 0.35 / 0.13 | 1.0 / 0.37 / 0.14 | 1.9 / 0.68 / 0.23 |
| 1.0 | 2.7 / 1.3 / 0.56 | 5.0 / 2.9 / 1.3 | 5.4 / 2.0 / 0.71 |
| 1.6 | 4.0 / 2.5 / 1.5 | 5.9 / 4.3 / 2.6 | 6.7 / 3.5 / 1.9 |

**What the validation says.**
- `mdt_test` is roughly right. The predicted power is within 7 points of what was found in every
  cell but one (beta 0.5, 15 yr, 1 SD/decade: 9 points too cautious). It leans optimistic, by
  3–7 points in 11 of the 12 trend cells shown, so the reported detectable trend is somewhat too
  small. Treat it as a lower estimate.
- The test's detectable trend is 1.2–2 times the textbook value `mdt_known_beta`. That is the
  cost of not knowing beta and the nugget.
- At beta ≥ 1 and 20–40 yr, `mdt_beta_hi` is above `mdt_test`, so it is a cautious upper value
  there; at 10 yr it is below.
  At beta 0.5 it equals `mdt_known_beta`: the records there are fitted as mostly white noise,
  where beta hardly changes the slope's standard error.
- At beta 0.5, 1–39% of records with a trend reported `mdt_test = inf`: their power did not
  reach 80% within 15 standard errors. These are records where the null-restricted calibration
  explains the trend as a random walk (study 7). The share is under 5% in the other cells.
- Example: a trend-free 20-yr monthly record at beta 1 reports that it would detect a trend of
  about 2 SD per decade, and with 40 yr about 0.7 SD per decade.
- The first run of this validation had a units error in the power curve (the slopes added to
  the Monte Carlo series were not scaled by the fitted noise level). It went unnoticed because
  these simulated series have a scale near 1. It was found on a USGS record with log10 SD 0.14,
  where the power never rose. A unit test now checks that rescaling y rescales the detectable
  trends and leaves the power curve unchanged.


### 9. What would Mann–Kendall or Seasonal Kendall say about this record?

Study 1 shows that the classical tests report false trends in most persistent records. How often
depends on beta, the share of white noise, the sampling dates and the length. So no rule of
thumb answers it for a given record. `kendall_false_trend_rate(t, y)` answers it by simulation.
1. It fits `trend_test`'s model (REML, slope free).
2. At beta-hat and at points across the 95% beta interval, it draws trend-free series with the
   record's own dates, fitted mean and seasonal cycle, and fitted persistence and nugget.
3. It applies Mann–Kendall (MK, all samples in time order) and Seasonal Kendall (SK, 12 equal
   parts of the year) to each series.

It reports:
- the false-trend rate at 5%;
- a calibrated p-value for the record's own MK/SK statistic (the share of trend-free series
  with a statistic at least as extreme).

```python
from fgta_scaling import kendall_false_trend_rate
k = kendall_false_trend_rate(t_days, log_conc, random_state=0)
print(k.summary())
```

**Validation** (`kendall_validate.py`, `kendall_validate_100rep.*`). These are trend-free records
from the study 6 generator, which is not the fitted model: 100 per cell, `n_sim=400`. The table
compares the share of records where MK/SK reported a trend with the mean rate predicted from
each record alone.

| beta | record | MK found / predicted | SK found / predicted |
|---|---|---|---|
| 0.5 | 10 / 20 / 40 yr | 8 / 12%, 5 / 13%, 4 / 12% | 6 / 14%, 8 / 16%, 4 / 16% |
| 1.0 | 10 / 20 / 40 yr | 46 / 44%, 57 / 56%, 66 / 67% | 46 / 46%, 64 / 60%, 72 / 71% |
| 1.6 | 10 / 20 / 40 yr | 71 / 66%, 77 / 80%, 85 / 88% | 78 / 73%, 82 / 84%, 87 / 89% |

- At beta 1 and 1.6 the predicted rates match within 5 points.
- At beta 0.5 they are 5–12 points too high. These records' white noise is often fitted as
  weak persistence. The check then errs towards warning.
- The calibrated p-value at beta-hat is **not a valid trend test**: below 0.05 in 1–16% of
  these trend-free records (16% at beta 1.6, 10 yr). That is the plug-in problem of study 2.
  The largest calibrated p across the beta interval was below 0.05 in 0–2%: valid but
  conservative. For a decision use `trend_test`; this function says how much a classical
  result can be trusted.

**Twelve USGS nitrate records** (`usgs_kendall.py`, `usgs_kendall_20yr.csv`). These are the
records and 20-yr monthly windows of `fgta_trend_levers.md` part 3, log10 nitrate, with
`n_sim=2000`. The false-trend rate is given at beta-hat, with the range over the 95% beta
interval in brackets. SK calibrated p is at beta-hat, with its largest value over the interval.
The detectable trend is `mdt_test` in SD of the log10 series per decade.

| site | beta (95% interval) | MK p | MK false-trend rate | SK p | SK false-trend rate | SK calibrated p | `p_decision` | detectable trend |
|---|---|---|---|---|---|---|---|---|
| 01434025 | 1.70 (0.85–2.00) | 0.629 | 77% (42–84%) | 0.379 | 80% (46–85%) | 0.906 (≤ 0.94) | 0.960 | 3.5 |
| 01463500 | 0.80 (0.60–1.35) | <0.001 | 44% (19–65%) | <0.001 | 45% (22–66%) | 0.016 (≤ 0.17) | 0.040 | 1.0 |
| 01646580 | 1.05 (0.90–1.45) | 0.036 | 60% (47–78%) | 0.426 | 63% (50–78%) | 0.836 (≤ 0.91) | 0.394 | 1.8 |
| 04193500 | 1.00 (0.75–1.30) | 0.569 | 58% (32–74%) | 0.468 | 61% (36–76%) | 0.840 (≤ 0.90) | 0.966 | 1.7 |
| 05465500 | 1.40 (1.20–1.60) | 0.872 | 79% (68–85%) | 0.610 | 81% (71–85%) | 0.943 (≤ 0.96) | 0.802 | 3.6 |
| 06805500 | 1.00 (0.40–2.00) | 0.010 | 34% (4–71%) | 0.002 | 38% (9–71%) | 0.174 (≤ 0.57) | 0.388 | 1.5 |
| 06934500 | 0.90 (0.70–1.50) | 0.113 | 50% (26–69%) | 0.057 | 51% (29–69%) | 0.526 (≤ 0.70) | 0.540 | 1.4 |
| 07022000 | 1.20 (1.05–1.50) | 0.199 | 68% (55–80%) | 0.508 | 73% (63–81%) | 0.899 (≤ 0.93) | 0.484 | 2.1 |
| 07373420 | 1.20 (1.05–1.45) | 0.481 | 71% (57–80%) | 0.030 | 72% (60–79%) | 0.692 (≤ 0.78) | 0.728 | 2.2 |
| 08313000 | 0.80 (0.65–2.00) | 0.005 | 47% (26–81%) | <0.001 | 48% (28–81%) | 0.169 (≤ 0.66) | 0.136 | 1.2 |
| 11447650 | 0.95 (0.75–1.35) | 0.064 | 50% (26–65%) | 0.005 | 57% (36–69%) | 0.412 (≤ 0.56) | 0.258 | 1.5 |
| 14211720 | 0.90 (0.70–2.00) | 0.153 | 30% (12–75%) | 0.017 | 49% (29–83%) | 0.393 (≤ 0.79) | 0.348 | 0.9 |

- On trend-free series like these, MK reports a trend 30–79% of the time (median 54%) and SK
  38–81% (median 59%).
- SK calls 6 of the 12 records significant and MK 4. After calibration at beta-hat one remains
  (01463500), which is also the only one `p_decision` finds. None stays below 0.05 across its
  beta interval.
- With 20 yr of monthly data these records could detect a trend of 0.9–3.6 SD per decade
  (median 1.6).

### 10. The ceiling: how much power can any valid test have?

The power in study 6 is low for persistent records. Is that the method, or the data? Elliott,
Müller & Watson (2015, *Econometrica* 83, 771–811, Lemma 1) give a way to answer it.
- Take any weighting Λ of the null hypotheses: no trend, with any beta in [0, 2], any nugget
  fraction and any scale.
- The most powerful test of the Λ-averaged null against the trend has power at least that of
  every test whose false-trend rate is at most 5% at every one of those nulls.
- With Λ close to "least favourable", this upper bound is nearly tight. The same Λ also gives an
  actual test that shows how much of the bound is reachable.

**Setup** (`emw_ceiling.py`; `emw_worlds.csv`, `emw_ceiling.csv`, `emw_ours.csv.gz`).
- The worlds are `trend_test`'s own model, matched to the study 6 cells. The nugget fraction and
  scale are the medians of the REML fit at the true beta on 40 trend-free records of the cell.
  The trend is 0.5 or 1 SD per decade, and there is one sampling design per length.
- Tests that do not depend on the units of y are considered; `trend_test` is one.
- Null grid: beta 0–2 in steps of 0.1 × 16 nugget fractions from 0.0001 to 0.999.
- 200 null draws per grid point (importance sampling) and 12,000 draws under the trend.
- The oracle is the GLS t-test at the true beta and nugget.
- The ceiling reported is the smaller of the bound and the oracle (the oracle is itself a bound).

**Results** (`emw_summary.txt`). Power in % for `p < 0.05`, 200 records per cell for
`trend_test` (Monte Carlo SE 2–3.5 points). Each cell: **ceiling** / `p_decision` (oracle).

| beta | rate (SD/decade) | 10 yr | 20 yr | 40 yr |
|---|---|---|---|---|
| 0.5 | 0.5 | **11** / 10.5 (32) | **42** / 43 (98) | **99.5** / 78 (100) |
| 0.5 | 1.0 | **27** / 32.5 (84) | **94.5** / 70.5 (100) | **100** / 93.5 (100) |
| 1.0 | 0.5 | **7** / 10 (9) | **15** / 15 (24) | **57** / 47.5 (72) |
| 1.0 | 1.0 | **13** / 11.5 (23) | **36.5** / 33.5 (71) | **94** / 90 (100) |
| 1.6 | 0.5 | **6** / 4.5 (6.5) | **9** / 10 (9) | **15** / 11 (16) |
| 1.6 | 1.0 | **8** / 9 (11) | **20** / 15.5 (21) | **35** / 32 (48) |

These are model worlds, not the spectral synthesis of study 6, so the `p_decision` figures
differ somewhat from study 6's.

**What limits every valid test.** The weighting Λ found by the EMW iteration (the "least
favourable" nulls) shows which trend-free worlds a valid test must not mistake for a trend:
- **beta 0.5: a random walk hidden in white noise.** All the weight is on beta 2 with 61–97%
  white noise. In the beta 0.5 worlds the fitted nugget fraction is 0.94–1.0, and a trend in
  such a record looks like a random walk that the noise hides. A higher cap can only lower the
  ceiling (a larger null set); a lower one raises it (below).
- **beta 1: somewhat stronger persistence than the truth** (beta 1.1–1.8, 35–61% white noise).
- **beta 1.6: worlds close to the truth** (beta 1.5–1.9, 6–16% white noise). Here the ceiling
  is within 3 points of the oracle except for 1 SD/decade at 40 yr (35% against 48%): not
  knowing beta costs little, because the trend itself is hard to see.

**The cap matters for weak persistence only.** With beta capped at 1.5 instead of 2:
- beta 0.5: 13 / 58 / 100% at 10 / 20 / 40 yr for 0.5 SD/decade (cap 2: 11 / 42 / 99.5), and
  38 / 99 / 100% for 1 SD/decade (cap 2: 27 / 94.5 / 100);
- beta 1: within 4 points of cap 2.

The cap is an assumption about the constituent, not something the record can check (study 7).

**How close `trend_test` comes.**
- **beta 1 and 1.6: within 0–10 points of the ceiling** (largest gap 9.5 points, beta 1,
  0.5 SD/decade, 40 yr). The low power of study 6 at these betas is the data, not the method: at
  beta 1 with 20 yr of monthly data, no valid test detects a 1 SD/decade trend more than about
  37% of the time.
- **beta 0.5 at 20–40 yr: up to 24 points below the ceiling** (70.5% against 94.5% for
  1 SD/decade at 20 yr; 78% against 99.5% for 0.5 SD/decade at 40 yr). Here a valid test
  could have more power.
- **In a few cells `p_decision` is above the ceiling** (beta 0.5, 1 SD/decade, 10 yr: 32.5%
  against 27%; beta 1, 0.5 SD/decade, 10 yr: 10% against 7%). Part of that is Monte Carlo noise,
  but a valid test cannot beat the ceiling, and `p_decision` is not valid everywhere:

**False trends at the least favourable nulls** (trend-free records drawn at every point with
weight ≥ 0.15; 200 each):
- At most points: `p_decision` 2.5–8.5%.
- **A random walk (beta 2) hidden in 82–93% white noise: 10.5% (10 yr), 15–16% (20 yr) and 7.5%
  (40 yr).** `p_boot` reaches 21% there and `p_boot_null` 10.5%. The fitted beta is 0.75–1.6
  (median), so the null series drawn from the fit wander too little; in 21–40% of the 10–20-yr
  records the fitted nugget fraction is below 0.2, and the switch then picks `p_boot`.
- In the worlds matched to study 6 (no trend): `p_decision` 2–7.5%.
- The oracle t-test rejects 2.5–8% in the same records, so the Monte Carlo noise of these rates
  is about ±3 points.

**The EMW test itself.** Its power is within 1 point of the bound in every world, so the bound
is nearly tight. It is not a usable test as computed here: it is built for each world's own
beta, nugget and trend size, which a real record does not know, and it is checked for size only
at the grid points. Off the grid (300 midpoints, 200 draws each) it rejected 0.1–1.7% on
average, but single points reached 10–12% in the beta 1.6 worlds; a point at exactly 5% would
show up to about 11% by chance, so its size between grid points is uncertain and a usable
version needs a finer grid or a margin. It would also have to average over alternatives, and
would lose some power.

**What this says.**
- For typical and strong persistence, the low power of monthly records is a property of the
  data. No valid test can do more than about 10 points better than `trend_test`.
- For weak persistence a valid test could find more trends at 20–40 yr. `p_decision` mostly
  follows `p_boot_null` there (the switch fires in 57–67% of these records).
- `trend_test`'s false-trend rate is not bounded by 5% everywhere. The worst case found is a
  random walk hidden in mostly white noise (15–16% at 20 yr). For each world a test exists that
  is valid at every grid null and reaches the ceiling (the EMW test), so the leak is not forced
  by the data. A usable version is `uniform_trend_test` (study 11).

### 11. A test valid for every beta and nugget: `uniform_trend_test`

Study 10 showed that `p_decision` is not valid everywhere and that, for each world, a test exists
that is. `uniform_trend_test` is one such test that works for any record: it does not need to
know the world.

```python
from fgta_scaling import uniform_trend_test
r = uniform_trend_test(t_days, log_conc, random_state=0)       # beta capped at 2
print(r.summary())
r.p_value, r.beta_tipping, r.p_by_cap, r.slope_ci, r.mdt
```

**How it works** (details in the module docstring).
- **Scale-free.** It uses only the direction of the de-seasonalised record, so the units of y
  and the variance drop out. Under the model every density it needs is in closed form.
- **The alternative** is an average over trends of 0.5, 1 and 2 SD of the series per decade,
  beta uniform on [0, cap] and the nugget fraction uniform on [0, 1].
- **The null** is every beta in [0, cap] with every nugget fraction. The test weights the null
  worlds that are hardest to tell from a trend ("least favourable", Elliott, Müller & Watson
  2015). The weights are fitted by their iteration on 50,000 trend-free draws over 27 beta values
  × 16 nugget fractions.
- **Calibration** is on an independent bank of 50,000 draws over the same betas and 31 nugget
  fractions (the 16 and their midpoints). The critical value is the smallest one at which the
  false-trend rate is at most 5% at every one of these 837 points. The p-value is the largest
  over the points of the probability of a statistic at least as large as the record's.
- **Tipping point.** The same is done for caps 1.8, 1.6, …, 0.8. `beta_tipping` is the largest
  cap at which the trend is significant at that cap and at every lower cap tried.
- **Slope interval** by inverting the test: it holds for every beta up to the cap and every
  nugget. `mdt` is the smallest trend the test detects with 80% power at the fitted beta and
  nugget.
- Everything except the final statistic depends only on the sampling times and covariates, not
  on y.

**What did not work on the way** (each found by the simulations below, then fixed):
- **Fitting the weights and calibrating on the same draws:** the weights adapt to that bank's
  noise. The true false-trend rate reached 7.1–7.5% at single points of a 20-yr record. Hence
  the independent calibration bank.
- **Calibrating on the 16 nugget values only:** at 40 yr, beta 2 and little white noise
  (nugget 0.012–0.1), the rate was 4.2% at the 16 values and 5.4–6.2% between them (10,000
  series each). Long records tell neighbouring nugget values apart sharply. Hence the 31-value
  calibration grid.
- **Fitting the weights on 31 nugget values at every length:** valid, but it cost 3–11 points
  of power at 20 yr (beta 0.5, 0.5 SD/decade: 14% against 25%). Hence the weights are fitted on
  16 values. They are refitted on 31 only when the in-between points force the 16 below 4%. In
  these designs that happened at 40 yr, not at 10–20 yr.

**Validity** (`uniform_validate.py`, `uniform_summary.txt`). The records were drawn from the
test's own model, on study 10's sampling designs, with cap 2:
- **2,501 null points per length:** beta 0–2 in steps of 0.05 × 61 nugget fractions (the
  calibration grid and the points halfway between). 1,000 trend-free series at each; then the
  40 points with the highest rate re-run with 10,000 fresh series.

| record | mean rate | highest of 2,501 (1,000 series) | highest of the 40 re-run (10,000 series) |
|---|---|---|---|
| 10 yr | 2.6% | 5.7% | **5.0%** |
| 20 yr | 2.0% | 5.9% | **5.4%**; 4.7% with 40,000 more series |
| 40 yr | 1.1% | 4.7% | **3.9%** |

  The highest of 2,501 rates of 1,000 series each is expected to reach about 7% even if every
  true rate were 5%. The re-runs remove that selection effect except for the largest of 40
  (about +0.4 points), which is why the worst 20-yr point was run again.
- **The least favourable nulls of study 10** (where `p_decision` was tested, 10,000 series each):
  2.0–4.4%. A random walk hidden in 82–93% white noise gives 3.5–4.4% at 20 yr, where
  `p_decision` gave 15–16%.

**Power** in the worlds of study 10 (3 test constructions × 2,000 series per cell). Each cell:
**uniform test** / ceiling / `p_decision`, %:

| beta | SD/decade | 10 yr | 20 yr | 40 yr |
|---|---|---|---|---|
| 0.5 | 0.5 | **5.7** / 11 / 10.5 | **19.7** / 42 / 43 | **88.5** / 99.5 / 78 |
| 0.5 | 1.0 | **12** / 27 / 32.5 | **70.7** / 94.5 / 70.5 | **100** / 100 / 93.5 |
| 1.0 | 0.5 | **3.9** / 7 / 10 | **9.4** / 15 / 15 | **35.4** / 57 / 47.5 |
| 1.0 | 1.0 | **6.6** / 13 / 11.5 | **26.7** / 36.5 / 33.5 | **81.8** / 94 / 90 |
| 1.6 | 0.5 | **4.9** / 6 / 4.5 | **6.0** / 9 / 10 | **7.4** / 15 / 11 |
| 1.6 | 1.0 | **6.3** / 8 / 9 | **11.1** / 20 / 15.5 | **23.9** / 35 / 32 |

False trends in the same worlds without a trend: 0.3–4.1% (`p_decision` 2–7.5%).

**The construction is random.** The trend-free draws behind the weights and the critical value
are random, so two constructions (`random_state`) give slightly different tests:
- Power differed between the 3 constructions by 1 point (SD) in a typical cell, and by up to
  3 points at beta 0.5 (16–22% at 0.5 SD/decade, 20 yr).
- Each construction is valid.
- A record's p-value near 0.05 can move across 0.05 with the seed. Fix `random_state` before
  looking at the data, and report it.

**With the cap at 1.5** (`p_by_cap[1.5]`), in %:
- beta 0.5, 0.5 SD/decade: 10 / 48.8 / 99.8 at 10 / 20 / 40 yr. The ceiling at that cap is
  13 / 58 / 100.
- beta 0.5, 1 SD/decade: 27 / 96.7 / 100.
- beta 1, 1 SD/decade: 8.5 / 32.4 / 90.3. The ceiling is 13 / 38 / 97.

**How far from the best possible.**
- **Against the per-world ceilings: 0–24 points below.** The gaps are largest at beta 0.5 for
  20 yr (22–24 points) and beta 1 for 40 yr (12–21). Each ceiling belongs to a test built for
  that one world. One test for all worlds cannot reach every ceiling at once.
- **Against the bound for the test's own target (EMW Lemma 1):** the alternatives it averages
  over (`uniform_wap.py`, 8,000 draws, SE 0.3–0.6 points):

  | record | test | bound |
  |---|---|---|
  | 10 yr | 10.5% | 12.4% |
  | 20 yr | 30.1% | 32.5% |
  | 40 yr | 52.0% | 59.5% |

  With twice the draws, 40 yr gives 54.0% against 58.6%. The 40-yr gap is partly Monte Carlo
  noise in the weights, which more draws (`n_per_node`) reduce at the cost of time.
- **Against `p_decision`.**
  - **Ahead** for beta 0.5 at 40 yr: 88.5% against 78%, and 100% against 93.5%.
  - **Level** for beta 0.5 at 1 SD/decade, 20 yr.
  - **Behind** everywhere else:
    - by 0–7 points at beta 1 and 1.6 for 10–20 yr;
    - by 4–12 points at beta 1 and 1.6 for 40 yr;
    - by 5–23 points at beta 0.5 for 10–20 yr (12% against 32.5% at 1 SD/decade, 10 yr).

  Part of `p_decision`'s extra power is its invalidity: 15–16% false trends at the worst nulls.

**Warning signs.** Each cap has its own test, so p need not be monotone in the cap. A record that
is significant at one cap and clearly not at a lower one, or whose slope interval is empty, is
being rejected for something that is not a trend. `summary()` flags both (`diagnostics`
`cap_curve_consistent`, `ci_empty`). On one USGS nitrate record (04193500; skewness −1.2, 16% of
points beyond 3 MAD):
- p was 0.70 / 0.08 / 0.03 / 0.41 / 0.88 at caps 2 / 1.6 / 1.4 / 1.2 / 1.0, with a slope of
  −0.01 SD/decade;
- with `robust=True`, nothing was significant (smallest p 0.06).

The model is Gaussian. Skewed, outlier-prone records and `robust=True` are in study 12.

### 12. Real records: skewed noise, outliers and flow

`uniform_trend_test` assumes Gaussian noise. This study checks that on the 12 USGS nitrate
records, measures what departures cost, adds an outlier-resistant version that keeps the
guarantee (`robust=True`), and tests flow adjustment. Monthly data only, as in studies 3 and 9.

**The records are not Gaussian** (`usgs_nongaussian.py`, `usgs_nongaussian.csv`). Residuals of
the fitted model, compared with 400 series simulated from that same fitted Gaussian model through
the same pipeline:
- **Negative skewness in 10 of 12** (−0.7 to −3.3; p < 0.001). The outliers are low values:
  dips, consistent with dilution, not upward pulses.
- **Heavy tails in 11 of 12** (excess kurtosis 1.5–16). 0.5–3.7% of points lie beyond 3 SD.
- **Volatility clustering in only 4 of 12** (01646580, 04193500, 06805500, 11447650; mean
  autocorrelation of squared residuals 0.09–0.21). It is not a general feature.
- Time-reversal asymmetry of the differences in about 7 of 12, with both signs.
- Only the Mississippi record (07373420) looks Gaussian.

**What dips cost.** In simulation (`robust_validate.py contam`), dips were added to series from
the model: a share p of samples lowered by m(1 + |N(0,1)|) robust SDs of the month-to-month
change ("dips5" = 5% of samples, m = 4; "dips10" = 10%, m = 3; "spikes5" = 5% with random sign).
The plain test stays valid (at most 5.2% false trends), but **dips destroy its power**: they look
like white noise, and white noise hides trends. At beta 0.5 and 1 SD/decade, 20 yr: 73% with
Gaussian noise, 13% with dips at 5% of samples, 31% at 2%.

**`robust=True`.**
- Each point of the de-seasonalised series is compared with the median of its six nearest
  neighbours. Points more than 4 robust SDs away (twice that at the two ends) are replaced by
  that median.
- Detection runs in rounds: points flagged in one round are left out of their neighbours'
  medians in the next, and every point is checked again.
- **The calibration bank is treated the same way**: each trend-free draw is cleaned by the same
  rule before its statistic is computed. The importance weights are those of the draws
  themselves, so the false-trend rate at every node is at most alpha under the model, exactly
  as for the plain test.
- With Gaussian noise it changes 0.03–0.1 points per record. Replaced points are listed in
  `diagnostics["clipped_index"]`.

**Validity with Gaussian noise** (`robust_grid_L*.csv.gz`, `robust_refine_L*.csv`): beta 0–2
in steps of 0.1 × 61 nugget fractions, 1,000 series each; the 30 highest re-run with 10,000.

| record | mean | max | points > 5.5% | refined max |
|---|---|---|---|---|
| 10 yr | 2.7% | 5.2% | 0 | 5.0% |
| 20 yr | 2.1% | 5.5% | 0 | 4.9% |
| 40 yr | 1.1% | 4.1% | 0 | 4.3% |

**With dips** (`robust_contam_L*.csv`, 2,000 series per point). Dips are outside the model, so
here the false-trend rate is measured, not guaranteed. Largest rate over 9 trend-free worlds
(beta 0.5–2, nugget 0.0001–0.999):

| case | plain 10 / 20 / 40 yr | robust 10 / 20 / 40 yr |
|---|---|---|
| Gaussian | 3.8 / 5.0 / 3.9% | 3.9 / 4.8 / 4.4% |
| dips at 2% | 5.0 / 5.0 / 4.8% | 4.9 / 4.8 / 4.6% |
| dips at 5% | 4.0 / 5.2 / 3.4% | 3.6 / 4.8 / 4.8% |
| spikes at 5% | 4.1 / 4.8 / 3.7% | 4.8 / 4.4 / 5.0% |
| dips at 10% | 4.5 / 4.7 / 3.8% | 3.7 / 4.7 / **7.6%** |

The 7.6% is a random walk hidden in 82% white noise with 33 dips per 40-yr record. Dips at
10% of samples are beyond what the USGS records show (0.5–3.7% of points beyond 3 SD).

Power (trend 1 SD/decade unless stated), plain → robust:

| world | Gaussian | dips 2% | dips 5% | dips 10% |
|---|---|---|---|---|
| beta 0.5, 10 yr | 9 → 10% | 4 → 9% | 2 → 8% | 3 → 5% |
| beta 0.5, 20 yr | 73 → 73% | 31 → 72% | 13 → 64% | 11 → 43% |
| beta 0.5, 40 yr | 100 → 100% | 94 → 100% | 74 → 100% | 71 → 99% |
| beta 1, 20 yr | 27 → 27% | 14 → 30% | 9 → 30% | 7 → 23% |
| beta 1, 40 yr | 84 → 85% | 58 → 86% | 43 → 86% | 39 → 82% |
| beta 1, 0.5 SD/decade, 40 yr | 35 → 37% | 18 → 37% | 9 → 34% | 8 → 32% |
| beta 1.6, 40 yr | 26 → 28% | 23 → 26% | 18 → 23% | 19 → 23% |

With Gaussian noise the robust test loses nothing. With dips at 2–5% of samples it recovers
almost all the power the dips took. At beta 1.6 there was little to recover.

**What did not work.**
- A single round of median-of-neighbours detection missed dips hidden by a second dip nearby
  and pulled good points next to them down, "correcting" them into new dips. At 40 yr that gave
  7–9% false trends with dips at 5% of samples and 13.6% at 10%.
- Restoring the noise level at replaced points (random sign, resampled deviations) did not fix
  that; the iterated detection did.
- The earlier `robust=True` (now `robust="reject"`) removes points with `estimate_beta`'s
  leave-one-out rule before the test. That removal is not part of the calibration.

**Flow adjustment in simulation** (`flow_uniform.py`, `flow_uniform.csv.gz`; the setup of
study 3 with a 0.3 SD white nugget; 20 yr; about 21 records per cell, so each rate has an SE of
about 5–10 points). Trends and detectable trends (MDT) are in SD of the wandering per decade.
Rejections at 5%, without → with log flow as a covariate:

| cell | `p_decision` | uniform, cap 2 | uniform, cap 1.5 | median MDT, cap 2 |
|---|---|---|---|---|
| flow beta 1.6, residual 1.6, s 0.7, no trend | 0 → 0% | 0 → 0% | 0 → 0% | 4.1 → 3.0 |
| same, 0.5 SD/decade | 5 → 5% | 0 → 0% | 5 → 10% | |
| same, 1 SD/decade | 14 → 24% | 0 → 10% | 19 → 38% | |
| residual beta 1.0, 1 SD/decade | 14 → 67% | 0 → 43% | 19 → 76% | 3.6 → 1.6 |
| convex C–Q, 1 SD/decade | 14 → 52% | 10 → 43% | 10 → 43% | 3.5 → 2.6 |
| flow beta 0.5, 1 SD/decade | 14 → 24% | 14 → 14% | 24 → 29% | 2.9 → 2.5 |
| s 0.3, 1 SD/decade | 24 → 33% | 10 → 29% | 24 → 33% | 4.6 → 4.2 |
| flow trending 1 SD/decade, concentration only through flow (100 records) | 4 → 6% | 1 → 4% | 4 → 6% | 3.7 → 2.6 |

- In the six trend-free cells all three tests rejected 0–14% of records (at most 3 of 21; the
  binomial noise at 21 records), with or without flow.
- Flow adjustment helps most when flow carries the persistent wandering and what is left is less
  persistent (residual beta 1: 0% → 43% at cap 2). Then the smallest detectable trend halves.
- It does not help when flow wandering is short-term (flow beta 0.5), as in study 3.
- With flow trending, the flow-adjusted test asks a different question: is there a trend beyond
  what flow explains? Here there was none, and the flow-adjusted tests rejected 4–6% of 100
  records: the earlier 3 of 20 was noise. Without flow the flow-driven trend was rarely found
  (1–4%).

**The 12 USGS records** (`usgs_uniform.py`, `usgs_uniform.csv`; 20-yr windows, log10 nitrate;
plain, `robust=True`, and the old rejection `robust="reject"`):
- **No record has a trend at cap 2** with the robust test. The only p below 0.05 (04193500
  with flow, p = 0.038) comes with an empty slope interval and an inconsistent cap curve: the
  misfit warnings of study 11, not a trend. 04193500's cap curve stays inconsistent after
  cleaning (15 points replaced), so outliers are not its only departure from the model.
- **01463500** is closest: p = 0.061 (plain 0.051), significant if beta ≤ 0.8, slope +0.59
  SD/decade, 95% interval −0.10 to 1.20. Cleaning made its cap curve consistent.
- **The robust test treated 0–15 points per record** (0–8%), none on the Mississippi record.
- **Smallest detectable trend, plain → robust:** 05465500 5.2 → 1.9 SD/decade, 06805500 1.9 →
  1.1, 01646580 2.8 → 2.0, 06934500 2.5 → 1.8, 01434025 3.6 → 2.9. For 11447650 it rose, 2.0 →
  4.2: without its spikes the record is estimated as more persistent (beta 0.9 → 1.4), and the
  detectable trend at the fitted model is larger.
- **Flow** (on the months with a flow measurement) lowered the detectable trend at most sites
  (01646580 2.2 → 1.6, 04193500 2.0 → 1.6), but raised it at 05465500 (1.6 → 2.6).

**Two further checks on the records** (`usgs_transform.py`, `usgs_transform_diag.csv`,
`usgs_transform_sqrt.csv`):
- **Much of the skew comes from the log scale.** On the square-root scale most records'
  residuals are close to Gaussian (05465500: skewness −1.36 and kurtosis 6.4 on log10, 0.00 and
  0.4 on square root; 06934500: −3.3 and 16 against −0.5 and 2.3). The log scale stretches
  low values into dips. 01434025 and 11447650 stay heavy-tailed on every scale.
- **But the square-root scale gives no more power.** `robust=True` treated fewer points (0–5
  per record against 0–15 on log10), yet the smallest detectable trend was the same or larger
  than with log10 and `robust=True` (05465500: 2.7 against 1.9 SD/decade; 06805500: 1.9 against
  1.1), and no record became significant. Log10 with `robust=True` stays the choice. (A trend
  on the square-root scale is also a different quantity: absolute, not relative, change.)
- **Seasonal variance is not constant.** In 10 of 12 records the residual variance of the
  noisiest quarter is 4–20 times that of the quietest (p ≤ 0.04 against simulation from the
  fitted model, which has the same variance all year). The test does not use this. A model
  with a seasonal nugget could weight the quiet season more; it has not been built.

**Conclusions.**
- Use `robust=True`. It costs nothing when the noise is Gaussian, it keeps the guarantee under
  the model, and on records with dips at 2–5% of samples it recovers most of the power the dips
  remove, with at most 5% false trends in the cases tested.
- It does not handle dips at 10% of samples in 40-yr records dominated by white noise (7.6%).
- Unused so far: the seasonal pattern of the noise variance (a large effect in 10 of 12 records).
- Flow adjustment is worth trying when flow is persistent. Check `diagnostics["cap_curve_consistent"]`
  and `ci_empty` on every record: a significant p without a consistent cap curve is not a trend.

## Summary: what one record can and cannot tell you

1. **Never use Seasonal Kendall or OLS p-values on series with beta ≥ 1.** Most of their
   "significant trends" are wandering. `kendall_false_trend_rate` says how often MK and SK
   would report a false trend on a given record (study 9). On 12 USGS nitrate records it was
   30–81%.
2. **Decide with `uniform_trend_test(t, y, robust=True, random_state=<fixed>)`** (studies 11–12).
   - Its false-trend rate is at most 5% at every beta up to the cap (2) and every nugget, by
     construction under the model, checked by simulation between the grid points. With dips or
     spikes at 2–5% of samples it stayed at or below 5% in the cases tested; with dips at 10% of
     samples in 40-yr records dominated by white noise it reached 7.6%.
   - `robust=True` costs nothing with Gaussian noise and recovers most of the power that dips
     take from the plain test (beta 1, 1 SD/decade, 40 yr, dips at 5%: 43% to 86%).
   - Its power is 0–24 points below the per-world ceilings and below `p_decision` in many
     worlds, because it never trades validity for power.
   - Read `beta_tipping` and `p_by_cap` as a sensitivity analysis. Treat a significant p with
     `cap_curve_consistent` False or an empty slope interval as a misfit, not a trend.
3. **`trend_test(..., n_boot=499, robust=True)` and `p_decision`** gives more power in some
   worlds at the price of validity:
   - Its false-positive rate is 0–8% in most synthetic cases tested where the spectrum
     follows one power law out to the record length, including many dominated by white noise
     (studies 6–7). It is not bounded by 5% everywhere: 10.5–11% in the worst worlds of study 7,
     and 15–16% for a random walk hidden in 82–93% white noise in 20-yr records (study 10).
   - For beta 1 and 1.6 its power is within 0–10 points of the most any valid test could have;
     for beta 0.5 at 20–40 yr it is up to 24 points below (study 10).
   - **Beta is capped at 2 by default.** Without the cap, weakly persistent records lost about
     half their power: at beta 0.5 and 40 yr a 1 SD/decade trend was found 45% of the time,
     against 92% with the cap, and nothing else changed in the cases tested (study 7). The cap
     is an assumption the record cannot confirm. `summary()` flags records whose beta interval
     reaches it; if stronger persistence is plausible, pass a wider `beta_grid`.
   - If the spectrum steepens beyond about a year, the earlier `p_boot` gave 14–21% false trends
     at 12–20 yr, falling to 7% at 40 yr (study 6, run before the study 7 fix). Neither the
     record nor a two-slope model can detect that case.
4. **Report `slope_ci95`, `significant_up_to_beta` and `mdt_test`** (with `uniform_trend_test`:
   `slope_ci`, `beta_tipping` and `mdt`) together with `estimate_beta`'s interval. `mdt_test` is the smallest trend the record could have detected
   (study 8): "no significant trend" means little unless it is small compared with the trends
   that matter. If prior knowledge (longer nearby records, physics) says long-term persistence
   may be stronger than the record shows, read the p-value at that beta from `p_by_beta` (pass a
   wider `beta_grid` for beta above 2).
5. **Record length is the main lever, and it is slow** (study 6).
   - For beta about 1, a trend of 1 SD of natural variability per decade is detected 58% of the
     time with 30 yr of monthly data and 85% with 40 yr. With 10–20 yr it is 13–35%.
   - For beta about 0.5, the same trend is detected 39% of the time with 10 yr, 69% with 20 yr
     and 90% with 40 yr.
   - For beta about 1.6, even 40 yr gives about a third.
6. **Other sources of power** are information outside the record
   ([`fgta_trend_levers.md`](fgta_trend_levers.md)):
   - **Covariates that explain the long-term wandering** (`covariates=`). Discharge does this in
     study 3. Same-bottle constituents (chloride, conductance, silica) do it in principle, but on
     12 USGS records they left 90–96% of the trend-masking variance at the median, and 63% with
     discharge added. In simulation the power gain is much smaller than the variance removed,
     because the residual's persistence can no longer be determined. A covariate with a trend of
     its own creates false trends, and that cannot be checked from the data.
   - Data on the inputs that would cause a trend.
