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
| `p_boot_null` | The same, with the null series drawn from the fit with the slope fixed at 0. Valid in every case tested, with less power (study 7). |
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
- `trend_nugget_fix_200rep.*` (study 7).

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
- The power table is from a re-run after the study 7 fix: 100 replicates per cell, the same seeds
  as the first 100 of the original run (Monte Carlo SE about 2 points at 5% and 5 points at 50%).
  It is in `record_length_fixed_100rep.txt`. The original 200-replicate run of the earlier
  version is in `record_length_200rep.txt`.

**Power** as `p_decision` / `p_boot` (in brackets: oracle with beta known):

| beta | rate (SD/decade) | 10 yr | 15 yr | 20 yr | 30 yr | 40 yr |
|---|---|---|---|---|---|---|
| 0.5 | 0 (false trends) | 2 / 5% | 2 / 5% | 2 / 4% | 0 / 1% | 3 / 7% |
| 0.5 | 0.5 | 10 / 19% (22%) | 28 / 49% (65%) | 32 / 60% (92%) | 37 / 75% (100%) | 47 / 78% (100%) |
| 0.5 | 1.0 | 28 / 52% (75%) | 38 / 70% (100%) | 47 / 80% (100%) | 45 / 87% (100%) | 45 / 86% (100%) |
| 1.0 | 0 (false trends) | 3 / 4% | 3 / 3% | 4 / 4% | 3 / 3% | 3 / 3% |
| 1.0 | 0.5 | 3 / 6% (12%) | 6 / 10% (13%) | 9 / 11% (21%) | 26 / 28% (42%) | 47 / 52% (76%) |
| 1.0 | 1.0 | 9 / 13% (26%) | 17 / 20% (39%) | 33 / 36% (70%) | 57 / 73% (97%) | **83** / 88% (100%) |
| 1.6 | 0 (false trends) | 6 / 6% | 5 / 5% | 5 / 6% | 6 / 6% | 8 / 8% |
| 1.6 | 0.5 | 6 / 6% (8%) | 5 / 5% (8%) | 5 / 6% (6%) | 6 / 5% (10%) | 9 / 9% (16%) |
| 1.6 | 1.0 | 7 / 8% (16%) | 19 / 20% (20%) | 15 / 17% (27%) | 24 / 25% (35%) | 37 / 37% (39%) |

**Precision of beta itself** (median width of the 99% likelihood-ratio set; 2.9 means
undetermined):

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
  - `p_boot` detects 1 SD/decade 52–86% of the time; `p_decision` only 28–47%, and no better at
    40 yr than at 20 yr.
  - The reason: in 48–65% of these records the fitted nugget fraction is at least 0.2, although
    the white noise is small (SD 0.3 against a wandering SD of 1). At low beta, monthly samples cannot separate weak
    persistence from white noise. `p_decision` then uses `p_boot_null`, which has almost no power
    here: its null fit explains the trend as strong persistence.
  - The record cannot rule that explanation out: the beta set spans the whole grid even at 40 yr.
    This is the price of the protection added in study 7 (see there).
  - Beta itself is never determined, even at 40 yr. Both tests stay valid.
- **Typical stream solutes (beta about 1).**
  - 1 SD/decade: `p_decision` gives 57% at **30 yr** and 83% at **40 yr** (`p_boot` 73% and 88%).
    Below 20 yr the power is at most about a third.
  - 0.5 SD/decade: under 50% even at 40 yr.
  - The earlier version gave 72% and 94% at 30 and 40 yr (`record_length_200rep.txt`).
- **Strong persistence (beta about 1.6).** Even 40 yr gives only about a third power for
  1 SD/decade (the oracle gets 39%). Here a single record cannot separate trends of this size
  from wandering within decades. The study 7 fix changes nothing here.
- **Validity holds at every length.** False-trend rates are 0–8% with `p_decision`.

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
  synthetic cells. It reaches about 10% only in model worlds where 65–90% of the monthly
  variance is white noise.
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

**Validation** (`mdt_validate.py`): pending.

## Summary: what one record can and cannot tell you

1. **Never use Seasonal Kendall or OLS p-values on series with beta ≥ 1.** Most of their
   "significant trends" are wandering.
2. **Use `trend_test(..., n_boot=499, robust=True)` and decide on `p_decision`.**
   - Its false-positive rate is 0–8% in every synthetic case tested where the spectrum follows
     one power law out to the record length, including records dominated by white noise
     (studies 6–7).
   - **Beta is capped at 2 by default.** Without the cap, weakly persistent records lost about
     half their power: at beta 0.5 and 40 yr a 1 SD/decade trend was found 45% of the time,
     against 92% with the cap, and nothing else changed in the cases tested (study 7). The cap
     is an assumption the record cannot confirm. `summary()` flags records whose beta interval
     reaches it; if stronger persistence is plausible, pass a wider `beta_grid`.
   - If the spectrum steepens beyond about a year, the earlier `p_boot` gave 14–21% false trends
     at 12–20 yr, falling to 7% at 40 yr (study 6, run before the study 7 fix). Neither the
     record nor a two-slope model can detect that case.
3. **Report `slope_ci95`, `significant_up_to_beta` and `mdt_test`** together with
   `estimate_beta`'s interval. `mdt_test` is the smallest trend the record could have detected
   (study 8): "no significant trend" means little unless it is small compared with the trends
   that matter. If prior knowledge (longer nearby records, physics) says long-term persistence
   may be stronger than the record shows, read the p-value at that beta from `p_by_beta` (pass a
   wider `beta_grid` for beta above 2).
4. **Record length is the main lever, and it is slow** (study 6).
   - For beta about 1, a trend of 1 SD of natural variability per decade is detected 59% of the
     time with 30 yr of monthly data and 85% with 40 yr. With 10–20 yr it is 12–35%.
   - For beta about 0.5, the same trend is detected 39% of the time with 10 yr, 69% with 20 yr
     and 92% with 40 yr.
   - For beta about 1.6, even 40 yr gives about a third.
   - (Default capped grid, `p_decision`, 100 replicates; `beta_cap_100rep.txt`.)
5. **Other sources of power** are information outside the record
   ([`fgta_trend_levers.md`](fgta_trend_levers.md)):
   - **Covariates that explain the long-term wandering** (`covariates=`). Discharge does this in
     study 3. Same-bottle constituents (chloride, conductance, silica) do it in principle, but on
     12 USGS records they left 90–96% of the trend-masking variance at the median, and 63% with
     discharge added. In simulation the power gain is much smaller than the variance removed,
     because the residual's persistence can no longer be determined. A covariate with a trend of
     its own creates false trends, and that cannot be checked from the data.
   - Data on the inputs that would cause a trend.
