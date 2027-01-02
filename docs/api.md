# API reference

Everything below is imported from the top-level package:

```python
import fgta_wq as fw
```

**Conventions used throughout**

- **Times** are integer days since an epoch (default 1970-01-01). Sample times `t_days` need not be regular.
- **y** is log10 concentration for positive constituents, or natural units (for example dissolved oxygen).
- **Daily discharge** is given as `q_day` (integer days, same epoch) and `q` (values). Start it several years
  before the first sample.
- **Designs:**
  - `X`, `X0` are mean-model design matrices (n × k). They must include an intercept.
  - `x1` is the single column being tested.
- **Random numbers:** `rng` is a seed or a `numpy.random.Generator`.
- **`B`** is the number of bootstrap replicates. Use at least 499 for published p-values.
- **`**engine_kw`** passes options to `FractalEngine`.

How to use each tool, with worked examples, is in the [user guide](user_guide.md). What the outputs mean is in
[interpreting results](interpreting_results.md).

---

## One call for a whole record

### `site_report(t_days, y, q_day=None, q=None, *, censored=None, dl=None, storm=None, name="", what="", units="", log10=True, ...)`

Runs the standard analysis on one record. Each part is optional and switched off when its inputs are missing:
- persistence β;
- three trend tests (as measured, flow-adjusted, flow- and storage-adjusted), each with its detectable trend and
  verdict;
- the unknown-date step scan (experimental);
- flow-normalised concentration and flux change;
- flow memory and washout limits (washout experimental);
- the flow-independent share.

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `censored`, `dl` | None | True where the value is "< limit" (y holds the limit), and the limit at every sample. Censoring switches the trend tests to `censored_signal_test` |
| `storm` | None | mask of storm-targeted samples (β is also reported on routine samples only) |
| `alpha` | 0.05 | significance level of the verdicts; the trend intervals in the text and the table are (1 − `alpha`) intervals, so they agree with the verdicts (e.g. `alpha=0.10` gives 90% intervals) |
| `level` | 1 − `alpha` | level of every other interval in the report: β, flow-memory half-life, travel time and washout, flow-independent share (row column `level`) |
| `band_level` | 0.9 | level of the flow-normalised bands (row columns `fn_conc_lo90` etc.; the number in the name follows the level) |
| `step_level` | 0.90 | level of the step scan's date and size intervals |
| `power` | 0.8 | power of the detectable trend (row columns `{model}_mdt80`; the number in the name follows the power) |
| `margin_pct_per_decade` | 25.0 | "no change" margin for log10 records, % per decade |
| `margin_per_decade` | None | "no change" margin for natural-unit records, units per decade |
| `trend_flow` | "drift" | flow terms of the adjusted trend tests: "drift" (log Q, (log Q)², log Q × time), "plain" or "rich" |
| `rich` | True | richer flow terms for flow normalisation |
| `taus` | (90, 1095) | storage time scales in days |
| `B`, `B_scan`, `B_memory`, `B_bands` | 499, 199, 199, 200 | replicates for each part |
| `steps`, `flow_normalised`, `memory`, `washout`, `sources` | True, auto, True, True, False | switch parts on or off; set `washout=False` for quantities not delivered as inputs (DO) and `sources=True` for nutrients |
| `load_factor`, `flux_units` | 1.0, "flux" | concentration × discharge → flux, for example 2.446576 for mg/L × ft³/s → kg/day |
| `parts_fail_soft` | True | a failing part is recorded in `.errors` instead of stopping the report |
| `confidence_scale` | "lwp" | wording of the confidence in direction: "lwp" (Snelder et al. 2022; LWP-TRENDS), "lawa" (very likely > 0.90, likely > 0.67, otherwise indeterminate) or "ipcc" |
| `better` | None | "increase" or "decrease": the direction that is an improvement; the report then says improving / degrading |
| `primary` | None | the trend model that answers the question, chosen before looking: "storage" (the default with flow), "flow" or "measured" (the default, and the only choice, without flow). All three still run; the summary, figure and row mark the primary one |

Returns a **`SiteReport`**:

| Member | Meaning |
| :--- | :--- |
| `summary()` | the plain-English report |
| `figure(path=None, dpi=200)` | the nine-panel figure; returns the Matplotlib figure |
| `row()` | one flat dict of every number, for a table across sites |
| `trends` | dict `"raw"`, `"flow"`, `"sponge"` → `SignalTest` |
| `category(model)` | the verdict for one model |
| `primary` | key of the primary model: `"raw"`, `"flow"` or `"sponge"` |
| `steps` | dict `"step"`, `"beyond_trend"` → `StepScan` |
| `fn` | flow-normalised series and change (as `DecompositionBands.fn`) |
| `memory`, `sources` | `FlowMemory` and `LoadApportionment` (None when not run) |
| `ttd`, `washout` | dicts of `TTDProfile` and `WashoutEnvelope` by scenario |
| `beta`, `beta_routine` | `FitResult` of the flow-adjusted model, and of routine samples only |
| `errors` | the parts that failed, with their messages |

### `default_limits(t_days, y, censored)`

Returns a reporting limit at every sample when only the censored values carry one. Each sample gets the limit of
the nearest censored sample in time, lowered to any reported value below it.

---

## Persistence and the noise model

### `estimate_beta(t_days, y, X, nugget_prior=None, **engine_kw) -> FitResult`

Fits the 1/f^β + nugget noise model by REML for a given mean design `X`.

`nugget_prior=(variance, log_sd)` is an optional log-normal prior on the nugget variance, for example from field
duplicates.

**`FitResult`** fields:

| Field | Meaning |
| :--- | :--- |
| `beta` | posterior-median β |
| `beta_ci95` | 95% profile-likelihood interval for β (cut χ²₁(0.95)/2) |
| `beta_ci(level)` | the profile-likelihood interval at any level |
| `beta_post_ci90`, `beta_post_ci(level)` | central posterior interval (0.90, or any level) |
| `beta_map` | most probable β |
| `nugget_fraction` | share of variance that is white noise |
| `sigma2`, `eta` | scale of the 1/f part and the nugget-to-signal ratio |
| `theta`, `cov_theta` | GLS coefficients of `X` and their covariance |
| `beta_at_bound` | True when β sits at the edge of its grid |
| `noise_shape` | the noise shape chosen, when `noise="robust"` |

### `FractalEngine(t_days, y, X0, X1=None, betas=BETA_GRID_DEFAULT, M=M_DEFAULT, nugget_frac_prior=(1.2, 3.0), noise="powerlaw", ...)`

The model engine that every function above builds on. It precomputes the eigendecompositions for a set of sample
times and a design. Reuse one engine for many fits on the same design.

- Its main method is `fit()`, which returns a `FitResult`. `X1` is an optional column to test, as in
  `signal_test`.
- `noise="robust"` adds non-power-law noise shapes: broken power laws and two linear stores.

### `simulate_daily(beta, n_days, rng, M=65536)` and `acf_row(beta, M=65536)`

- `simulate_daily` draws a daily 1/f^β series.
- `acf_row` returns the model autocovariance by lag in days.

Both are useful for simulation checks.

---

## Trend and change tests

### `signal_test(t_days, y, X0, x1, B=499, rng=None, null="h1", **engine_kw) -> SignalTest`

Calibrated test that the coefficient of `x1` is zero, with nuisance design `X0`. `x1` can be a trend, a
known-date step or a driver.

- **Statistic:** the posterior-averaged GLS t.
- **Null distribution:** a parametric bootstrap that re-estimates β and the nugget on every replicate.
- **Interval:** the test inverted: the coefficients it does not reject (estimate ± bootstrap critical value ×
  SE). It excludes 0 exactly when `p_boot` ≤ 1 − level, and needs no extra simulation.
- `null="h1post"` draws the noise parameters from their posterior. Use it with `noise="robust"`.

**`SignalTest`** fields:

| Field | Meaning |
| :--- | :--- |
| `estimate`, `se` | coefficient of `x1` and its standard error |
| `p_boot` | two-sided parametric-bootstrap p-value (null simulated at the record's fitted noise; level checked in validation §2, §13) |
| `p_plugin` | plug-in p-value (t against a t distribution), for reference only |
| `ci95` | 95% confidence interval (any other level: `ci(level)`) |
| `p_increase` | bootstrap confidence that the coefficient is positive: the share of null replicates below the observed t, counted the same way for rises and falls (methods §4) |
| `p_direction`, `category` | confidence in the estimated direction, C = max(`p_increase`, 1 − `p_increase`), and its wording on the default scale ("Highly likely" …) |
| `fit_h1` | the `FitResult` of the model that includes `x1` |

**`SignalTest`** methods:

| Method | Returns |
| :--- | :--- |
| `ci(level)` | interval at any level, e.g. `ci(0.90)`: the coefficients the test does not reject at 1 − `level`. It needs B ≥ 1/(1 − `level`) − 1 (199 for 99.5%); otherwise it raises an error |
| `power(theta, alpha=0.05)` | probability of detecting a true coefficient `theta` |
| `mdt(power=0.8, alpha=0.05, direction="both")` | smallest detectable coefficient |
| `equivalence(margin, alpha=0.05)` | True if the change is shown to lie inside ±margin (TOST) |
| `statement(margin, alpha, power, scale, units)` | one-line verdict: change detected / no change larger than the margin / inconclusive |
| `summary(units)` | short text summary |

### `sen_slope(x, y, seasons=None) -> float`

The Sen slope of `y` on `x` (median of the pairwise slopes, pairs with equal `x` skipped), or with `seasons` (one
label per value, e.g. `fgta_wq.sen.months(t)`) the seasonal Sen slope (pairs within a season). The same slope as
MannKS / LWP-TRENDS for data without non-detects. A descriptive number: no test is attached (see
docs/methods.md, "The Sen slope").

### `censored_sen_slope(x, y, censored, seasons=None, method="ats", log10=True) -> float`

The Sen slope of a record with non-detects (`censored` True where "< limit"; `y` holds the limit there), plain or
seasonal. `method="ats"`: the Akritas–Theil–Sen slope (as NADA `cenken` and MannKS). `method="lwp"`: the LWP-TRENDS
rule, a "<" value at half its limit and undetermined pairs as zero (as MannKS `sens_slope_method="lwp"`); with
`log10=True`, `y` is log10 of the measured value, so half the limit is the limit + log10(0.5). Both equal
`sen_slope` when nothing is censored. Descriptive, no test.

### `monthly_signal_test(t_days, y, X0, x1, origin="1970-01-01", min_days=15, B=499, rng=None, **engine_kw) -> SignalTest`

`signal_test` on calendar-month means of a daily (sensor) record, for records of 5 years or more.

- `t_days` are distinct day numbers, with day 0 on the date `origin`. `y`, `X0` and `x1` are daily values.
- Months with values on at least `min_days` days are kept. `y`, `X0` and `x1` are averaged over each one.
- The noise is the daily model averaged over the same days: `FractalEngine(support=..., support_X0=...)`.
- Validated with `min_days=15` (validation §19): the test, and β with its 95% interval (`fit_h1.beta`,
  `fit_h1.beta_ci95`) as the slope at periods of about two months and longer.

`FractalEngine(..., support=list_of_day_arrays, support_X0=daily_design)`: observations that are means over sets of
days (power-law noise only). `decompose`, `decompose_bands` and the monitoring-design functions do not accept it.

### `censored_signal_test(t_days, y, censored, dl, X0, x1, B=499, rng=None, **engine_kw) -> SignalTest`

The same test for left-censored data:
1. Non-detects are imputed by kriging.
2. Every bootstrap replicate is censored at the record's own reporting limits.
3. Each replicate is re-imputed before it is refitted.

### `impute_censored(t_days, y, censored, dl, X, engine=None, **engine_kw)`

Kriging imputation. Each non-detect becomes its conditional mean given that it lies below its limit.

### Test columns

| Function | Column |
| :--- | :--- |
| `trend_column(t_days)` | centred time in years: coefficient = slope per year |
| `step_column(t_days, t0)` | 0 before day t0, 1 after |
| `ramp_column(t_days, t0, t1=None)` | years since t0, capped at t1 |
| `driver_column(driver_day, driver_value, t_days, lag_days=0, smooth_days=None)` | an external driver series mapped to the sample dates, standardised |
| `cq_drift(t_days, logq)` | log Q × time: gradual change of the concentration–flow slope |
| `cq_step(t_days, logq, t0)` | log Q × step at t0. Returns `(x1, nuisance)`; add `nuisance` to X0 |
| `pct_per_decade(slope)` | converts a log10 slope per year to % per decade |
| `confidence_category(p_dir, scale="lwp")` | the wording for a confidence in direction; scales in `CONFIDENCE_SCALES` ("lwp": highly likely > 0.95, very likely > 0.90, likely > 0.67; "lawa": very likely > 0.90, likely > 0.67, indeterminate; "ipcc") |

### `bend_test(t_days, y, X0, t0, B=499, rng=None, min_share=0.25, **engine_kw) -> BendTest`

Two straight lines that meet at `t0`, a date from outside the record or fixed before looking. `X0` has the intercept, season and flow terms and
**no trend column**. `.recent` is the slope since `t0` and `.bend` the change of slope, both `SignalTest` results (`.ci(level)`, `.p_boot`), and
`.summary(level=0.95)` prints both. `min_share`: warn if `t0` leaves less than this share of the record on one side. Report `.recent` whether or not the bend is
significant ([user guide §7](user_guide.md#a-trend-that-changed-at-a-known-date), [validation §20](validation.md#a-trend-with-a-bend)).

### `change_tests(t_days, y, X0, signals, B=499, rng=None, **engine_kw) -> ChangeTable`

Runs several pre-specified tests on one record, sharing the expensive parts.

- `signals` is a dict mapping a name to either `x1` or `(x1, extra nuisance columns)`.
- `ChangeTable[name]` is the `SignalTest` of that signal (`results` holds them in the order of `names`);
  `table(units, level=0.95)` formats them, with the `level` interval of each.

### `step_against_rivers(river, others, t0, name="river", alpha=0.05, B=199, rng=None, min_rivers=19, min_side=24, min_years=3, end_gap=365.25) -> RiverComparison`

*Experimental.* Did the river change more at the known date t0 than comparable rivers did? How to choose the comparison
rivers: [user guide §7](user_guide.md#did-it-change-more-than-other-rivers); evidence and limits:
[validation §6](validation.md#a-change-judged-against-comparison-rivers).

- `river` is `(t_days, y)` or `(t_days, y, flow columns)`; `others` is a dict of the same, by name. The season, a
  trend and the step are added for you.
- `alpha` is the level of the verdict. It needs at least 1/α − 1 comparison rivers.
- `min_rivers`, `min_side`, `min_years` and `end_gap` are the smallest inputs accepted: comparison rivers, samples and
  different years on each side of t0, and how many days short of the river's ends a record may stop. The defaults
  are what was tested.
- `RiverComparison` has `p`, `change` (the river's step minus the others' mean step), `percent` (the same in %, for
  log10 data), `own_change`, `others_change`, `phi`, each river's `steps`, `sds` and `stand_out`, `own_test` (the
  `SignalTest` of the river alone) and `summary(log10=True)`. There is no interval: the version that gave one failed
  its test.

### `step_scan(t_days, y, X0, B=499, rng=None, trim=0.15, null="h0post", ci=True, level=0.9, engine=None, **engine_kw) -> StepScan`

Looks for one level step at an unknown date. Its p-value accounts for searching every date. *Experimental*: the date
and size intervals are too narrow on real records (validation §14, §18). `engine`: a `FractalEngine` already built
for the same `t_days`, `y` and `X0` (for example by the trend test on that design) is reused, with identical
results and without repeating its eigendecompositions.

**`StepScan`** fields:

| Field | Meaning |
| :--- | :--- |
| `day` | the most likely step date |
| `size`, `se` | step size and its standard error |
| `p_boot` | bootstrap p-value (level checked in validation §7) |
| `day_ci`, `size_ci` | intervals at `level` |
| `t_profile` | the t statistic at every candidate date |

`summary(units, epoch="1970-01-01")` formats the result (`epoch`: the date of day 0 of the day numbers).

### `regional_test(sites, B=499, rng=None, rho="exchangeable", **kw) -> RegionalResult`

A pooled test of one common signal across sites whose noise is correlated, because they share weather.

`sites` is a dict mapping a site name to a tuple `(t_days, y, X0, x1)`. All sites must use the same epoch, so
that their noise is simulated on one calendar.

**`RegionalResult`** fields:

| Field | Meaning |
| :--- | :--- |
| `common` | `PooledEstimate` under a common-effect model |
| `random` | `PooledEstimate` under a random-effects model |
| `naive` | the uncalibrated meta-analysis, for reference |

Each `PooledEstimate` has `estimate`, `se`, `p`, `ci95` and `ci(level)` for any other level (the test inverted, as
`SignalTest.ci`; normal-theory for `naive`). `common.seed_sd` is the SD of the common estimate over random seeds,
and `draws_needed(seed_error=0.05)` gives the B that brings it to `seed_error` standard errors. `beta_mu_ci(level)` and `beta_pooled_ci(level)` give the regional β
interval and each site's pooled-β interval at any level (`beta_mu_ci95` and `SiteRow.beta_pooled_ci90` are the
0.95 and 0.90 ones).
| `sites` | per-site results |
| `rho` | estimated coherence between sites |
| `beta_mu`, `beta_tau` | pooled β and its spread across sites |
| `direction` | `AggregateDirection`: the modal direction of the site estimates and the share of sites in it; also Snelder et al.'s C_T (joint-draw, independent and Douglas-corrected versions), which is **not calibrated when sites share noise** and is not printed (validation §8) |

`table(units, level=0.95, seed_error=0.05)` formats the result at the chosen level, with the error from the random
draws and the B that `draws_needed(seed_error)` gives. `simulate_joint_noise(...)` draws correlated noise for simulation checks.

`aggregate_direction(p_increase, rho=None) -> (direction, T_hat, C_T)` is Snelder, Fraser and Whitehead's (2022)
formula for the confidence that most sites change in the modal direction, from site confidences that the change
is upward (`SiteRow.p_increase`, or any other source), with the Douglas et al. (2000) correction when `rho` is
given. It is provided to reproduce and compare existing assessments: in simulation it is overconfident whenever
site confidences ignore persistence or sites share noise (validation §8).

---

### `compare_sites(a, b, B=199, rng=None, names=("A", "B"), memory=True, B_memory=99, design=None, alpha=0.05, trend=True, trend_model=None, log10=True) -> SiteComparison`

Compares two sites that measure the same variable. `a` and `b` are dicts with `t_days`, `y` (log10 concentration)
and, for the flow and memory comparisons, `q_day` and `q` (daily discharge, starting years before the samples).
`alpha` is the level of every test and of each site's store detection; every interval is at 1 − `alpha`.
Validation: [§22](validation.md#22-comparing-two-sites).

| Member of `SiteComparison` | Meaning |
| :--- | :--- |
| `flow` | `FlowDifference`: `elasticity` and `elasticity_sd` at each site, `delta` (A − B), `delta_ci`, `p_value`, `interval(level)`, `variance_share` (descriptive) |
| `memory` | `MemoryDifference`: each site's `FlowMemory`, `tested` (both sites show a store), `p_value` |
| `persistence` | `PersistenceSideBySide`: each site's `beta` and `beta_ci`, `interval(level)`. **Not a test**: the test of a difference in β failed its validation |
| `trend` | `TrendSideBySide` (with `trend=True`, when the records share at least 10 sampled calendar years; else `None`): each site's `trend` per year over the common period, `trend_ci`, `p_value` (its own bootstrap test), `model`, `period`, `interval(level)`. `trend_model` is `"measured"`, `"flow"` or `"storage"` (default `"storage"` with flow, as `site_report`, else `"measured"`). **Not a test**: the test of a difference in trend failed its validation |
| `statement()` | plain-language summary |

## Monitoring design

### `detectable_trend(t_days, noise, X0=None, power=0.8, alpha=0.05, calibrate=False, n_records=100, B=199, log10=True, rng=None, **engine_kw) -> DesignResult`

The smallest linear trend a record sampled on the planned days `t_days` would detect, under the noise model
`noise`. `X0` defaults to an intercept and 2 seasonal harmonics. To plan the extension of a record, pass its existing
and planned days together.

**`DesignResult`** fields and methods:

| Field | Meaning |
| :--- | :--- |
| `mdt_exact` | detectable trend (per year) with the noise known exactly: instant, but too optimistic |
| `mdt_calibrated` | (`calibrate=True`) the trend the real test detects with the given power on records simulated on the planned days |
| `mdt_reported`, `mdt_reported_range` | median and 25–75% range of what single simulated records report as their own detectable trend |
| `mdt` | `mdt_calibrated` if computed, else `mdt_exact` |
| `n`, `years`, `se_exact` | number of samples, span, exact standard error of the trend |

`pct_per_decade("down")` / `pct_per_decade("up")` convert `mdt` to % per decade (log10 data); `summary()` gives one
line.

### `NoiseModel(beta, white_share, sd_year)`, `NoiseModel.from_record(t_days, y, X0)`, `NoiseModel.from_fit(fit, t_days, X0)`

The noise of a 1/f^β process plus white scatter around the mean model: `sd_year` is its standard deviation within
one year (data units), `white_share` the part of that variance that is white. Both are the same for any record
length, so plans of different lengths compare on one scale. `from_record` estimates them from an existing record
(its nuisance design `X0`, without the trend) at the REML optimum of a fit with a trend column: the noise the trend
test simulates its null from. `from_fit` does the same from a `FitResult` you already have (for example
`signal_test(...).fit_h1`).

### `sampling_days(years, per_year, start_day=0, jitter_days=0, missing=0, rng=None)`, `compare_designs(plans, noise, **kw)`

Integer sample days of a regular schedule, with optional jitter and a share of samples missing at random; and
`detectable_trend` for a dict of plans `{name: days}`.

### `fgta_wq.fixcheck` (experimental)

Could a fix at a discharge be seen in the river? Imported by name (`from fgta_wq import fixcheck`), because it needs
pandas. Also runs as `python -m fgta_wq.fixcheck samples.csv --years 4 --out result.csv`. How to use it:
[user guide §5](user_guide.md#before-an-upgrade-could-a-fix-be-seen); what the verdicts and columns mean:
[interpreting results §11](interpreting_results.md#11-before-an-upgrade-fixcheck).

| Function | Gives |
| :--- | :--- |
| `check(date, upstream, downstream, years=4, years_before=8, per_year=12, higher_is_better=False, power=0.8, B=499, find_years=True, alpha=0.05, level=0.95, margin=1.26, max_at_limit=0.30, min_months=36, horizons=(2, 4, 6, 8, 10), limit_quantile=0.95)` | `alpha` and `power`: the planned step test; `level`: the ratio interval; `margin`: the validated multiplier of the planned fall (§20; another value leaves the validated setting); `max_at_limit`, `min_months`: when it answers "can't tell"; `horizons`: waits searched (years); `limit_quantile`: which quantile of the reported limits is the usual highest limit. Returns a dict for one discharge and indicator: `verdict`, `ratio` (downstream / upstream, or the reverse where higher is better, with `ratio_low` and `ratio_high`), `whole_effect` and `need` (% falls), `share_needed`, `years_for_whole`, `months`, `last`, `at_limit` |
| `check_table(samples, workers=1, **kw)` | the same for every pair and indicator of a table with columns `pair, indicator, date, upstream, downstream`. With `workers` above 1, call it under `if __name__ == "__main__":` |
| `from_lawa(df, pairs)` | that table from LAWA download rows; `pairs` is `{name: (upstream LAWASiteID, downstream LAWASiteID)}` |
| `monthly_pairs(date, upstream, downstream)` | same-day pairs, one a month: `day`, `t`, `up`, `down` (log10), `at_limit` |
| `smallest_fall(t_before, y_before, t_after, power=0.8, alpha=0.05, B=499, seed=1)` | the step (log10) that `signal_test` finds with that power on the planned days, from the noise of the existing record; without the margin |
| `step_test(t, y, start_day, B=499, seed=1)` | the test to run afterwards: a `SignalTest` of a step at `start_day` |

`MARGIN` (1.26) multiplies the fall on the log scale. It was set on real records (validation §20).

---

## Decomposition, prediction, bands and loads

### `flow_features(q_day, q, sample_day, taus=(90, 1095), quadratic=True, season_interaction=False, cubic=False, cq_drift=False, rich=False) -> dict`

Builds flow covariates. The dict holds:

| Key | Contents |
| :--- | :--- |
| `"flow"`, `"flow_names"` | same-day log Q terms at the samples, and their names |
| `"sponge"`, `"sponge_names"` | storage terms (exponentially weighted past log Q at each time scale in `taus`) and their names |
| `"flow_daily"`, `"sponge_daily"`, `"day"` | the same terms on every day of the flow record, and the days |
| `"burn_in_years"`, `"init_weight"` | flow record before the first sample, and how much its start still weighs there |

`rich=True` adds the cubic, seasonal and drift terms.

`ewma(x, tau_days)` is the storage filter on its own. `harmonics(t_days, n=2)` gives the seasonal columns.

### `decompose(t_days, y, blocks=None, n_harmonics=2, trend=True, daily=None, **engine_kw) -> Decomposition`

Splits y into additive parts: level, season, each covariate block, trend, the slow 1/f part and noise.

- `blocks` is an ordered dict mapping a name to a covariate matrix, for example
  `{"flow": f["flow"], "sponge": f["sponge"]}`.
- `daily={"day": days, name: matrix, ...}` also returns a daily reconstruction.

**`Decomposition`** fields:

| Field | Meaning |
| :--- | :--- |
| `components` | each part at the sample times |
| `component_se` | its standard error |
| `variance_share` | each part's share of the variance |
| `daily` | the daily reconstruction, if requested |

`table()` formats the result.

### `decompose_bands(t_days, y, blocks, daily, B=200, q=None, load_factor=1.0, flow_normalise=(), fn_window=None, ...) -> DecompositionBands`

Posterior bands, from conditional simulation, for:
- every daily component;
- daily concentration;
- daily and annual loads, when `q` is given. The load bands are experimental: too narrow against sensor-measured
  loads (validation §19).

Flow normalisation:
- `flow_normalise=("flow", "sponge")` adds flow-normalised concentration and flux by water year. It needs `q`
  and `block_names`, for example `{"flow": f["flow_names"], "sponge": f["sponge_names"]}`.
- `fn_window=k` uses a moving window of 2k+1 years of flows (for changing flow regimes).

Levels: `band_levels=(0.5, 0.9, 0.95)` are the central bands stored (any others need `keep_draws=True`);
`coef_level=0.95` is the level of the coefficient intervals in `.coef`.

**`DecompositionBands`** fields and methods:

| Member | Meaning |
| :--- | :--- |
| `band(name, level=0.9)` | lower and upper daily band of one quantity: 50%, 90% or 95% from the stored quantiles, any other level from the draws (`keep_draws=True`) |
| `annual` | water-year table |
| `fn` | flow-normalised results |
| `table(level=0.9)` | formats the annual table (the level must be one of `band_levels`) |
| `fn_table(level=0.9)` | formats the flow-normalised results |

### `predict(t_days, y, X, t_new, X_new, **engine_kw) -> Prediction`

Kriged prediction of new samples, for gap filling or held-out checks.

**`Prediction`** fields:

| Field | Meaning |
| :--- | :--- |
| `mean`, `sd` | kriged prediction and its SD |
| `regression`, `sd_regression` | the mean model alone, without kriging |

---

## Catchment memory and sources

### `flow_memory(t_days, y, q_day, q, X0=None, B=199, rng=None, log10=True, alpha=0.05, level=None) -> FlowMemory`

How long a wet or dry spell keeps acting on concentration. It profiles the storage time scale and tests it against
same-day flow alone. `alpha` is the level of the detection test; `level` (default 1 − `alpha`) is the level of the
τ interval.

**`FlowMemory`** fields:

| Field | Meaning |
| :--- | :--- |
| `tau`, `tau_ci` | best storage time scale and its profile interval at `level` |
| `interval(level)` | the τ interval at any level |
| `p_value` | test against same-day flow alone |
| `slow` | evidence of a slower memory |

**`FlowMemory`** properties and methods:

| Member | Returns |
| :--- | :--- |
| `half_life`, `half_life_ci` | half-life of the effect in days and its interval (properties) |
| `detected` | whether a memory was detected at p ≤ `alpha` (property; `flow_memory(..., alpha=0.05)`, and `site_report` passes its own `alpha`) |
| `remaining(days)` | share of the effect still present after `days` |
| `effect()` | change for a +1 SD wetter store |
| `statement()` | plain-English summary |

### `ttd_profile(t_days, y, X0, ..., level=0.95) -> TTDProfile`, `pool_ttd(profiles, level=None)`, `washout_envelope(profile, point_share=0.0, level=None)`

The zero-input washout thought experiment. *Experimental*: tested only on simulated records built from its own
assumptions, never against a real shut-off ([validation §11](validation.md#11-catchment-memory)).

- **`ttd_profile`** fits a gamma travel-time spectrum, with mean time scale τ0. A single record usually gives only
  a lower limit for τ0.
- **`pool_ttd`** combines the profiles of several catchments.
- **`washout_envelope`** turns a profile into the range of washout curves after all inputs stop.

`level` sets the τ0 interval (and the range of washout curves); `TTDProfile.interval(level)` gives any other level.
`TTDProfile.to_dict()` and `TTDProfile.from_dict()` store and reload a profile for later pooling.
`WashoutEnvelope.statement()` gives the plain-English result. `washout(t_years, alpha, tau0_years,
point_share)` gives one washout curve.

### `load_apportionment(t_days, c, q, B=199, rng=None, ci="percentile", level=0.95) -> LoadApportionment`

The share of concentration and load that does not rise with flow: effluent, septic or steady groundwater. It uses
the Bowes et al. (2008) model on ln C, with season and trend terms. `c` is concentration in natural units.

**`LoadApportionment`** fields and methods:

| Member | Meaning |
| :--- | :--- |
| `conc_share`, `conc_share_ci` | flow-independent share of concentration and its interval |
| `load_share`, `load_share_ci` | flow-independent share of the load and its interval |
| `interval(level, which="conc")` | either interval at any level |
| `components(q)` | the two concentration parts at discharge q |
| `statement()` | plain-English summary |

---

## Constants

| Name | Value | Meaning |
| :--- | :--- | :--- |
| `BETA_GRID_DEFAULT` | −0.2 to 2.0 | β grid |
| `M_DEFAULT` | 65,536 days | outer scale of the 1/f model: the period beyond which the spectrum flattens |
