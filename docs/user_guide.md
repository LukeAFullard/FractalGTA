# User guide

How to prepare data, run the standard site report, and use each tool on its own. What the outputs mean is in
[interpreting_results.md](interpreting_results.md); how they are computed is in [methods.md](methods.md).

Contents:
1. [Preparing data](#1-preparing-data)
2. [The site report](#2-the-site-report)
3. [Many sites](#3-many-sites)
4. [Trend tests with your own design](#4-trend-tests-with-your-own-design)
5. [What could the record detect?](#5-what-could-the-record-detect)
6. [Values below a reporting limit](#6-values-below-a-reporting-limit)
7. [A change at a known date](#7-a-change-at-a-known-date)
8. [A step at an unknown date](#8-a-step-at-an-unknown-date)
9. [Regional pooling](#9-regional-pooling), and [comparing two sites](#comparing-two-sites)
10. [Decomposition, loads and flow-normalised change](#10-decomposition-loads-and-flow-normalised-change)
11. [Catchment memory](#11-catchment-memory)
12. [Persistence, prediction and gap filling](#12-persistence-prediction-and-gap-filling)
13. [Sensitivity checks](#13-sensitivity-checks)
14. [Run time](#14-run-time)

## 1. Preparing data

**Times are integer days** since a fixed epoch (default 1970-01-01). Use the same epoch for samples and flow, and
for every site in a regional analysis.

```python
import numpy as np
import pandas as pd
import fgta_wq as fw

EPOCH = pd.Timestamp("1970-01-01")
t = (pd.to_datetime(samples["date"]) - EPOCH).dt.days.to_numpy().astype(float)
q_day = (pd.to_datetime(flow["date"]) - EPOCH).dt.days.to_numpy()
q = flow["q"].to_numpy()
```

**Concentrations on a log scale.** Positive constituents (nutrients, sediment, carbon, metals, bacteria) go in as
log10 values, so trends are relative (% per decade) and the noise is closer to normal. Quantities that can be near
zero or negative, or whose changes are naturally additive (dissolved oxygen, temperature, pH), stay linear: pass
`log10=False` to `site_report`.

**Daily discharge** must cover every sample date and should start 6–10 years before the first sample. The 3-year
storage term is an exponential memory of past flow; with a short lead-in its starting value still matters at the
first samples, and `flow_features` warns when more than 20% of that starting value remains. Gaps in the flow record
are filled by log-linear interpolation; long gaps should be filled from a nearby gauge first.

**Non-detects.** Put the reporting limit (on the same log scale) in place of each "< limit" value and pass a
boolean `censored` array. Pass the limit at every sample date as `dl` if you have it; otherwise `site_report` uses
the limit of the nearest non-detect in time (`fw.default_limits`). With more than 40% of values censored,
`site_report` warns and does not trust its own p-values. On real placebo tests such records gave 19–21% false
positives against the 5% stated, and up to 45% when most values were censored (validation §20).

**Storm-targeted samples.** If some samples were collected because of a storm, pass a boolean `storm` array. The
same-day flow term handles storm sampling in the trend tests; the flag adds a persistence estimate from routine
samples only, as a check.

**Quality-control replicates** are field duplicates. Remove them from the series (keep one value per date). Their
spread can inform the measurement-noise estimate: see §12.

**How much data.** The tools are designed for records of about 10–40 years of roughly monthly samples
(100–1,500 samples). Shorter records run, but their intervals are wide and the memory tools have little to work with.

## 2. The site report

```python
rep = fw.site_report(
    t, y, q_day, q,
    censored=cens, dl=dl, storm=storm,          # all optional
    name="Patuxent", what="SRP", units="mg/L as P",
    sources=True,                               # flow-independent share: for nutrients
    load_factor=2.446576, flux_units="kg/day",  # concentration x discharge -> flux units
)
print(rep.summary())
rep.figure("Patuxent_SRP.png")
row = rep.row()
```

Without `q_day` and `q`, only the as-measured trend, the step scan and persistence are reported.

### Options

| Argument | Default | Meaning |
| :--- | :--- | :--- |
| `log10` | `True` | `y` is log10 concentration; trends in % per decade. `False`: trends in units per decade |
| `alpha` | 0.05 | significance level for every test and verdict. 0.10 is common in water-quality reporting; choose before looking |
| `level` | 1 − `alpha` | level of every other interval: β, flow-memory half-life, travel time and washout, flow-independent share |
| `band_level` | 0.9 | level of the flow-normalised bands |
| `step_level` | 0.90 | level of the step scan's date and size intervals |
| `power` | 0.8 | power of the detectable trend |
| `margin_pct_per_decade` | 25 | the "no change" margin for log constituents, ± % per decade |
| `margin_per_decade` | `None` | the margin for linear quantities, in units per decade (e.g. 0.25 mg/L for dissolved oxygen) |
| `trend_flow` | `"drift"` | flow terms in the trend tests: `"drift"` = log Q, (log Q)², log Q × time; `"plain"` = log Q, (log Q)²; `"rich"` = also (log Q)³ and seasonal log Q terms |
| `rich` | `True` | the richer flow terms for flow normalisation (best for prediction and loads) |
| `taus` | (90, 1095) | storage memories in days |
| `B` | 499 | bootstrap replicates for the trend tests (use ≥ 499 for published p-values) |
| `B_scan`, `B_memory`, `B_bands` | 199, 199, 200 | replicates for the step scan, the memory tests and the flow-normalised bands |
| `steps`, `flow_normalised`, `memory`, `washout`, `sources` | on, on, on, on, off | switch parts on or off. Set `washout=False` for quantities that are not delivered as inputs (dissolved oxygen, temperature) |
| `load_factor`, `flux_units` | 1, `"flux"` | flux = factor × concentration × discharge, e.g. 2.446576 for mg/L × ft³/s → kg/day, 86.4 for mg/L × m³/s → kg/day |
| `confidence_scale` | `"lwp"` | wording of the confidence in direction C: `"lwp"` = highly likely > 0.95, very likely > 0.90, likely > 0.67 (Snelder et al. 2022; LWP-TRENDS, as in New Zealand reporting); `"lawa"` = LAWA's categories: very likely > 0.90, likely > 0.67, otherwise indeterminate (use with `better` for improving / degrading); `"ipcc"` = the IPCC likelihood words |
| `better` | `None` | `"decrease"` (nutrients, sediment, E. coli) or `"increase"` (clarity, dissolved oxygen): report improving / degrading instead of increasing / decreasing |
| `primary` | `None` | the primary trend model: `"storage"` (flow- and storage-adjusted; the default with flow), `"flow"` (flow-adjusted) or `"measured"` (as measured; the default, and the only choice, without flow). See below |
| `epoch` | `"1970-01-01"` | the epoch of the day numbers, for dates and water years |
| `rng` | `None` | seed, for reproducible bootstrap results |

A part that fails (for instance, too few samples for the step scan) is recorded in `rep.errors` and in the summary;
the other parts still run.

Every level in the package is yours to set: no confidence level, test level, band level, power or threshold is
fixed in the code. Choose them before looking at the results. Result objects also give intervals at other levels
without a rerun: `fit.beta_ci(0.99)`, `r.ci(0.90)`, `fm.interval(0.8)`, `profile.interval(0.9)`,
`regional.beta_mu_ci(0.9)`, `bands.band("slow", 0.8)` (with `keep_draws=True`).

### The primary trend model

The report runs three trend models, and each answers a different question
([interpreting results §3](interpreting_results.md#3-trends-three-models-one-verdict-each)). Three tests give three
chances of a significant result, so choosing the model after seeing the results would make the p-values mean less
than they say. Choose one model before the analysis, from the question, and pass it as `primary`. The summary, the
figure and the `primary_*` columns of `rep.row()` mark it. The other two are still reported, as secondary results.

| `primary` | Question | When to choose it |
| :--- | :--- | :--- |
| `"storage"` (default with flow) | Has concentration changed beyond what this river's wet and dry years explain? | Did management work? Also the default when there is no reason to choose otherwise |
| `"flow"` | Has concentration changed at a given flow? | Comparing with WRTDS-based reporting |
| `"measured"` (default without flow) | Has concentration changed, for any reason? | State-of-environment reporting, such as LAWA's, which does not adjust for flow; comparing with Sen slopes and Mann–Kendall results |

Why the flow- and storage-adjusted model is the default: it is the most sensitive (median detectable trend 33% per
decade on 78 USGS records, against 49% flow-adjusted and 52% as measured; validation §16), and it is the only
model whose false-positive rate passed the pre-set criterion on the 25 sites held out until the method was frozen
(4.2%; the other two were slightly conservative, at 3.7–3.9%; validation §18). It answers a narrower question: if
the catchment is drying, it reports the change beyond the drying. For "is the river getting worse?", choose
`"measured"`.

For many sites, set one `primary` for the whole study and say so in the methods.

### The Sen slope, for comparison

Every report also gives the Sen slope and the seasonal Sen slope (median of the pairwise slopes, over all pairs or
within calendar months) of the record as measured: in the summary under the trend results, in `rep.sen_slopes`, and
in the `sen_slope` and `seasonal_sen_slope` columns of `rep.row()`. For records without non-detects they equal the
slopes of MannKS and LWP-TRENDS, so results can be set beside Sen-based reporting such as LAWA's.

- **They are descriptive numbers, with no test.** The p-values, intervals and confidence in the report are the GLS
  test's. The Sen slope and the GLS slope estimate the same rate; where they differ much, look at the record for
  outliers or a change in sampling.
- **Why no Sen test.** A Sen test with uncertainty from the persistence model was built in two versions, each
  against a protocol fixed before its code. Neither met its criteria: the first was too conservative on real
  records, the second too liberal at some persistence levels in simulation (validation §2). The Sen and
  Mann–Kendall intervals of other tools assume independent samples, and in persistent records report trends far
  too often (validation §2).
- **Records with non-detects** get two versions, both matching MannKS exactly:
  - *Sen and seasonal Sen slopes by the LWP-TRENDS rule:* a "<" value is replaced by half its limit (Snelder et al.
    2021), and a pair whose slope the censoring leaves undetermined counts as zero. Use these to compare with LAWA.
  - *Akritas–Theil–Sen slopes* (`ats`, `seasonal_ats`; columns `ats_slope`, `seasonal_ats_slope`): the slope at
    which Kendall's S between time and the residuals is zero, where a non-detect is only known to lie below its limit
    (Akritas et al. 1995; Helsel 2012). This is the standard estimator for censored data.

  The substitution rule pulls the slope to zero as censoring rises. On 1,763 LAWA monthly records with non-detects,
  the two agree where at most 15% of values are censored. Above 15%, the LWP-rule seasonal slope is exactly zero in
  76% of records, against 17% for Akritas–Theil–Sen. So an LWP-rule slope of zero in a heavily censored record means
  "too censored to say", not "no change".

  Without non-detects all of them equal the plain Sen slopes.

`SiteReport` objects pickle (about 0.1 MB), so figures can be redrawn later without re-running the analysis.

## 3. Many sites

`rep.row()` gives one flat dictionary per site. Run sites in parallel processes, one thread each:

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"          # before numpy is imported: one BLAS thread per process
from concurrent.futures import ProcessPoolExecutor

def one(args):
    name, what, t, y, q_day, q = args
    return fw.site_report(t, y, q_day, q, name=name, what=what, rng=hash((name, what)) % 2**32).row()

with ProcessPoolExecutor(4) as ex:
    table = pd.DataFrame(list(ex.map(one, jobs)))
```

[`validation/usgs/site_reports.py`](../validation/usgs/site_reports.py) is a complete, resumable example that
downloads 78 USGS records and builds the results table, the reports and the figures.

## 4. Trend tests with your own design

`site_report` builds the designs for you. To test a trend under a design of your own, build the nuisance design
`X0` (it must contain an intercept) and the trend column:

```python
from fgta_wq.design import harmonics, trend_column

f = fw.flow_features(q_day, q, t.astype(int), taus=(90.0, 1095.0), cq_drift=True)
one, H, tr = np.ones((t.size, 1)), harmonics(t, 2), trend_column(t)

r_raw    = fw.signal_test(t, y, np.column_stack([one, H]), tr, B=499)
r_flow   = fw.signal_test(t, y, np.column_stack([one, H, f["flow"]]), tr, B=499)
r_sponge = fw.signal_test(t, y, np.column_stack([one, H, f["flow"], f["sponge"]]), tr, B=499)
print(r_sponge.summary(), fw.pct_per_decade(r_sponge.estimate))
```

The Sen slope as a descriptive number (no test; see "The Sen slope, for comparison" in §2):

```python
s = fw.sen_slope(tr, y)                                  # Sen slope, log10 units per year
s_seas = fw.sen_slope(tr, y, fw.sen.months(t))           # seasonal Sen slope
# with non-detects (cens True where "< limit"; y holds the log10 limit there):
s_lwp = fw.censored_sen_slope(tr, y, cens, method="lwp")   # LWP-TRENDS rule
s_ats = fw.censored_sen_slope(tr, y, cens, method="ats")   # Akritas-Theil-Sen
```

`trend_column(t)` is centred time in years, so the coefficient is a slope per year (log10 units per year for log
data; `pct_per_decade` converts). `signal_test` tests any single column: a trend, a step, a driver series, or a
before/after slope change.

`flow_features` returns standardised same-day flow terms (`flow`), storage terms (`sponge`), their daily versions,
and the column names. Its switches: `quadratic` (default on), `cubic`, `season_interaction`, `cq_drift`, and `rich`
(all of them).

**Which flow terms for a trend test.** log Q, (log Q)² and log Q × time (`cq_drift=True`, the `site_report`
default) keep the test calibrated and give the trend at mean flow while letting the concentration–flow slope drift.
The richer terms are also calibrated, but their curvature and seasonal terms make the residual look more persistent,
which widens the flow-adjusted interval by about 12% on average. Use them for prediction, loads and flow
normalisation, where their better fit matters.

**Continuous sensor records.** For a daily record of 5 years or more, test the trend on calendar-month means:

```python
X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])          # daily values, t = day numbers from `origin`
r = fw.monthly_signal_test(t, y, X0, trend_column(t), origin="2015-10-01", B=499)
```

Months with values on at least 15 days are kept and averaged, and the daily noise model is averaged over the same
days. At daily resolution, storms and recessions make one power law overstate persistence. Monthly means keep only
the long periods, where one slope holds. This test was calibrated on simulated records of 5–25 years and on 17 USGS
sensor records of 5 years (validation §19). Flow terms go in `X0` as daily values (`flow_features` on the daily
days). `signal_test` on the daily values themselves also passed its placebo test, on 18 New Zealand sensor records of
2–8 years, but on the safe side: β reads too high and intervals are wide (validation §19). For records shorter than 5
years it is the tested option; from 5 years, use monthly means.

**Weekly grab records.** `signal_test` on the samples is calibrated on weekly and fortnightly grabs, on the safe
side, but its β reads high (validation §19). `monthly_signal_test(..., min_days=3)` on weekly samples was calibrated
too, with β closer to the long periods. Its trend intervals were about 20% narrower on 30 specific-conductance
records, but about 30% wider on 9 nitrate records with winter gaps, so it is not recommended for trends. Its β
describes a weekly record's long periods better than `signal_test`'s (tested on specific conductance only). With fortnightly samples it gave no narrower intervals. The short-period slope of such records cannot be
estimated reliably: no tool for it is offered.

`r.fit_h1.beta` and `r.fit_h1.beta_ci95` are the slope at periods of about two months and longer, with a 95%
interval that covered the true slope 94–99% of the time in simulation. It is wide in short records: about ±0.6 at 5
years, ±0.4 at 10 and ±0.25 at 25. If the spectrum's break lies beyond about two months, β mixes in part of the steep
short-period slope and reads too high.

## 5. What could the record detect?

Every `signal_test` result carries its own power curve:

```python
r = fw.signal_test(t, y, X0, tr, B=499)
r.mdt(0.8)                      # smallest |slope| detected with 80% power at alpha = 0.05
r.power(0.01)                   # power against a slope of 0.01 per year
r.ci(0.90)                      # confidence interval at any level (the inverted test)
m = np.log10(1.25) / 10         # a 25% rise per decade (or the equal 20% fall), in log10 per year
r.equivalence(m)                # True if the change is shown to lie inside +-m (TOST at 5%)
print(r.statement(margin=m, scale=fw.pct_per_decade, units="% per decade"))
```

Every function takes `alpha` (e.g. `mdt(0.8, alpha=0.10)`). For a strict equivalence claim use
`equivalence(m, alpha=0.025)`.

### Planning a monitoring programme

`detectable_trend` answers the same question before the samples exist: what trend would a planned schedule
detect? It takes the planned sample days and a noise model, either estimated from an existing record or assumed.

```python
from fgta_wq import NoiseModel, detectable_trend, sampling_days

# the noise of an existing record (its nuisance design X0, without the trend)
noise = NoiseModel.from_record(t, y, X0)          # beta, white share, within-year SD

# ten more years of monthly samples, or the same ten years weekly
monthly = np.concatenate([t, sampling_days(10, 12, start_day=int(t.max()) + 30)])
weekly = np.concatenate([t, sampling_days(10, 52, start_day=int(t.max()) + 7)])
for name, days in (("monthly", monthly), ("weekly", weekly)):
    d = detectable_trend(days, noise, calibrate=True)
    print(name, d.summary())
```

- **Noise without a record:** `NoiseModel(beta=1.0, white_share=0.25, sd_year=0.15)`, with `sd_year` the standard
  deviation of the noise within one year (log10 units for log10 data) and `white_share` the part of its variance that
  is measurement scatter. On the first halves of the 75 USGS records of 20 years or more (validation §4), β had an
  interquartile range of 0.65–1.0; the white share was near zero for most records but above 0.5 for about one in ten,
  so estimate it from a record of the same kind where you can.
- **Two answers.** `mdt_exact` assumes the noise is known exactly and is instant, but too optimistic: a trend of
  that size is found only 43–70% of the time (validation §4). `calibrate=True` simulates records on the planned
  days and runs the real test on each; `mdt_calibrated` is the trend found with 80% power (78–87% in the check;
  about 20 s for 100 records of monthly data). Use it for decisions.
- **Expect length to matter more than frequency.** Slow wander does not average out with more samples, so with the
  noise known, sampling every two weeks instead of monthly barely changes the detectable trend. The real test must
  also estimate the persistence and the white share, and more samples estimate them better: over 15 years the
  detectable decline goes from −66% to −53% per decade at β ≈ 1. Doubling the record to 30 years of monthly
  samples takes it to −32%. More frequent sampling also helps loads.
- **Extending a record:** pass the existing and the planned days together, as above. On real rivers the plan is
  cautious: records doubled in length detected trends about 15% smaller than predicted from their first half
  (validation §4), because the power law expects more extra slow wander than the rivers showed. The predicted
  spread was also too narrow: the actual value fell inside the predicted 10–90% range for 57% of records.
- **Flow-adjusted trends:** take the noise from the flow-adjusted design (`NoiseModel.from_record(t, y, X0_flow)`)
  and plan with the default seasonal design. Future flows are unknown, and the flow terms themselves cost the trend
  little precision.

### Before an upgrade: could a fix be seen?

**Experimental.** Checked for monthly samples only (validation §20).

`fixcheck` compares the effect a discharge has on the river now (downstream / upstream, sampled the same day) with the
smallest fall that planned samples would show after a fix. Run it before the change is made, to choose what to measure
and how long to wait. It needs pandas: `pip install "fgta-wq[fixcheck] @ git+https://github.com/LukeAFullard/FractalGTA.git"`.

```bash
python -m fgta_wq.fixcheck examples/fixcheck_samples.csv --years 4 --out result.csv
```

The example holds LAWA data (CC BY 4.0) for the Eketahuna and Pahiatua treatment plants. Part of its output:

```
     pair                     indicator down/up whole effect fall needed (4 y) years                        could a fix be seen?
 Pahiatua                Total nitrogen    1.04           4%                9%   >10      No: even a complete fix would not show
Eketahuna           Ammoniacal nitrogen    2.23          55%               46%     2             Only if most of the effect goes
Eketahuna                Total nitrogen    1.66          40%               16%     2               Yes: removing half would show
```

- **whole effect:** the fall if the discharge's effect vanished. **fall needed:** the smallest fall found 80% of the time.
- **years:** the wait that would show a complete fix (2, 4, 6, 8 and 10 are tried).

The input has columns `pair, indicator, date, upstream, downstream`, one row per day both sites were sampled. Write values
below a limit as `<0.005`, and dates year first (`2020-02-05`) or day first (`5/02/2020`). From Python:

```python
from fgta_wq import fixcheck as fc

samples = fc.from_lawa(lawa_rows, {"Eketahuna": ("HRC-00077", "LAWA-101925")})    # LAWA download, site pairs
fc.check_table(samples, years=4)

```

After the upgrade, run the test this was planned for. `date`, `upstream` and `downstream` are the columns of one pair and one
indicator, from before and after:

```python
x = fc.monthly_pairs(date, upstream, downstream)
start_day = (pd.Timestamp("2025-07-01") - pd.Timestamp("1970-01-01")).days       # fixed BEFORE looking at the data
r = fc.step_test(x.t, x.down - x.up, start_day)
change, ends = 100 * (10 ** r.estimate - 1), [100 * (10 ** v - 1) for v in r.ci95]
print(f"{change:+.0f}% relative to upstream (95% interval {ends[0]:+.0f} to {ends[1]:+.0f}), p = {r.p_boot:.3f}")
```

If the work took months, leave the samples of that period out before the test. For clarity and other indicators where
higher is better, an improvement is an increase here.

- **Limits of detection:** everything at or below the highest common limit is set to one value, so a limit that improves over
  time does not look like a cleaner river. With 30% or more of downstream values there, it declines to answer.
- **Typical effect:** a discharge that matters mainly at low flow looks smaller here than it is. Flow is not in the model, so
  a change in dilution between the two periods can look like a change in the discharge.
- **Whole effect** is everything that differs between the two sites, including anything else that enters between them.
- **Close calls** (the whole effect only a little above the fall needed) can go either way.
- For clarity, `down/up` is turned round and falls are in 1 / clarity, so that above 1 is always worse downstream and a fall
  is always an improvement.
- **Run time:** about 10 seconds for the 16 series of the example on four cores.

What each verdict and column means is in [interpreting results §11](interpreting_results.md#11-before-an-upgrade-fixcheck); how the
fall is computed is in [methods §5](methods.md#planning-a-step-fixcheck).

## 6. Values below a reporting limit

```python
# y: log10 values with the limit in place of each non-detect; cens: True where "< limit";
# dl: the limit at every sample date (for uncensored samples, the limit in force that day)
X = np.column_stack([X0, tr])                                 # full mean design, trend included
y_imp, fit = fw.impute_censored(t, y, cens, dl, X)            # kriging imputation; fit.beta is the censored-data β
r = fw.censored_signal_test(t, y, cens, dl, X0, tr, B=499)    # trend test aware of the censoring
```

Use the censoring-aware test whenever more than about 15% of values are censored or the reporting limit changes.
Do not substitute half the limit: when the limit falls over time, that alone creates a downward trend.

## 7. A change at a known date

A change whose shape and date are stated in advance is far easier to detect than a generic trend: a step of one
standard deviation at a known date is found three to four times as often as a linear trend of the same total size.

```python
X0 = np.column_stack([one, H, f["flow"], f["sponge"], tr])          # storage-adjusted, trend included
logq = f["flow"][:, 0]
t0 = (pd.Timestamp("2010-07-01") - EPOCH).days                      # fixed BEFORE looking at the data
cq_x, cq_nuis = fw.cq_step(t, logq, t0)
tab = fw.change_tests(t, y, X0, {
    "step at upgrade":            fw.step_column(t, t0),              # level change at t0
    "ramp after upgrade":         fw.ramp_column(t, t0),              # change per year after t0
    "fertiliser sales, 2-yr lag": fw.driver_column(sales_day, sales, t, lag_days=730),
    "C-Q drift":                  fw.cq_drift(t, logq),               # gradual change of the C-Q slope
    "C-Q change at upgrade":      (cq_x, np.column_stack([cq_nuis, fw.cq_drift(t, logq)])),
}, B=999)
print(tab.table())
```

A signal given as a pair `(column, extra nuisance columns)` adds the nuisance columns to `X0` for that test only.

Rules:
1. **Fix dates and drivers before looking at the data**, and report every planned test. A date picked from the same
   record invalidates the p-value; use the step scan (§8) for that question.
2. **Changes in the concentration–flow (C–Q) slope:** `cq_step` returns the level step at the date as a nuisance
   column, which must go in X0, or a level shift masquerades as a slope change. To attribute a slope change to the
   date rather than to a gradual drift, put `cq_drift` in X0 as well (as above). Without it, a gradual drift is
   flagged as a dated change about 18% of the time.
3. No multiplicity correction is applied across a planned set. Apply Holm's method if you want family-wise control.
4. **A small p on one river is not proof against very slow noise.** If a river's noise steepens beyond a few years,
   which one record cannot show, the step test gives 8.5–10% false positives instead of 5%
   ([validation §6](validation.md#a-change-judged-against-comparison-rivers)). Nor can one river tell a change it
   made alone from one that every river made. Comparison rivers help with both.

### A trend that changed at a known date

A straight trend reports about the average of the whole record. If you know from outside that something changed at a date, `bend_test` states the trend since then:

```python
X0 = np.column_stack([one, H, f["flow"]])                           # no trend column: both slopes are added
r = fw.bend_test(t, y, X0, t0)                                      # t0 fixed BEFORE looking at the data
print(r.summary())                                                  # slope since t0, and the change of slope
print(fw.pct_per_decade(r.recent.estimate), r.recent.ci(0.90))
```

- **Use it only with a reason to expect a bend.** The slope since t0 is about twice as uncertain as a straight trend. With a residual SD of 0.2 log10 units
  and 20 years of monthly samples, it pays off if the trend changed by more than a factor of about 1.3 a decade (β = 0.5) or 1.8 (β = 1).
- **Do not expect one river to prove the bend.** Of 119 English rivers, many with real changes, 1 had p ≤ 0.05.
- **Report the slope since t0 whatever the p-value of the bend is.** Going back to the straight line when the bend is not significant gives 95% intervals that
  miss the recent slope in up to 35% of records.
- **Do not choose the date from the record.** Searching for it failed its test.
- **It is not a forecast.**

Evidence: [validation §20](validation.md#a-trend-with-a-bend).

### Did it change more than other rivers?

**Experimental.** With records from at least 19 other rivers, `step_against_rivers` asks whether this river changed more
at the date than they did:

```python
def rec(t, y, q_day, q):                                         # one river: days, log10 values, and its flow terms
    return t, y, fw.flow_features(q_day, q, t)["flow"]

r = fw.step_against_rivers(rec(t, y, q_day, q), {name: rec(*d) for name, d in others.items()}, t0, name="Our river")
print(r.summary())
```

It answers "more than comparable rivers?", not "did it change?". A change that all the rivers share is not counted.

Choose the comparison rivers **before looking at their values after the date**, and so that they:
- measure the same thing, in the same units, over the same years;
- could not have been affected by the change (not downstream of it);
- have the same weather. With comparison rivers under shared weather that the river did not have, 15.8% of tests were
  false positives instead of 5%;
- are sampled about as often as the river;
- had no similar upgrade. If a few of them improved too, a real change is often missed.

It finds slightly more changes than the test on the river alone (31.5% against 28.4% of 30% falls in New Zealand
records). The reason to use it is the protection above. It says nothing about the cause, it has not been tried on real
dated changes, and it gives no interval. At α = 0.05 the river must stand out the most of all 20.

## 8. A step at an unknown date

**Experimental.** The scan's p-value is calibrated in simulation and on real records, but its date and size intervals are too narrow on real records (the date interval covered the true date in 64–84% of tests against a stated 90%) and the sizes of detected steps are overstated. Use it to find dates worth checking, not to report a step.

```python
X0 = np.column_stack([one, H, f["flow"], f["sponge"]])      # "any abrupt change"
r = fw.step_scan(t, y, X0, B=499)                            # add tr to X0: "a step beyond a linear trend"
print(r.summary("log10"))
r.day, r.prev_day      # the change happened after prev_day, on or before day
r.day_ci, r.size_ci    # 90% bootstrap intervals for the date and the size
r.t_profile            # t at every candidate date: several peaks mean the date is not well identified
```

Candidates are the sample dates that leave at least `trim` (15%) of the samples on each side. Check every
significant step against method, laboratory and reporting-limit changes; then test the documented date with §7.

## 9. Regional pooling

Rivers in one region share weather, so their trend errors are correlated. A standard meta-analysis counts one wet
decade as K separate pieces of evidence and reports false regional trends 28–43% of the time. `regional_test` pools
honestly:

```python
sites = {name: (t, y, X0, x1) for name, ... in region}      # t on one calendar for all sites
r = fw.regional_test(sites, B=499)
print(r.table())     # per-site rows, three pooled estimates, pooled beta
```

`x1` must mean the same thing at every site (for example a trend in log10 per year). Three pooled estimates:

| Estimate | Question | Use |
| :--- | :--- | :--- |
| `random` | Is the regional mean change non-zero, allowing sites to differ? | the headline |
| `common` | Is there a change at any site, with power aimed at a shared direction? | a test of "no change anywhere"; read its estimate only when sites agree |
| `naive` | the textbook independent meta-analysis | for comparison only: not calibrated |

**Use enough draws.** The sites' weights come from the bootstrap draws, so the pooled estimates change a little with the seed, and more
with many sites. The table prints this error for the common estimate and the B that would make it small:

```python
r.common.seed_sd               # SD of the common estimate over seeds, in the units of the estimate
r.draws_needed(0.05)           # B for an SD of 0.05 standard errors; then run regional_test again with that B
```

In simulation an SD of 0.05 standard errors needed about 1,400 draws with 8 sites and 5,200 with 20. Real sites whose trends differ need more:
in 82 groups of real rivers (5 to 21 sites) the median was about 3,700 draws, a tenth needed more than 17,000, and 499 were enough in only 3 ([validation §8](validation.md#8-regional-pooling)). That can take from minutes to an hour or so, and several GB of memory for the largest.
Do not choose between seeds: set `rng` once, and report B.

The pooled tests run at 2.5–9.5% false positives in simulation; treat a pooled p between 0.01 and 0.05 as moderate
evidence. Each site also gets a shrunken (partially pooled) estimate and a pooled β.

The table also gives the share of site estimates in the modal direction. It does not give a confidence that most
sites truly change that way (Snelder et al.'s C_T, used in New Zealand regional summaries): no version of it,
including the version built from `fgta_wq`'s own site results, was calibrated in simulation when sites share
noise ([validation §8](validation.md#8-regional-pooling)). Use the pooled estimates for regional statements.

### Comparing two sites

Two sites, one variable: does one respond to flow more strongly, or keep flow's effect for longer?

```python
a = dict(t_days=tA, y=yA, q_day=qdA, q=qA)       # y log10 concentration; daily flow from years before the samples
b = dict(t_days=tB, y=yB, q_day=qdB, q=qB)
r = fw.compare_sites(a, b, names=("Upper", "Lower"), alpha=0.05, B=199)
print(r.statement())
r.flow.delta, r.flow.delta_ci, r.flow.p_value     # difference in C-Q elasticity, A - B
r.memory.tested, r.memory.p_value                 # flow-memory timescales (only if both sites show a store)
r.persistence.beta, r.persistence.beta_ci         # each site's beta, side by side
r.trend.trend, r.trend.trend_ci                   # each site's trend over the shared years, side by side
```

- **Flow effect:** the concentration–discharge elasticity at each site's mean flow (log-log slope) and a test of
  their difference. Calibrated in simulation and on 273 real pairs (4.7% false positives at 5%), but power is
  low: with 20 years of monthly samples a difference of 0.2 in elasticity is found about one time in four.
- **Flow-memory timescale:** compared only when both sites show a flow memory (each site's own test at `alpha`).
  Calibrated in simulation at α = 0.05; at α = 0.10 it rejected up to 17% of true nulls, so use 0.05.
- **Persistence:** each site's β and interval, **not tested for a difference**. The test built for it was far too
  conservative at low β and almost powerless, so it is not in the package. Two intervals that do not overlap are not
  a test. A second attempt, a test of the amount of slow wander (the typical change between consecutive years'
  means left over by flow, season and trend), also failed its validation and is not in the package either.
- **Groups of sites:** two tests of whether one group of sites is more persistent on average than another failed
  their validation and are not in the package. β̂ also responds to the share of short-term noise (at the same β, a
  site with a 10% nugget gave about 0.2 more than one with 50%), and sites in one region share weather. So read a
  difference in β between sites or groups with care: it may not be a difference in persistence
  ([validation §22](validation.md#22-comparing-two-sites)).
- **Trend:** each site's trend over the years both were sampled (at least 10), with its own bootstrap test, side by
  side and **not tested for a difference**. The test built for it was not reliable when the two sites differ
  strongly in persistence, and it was almost powerless: over 20 years of monthly data, one site changing about 50%
  per decade faster than the other was found in fewer than one pair in five.

Sites that share weather make both tests conservative (fewer differences found), not liberal. Details:
[validation §22](validation.md#22-comparing-two-sites).

## 10. Decomposition, loads and flow-normalised change

**Decomposition** (`decompose`): level, seasonal, flow, storage, trend, slow and fast 1/f parts and noise, at the
sample dates and on a daily grid, with variance shares.

```python
dec = fw.decompose(t, y, {"flow": f["flow"], "sponge": f["sponge"]},
                   daily={"day": f["day"], "flow": f["flow_daily"], "sponge": f["sponge_daily"]})
print(dec.table())
```

**Bands, loads and flow normalisation** (`decompose_bands`): joint posterior draws of every daily component, the
daily concentration and daily and water-year loads.

```python
f = fw.flow_features(q_day, q, t.astype(int), rich=True)
s = (f["day"] >= t.min()) & (f["day"] <= t.max())               # daily grid covering the samples
qd = np.interp(f["day"][s], q_day, q)                           # daily discharge on that grid
r = fw.decompose_bands(
    t, y, {"flow": f["flow"], "sponge": f["sponge"]},
    {"day": f["day"][s], "flow": f["flow_daily"][s], "sponge": f["sponge_daily"][s]},
    B=500, q=qd, log_base=10.0, load_factor=2.446576,            # mg/L x ft3/s -> kg/day
    block_names={"flow": f["flow_names"], "sponge": f["sponge_names"]},
    flow_normalise=("flow", "sponge"),                           # WRTDS-style flow normalisation
)
lo, hi = r.band("slow", 0.9)    # trend + slow 1/f, 90% band; also "conc", "load", "flow", "sponge", ...
print(r.table())                # water-year load and mean concentration with 90% bands
print(r.fn_table())             # flow-normalised flux and concentration, and the change with its band
```

- Use B ≥ 500 for published bands.
- **The load bands are experimental.** Annual loads are accurate against loads from high-frequency sensors (mean
  error 20% for nitrate and 35% for TP from monthly grabs). But their 90% bands held the sensor load in only 54–72% of
  years, mostly missing storm loads (validation §19). Use the bands to compare years, not as 90% intervals, and do
  not rescale them. `table()` prints this note.
- Loads depend on the shape of the concentration–flow curve at extreme flows, which few samples see. Check them with
  the plain flow terms as well (`rich=False`), and flag series where the total moves by more than the band.
- **When the flow regime changes** (wetter decades, regulation), add `fn_window=7` for a moving 15-year flow window.
  The change then splits into a concentration–flow part and a flow-regime part. The flow-regime part depends on the
  model's curve at extreme flows; check it against the plain design.

## 11. Catchment memory

```python
fm = fw.flow_memory(t, y, q_day, q)            # half-life of the wet/dry-spell effect (and a slower store)
print(fm.statement("SRP"))
fm.remaining(90)                               # share of a spell's effect left after 90 days

la = fw.load_apportionment(t, 10 ** y, q_on_sample_days, q_daily=q)    # flow-independent share
print(la.statement("SRP"))

X0 = np.column_stack([one, H, f["flow"]])
p = fw.ttd_profile(t, y, X0)                   # one catchment's travel-time profile
env = fw.washout_envelope(p)                   # zero-input washout: usually "at least" times
print(env.statement("SRP"))
```

**How far to trust a detected memory.** The first memory held its false-positive rate in every check, including on
noise that steepens beyond a few years. The second, slower one did not on that noise: 8.2% false detections at the 5%
level. No check on the record can reveal that noise, so treat a second memory with a p-value just below `alpha` as
tentative ([validation §11](validation.md#false-detections-by-flow_memory)). Each memory has its own sign, so the model
can show a river that dilutes in storms and flushes in wet years.

**Washout is experimental.** It assumes that inputs vary without memory and that the solute moves with the water, and
it has not been checked against a real shut-off. If you have an age from a tracer such as tritium, use it instead:
`fw.washout(t_years, alpha, tau0_years)` gives the share left after `t_years` for a gamma travel-time distribution
(mean = `alpha` × `tau0_years`). With steady inputs, one minus its value at 1 year is the share from the last 12
months. Nutrients held in soil can take longer than the water.

**Pooling catchments for washout ranges.** A single record rarely bounds the slow end of the washout. Profiles
from catchments with a shared travel-time scale can be pooled:

```python
import json
json.dump(p.to_dict(), open("site1_ttd.json", "w"))                    # store each site's profile
P = fw.pool_ttd([fw.TTDProfile.from_dict(json.load(open(f))) for f in files])
print(P.summary())                     # includes a heterogeneity p-value: a small p means "do not pool"
env = fw.washout_envelope(P, point_share=la.conc_share_tuple)   # two-speed curve, if the share is effluent
```

Pool catchments you have physical reasons to group (geology, size, land use). The heterogeneity test can only
reject; a large p is not evidence that pooling is right. Use each site's own profile for site-level statements.

## 12. Persistence, prediction and gap filling

```python
fit = fw.estimate_beta(t, y, np.column_stack([one, H, f["flow"], tr]))
fit.beta, fit.beta_ci95, fit.nugget_fraction

# with field duplicates: their log-variance as a prior on the measurement noise
fit = fw.estimate_beta(t, y, X, nugget_prior=(replicate_log10_variance, 0.75))

pred = fw.predict(t, y, X, t_new, X_new)       # universal kriging under the fitted 1/f model
```

Always include same-day flow in the design when storm samples are present: without it, storm targeting biases β
upward. Duplicates usually capture only part of the measurement noise (not sub-daily variation), so use a generous
log-sd (0.5–1.0) for the prior.

`predict` fills gaps and predicts held-out samples; with the rich flow terms and storage terms it predicts better
than WRTDS-K, including whole missing years.

## 13. Sensitivity checks

**Noise shape.** The default noise model is a power law plus measurement noise. For headline claims, rerun the
test with a wider family of noise shapes (broken power laws, two-store recessions):

```python
r_robust = fw.signal_test(t, y, X0, tr, B=499, noise="robust", null="h1post")
```

A trend significant under both is robust to the noise shapes in the wider family. One significant only under the
default should be reported as "sensitive to the noise model". The robust option costs power (about half at β ≈ 1).
Neither option handles noise that steepens beyond a few years, and no check on the record can detect it
([validation §12](validation.md#12-the-robust-noise-option)).

**Flow terms.** For loads and flow-normalised flux, compare `rich=True` with the plain terms.

**Significance level.** Decide α before looking; at α = 0.10 the test holds 10% on real rivers, so about 1 in 10
trend-free records will be called a trend.

## 14. Run time

On one core: a trend test with B = 499 takes seconds for 250 samples and under a minute for 1,000; a full
`site_report` takes one to three minutes for a 30-year record. The per-β eigendecompositions depend only on the
sample times and the design, so every bootstrap replicate reuses them. Set `OMP_NUM_THREADS=1` when running sites in
parallel processes.

**Long records.** Cost is set by the number of sample dates n. Each model stores the eigenvectors of one n × n
matrix per β grid value (45 of them): 45 × n² × 8 bytes, which is 0.36 GB at 1,000 dates and 6.1 GB at 4,100. Run
time grows with n³. Measured `site_report` runs (B = 499, synthetic 30-year records with flow):

| Sample dates | Peak memory | Run time |
| :---: | :---: | :---: |
| 1,000 | 1.0 GB | 3.6 min, one core |
| 2,259 | 2.9 GB | 26 min, one core |
| 4,132 | 7.8 GB | 53 min, four cores |

The two travel-time profiles take about half the time on long records; `memory=False` skips them. For one long
record, let numpy use every core (leave `OMP_NUM_THREADS` unset): the eigendecompositions run about 2.6 times faster
on four cores than on one. Records with values below a reporting limit hold two models at once and need about twice
the memory.
