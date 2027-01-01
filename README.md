# fgta-wq

[![tests](https://github.com/LukeAFullard/FractalGTA/actions/workflows/tests.yml/badge.svg)](https://github.com/LukeAFullard/FractalGTA/actions/workflows/tests.yml)

**Trend and change analysis for sparse, persistent water-quality records, with every test checked by simulation and on real rivers.**

Most river water quality is measured from a grab sample taken about once a month. Those records are *persistent*:
a wet decade, slow groundwater, or legacy stores make concentrations wander for years at a time without any
change in what is put into the catchment. Standard trend tests (OLS, Seasonal Kendall, regression with
autocorrelated errors) read that wander as trend. On 77 real USGS records, ordinary regression called an unrelated
random signal "significant" **17% of the time instead of 5%**; on simulated records with typical persistence,
standard tests report a trend in a quarter to two thirds of trend-free records. The problem is long known in
hydrology (Cohn and Lins 2005). The existing correction for long-term persistence, Hamed's (2008) Mann–Kendall
test, assumes evenly spaced records without measurement error, and on simulated monthly grab samples it still
reports a trend in 12–30% of trend-free records.

`fgta_wq` models the persistence directly as 1/f ("fractal") noise, the form found in long stream-chemistry
records (Kirchner and Neal 2013), sampled on the actual sample days, and computes every p-value by simulating trend-free records with the record's
own dates and persistence.
On real rivers its false-positive rate stays close to the stated 5%: 3.7–5.1% in checks on 202 records from 32 US
rivers, 125 of them from sites whose data were downloaded only after the method was frozen. It also tells you
**what the record could have detected**, so "no significant trend" is never mistaken for "no change". The
statistical ingredients are standard; how they relate to existing methods, and the references, are in
[methods §14–15](docs/methods.md#14-relation-to-existing-methods).

## What you can use it for

| Question | What you get |
| :--- | :--- |
| Has concentration changed over the record? | Trend in % per decade with a 95% interval and a p-value that accounts for persistence, as measured, after removing flow, and after removing flow and catchment storage |
| How sure are we of the direction? | Confidence that the trend is up or down (C, 0.5–1), in the words of New Zealand trend reporting: *highly likely*, *very likely*, *likely*, or improving / degrading. Persistence is accounted for, so the words keep their meaning on real rivers |
| Is "no trend" real, or could the record simply not tell? | The smallest trend the record could detect, and a verdict: **change detected**, **no change larger than a margin you set**, or **inconclusive** |
| How long, and how often, must we sample to detect a change of a given size? | The detectable trend of a planned schedule, from the noise of an existing record or assumed values |
| Is the load changing, at average flows? | Flow-normalised concentration and flux by water year, with uncertainty bands (as WRTDS does, plus bands) |
| Before an upgrade: could a fix at this discharge be seen in the river, in which indicator, and how soon? *(experimental)* | The discharge's present effect against the smallest fall that planned upstream and downstream samples would show ([`fixcheck`](docs/user_guide.md#before-an-upgrade-could-a-fix-be-seen)) |
| Did something change at a known date (an upgrade, a new rule)? | Tests of steps, ramps, driver series and changes in the concentration–flow relation at that date |
| What is the trend since a known date? | The slope since that date and the change of slope, for when a straight line over the whole record would hide that a fall stopped ([`bend_test`](docs/user_guide.md#a-trend-that-changed-at-a-known-date)) |
| Did it change more at that date than comparable rivers did? *(experimental)* | The river's step judged against the steps of at least 19 comparison rivers ([`step_against_rivers`](docs/user_guide.md#did-it-change-more-than-other-rivers)) |
| Did the level change abruptly at some unknown date? *(experimental)* | Date and size of the most likely step, with a p-value that pays for searching every date; the date and size intervals are too narrow on real records |
| Is a change regional? | One trend pooled across sites that share weather, without the false regional trends of a standard meta-analysis |
| How much comes from sources that do not rise with flow? How long do wet or dry spells keep acting? | Flow-independent share of concentration and load; half-life of the flow-storage effect; zero-input washout limits *(washout experimental)* |
| What are the annual loads? *(bands experimental)* | Daily and water-year loads, accurate against sensor-measured loads; the bands are too narrow and are not 90% intervals |
| What about values reported as "< limit"? | Censoring-aware tests that stay calibrated at 30–50% non-detects and changing reporting limits |

## What it needs

- **Grab samples:** dates and values, ideally 10 years or more and at least about 100 samples. Positive
  constituents go on a log10 scale (the default); dissolved oxygen and similar quantities can stay linear.
- **Daily discharge** (optional, strongly recommended): starting 6–10 years before the first sample, so the
  3-year storage term has a history to build on. Without it you still get the as-measured trend with its
  persistence-aware p-value (5.1% false positives on real rivers), the detectable trend, persistence (β) and the step scan: the 1/f noise model absorbs the
  wet and dry years. Two things are lost. The test is less sensitive (median detectable trend ±52% per decade on
  78 real records, against ±33% with flow and storage removed), and it cannot tell a change in the river from a
  run of wet or dry years. Flow normalisation, loads and the memory tools need discharge.
- Optional: which values are "< limit", the reporting limits, and which samples were storm-targeted.

## Install

```bash
pip install git+https://github.com/LukeAFullard/FractalGTA.git
```

To run the tests or the validation scripts, clone the repository and install it with the test dependencies:

```bash
git clone https://github.com/LukeAFullard/FractalGTA.git
cd FractalGTA
pip install -e ".[dev]"
pytest
```

Python 3.10 or later; depends on NumPy (1.24 or later), SciPy (1.10 or later) and Matplotlib (3.7 or later). The
tests run on Linux, macOS and Windows, from the oldest supported versions to the newest.

## Quick start

One call runs every part with the recommended settings and returns a report with three views:

```python
import numpy as np
import pandas as pd
import fgta_wq as fw

# samples: DataFrame with date, value (and optionally censored, storm); flow: DataFrame with date, q (daily)
day = lambda d: (pd.to_datetime(d) - pd.Timestamp("1970-01-01")).dt.days.to_numpy()

rep = fw.site_report(
    day(samples.date), np.log10(samples.value),          # sample days and log10 concentration
    day(flow.date), flow.q.to_numpy(),                    # daily discharge
    censored=samples.censored.to_numpy(),                 # optional: True where "< limit" (value = the limit)
    storm=samples.storm.to_numpy(),                       # optional: storm-targeted samples
    name="Patuxent", what="SRP", units="mg/L as P",
    sources=True,                                         # nutrients: flow-independent share
    load_factor=2.446576, flux_units="kg/day",            # mg/L x ft3/s -> kg/day
)
print(rep.summary())              # plain-English report, with the caveats that apply to this record
rep.figure("Patuxent_SRP.png")    # nine panels, each a question with its answer
row = rep.row()                   # one flat dict, for a table of many sites
print(rep.sen_slopes)              # Sen and seasonal Sen slopes, for comparison with LWP-TRENDS (no test)

# no discharge record: leave out the two flow arguments
rep = fw.site_report(day(samples.date), np.log10(samples.value), name="Patuxent", what="SRP")
```

A full report takes one to three minutes for a 30-year record. [`examples/quickstart.py`](examples/quickstart.py)
runs on a synthetic river, with no downloads.

![Example site report](validation/figures/site_report_Patuxent_SRP.png)

## Reading the result in one minute

- **Three trend models answer three questions.** *As measured*: has concentration changed, for any reason?
  *Flow-adjusted*: has it changed at a given flow? *Flow- and storage-adjusted*: has it changed beyond what this
  river's wet and dry years explain? One is the primary result, chosen from the question before the analysis
  (`primary`; flow- and storage-adjusted by default with flow, as measured without); the others are secondary.
- **The verdict comes with the margin.** "No change larger than the margin" (by default, between −20% and +25% per decade) is a real finding.
  "Inconclusive" means the record cannot tell; the report says what it *could* have detected.
- **β measures persistence.** Above about 0.5, standard tests would over-report trends; around 1 they would do
  so several times too often.
- **The unknown-date step scan is experimental.** Its steps are leads, not findings: check every step date
  against laboratory and method changes before reading it as a change in the river. Known-date step tests are
  not affected.
- **Known-date step tests have one weak spot.** If a river's noise steepens beyond a few years, which its record
  cannot show, they give 8.5–10% false positives instead of 5%. On real New Zealand records the rate was 5.5%.
  Comparison rivers give some protection ([validation §6](docs/validation.md#a-change-judged-against-comparison-rivers)).
- **Load bands are experimental.** The loads themselves are accurate. On short, flashy New Zealand records the bands
  missed the sensor-measured load in 28–46% of years, not 10%. On 32 larger US rivers they missed it in 9–14%. Use
  them to compare years, not as intervals.
- **Washout times are experimental and one-sided.** They have never been checked against a real
  shut-off of inputs. A single record can usually say only "at least"; pooling similar catchments gives ranges.

The full guide to every number and panel is [docs/interpreting_results.md](docs/interpreting_results.md).

## Does it work?

Every claim below is reproduced by a script in [`validation/`](validation/README.md).

- **False positives at the stated rate on real rivers.** An unrelated random signal tested on 77 real USGS records
  comes out "significant" 4.8–5.1% of the time with the default flow-adjusted models and 5.1% with no flow terms
  at all, against 8% for regression with AR(1) errors, 11% for a WRTDS-style bootstrap and 17% for OLS.
- **And in simulation.** On simulated records with typical persistence (β = 1) the trend test rejects 3.7% of
  trend-free records at α = 0.05; OLS rejects 62%, Seasonal Kendall 59%, a WRTDS-style block bootstrap 49%,
  regression with AR(1) errors 24% and the long-memory Mann–Kendall test 24%. Across other persistence levels and
  storage-driven rivers it stays at 3–8%; under a noise shape outside its model (two linear stores) it reaches 9%,
  and the robust noise option brings that back to 5%. Most of this noise is the model's own family, so these
  numbers mainly check the implementation; the real-river numbers above are the test of the model.
- **What it says it could detect, it could.** The detectable trend each record reports for itself is within
  13% of the true value on average. Known trends added to the 68 real log-scale records are found as often as
  each record predicted (76% found against 80% predicted, flow- and storage-adjusted), never against the
  record's net trend, and their flow-normalised size is recovered to within ±4% for half the records.
- **Also on rivers it has never seen.** Frozen, and tested on 25 further US sites chosen, with pass criteria,
  before their data were downloaded: an unrelated signal comes out "significant" 3.7–4.2% of the time (125
  records from 22 rivers); injected changes are found as often as predicted, never in the wrong direction, with
  flow-normalised sizes recovered to within ±3% for half the records. The test is slightly conservative there,
  which fails the protocol's two-sided criterion for two of the three models
  ([results](validation/holdout/RESULTS.md)).
- **Agrees with the USGS reference method where it should.** Flow-normalised concentration changes correlate
  0.85 with WRTDS; annual loads agree with WRTDS-K within 2% on average. Held-out samples are predicted better than
  by WRTDS-K in 82% of series, with honest 90% intervals (91% coverage against WRTDS-K's 84%). On 84 fresh records
  the result holds: better than WRTDS-K in 76% of records for random gaps and 62% for whole missing years.
- **Head to head with WRTDS, on 120 fresh records, under verdict rules fixed in advance**
  ([validation §15](docs/validation.md#head-to-head-on-120-fresh-records)):
  - *Trust in the stated confidence.* On trend-free records with persistent noise, WRTDS's bootstrap test calls
    33–36% of trends significant. `fgta_wq` stays at or below 6.8% under all five kinds of noise.
  - *Detection.* At equal false positives the two find linear changes about equally often (−3 points). WRTDS finds
    7–10 points more steps and late ramps. For those, use `fgta_wq`'s known-date change tests.
  - *Cost of caution.* Where the noise has little variance beyond a few years, `fgta_wq` is conservative (0.3–1.4%
    false positives), and at its stated α it finds fewer changes than WRTDS. This failed one of the protocol's four
    conditions, so the claim is narrowed to the above.
  - *Annual loads.* Against loads measured by sensors at 32 sites, `fgta_wq` is as accurate as WRTDS-K within what
    32 sites can resolve (median error 1.7% against 1.6% from weekly samples, 7.6% against 7.8% from monthly). It
    is far more accurate than WRTDS without kriging, and its 90% bands cover 86–91% of years.
    WRTDS-K gives no interval for a year's load.
- **Against WRTDS with antecedent flow, on the same records and rules**
  ([validation §15](docs/validation.md#against-wrtdsplus-with-antecedent-flow)). The competitors are the USGS
  package WRTDSplus with flow anomalies, and Zhang and Ball's discounted flow:
  - *Trust in the stated confidence.* Adding past flow does not fix WRTDS's bootstrap test. Under persistent noise
    it still calls 28–30% of trend-free records significant. `fgta_wq` stays at or below 6%.
  - *Where WRTDSplus wins.* At equal false positives it finds 5 points more linear changes than `fgta_wq`'s default
    flow-and-storage model, just beyond the protocol's 5-point margin. The flow-adjusted model is within the margin.
    On censored records, `fgta_wq`'s estimates of the size of the change have less than half WRTDSplus's error
    (on uncensored records both are exact).
  - *Loads and prediction.* From weekly grabs, `fgta_wq`'s annual loads have about a quarter of the error of every
    WRTDSplus variant. From monthly grabs the difference is not resolved. `fgta_wq` predicts held-out samples
    better in five of six comparisons. It ties Zhang and Ball's variable for whole missing years.
  - *QWTREND,* the closest USGS relative (short-memory errors), calls 9.5–41% of trend-free records significant
    at 5%. *Where QWTREND wins:* run at the stricter level needed to bring that down to 5%, it detects 7.5–9.6
    points more linear changes than `fgta_wq`, beyond the protocol's 5-point margin. The gap lies in the most
    persistent records, where QWTREND's matched level gives 39–46% false positives under long-memory noise.
    `fgta_wq` predicts held-out samples better and, on censored records, estimates the size of a change with a
    third of QWTREND's error. QWTREND ran with disclosed
    departures from the protocol ([validation §15](docs/validation.md#qwtrend-c3)).
- **Against Hector, the geodesy software with the same noise model**
  ([validation §15](docs/validation.md#hector-the-same-noise-model-without-the-bootstrap)). The trend under
  power-law plus white noise is standard in geodesy. Hector fits it by restricted maximum likelihood, and reports the
  trend's uncertainty from the fitted model rather than a bootstrap.
  - *Trust in the stated confidence.* On simulated monthly records, Hector's 90% and 95% intervals cover the truth
    about 73% and 80% of the time, and it calls 6.5–43% of trend-free records significant at 5%. `fgta_wq`'s cover
    it 91% and 95% of the time. This is what the bootstrap is for.
  - *Where Hector wins.* Run at the much stricter level that the truth sets, it detects as many changes or more.
    Its β is closer to the long periods on real sensor records sampled weekly or irregularly.
  - Only trends without flow can be compared: Hector takes no covariates. Both of its gates failed narrowly; the
    departures are disclosed.
- **Persistence (β) from irregular samples.** Against five published estimators (wavelet, CARFIMA, Lomb–Scargle,
  Haar fluctuations and Hector), on simulated water-quality sampling, `fgta_wq`'s estimate has under two-thirds of
  their error
  ([validation §3](docs/validation.md#against-other-estimators-of-β-from-irregular-samples)).
- **What it changes in practice.** On the same monthly values as LAWA's published New Zealand river trends (4,597
  trends at 481 sites), it calls only 28% of LAWA's "very likely" trends "very likely": 49% become "likely" and 22%
  indeterminate, and fewer than 1% reverse direction. The drop is largest for the most persistent
  indicators ([validation §20](docs/validation.md#lawas-published-trends-re-tested)).
- **And the difference is not an artefact of its own model.** Tested against real, unrelated US river discharge,
  with no simulated noise, the Kendall test of LWP-TRENDS calls these New Zealand records "significant" 17% of the
  time instead of 5%, and "very likely" related 36% of the time instead of 20%; `fgta_wq` gives 5.0% and 20%.
  MannKS's block-bootstrap correction for persistence brings the Kendall test down to 9.6%, still about twice the
  stated rate. On the same placebos, GAMs give 11.1% (baytrends settings) and 9.0% (with AR(1) errors). A
  structural state-space model gives 5.7%, just outside the pre-set criterion, and has less power. The AR(1) GAM
  is as powerful as `fgta_wq` once its over-reporting is corrected for. The difference is that `fgta_wq`'s stated
  confidence is right.
- **The same holds for the USGS's national trends.** On the same samples as 7,777 published WRTDS trends in US
  rivers (Oelsner et al. 2017; 1,236 sites, 19 constituents, periods ending in 2012), the published likelihood calls
  53% of trends "highly likely" and `fgta_wq` flow-adjusted calls 18% so. Of trends both call very likely, 0.4%
  differ in direction. The drop is largest for the most persistent constituents
  ([validation §15](docs/validation.md#the-usgss-published-national-trends-re-tested)).

## Limits

- **Comparing two sites: flow effect and flow memory only.** `compare_sites` tests whether two sites differ in their
  response to flow and in how long flow keeps acting. Both tests are calibrated, but with 20 years of monthly data a
  difference of 0.2 in elasticity is found only about one time in four. There is no test of a difference in
  persistence or in trend: the tests built for the spectral slope β, for the amount of slow wander and for the
  trend all failed their validation, so β and each site's trend are shown side by side only. Two tests comparing
  the persistence of groups of sites failed too: β̂ also responds to the share of short-term noise, and nearby
  sites share weather ([validation §22](docs/validation.md#22-comparing-two-sites)).
- **Power is low, partly by nature.** At typical persistence a 30-year monthly record detects a change of about ±32%
  per decade with 80% power. Most of that is the information in the data. But estimating the noise from the same
  record costs power too: in simulation, knowing the persistence (β) would raise power from about 50% to about 70%
  at the same false-positive rate ([validation §2](docs/validation.md#how-much-power-is-left-to-gain-the-cost-of-estimating-the-noise)).
  Borrowing β from other sites in the same region did not pass its pre-set checks and is not in the package
  ([validation §2](docs/validation.md#borrowing-persistence-from-other-sites-tested-and-not-added)). Pooling the
  trends of several sites, or testing a change with a known date, gets further.
- **A trend says little about the next decade.** On 991 New Zealand records, trends rated "very likely" over
  2005–2015 kept their direction over 2015–2025 only about two times in three, whether rated by the Kendall test or
  by `fgta_wq`, and the size of one decade's trend barely predicted the next's. `fgta_wq` does not see further
  ahead. It rates fewer trends as confident, and its confidence is closer to what followed. A probability built
  for the question from `fgta_wq`'s model put the chance of continuing at about one half. On fresh records, no
  forecast tested beat a coin flip
  ([validation §20](docs/validation.md#do-trends-found-in-one-decade-continue-into-the-next)).
- **More than 40% non-detects: do not trust the p-value.** On real placebo tests of 1,892 New Zealand records with
  non-detects, `fgta_wq` gave 4.1–4.2% false positives up to 40% censored. It gave 19–21% above 40%, rising to
  33–45% above 80%. `site_report` warns in that case
  ([validation §20](docs/validation.md#20-real-rivers-new-zealand)).
- **One kind of noise cannot be told from a trend.** Suppose a record is nearly white at short scales but steepens
  beyond a few years, as multi-year climate cycles or slow groundwater could make it. Then every test, this one
  included, gives too many false positives: up to 28% at the 5% level. The robust noise option does not fix it. The
  record cannot show whether it has this shape, and the real-river placebo test would barely notice it. A trend
  claim therefore also needs support from outside the record: a mechanism, a dated cause, or agreement across
  catchments ([validation §12](docs/validation.md#12-the-robust-noise-option)).
- **The trend test is slightly liberal at some persistence levels.** In simulation with the model's own noise,
  it reports a trend in 6.5% of trend-free records at the 5% level, averaged over persistence and record length,
  and in up to 10% at high persistence. The cause is the error in the estimated persistence, which a single record
  cannot reveal. On real rivers the placebo tests gave 4.6–5.4%. Treat p-values just below 0.05 as borderline
  ([validation §2](docs/validation.md#2-trend-test-false-positives-power-and-intervals)).
- **Steps are dated well but sized roughly (step scan: experimental).** The step scan dates a clear step to within a year in most
  records, but its date and size intervals are too narrow. The trend and the flow-normalised change draw a step as a
  straight line; the flow-normalised change then overstates its size by about a sixth.
- **No calibrated confidence that most sites change one way.** Snelder et al.'s C_T, the confidence used in New
  Zealand regional summaries, was overconfident in simulation: from Mann–Kendall site results it was right 79% of
  the time when it claimed more than 90%, even for independent sites. No version, `fgta_wq`'s own included, was
  calibrated when sites share noise. `regional_test` reports the pooled change and the share of sites in each
  direction instead.
- **Water ages are not identifiable from concentration and flow alone.** The memory tools give flow-memory
  half-lives and one-sided washout limits, not ages. They cannot say how much of today's concentration dates from
  the last 12 months.
- **A second, slower flow memory can be a false detection** when noise steepens beyond a few years: 8.2% at the 5%
  level in simulation. The first memory held its level on every noise tested, and on real records given the flow of
  unrelated rivers both did (5.0% and 3.8%)
  ([validation §11](docs/validation.md#false-detections-by-flow_memory)).
- **Washout times are experimental.** They were tested only on simulated records built from their own assumptions
  (inputs without memory, a solute that moves with the water), never against a real shut-off. On real records the
  lower limit for a 50% fall is usually too short to be useful (median 41 days on 68 US records, 25 days on 682 New
  Zealand records), and 84–94% have no upper limit ([validation §11](docs/validation.md#11-catchment-memory)).
- **Load bands are too narrow (experimental).** Against loads from high-frequency sensors in New Zealand rivers (nitrate
  measured; TP derived from turbidity), annual loads from monthly grabs are accurate (mean error 20% for nitrate
  and 35% for TP; the published study, on its own sites, reports 29% and 52% from monthly data), but the 90% band
  contains the sensor load in only 54–72% of years. The sensor records show why: the noise is larger on the
  high-flow days that carry most of the load, and monthly grabs cannot show how it behaves over days to weeks.
  Treat the bands as too narrow; do not rescale them. A flow-dependent noise variance, tested on 8 fresh US sensor
  records under a protocol, was not adopted. With monthly grabs those records' default bands covered 87% of years;
  with weekly grabs, 68% under both models ([validation §19](docs/validation.md#19-real-loads-against-high-frequency-sensor-records)).
- **β from weekly or denser samples reads high.** On real sensor records subsampled weekly or about every two
  weeks, `fgta_wq`'s β was 0.4–0.6 too high, and all four other estimators were more accurate. On monthly
  subsamples it was the most accurate of the five ([validation §3](docs/validation.md#against-other-estimators-of-β-from-irregular-samples)).
  The trend test stays trustworthy, on the safe side: on 30 fresh weekly and fortnightly records it gave 2.6–4.6%
  false positives at the 5% level. Testing calendar-month means instead (`monthly_signal_test`, `min_days=3`) was
  also calibrated and halved the error in β. But it narrowed trend intervals by 20% on specific conductance and
  widened them by about 30% on 9 nitrate records with winter gaps, so it is not recommended for trends
  ([validation §19](docs/validation.md#19-real-loads-against-high-frequency-sensor-records)).
- **Continuous sensor records: test monthly means.** On daily values, storms and recessions make one power law
  overstate persistence. `monthly_signal_test` tests calendar-month means with the averaging modelled exactly. It is
  calibrated for records of 5 years or more (validation §19, on simulation and 17 USGS sensor records). How
  persistence behaves at periods of days to weeks cannot be estimated reliably, and no tool for it is offered.
- **Very long records are slow.** Memory grows with the square of the number of sample dates, and run time with its
  cube. A report on 2,300 dates needs about 3 GB and 25 minutes on one core; one on 4,100 dates needs 8 GB and
  about an hour on four cores ([user guide §14](docs/user_guide.md#14-run-time)). The trend tests have been
  validated on records of up to about 2,300 dates.
- **The method has been checked on about 200 records from 32 US rivers and about 800 New Zealand records** (all
  nine North Island regions, plus Wellington and Canterbury council records). In New Zealand the p-values hold
  and persistence does not differ between regions. But monthly records of 18–26 years detect only large changes:
  about a doubling or halving per decade at the median. Records from other countries or very
  different monitoring programmes should be checked with the placebo test in
  `validation/usgs/placebo_calibration.py`.

## Documentation

| Document | Contents |
| :--- | :--- |
| [Interpreting results](docs/interpreting_results.md) | What every number, verdict and figure panel means, and what it does not mean |
| [User guide](docs/user_guide.md) | Preparing data, `site_report` options, and each tool on its own: change tests, planning an upgrade (`fixcheck`), regional pooling, loads, censoring, memory |
| [Methods](docs/methods.md) | The statistical model and how each test, band and estimate is computed |
| [Validation](docs/validation.md) | The evidence: simulation studies, real-river calibration, comparisons with WRTDS and standard tests |
| [Related methods](docs/literature_review.md) | What else exists (WRTDS extensions, antecedent-flow models, estimators of persistence), and which have been compared with `fgta_wq` |
| [API reference](docs/api.md) | Every public function and result object |
| [Contributing](CONTRIBUTING.md) | The rules every change follows: no hard-coded levels, a reason and a protocol before any method change |

## Repository layout

```
src/fgta_wq/     the package
tests/           unit tests (pytest -m "not slow")
examples/        a runnable quick start on synthetic data, and sample data for fixcheck
docs/            documentation
validation/      the evidence: simulation studies, USGS real-data runs, comparison with WRTDS (EGRET)
```

## Citing

If you use `fgta_wq` in published work, cite the version you used; [CITATION.cff](CITATION.cff) gives the details,
and GitHub's "Cite this repository" button formats them. `fgta_wq.__version__` gives the installed version.

## License

MIT; see [LICENSE](LICENSE).
