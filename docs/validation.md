# Validation

The evidence that `fgta_wq` does what it claims. Every number here is produced by a script in
[`validation/`](../validation/README.md), which also says how to rerun it.

The evidence comes in three kinds:
- **simulation**, where the truth is known: are false-positive rates, intervals, detectable trends and recovered
  components right?
- **real rivers with a known answer**: placebo tests, where the true answer is zero by construction, and known
  changes added to real records; on 77 USGS records, and again on about 120 records from 22 further rivers that
  were held out until the method was frozen (§18);
- **real rivers against the reference method**: the same records analysed with WRTDS and WRTDS-K (EGRET), the
  USGS tools for trends and loads;
- **real loads against measured truth**: monthly and weekly grabs drawn from New Zealand sensor records (§19);
- **real rivers in another country**: about 800 New Zealand records, 118 from council servers and 682 from the
  LAWA North Island files, described, compared across nine regions and placebo-tested under protocols fixed before
  their data were read (§20).

**Corrections made after some of these results.** A code audit (December 2026) fixed three inconsistencies. Every
study is being rerun with the corrected code from notebooks ([validation/notebooks](../validation/notebooks/README.md));
until then the affected numbers are marked here.
- *Interval rank rule.* Intervals at levels other than 95% (90% for equivalence statements, and the 90% intervals of
  §2's Sen revision and §15's Hector comparison) were one bootstrap rank too wide. §4 and the Hector comparison have
  been rerun, and §2 notes the effect on the Sen revision. The "no change larger than the margin" counts of §14 and
  §16 have not been rerun.
- *Confidence in direction.* The confidence that a trend is a decrease was 1/(B + 1) (0.002 at B = 499) higher than
  the same evidence gave an increase. It is now symmetric (methods §4). In the stored results this moves under 1% of
  trends one category (1 of 234 in §16, 1 of 327 and 4 of 2,046 in §20, 18–22 of 2,640–4,597 in §15's head-to-head and
  §20's LWP comparison); the p-values are unchanged.
- *`fixcheck`.* Its named fall used interpolated quantiles instead of the test's own rank rule; the corrected fall is
  0.3–2.7% larger. §20's check of it has not been rerun.

Contents:
1. [Simulated rivers](#1-simulated-rivers)
2. [Trend test: false positives, power and intervals](#2-trend-test-false-positives-power-and-intervals)
3. [Persistence (β)](#3-persistence-β)
4. [Detectable trend and equivalence](#4-detectable-trend-and-equivalence)
5. [Censored values](#5-censored-values)
6. [Known-date changes](#6-known-date-changes)
7. [Unknown-date step scan](#7-unknown-date-step-scan)
8. [Regional pooling](#8-regional-pooling)
9. [Decomposition](#9-decomposition)
10. [Bands, loads and flow-normalised change](#10-bands-loads-and-flow-normalised-change)
11. [Catchment memory](#11-catchment-memory)
12. [The robust noise option](#12-the-robust-noise-option)
13. [Real rivers: placebo calibration](#13-real-rivers-placebo-calibration)
14. [Real rivers: injected changes](#14-real-rivers-injected-changes)
15. [Real rivers: comparison with WRTDS](#15-real-rivers-comparison-with-wrtds)
16. [Real rivers: results for 78 records](#16-real-rivers-results-for-78-records)
17. [Real rivers: sensitivity to the analysis settings](#17-real-rivers-sensitivity-to-the-analysis-settings)
18. [Real rivers: out-of-sample test](#18-real-rivers-out-of-sample-test)
19. [Real loads: against high-frequency sensor records](#19-real-loads-against-high-frequency-sensor-records)
20. [Real rivers: New Zealand](#20-real-rivers-new-zealand)
21. [What has not been tested](#21-what-has-not-been-tested)
22. [Comparing two sites](#22-comparing-two-sites)

Monte Carlo error: a rejection rate from 300 records has a standard error of about 1.3 points at 5%; from 200
records, about 1.5 points.

## 1. Simulated rivers

Unless stated otherwise each simulated record is 25 years of irregular monthly samples (about 255: ±10-day jitter
and 15% of months missing), with a seasonal cycle, a 25% nugget, and one of these noise processes:

| Name | Noise | Purpose |
| :--- | :--- | :--- |
| 1/f^0.5, 1/f^1.0, 1/f^1.5 | daily power-law noise sampled on the sample days | the model's own family, across the range of real rivers |
| heavy-tailed nugget | 1/f^1 with Student-t(3) measurement errors (storm outliers) | outliers |
| storage-dominated, storage-moderate | daily flow (1/f) driving a gamma-distributed store, plus 1/f noise | catchments where flow history drives concentration |
| two-pool OU | two exponential stores (fast and slow), not a power law | a misspecified noise shape |

## 2. Trend test: false positives, power and intervals

`trend_calibration.py` (300 records per row, B = 199) and `standard_methods.py` (the same records, 200 per row).
The simulated noise is mostly the model's own family, so these rows chiefly check the implementation; the
storage-driven and two-pool rows are outside it, and the real-river checks are in §13–§18.
Rejection rate at α = 0.05 with no trend (false positives), and for a trend of 1 SD of y over the record (power):

| Noise | **fgta_wq** | 95% CI coverage | OLS | Seasonal Kendall | Block bootstrap (WRTDS-style, 200 d) | Hamed–Rao MK | Long-memory MK (Hamed 2008) | GLS with AR(1) errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1/f^0.5 | 8.0% | 91% | 16.5% | 14.5% | 14.5% | 18.0% | 11.5% | 12.0% |
| 1/f^1.0 | **3.7%** | 96% | 62.5% | 59.0% | 48.5% | 38.5% | 23.5% | 24.0% |
| 1/f^1.5 | 6.0% | 93% | 85.5% | 84.5% | 66.5% | 52.0% | 29.5% | 29.0% |
| heavy-tailed nugget | 3.0% | 97% | 62.5% | 61.0% | 48.0% | 40.0% | 22.5% | 24.5% |
| storage-dominated | 5.7% | 94% | 74.5% | 59.0% | 60.5% | 32.5% | 17.0% | 19.5% |
| storage-moderate | 5.7% | 94% | 60.5% | 46.0% | 43.0% | 28.5% | 11.5% | 18.0% |
| two-pool OU (misspecified) | 9.3% | 90% | 74.0% | 71.5% | 56.0% | 42.0% | 26.5% | 30.0% |
| *power*: 1 SD trend, 1/f^1.0 | 14.7% | 95% | (78%) | (78%) | (72%) | (66%) | (54%) | (46%) |
| *power*: 1 SD trend, storage-moderate | 16.0% | 92% | (76%) | (60%) | (66%) | (46%) | (30%) | (44%) |

- **The standard tests are not usable on persistent records**: at β = 1 they report a trend in 24–62% of
  trend-free records. Their high "power" in brackets is mostly false positives.
- **Nor is the long-memory Mann–Kendall test on grab samples.** Hamed's (2008) test, implemented as in
  HKprocess::MannKendallLTP (the variance of S checked against the exact quadruple sum), rejects 12–30% of
  trend-free records. It assumes an evenly spaced, complete record of fractional Gaussian noise with no
  separate measurement error, which irregular monthly grabs with a nugget are not, and fractional Gaussian noise
  cannot represent β ≥ 1. Run on these records it treats the samples as evenly spaced, as it would be in
  practice.
- **The interval covers as it should**: 91–97%, and 90% under the misspecified noise. It is the inverted test, so
  on the trend-free records it misses the true value exactly when p ≤ 0.05 (the rejection rates in the table
  count p < 0.05, which with B = 199 can differ by a record or two at p = 0.050).
- **fgta_wq is close to its level, slightly liberal at some persistence levels and record lengths.** In this
  table it runs at 3.0–8.0% across the model family and the storage-driven rivers. It runs at 9.3% under the
  misspecified two-pool noise; the robust noise option (§12) brings that to 5%. A wider map follows.

**Level by persistence and record length.** The map comes from
[`gls_calibration.py`](../validation/simulation/gls_calibration.py) under a protocol written beforehand
([GLS_CALIBRATION_PROTOCOL.md](../validation/simulation/GLS_CALIBRATION_PROTOCOL.md)):
- exact-model noise (1/f^β plus a 20% Gaussian nugget, with a season), monthly grabs, no trend;
- 400 records per cell, B = 199;
- the study followed a 10.3% rate at β = 1.5 and 20 years in the Sen-slope simulation.

False positives at α = 0.05 (%); * marks a cell whose rate differs from 5% beyond chance (exact binomial test,
Bonferroni over the 25 cells):

| β | 10 yr | 15 yr | 20 yr | 25 yr | 30 yr |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.5 | 6.0 | 6.8 | 8.0 | 7.8 | 6.5 |
| 1.0 | 5.2 | 3.2 | 4.2 | 4.5 | 4.5 |
| 1.25 | 4.2 | 4.8 | 8.0 | 8.8 | 5.8 |
| 1.5 | 7.2 | 6.2 | 9.2* | 6.2 | 5.0 |
| 1.75 | 10.0* | 8.5 | 8.2 | 7.5 | 6.5 |

- **Pooled, the test runs at 6.5%,** from 4.4% (β = 1) to 8.2% (β = 1.75) by true β, with single cells up to 10%.
  It is close to its level, but slightly liberal away from β = 1.
- **The cause is the error in the estimated persistence.** Records whose β is underestimated get too narrow a null
  distribution: they reject 10–21% of the time in the lowest third of β̂ − β, against about 0% in the highest
  third.
- **A record cannot show it.** The error in β̂ is invisible, and records with a high fitted β are the most
  conservative (1.4% when β̂ ≥ 1.5). So no per-record warning is possible.
- **Three remedies were tried and failed their protocols.** A posterior-predictive null (`null="h1post"`) was
  conservative at β = 1 and liberal at β = 0.5 over 20 years. The fast double bootstrap (Davidson and MacKinnon
  2007) was liberal in 11 of 25 cells. The full double bootstrap (below) barely moved the rate. None was adopted.
- **On real rivers the placebo tests gave 4.6–5.4%** (§13, §18): the real records do not show the excess. A
  p-value near 0.05 should still be read as near the edge.
- **Power is low by nature, and partly from estimating the noise.** A 1-SD trend over 25 years at β = 1 is found
  15–16% of the time; the same record detects a trend of about 3 SD with 80% power (§4). Much of that is the
  information in a persistent monthly record. But part is the cost of estimating the noise from the same record,
  measured below.

### The full double bootstrap: tested and not added

The fast double bootstrap assumes that the test statistic is independent of the noise parameters refitted on each
bootstrap record. Here they are not: a record whose β is read low is also one whose |t| is large against its null.
The full double bootstrap (Beran 1987, 1988) does not need that assumption: it simulates how the bootstrap p-value
itself is distributed under the fitted model and maps the observed p-value through it. It was tested under a
protocol written before any code
([DOUBLE_BOOTSTRAP_PROTOCOL.md](../validation/simulation/DOUBLE_BOOTSTRAP_PROTOCOL.md),
[`double_bootstrap.py`](../validation/simulation/double_bootstrap.py)): the map's generator with fresh seeds, 8
cells of 400 trend-free records (β 0.5, 1.0, 1.5, 1.75 at 10 and 20 years, including both cells the map flagged),
B₁ = 199 outer and B₂ = 99 inner replicates, on the same records as the default.

| β | years | default (%) | double bootstrap (%) |
| :---: | :---: | :---: | :---: |
| 0.5 | 10 | 6.2 | 6.0 |
| 0.5 | 20 | 8.5* | 8.0 |
| 1.0 | 10 | 5.2 | 6.0 |
| 1.0 | 20 | 4.8 | 5.5 |
| 1.5 | 10 | 6.5 | 7.7 |
| 1.5 | 20 | 7.7 | 7.7 |
| 1.75 | 10 | 9.0* | 8.3* |
| 1.75 | 20 | 11.5* | 10.0* |

\* beyond chance (exact binomial test at 0.05/8).

- **It fails the protocol** in the two β = 1.75 cells, and was not added. The check on real records was not run, as
  the protocol says.
- **It hardly changes the rate**: 7.4% pooled for both. The excess sits in the records whose β is read lowest
  (11–25% in the lowest third of β̂, about 0% in the highest), for the default and the double bootstrap alike. That
  is the limitation the protocol named in advance: the double bootstrap corrects the average rate at the fitted
  parameters, and the problem is which records get their persistence underestimated.
- **It costs power and time**: size-adjusted power 3.3 points lower in the power cell (−11.0 to +2.7), and about 17 s
  of CPU per monthly 20-year record against 0.2 s.
- **A fresh look at the default.** The default fails 3 of these 8 cells, and at β = 1.75 over 20 years it reaches
  11.5% (the map had 8.2% in the same cell; the two differ by about 1.6 standard errors). The level statement above
  stands: close to 5% at β ≈ 1, liberal by a few points elsewhere, up to about 10% at high persistence.

### How much power is left to gain: the cost of estimating the noise

Three tests on the same simulated records ([protocol](../validation/simulation/POWER_CEILING_PROTOCOL.md), written
before the run; [`power_ceiling.py`](../validation/simulation/power_ceiling.py), output
`power_ceiling_output.txt`): the package's test (C); the same test with β known (O2), still estimating the nugget and
scale; and GLS with the whole covariance known (O1), the best a calibrated test can do under the model. Monthly
sampling, 10 or 20 years, noise from the model's own family (so this is the cost of estimating the noise, not of
getting its form wrong), 400 trend-free and 2 × 300 trended records per cell. Trend sizes were set from the design
so that O1 has 50% and 80% power. Power is size-adjusted: each test at the α that gives it 5% false positives on
the cell's trend-free records.

| Cell (nugget share 25% unless stated) | C | O2, β known | O1, all known | False positives of C at 5% |
| :--- | ---: | ---: | ---: | ---: |
| β 0.5, 10 / 20 years | 57% / 58% | 76% / 80% | 81% / 81% | 7.5% / 6.2% |
| β 1.0, 10 / 20 years | 45% / 50% | 68% / 71% | 82% / 83% | 4.0% / 6.0% |
| β 1.5, 10 / 20 years | 46% / 44% | 64% / 64% | 79% / 75% | 7.5% / 8.0% |
| β 1.0, 20 years, nugget 50% | 50% | 72% | 81% | 4.3% |

Power at the trend O1 finds 80% of the time.

- **Knowing β would add 18–24 points** of power in every cell (95% intervals from +2 to +37 points), at the trend
  size where O1 finds 80%. At the smaller trend (O1 50%) it adds 3–18 points.
- **Knowing everything would add 23–38 points.** The rest, 2–15 points, is the cost of estimating the nugget and the
  scale.
- So the earlier statement that low power is "the information in the data, not a defect" was too strong. Within one
  record the noise must be estimated, and that is a real cost. Between 55% and 93% of it (about two-thirds in most cells) comes from β alone. A single
  record's β̂ is off by 0.19–0.31 (RMSE in these cells).
- **β could be borrowed from other sites.** In the Chesapeake regional pools (§8), the between-site SD of true β is
  0.04–0.15 for six of eight variables (0.22 for NO3, 0.37 for DOC), so a regional β would usually be several times
  more precise than a site's own estimate. That was tested next, and failed (below).

### Borrowing persistence from other sites: tested and not added

[Protocol](../validation/simulation/BETA_BORROWING_PROTOCOL.md), written before the code and results;
[`beta_borrowing.py`](../validation/simulation/beta_borrowing.py) (output `beta_borrowing_output.txt`) and
[`beta_borrowing_real.py`](../validation/usgs/beta_borrowing_real.py); the method itself is in
[`borrowing.py`](../validation/simulation/borrowing.py), not in the package.

**The method.** A site's β is treated as one draw from its group's spread of β (same variable, same region). The
other sites of the group, never the site itself, give a prior on its β, with the group's mean and spread averaged
over rather than plugged in (Morris 1983, doi:10.1080/01621459.1983.10477920; a uniform prior on the spread,
Gelman 2006, doi:10.1214/06-BA117A), so a small group borrows little. The trend test then weights β by that prior
in the statistic, the null and every replicate.

**Simulation** (groups of 5–20 sites, monthly sampling, 400 trend-free groups per cell, B = 199):
- **β is read about twice as accurately.** Its error (RMSE) falls from 0.21–0.32 to 0.06–0.20 across the model
  cells. The exception is a site 0.4 above its group, where it rises from 0.19 to 0.26.
- **The false-positive rate fails in one scored cell.** Where the tested site has 10 years and the others 20, it is
  8.7% (exact binomial p = 0.0017 against 0.05 / 14 = 0.0036). Across the 14 scored cells it is 3.7–8.7%, against
  2.5–7.2% for the package's test on the same records. Two more cells are close: mean β 0.5 at 8.3% and no spread
  between sites at 7.2%. A site 0.4 above its group (robustness, not scored) gives 12.0%.
- **The power gain is not shown in the typical case.** At the trend that GLS with the true covariance finds 80% of
  the time, with 10 sites at mean β 1.0, size-adjusted power is 48.7% for the package's test and 54.7% with
  borrowing: +6.0 points, 95% interval −0.3 to +24.3. The criterion was more than 5 points with the interval above 0.
  It gains more elsewhere: +21.7 points (+10.7 to +32.0) at mean β 1.5, +10.0 (−5.7 to +18.3) at 0.5, and +9.3
  (+0.7 to +18.0) with 5 sites.

**Real records.** On the 603 LAWA North Island placebo records (7,236 placebos, groups by region and constituent),
borrowing gives 5.1% false positives (95% interval 4.5–5.6%) against 4.8% for the package's test, and passes. By
constituent it is 4.1–6.5%, by region 3.5–6.6%
([`beta_borrowing_placebo_output.txt`](../validation/nz/lawa/beta_borrowing_placebo_output.txt)). The borrowed β
moves each record's β by +0.04 on average. On the 70 Chesapeake records (reported only, because their between-site
spread had been looked at before the protocol), it is 4.4% (3.0–6.0%) against 4.0% (2.7–5.4%)
([`beta_borrowing_placebo_output.txt`](../validation/usgs/beta_borrowing_placebo_output.txt)).

**Decision, as fixed in advance: not added.** Two of the three checks failed. The option stays out of the package.

**What the rows show (read after the result; nothing here was tested):**
- **The false positives come from records whose β ends up read too low.** In the lowest third of the borrowed β's
  error they are 6.8–17.3% across the trend-free cells, and 1.9–6.0% elsewhere. This is the same pattern as for the
  package's own test (above). A tested site that is more persistent than its group, or whose own record carries less
  weight than the others' (the 10-year site), is pulled down.
- **A more accurate β alone does not give a calibrated test.** The same test with β known exactly gives 8.5–8.7%
  false positives in two of the cells where it was run. The package's β reads slightly high on average (1.09
  against a true mean of 0.99 at a 25% nugget share), which seems to offset the opposite effect of estimating the
  nugget and scale. Borrowing removes most of that offset.
- **Reading the null at the posterior median does not matter by itself.** With a flat prior the procedure gives the
  same 4.8% as the package's test.

### Seasonality that changes over time: no problem found, no change made

Every trend model removes a fixed seasonal cycle (two annual harmonics). Does a cycle that grows, shrinks or shifts
over the years leak into the trend? [Protocol](../validation/simulation/SEASONAL_DRIFT_PROTOCOL.md), written before
the code and results; [`seasonal_drift.py`](../validation/simulation/seasonal_drift.py) (output
`seasonal_drift_output.txt`) and [`seasonal_drift_real.py`](../validation/usgs/seasonal_drift_real.py). The candidate
fix (M) adds each harmonic times centred time, so that the seasonal cycle can drift linearly; the current model is S.

**Simulation** (20 years monthly, β 1.0, 25% nugget share, seasonal amplitude 1 SD of the noise, 400 trend-free
records per cell, B = 199). The cycle's amplitude rose from 0.5 to 1.5 times its mean, or its timing moved by 30
days, or the amplitude jumped at mid-record. Sampling was even, or the three peak-season months were missing in the
second half.
- **The current model copes.** With a drifting cycle its false positives are 5.0–6.8% and its mean bias at most
  0.16 SE (the protocol's limit was 0.5 SE). The worst case, an abrupt jump with the late gap, gives 6.5% and
  −0.34 SE. Interval coverage is 93–95%.
- **The fix removes most of that small bias** (−0.16 to +0.02 SE where the amplitude drifts and the peak season goes
  missing), and costs 1.7 points of power when nothing changes (95% interval −9.0 to +7.3).
- **It formally failed its level rule, in a cell unrelated to seasonality.** At β 1.5 with a constant cycle both
  models are liberal: 9.8% for the current one and 10.2% with the fix. This is the known weakness of the test at
  β 1.5 and 20 years (9.2% in the map above). The protocol should not have scored that cell for the fix alone.

**Real records** (flow- and storage-adjusted model):
- **LAWA placebo** (603 records, 7,236 placebos): 5.4% (95% interval 4.9–6.0%) with the fix, against 5.6% without.
  It passes.
- **Trends on 603 LAWA and 77 US records:** the fix moves the trend estimate by a median 0.04–0.05 SE and never by
  more than 0.48 SE. The standard error changes by under 1% on median. 69 LAWA results are significant without the
  fix and 64 with it: 8 drop out and 3 come in. Their estimates move by at most 0.18 SE; the p-values move with the
  fitted noise (β by up to ±0.11, the SE by −14% to +12%) and with each model's own bootstrap draws. In 9 of the 11
  both p-values lie between 0.016 and 0.096. The largest moves are 0.006 to 0.064 (Tahunaatara NO3) and 0.040 to 0.122
  (Mangaokewa NH4). The US results are the same 15 either way.
- Seasonal coverage changes little in these records: the quarter shares of the first and second halves differ by a
  median 2–5% (total-variation distance).

**Decision, as fixed in advance: not added.** The fix failed one level check. Even had it passed, the rules for a new
default were not met: the current model did not fail in any drifting-season cell, and on no real record does the fix
move the trend by more than 1 SE. Changing seasonality, as far as these records and simulations reach, is not a
reason to distrust the trend test.

**A Sen slope test: built, tested and withdrawn.** New Zealand reporting gives the rate as a Sen or seasonal Sen
slope. A test of that slope with uncertainty from the persistence model was built in two versions, each against a
protocol written before its code. Neither met its criteria, so the package gives the Sen slopes only as descriptive
numbers next to the GLS result (methods, "The Sen slope").
- **First version** ([SEN_SLOPE_PROTOCOL.md](../validation/simulation/SEN_SLOPE_PROTOCOL.md)). The slope's null
  distribution was simulated with β, η and σ² drawn from the posterior.
  - It failed the real-data placebo: on 359 LAWA records without non-detects (86 sites), 2.0–3.5% false positives
    at α = 0.05 (criterion 2.5–7.5% in every model and estimator), against 5.1–5.4% for the GLS test on the same
    records ([`sen_placebo_output.txt`](../validation/nz/lawa/sen_placebo_output.txt)).
  - Its slope matched MannKS 0.8.0 to rounding error (largest relative difference 2.2 × 10⁻¹⁶).
  - A diagnosis ([`sen_slope_diagnosis_output.txt`](../validation/simulation/sen_slope_diagnosis_output.txt))
    traced the failure to the posterior draws, which widen the null by an amount that depends on β.
- **Second version** ([SEN_SLOPE_REVISION_PROTOCOL.md](../validation/simulation/SEN_SLOPE_REVISION_PROTOCOL.md)):
  a studentised bootstrap (Beran 1987; Hall 1992), T = S / s(θ̂), with every replicate refitted.
  - It failed in simulation ([`sen_slope_revision_output.txt`](../validation/simulation/sen_slope_revision_output.txt);
    9,000 new records, 150 per cell): false positives reached 11.3% (Sen) and 11.0% (seasonal Sen) at β = 1.5 over
    20 years, and the 90% interval covered the true slope in 83–85% of records at β = 1.5.
  - The GLS test was 10.3% in the same cell. Both depend on the same estimate of β, which is the cause of the level
    error in the map above.
  - Elsewhere the test behaved like the GLS test: interval widths 0.95–1.04 times the GLS width (1.11–1.13 at
    β = 1.5), and detection rates within a few points. The GLS 90% intervals of this study (B = 199) were computed
    with an earlier rank rule that made them one bootstrap rank, about 1.5%, too wide (`ci` now takes the rank that
    matches its p-value), so these ratios are about 1.5% too low. The verdict does not depend on them.
  - On real records it was conservative instead
    ([`sen_placebo_revision_output.txt`](../validation/usgs/sen_placebo_revision_output.txt)). On 155 fresh records
    without non-detects (USGS development, USGS holdout and the first New Zealand set; 55 gauges), it flagged
    2.0–3.8% of placebos at α = 0.05 across models and estimators, against the criterion of 2.5–7.5% with an
    interval including 5%. On the 359 LAWA records it flagged 2.4–3.9%. One holdout record (of 156) was still
    running when this was scored; it cannot change the verdict.
- Both versions were withdrawn. The code is frozen for reproduction in
  [`sen_stage1.py`](../validation/simulation/sen_stage1.py) and
  [`sen_revision.py`](../validation/simulation/sen_revision.py).

## 3. Persistence (β)

`beta_accuracy.py` (60 records per β, 25 years monthly, 25% nugget, season and trend in the model):

| True β | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RMSE (posterior median) | 0.26 | 0.13 | 0.23 | 0.21 | 0.20 | 0.21 | 0.17 |
| bias | +0.22 | −0.02 | −0.13 | −0.02 | +0.08 | +0.07 | −0.02 |
| profile 95% CI coverage | 98% | 100% | 98% | 98% | 97% | 98% | 95% |

- A single record's β is uncertain by about ±0.2 (RMSE 0.20 over β 0.75–1.5), and its interval covers the truth
  95–100% of the time.
- Results are the same when the true process flattens below 1/45 yr (an outer scale four times shorter than the
  model assumes): RMSE 0.21.
- The posterior median is the most accurate point estimate; the maximum a posteriori estimate has RMSE 0.30–0.33.
- Pooling sites (`regional_test`) reduces per-site β RMSE from about 0.21 to 0.14–0.16 (§8).

### Against other estimators of β from irregular samples

A pre-registered comparison ([`validation/competitors/COMPETITORS_PROTOCOL.md`](../validation/competitors/COMPETITORS_PROTOCOL.md),
study 1; scores in `validation/competitors/study1_scores.txt`) set `fgta_wq`'s REML estimate (E1, intercept-only
mean) against four published estimators for unevenly spaced records:

| | Estimator | Software |
| :--- | :--- | :--- |
| E2 | Weighted wavelet spectrum with Kirchner's aliasing filter (Kirchner and Neal 2013) | Pyleoclim 1.3.1 |
| E3 | CARFIMA(1, H, 0) maximum likelihood, β = 2H − 1; valid for β < 1 only | R `carfima` |
| E4 | Lomb–Scargle periodogram slope (C1a of Zhang, Harman and Kirchner 2018) | `astropy` |
| E5 | Haar structure function, β = 1 + 2H (Lovejoy and Schertzer 2012; for irregular series, Hébert, Rehfeld and Laepple 2021) | written here; added later, see below |

E5 was added after the other four had been scored and reported, because the literature search had missed it. Its
definition, a check on regular noise and its scoring were fixed in the protocol before its code was written. The check
passed (bias −0.02 to −0.06 at β = 0.5–2). The authors of the main comparison of Haar with spectral methods for
irregular series (Hébert, Rehfeld and Laepple 2021) publish their code (RScaling), which makes three choices differently
(non-overlapping windows, mean absolute fluctuations, a Gamma GLM fit). It was run unchanged on the same series as a
second version, E5-RS, under the same rules; it passed the same check (bias within ±0.03). The two versions agree
closely, and the tables below show E5; E5-RS's numbers are in `validation/competitors/study1_haar_scores.txt`.

**The verdict test: water-quality sampling.** The test used the real sample dates of the 120 head-to-head templates
(median 175 samples over 20 years) and daily 1/f^β noise plus a nugget of 0%, 25% or 50%: 2,160 series. The rule,
fixed beforehand, was that E1 holds up if its median RMSE over the cells with a 25–50% nugget and β from 0.5 to 1.5
is no more than 10% above each competitor's.

| Against | E1 median RMSE | Competitor median RMSE | Ratio |
| :--- | :---: | :---: | :---: |
| E2 Pyleoclim wavelet | 0.235 | 0.530 | 0.44 |
| E3 CARFIMA (β = 0.5 and 0.75 only) | 0.272 | 0.420 | 0.65 |
| E4 Lomb–Scargle | 0.235 | 0.633 | 0.37 |
| E5 Haar | 0.235 | 0.527 | 0.45 |
| E5-RS Haar, authors' code | 0.235 | 0.543 | 0.43 |

- **E1 holds up.** Its error is under two-thirds of each competitor's, and under half of Haar's in either version.
- **The competitors underestimate β.** E2 is low by 0.12–0.55, E4 by up to 0.98 and E5 by up to 0.73 (β = 1.5, 50%
  nugget). E1's bias stays within about ±0.2.
- **E2 gives no estimate for 35% of real sampling patterns.** It fails on all series from 42 of the 120 templates:
  its aliasing filter leaves almost no usable frequencies when gaps are dense and mixed. Those series are dropped
  for every estimator (the protocol's paired rule), leaving 1,404. Scored without the paired rule, the ratios are
  0.44, 0.62, 0.37, 0.45 and 0.44 (E5-RS). Neither Haar version failed on any series.

**Real sensor records: E1 is among the worst on weekly and irregular samples, and the best on monthly.** Weekly, monthly and
irregular (negative-binomial gaps, mean 15 days) subsamples were drawn from the daily nitrate residuals of 18 USGS
sensor sites. Each estimate was scored against a reference β fitted to the complete daily record at periods of 60
days and longer. Each estimator was scored on its own successful fits:

| Design | E1 RMSE (bias) | E2 RMSE (bias) | E3 RMSE (bias) | E4 RMSE (bias) | E5 RMSE (bias) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| weekly (36) | 0.49 (+0.42) | 0.22 (+0.10) | 0.31 (−0.22) | 0.29 (−0.06) | 0.24 (−0.14) |
| irregular (72; E2 44) | 0.47 (+0.39) | 0.41 (−0.17) | 0.36 (−0.27) | 0.46 (−0.41) | 0.34 (−0.29) |
| monthly (72; E2 none) | 0.26 (+0.16) | fails | 0.49 (−0.44) | 0.41 (−0.35) | 0.50 (−0.42) |

The authors' Haar code (E5-RS) gives 0.24 (−0.11) weekly, 0.32 (−0.24) irregular and 0.47 (−0.39) monthly.

**Hector (E6),** the geodesy software with the same noise model (§15), was added by its own protocol, with study 1's
series and scoring.
- **Simulated sampling:** E1 holds up. Its median RMSE over the verdict cells is 0.235, against 0.497 for Hector on
  a monthly grid and 0.413 on a daily grid. Hector's index cannot exceed β = 1, so at β = 1.5 it reads 1.0 every
  time.
- **Real sensor records:** Hector on a monthly grid comes closest to the reference on weekly and irregular samples.

  | Design | Hector monthly grid, RMSE (bias) | Hector daily grid, RMSE (bias) |
  | :--- | :---: | :---: |
  | weekly | 0.16 (−0.01) | 0.28 (+0.16) |
  | irregular | 0.27 (−0.13) | 0.28 (+0.17) |
  | monthly | 0.28 (−0.13) | 0.23 (+0.09) |

  - These records' β is mostly below Hector's bound (median 0.81). 66% of the daily-grid fits sit at the bound.
  - On weekly samples the monthly grid averages to calendar months first, as `fgta_wq`'s monthly means do.

- **E1 reads β about 0.4 too high when samples are a week or two apart.** The likely cause, not tested here: such
  samples see the storm-scale part of the spectrum, which in these records is f^−2 to f^−3 at periods shorter than
  7–30 days (§19, two slopes), while the reference excludes periods under 60 days. E1 fits one slope to all
  frequencies, so the steep part pulls it up.
- **This matters for records sampled weekly or more often,** not for monthly grab records, the package's main use.
  For dense records, the package already advises testing calendar-month means (§19).
- **Haar is not the fix** (exploratory, after these results; `validation/competitors/haar_weekly_explore.txt`). On
  simulated noise with a known long-period slope, sampled weekly or fortnightly, Haar reads the slope low (bias
  down to −0.43) and beats E1 for one noise of seven; its weekly win on these real records comes from that low bias
  offsetting the steep short-period part. Restricting Haar to scales of 60 days and more does not help, and a
  two-slope Haar fit is much worse (RMSE 0.55–0.90). `fgta_wq`'s REML on calendar-month means of weekly samples
  halved E1's error on these records (0.24 weekly, 0.28 irregular). On 30 fresh specific-conductance records it
  halved it again (weekly 0.32 against 0.68; §19, weekly and fortnightly grab records).
- **E2 fails on every monthly subsample,** so the paired table in `study1_scores.txt` holds weekly and irregular
  designs only.
- **The reference is itself an estimate** from 18 sites, so the protocol gives this test no verdict.

**Simulated records with daily gaps (the design of Zhang, Harman and Kirchner).** 9,125 daily values, sampled with gaps
averaging 2 or 15 days and four degrees of clustering. E1 ran on the 15-day scenarios only, because of its cost.
- **E1 is the most accurate there for persistent noise:** RMSE 0.02–0.15, against 0.08–0.62 for E2 and 0.08–1.59
  for E4. At every β from 0.25 up it is at least as accurate as both (tied with E2 in one cell). At β = 0 (white
  noise), E4 is more accurate in 2 of the 4 scenarios.
- **Haar (E5)** has RMSE 0.08–0.60 in those scenarios; E1 is at least as accurate in every cell but one (white noise
  with the least clustered gaps: 0.09 against 0.12). With gaps averaging 2 days, where E1 was not run, Haar is the
  most accurate of E2, E4 and E5 for β of 1.5 and more (RMSE 0.08–0.15). It failed on 3 of the 7,200 series, which
  are dropped for every estimator in its table. The authors' code (E5-RS) gives the same picture: E1 is at least as accurate in every cell but the same
  white-noise one (0.12 against 0.10), and with 2-day gaps and β of 1.5 and more its RMSE is 0.07–0.11.
- **Our simulator does not reproduce the published results.** E4 is the same method as their C1a, but its bias at
  β = 1 matches their published value (within 0.05) in 1 of 8 scenarios. Pyleoclim also failed to reproduce their
  wavelet method, in the other direction: it was less biased. So this design is reported as a comparison on our
  simulator, not a replication.

**Disclosed:**
- The scoring code first left out the paired rule. This was found after the unpaired S2 output had been read, and
  corrected. Both versions give the same verdict.
- CARFIMA's optimiser is randomised. Repeat fits of 8 series differed by up to 0.09 in β, and using the second fit
  leaves the verdict unchanged.

## 4. Detectable trend and equivalence

`detectable_trend.py` (300 trend-free records per row, B = 199). The exact true power of the test is known from
the same records (§5 of [methods.md](methods.md)). Sizes are trends in SD of y over the record.

| Scenario | True MDT80 | Record's own MDT80: median [10%, 90%] | Mean predicted power where the true power is 0.2 / 0.5 / 0.8 | False "no change" claims at the margin | Power at 1 SD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| β 0.5 | 1.05 | 0.91 [0.60, 1.80] | 0.19 / 0.51 / 0.78 | 6.0% | 79% |
| β 1.0 | 2.85 | 2.79 [2.13, 4.76] | 0.24 / 0.52 / 0.77 | 3.3% | 16% |
| β 1.5 | 4.90 | 5.00 [3.24, 7.88] | 0.28 / 0.58 / 0.76 | 6.0% | 8% |
| β 1.0, 10-year record | 3.60 | 3.43 [1.92, 6.09] | 0.31 / 0.56 / 0.77 | 5.7% | 12% |
| heavy-tailed nugget | 2.85 | 2.78 [2.07, 4.78] | 0.22 / 0.53 / 0.76 | 4.3% | 17% |
| storage-moderate | 3.35 | 2.90 [1.98, 5.36] | 0.24 / 0.55 / 0.80 | 6.3% | 15% |
| two-pool OU (misspecified) | 3.20 | 3.33 [2.46, 4.73] | 0.25 / 0.58 / 0.75 | 7.0% | 14% |

- **The detectable trend is right on average**: the median per-record MDT80 is within 14% of the truth in every
  scenario, the misspecified one included.
- **One record's MDT is uncertain**: its 10–90% range is roughly ×0.6 to ×1.7 of the truth. Report it rounded.
- **Equivalence claims are close to calibrated**: 3.3–6.3% false "no change larger than m" claims when the true
  trend is exactly ±m (nominal 5%; Monte Carlo error about ±1.3 points); 7.0% under the misspecified noise.

**Planning a schedule** (`detectable_trend`; `monitoring_design.py`). For a planned schedule, the calibrated
detectable decline is computed from 100 simulated records, then tested on 300 new records generated independently of
the engine (directly from the model covariance, β off the engine's grid) with a decline of exactly that size.
Noise: 1/f^β with a 25% white share; 10% of samples missing.

| Plan | Noise known: decline | its power | Calibrated: decline | its power |
| :--- | :---: | :---: | :---: | :---: |
| 15 yr monthly, β 0.55 | −20% per decade | 59% | −29% per decade | 78% |
| 15 yr monthly, β 0.95 | −43% | 43% | −66% | 87% |
| 30 yr monthly, β 0.95 | −23% | 58% | −32% | 84% |
| 30 yr monthly, β 1.4 | −59% | 70% | −68% | 79% |
| 15 yr every 2 weeks, β 0.95 | −42% | 60% | −53% | 84% |

- **The calibrated value is right or slightly cautious**: 78–87% power against the target 80% (Monte Carlo error
  about ±2 points from the new records and ±4 from the 100 calibration records).
- **The noise-known value is too optimistic** (43–70% power): the test pays for estimating β and the white share.
- **Frequency helps the test, but less than length.** With the noise known, sampling every two weeks instead of
  monthly hardly matters (−43% → −42%). The real test gains more (−66% → −53%), because more samples estimate the
  noise better. Doubling the length gains most (−66% → −32%).

For New Zealand records, see "Can monitoring detect a 30% fall?" in §20.

**On real rivers** (`monitoring_design_check.py`): for the 75 development records spanning at least 20 years, the
noise is estimated from the first half of the record only, and the detectable trend of the whole record is
predicted on its actual sample days, then compared with what the whole record reports (season-only model).

- **The ranking is right**: rank correlation 0.82 between predicted and actual.
- **The prediction is cautious**: the whole records detect trends a median 15% smaller than predicted
  (interquartile range of the ratio 0.70–0.99), 26% smaller where β ≥ 0.8 and 9% where β < 0.8.
- **The predicted range is too narrow**: the actual value falls inside the predicted 25–75% range for 36% of records
  (target 50%) and inside the 10–90% range for 57% (target 80%); for β < 0.8, 39% and 71%; for β ≥ 0.8, 32% and
  43%.
- **Why**: β barely changes (whole record minus first half: median −0.02). A power law fitted to 15 years expects
  more additional slow wander over the next 15 than these rivers showed, so extending a record pays off somewhat
  more than the plan says. Read a plan's detectable trend as an upper estimate when extending a persistent record
  well beyond its current length, and its range as narrower than the real uncertainty.

## 5. Censored values

`censoring.py` (300 records per row, B = 199). Reporting limits are set at quantiles of the trend-free record;
"falling 45→15%" means the limit sits at the 45% quantile in the first half of the record and the 15% quantile in
the second (a laboratory improving its method), about 30% censored overall. Rejection rate at 5%:

| Scenario | Uncensored data | Half the limit substituted | Tobit imputation | Kriging imputation | **Kriging + censoring-aware bootstrap** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| β 1.0, constant limit (30%) | 3.7% | 3.3% | 5.3% | 4.0% | 4.0% |
| β 1.0, falling limit | 3.7% | 4.0% | 5.0% | 4.0% | 4.0% |
| β 0.5, falling limit | 7.0% | 18.0% | 10.7% | 9.7% | 7.7% |
| β 1.5, falling limit | 7.0% | 7.7% | 10.7% | 6.7% | 6.0% |
| storage catchment, falling limit | 3.7% | 5.0% | 7.0% | 4.0% | 3.7% |
| β 1.0, falling 65→35% (50% censored) | 3.7% | 6.7% | 9.3% | 2.7% | 2.7% |
| *power*: β 1.0, constant limit, 1-SD trend | 11.3% | 13.3% | 17.7% | 12.7% | 13.0% |
| *power*: β 1.0, falling limit, 1-SD trend | 11.3% | 8.3% | 19.7% | 11.7% | 11.7% |

- **The censoring-aware test behaves like the uncensored data**: within one point of its false-positive rate in
  every scenario at 30% censoring, and still calibrated at 50%, with the same power. 95% CI coverage 0.92–0.97
  (the interval is the inverted test, which is only approximate with censoring: methods §4); slope bias at most
  0.06 SD of y over the record.
- **Substituting half the limit is biased** by −0.2 to −0.5 SD of y whenever the limit falls, and gives 18% false
  positives at β = 0.5. An independent-errors Tobit imputation over-rejects (up to 10.7%), because imputed values
  look less noisy than real ones.
- β on censored data reads slightly high (+0.03 to +0.08).
- On real records the test is on the safe side up to 40% censored, and over-reports above that (§20).

## 6. Known-date changes

`known_date_power.py` (150 records, 1/f^1, B = 199; total change 1 SD of y):

| Change | Rejection rate |
| :--- | :---: |
| none (step test) | 6.0% |
| linear trend, tested as a trend | 16.7% |
| step at mid-record, tested at the known date | 62.0% |
| step at 80% of the record, tested at the known date | 63.3% |

Knowing the shape and date of a change makes it three to four times easier to detect.

`change_tests.py` (300 records per row, storage-moderate catchment, B = 199): concentration–flow (C–Q) slope
changes. Rejection rate at 5%:

| Truth | `cq_drift` | `cq_step` | `cq_step` with `cq_drift` in X0 |
| :--- | :---: | :---: | :---: |
| no C–Q change | 3.7% | 3.3% | 5.0% |
| gradual drift, no event | 18.3% (power) | 18.0% (wrongly attributed to the date) | 4.3% |
| step at the known date | 37.7% | 46.3% (power) | 15.7% (power) |

Every test is calibrated under the null. To attribute a change to a date rather than a drift, put `cq_drift` in
X0, at about a third of the power.

**On real rivers** (`validation/usgs/cq_drift.py`, 77 records, B = 499, flow- and storage-adjusted model): the C–Q
slope drifted at p < 0.05 in 31 of 77 records, against about 4 expected by chance (38 of 77 with cubic flow,
seasonal C–Q and storm-sample terms added). A changing concentration–flow relation is common, which is why the
default flow-adjusted trend model includes the drift term.

### A change judged against comparison rivers

Did the river change more at the date than comparable rivers did? Two versions of a test were written down, with
their pass rules, before any code or result
([protocol and result](../validation/simulation/COMPARISON_RIVERS_PROTOCOL.md)). Scripts:
[`comparison_rivers.py`](../validation/simulation/comparison_rivers.py) (simulation) and
[`comparison_rivers_real.py`](../validation/usgs/comparison_rivers_real.py) (real records). Both versions compare the
river's step with the weighted mean step of 19 comparison rivers, in units of how much those rivers' steps scatter:
- **T-t** refers the result to Student's t and gives an interval;
- **T-perm** lets each of the 20 rivers take the river's role, and counts how many stand out at least as much.

**False positives in simulation** (400 datasets a row, 20 years of monthly samples, α = 0.05, B = 199). "Shared" is
the coherence of the rivers' weather. A row fails if it is above 5% by an exact binomial test at 0.05/10.

| Noise; what is different about the river | T-t | T-perm | the step test on the river alone |
| :--- | :---: | :---: | :---: |
| β 1.0, shared 0 / 0.4; nothing | 5.8% / 4.8% | 5.0% / 4.8% | 4.5% / 4.5% |
| β 0.5 / 1.5, shared 0.4; nothing | 6.2% / 3.8% | 5.5% / 3.2% | 4.8% / 5.8% |
| steepens beyond 2.5 years, shared 0 / 0.4; nothing | 5.2% / 4.2% | 4.2% / 3.5% | **10.0% / 8.5% (fail)** |
| β 0.4–1.6; the river's is 1.5 / 0.5 | 5.0% / 4.5% | 4.8% / 4.8% | 3.8% / 6.2% |
| β 1.0, shared 0.4; sampled quarterly | **9.8% (fail)** | 7.5% | 6.2% |
| β 1.0, shared 0.4; noise twice as large | 5.5% | 4.5% | 5.0% |
| *limit:* only the river's noise steepens | 7.0% | 6.0% | 9.5% |
| *limit:* comparisons share weather (0.6), the river does not | 17.8% | 15.8% | 4.0% |
| *limit:* the river was chosen because it looked worst before the date | 7.0% | 6.5% | 6.5% |

**On real records** (603 LAWA North Island records at 94 sites, two random dates each, 19 random comparison rivers of
the same constituent; intervals resample sites):

| | T-t | T-perm | the step test on the river alone |
| :--- | :---: | :---: | :---: |
| false positives, all | 5.5% (4.1–6.9) | 4.7% (3.6–6.0), right by arithmetic | 5.5% (4.2–6.8) |
| range over six groups of rivers unlike their comparisons | 4.0–8.2% (**one fails**) | 2.7–7.7% (none fails) | 2.2–10.9% |
| a 30% fall found at p ≤ 0.05 | 35.0% | 31.5% | 28.4% |
| extra 30% falls found at equal false positives, points | +6.2 (4.0–8.5) | +4.6 (2.6–6.7) | — |

- **Outcome, by the rules fixed in advance:** T-t fails, so no interval is offered. T-perm passes and is
  `step_against_rivers`, labelled experimental, for at least 19 comparison rivers.
- **Why it was added: protection, not power.** The gain in power misses the 10 points the protocol asked for. It was
  added because the step test on one river gives 8.5–10% false positives when noise steepens beyond a few years,
  which one record cannot show (§12), and because it does not count a change that the comparison rivers share.
- **How far the evidence goes.** Where the river is just like its comparisons, T-perm's rate is right by arithmetic
  and proves nothing. That includes the two steepening rows where nothing is different. The evidence is in the rows
  where the river differs, and in the six real groups.
- **Different weather breaks it** (15.8%). Choose comparison rivers under the same weather.
- **Quarterly sampling against monthly** gave 7.5%, which passes the rule but may be a small real excess. Match the
  sampling frequency.
- **Comparison rivers that also improved hide the change.** With 3 of 19 also falling by 30%, a 30% fall was found
  16.5% of the time instead of 43.5%.
- **Not shown:** that it finds real dated changes (§21), or what caused one.
- **The step test on one river** holds its level on real records overall (5.5%). Its highest rate, 10.9% (6.6–15.4),
  is among rivers whose fitted β is low compared with other rivers'. A low fitted β is partly chance, and the test
  then allows for too little persistence.

## 7. Unknown-date step scan

The step scan is labelled **experimental**: its p-value is calibrated here and on real records, but its date and
size intervals are too narrow on real records (§14, §18).

`step_scan.py` (300 records per row, B = 199; β = 1 unless stated; sizes in SD of y; 90% intervals). "Known
date" is the known-date test with the true date supplied.

| Scenario | Rejects at 5% | Known date | Median date error | Date covered | Size covered | Size bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| no step, β 0.5 / 1.0 / 1.5 | 4.0% / 2.0% / 6.3% | — | — | — | — | — |
| no step, heavy-tailed nugget | 2.0% | — | — | — | — | — |
| no step, trend in X0 | 2.7% | — | — | — | — | — |
| no step, storage-moderate | 3.0% | — | — | — | — | — |
| no step, two-pool OU (misspecified) | 3.7% | — | — | — | — | — |
| 1-SD linear trend, no trend in X0 | 3.7% | — | — | — | — | — |
| 1-SD step at 40% of the record | 11.3% | 67.0% | 0.65 yr | 0.95 | 0.86 | +20% |
| 1-SD step at 80% | 10.7% | 64.3% | 0.30 yr | 0.72 | 0.85 | +23% |
| 2-SD step at 40% | 86.7% | 100% | 0.00 yr | 0.95 | 0.86 | −2% |
| 2-SD step at 40%, trend in X0 | 62.3% | 98.7% | 0.00 yr | 0.95 | 0.93 | +1% |
| 1-SD step at 40%, β 0.5 | 89.0% | 99.0% | 0.15 yr | 0.91 | 0.84 | 0% |
| 1-SD step at 40%, storage-moderate | 17.7% | 65.7% | 0.57 yr | 0.93 | 0.83 | +21% |

- Calibrated (2.0–6.3%) under every null, including the misspecified noise.
- Not knowing the date is expensive under persistent noise: a 1-SD step is found 11% of the time at β = 1,
  against 67% with the date known. A gradual trend is not reported as a step (3.7%).
- Dates of clear steps are accurate (median error 0–0.65 years); the date interval covers 91–95%, but 72% for
  steps near the end of the searchable range. The size interval covers 0.83–0.93: read it as about an 85% interval.

## 8. Regional pooling

`regional_pooling.py` (8 sites, 25 years each, sampled on different days; 200 regions per row, B = 199).
Rejection rate at 5%:

| Sites' noise | True change | Common | Random effects | Naive meta-analysis | One site |
| :--- | :--- | :---: | :---: | :---: | :---: |
| independent | none | 4.0% | 2.5% | 4.0% | 3.8% |
| coherence 0.5 (βᵢ 0.7–1.3) | none | 8.5% | 7.0% | **28.5%** | 5.1% |
| coherence 0.8 | none | 4.5% | 2.5% | **29.5%** | 4.6% |
| misspecified: regional 1/f^1.4 + local 1/f^0.8 | none | 8.0% | 8.5% | **42.5%** | 7.3% |
| storage catchments, regional flow | none | 7.0% | 9.5% | **33.5%** | 4.9% |
| independent | 1 SD at all sites | 59.5% | 54.5% | 64.5% | 14.1% |
| coherence 0.5 | 1 SD at all sites | 32.0% | 31.0% | 72.0% | 16.0% |
| storage catchments | 1 SD at all sites | 23.5% | 26.0% | 65.0% | 15.3% |

- The textbook meta-analysis reports false regional trends 28–43% of the time whenever the sites' noise is
  correlated. The calibrated pooled tests run at 2.5–9.5%; allow for about 7–9% at moderate coherence.
- Pooling raises power most where sites are independent (14% → 60% for a 1-SD trend); with coherence 0.5 it
  doubles it. Shared weather is shared noise.
- The estimated coherence after bias correction is 0.49 (true 0.5) and 0.82 (true 0.8).
- Pooling β cuts per-site β RMSE from 0.20–0.22 to 0.14–0.16 when the true βs differ, and to 0.03 when they are
  equal.

**On real rivers** (`validation/usgs/regional.py`, the 9 Chesapeake Bay rivers; 1,209 to 100,380 draws, enough for a seed error of 0.05
standard errors): estimated coherence between sites is 0.14–0.62. The common regional C–Q drift is significant for NO3, TP, SRP, DO
and DOC (p ≤ 0.0003). The common regional trend is significant only for DOC (+4–5% per decade, p = 0.01–0.02). SSC rises by
about 11% per decade in the flow-adjusted model, which is borderline: p = 0.053, and 0.036 with a second seed. The naive meta-analysis
would also have reported regional declines in NH4 and SRP (p = 0.0001–0.03 in both models), and a rise in SSC
(p = 0.001–0.009), that the bootstrap test does not support (p = 0.05–0.48).

### How much the pooled estimate depends on the random draws

Each site's weight comes from the correlation of the sites' trend errors, which is estimated from the B bootstrap draws. Another seed
gives other draws, other weights and another estimate. This was found when a rerun of the Chesapeake nitrate trend gave −4.1% per
decade instead of −6.2%. ([protocol](../validation/simulation/POOLING_WEIGHTS_PROTOCOL.md),
[results](../validation/simulation/POOLING_WEIGHTS_RESULTS.md); `pooling_weights.py`)

SD of the estimate over 10 seeds, in standard errors, in 20 simulated trend-free regions of each size (coherence 0.5, B = 199):

| Sites | Common: median region (largest) | Random effects: median region (largest) |
| :---: | :---: | :---: |
| 8 | 0.12 (0.24) | 0.11 (0.20) |
| 20 | 0.24 (0.39) | 0.19 (0.37) |

- **The size is predictable for the common estimate:** √(Q/B) standard errors, with Q the heterogeneity statistic of the sites. Observed over
  predicted was 0.87 with 8 sites and 0.96 with 20. `regional_test` prints this error and the B that makes it small.
  For the random-effects estimate the formula is too large (0.78 with 8 sites, outside the margin fixed in advance), so it is not printed.
- **A p-value near 0.05 can change sides.** With 20 sites and B = 199 this happened between seeds in 4 of the 20 regions (common) and 3 of 20 (random effects).
- **Two other ways to set the weights were tested, and neither was adopted.** Weights computed from the noise model do not reproduce the present ones,
  because the draws' t-values are less correlated than the formula says. Separate draws for the weights passed with 8 sites but missed
  the criterion with 20.

**The pooled results of this section and §20 were therefore computed again**, each with the number of draws that `draws_needed(0.05)` asks for
(rule and checks fixed first, [protocol](../validation/simulation/POOLING_WEIGHTS_PROTOCOL.md), amendment 15; every change in
[rerun_output.txt](../validation/simulation/pooling_weights/rerun_output.txt), from `pooling_rerun.py`):

| | Chesapeake, 24 tests | North Island, 58 groups |
| :--- | :---: | :---: |
| Draws before | 499 | 199 |
| Draws now: median (range) | 5,847 (1,209–100,380) | 3,373 (499–27,084) |
| Common estimate moved by, root mean square (largest), in SE | 0.20 (0.51) | 0.24 (1.06) |
| Random-effects estimate moved by, root mean square (largest), in SE | 0.09 (0.35) | 0.13 (0.31) |
| Common p ≤ 0.05: before, now | 7, 7 (the same tests) | 15, 16 (one left, two came in) |
| Random-effects p ≤ 0.05: before, now | 4, 4 (the same tests) | 9, 11 (two came in) |
| SD between two seeds now, in SE: common (limit 0.05), random effects (limit 0.10) | 0.045, 0.039 (21 of the tests; three are running) | 0.038, 0.035 |

- **499 draws were enough in only 3 of the 82 groups.** Real sites have different trends, which raises Q, so they need more draws than the
  trend-free simulations above.
- **No Chesapeake conclusion changed.** In the North Island, the results that changed sides of 0.05 are listed in
  [LAWA_RESULTS.md](../validation/nz/LAWA_RESULTS.md) §4. Results this close to 0.05 are weak evidence with any number of draws.

### Confidence that most sites change in one direction

`aggregate_direction.py` (9 sites, 25 years each; 200 regions per row, B = 199). Snelder, Fraser and Whitehead
(2022) summarise a domain by C_T, the confidence that more than half of its sites truly change in the modal
direction. The test asks whether C_T means what it says. Each site gets its own true trend, drawn from one of
three spreads: weak trends with no regional tendency, weak trends tilted upward, and clear trends with no regional
tendency. A claim is right when its direction matches the true majority direction.

The criterion was fixed before any run. The joint-draw C_T of `regional_test` would be reported if, for independent
sites and for coherence 0.5 and 0.8, claims above 0.90 were right at least 90% of the time and claims of 0.67–0.90
at least 67% of the time (each allowing two Monte Carlo standard errors). It failed.

Share of claims that were right (number of claims in brackets), the three trend spreads pooled:

| Sites' noise | C_T > 0.90: Mann–Kendall, Snelder formula | the same with the Douglas correction | `fgta_wq`, joint draws | C_T 0.67–0.90: `fgta_wq`, joint draws |
| :--- | :---: | :---: | :---: | :---: |
| independent | 79% (394) | 80% (360) | 92% (130) | 79% (274) |
| coherence 0.5 | 71% (472) | 73% (430) | **78%** (125) | 70% (305) |
| coherence 0.8 | 62% (486) | 63% (420) | **74%** (136) | **60%** (274) |
| regional 1/f^1.4 + local 1/f^0.8 (not a criterion) | 60% (531) | 60% (498) | 66% (187) | 57% (238) |

- **The C_T reported by New Zealand trend assessments is overconfident even for independent sites.** That C_T is
  built from Mann–Kendall site confidences with Snelder's formula. Above 0.90 it is right 79% of the time with
  independent sites, and 62–73% of the time with shared noise. The Douglas correction for cross-site correlation
  barely helps, because it uses the correlation of the observations, not of the trend errors.
- `fgta_wq` site confidences fix the independent case: 92–96% right above 0.90, whether combined with Snelder's
  formula or through the joint draws.
- **No version is calibrated when sites share noise.** For that reason `regional_test` does not report C_T. It
  reports only the share of site estimates in the modal direction. The C_T values stay available in
  `RegionalResult.direction` for research and comparison. The calibrated regional statement is the pooled
  estimate above.
- Likely reason (post hoc, not tested): the joint draws read each site's true change as fixed and unknown, so a
  shift that shared noise gives every site at once looks like a regional tendency. Site trends that are weak and
  scattered around zero then make the majority direction close to a coin toss. The pooled test asks a different
  question, whether the regional mean change is zero, and it is calibrated.

## 9. Decomposition

`decomposition_recovery.py` (150 records; season + 0.3 × same-day log Q + storage + 1-SD trend + 1/f^1 residual +
nugget; 10 years of flow lead-in). Median R² of each recovered component against the truth:

| True storage | Flow | Storage | Trend | Slow 1/f (> 1 year) | Trend 95% CI coverage | Median β (true 1.0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| one of the two filters | 0.99 | 0.98 | 0.73 | 0.57 | 89% | 1.05 |
| gamma store (misspecified) | 0.99 | 0.86 | 0.60 | 0.26 | 89% | 1.14 |

Same-day flow and storage are recovered well. The slow parts (storage, trend, slow 1/f) compete for the same
long-period variance, so their split is only moderately accurate, and worse when the true store is not one of the
two filters. Show them together, and use the bootstrap test for inference on the trend.

## 10. Bands, loads and flow-normalised change

**Band coverage** (`uncertainty_bands.py`; 200 records per scenario, B = 200 draws, for which a perfectly
calibrated pointwise 90% band covers 0.891 on average). Share of days, or water years, whose true value lies
inside the 90% band:

| Quantity | Storage terms exact | 1/f^1.5 residual | Storage misspecified |
| :--- | :---: | :---: | :---: |
| flow component | 0.885 | 0.885 | 0.890 |
| storage component | 0.885 | 0.877 | *0.503* |
| linear trend | 0.910 | *0.845* | 0.895 |
| slow 1/f | 0.907 | 0.871 | 0.858 |
| daily concentration (and daily load) | *0.862* | 0.913 | *0.829* |
| **water-year load** | **0.894** | **0.892** | **0.888** |
| **water-year mean concentration** | **0.902** | **0.886** | **0.899** |

Water-year loads and mean concentrations are calibrated in every scenario. Daily bands are slightly optimistic.
Component bands need a correct storage form; loads do not. Fixing the noise parameters at their best fit instead
of integrating over them under-covers everything by 3–5 points.

**Flow-normalised change** (`flow_normalised_change.py`, 200 records per scenario, B = 200):

| Scenario | True flux change | Coverage | Band excludes 0 | True concentration change | Coverage | Band excludes 0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| no change, β 1 | 0% | 0.950 | 0.050 | 0% | 0.945 | 0.055 |
| trend, β 1 | −62% | 0.950 | 0.330 | −62% | 0.945 | 0.340 |
| C–Q drift only | +58% | 0.950 | 0.135 | +22% | 0.945 | 0.065 |
| no change, β 1.5 | 0% | 0.910 | 0.090 | 0% | 0.915 | 0.085 |
| trend, wrong storage shape | −62% | 0.905 | 0.215 | −62% | 0.905 | 0.205 |

The change bands are calibrated or slightly conservative (0.905–0.95 against 0.891); with no change a change is
flagged in 5–9% of records.

**Moving flow window** (`moving_flow_window.py`; flows that get wetter or drier by 0.8 SD of log Q over 25 years;
15-year window): total and C–Q-part coverage 0.935–0.97, flow-regime part 0.87–0.90. The C–Q part flags a change in
4.5–5% of records when there is none, even while flows trend strongly. Reading the stationary band as the total
change is wrong whenever flows move: it covers the true total in only 55–63% of records.

## 11. Catchment memory

`catchment_memory.py` (25 years of monthly samples after 10 years of flow).

**Flow memory** (200 records per row, B = 99):

| Truth | Store detected | 95% range covers τ | Median τ̂ / τ |
| :--- | ---: | ---: | ---: |
| no store | 4% | – | – |
| 7-day store | 98% | 0.93 | 1.00 |
| 60-day store | 94% | 0.92 | 1.00 |
| 365-day store | 80% | 0.94 | 1.00 |
| 7-day + 365-day stores | 99% (second store 60%) | 0.77 (slow store 0.91) | 1.4 |

**Travel-time scale τ0** (gamma noise, α between 0.4 and 0.6; pooled = groups of 10 catchments):

| True τ0 | Site range covers | Site upper end open | Pooled range covers | Pooled range (median) |
| :--- | ---: | ---: | ---: | :--- |
| 1 yr | 0.96 | 85% | 1.00 | 0.5–2 yr |
| 4 yr | 0.98 | 97% | 0.90 | 2–24 yr |
| 16 yr | 0.94 | 94% | 0.95 | 2–64+ yr |
| none (1/f) | 0.96 | 96% | 0.95 | 4–64+ yr |

A single site's upper end is open in 85–97% of records: single-site washout times are lower limits. The
washout tools are labelled **experimental**: these simulations share the method's assumptions (white inputs, a solute
that moves with the water), and no washout time has been compared with a real shut-off. On real records the "at least"
time to a 50% fall has a median of 41 days (68 US records) and 25 days (682 LAWA records), the slow end is open in 84%
and 94%, and the "at least" time reaches a year in 12% and 6% (from the two `results_rows.csv` files). The
heterogeneity test is weak: it rejected only 0–5% of pools that mixed 1-year and 16-year catchments, so pool only
catchments with physical reasons to share a travel-time scale.

**Flow-independent share** (200 records per row, B = 99): bias ≤ 0.011; 95% intervals cover 0.92–0.96; a lower
limit above 5% in 0% of records when the true share is 0, and in 92–100% when it is 15% or 40%.

### False detections by `flow_memory`

Does `flow_memory` report memories that are not there? The rules were written before any code or result
([BANDS_VS_MEMORY_PROTOCOL.md](../validation/simulation/BANDS_VS_MEMORY_PROTOCOL.md),
[`bands_vs_memory.py`](../validation/simulation/bands_vs_memory.py),
[`bands_vs_memory_real.py`](../validation/usgs/bands_vs_memory_real.py)). Default settings, B = 199, 5% level.

**Simulation** (20 years of monthly samples, 400 records per entry). First store: no store in the truth. Second store:
one true 30-day store, so a second one is false.

| Noise | First store | Second store |
| :--- | ---: | ---: |
| 1/f^0.5 | 5.0% | 5.5% |
| 1/f^1.0 | 4.5% | 4.8% |
| 1/f^1.5 | 4.8% | 7.2% |
| steepening: f^−0.3 to 2.5 years, f^−1.8 beyond | 5.5% | **8.2%** |

A rate failed if it was above 5% by a one-sided binomial test at 0.05/8. Only the second store on steepening noise
failed (95% interval 5.7–11.4%). The 7.2% at 1/f^1.5 passed that rule (p = 0.03 against 0.006) but may also be slightly
high. The steepening noise is the shape that gives trend tests 19–30% false positives (§12); no check on the record can
reveal it, so a second store just below the level is tentative.

**Real records with placebo flows** (603 LAWA North Island records at 94 sites, each with the record's own flow terms in
the model and stores built from three unrelated US rivers, 1,809 pairings; intervals resample whole sites): first store
5.0% (3.9–6.2%), second store 3.8% (2.9–4.7%). Both hold their level on real concentration noise.

### Flow bands: tested and not added

Does concentration follow flow at some timescales in a way that the package's flow model misses? That model is
same-day flow with its curvature, season and drift, plus one or two stores from `flow_memory`. The alternative splits
daily log flow into four period bands (2–30, 30–120, 120–548 and 548–1,826 days) and tests each band's coefficient.

**On its own the band test is honest** ([FLOW_TIMESCALES_PROTOCOL.md](../validation/simulation/FLOW_TIMESCALES_PROTOCOL.md)):
3.2–6.5% false positives over 16 simulated checks, steepening noise included, and 4.9% (4.4–5.4%) over 6,604 tests on
603 LAWA records with unrelated US flows. A version that tests against surrogates of the daily flow was also honest,
with less power (mean 0.71 against 0.79).

**It adds nothing to the existing flow model on real rivers.** The bands were tested on top of that model, one at a
time, and a record departs if the smallest of the four p-values is at most 0.05/4. The rules were fixed in advance,
with the burden of proof on the addition:

| Rule | Result | Verdict |
| :--- | :--- | :---: |
| No false departures in simulation (4 cells the model can represent) | 0.8–3.0% | pass |
| At most 7.5% on synthetic records with real dates and flows | 4.9% (3.2–6.7%) of 551 | pass |
| Finds at least half of planted departures (0.05 log10, about 12%, per SD) | 81.7% and 98.7% | pass |
| Real records depart: lower 95% limit above 10% | 5.4% (3.6–7.5%) of 551 | **fail** |
| Departures repeat in the second half of the record: lower limit above 50%, from at least 30 | 59% (36–83%), from 22 | **fail** |

Real records depart as often as records simulated from the existing model, so the bands were not added. This also
supports the existing model: with these records, a test that finds planted departures of about 12% per SD in 20 years
of monthly data sees no sign of a missing flow timescale. Smaller departures, or ones shared by few records, could be
missed.

## 12. The robust noise option

`robust_noise.py` (200 records per row, B = 199). Rejection rate at 5%:

| Noise | Default | Robust noise, posterior null |
| :--- | :---: | :---: |
| 1/f^0.5 | 7.5% | 3.5% |
| 1/f^1.0 | 7.0% | 2.0% |
| 1/f^1.5 | 8.0% | 7.0% |
| two-pool OU | 10.0% | 5.0% |
| heavy-tailed nugget | 3.0% | 1.0% |
| storage-dominated / moderate | 3.0% / 5.0% | 2.0% / 2.5% |
| off-family: three exponential stores | 2.5% | 2.0% |
| off-family: flat below 2.5 yr, steep (f^−1.8) above | **23.5%** | **19.0%** |
| *power*: 1-SD trend, β 1 | 15.5% | 8.0% |

The robust option fixes the two-pool case at half the power. **One noise shape cannot be handled from the data**:
a spectrum nearly flat at short periods that steepens beyond a few years. Every variant gives 19–27% false positives
there. Even with the true shape in the model, the test is calibrated only when that shape gets 99% of the prior
weight.

**How far this reaches** (`steep_long_periods.py`, 200 records per row, B = 199). The noise is f^−0.3 at periods
shorter than a break and f^−s beyond it, with a 25% white share, sampled monthly for 25 years. The table gives the
false-positive rate of the default test at 5%:

| Noise beyond the break | Break at 1 yr | 2.5 yr | 5 yr | 10 yr |
| :--- | :---: | :---: | :---: | :---: |
| f^−1.4 | 8.5% | 13.5% | 16.0% | 10.5% |
| f^−1.8 | 8.5% | **24.0%** | **28.5%** | 16.0% |

For comparison, pure power-law noise (β 0.5, 1.0, 1.5) gives 0.5%, 5.0% and 7.5%. The Monte Carlo SE is 1.5 points.

- **Breaks at 2.5–5 years do the most harm.** The steep part then has only a few cycles in the record. The fitted
  power law sees mostly the flat part: β is read as 0.2–0.6. With a break at 1 year, more of the steep part is
  visible (β 0.7–1.2). With a break at 10 years, less of the steep variance falls inside the record.
- **A longer record helps but does not cure it.** With 50 years, a 2.5-yr break and f^−1.8 give 13.0%, against 24.0%
  with 25 years.
- **The record cannot warn.** The check: add the robust family's broken power laws to the fit, with the trend in the
  model, and see how much the likelihood rises. Set the threshold so that 5% of power-law records are flagged. It
  then flags only 0–4% of these records, fewer than the 5% of power-law records. Nothing in one record tells slow
  steepening from a trend.
- **The real-river placebo test cannot rule it out either.** This question was added after the first results were
  seen (300 records per row, one placebo of each redness per record). On these noises, trend-like (b = 1.5)
  placebos give 4.7–10% false positives, against 8.5–28.5% for the trend itself. With pure power-law noise they give
  2.3–3.7%. With a break at 10 years they give 4.7%, the same as well-modelled noise, while the trend gives 16%.
  Pooled over the 902 real records of §13, §18 and §20, b = 1.5 placebos give 4.4% false positives (95% interval
  3.8–5.2; as-measured design). That excludes the worst shapes in most records. It does not exclude the shape in
  some records, and it does not exclude a 10-year break anywhere. An earlier version of this section said the
  placebo test shows the case is not common; that was too strong.

**A surrogate-data test does not escape it either.** Surrogate methods build trend-free copies of a record that
keep its spectrum exactly, so they need no noise model at all; in theory that makes them exact for any spectral
shape. They were tested on this noise under a protocol written in advance
([SURROGATE_PROTOCOL.md](../validation/simulation/SURROGATE_PROTOCOL.md),
[`surrogate_test.py`](../validation/simulation/surrogate_test.py)), on complete monthly records of 25 years, 400 per
cell, in two versions: copies of the record's residuals with the trend left in (A), and copies of the residuals
after removing the fitted trend (B).

| Noise | surrogate A | surrogate B | fgta_wq |
| :--- | :---: | :---: | :---: |
| 1/f^0.5 / 1/f^1.0 / 1/f^1.5 | 6.5% / 16.5% / 31.5% | 18.8% / 35.8% / 50.2% | 6.0% / 3.8% / 5.5% |
| flat to 2.5 yr, then f^−1.4 / f^−1.8 | 15.2% / 33.8% | 37.5% / 50.2% | 19.8% / 23.5% |
| flat to 5 yr / 10 yr, then f^−1.8 | 30.8% / 14.8% | 47.8% / 34.5% | 30.0% / 20.8% |

- **Neither version helps**, and both are worse than `fgta_wq` on ordinary persistent noise. Neither was added.
- **Version A fails for a reason that cannot be engineered away within the method.** It is exact on noise that
  really wraps round (5.5–5.6% in a check), but a river record is a window of a longer process. When it is
  persistent, its two ends sit at different levels, which the Fourier transform sees as a ramp across the record:
  the very thing the trend test measures. The copies scatter that ramp, so persistence is read as trend.
- **Version B,** "the same spectrum but no trend", flags too many trends even on white noise (13%): removing the
  fitted line removes exactly the variation along the trend, so its copies have too little of it.

**What follows.** A trend p-value can be trusted only as far as the noise does not steepen at periods of a few
years to a decade. Possible causes include multi-year climate cycles, slow land-use legacies, and groundwater lags
longer than the 3-year storage term. Where this happens, no test on that record can separate the steepening from a
trend, and the robust option does not fix it (19%). The same noise raises false detections of a second flow memory to
8.2% ([§11](#false-detections-by-flow_memory)). The evidence then has to come from outside the record:
- a mechanism and a dated cause;
- a longer record;
- agreement across catchments. A test across sites that uses the scatter of the site trends, not their modelled
  errors, does not depend on the noise shape. But it needs the slow noise to be independent between sites, and
  neighbouring catchments share climate cycles.

**Other departures seen in real records** (`stress_tests.py`; 300 records per row, B = 199; 1/f^1 noise with a 25%
white share unless stated). Rejection rate at 5%:

| Record | Default | Robust noise, posterior null |
| :--- | :---: | :---: |
| typical (white share 0.25) | 3.7% | 2.0% |
| white share 0.65 | **7.0%** | 4.0% |
| white share 0.80 | **11.3%** | 6.0% |
| white share 0.90 (beyond the model's 0.8 cap) | **12.3%** | 7.0% |
| noise variance 4× larger in one season than the other | 5.0% | 2.0% |
| noise variance 20× larger in one season | 7.0% | 1.3% |
| one-sided dips: 5% of samples 3 SD low | 5.0% | 2.3% |
| one-sided dips: 10% of samples 2 SD low | 4.3% | 2.0% |
| *power*: 1-SD trend, typical / white 0.80 / seasonal 20× / dips 5% | 14.7% / 47.3% / 22.7% / 16.3% | — |

- **Records dominated by white noise are a weak spot.** When most of the variance is white, the persistent part is
  hard to see: β is read as 0.4–0.8 instead of 1.0, the null simulations carry too little long-period
  variability, and the test rejects 7–12% of trend-free records. The robust option brings this to 4–7%. On the 77
  real records, those with a low β estimate (where such records would show up) have no excess false positives in
  the placebo test (1–6% by β band), so the case is not common there. For a record with β below about 0.6, check
  a headline trend with the robust option.
- **Seasonal variance** of up to 4× is harmless; at 20× the test is slightly liberal (7%, Monte Carlo interval
  4–10%).

**Would modelling seasonal variance add power?** (`validation/usgs/seasonal_variance.py`.) Probably not:
- **It is small in the real records once flow is in the model.** The residual variance of the noisiest calendar
  quarter is a median 1.7 times that of the quietest (interquartile range 1.5–2.1; white noise alone gives 1.3).
  Only 3 of 77 records reach 4×; without the flow terms, 4.
- **It sits in the fast part.** The within-quarter scatter carries the same ratio. The slow, year-to-year part is
  about a tenth of the residual variance, too little to tell whether it changes with season.
- **A seasonal fast part is not worth modelling.** If only the fast scatter (the nugget) changes with season, the
  exact gain from modelling it, with every parameter known, is at most 1% of the detectable trend at a 4× ratio
  and up to 4% at 20×. Persistent wander, not scatter, limits trend detection.
- **A large gain needs the slow wander itself to shrink in the quiet season.** If the whole noise changed by a
  factor of 2, modelling it would cut the detectable trend by 3–12% (β 0.6–1), and by up to 34% at β 1.5. The
  quiet season would then pin the trend down. The data cannot show whether the slow part behaves this way, and if
  it does not, such a model would find trends that are not there. It has not been built.
- **One-sided dips** (dilution, sampling problems) leave the test calibrated and cost no power.
- The robust option is conservative everywhere except where the default fails (1–2% false positives), and costs
  power: use it as a check, not as the default.

## 13. Real rivers: placebo calibration

Simulation can only check the noise shapes someone thought of. The placebo test checks the method on real
rivers, with no ground truth needed: on each of 77 USGS records (10 rivers × 8 constituents, 1995–2025, median 625
samples), the tested signal is an **independent synthetic 1/f^b series** (b = 0.5, 1.0, 1.5; 4 draws each)
sampled on the real sample dates. It cannot be related to the river, so its true effect is zero and the rejection
rate is the real-data false-positive rate. 924 tests per design; intervals resample whole records.

Why random signals stand in for a trend: a test of a column x1 is calibrated when the noise model is right at the
time scales x1 occupies. A linear trend sits at the longest time scales of the record, and so does a red
(b = 1.5) placebo, which is a slow wander of a different shape in every draw; regressing on such a series is the
classic setting for spurious significance (Granger and Newbold 1974). A real record cannot be placebo-tested with
the trend itself, because its true trend is unknown. The trend is covered by known changes added to the real
records (§14), and by the out-of-sample test (§18). A misfit of the noise model that affects a straight line but no
red placebo would not be caught here.

`placebo_calibration.py` (flow- and storage-adjusted design with log Q and (log Q)²):

| Test | All placebos | b = 0.5 | b = 1.0 | b = 1.5 (trend-like) |
| :--- | :---: | :---: | :---: | :---: |
| **fgta_wq** | **5.3%** (3.8–6.9) | 6.5% | 4.5% | 4.9% |
| GLS with AR(1) errors | 8.1% (6.4–9.8) | 5.8% | 9.1% | 9.4% |
| OLS + 200-day block bootstrap (WRTDS-style) | 11.0% (9.0–13.2) | 7.1% | 9.7% | 16.2% |
| OLS | 17.2% (14.2–20.5) | 7.5% | 14.9% | 29.2% |

**Confidence in direction** on the same placebo tests. C is about 1 − p/2, so the share of placebo results above
each word's threshold is the share with p below 2 × (1 − threshold); with no real effect it should be 66%, 20% and
10%:

| Test | Likely or higher (C > 0.67) | Very likely or higher (C > 0.90) | Highly likely (C > 0.95) | Highly likely, b = 1.5 placebos |
| :--- | :---: | :---: | :---: | :---: |
| expected | 66% | 20% | 10% | 10% |
| **fgta_wq** | **66.5%** | **18.8%** | **9.6%** | **8.1%** |
| GLS with AR(1) errors | 70.7% | 22.9% | 14.1% | 15.3% |
| OLS + 200-day block bootstrap (WRTDS-style) | 72.2% | 28.9% | 18.1% | 23.7% |
| OLS | 75.2% | 34.8% | 23.8% | 34.7% |

The words therefore mean what they say on these rivers. A confidence computed from a test that ignores
persistence calls an unrelated trend-like signal "highly likely" up to 3.5 times too often. (C is computed here
as 1 − p/2 from the stored two-sided p-values; the report's C uses the one-sided count, which differs only by
Monte Carlo noise.)

`trend_designs.py` (the `site_report` designs, with the C–Q drift term):

| Design | False positives | b = 0.5 / 1.0 / 1.5 | p-value quantiles 5 / 10 / 25 / 50% |
| :--- | :---: | :---: | :---: |
| flow-adjusted (default) | **5.1%** (3.6–6.8) | 6.8% / 4.5% / 3.9% | 0.046 / 0.095 / 0.250 / 0.495 |
| flow- and storage-adjusted (default) | **4.8%** (3.2–6.4) | 6.2% / 3.6% / 4.5% | 0.055 / 0.100 / 0.265 / 0.505 |
| flow-adjusted, rich flow terms | 4.5% (3.2–6.2) | 5.2% / 4.9% / 3.6% | 0.051 / 0.110 / 0.245 / 0.508 |
| as measured (no flow terms) | 5.1% (3.6–6.7) | 4.5% / 6.2% / 4.5% | 0.046 / 0.105 / 0.265 / 0.500 |

- **The noise model holds on real rivers.** p-values are uniform, so the test is right at any α (at α = 0.10 it
  rejects about 10%). The standard methods over-reject most for red, trend-like signals, which is the case that
  matters for trends.
- **Without flow the test is still calibrated.** The as-measured model has no flow terms: the noise model absorbs
  the wet and dry years, with a higher β. It is less sensitive than the flow- and storage-adjusted model (median
  detectable trend 52% per decade against 33%, §16) and answers a different question
  ([interpreting results](interpreting_results.md#which-question-each-model-answers)).
- By constituent (12 placebos per record, so ±3–4 points each): 1–9%. Total phosphorus is highest (9.2%, two
  designs), dissolved oxygen and turbidity lowest (1–3%).
- **Which flow terms.** All designs are calibrated, so the choice is about power. The rich flow terms widen the
  flow-adjusted interval: the minimum detectable trend is 12% larger on average, and 20% or more in 20 of 67
  records. Their curvature and seasonal terms remove storm-scale variance, so the residual looks more persistent.
  With the storage terms the designs are equivalent. Trend estimates barely move between designs (rank correlation
  0.98–0.99).

## 14. Real rivers: injected changes

The placebo test shows that the tests do not find changes that are not there. This check asks whether they find
changes that are there, and measure them correctly, on real records. `injected_trends.py` multiplies each of the 68
log-scale records (dissolved oxygen, on a linear scale, is left out) by a known change. The real noise, sample dates,
flows, censoring and reporting limits stay. A value pushed below the record's reporting limit becomes "< limit".
`site_report` runs with its defaults (B = 499) on the original and on each changed record, with the same random
seed, and the result is the difference between the two runs.

| Change | What is injected |
| :--- | :--- |
| gradual decline | −30% per decade over the whole record |
| gradual rise | +43% per decade (the same size on the log scale) |
| step | −40% at 60% of the record; the date is not given to the method |
| effluent-like cut | ramped in from 2005 to 2010: concentration falls by 50% × Qm / (Q + Qm), with Q the flow on the sample day and Qm the median flow; 25% at median flow, up to 50% at low flow, little at high flow, as after a wastewater upgrade |

The baseline runs reproduce the p-values of the §16 results table exactly. No run failed.

**Gradual change.** Share of records with the change detected in the right direction, against the power each
record predicted for itself from its unchanged version:

| Model | Predicted power | Decline found | Rise found | Mean | Uncensored: predicted / found | With non-detects: predicted / found |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| as measured | 63% | 69% | 54% | 62% | 73% / 78% | 57% / 52% |
| flow-adjusted | 65% | 69% | 54% | 62% | 66% / 64% | 64% / 60% |
| flow- and storage-adjusted | 80% | 87% | 65% | 76% | 82% / 80% | 78% / 73% |

- **The trend estimate moves by the injected change.** In the 25 uncensored records it moves by exactly −30% or
  +43% per decade, with β unchanged (to 10⁻¹⁴): the trend is a coefficient of the model, so this follows from
  the method's construction. In the 43 records with non-detects the median shift is −29.8% (5–95%: −39 to −24) and
  +42.5% (+32 to +48). Part of a rise is hidden where values stay "< limit".
- **What a record says it could detect, it detects.** Detection matches the predicted power within 1–4 points
  on average. The records carry real trends of their own, mostly declines, which add to the injected one, so
  declines are found more often than rises. Records with non-detects find 4–5 points fewer than predicted.
- **No wrong answers.** No detection contradicts the record's net trend (baseline estimate plus the injected
  change; 408 tests). Two flow- and storage-adjusted runs report a decrease after a rise was injected (James and
  Potomac SRP). Both records already fall by 45–52% per decade, more than the injected rise, so their net trend
  is still a decline and a decrease is the right answer. "No change larger than the margin" (−20% to +25%) was stated 8 times. In each case the record's own trend cancels most of the injected one, so its net
  trend (baseline estimate plus the injected change) is inside the margin, and the statement is right.
- **Flow-normalised change is accurate.** First water year to last, the injected change is −64% (rise +181%). The
  estimated change moves by −64% (+171 to +172%), with a median error of 0.0 and an interquartile range within ±4%,
  for both concentration and flux.

**Step.**

- **The scan finds 44% of the −40% steps** (60% of uncensored records, 35% of those with non-detects; 6% of
  unchanged records). Dates of the steps found are accurate: median error 0.09 years, within a year in 80%. The
  90% date interval covers the true date in 87–88% (simulation: 91–95%).
- **Read the size interval as rough.** Steps found are larger than the truth (median −47% against −40%): a small
  step is found only when noise makes it look bigger. The 90% size interval covers the true size in 71% of
  records (63% of the steps found; simulation: 83–93%). Part of the shortfall is the records' own trends, which a
  scan for a step without a trend reads into the step.
- **The trend tests report a step as a trend** (40–59% detected a decrease, against 10–13% unchanged; the slope moves
  by about −20% per decade). β barely moves (+0.03 to +0.08): a step is not mistaken for persistence.
- **Flow-normalised change overstates a step.** Its smooth part is a straight line (plus the C–Q drift), and a
  straight line through a step overshoots at the ends: −47% against the true −40% first to last water year. Use
  the step scan, or a known-date step test (§6), for the size of a step.

**Effluent-like cut.**

- **Flow normalisation gets it right.** True first-to-last change −22% in concentration and −12% in flux (the cut
  acts at low flows, where little load moves); estimated −23% and −10%.
- **The trend tests find it less often** than a gradual 30% per decade change: 41% of records with the flow- and
  storage-adjusted model (13% unchanged), 19–25% with the other two. The cut is smaller (it moves the trend
  estimate by about −10% per decade) and confined to 2005–2010. When the date of an upgrade is known, the
  known-date tests of §6, including the change in the concentration–flow relation, are the sharper tool. This
  study did not test them.

## 15. Real rivers: comparison with WRTDS

`validation/wrtds/` runs EGRET 3.0.12 (WRTDS and WRTDS-K) and `fgta_wq` on the same 77 records.

**Prediction of held-out samples** (`compare_prediction.py`; every sample held out once; 44,682 held-out samples).
Two designs: random 5-fold (gap filling) and whole calendar years held out. Skill = 1 − MSE / MSE(WRTDS), median
over records:

| Method | Random: skill | Best of 5 | Beats WRTDS-K | 90% coverage | Years: skill | Best of 5 | Beats WRTDS-K | 90% coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WRTDS | 0 | 10/77 | 29% | 0.90 | 0 | 17/77 | 78% | 0.88 |
| WRTDS-K (AR(1) residual kriging) | +3.3% | 12/77 | — | **0.84** | −0.8% | 6/77 | — | 0.86 |
| fgta_wq mean model only | −11.7% | 0/77 | 13% | 0.94 | −7.1% | 4/77 | 29% | 0.93 |
| fgta_wq + kriged 1/f residual | +6.5% | 11/77 | 69% | 0.91 | −2.4% | 2/77 | 44% | 0.91 |
| **fgta_wq + storage + kriged 1/f** | **+10.0%** | **44/77** | **82%** | 0.91 | **+5.2%** | **48/77** | **71%** | 0.91 |

- The full model is the best predictor in both designs. Gains are largest for flow-history-driven constituents
  (carbon +29%, phosphorus +10–17%).
- WRTDS-K's 90% intervals are too narrow (84–86% coverage); fgta_wq's cover 91%.
- WRTDS-K adds nothing for whole missing years, because its AR(1) correlation has decayed after a year; the 1/f
  residual and the storage terms still carry information that far.
- `prediction_flow_terms.py` adds the rich flow terms: the best predictor in 60 of 77 records for random gaps
  (+15.8%) and 51 of 77 for whole years (+9.8%), with 91% interval coverage. Without the storage terms whole-year
  skill falls from +11% to +3%.

**Trend agreement** (WRTDS flow-normalised concentration trend against the fgta_wq flow-adjusted trend, both per
decade, fgta_wq trends from the §16 site reports): rank correlation 0.80 (0.83 with the storage-adjusted trend),
same sign in 79% of records; the WRTDS trend lies inside the fgta_wq 95% interval in 76 of 77 (just outside in
Pamunkey SRP: −39% against an interval of −39 to −9%); all 10 records significant in fgta_wq have the same sign in
WRTDS. The 16 sign disagreements are all far from significant in fgta_wq (p ≥ 0.43), mostly turbidity and
sediment.

**Annual loads** (`loads_and_flow_normalisation.py`; 59 records of NO3, NH4, TP, SRP, SSC and DOC; 1,702 water
years):

| | Total flux, fgta_wq / WRTDS-K | Log-flux correlation with WRTDS-K | WRTDS-K inside the fgta_wq 90% band | Band half-width |
| :--- | :---: | :---: | :---: | :---: |
| all (median over records) | 0.98 | 0.99 | 89% | ±15% |

WRTDS without kriging runs 6% higher (13–14% for TP and SSC), and its annual fluxes fall inside the band in only
64% of years. Swapping the rich flow terms for the plain ones changes the total flux by a median of 0.6%, but by
more than 10% in 5 of 59 records: model structure at extreme flows is a separate uncertainty, not in the bands.

**Flow-normalised change** (first to last full water year, the same 59 records):

| | Rank correlation with WRTDS | Same sign | WRTDS change inside the fgta_wq 90% band | Band excludes 0 | Of those, WRTDS same sign |
| :--- | :---: | :---: | :---: | :---: | :---: |
| flux | 0.72 | 73% | 88% | 12 / 59 | 12 / 12 |
| concentration | 0.85 | 85% | 97% | 20 / 59 | 19 / 20 |

With a moving 15-year flow window (against EGRET's generalised flow normalisation), total and C–Q changes agree as
well (rank correlation 0.72–0.86). The flow-regime part agrees less well (EGRET inside the band in 58–63% of
records), because it depends on the concentration–flow curve at extreme flows, which the two methods model
differently. Treat a large flow-regime part as uncertain.

### The USGS's published national trends, re-tested

Oelsner et al. (2017) published flow-normalised concentration trends for US rivers from WRTDS. Each trend comes with
a likelihood from the WRTDS bootstrap test: 200-day blocks, 100 replicates, likelihood about 1 − p/2. The trends
cover four periods ending in 2012. `fgta_wq` re-tested the same samples, from the USGS data releases
([protocol](../validation/usgs/NATIONAL_TRENDS_PROTOCOL.md), written before any `fgta_wq` result on these records;
script [validation/usgs/national_trends.py](../validation/usgs/national_trends.py); output
[validation/usgs/national_trends_output.txt](../validation/usgs/national_trends_output.txt)).

- **Records:** 8,389 accepted trends. 7,777 trends at 1,236 sites in 19 constituents were analysed. Left out:
  - 476 without NWIS daily flow on every sample day (296 of them at 13 trend gauges: 5 with no NWIS daily record for
    the period, 8 with IDs that are not USGS gauges);
  - 136 with more than 2,300 sample days, beyond the tested range.
- **Data:** NWIS flows matched the release's flows on sample days in all but one trend. There was a median of 142
  samples per trend, and 32% of trends have non-detects.
- **Model:** the comparison model is `fgta_wq` flow-adjusted, because it asks WRTDS's question: did concentration
  change at a given flow? B = 199.
- **A miscount:** the protocol gave 1,234 sites, counted by the 8-digit station number. Counting the release's full
  site IDs gives 1,292.

| Confidence in direction | Published (WRTDS bootstrap) | `fgta_wq` flow-adjusted | `fgta_wq` flow and storage | `fgta_wq` as measured |
| :--- | :---: | :---: | :---: | :---: |
| highly likely (> 0.95) | 53.1% | 18.3% | 19.2% | 13.4% |
| very likely (0.90–0.95) | 9.6% | 9.5% | 10.8% | 8.9% |
| likely (0.67–0.90) | 24.5% | 39.1% | 39.4% | 40.5% |
| as likely as not | 12.8% | 33.1% | 30.6% | 37.2% |

- **Of the 4,132 published "highly likely" trends, `fgta_wq` calls 30% highly likely.** It calls 13% very likely,
  39% likely and 18% as likely as not. Published as significant at α = 0.1: 53%; `fgta_wq` flow-adjusted: 18%.
- **The direction rarely differs where both are confident.** Among trends both rate very likely or more, 8 of 1,903
  (0.4%) disagree. Among trends both rate likely or more, 5.2% disagree. Sizes agree moderately: the published
  change and `fgta_wq`'s change over the same years have a rank correlation of 0.63 and the same sign in 83%.
- **It holds in every period.** The published "highly likely" share runs from 70% (1972 and 1982 to 2012) to 43%
  (2002–2012). `fgta_wq`'s runs from 32% to 12%.
- **The drop is largest for the most persistent constituents.** Across constituents, median β and the fall in the
  "highly likely" share have a rank correlation of 0.63. Organic carbon (β 1.1–1.2) falls from 39–46% to 5–6%.
  Suspended solids (β 0.80) falls from 28% to 12%.
- **The expectations were set in advance.** The protocol expected 20–30% "highly likely" from `fgta_wq`; it gave
  18%. It expected fewer than 2% direction disagreements among very likely trends; there were 0.4%. It expected a
  larger drop for more persistent constituents; there was.

There is no ground truth here; calibration comes from the placebo tests. In §13, a WRTDS-style 200-day block
bootstrap called an unrelated signal "highly likely" 18% of the time instead of 10%. `fgta_wq` gave 9.6%. The two
methods also estimate different things. WRTDS reports the change in a smooth curve fitted to the whole record;
`fgta_wq` fits a linear trend to the period only. So size and sign can differ where the history is curved. The
direction of the published trends mostly stands. Their stated confidence is too high, most of all for
persistent constituents and long periods.

### Head-to-head on 120 fresh records

A larger comparison, designed to settle which method suits which task. The verdict rules were fixed before any
result ([protocol](../validation/wrtds/HEAD_TO_HEAD_PROTOCOL.md)). Scripts and outputs are in `validation/wrtds/`:
`head_to_head.py` (arenas A and B), `sensor_loads.py` (C) and `prediction_fresh.py` (D), each with its
`*_output.txt` and `*_rows.csv`.

- **Records:** 120 USGS records, none used in developing `fgta_wq`: 18 constituents at 120 gauges, all accepted for
  the national study's 1992–2012 trend period. Median 175 samples; 34% have non-detects.
- **WRTDS:** EGRET 3.0.12 with the national settings. Its trend test is EGRETci's block bootstrap (`runPairsBoot`,
  100 replicates, 200-day blocks), on the change in flow-normalised concentration from water year 1993 to 2012.
- **`fgta_wq`:** `site_report` defaults, flow-adjusted and flow- and storage-adjusted.

**Arena A: records with no trend.** Each record's WRTDS surface, read at the middle year, gives a trend-free truth
with WRTDS's own concentration–flow–season shape. Noise from five generators is added, keeping the record's dates,
flows and censoring. Each generator is one method's assumption, or neither's. There are 354 records per generator.

| Noise | Whose assumption | WRTDS bootstrap | `fgta_wq` flow-adjusted | `fgta_wq` flow and storage |
| :--- | :--- | :---: | :---: | :---: |
| G1 independent | WRTDS's surface fit | 4.2% (2.3–6.2) | 4.5% (2.5–6.5) | 4.0% (2.0–5.9) |
| G2 daily AR(1), ρ = 0.9 | WRTDS-K | 4.8% (2.8–7.1) | **1.4%** (0.3–2.8) | **1.4%** (0.3–2.8) |
| G3 1/f^β + nugget, fitted to the record | `fgta_wq` | **33.3%** (28.0–39.0) | 6.5% (4.0–9.3) | **6.8%** (4.2–9.3) |
| G4 the record's WRTDS residuals, in 5-year blocks | neither | **7.6%** (4.5–11.3) | **0.3%** (0.0–0.9) | **0.3%** (0.0–0.9) |
| G5 G3, plus a concentration–flow slope that rotates | WRTDS's strength | **35.9%** (30.2–41.5) | 3.7% (2.0–5.6) | 5.4% (3.1–7.6) |

Rejection rate at α = 0.05, with 95% intervals that resample templates. Bold: outside the protocol's calibrated
range, 3.5–6.5%.

- **WRTDS's bootstrap over-reports trends in persistent noise.**
  - Under G3 and G5 a third of trend-free records come out significant, and 42–43% are called "highly likely",
    against 10% expected. Its 200-day blocks cannot carry correlation that lasts for years.
  - Under its own real residuals (G4) it rejects 7.6%. The protocol said in advance that G4 flatters WRTDS: the
    7-year window absorbs slow variation, so these residuals carry less persistence than the record itself.
- **`fgta_wq` never exceeds 6.8%, but it is conservative under G2 and G4.**
  - Both generators have little variance at periods longer than a few years. Their power at shorter periods still
    reads as persistence: the median β is 0.49 under G2 and 1.05 under G4. The fitted power law then assumes more
    variance at the 20-year scale of the trend than the noise has.
  - This diagnosis was made after the results.
  - On real records the placebo test of §13 rejects 4.8–5.1%, so real records do not behave like G2 or G4 at long
    periods. This arena cannot show that by itself.

**Arena B: known changes added to 118 of the real records.** The other 2 have no sample in water year 2012, which
WRTDS's test needs.
- **The changes:** ±40% from water year 1993 to 2012, in three shapes: a linear ramp, a step at mid-window and a late
  ramp (flat for two-thirds of the window).
- **Detection:** significant in the injected direction, averaged over both signs.
- **Equal false positives:** each method's α that gives 5% false positives under G4, as the protocol fixed (WRTDS
  0.033; `fgta_wq` 0.33 flow-adjusted, 0.22 with storage).

| Shape | WRTDS, α 0.05 | `fgta_wq` flow-adj., α 0.05 | WRTDS, equal false positives | `fgta_wq` flow-adj., equal false positives | `fgta_wq` flow + storage, equal false positives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| linear ramp | 71.7% | 41.2% | 67.8% | 64.8% | 64.8% |
| step | 76.3% | 20.3% | 70.3% | 60.2% | 59.7% |
| late ramp | 69.5% | 15.3% | 64.0% | 57.2% | 41.5% |

| Size error, natural-log units (target ±0.336) | WRTDS: median abs. | RMSE | `fgta_wq` flow-adj.: median abs. | RMSE |
| :--- | :---: | :---: | :---: | :---: |
| linear ramp | 0.000 | 0.224 | 0.000 | 0.085 |
| step | 0.091 | 0.256 | 0.060 | 0.159 |
| late ramp | 0.049 | 0.132 | 0.034 | 0.140 |

- **Detection at the stated α:** WRTDS finds far more changes. But under persistent noise that same α gives 33–36%
  false positives (arena A).
- **Detection at equal false positives:** `fgta_wq` finds 3 points fewer linear ramps (95% interval −8.8 to +2.1),
  within the protocol's 5-point margin.
  - It finds 7–10 points fewer steps and late ramps (flow-adjusted).
  - With storage terms it finds 22 points fewer late ramps.
- **Size, linear ramps:** both methods are exact on uncensored records, because both estimates are linear in the
  log concentrations. That is why the median error is 0. The errors come from censored records, where `fgta_wq`'s
  RMSE is 0.085–0.100 against WRTDS's 0.224.
- **Size, curved changes:** `fgta_wq` reports a linear trend.
  - It overstates the step by a median 18% and understates the late ramp by 9%. The protocol expected a 1.5-fold
    overstatement of the step, as ordinary least squares gives. GLS under persistent noise gives more weight to the
    ends of the record.
  - Even so, its median error is smaller than WRTDS's for both shapes.
  - WRTDS has the smaller RMSE for the late ramp. For curved changes, `fgta_wq`'s known-date step and ramp tests
    (§6) are meant for this, as is a trend with a bend (`bend_test`, §20): at the true date the slope since the bend is found in
    64% of late changes where the straight trend finds 17% (79 of these records, without non-detects).

**Arena C: annual nitrate loads against measured loads.** The truth is USGS sensor nitrate × discharge at 32 sites.
Grab samples are taken from the sensor record, weekly at 32 sites and monthly at 12. Each method estimates
water-year loads.

| Grabs | WRTDS median abs. error | WRTDS-K | `fgta_wq` | `fgta_wq` / WRTDS-K (95% interval) | `fgta_wq` / WRTDS | `fgta_wq` 90% band covers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| weekly (440 site-years × replicates) | 7.5% | 1.6% | 1.7% | 1.06 (0.80–1.27) | 0.22 (0.14–0.30) | 91% |
| monthly (422) | 12.0% | 7.8% | 7.6% | 0.98 (0.67–1.36) | 0.64 (0.41–0.88) | 86% |

- **`fgta_wq` against WRTDS-K: not resolved.**
  - The median errors are nearly equal, but each interval is wider than the protocol's 0.9–1.1. So it supports
    neither "as accurate" nor "more or less accurate".
- **`fgta_wq` against WRTDS without kriging:** clearly more accurate.
- **Bands:** `fgta_wq`'s 90% bands cover the measured load in 91% (weekly) and 86% (monthly) of years. EGRET gives
  WRTDS-K no interval for a year's load.
  - On these larger US rivers the bands hold much better than on the short, flashy New Zealand records of §19.
- **Sensitivity check:** without the 21 sites used in earlier trend tests, 11 weekly sites remain, and the results
  are similar (ratio to WRTDS-K 0.53, 0.39–1.15). Only one monthly site remains, so its interval means nothing.
- **Drops:** 8 monthly runs, at 4 sites, had too few grabs for WRTDS's minimum of 100 samples. They were dropped
  for all methods, and one of the 13 monthly sites lost every replicate.

**Arena D: held-out prediction on fresh records.** This repeats the §15 design on 84 of the fresh records (22,153
held-out samples per design). The other 36 have too few samples: EGRET needs 100 in each 80% training set. They
were dropped for every method.

| Method | Random: skill | Best of 5 | Beats WRTDS-K | 90% coverage | Years: skill | Best of 5 | Beats WRTDS-K | 90% coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WRTDS | 0 | 8/84 | 27% | 0.90 | 0 | 19/84 | 73% | 0.88 |
| WRTDS-K | +3.0% | 13/84 | — | 0.88 | −0.7% | 8/84 | — | 0.86 |
| fgta_wq mean model only | −6.6% | 5/84 | 27% | 0.95 | −3.8% | 9/84 | 42% | 0.95 |
| fgta_wq + kriged 1/f residual | +9.7% | 14/84 | 76% | 0.91 | +2.0% | 8/84 | 54% | 0.90 |
| **fgta_wq + storage + kriged 1/f** | **+11.7%** | **44/84** | **76%** | 0.91 | **+3.8%** | **40/84** | **62%** | 0.91 |

- §15's result holds on fresh records: the full model predicts best in both designs, with 91% coverage.
- The margin over WRTDS-K for whole missing years is smaller than in §15: it beats WRTDS-K in 62% of records, not
  71%.

**What the head-to-head shows, against the verdicts fixed in advance.**

- **Trend test: the protocol's full claim is not met.** Its claim was "prefer `fgta_wq` to WRTDS with its bootstrap
  test", which needed four conditions.
  - WRTDS's bootstrap is outside 3.5–6.5% (met).
  - `fgta_wq` detects linear ramps within 5 points of WRTDS at equal false positives (met: −3.0 points).
  - Its median size error for linear ramps is no more than 10% above WRTDS's (met: both are near zero; its RMSE is
    lower).
  - It is calibrated under all five generators. This one failed: it is conservative under G2 and G4, and at 6.8%
    marginally high under G3 with storage terms.
- **The claim the evidence supports:**
  - `fgta_wq`'s stated confidence can be trusted where WRTDS's bootstrap cannot. Its false positives stay at or
    below 6.8% under every noise type, while WRTDS's reach 33–36% when noise persists.
  - At equal false positives the two find linear changes about equally often.
  - `fgta_wq` gives up power at its stated α where the noise has little long-period variance. It also finds fewer
    steps and late ramps than WRTDS at equal false positives.
- **Annual loads:** as accurate as WRTDS-K within the precision of 32 sites, and much more accurate than WRTDS.
  `fgta_wq` also gives bands, which cover 86–91% of measured loads.
- **Prediction:** `fgta_wq` with storage and kriged residual is best, as in §15.
- **Failures, which removed a dataset for both methods:**
  - **2 records, all their datasets:** no sample in water year 2012, which WRTDS's test needs. The eligibility screen
    did not check this.
  - **4 datasets:** too few uncensored samples for EGRET's minimum of 50.
  - **36 records in arena D:** EGRET's minimum of 100 samples per training set.

### Against WRTDSplus with antecedent flow

WRTDS's own extension that uses past flow. A second pre-registered comparison
([protocol](../validation/competitors/COMPETITORS_PROTOCOL.md), study 2), on the head-to-head's records, datasets
and rules. Scripts and outputs are in `validation/competitors/`: `antecedent.py` and `antecedent.R`, with
`study2_scores.txt`, `study2_trend_rows.csv`, `study2_cv_rows.csv` and `arena_c_competitor_rows.csv`.

| | Competitor | Software and settings |
| :--- | :--- | :--- |
| C1 | WRTDSplus, four-dimensional, Z = long-term flow anomaly (trailing year against the whole record; Vecchia) | WRTDSplus 1.0.0 (USGS) on EGRET 3.0.12; window in Z = 3 SD, 15 levels, as in its vignette; trend test `runPairsBoot4D` (100 replicates, 200-day blocks) |
| C1b | the same, Z = mid-term flow anomaly (trailing 30 days against the trailing year) | loads and prediction only |
| C2 | Zhang and Ball (2017): log average discounted flow as a sixth WRTDS term | in WRTDSplus's code, with every weight in Z set to 1. The paper's full text could not be obtained, so the definition (δ = 0.95) is taken from the R package `adc` |
| C3 | QWTREND (Vecchia and Nustad 2020) | R–QWTREND 2018 V4 (USGS) on GitHub's Windows runners: the package's default flow-anomaly terms, PARMA model 3 (falling back to 2, then 1, if a fit does not converge), one monotonic trend over the 20 water years, p-value from its likelihood-ratio test. Arenas A, B and D. See "QWTREND" below for the departures from the protocol |

- **The comparison model** is `fgta_wq`'s default: `site_report`, flow- and storage-adjusted. The flow-adjusted
  model is also shown.
- **Secondary model:** `fgta_wq` with the long-term flow anomaly in place of its two storage terms. It shows whether
  the two kinds of antecedent-flow variable behave differently. It gets no verdict.
- **Reduced scale.** One C1 test took 10 times as long as WRTDS's (median 75 minutes against 7), so the protocol's
  reduced scale applied: in arena A one draw per record and generator, in arena B linear changes and the unchanged
  records. That is 960 tests.
- **Drops:** 20 datasets failed in some method and were dropped for all. All 20 failures were predicted before
  scoring: 2 records with no sample in water year 2012, and 4 datasets with fewer than 50 uncensored samples. T020's
  arena A datasets are excluded, as in the protocol, because their generation differed between machines.

**Arena A: records with no trend** (117 records per generator; 116 under G4).

| Noise | WRTDSplus C1 | WRTDS bootstrap | `fgta_wq` flow-adjusted | `fgta_wq` flow and storage | `fgta_wq` flow and LTFA (secondary) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| G1 independent | **2.6%** (0.0–6.0) | **1.7%** (0.0–4.3) | **2.6%** (0.0–6.0) | **3.4%** (0.9–6.8) | **3.4%** (0.9–6.8) |
| G2 daily AR(1), ρ = 0.9 | **7.7%** (3.4–12.8) | 6.0% (1.7–10.3) | **3.4%** (0.9–6.8) | **1.7%** (0.0–4.3) | **1.7%** (0.0–4.3) |
| G3 1/f^β + nugget | **28.2%** (19.7–36.8) | **34.2%** (25.6–42.7) | 4.3% (0.9–8.5) | 5.1% (1.7–9.4) | 6.0% (2.6–10.3) |
| G4 the record's WRTDS residuals, 5-year blocks | 6.0% (1.7–11.2) | **7.8%** (3.4–12.9) | **0.9%** (0.0–2.6) | **0.9%** (0.0–2.6) | **0.9%** (0.0–2.6) |
| G5 G3, plus a rotating concentration–flow slope | **29.9%** (21.4–38.5) | **32.5%** (23.9–41.0) | 3.4% (0.9–6.8) | 4.3% (0.9–8.5) | 5.1% (1.7–9.4) |

Rejection at α = 0.05, with 95% intervals that resample records. Bold: outside the protocol's calibrated range,
3.5–6.5%. With one draw per record these rates are rougher than the head-to-head's (±3.5 points at 5%).

- **The antecedent-flow variable does not fix the bootstrap.** Under persistent noise (G3, G5) WRTDSplus calls
  28–30% of trend-free records significant, about as often as WRTDS (33–34%). A better mean model cannot help when
  the 200-day blocks cannot carry correlation that lasts for years.
- **No method is calibrated under every generator.** `fgta_wq`'s misses are on the safe side (0.9–3.4%), as in the
  head-to-head. WRTDSplus's are on both sides.

**Arena B: linear changes of ±40% over 1993–2012, on 118 real records.**

| | Detection at α 0.05 | At equal false positives | Size error, RMSE (natural log; target ±0.336) |
| :--- | :---: | :---: | :---: |
| WRTDSplus C1 | 68.2% | 67.0% | 0.221 |
| WRTDS bootstrap | 71.7% | 69.5% | 0.224 |
| `fgta_wq` flow-adjusted | 41.2% | 64.4% | 0.085 |
| `fgta_wq` flow and storage | 42.1% | 61.8% | 0.100 |
| `fgta_wq` flow and LTFA (secondary) | 45.5% | 63.5% | 0.083 |

- **Equal false positives:** each method's α that gives 5% false positives under G4 (C1 0.044; `fgta_wq` 0.32
  flow-adjusted, 0.18 with storage).
- **Verdict, flow-adjusted:** 2.6 points below WRTDSplus (95% interval −8.2 to +2.6), within the protocol's 5-point
  margin: at least as powerful.
- **Verdict, flow and storage (the default): less powerful.** It finds 5.2 points fewer changes (−10.7 to 0.0), just
  beyond the margin.
  - Disclosed, after the result: each equal-false-positive α is estimated from 116 datasets here, against 354 in the
    head-to-head, where the storage model's α was 0.22 rather than 0.18. The verdict stands as fixed.
- **At the stated α,** WRTDSplus finds many more changes (68% against 42%). Under persistent noise that α also gives
  28–30% false positives (arena A).
- **Size:** at least half the records are recovered exactly by every method, because each estimate is linear in the
  log concentrations. The errors come from censored records. There `fgta_wq`'s RMSE is less than half WRTDSplus's.

**Arena C: annual nitrate loads against sensor-measured loads.**

| Grabs | `fgta_wq` | WRTDS-K | WRTDSplus C1 | C1b | C2 | `fgta_wq` / C1 | `fgta_wq` / C1b | `fgta_wq` / C2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| weekly (29 sites, 410 site-years × replicates) | 1.7% | 1.5% | 5.7% | 6.4% | 6.4% | **0.29** (0.18–0.44) | **0.26** (0.15–0.37) | **0.26** (0.15–0.36) |
| monthly (12 sites, 422) | 7.6% | 7.8% | 9.7% | 10.4% | 11.4% | 0.79 (0.51–1.10) | 0.74 (0.48–0.98) | 0.67 (0.41–0.98) |

Median absolute error of water-year loads. The ratios are of median absolute errors, with 95% intervals that
resample sites; bold means wholly below 0.9, the protocol's "more accurate".
- **Weekly grabs:** `fgta_wq` is more accurate than all three, with errors about a quarter of theirs.
- **Monthly grabs:** not resolved. Every ratio favours `fgta_wq`, but every interval reaches above 0.9.
- **WRTDS-K** is more accurate than every WRTDSplus variant here. Its kriged residuals carry more than an
  antecedent-flow term does.
- **Drops:** 6 weekly runs at 3 sites. These gauges' flow records start less than a year before the window, so the
  flow anomalies are undefined there. The runs are dropped for every method.

**Arena D: held-out prediction on 84 records.** `fgta_wq` with storage and kriged 1/f residual, against each
competitor. Skill = 1 − RMSE²(`fgta_wq`) / RMSE²(competitor), in log10 on uncensored held-out samples. The median
is taken over records, with a 95% interval that resamples records.

| Folds | Against C1 (LTFA) | Against C1b (MTFA) | Against C2 (ADF) |
| :--- | :---: | :---: | :---: |
| random | **+0.089** (+0.067 to +0.133); better in 82% of records | **+0.099** (+0.041 to +0.159); 77% | **+0.061** (+0.028 to +0.097); 68% |
| whole years | **+0.075** (+0.044 to +0.093); 70% | **+0.060** (+0.024 to +0.093); 63% | −0.014 (−0.047 to +0.035); 48% |

- **`fgta_wq` predicts better than every competitor in five of the six comparisons.** For whole missing years
  against Zhang and Ball's discounted flow, the difference is not resolved.
- **Drops:** 36 records, the same number as in the head-to-head. In 33 of them a fold leaves WRTDSplus fewer than
  100 training samples, so they were not run. On the other 3 (T014, T072, T085) every WRTDSplus fit failed twice.

**What this comparison shows, against the verdicts fixed in advance.**

- **Trust in the stated confidence:** adding antecedent flow to WRTDS does not make its trend test trustworthy
  under persistent noise. It still calls 28–30% of trend-free records significant. `fgta_wq` stays at or below
  6.0%.
- **Detection, where a competitor wins:** at equal false positives WRTDSplus finds 5.2 points more linear changes
  than `fgta_wq`'s default flow-and-storage model (95% interval up to 10.7 points), just beyond the 5-point margin.
  Against the flow-adjusted model the difference is within the margin.
- **Size of change:** on censored records `fgta_wq`'s error is less than half WRTDSplus's; on uncensored records
  both are exact.
- **Annual loads:** `fgta_wq` is more accurate than every WRTDSplus variant from weekly grabs, and not resolved
  from monthly grabs.
- **Prediction:** `fgta_wq` is better in five of six comparisons, and not resolved in the sixth.
- **The two kinds of antecedent variable do much the same job inside `fgta_wq`.** With LTFA in place of the storage
  terms, false positives and detection barely change (63.5% against 61.8% at equal false positives).
- **QWTREND,** the closest USGS relative, is reported in its own subsection below.
- **Disclosed:**
  - The computing environment restarted twice during the runs. The tests that were stopped had written nothing, and
    were re-run with the same code and seeds.
  - Several helper-machine transfers arrived with copying errors. Only those that matched the helper's sha256 were
    used.

### QWTREND (C3)

QWTREND (Vecchia and Nustad 2020) is the closest USGS relative of `fgta_wq`: a parametric model fitted by maximum
likelihood, with flow anomalies over several time scales and serially correlated errors. Its errors are a periodic
ARMA model on 5-day steps: short memory, with no 1/f^β term. It was run in arenas A, B and D on the same datasets
and rules as the other competitors (scores in `validation/competitors/qwtrend_scores.txt`).

| Arena | QWTREND | `fgta_wq` flow and storage | `fgta_wq` flow-adjusted |
| :--- | :---: | :---: | :---: |
| A: trend-free datasets called significant at 5%, G1–G5 | 9.5–40.9% | 0.9–5.2% | 0.9–4.3% |
| B: linear changes detected, at equal false positives | **71.9%** | 62.3% | 64.5% |
| B: share of an added change recovered, uncensored records (median) | 85% | 100% | 100% |
| B: RMSE of the estimated change, censored records (74) | 0.50 | 0.17 | 0.13 |
| D: held-out prediction, median skill of `fgta_wq` (random / whole-year folds) | | +0.18 / +0.09 (better) | |

- **QWTREND's stated confidence cannot be trusted under persistent noise.** It calls 35–41% of trend-free records
  significant under G3 and G5, and 9.5–16.5% under the other generators, where the target is 5%. A short-memory error
  model cannot absorb slow wandering, so it reads part of it as trend.
- **QWTREND wins on detection at equal false positives,** by 9.6 points against the default flow-and-storage model
  (95% interval 4.4–14.9) and 7.5 points against the flow-adjusted model (2.2–13.1). Both are beyond the
  protocol's 5-point margin, so `fgta_wq` does not hold up on this criterion. To get there QWTREND must be run at
  α = 0.013 instead of 0.05, a level that is known only because the truth is known here.
- **Size of change.** On uncensored records `fgta_wq` recovers an added change exactly, being linear in the data;
  QWTREND reports 85% of it, consistently, because its monotonic trend function is curved. That is a difference of
  definition. On censored records `fgta_wq`'s RMSE is a third of QWTREND's or less.
- **Prediction:** `fgta_wq` predicts held-out samples better in both fold schemes (more accurate in 85% and 70% of
  templates).
- **Where the detection gap comes from** (a diagnosis made after the results, `power_gap_diagnosis.txt`):
  - It does not come from which generator sets "equal false positives": QWTREND detects more whichever generator
    is used.
  - It lies in the most persistent records. Where `fgta_wq` estimates β above 1.1, it detects 45–50% of changes
    against QWTREND's 70%; below β = 0.8 it detects more than QWTREND (79–83% against 73–74%).
  - On those persistent records QWTREND's matched α gives 39–46% false positives if the noise is long-memory (G3,
    G5). Its extra detections there cannot be told from its false alarms unless the persistence is known.
  - Under independent and AR(1) noise, `fgta_wq` reads persistence that is not there (median β 0.24 and 0.48), which
    widens its null distribution and costs power. Real rivers' placebo results (§13) suggest they do not behave like
    that at long periods, but this arena cannot show it.
- **Failures:** QWTREND failed on 13 of 960 trend datasets (10 because its fitting program did not finish within 10
  minutes, twice) and on 5 of 120 prediction templates. A dataset failing in any method was dropped for all.
- **Departures from the protocol, disclosed:**
  - **The reproduction gate failed narrowly.** On the report's practice data the likelihoods, codes and
    coefficients matched exactly, but two of fifteen printed values did not: a p-value of 0.03865 against the
    printed 0.03867, and 0.29444 against 0.29454. The project owner decided to run QWTREND anyway and disclose it.
  - **It ran on GitHub's Windows runners,** not under Wine, with the datasets rebuilt there from public sources.
    The rebuilt inputs agreed with the originals to 9 significant digits but not exactly: floating-point
    differences between processors in two of the five trend-free generators. The protocol required exact copies;
    the owner accepted 9-digit agreement after seeing the differences and before QWTREND saw any study data.
  - **The check on the prediction formula was revised** because, as first written, it could not pass on the
    practice series, of which 31% is below detection limits; it was repeated on the uncensored total-phosphorus series
    and passed. The formula is QWTREND's own.
  - **No analyst judgement:** QWTREND's user would normally inspect each fit and edit outliers; here every record
    was run with the defaults. QWTREND keeps at most one sample per 5-day period.

### Hector: the same noise model, without the bootstrap

Hector (Bos et al. 2013; `hector-ts` 3.2.3) is the standard geodesy software for trends under power-law plus white
noise. It fits the same noise model as `fgta_wq`, by restricted maximum likelihood, with gaps allowed. It reports the
trend's uncertainty from the fitted model, with the noise parameters treated as known.
`fgta_wq` instead re-estimates the noise in every bootstrap replicate. Hector takes no covariates, so only
as-measured trends (intercept, two harmonics, trend) can be compared.

The comparison was fixed in a protocol before Hector was run on any record:
- protocol: [`validation/competitors/HECTOR_PROTOCOL.md`](../validation/competitors/HECTOR_PROTOCOL.md);
- scores: `hector_scores.txt`;
- rows: `hector_*_rows.csv`.

Monthly grabs from the nine noises of the long-record study, 5–20 years, 400 trend-free records per cell:

| | `fgta_wq` | Hector, monthly grid (primary) | Hector, daily grid | Hector, GGM + white (monthly / daily grid) |
| :--- | :---: | :---: | :---: | :---: |
| Cells in the 3.5–7.5% band at α = 0.05 (24) | **20** | 2 | 2 | 2 / 10 |
| False positives at a nominal 5% | 2.5–10.0% | 6.5–42.8% | 4.8–59.5% | 6.2–15.0% / 4.5–13.0% |
| Coverage of the true trend by the 90% interval (the protocol's level) | **91.2%** | 72.6% | 67.0% | 85.2% / 88.8% |
| Coverage by the 95% interval | **95.2%** | 79.5% | 73.7% | 89.5% / 92.5% |
| Median width of the 95% interval | 0.63 | 0.35 | 0.31 | 0.48 / 0.54 |

- **A model-based interval is too narrow on monthly water-quality records.** Hector's 90% interval covers the truth
  about 73% of the time and its 95% interval about 80%, at every length from 5 to 20 years. At β = 1.5 it calls 30–43% of trend-free records
  significant: its power-law index cannot exceed β = 1, and 63% of its fits sit at that bound.
- **This is the evidence for `fgta_wq`'s bootstrap.** The bootstrap costs about a hundred times more computing, and
  re-estimates β, the nugget and σ² in every replicate. It is what brings the rate to the target.
- **`fgta_wq`'s own failures here:**
  - 10.0% on 5-year pure power-law records, already known (8.8% in the long-record study);
  - cautious (2.5–3.2%) in three cells.
- **Where Hector does better:**
  - **At equal false positives,** it detects as many changes or more (−2.0 to +13.5 points; the interval excludes
    0 in one cell of 12), as QWTREND does. To get there it must be run at the α that the truth sets: below 0.05% at
    β = 1.5, and 0.06–4% elsewhere. A user cannot know that α.
  - **β on real sensor records** sampled weekly or irregularly (§3).
- **Real-residual nulls** (360 records on the 120 head-to-head templates, block-resampled as G4) are cautious for
  every method: 0.0–1.7%. They cannot separate the two.
- **Departures from the protocol, disclosed:**
  - **Hector's reproduction gate failed as written.** Its sea-level example reproduces the answer printed in its
    README (1.270 ± 0.076 against ± 0.075). It does not reproduce its shipped output file, which is on a different
    datum and appears to come from older data. Four other examples reproduce their files to 3–4 significant figures.
  - **Its β gate failed as written:** a mean of 0.945 against 1 ± 0.05. On records from Hector's own definition of
    power-law noise (fractionally integrated) it passed (0.970). The long-record simulator's exact f^−β spectrum
    differs from that definition near the Nyquist frequency.
  - **The project owner chose to run the comparison** with both disclosed.
  - **An amendment to score coverage at 95% was withdrawn.** It rested on a wrong statement that `signal_test` gives
    only a 95% interval; `ci(level)` gives any level. `fgta_wq` was rerun with the same seeds to store its 90%
    interval, and every p-value matched the first run. Coverage is scored at the protocol's 90%, with 95% also
    shown.

## 16. Real rivers: results for 78 records

`site_reports.py` runs `site_report` on all 78 records (the 77 above plus one 58% censored), B = 499.

Median run time 96 s per record (4 workers); 45 records used the censoring-aware path; no record failed.
Detection categories at α = 0.05, margin −20% to +25% per decade (symmetric in logs; DO ±0.25 mg/L per decade):

| Model | Decrease | Increase | No change larger than the margin | Inconclusive | Median MDT80, % per decade |
| :--- | :---: | :---: | :---: | :---: | :---: |
| as measured | 8 | 3 | 22 | 45 | 52 |
| flow-adjusted | 7 | 5 | 23 | 43 | 49 |
| flow- and storage-adjusted | 9 | 5 | 30 | 34 | 33 |

By species, flow- and storage-adjusted model:

| Species | Decrease | Increase | No change | Inconclusive |
| :--- | :---: | :---: | :---: | :---: |
| DO | 0 | 0 | 4 | 6 |
| DOC | 0 | 2 | 5 | 3 |
| NH4 | 2 | 0 | 4 | 4 |
| NO3 | 1 | 1 | 4 | 4 |
| SRP | 3 | 0 | 1 | 6 |
| SSC | 0 | 1 | 3 | 6 |
| TP | 2 | 1 | 7 | 0 |
| TURB | 1 | 0 | 2 | 5 |

- **β:** median 0.88; median 95% interval width 0.42.
- **Close to the line:** 17 of the 234 trend results (78 records, three models) have p within two Monte Carlo
  standard errors of 0.05 (|p − 0.05| < 0.02 at B = 499); the report flags them as marginal. The interval
  agrees with p in all 234.
- **Steps:** an unknown-date step at p < 0.05 in 4 records; a step beyond the linear trend in 9 (about 4 expected
  by chance), so there is little evidence of abrupt changes in these rivers.
- **Flow-normalised change** (68 records): concentration fell with probability ≥ 0.95 in 15 and rose in 6; flux
  fell in 10 and rose in 5.
- **Memory:** flow memory detected in 68 records and a slower memory in 34; the flow-independent share of the
  load is above 5% (lower limit) in 16 of 40 nutrient records.

The full table is `validation/usgs/results_table.md`, the one-page summaries are `validation/usgs/site_reports.md`
and the console output is `validation/usgs/site_reports_output.txt`.

## 17. Real rivers: sensitivity to the analysis settings

`specification_range.py` reruns the three trend tests on the 77 records with one reasonable alternative setting at a
time (B = 299, the same seed per record in every setting): 1 or 3 seasonal harmonics instead of 2; storage terms of
60 and 730 days, or 180 and 1825 days, instead of 90 and 1095; no (log Q)² term; a flat prior on the nugget share;
nugget shares up to 0.97 instead of 0.8; and the robust noise option. A result that holds only under one setting
would be fragile. The outer scale of the power law (the period beyond which the spectrum stops rising, 65,536 days
by default) is checked separately at 32,768 and 262,144 days; the table leaves those two settings out because they
reproduce the reference so closely that they would inflate the "most settings" count.

| Model | Significant (reference) | … under every alternative setting except robust | … under most settings | Sign flips | Rank correlation of estimates |
| :--- | :---: | :---: | :---: | :---: | :---: |
| as measured | 13 | 9 | 13 | 0 | 0.99–1.00 |
| flow-adjusted | 10 | 7 | 9 | 0 | 0.98–1.00 |
| flow- and storage-adjusted | 15 | 10 | 14 | 0 | 0.97–1.00 |

- **The estimates do not depend on the settings.** Rank correlations with the reference are 0.97–1.00, and no
  significant result changes sign under any setting.
- **The prior, the nugget cap and the outer scale do not matter** (0–1 records change in any model). Halving the
  outer scale or making it four times longer leaves the estimates unchanged (rank correlation 1.00, same sign in
  every record), the detectable trend within 1% and β unchanged; it gains one significant result and loses none.
- **Results that change sit at the threshold.** Every reference-significant result lost under one of the ordinary
  settings had p between 0.007 and 0.04, and most between 0.02 and 0.04. A result at p = 0.04 is a marginal
  result whatever the method.
- **The storage time constants matter most** among the ordinary settings: with 180- and 1825-day storage terms
  the sign of the estimate agrees in 90% of records and 4 of 15 significant results are lost, 2 gained. The
  defaults were chosen before this check, so the reference is not tuned to it.
- **The robust option drops 5–7 results** and widens the detectable trend by 24–34%, as the simulations (§12)
  predict for a conservative test. Most of these were marginal, but not all (James SRP, flow- and storage-adjusted:
  p = 0.003 by default, 0.12 robust).

## 18. Real rivers: out-of-sample test

Every real-river check above uses the same 77–78 records, on which the method's defaults were chosen. To test
it on data it has never seen, the method was frozen and 25 further USGS sites (mostly National Water Quality
Network large rivers, none in the Chesapeake Bay or Kansas basins) were fixed, with the tests and pass criteria,
before any of their data were downloaded. The protocol is [validation/holdout/PROTOCOL.md](../validation/holdout/PROTOCOL.md)
and the full results [validation/holdout/RESULTS.md](../validation/holdout/RESULTS.md).

**Placebo test** (125 records from 22 rivers, 12 placebos each):

| Model | False positives | 95% interval | Criterion: at most 7.5%, interval includes 5% |
| :--- | :---: | :---: | :---: |
| as measured | 3.7% | 2.9–4.8% | fails (below 5%) |
| flow-adjusted | 3.9% | 3.0–4.9% | fails (below 5%) |
| flow- and storage-adjusted | 4.2% | 3.3–5.3% | passes |

No model gives more false positives than it claims. Two are slightly conservative: a test at α = 0.05 behaves like
one at about 0.04. The criterion was two-sided, so this is reported as a failure. It costs a little power, not wrong
claims.

**Injected changes** (112 records, the design of §14). Every criterion passes:

- found as often as predicted: 47–54% against 49–58% predicted (within 10 points);
- no detection in the wrong direction (672 tests);
- flow-normalised concentration change: median error 0.0, interquartile range within 1.3 (log10 × 100, about ±3%);
- step scan: 8% of unchanged records show a step; 82% of detected steps are dated within a year.

Not scored: the 90% date interval of a detected step covers the true date in only 64% (§14: 82%), so read it as a
rough range; the size interval covers in 74%; the flow-normalised change overstates a step, as in §14.

**Not computed**: the three longest records (suspended sediment at the Rio Grande, San Joaquin and Mohawk; 3,233–4,132
sample dates). Memory grows with the square of the number of sample dates: the longest ran out of memory on a
15 GB machine, and the other two would have taken over an hour per report. They were left out by length before any
result for them was seen. The memory needed has since been roughly halved (a 4,132-date report now peaks at 7.8 GB;
user guide §14), but these records have not been rerun.

## 19. Real loads: against high-frequency sensor records

Every load check above uses simulation or agreement with WRTDS-K; neither knows the true load. Here the truth is
measured. McDowell et al. (2025, doi:10.1038/s43247-025-02238-9) published 10–15-minute nitrate-N and turbidity
records, with discharge, from New Zealand rivers; their total P is computed from turbidity by one site-wide relation.
`validation/nz/high_frequency_loads.py` sub-samples each record of at least 3 years (6 nitrate, 12 TP) to midday
grabs, monthly (4 replicate days of the month) and weekly (2 replicate weekdays). It estimates daily loads with
`decompose_bands` (defaults, flow and storage terms from the record's daily discharge) and compares them with the
true load over the days the sensors cover completely, by July–June water year and for the whole record. The design
was fixed before the first run.

| Constituent, grabs | Water-year loads: 90% band covers | median error | median abs. error | mean abs. error | Whole record: covers | median abs. error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| nitrate, monthly | 54% | −2% | 17% | 20% | 58% | 9% |
| nitrate, weekly | 67% | −3% | 6% | 8% | 67% | 2% |
| TP, monthly | 72% | −10% | 26% | 35% | 79% | 21% |
| TP, weekly | 58% | −7% | 12% | 20% | 62% | 7% |

- **TP "truth" is itself an estimate**: it comes from turbidity through the authors' site-wide relation, so the TP
  rows test the method against a sensor-based proxy; the nitrate rows are against measured concentrations.
- **The estimates are accurate.** From monthly grabs the mean error of an annual load is 20% for nitrate and 35%
  for TP; McDowell et al. report mean uncertainties of 29% and 52% for annual yields from monthly data (on all their
  sites and their own sub-samples, so the comparison is indicative). Weekly grabs cut the median error to 6% and
  12%.
- **The bands are too narrow.** The 90% band covers the true annual load in 54–72% of years with monthly grabs and
  58–67% with weekly grabs (per record from 21% to 100%). More frequent sampling narrows the bands as fast as it
  shrinks the error, so coverage does not improve.
- **Misses are mostly underestimates.** The true load lies above the band in 23–32% of years and below it in 5–17%.
  Midday grabs rarely catch storm peaks, and a storm response that the flow terms do not capture is not in the
  model's uncertainty.
- **Part of the TP shortfall is within the day.** In three flashy streams (Mangati, Pauatahanui, Porirua) the true
  load is 12–30% larger than daily mean concentration × daily mean flow, because concentration and flow peak
  together within storm days. No daily model can recover that. Without those records TP coverage is 78% (monthly)
  and 68% (weekly). For nitrate the within-day part is nil, so its short coverage is the bands' own.
- **What this means:** the bands carry the uncertainty within the model. They cannot include storm responses that
  the grabs never sampled, or within-day peaks that a daily model does not see. The method has not been changed
  because of this result: a correction fitted to these records could not be tested on them. This is the first test of the load bands against measured truth, on short
  (3–11 year), flashy records; how far it carries to large rivers with longer records is not known.
  The load bands are therefore labelled experimental in the package and its documentation.

**Trend tests on the daily sensor series** (`validation/nz/sensor_trends.py`; protocol and results in
`validation/nz/SENSOR_PROTOCOL.md` and `SENSOR_RESULTS.md`, written before the run). The 18 records, as daily
series of complete days (651–2,944 days each), with the placebos of §13 (B = 199, 216 tests per design):

| Design | False positives at 5% (95% interval) | b = 0.5 | b = 1.0 | b = 1.5 |
| :--- | :---: | :---: | :---: | :---: |
| as measured | 2.8% (0.9–5.1) | 2.8% | 4.2% | 1.4% |
| flow-adjusted (log Q, (log Q)², log Q × time) | 3.2% (0.9–5.6) | 4.2% | 5.6% | 0.0% |

- **The tests are calibrated on sensor data, on the safe side.** Both designs pass the placebo criterion.
- **Daily data buys little for a trend.** Against monthly midday grabs from the same records, the daily series
  narrows the trend interval by a median 12%. Independent errors would narrow it by 81%. In 8 of 18 records the
  daily interval is wider.
  - At daily resolution the noise is dominated by storm events and their recessions. A single power law fitted to
    those short periods reads β higher (a median +0.29, up to the grid limit of 2), and so assumes too much
    variance at the long periods that decide a trend.
  - Gaining from daily data needs a model that separates event-scale dynamics from long-period persistence. For
    records of 5 years or more, testing calendar-month means with the averaging modelled exactly does this (below).
- **Why the load bands above are too narrow.** The daily records show two reasons; neither is in the model.
  - *Variance rises with flow.* The 10% highest-flow days carry a median 63% of the load. On those days the
    residual SD is a median 1.24 times that on other days, and 1.7–1.8 times in five total-P records. The model
    assumes one variance at all flows, so it gives those days too little uncertainty. Loads are back-transformed
    from logs, so too little variance also pulls the estimate low, which fits the misses being mostly
    underestimates. The grabs are not biased against these days (11% of grabs fall on them); there are just few
    of them.
  - *Monthly grabs cannot show the noise at days to weeks.* They contain almost no pairs of samples less than a
    month apart, so the fitted model extends its power law down to short lags. The real correlation of daily
    residuals is a median 0.74, 0.54, 0.38 and 0.28 at 1, 3, 7 and 14 days. The model fitted to the grabs implies
    0.93, 0.89, 0.86 and 0.84. It is too high at 7 days in 13 of 18 records and too low in 3, and both errors
    understate the variance of the days between grabs.
  - A correction would need these two parts set from outside the grab record, for example from sensor records, and
    a test on sensor records not used here. It has not been made.
- **A correction for the first reason was tested on fresh US records and not adopted**
  ([`load_bands.py`](../validation/usgs/load_bands.py); protocol
  [LOAD_BANDS_PROTOCOL.md](../validation/usgs/LOAD_BANDS_PROTOCOL.md), written before any US load was estimated).
  - *The change:* a noise variance that varies with flow, σ² exp(γ x) with x the standardised log flow, plus the
    nugget carried into the load. γ is estimated with the other noise parameters.
  - *Simulation:* the change kept 90% bands at 87–90% coverage where the variance rose with flow, against 44–89% for
    the default.
  - *Real records:* 8 USGS sites with sensor nitrate and discharge, 2022–2025, 3–4 approved water years each, in 4
    states. Of 79 candidates, 71 lacked enough approved recent water years, many because their recent nitrate is
    still provisional. Water-year loads:

    | Grabs | Default: 90% band coverage | Change: coverage | Change / default median error | Verdict |
    | :--- | :---: | :---: | :---: | :---: |
    | monthly | 87% (77–95) | 84% (71–94) | 0.96 | passes |
    | weekly | 68% (44–90) | 78% (56–94) | 0.65 | coverage below 80% |

  - *The change needed both grab schemes to pass, and weekly fails coverage, so it was not adopted.*
  - *These US records do not show the New Zealand problem with monthly grabs:* the default covers 87% of years.
    Their fitted γ was mostly negative, so the noise was smaller at high flow, the opposite of the New Zealand
    records.
  - *Weekly bands were too narrow under both models.*
  - *The evidence is thin* (8 sites, about 25 site-years) and does not settle how general either pattern is.
  - Data access, disclosed: the service refused some intervals, so refused days were left out and logged. A bug in
    the expected readings per day (hourly nitrate against 5-minute discharge) was fixed before any load was
    estimated. The simulation check first used a truth that did not match the model's definition; it was corrected
    and both versions are reported in `validation/simulation/load_bands_sim_output.txt`.
- **Two slopes (exploratory).** Daily spectra may be bilinear on a log-log plot. This was checked afterwards, on
  the same records (`sensor_spectra.py`).
  - A two-slope spectrum fits better by BIC in 5 of 6 nitrate records and 3 of 12 total-P records. In those 8 the
    spectrum is f^−2 to f^−3 at periods shorter than a break of 7–30 days (one record at 120), and close to 1/f
    beyond it.
  - Modelled this way, the daily data's plug-in trend SE is a median 0.62 times that of monthly grabs, against 1.15
    under one slope.
  - This shows what the shape could gain, not that a test built on it is calibrated. That needs a placebo test on
    sensor records not used here.
  - A trend test built on it failed its pre-written simulation check, so it is not part of the package
    (`validation/simulation/twoslope_calibration.py`). It ran at 9.3% and 8.7% false positives when the
    long-period slope is 1.2 or 1.5, and was calibrated when that slope is 1 or flatter.
  - The cause, found afterwards: the long-period slope is fitted only from the few periods beyond the break. It
    comes out too low, most of all when the true slope is steep, and the trend's SE then comes out too small.
  - AIC, BIC and mBIC cannot say when to use it. The records where two slopes fit best are the ones where the test
    is most overconfident.
  - Testing monthly means instead is valid, but it loses power unless the long-period slope is flat.
  - No record length tested makes it reliable: 10%, 8% and 1 of 10 false positives at 1.5, 3 and 6 years. The
    bias shrinks so slowly that decades of daily data would be needed.
  - Nothing in a record warns that the test will fail there.
  - Details: `validation/simulation/TWOSLOPE_STUDY.md`. The 21 USGS sensor sites chosen for its fresh-data test
    remain unused.

**Long sensor records: test the trend on calendar-month means** (`monthly_signal_test`). The protocol
(`validation/simulation/LONG_RECORD_PROTOCOL.md`) was written after the two-slope study and before any code for this
design existed. Scripts: `validation/simulation/long_record.py` and `long_record_report.py` (output
`long_record_output.txt`), and `validation/usgs/sensor_longrecord.py` (output `sensor_longrecord_output.txt`).

- **The idea.**
  - The long-period slope of the spectrum is fixed by the number of long periods in a record. That grows with the
    record's length, not its sampling density.
  - Calendar-month means keep only periods of about 60 days and longer. The spectral breaks seen in sensor records
    lie at 7–30 days, so one slope holds at those periods.
  - The noise is the daily model averaged over each month's days with data (`FractalEngine(support=...)`). So gaps
    and the number of days per month do not bias the test. The averaging is exact: checked against a direct
    average of the daily covariance matrix, and with one day per month it reproduces the default engine.
- **Simulation** (stage 1). Daily records of 5, 8, 10, 15 and 25 years, with outages (about 10% of days) and an
  annual cycle. Nine noises: single slopes; two slopes with breaks at 7–30 days; a smooth bend; and one break at 120
  days, which is beyond what the design claims to handle. 600 null records per noise and length. Criterion: at most
  45 false positives (7.5%) in every row.

  | Version | Shortest length passing for all 8 noises (L*) | False positives per row | Width over the best possible | Power, 1 SD trend over 15 years |
  | :--- | :---: | :---: | :---: | :---: |
  | monthly means, averaging modelled (adopted) | 5 years (all 40 rows pass) | 2.2–6.8% (pooled 4.0%) | 1.39 at 5 years, 1.11 at 25 | 8–54% (median width ratio 1.19) |
  | one daily value per month (15th) | 8 years (fails at 5: 8.8%) | 2.0–8.8% (pooled 4.7%) | 1.44 at 5 years, 1.14 at 25 | 8–33% (median width ratio 1.32) |

  - "Best possible" is GLS under the true covariance of the same monthly data. The test pays 10–40% in interval
    width for not knowing the noise, and is on the safe side.
  - The fitted β of the means is close to the true long-period slope: a median 0.06 above it (at most 0.11). A
    single power law fitted to the daily data reads it about 0.3 too high (above).
  - With the break at 120 days, beyond the monthly resolution, the test is conservative (0.8–1.8%).
- **The long-period β and its interval** (`LONG_BETA_PROTOCOL.md`, written before the run; `long_beta.py`, output
  `long_beta_output.txt`). New seeds, 400 records per noise and length, criterion: the 95% interval covers the true
  long-period slope in at least 90% of records.
  - It passes in all 40 rows, from 5 years: coverage 94.3–98.5%.
  - β is a median 0.01–0.10 too high, less in longer records. Only 0.00–0.02 of that comes from the short-period
    part leaking into the monthly means. The rest is ordinary estimation error.
  - Precision depends on length. The median width of the 95% interval is 0.9–1.4 at 5 years, 0.7–1.0 at 10 years
    and 0.5–0.6 at 25 years. RMSE: 0.19–0.27 at 5 years, 0.10–0.13 at 25.
  - **β is the slope at periods of about two months and longer.** With the break at 120 days (`ts_long`), the
    monthly means still see part of the steep slope. β then sits about 0.25 above the slope beyond the break, and
    the interval covers that slope in only 21–77% of records. It does cover the single slope that best describes the
    monthly means (97–98%). So β from monthly means describes the long-period slope only where the spectrum's break
    is shorter than about two months. All breaks in sensor records seen so far were 7–30 days, except one at 120.
- **Known spectra** (stage 1, accuracy grid). 147 kinds of noise with 50 ten-year records each: long-period slope
  0.5–1.5, short-period slope 2–3, break 3–60 days, white share 1–25%, and 12 single slopes.
  - The monthly-mean test gives 4.4% false positives pooled, and at most 7 of 50 in any kind.
  - Its β is a median 0.04–0.09 above the true long-period slope at every break length.
- **Real records** (stage 2). USGS continuous nitrate sensors not used anywhere in this repository: 17 sites (IL 5,
  IA 5, IN 4, MD, FL, MO), water years 2021–2025, selected in seeded random order by data presence only. Placebo
  test as in §13, at monthly resolution: 204 tests per design.

  | Design | False positives at 5% (95% interval) | b = 0.5 | b = 1.0 | b = 1.5 |
  | :--- | :---: | :---: | :---: | :---: |
  | as measured | 5.9% (3.4–8.3) | 7.4% | 2.9% | 7.4% |
  | flow-adjusted (log Q, (log Q)², log Q × time) | 3.9% (1.5–6.4) | 7.4% | 0.0% | 4.4% |

  Both pass the criterion (rate at most 7.5%, lower end of the interval at most 5%).
- **The short-period slope cannot be measured this way.** The protocol also tested a block estimate of the
  short-period slope and break (averaged spectra of 180-day blocks). It failed its accuracy criterion: it was
  accurate in 14 of 72 kinds of noise where 65 were required. With 10% white noise, the steep short-period part
  sinks below the white noise. On single-slope records it found a break 58% of the time. It is not offered.
- **Limits.**
  - 17 real records, 14 of them in three Midwest states.
  - 5 years is the shortest length tested, not a proven minimum.
  - Two changes were made after the code was written and before any result was seen:
    - a faster, exact formula for the monthly covariance sums (results agree to 10⁻¹⁶);
    - a fix to a crash in the stage-2 script, which gave the engine daily design rows for months it had dropped.
      The three records finished before the crash were unaffected.
  - Nothing was changed after results were seen.

**Weekly and fortnightly grab records** (`validation/usgs/weekly_grab.py`; protocol, written before any code or data,
and results in `validation/usgs/WEEKLY_GRAB_PROTOCOL.md`; scores in `weekly_grab_scores.txt`). Grabs were taken from
the daily means of fresh USGS sensor records: every Tuesday, every other Tuesday, and one a month. Each was tested
by the default `signal_test` on the samples (D) and by `monthly_signal_test` on calendar-month means of the samples
(M; months with at least 3 weekly or 2 fortnightly samples).
- **Records.** No fresh nitrate sensor met the presence rule: most lose a fifth or more of their Tuesdays, mostly to
  winter removal. So the test rests on specific conductance: 30 sites in 18 states, 5–8 years each (217 water years).
- **Both tests are calibrated** on placebos (720 tests per cell):

  | False positives at 5% | weekly, as measured | weekly, flow-adjusted | fortnightly, as measured | fortnightly, flow-adjusted |
  | :--- | :---: | :---: | :---: | :---: |
  | D, the default | 3.8% | 2.6% | 4.6% | 3.1% |
  | M, monthly means | 5.0% | 4.6% | 5.8% | 4.7% |

  In simulation, with nine noise shapes, 5 and 8 years, M gave at most 28 false positives in 400.
- **β from monthly means is closer to the long periods.** Against a reference from the whole daily record at periods
  of 60 days and longer: weekly, RMSE 0.32 against D's 0.68 (D reads 0.59 too high on average); fortnightly, 0.37
  against 0.54. Haar gave 0.23–0.33.
- **Power.**
  - Weekly: M's trend interval is a median 20% narrower than D's (95% interval 31% narrower to 7% wider), and 19%
    narrower than from monthly grabs. With D, weekly sampling gives about the same interval as monthly grabs.
  - Fortnightly: M is no narrower than D.
- **What it means.**
  - The default test can be trusted on weekly and fortnightly grab records; it is on the safe side.
  - For weekly records, monthly means gave honest p-values, β less than half as wrong, and narrower intervals. By
    the protocol it is still not recommended, because the protocol required a nitrate set as well and none could be
    tested.
  - `monthly_signal_test` with `min_days=3` is available for weekly records, with that caveat.
- **Nitrate follow-up** (`validation/usgs/WEEKLY_NITRATE_PROTOCOL.md`, scores in `weekly_nitrate_scores.txt`). A second
  protocol accepted nitrate records with winter gaps (a month counts with 3 usable Tuesdays).
  - Only 9 sites qualified, fewer than the 12 required, so it gives no verdict.
  - On them both tests were calibrated (D 4.2–6.5%, M 5.1–5.6%). In simulation with December–March removed every
    year, M stayed within the limit in all 16 cells.
  - **But monthly means widened the trend interval:** a median 1.28 times D's. There, weekly samples under D already
    gave intervals about 40% narrower than monthly grabs.
  - **So monthly means are not a general improvement for weekly records' trend tests.** They helped on specific
    conductance and hurt on nitrate with winter gaps. They are not recommended. Their β is still closer to the long
    periods where it could be checked (specific conductance).
- **Limits:**
  - One constituent;
  - daily means stand in for grabs, so real grabs carry a little more short-term noise;
  - fixed weekdays.

## 20. Real rivers: New Zealand

All trend evidence above is from US rivers. The method was frozen, and a protocol fixed before any value was
downloaded ([validation/nz/PROTOCOL.md](../validation/nz/PROTOCOL.md)). Then 118 records from regional council
monitoring were selected, paired with CAMELS-NZ daily discharge (Wellington and Canterbury; 24 gauges; NO3, NH4, TP,
DRP, turbidity and DO). Full results: [validation/nz/RESULTS.md](../validation/nz/RESULTS.md).

**How the records differ** (medians, New Zealand against the 58 US development records of the same constituents):

| | New Zealand | US |
| :--- | :---: | :---: |
| sample dates | 230 | 712 |
| samples per year | 12 | 23 |
| persistence β | 0.97 | 0.86 |
| nugget share | 0.09 | 0 |
| detectable trend, flow- and storage-adjusted (% per decade) | 110 | 34 |
| records with C > 0.90 (flow- and storage-adjusted) | 30% | 40% |

- New Zealand records hold about a third as many sample dates, and so detect only changes about three times
  larger.
- Persistence is similar or slightly higher, so standard tests over-report trends at least as much as in the US.
- Flow adjustment does not sharpen New Zealand records: the detectable trend is about the same with and without
  it (median ratio 1.03; US 0.70).

**Placebo test** (97 records with at most 40% non-detects, 12 placebos each):

| Model | False positives | 95% interval | Criterion: at most 7.5%, interval includes 5% |
| :--- | :---: | :---: | :---: |
| as measured | 3.5% | 2.5–4.6% | fails (below 5%) |
| flow-adjusted | 4.6% | 3.4–5.8% | passes |
| flow- and storage-adjusted | 4.5% | 3.4–5.6% | passes |

As on the US records held out until the method was frozen (§18), no model gives more false positives than it claims.
The model on the values as measured is slightly conservative, which costs a little power and gives no wrong claims.

### Nine North Island regions (LAWA)

A second protocol ([validation/nz/LAWA_PROTOCOL.md](../validation/nz/LAWA_PROTOCOL.md)) uses the LAWA North Island
download files (2004–2025, harmonised by LAWA) with CAMELS-NZ discharge. It covers 682 site reports from 96 gauges
in nine regions and eight constituents (NO3, NH4, TN, TP, DRP, turbidity, E. coli, clarity). Full results:
[validation/nz/LAWA_RESULTS.md](../validation/nz/LAWA_RESULTS.md).

**Regions do not differ detectably.** Gauge-level scores were compared across 8 regions (95 gauges; permutation
test fixed in advance; Holm across three quantities).

| Quantity | Permutation p | Holm-adjusted p |
| :--- | :---: | :---: |
| persistence β | 0.42 | 0.42 |
| nugget share | 0.20 | 0.41 |
| detectable trend | 0.035 | 0.10 |

Regional median β lie within about ±0.1 of the overall median of 0.85, which is the same as for the US
development records (0.86). The method needs no regional setting.

Persistence does differ between constituents. This is exploratory, added after the protocol's analyses. Median β
is 0.56 for E. coli, 0.74–0.89 for TP, turbidity, nitrogen and clarity, and 1.08 for DRP. The permutation p is
0.0005 with constituent labels shuffled within gauges. The US records show the same ordering for the constituents
they share. Standard tests would over-report trends least for E. coli and most for dissolved phosphate.

**Placebo test** (603 records at gauges not used before, 12 placebos each):

| Model | False positives | 95% interval | Criterion: at most 7.5%, interval includes 5% |
| :--- | :---: | :---: | :---: |
| as measured | 4.8% | 4.3–5.3% | passes |
| flow-adjusted | 4.8% | 4.3–5.3% | passes |
| flow- and storage-adjusted | 4.7% | 4.2–5.2% | passes |

One region, Auckland (60 records), runs at 7.1–7.5% with intervals just above 5% (no criterion per region). With
nine regions examined, one such deviation is plausible by chance. Until more Auckland records are checked, read
Auckland p-values between 0.01 and 0.05 as weaker evidence.

### LAWA's published trends, re-tested

LAWA's published river trends (results file of 27 October 2026, data to June 2025) come from the Mann–Kendall or
seasonal Kendall test of LWP-TRENDS, which assumes independent samples. They were compared with fgta_wq on the same
monthly values: 4,597 site–indicator trends at 481 North Island sites, over 10 and 20 years, for nine indicators.
This is descriptive, with no pass/fail criteria
([design](../validation/nz/LWP_COMPARISON_PROTOCOL.md), script
[validation/nz/lawa_trend_comparison.py](../validation/nz/lawa_trend_comparison.py), output
[validation/nz/lawa/lwp_comparison_output.txt](../validation/nz/lawa/lwp_comparison_output.txt)).

- **The data line up.** Re-running the Mann–Kendall test (MannKS) on the extracted monthly values gives LAWA's
  published category in 94% of trends, and within one category in 99%.
- **fgta_wq makes far fewer "very likely" calls.**

  | Category | LAWA | fgta_wq |
  | :--- | :---: | :---: |
  | Very likely improving | 40.7% | 12.1% |
  | Likely improving | 15.7% | 29.3% |
  | Indeterminate | 16.4% | 40.7% |
  | Likely degrading | 10.2% | 13.1% |
  | Very likely degrading | 17.0% | 4.7% |

- **Of LAWA's 2,651 "very likely" trends,** fgta_wq calls 28% very likely, 49% likely and 22% indeterminate, all in
  the same direction. It reverses the direction of 0.7%. Among the trends both methods call at least likely, they
  disagree on direction in 52 of 2,530.
- **The shift is largest where persistence is strongest.** "Very likely" falls from 54% to 11% for nitrate (median
  β 1.1) and from 53% to 11% for clarity, but only from 51% to 22% for E. coli (median β 0.4), the least persistent
  indicator. Over 20 years fgta_wq keeps more of LAWA's very likely calls (34%) than over 10 years (24%).

The comparison has no ground truth. Which method's confidence to trust rests on calibration, checked next with no
noise model at all.

**Real placebos, no noise model.** Each New Zealand record without non-detects was tested against 4 segments of
real US river discharge, unrelated to it, so a correct test calls them related 5% of the time at α = 0.05. This
used 2,705 records at 471 sites, 10,820 tests in all
([protocol](../validation/nz/KENDALL_PLACEBO_PROTOCOL.md), written before the run; script
[validation/nz/kendall_placebo.py](../validation/nz/kendall_placebo.py); output
[validation/nz/lawa/kendall_placebo_output.txt](../validation/nz/lawa/kendall_placebo_output.txt)). The earlier
placebos were power-law series drawn from the model's own family; these are real records.

| Test | False positives | 95% interval | "Very likely" under the placebo (expected 20%) |
| :--- | :---: | :---: | :---: |
| Kendall, LWP-TRENDS rules (matches MannKS exactly with time as x) | 17.2% | 16.3–18.1% | 36% |
| Kendall, MannKS block bootstrap (added after the first run, before its result) | 9.6% | 9.0–10.3% | 27% |
| fgta_wq, no trend term | 5.0% | 4.6–5.4% | 20% |
| fgta_wq, trend term | 4.9% | 4.5–5.4% | 20% |

- **The Kendall test over-reports on real records,** with no assumption about their noise. It holds over 10 years
  (16.5%) and 20 years (18.6%), and for every indicator: from 11.5% for E. coli, the least persistent, to 20–21%
  for dissolved phosphorus and oxidised nitrogen.
- **MannKS's block bootstrap halves the excess but does not remove it.** This is the correction for persistence
  that MannKS offers. Its pre-set criterion (2.5–7.5%) fails, as the protocol's amendment expected: 9.0% over 20
  years, 9.9% over 10, and 8.8–11.2% across indicators. Its blocks are 3 or 4 years long, so dependence on longer
  scales is lost. It does worst on records without a seasonal pattern (13.4%), where it resamples months rather
  than whole years. Its seasonal version was rebuilt to take a placebo in the place of time; with time it
  reproduces MannKS exactly.
- **fgta_wq stays at its stated rate:** 4.1–6.6% across indicators. Its LAWA categories under the placebo match the
  expected 20 / 46 / 34%.
- **This is a lower bound for the Mann–Kendall trend test.** With independent samples, Kendall's test has the same
  null distribution whatever it is tested against. Persistence breaks that more the smoother the regressor: the
  Kendall rate rises from 13.4% for the least smooth placebos to 21.2% for the smoothest (block bootstrap: 7.8% to
  11.6%). Time is smoother than any of them.

So the direction of most of LAWA's trends stands, but their stated confidence is too high. On these records a
Kendall test with LWP-TRENDS' rules calls a relation that does not exist "very likely" 36% of the time, not 20%.
Against time, the smoothest regressor, the rate is expected to be higher still.

**Stronger competitors on the same placebos.** The same records were tested against draws 0 and 1 of the same
placebos (5,410 tests per method) with three model-based methods
([protocol](../validation/nz/COMPETITORS_PROTOCOL.md), written before any code or result; scripts
[validation/nz/competitors.py](../validation/nz/competitors.py) and
[validation/nz/competitors_gam.R](../validation/nz/competitors_gam.R); output
[validation/nz/lawa/competitors_output.txt](../validation/nz/lawa/competitors_output.txt)):

- **G1:** a GAM with the settings of the baytrends package (mgcv; smooth trend, cyclic season and their interaction,
  term selection on), plus the placebo as a linear term. No serial-correlation term, as in baytrends.
- **G2:** a GAM (smooth trend and cyclic season) with continuous-time AR(1) errors, fitted by REML with `mgcv::gamm`.
- **S1:** a structural state-space model (local linear trend, monthly seasonal, placebo as a regressor; statsmodels,
  maximum likelihood).

A method was called calibrated if its rate was within 2.5–7.5% with an interval that includes 5%. It matched
`fgta_wq` if it was calibrated and its size-adjusted power was within 2 points of `fgta_wq`'s at every relation size.

| Test | False positives | 95% interval | "Very likely" (expected 20%) | Fits that failed |
| :--- | :---: | :---: | :---: | :---: |
| G1 GAM, baytrends settings | 11.1% | 10.3–12.0% | 29% | 0 |
| G2 GAM, CAR(1) errors | 9.0% | 8.3–9.8% | 26% | 2 |
| S1 structural model | 5.7% | 5.0–6.3% | 19% | 268 (5.0%) |
| fgta_wq, no trend term | 5.1% | 4.5–5.7% | 20% | 0 |
| fgta_wq, trend term | 5.0% | 4.4–5.6% | 20% | 0 |

Power, with a real relation added (c × the record's deseasonalised SD per placebo SD), at c = 0.2:

| Test | Raw (α = 0.05) | Size-adjusted |
| :--- | :---: | :---: |
| G1 GAM, baytrends settings | 46.9% | 33.0% |
| G2 GAM, CAR(1) errors | 45.4% | 35.5% |
| S1 structural model | 31.6% | 30.0% |
| fgta_wq, no trend term | 34.6% | 32.6% |
| fgta_wq, trend term | 33.7% | 33.7% |

- **Both GAMs over-report.** G1, with no term for serial correlation, gives 11.1%: less than the Kendall test,
  because its smooth trend takes up some slow drift, but more than twice the stated rate. Adding CAR(1) errors (G2)
  brings it to 9.0%. Both hold at 10 and 20 years and for every indicator (G1 10–13%, G2 6–14%). Both were expected.
  An AR(1) error model forgets within months, so it treats slow wandering as independent information.
- **The structural model is close but fails the pre-set criterion narrowly.** S1 gives 5.7%, and its interval
  starts at 5.05%. Over 10 years it is calibrated (5.2%); over 20 years it gives 7.0% (5.6–8.4%). 268 fits (5.0%)
  did not report convergence with statsmodels' default settings. Counting those as not significant gives 5.4%.
- **The GAMs' extra raw power comes from over-reporting.** Measured against each method's own false-positive rate
  (size-adjusted), G1 matches `fgta_wq` and G2 is about 2 points higher (35.5% against 33.7% at c = 0.2; 83.0%
  against 81.0% at c = 0.4). So an AR(1) GAM extracts about as much signal as `fgta_wq`, or slightly more. What it
  gets wrong is the stated confidence. Size adjustment needs the method's real null distribution, which an analyst
  does not have.
- **The structural model has less power.** Size-adjusted: 30.0% against 33.7% at c = 0.2 and 74.2% against 81.0% at
  c = 0.4, and over 10 years 21.7% against 25.2%. Its wandering level takes up slow variation that a relation could
  explain, as expected.

No competitor matched `fgta_wq` under the pre-set criteria: the GAMs are not calibrated, and the structural model
narrowly misses on size and has less power. The comparison does not show that `fgta_wq` detects more. Its advantage
is that its stated confidence is right. Limits stated in advance: these are placebo regressions, not each method's
own trend test (baytrends' first-to-last-year change, or a change in a structural model's level); only records
without non-detects were used; and the structural model was fitted by maximum likelihood, not with a Bayesian
package such as bsts.

**Real placebos for records with non-detects.** The test above left out every record with a value reported as "<"
or ">". These were tested in the same way: 1,892 records at 432 sites, 4 placebos each
([protocol](../validation/nz/CENSORED_PLACEBO_PROTOCOL.md), written before any code or test; script
[validation/nz/censored_placebo.py](../validation/nz/censored_placebo.py); output
[validation/nz/lawa/censored_placebo_output.txt](../validation/nz/lawa/censored_placebo_output.txt)).

- The Kendall test is LWP-TRENDS' censored form, MannKS's port of `GetKendal`. With time in the place of the
  placebo it reproduces MannKS exactly on 300 of these records.
- `fgta_wq` used `censored_signal_test`. A ">" value enters at its reported value, as in `site_report`, which has no
  right-censoring.

| Records | Censored Kendall | `fgta_wq`, no trend term | `fgta_wq`, trend term |
| :--- | :---: | :---: | :---: |
| at most 40% censored (primary; 1,817 records) | 15.1% (14.2–16.1) | 4.2% (3.7–4.7) | 4.1% (3.6–4.6) |
| at most 5% censored | 16.6% | 4.5% | 4.1% |
| 5–15% | 13.1% | 3.0% | 3.2% |
| 15–40% | 11.9% | 5.1% | 5.5% |
| above 40% (75 records) | 14.3% | 18.7% | 20.7% |

False positives at α = 0.05; 95% intervals resample sites.

- **The censored Kendall test over-reports as the uncensored one does** (H1 holds). It gives 15.1% false positives
  and calls an unrelated series "very likely" related 34% of the time, against 20% expected. The rate rises with the
  placebo's smoothness (12.3% to 18.1%).
- **`fgta_wq` is on the safe side up to 40% censored.** Its rate is 4.1–4.2%, and 3.0–5.5% in each band (H3
  holds). The pre-set criterion H2 fails on the safe side: the interval lies below 5%. The same happened on the 97
  New Zealand records above. Records with ">" values gave 5.3–5.7%. The protocol fixed that no change to the method
  follows from this.
- **Above 40% censored, `fgta_wq` over-reports badly**, and more than the Kendall test. Read after the results, by
  censored share:

  | Censored share | Records | `fgta_wq` false positives |
  | :--- | :---: | :---: |
  | 40–50% | 26 | 5–8% |
  | 50–60% | 14 | 11–13% |
  | 60–80% | 14 | 21–25% |
  | above 80% | 21 | 33–45% |

  The simulation of §5 found the test calibrated at 50% censoring. Real records with most values below the limit
  are not like the simulation: most are dissolved phosphorus or total nitrogen near their detection limits.

  So `site_report` now warns when more than 40% of values are censored, and its row has a `heavily_censored`
  column. The warning changes no number; it marks the records where the p-values cannot be trusted.

### Do trends found in one decade continue into the next?

A trend test answers a question about the decade it is given. In a persistent record much of an apparent drift is
slow wander that later reverses, yet trend reports are often read as if a "very likely degrading" site will keep
getting worse. This test measures how often confident trends keep their direction in the following decade
([protocol](../validation/nz/TREND_CONTINUATION_PROTOCOL.md), written before any code or trend was computed; script
[validation/nz/trend_continuation.py](../validation/nz/trend_continuation.py); output
[validation/nz/lawa/trend_continuation_output.txt](../validation/nz/lawa/trend_continuation_output.txt)).

The records are 991 LAWA records at 275 sites in 9 North Island regions, with no non-detects and at least 96 of 120
monthly values in each window. Window 1 is July 2005 to June 2015 and window 2 is July 2015 to June 2025, LAWA's own
10-year window. The download starts in 2005, so this is the only pair. In each window the Kendall test with
LWP-TRENDS rules (K) and `fgta_wq` as measured (F) were run on the monthly values. A trend continues if the
window-2 Sen slope has the same sign; both methods are scored on that one measure.

| Window-1 rating | K: share that continue | F: share that continue |
| :--- | :---: | :---: |
| very likely | 67.4% (533 records; mean C 0.98) | 69.8% (245; mean C 0.97) |
| likely | 59.2% (240) | 62.8% (376) |
| indeterminate | 58.4% (113) | 58.8% (267) |

103 records whose window-2 Sen slope is exactly zero are left out. Over all records, 64% continue.

- **A confident trend is weak evidence about the next decade, whichever method rated it** (H1 holds). Of the
  Kendall test's "very likely" trends, 67% kept their direction, against a stated confidence of 0.98: a gap of 31
  points (95% interval 24–42, resampling regions). For `fgta_wq` the gap is 27 points. "Very likely" trends
  continued only about 10 points more often than "indeterminate" ones.
- **Trend sizes barely carry over.** Across records, a straight line through the window-2 Sen slopes against the
  window-1 Sen slopes has slope 0.04 (rank correlation 0.08). By indicator it ranges from −0.15 (E. coli) to +0.35
  (total nitrogen). A decade's trend says almost nothing about the size of the next decade's.
- **`fgta_wq`'s confident trends do not continue more often** (H2 fails). Its "very likely" trends continued 2.4
  points more often, with an interval of −7 to +8 points. With the same number of records selected by each
  method's confidence, the Kendall test's picks continued slightly more often (72% against 70%; interval −7 to +2).
  `fgta_wq` does not rank trends better. The protocol expected a small gain; there was none.
- **`fgta_wq`'s confidence is the better guide** (H3 holds). Taking C as the chance that the direction holds, its
  Brier score is 0.261 against 0.298 (difference interval −0.059 to −0.014). The gain comes from humility, not
  foresight: it rates 28% of these trends very likely, against 60% for the Kendall test. So it makes far fewer
  confident claims that the next decade overturns.
- **Read after the results,** from the pre-specified table of window-1 against window-2 ratings: of the Kendall
  test's very likely trends, 19% were rated very likely in the *opposite* direction in the next decade (115 of 593).
  For `fgta_wq` the figure is 4% (11 of 274). This depends on both windows' ratings, so it mixes in the Kendall
  test's over-reporting in window 2.
- **The result holds** with 90% of months in each window (696 records: gaps 31 and 26 points, Brier difference
  −0.039) and with `fgta_wq`'s window-2 estimate as the outcome (gaps 38 and 34 points).
- **United States (secondary; 79 record-pairs from 18 rivers, 1995–2005 → 2005–2015 and 2005–2015 → 2015–2025):**
  only 43% of trends continued, so they reversed more often than not. 42% of the Kendall test's very likely trends
  continued, and 36–50% of `fgta_wq`'s (40% as measured, 36% flow-adjusted, 50% with flow and storage). The Brier score favours
  `fgta_wq` in every model (differences −0.10 to −0.11, intervals excluding zero). The record counts are small and
  the intervals on continuation are ±20–30 points.

So persistence limits what any single-record trend says about the future. A "very likely" trend over the last
decade, from either method, kept its direction in the next decade only about two times in three in New Zealand and
less than half the time in the US records. `fgta_wq` does not see further ahead. It states less confidence, and
that confidence is closer to what happened. Limits stated in advance: one pair of decades in New Zealand, so a
nationwide shift between them affects every record at once (the US pairs, from other decades, agree on the main
point); trends can reverse for real reasons, so continuation is not ground truth; C is not a forecast, and neither
method claims it is; only records without non-detects were used.

Intervals resample whole regions, as the protocol intended. The first scoring took the region from the file-name
prefix, but two prefixes are not councils: NIWA's national network (102 records across 9 regions) and LAWA-coded
sites. With true regions no interval end moved by more than 3.4 points and no verdict changed; the output gives both.

**Stage 2: a probability built for the question.** C answers a question about the decade tested, so stage 2 asked
whether a probability built to forecast continuation does better
([protocol](../validation/nz/TREND_CONTINUATION_STAGE2_PROTOCOL.md), written before any stage-2 code; script
[validation/nz/trend_continuation_stage2.py](../validation/nz/trend_continuation_stage2.py); output
[validation/nz/lawa/trend_continuation_stage2_output.txt](../validation/nz/lawa/trend_continuation_stage2_output.txt)).

- **P_F, from window 1 only.** Fit window 1 with `fgta_wq`'s noise model. Then draw window 2 from the predictive
  distribution: the 1/f residual conditioned on window 1 by kriging, and the trend continued but shrunk by an
  empirical-Bayes prior. The prior's variance τ² is set by indicator from the window-1 slopes of all records. P_F is
  the share of 400 simulated window-2 series whose Sen slope keeps the window-1 direction.
- **P_K** is the same construction with the Kendall test's independence model.
- **The test set.** It was judged on 482 fresh records at 186 sites: no non-detects and 60–95 monthly values in a
  window, so none was in stage 1. (The protocol's count was 481. Its inventory gave one record 96 months; the
  analysis finds 94 usable values, so stage 1 did not use it either.) 448 of them, at 181 sites, have a direction in
  both windows. The stage-1 records served as
  development.

| Forecast of continuation (fresh records) | Brier score | Mean forecast |
| :--- | :---: | :---: |
| P_F (`fgta_wq`'s model) | 0.244 | 0.49 |
| coin flip (0.5) | 0.250 | 0.50 |
| P_K (independence model) | 0.327 | 0.76 |
| C of `fgta_wq` | 0.329 | 0.75 |
| C of the Kendall test | 0.362 | 0.87 |

53–58% of these trends continued. Results:

- **No forecast beat a coin flip** (H4 fails). P_F's Brier score was 0.006 lower, with a 95% interval of −0.013 to
  +0.011 (resampling regions). On the development records it was 0.008 *higher* than a coin's, and on the US
  record-pairs 0.003 higher. As the protocol set out, nothing is added to the package.
- **The model's own forecast is "about even".** Under `fgta_wq`'s model, τ² came out as zero for 8 of the 9
  indicators. The window-1 slopes of different records spread no more than their stated uncertainty, so the model
  finds no evidence that decade trends differ between records beyond noise. It does not say that every trend is
  zero. P_F lay between 0.4 and 0.6 for 89% of records.
- **It beats both methods' C and the independence model** (H5 and H6 hold). The Brier differences were −0.084
  against `fgta_wq`'s C (interval −0.129 to −0.062) and −0.082 against P_K (−0.175 to −0.041). Under independence the
  window-1 slopes look precise, so P_K expects 76% of trends to continue. Where it said above 0.9, 46% did.
- **The size of the next decade's trend is predicted correctly by the persistent model only.** The predicted
  carry-over slope (window-2 slope on window-1 slope) was −0.07 under `fgta_wq`'s model, against −0.10 observed. It
  was +0.48 under the independence model. On the development records the figures were −0.04 under `fgta_wq`'s
  model, +0.04 observed, and +0.75 under independence.
- **The protocol's expectation was wrong.** It expected P_F mostly between 0.5 and 0.8. It was mostly just below 0.5,
  because conditioning on window 1 predicts a partial reversal of the wander. Read after the results: where P_F was
  below 0.5, 49% of fresh trends and 64% of development trends continued. So the predicted reversal is not reliable
  either.

So from one decade of monthly data, the honest chance that a trend keeps its direction in the next decade is about
one half. `fgta_wq`'s model says so. A model with independent errors says three in four, and is wrong. Limits stated in
advance: the same two decades as stage 1; plug-in noise parameters; τ² shared across New Zealand by indicator; records
without non-detects only.

### Planning an upgrade: does `fixcheck` name the right fall?

`fixcheck` names the fall that planned samples would show 80% of the time. It was checked on pairs of nearby sites
([protocol and results](../validation/nz/FIXCHECK_PROTOCOL.md)). It saw only the 8 years before a pretend date. The real samples of the
4 years after were then lowered by exactly the fall it named, and its test was run. The rules (found 70–90% with 80% in
the interval; false alarms at most 7.5% with 5% in the interval) were fixed first.

| Check | Cases | Found (target 80%) | False alarms (target 5%) | |
| :--- | :---: | :---: | :---: | :--- |
| first version, North Island (LAWA) | 472 (41 pairs) | 63% (57–69) | 7.6% (5.3–10.2) | fails |
| this version, South Island councils | 403 (37 pairs) | 82% (78–86) | 6.7% (3.8–10.1) | passes |

- **Why the first version failed.** It planned two tests, downstream compared with upstream and downstream alone, and used
  the better-looking one, which flattered the result. The noise of 8 years of monthly samples is also uncertain.
- **What changed.** It always compares downstream with upstream, and multiplies the fall by 1.26 on the log scale. The
  margin was set on the North Island cases and fixed before the South Island values were downloaded.
- **Computed before a correction.** These results used interpolated quantiles for the critical value and the power;
  `fixcheck` now uses the trend test's own rank rule, which makes the named fall 0.3–2.7% larger. Not yet rerun.
- **Persistence matters here too** (added after the results). On the same South Island cases with nothing added, ordinary
  regression called 32% a step and AR(1) errors 26%. The lag-1 correlation of the paired values is small (median 0.08),
  but the median β is 0.70, against 0.78 for downstream alone. So comparing with upstream does not remove persistence.
- **Not shown:** the South Island pairs are river sites, not known discharges, and only monthly sampling was checked.

### Does a climate index belong in the trend model?

El Niño and La Niña move New Zealand's rivers, so the Southern Oscillation Index (SOI) was tested as an extra term
([protocol](../validation/nz/CLIMATE_INDEX_PROTOCOL.md), [results](../validation/nz/CLIMATE_INDEX_RESULTS.md)). The link
was judged against the SOI moved back in time by 3 to 135 years, because all records share one SOI.

| Rule, fixed in advance | As measured | Flow-adjusted |
| :--- | :--- | :--- |
| False positives on real rivers, at most 7.5% | 5.5% | 5.2% |
| Linked, 603 North Island records | yes, p = 0.007 | no, p = 0.20 |
| Confirmed, 88 Canterbury and Wellington records | **no**, p = 0.19 | not applicable |
| Detectable trend at least 10% smaller | **no**, 1% larger | **no**, 3% larger |
| At least 5 points more trends keep their direction into the next decade | **no**, +4.5 (95% interval +1.4 to +8.2) | not tested |

- **It is not recommended, and nothing was added.** The test stays honest with the SOI in it, but gains no power.
- **20-year trends hardly change** (median 0.05 standard errors). Trends over July 2015 – June 2025 do: with the SOI,
  10.6% had p ≤ 0.05 against 5.3% without, mostly falls. That comparison had no rule set in advance, so it is a lead
  for a later test and not evidence.

### Can monitoring detect a 30% fall?

McDowell et al. (2024) calculated the samples needed to detect a 30% fall, treating every sample as independent. The
calculation was repeated with the persistence of 603 North Island records
([protocol](../validation/nz/MONITORING_POWER_PROTOCOL.md), [results](../validation/nz/MONITORING_POWER_RESULTS.md),
[notebook](../validation/notebooks/10_fgta_wq/N12_monitoring_power.ipynb)).

| 20 years, 30% fall | Independent | AR(1) | 1/f |
| :--- | :---: | :---: | :---: |
| Median power of the best possible test, monthly | 74% | 32% | 20% |
| Records with at least 80% power: monthly / weekly / daily | 42 / 90 / 100% | 13 / 22 / 24% | 5 / 12 / 15% |
| Smallest detectable fall, weekly over monthly (log scale) | 0.48 | 0.92 | 0.95 |
| Decade-to-decade changes of trend outside the model's 95% range (1,473 pairs) / expected if the model is right | 29.7 / 5.3% | 14.7 / 7.4% | 10.7 / 8.3% |

- **Independence overstates the power, and real rivers contradict it.** 1/f noise is not contradicted. AR(1) misses more often
  than it should, by less than the limit for calling it contradicted. The next subsection explains the yardstick.
- **Weekly sampling hardly improves trend detection.**
- **`fgta_wq`'s own test has about the best possible power** for these falls (17% against 17%, monthly for 20 years), with
  5.7% false alarms. Ordinary regression finds more only because it also reports a fall at 28% of typical unchanged sites.
- **Large falls are detectable:** median best power for a 70% fall is 86% under 1/f noise.

![Share of records able to show a 30% fall, and which noise model real rivers
support](../validation/figures/monitoring_power.png)

### How often should a right model miss the next decade?

A model fitted to one decade gives a 95% range for how far the next decade's trend may differ. Because the noise is estimated
from ten years, even a right model misses in more than 5% of records. Simulation gives the share to expect
([protocol](../validation/nz/DECADE_MISSES_PROTOCOL.md), [results](../validation/nz/DECADE_MISSES_RESULTS.md)). The US records had not
been used for this question and decided it.

| Outside the range: real / expected if right | Independent | AR(1) | 1/f |
| :--- | :---: | :---: | :---: |
| US nutrients, carbon and sediment (351 pairs) | 34.8 / 5.4% | 16.8 / 7.8% | **8.8 / 9.6%** |
| New Zealand (1,473 pairs) | 29.7 / 5.3% | 14.7 / 7.4% | 10.7 / 8.3% |
| US major ions and conductance (1,436 pairs, reported only) | 39.6 / 5.3% | 15.8 / 8.9% | 7.1 / 9.2% |

- **The 1/f model does as well as a right model would** on the US records. New Zealand alone is undecided (excess +2.4 points,
  95% interval −0.9 to +8.5).
- **Neighbouring sites change together** in both countries, so they are not separate pieces of evidence.
- **The package's own allowance for estimated noise is not quite enough for predicting the next decade in New Zealand:** 9.6% of
  pairs fell outside [6.8, 15.0], and 6.6% in the US [3.6, 10.1]. A low β from ten years is often an accident.
- **Flow-adjusted US trends changed too much** (14.6% against 9.1% expected). The next subsection follows this up.

### Flow-adjusted trends change more between decades than the model allows

This was tested on 505 new record-pairs: US 2003–2012 to 2013–2022, and England 2000–2009 to 2010–2019
([protocol](../validation/nz/FLOW_MISSES_PROTOCOL.md), [results](../validation/nz/FLOW_MISSES_RESULTS.md)).

| Outside the model's 95% range | Real | Expected if right | Excess, points |
| :--- | :---: | :---: | :---: |
| **Flow-adjusted** | **16.0%** | **9.4%** | **+6.6 [+2.1, +11.5]** |
| As measured, same records | 10.7% | 9.3% | +1.3 [−0.9, +3.8] |

- **Confirmed in new records.** Simulated studies with no change gave this verdict 2% of the time.
- **A too-simple flow model or a changed noise level does not explain it** at the sizes simulated: neither produced such an excess.
- **The cause is not proven.** The three tests planned for it failed their own check in simulation and were dropped.
- **Real changes fit best,** by checks added afterwards. Of the misses 60 went up and 21 down, and noise has no preferred direction.
  English phosphate fell 39% a decade in the 2000s and 6% in the 2010s. A nationwide change of method or climate could do the same.
- **A flow-adjusted trend is not a forecast.** This does not concern false alarms, which were at 5.1% (§13).

**For English phosphate, real changes are now supported by separate measurements**
([protocol](../validation/nz/EFFLUENT_PROTOCOL.md), [results](../validation/nz/EFFLUENT_RESULTS.md)). The Environment Agency also samples the
effluent of the sewage works. From that, the size of the works and the river flow, the change of each river's trend was predicted
without looking at the river.

- **Rivers changed where, and as much more as, the effluent did.** The slope of observed on predicted change is 0.42 [0.15, 0.80] in 46
  records never looked at before, and 0.70 [0.56, 0.80] in all 98. 0 would be no relation and 1 the full predicted change.
- **Both controls passed:** the works of a neighbouring river do not explain it (narrowly), and nitrate does not follow it.
- **Most of the extra misses go away.** At the 98 sites 24.5% missed and 10.1% were expected. After subtracting the predicted change it is
  13.3%.
- **Nitrate and the US are not covered.**

![Observed change of the phosphate trend against the change predicted from sewage effluent, and the misses before and after taking out the
predicted change](../validation/figures/effluent_misses.png)

### A trend with a bend

Trends often slow or stop. `bend_test` fits two straight lines that meet at a date the user gives
([protocol](../validation/nz/BEND_PROTOCOL.md), [results](../validation/nz/BEND_RESULTS.md)).

- **Valid at a given date.** False positives for the bend and for the slope since the bend are at most 7.3% for β from 0 to 1.4 and 8.7% under noise the
  model does not assume, like the straight trend's. With a bend in the model, placebo tests on real records gave 3.9% (77 US records) and 5.3% (603 North
  Island records).
- **Real bends are followed.** In 119 English rivers not used before, the slope of estimated bends on those predicted from sewage effluent is 0.48 [0.28, 0.64].
- **The recent trend is better stated where a bend is expected.** At 44 rivers with a large predicted bend its mean error is 0.023 log₁₀ units a
  year, against 0.033 for the straight line. Over all 119 rivers there is no detectable gain.
- **One river can hardly prove a bend:** 1 of 119 had p ≤ 0.05.
- **The last decade on its own does as well,** but its interval is about a third wider.
- **Choosing by the p-value fails.** Keeping the bend only if it is significant gives 95% intervals that contain the recent slope as rarely as 65% of the time.
- **Searching for the date failed** its test (intervals for the size of the bend as low as 87%) and is not in the package.

![Estimated bends against the change predicted from sewage effluent, and the error of the recent trend for a straight line, a bend and the last
decade only](../validation/figures/bend_rivers.png)

## 21. What has not been tested

- **Methods found by the third literature search.** That search (28 December 2026) found methods not yet compared:
  the Hirsch–Slack correction of the Seasonal Kendall test, other Mann–Kendall corrections (effective sample size,
  pre-whitening, block and sieve bootstraps), regression with ARMA errors, Bayesian fractional-Gaussian-noise trend
  models in R-INLA, β estimators from astronomy, censored autoregression and fixed-b tests. The list and the test
  plan are in [literature_review.md](literature_review.md#found-by-the-third-search).
- **Methods found by the fourth search.** The USGS censored trend tests (`restrend`'s censored Seasonal Kendall,
  `smwrQW`'s Akritas–Theil–Sen test), the multisite Mann–Kendall test, and the Pettitt and Buishand change-point
  tests ([literature_review.md](literature_review.md#found-by-the-fourth-search)).

- **Records longer than about 2,300 sample dates.** The longest record tested has 2,259; see §18. Longer records
  now run (user guide §14), but none has been tested.
- **Trend tests outside the US and New Zealand.** The trend evidence covers 32 US rivers (§13–§18) and about 110 New
  Zealand gauges (§20), all with daily flow. In New Zealand it covers all nine North Island regions, but only
  Canterbury in the South Island. Records from other climates or very different monitoring programmes
  should be checked with the placebo test before relying on the p-values.
- **Single real changes of independently known size.** Injected changes (§14) are found as predicted, but they are
  clean multiples of the record. Across many English rivers, trends changed as the sewage effluent did (§20), but that does not
  check the result for one river. A test on real dated wastewater upgrades did not succeed.
  - *Design:* 13 USGS gauges downstream of treatment plants whose nitrogen or phosphorus discharge fell sharply after
    2009, sized from EPA discharge reports ([protocol](../validation/usgs/DATED_CHANGE_PROTOCOL.md),
    [results](../validation/usgs/DATED_CHANGE_RESULTS.md)).
  - *Result:* no significant step in the wrong direction. But the estimated steps were 13% of the pre-specified
    mass-balance prediction (95% interval 6–20%), against a criterion of 50–100%, and no decrease was significant.
  - *After the result:* the prediction rule overstated the change, by weighting low-flow samples where mass balance
    does not hold. Against a load-based prediction the steps were 49% of it (16–89%). But the expected changes were
    all smaller than two standard errors, so these records could not show whether the test finds real changes.
  - *A second test* on state and other agency records from the Water Quality Portal
    ([protocol](../validation/usgs/DATED_CHANGE_WQP_PROTOCOL.md)) found only 4 usable cases, against a pre-set
    minimum of 15, and gives no verdict. Most agency stations lie below many plants whose reports are incomplete
    around the change.
- **Trend tests on sensor data beyond 18 short records.** On daily series from 18 New Zealand sensor records of 3–11
  years, the trend tests are calibrated, on the safe side (§19). Longer sensor records, other constituents and
  sub-daily data have not been tested.
- **Washout times against a real shut-off of inputs** (§11).
- **The noise shape in §12** that no trend test can handle: a spectrum that steepens beyond a few years. Neither the
  record itself nor the real-river placebo test can show whether a river has it. For a change at a known date,
  comparison rivers give some protection (§6).
- **`step_against_rivers` on real dated changes** (§6), for the same reason as the real changes above, and with other
  than 19 comparison rivers.

## 22. Comparing two sites

Two sites measure the same variable: which is more affected by flow, which is more persistent, and does flow keep
acting for longer at one of them? Three tests of a difference were written down, with their pass rules, before any
code or result ([protocol](../validation/simulation/SITE_COMPARISON_PROTOCOL.md); one amendment of clarifications,
made before any run). Script: [`site_comparison.py`](../validation/simulation/site_comparison.py); rows:
`site_comparison_rows.csv` (simulation) and `site_comparison_real_rows.csv` (real designs); full scoring:
`site_comparison_output.txt`. B = 199 bootstrap replicates per test, α = 0.05.

- **T1, persistence (β_A = β_B):** likelihood ratio of the two sites' REML profiles of β, with a parametric-bootstrap
  null.
- **T2, flow effect (b_A = b_B):** the difference in concentration–discharge elasticity at each site's mean flow,
  studentised, with a bootstrap-t null and interval.
- **T3, flow-memory timescale (τ_A = τ_B):** likelihood ratio of the two sites' flow-memory profiles, run only when
  both sites show a store.

**Outcome, by the rules fixed in advance:** T2 and T3 pass and are in `compare_sites`. T1 fails. β is still
reported for each site, side by side, labelled "not tested for a difference". Two later attempts, at the amount of
slow wander and at the trend, also failed (below); each site's trend is shown side by side too.

### Level in simulation (rejection rate of true nulls; 5% is nominal)

Pairs were simulated independently under each null: 400 pairs per null cell, 200 per power cell. A cell fails if
the exact binomial test rejects 5% at 0.05 divided by the number of cells (two-sided for model cells; only too high
for the cells with shared weather, which theory predicts to be conservative).

| Cell | T1 | T2 |
| :--- | ---: | ---: |
| β 0.5, 10 / 20 yr | **0.7% / 0.5% (fail)** | 5.8% / 6.0% |
| β 1.0, 10 / 20 yr | 3.3% / 4.5% | 6.2% / 3.5% |
| β 1.5, 10 / 20 yr | 4.5% / 7.0% | 5.2% / 4.3% |
| Different nugget fractions (0.10 and 0.50) | 3.3% | 4.3% |
| One site sampled quarterly | 3.3% | 5.5% |
| One record half as long | 2.5% | 5.8% |
| Noise twice as large, flow half as variable at one site | 2.5% | 5.8% |
| Shared weather, coherence 0.5 / 0.9 | 2.2% / 1.8% | 5.8% / 3.0% |
| Robustness: t(3) nugget | 3.7% | 5.0% |
| Robustness: broken power law at both sites | 6.8% | 4.5% |
| T2's power cells (T1 null), range over 6 cells | 0.5% (**fail** at 10 yr, b_B 0.5) to 4.5% | — |
| T1's power cells (T2 null), range over 8 cells | — | 3.0–7.0% |

Interval coverage of the true difference was 92–99% for T1 and 91–97% for T2 in every cell (no cell failed).

| T3 null cell | Both sites detect a store | Rejection among those pairs |
| :--- | ---: | ---: |
| τ 7 d, 15 yr | 73% | 5.2% |
| τ 7 d, 25 yr | 94% | 3.7% |
| τ 60 d, 15 yr | 72% | 6.2% |
| τ 60 d, 25 yr | 94% | 6.1% |
| τ 60 d, 25 yr, store twice as strong at one site | 46% | 8.8% |

### Power in simulation (monthly sampling)

| Difference | 10 yr | 20 yr |
| :--- | ---: | ---: |
| T2: elasticity 0.30 vs 0.35 | 7.0% | 8.0% |
| T2: elasticity 0.30 vs 0.40 | 8.0% | 12.0% |
| T2: elasticity 0.30 vs 0.50 | 19.0% | 27.0% |
| T1 (failed): β 1.0 vs 0.25 | 9.5% | 24.5% |
| T1 (failed): β 1.0 vs 0.5 | 5.5% | 10.5% |
| T1 (failed): β 1.0 vs 0.75 | 2.5% | 2.5% |
| T1 (failed): β 1.0 vs 1.5 | 9.0% | 13.5% |

80% power was not reached in any cell, so the difference detectable with 80% power is larger than the largest
difference simulated (0.2 in elasticity, 0.75 in β) and is not interpolated.

| T3: τ_A vs τ_B, 25 yr | Both detect a store | Power among those pairs |
| :--- | ---: | ---: |
| 7 vs 60 days | 96% | 77% |
| 15 vs 135 days | 94% | 79% |
| 60 vs 365 days | 74% | 58% |

### Level on real designs (R1)

273 pairs of Chesapeake records of the same constituent (NO3, NH4, TP, SRP, SSC, DO, DOC, turbidity), with each
site's real sample dates, flows and fitted noise, and the cross-site coherence estimated from the pair. Ten null
datasets per pair, simulated with no difference: 2,730 in all. Pass band 2.5–7.5%.

| Test | Rejected | Rate (95% interval) | By constituent | Verdict |
| :--- | ---: | ---: | :--- | :--- |
| T1 | 117 / 2,730 | 4.3% (3.6–5.1%) | 3.1–5.3% | pass |
| T2 | 129 / 2,730 | 4.7% (4.0–5.6%) | 3.3–6.2% | pass |

T3 has no real-data level check in the protocol: its validation is the simulation above.

### What the real pairs show (R2, exploratory)

Among the 273 observed pairs, the elasticities differed at p ≤ 0.05 in 86%; both sites showed a flow memory in 75%,
and of those the timescales differed in 64%. Real catchments differ in their response to flow far more than the
small differences simulated in the power cells. These rates are descriptive, not a validation.

### Why T1 failed, and what it means

At β = 0.5 the likelihood ratio rejected 0.5–0.7% of true nulls instead of 5%. It also detected a difference in β
of 0.5 in only 6–11% of records, and a difference of 0.25 less often than a true null, at 2.5%. The single-site β
intervals are honest (§3), but they are wide: a 10–20-year monthly record does not pin β down well enough to compare
two sites. A remedy would need its own protocol and fresh seeds. Until then the package does not offer a test of a
difference in persistence, and two β intervals that do not overlap should not be read as one.

### The amount of slow wander: a second attempt, also failed

β is the slope of the noise spectrum. A different question is how much the persistent part wanders: the typical
change between consecutive years' means that flow, season and trend leave over. A short record measures that amount
better than the slope, so a test of it was written down before any code or result
([protocol](../validation/simulation/SLOW_WANDER_PROTOCOL.md); amendment 1 fixed the simulation sizes before any
run, amendment 2 records the outcome). Script: [`slow_wander.py`](../validation/simulation/slow_wander.py); rows:
`slow_wander_rows.csv`; scoring: `slow_wander_output.txt`.

- **The measure, h:** the SD of the Haar fluctuation of the fitted 1/f^β part at 2 years (the difference between
  the means over two adjacent years; Lovejoy and Schertzer 2012), nugget excluded. It is the posterior median over
  the grid of the site's REML fit.
- **The test:** the log ratio of the two sites' h, studentised, with a bootstrap-t null from each site's own fit,
  B = 199.
- **Simulation:** 19 null cells (400 pairs each) and 8 power cells (200 each). The realistic sizes came from the 61
  log10 development records: h0 = 0.0997 log10 (a typical 26% swing between consecutive years) and nugget SD
  0.0168 log10.

**Outcome: failed; neither the test nor per-site h is in the package.**

| Cell (monthly, 400 null pairs) | Rejected at 5% | Ratio interval coverage (95% nominal) |
| :--- | ---: | ---: |
| β 1.0 / 1.5 at both sites, 10 and 20 yr | 3.0–5.2% | 87–95% |
| β 0.5 at both sites, 10 / 20 yr | 0.5% / 2.2% | 59% / 65% |
| equal h, β 0.5 v 1.5, 10 / 20 yr | 1.0% / 8.0% | 61% / 68% |
| equal h, β 0.25 v 1.0, 10 / 20 yr | 1.0% / 0.5% | 59% / 55% |
| nugget, quarterly, shorter, flow variance | 2.2–6.8% | 85–93% |
| shared weather (coherence 0.5 / 0.9) | 2.5% / 0.3% | 94% / 96% |
| a flow store left out of A's design (robustness) | 98.8% | 1% |

- **Why it failed** (found after the result, not tested): the bootstrap world is built at the REML optimum. At low
  β the optimum sits on the β–nugget ridge, and h there varied about twice as much as the posterior median (log SD
  0.90 against 0.46 at β 0.5 over 10 years), so the bootstrap distribution of the statistic did not match the
  real one. h was also 30–40% low at β 0.5 over 10 years.
- **Each site's own interval for h** covered the truth in 90–100% of records, except at the quarterly site
  (87.5%), which fails the rule fixed in advance. Per-site h is therefore not reported either.
- **Power, where the test did hold (β 1.0):** 20 years of monthly data found a doubling of h in 82% of records,
  a 1.5-fold difference in 47%; 10 years found a doubling in 41%. Even a repaired test would only find large
  differences.
- **A flow store the design leaves out** made that site's h about 2.4 times its true value (median). h measures what the
  design leaves over, so it is only as good as the flow model.
- The real-pair checks were not run: the simulation result fixed the decision, and they could not change it.

### Trends: is one site changing faster? Tested, failed

A trend is a coefficient of the mean model, like the C–Q elasticity whose comparison passed, so the same bootstrap-t
was tried on the difference of the two sites' trends, over the years both were sampled, in each of `site_report`'s
three trend models ([protocol](../validation/simulation/TREND_COMPARISON_PROTOCOL.md); amendments 1–2 made before
any run, amendment 3 records the outcome). Script: [`trend_comparison.py`](../validation/simulation/trend_comparison.py);
rows: `trend_comparison_rows.csv`; scoring: `trend_comparison_output.txt`. 19 null cells (400 pairs each) and 8
power cells (200 each), every pair tested in all three models.

**Outcome: failed in all three models; each site's trend is shown side by side, not tested.**

| Cell (monthly, 400 null pairs) | measured | flow | storage |
| :--- | ---: | ---: | ---: |
| same β at both sites (0.5 / 1.0 / 1.5), 10 and 20 yr | 3.5–6.0% | 2.0–5.5% | 1.8–5.0% |
| β 0.5 v 1.5, 10 yr | 6.2% | 6.8% | 7.0% |
| **β 0.5 v 1.5, 20 yr** | **11.5%** | **9.5%** | 8.0% |
| both sites +30% per decade | 2.8% | 2.5% | **1.3%** |
| nugget, quarterly, shorter, scale; flow trend at A (flow and storage only) | 3.0–4.3% | 2.0–4.8% | 2.2–4.8% |
| shared weather (coherence 0.5 / 0.9) | 0.5% / 0% | 1.0% / 0% | 0.5% / 0% |
| broken power law (robustness) | 13.8% | 14.5% | 12.2% |

Rejection rates of true nulls at 5%; bold cells fail the rules fixed in advance. In the β 0.5 v 1.5, 20-year cell the
interval for the difference covered the truth in only 88–90.5% of pairs in every model.

- **Where it breaks:** two sites that differ strongly in persistence. Every other scored cell passed. Each site's
  posterior-averaged SD overstates the actual spread of its trend estimate, by a factor that depends on β (actual
  spread 0.64–0.84 of the stated SD), so the two sites' errors are mis-weighted when their β differ (found after the
  result, not tested).
- **A misspecified noise shape** (the broken power law) made it liberal, 12–15% at 5%.
- **Power was very low anyway.** Over 20 years, one site changing by +200% per decade more than the other in the
  simulation (about +48% per decade at the real records' median wander, assuming β 1.0) was found in 16–17% of
  pairs. Over 10 years no difference up to that size was found in more than 5% of pairs, the rate under a true
  null. A difference of two trends carries the uncertainty of both, and each is already hard to pin down under
  persistence.
- **The flow trend cell shows the models answering different questions:** when only site A's flow fell, the
  measured trends truly differed (about −14% per decade at A), but the test found that in only 2.5% of pairs.
- The real-pair checks were not run: the simulation fixed the decision.

`compare_sites` therefore shows each site's trend over the common period with its own bootstrap test and
interval, labelled not tested for a difference.

### Persistence between groups of sites: the test held, its interval did not

Pairs of sites cannot be compared for persistence, so groups were tried: are the sites of one group more persistent
on average than those of another? The site is the unit of replication, and each site's estimation error becomes
part of the spread within a group, which the test measures from the data
([protocol](../validation/simulation/GROUP_PERSISTENCE_PROTOCOL.md); amendment 1 before the full real-data run,
amendment 2 records the outcome). Script: [`group_persistence.py`](../validation/simulation/group_persistence.py);
rows: `group_persistence_rows.csv`; scoring: `group_persistence_output.txt`.

- **The test:** Welch's t on the sites' β̂, with its null from relabelling the sites (a studentised permutation
  test; Janssen 1997; Chung and Romano 2013). Interval for the difference in mean β by inverting the test.
- **Simulation:** 12 null cells (400 datasets each, 5 to 15 sites per group, 20-year monthly records unless stated)
  and 9 power cells (200 each).

**Outcome: failed on its interval; not in the package.**

| Cell | False positives at 5% | Interval coverage (95% nominal) |
| :--- | ---: | ---: |
| 5+5, 10+10, 15+15 and 5+15 sites, β 1.0 | 3.3–7.5% | 92.5–97.0% |
| β 0.5; no spread between sites; unequal spreads; mixed record lengths and sampling | 4.5–7.0% | 93.2–95.8% |
| shared weather (coherence 0.5 between all sites) | 4.5% | 95.5% |
| weather shared more within groups than between (robustness) | 13.5% | 86.5% |
| groups sampled differently: 10-yr quarterly v 20-yr monthly (robustness) | 19.5% | 80.7% |
| power, 10+10 and 15+15 sites, Δβ = 0.4 | (90%, 98% found) | **84.5%, 89.0%** |

- **What failed:** the interval for the size of the difference, in two power cells. β̂ is not equally accurate at
  every β (group means about 0.05 high at β 1.2 and 0.04–0.08 low at β 0.5–0.8; found after the result, not tested),
  so differences between groups came out about 0.1 too large. The test of no difference held everywhere it was
  scored, because it needs the sites' β̂ to be exchangeable under the null, not unbiased.
- **Power was useful:** with 10 sites per group a difference of 0.36 in mean β was found with 80% power, and 0.32
  with 15 per group (interpolated). Pairs of sites could not find a difference of 0.5.
- **Two conditions it needs**, from the robustness cells: groups sampled alike, and groups that are not also
  separate weather regions.
- The real-design check was stopped before any result: the simulation had fixed the decision.

A version that tests only for a difference, with no interval for its size, on a design common to all sites, was
tried next.

### Persistence between groups, second attempt: a test only, on a common design. Failed

Two changes, each argued before any code or result ([protocol](../validation/simulation/GROUP_PERSISTENCE_TEST_PROTOCOL.md);
amendments 1–2 before the results were looked at, amendment 3 records the outcome): no interval, so β̂ need only
behave the same in both groups when they do not differ; and every site cut to the calendar years all sites sampled and
thinned to the coarsest site's calendar grid (one sample per cell, chosen by date only) before β is estimated, so
groups cannot differ in how they were sampled. Fresh seeds; a fresh real-design check. Script:
[`group_persistence_test.py`](../validation/simulation/group_persistence_test.py); rows:
`group_persistence_test_rows.csv`, `group_persistence_test_real_rows.csv`; scoring: `group_persistence_test_output.txt`.

**Outcome: failed twice, independently; not in the package.**

| Check | False positives at 5% | Verdict |
| :--- | ---: | :--- |
| 5+5 to 15+15 sites, β 0.5 or 1.0, no or unequal spreads, shared weather (coherence 0.5) | 3.7–6.5% | pass |
| groups sampled differently, put on the common design (19.5% in the first attempt) | 2.6% | pass |
| mixed designs within each group | 4.7% | pass |
| **groups with different short-term noise (nugget share 10% v 50%), same β** | **36%** | **fail** |
| weather shared more within groups than between (robustness, not deciding) | 12.2% | fail |
| real designs, sites grouped by size | 2.8% | pass |
| **real designs, sites grouped by state** | **8.5%** (band 2.5–7.5%) | **fail** |

- **Why the nugget cell failed:** at the same true β of 1.0, β̂ averaged 1.10 at sites with a 10% nugget share, 1.03
  at 25% and 0.86 at 50%. β̂ responds to how much of the variance is short-term noise as well as to persistence: the
  bias of about ±0.2 reported for the β estimator above. It is small for one site, but a group comparison is
  built to detect group differences of this size. A difference in β̂ between sites or groups can therefore come from
  a difference in short-term noise rather than in persistence.
- **Why the real check failed:** sites in the same state share more of their year-to-year variation than sites in
  different states (residual coherence 0.45 within, 0.27 between; 0.37 and 0.34 for the size groups, which passed;
  found after the result). That is the shared-weather condition the first attempt flagged.
- **What worked:** the common design removed the sampling failure, and on 20-year monthly records a difference of
  0.37 in mean β was found with 80% power with 10 sites per group (0.30 with 15). The design costs power when
  records differ: cut to 10 years and quarterly, power at a difference of 0.4 fell from 0.88 to 0.41 (10+10 sites).
- No third attempt is proposed: both failures come from β̂ and from what the sites share, not from the test.

### Limits

- **Conservative under shared weather.** Pairs are simulated as independent. With shared weather the rates fell to
  1.8–5.8% (coherence 0.5–0.9), as theory predicts: some real differences will be missed, not invented.
- **α = 0.10 was not part of the protocol.** From the saved p-values, T2 stays within 6.5–12% of true nulls at 10%,
  but T3 rejected 15–17% of true nulls at 10% in two cells (τ 60 d over 15 yr, and unequal store strengths). T3 is
  validated at α = 0.05 only.
- **T3 needs a detected store at both sites.** Each site's own flow-memory test (p ≤ α, 99 replicates) decides
  this; otherwise the timescales are reported but not compared.
- **Not covered:** different variables, more than two sites (see `regional_test`), records with more than 40% of
  values censored.

