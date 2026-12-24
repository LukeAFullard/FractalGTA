# fgta_wq against WRTDS, WRTDS-K and the WRTDS bootstrap test: protocol

Approved on 24 December 2026 and committed before any record was drawn or any method was run on these data. The
clarifications made at approval, before any data, are listed at the end, as are any later changes, with dates
and reasons.

## Why this test

The existing comparison with WRTDS (validation §13, §15) has three gaps a reviewer would attack:

1. **The false-positive comparison used a stand-in.** §13 tested "OLS + 200-day block bootstrap (WRTDS-style)",
   not WRTDS with the USGS's own bootstrap test (Hirsch, Archfield and De Cicco 2015).
2. **The records were the development records.** §15's 77 records are the ones the package was built on.
3. **Loads were compared with WRTDS-K, not with the truth.** The one test against measured loads (§19) covered
   only `fgta_wq`, on short, flashy New Zealand streams.

This protocol closes all three gaps, judges both methods on what each claims to do, and includes the cases where
WRTDS should win.

## What would count against `fgta_wq`

Stated before any result. Every outcome is published, whichever way it goes. Neither method is changed during or
after the study. A fix found necessary needs a new protocol and fresh data.

- `fgta_wq` over-rejects under any noise generator, including WRTDS's and WRTDS-K's own assumptions (arena A).
- At the same false-positive rate, `fgta_wq` detects real changes less often than WRTDS (arena B).
- `fgta_wq` recovers the size of a change less accurately than WRTDS, for any change shape (arena B).
- `fgta_wq`'s annual loads are less accurate than WRTDS-K's against measured loads (arena C).
- `fgta_wq` predicts held-out samples worse than WRTDS-K on fresh records (arena D).

## Fairness rules

- **WRTDS is run with the USGS's own software,** EGRET and EGRETci (current CRAN versions, recorded in the output),
  not a re-implementation.
- **WRTDS uses the USGS's national settings:** the settings in the De Cicco et al. (2017) release, as used by
  Oelsner et al. (2017):
  - windowY 7, windowQ 2 (1 where the release used 1), windowS 0.5, EGRET defaults otherwise;
  - the bootstrap: EGRETci `runPairsBoot` between the first and last water year, stationary flow normalisation,
    200-day blocks, 100 replicates;
  - WRTDS-K: EGRET `WRTDSKalman` defaults (ρ = 0.9).
- **`fgta_wq` uses its released defaults** (`site_report`, `decompose_bands`, `predict`), at the commit recorded
  in the output.
- **The records are fresh.** The samples come from the USGS's own curated WRTDS inputs (the De Cicco et al. 2017
  release), chosen by the USGS for WRTDS. Gauges used anywhere in development are left out: the 10 development
  rivers, the 25 holdout sites and the regional sites. The national-trends comparison (§15) also used this release,
  but nothing was tuned on it.
- **Failures are paired.** A record where either method fails to run is reported and dropped for both.
- **WRTDS gets its home ground.** The null data use WRTDS's own fitted surfaces as the truth. One noise generator
  is WRTDS-K's AR(1) assumption. One scenario has a concentration–flow relation that changes over time, which
  WRTDS's surfaces model directly. Arena C measures daily load estimation, which WRTDS-K was built for.
- **Everything is public:** code, settings, seeds and per-record outputs. Anyone can re-run it.

## Records

- **Templates:** 120 records from the release's sample files, one per site, drawn at random with a fixed seed and
  stratified by constituent (all 19).
  - The window is water years 1993–2012.
  - Each record needs at least 100 sample days and 50 uncensored (WRTDS's minimums), at most 40% censored
    (`fgta_wq`'s warning threshold), and NWIS daily flow covering the window plus 10 years before.
- **Sensor sites (arena C):** NWIS stream sites with daily mean nitrate (parameter 99133) and daily discharge, with
  complete water years. 36 sites have at least 8 years. The list is drawn up and frozen before any estimate is
  computed.

## Arena A: false positives with no trend

No real record has a known zero trend, so the null data are built on the real templates. Each uses the real sample
dates, real daily flows and real reporting limits.

**Truth with no trend.** WRTDS is fitted to the real record, and its surface is read at the middle year for each
sample's flow and season (decimal year 2002 plus the sample's fraction of the year). That keeps WRTDS's own
concentration–flow–season shape, with the time dependence removed.

**Noise generators,** each scaled to the record's real residual variance:

| | Generator | Whose assumption |
| :--- | :--- | :--- |
| G1 | independent normal | WRTDS's surface fit |
| G2 | daily AR(1), ρ = 0.9, sampled on the sample days | WRTDS-K |
| G3 | 1/f^β + nugget, fitted by `fgta_wq` to the record | `fgta_wq` |
| G4 | the record's own WRTDS residuals, resampled in 5-year blocks of calendar time | neither (real residuals) |
| G5 | G3 noise, plus a concentration–flow slope that rotates over the window about each day's mean log flow; flow-normalised concentration has no end-to-end change | WRTDS's strength |

- **G4 is lenient to WRTDS.** WRTDS's 7-year time window absorbs some of the slow variation, so these residuals
  carry less long-term persistence than the real record.
- **G5's rotation size** is the median change in concentration–flow slope between the first and last year in the
  templates' WRTDS surfaces.
- **Censoring:** the rule of §14. Each sample gets the reporting limit of the nearest censored sample in the real
  record (`fgta_wq.default_limits`); a simulated value below it is reported as "< limit". Records with no
  censored values stay uncensored.
- **Scale:** 3 draws per template and generator: 360 null records per generator (95% interval about ±2.3 points
  at a 5% rate), 1,800 in all.

**Tests:**
- WRTDS: the bootstrap p-value and likelihood for the change in flow-normalised concentration.
- `fgta_wq`: p and C, flow-adjusted (the comparison model) and flow- and storage-adjusted.

**Reported,** per generator, with intervals that resample templates:
- rejection at α = 0.05 and at α = 0.1 (the USGS's level);
- the share called "highly likely" (expected 10%);
- p-value quantiles.

**Calibrated** means a rejection rate at α = 0.05 within 3.5–6.5%.

## Arena B: real changes added to real records

The §14 design, on the fresh templates and run on both methods. Each record's log concentration is changed by a
known amount. The real noise, dates, flows, censoring and limits stay.

- **Shapes:** a linear ramp; a step at mid-window; a late ramp (flat for two-thirds of the window, then linear).
  The late ramp and the step are curved changes, where WRTDS's flexible time smoothing should have the advantage.
- **Size:** an end-to-end change of ±40% (log10 ±0.146), both signs. That is 120 × 3 × 2 = 720 changed records,
  plus the 120 originals.
- **Size recovery:** the estimate on the changed record minus the estimate on the original, both with the same
  seed, against the injected end-to-end change.
  - WRTDS: the change in flow-normalised concentration, first to last year.
  - `fgta_wq`: its reported trend × the window length.
  - A linear trend misstates a step's end-to-end change by construction (×1.5 for a step at mid-window). This is
    expected, and is reported as a limit of `fgta_wq`'s linear trend.
  - Reported: bias, median absolute error, by shape.
- **Detection:** significance in the injected direction, averaged over both signs (which cancels the real record's
  own trend to first order). Reported at each method's stated α, and at the α that gives each method a 5%
  false-positive rate under G4 in arena A (equal false positives).
  - Paired intervals resample templates.

## Arena C: annual loads against measured loads

- **Truth:** daily mean sensor nitrate × daily mean discharge, summed by water year over complete years. Large
  rivers dominate here, so within-day variation matters little (§19).
- **Grab samples, taken from the sensor record:**
  - weekly, 2 replicate weekdays, at sites with at least 3 years;
  - monthly, 4 replicate days of the month, at sites with at least 9 years (WRTDS needs 100 samples).
- **Methods:** WRTDS (EGRET); WRTDS-K (EGRET `WRTDSKalman`); `fgta_wq` `decompose_bands` (defaults, flow and
  storage terms).
- **Reported:**
  - annual-load error: median and mean absolute % error, bias, and whole-record error;
  - paired per-site differences, with site-resampled intervals;
  - the 90% band coverage of `fgta_wq`'s bands. EGRET gives WRTDS-K no interval for a year's load; this is reported
    as such.

## Arena D: held-out prediction on fresh records

The §15 design (5 random folds; 5 folds of whole calendar years) on the 120 fresh templates, with all samples in
water years 1993–2012.

- **Methods:** WRTDS, WRTDS-K, `fgta_wq` mean model, `fgta_wq` with kriged 1/f residual, and with storage terms.
- **Reported:** skill against WRTDS, the share of records each method predicts best, and 90% interval coverage.

## Verdicts, fixed in advance

- **Trend detection and confidence.** "Prefer `fgta_wq` to WRTDS with its bootstrap test" requires all four:
  - `fgta_wq` calibrated under every generator G1–G5;
  - WRTDS's bootstrap outside 3.5–6.5% at α = 0.05 under G3 or G4;
  - `fgta_wq`'s detection rate at equal false positives no lower than WRTDS's by more than 5 points for linear ramps;
  - its median absolute size error for linear ramps no more than 10% (relative) above WRTDS's.

  Otherwise the claim is narrowed to what holds, and each failed condition is stated in the README.
- **Change size for curved changes.** Reported per shape. Where WRTDS is more accurate, the README says so and
  points to `fgta_wq`'s step tests.
- **Annual loads.**
  - *As accurate as WRTDS-K:* the paired median-absolute-error ratio's 95% interval lies within 0.9–1.1.
  - *More or less accurate:* the interval lies wholly below or wholly above that range.
  - Band coverage is reported against 90%.
- **Prediction.** Reported as in §15; a reversal of §15's result is stated.

The README and validation docs report the result for each task, including any task where WRTDS is the better
choice.

## Limits, stated in advance

- **The no-trend data are simulated.** No real record has a known zero trend. G4 uses real residuals; G1–G3 and G5
  are models. The real-data placebo for `fgta_wq` (§13) cannot be applied to WRTDS, which tests time only.
- **The truth surface comes from WRTDS.** This favours WRTDS's mean model in arena A.
- **One country, and only nitrate for measured loads.** Sensor truth at scale exists only for nitrate.
- **WRTDS-K gives no annual interval,** so interval coverage compares `fgta_wq` with 90%, not with WRTDS-K.
- **Generalised flow normalisation is not tested.**
- **Running it ourselves is not independent.** The strongest version would have someone from the WRTDS community
  review this protocol before it runs.

## Compute

Timed on a 180-sample record (EGRET 3.0.12, EGRETci 2.0.5, one core): WRTDS fit 28 s, `runPairs` 6 s, the
bootstrap with 100 replicates about 8 minutes, WRTDS-K 4 s. `fgta_wq` `site_report` takes 5–30 s. The bootstrap
dominates. On this machine (4 cores):

| Arena | WRTDS runs | Wall time |
| :--- | :---: | :---: |
| A: 1,800 null records, with the bootstrap | 1,800 | about 60 h |
| B: 840 records, with the bootstrap | 840 | about 28 h |
| C: sensor loads, no bootstrap | about 300 fits | about 3 h |
| D: held-out prediction, no bootstrap | 1,200 fits | about 4 h |

About 4 days in all. Every result is saved on its own, so a container restart loses only the runs in progress.
The bootstrap keeps the USGS's 100 replicates; fewer would not be the USGS's test.

## Clarifications made at approval, before any data

- **Residuals.** WRTDS residuals are ln(observed) − yHat from EGRET's cross-validated fit; for censored samples,
  EGRET's random residuals (`makeAugmentedSample`) are used. G1, G2 and G4 take their variance from these.
- **G3's noise** is `fgta_wq.NoiseModel.from_record` fitted to the real record with the plain flow-adjusted design
  (level, annual sine and cosine, log Q, (log Q)², trend), converted from log10 to natural-log units.
  It is simulated exactly on the sample days (Cholesky of its covariance).
- **G5's rotation** is centred on the mean log flow for each day of the year over the window. Its slope runs
  linearly in time from −Δ/2 to +Δ/2, where Δ is the median over templates of the absolute change in the WRTDS
  surface's slope of log concentration on log flow, read at the median flow and averaged over the year, between
  1993 and 2012.
- **The target of a change in arena B** is the same for both methods: the change in the injected signal's
  water-year mean from water year 1993 to 2012. That is what WRTDS's flow-normalised change measures.
  `fgta_wq`'s estimate is its trend × 19 years, the distance between the centres of those water years; for a
  linear ramp the two targets coincide. Sizes are scaled so the target is ±ln 1.4.
  - The step is at 1 October 2002. The late ramp is flat until two-thirds of the window and linear after.
  - Injection follows §14: a value already "< limit" stays so, and a value pushed below its limit becomes
    "< limit".
- **`fgta_wq` settings:** `site_report` defaults for the trend tests (B = 499). Parts that do not affect the trend
  tests (steps, flow normalisation, memory, washout) are switched off to save time.
- **Templates:** daily flow complete over the window and the 10 years before it. The 120 are allocated across the
  19 constituents in proportion to the eligible sites, with at least 2 each. They are drawn in a seeded random
  order, one record per gauge.

## Changes after approval

- **24 December 2026, before any dataset was made or tested: template eligibility.** The first draw let through
  records sampled in only part of the window. This came to light when a WRTDS fit of a real record started in
  2002. Templates must now also be records that the USGS accepted for its 1992–2012 trend period in the national
  study, i.e. records that passed its coverage screening (quarterly samples in the first and last 2 years and in
  70% of years). They also need more than 100 sample days, because EGRET's cross-validation needs more samples
  than its minimum of 100. The draw was repeated with the same seed; the first draw's WRTDS fits were deleted
  unread.
  Under this rule, unfiltered orthophosphate has no eligible record, so the templates cover 18 of the 19
  constituents (1,444 eligible records at 351 gauges).
- **24 December 2026, before any load was estimated: scored water years in arena C.** No sensor site has a water
  year with every day measured, because approved nitrate and discharge both have gaps. So the "complete water years"
  rule selected no site. Replaced by the rule of §19: a water year is scored if at least 300 days have both values,
  and the truth and all three estimates are summed over those same days.
  - WRTDS and `fgta_wq` need discharge on every day, so discharge gaps of up to 30 days are filled by log-linear
    interpolation. The USGS also filled discharge gaps in its national study.
  - The modelling span is the longest stretch with no longer gap.
- **24 December 2026, before any load was estimated: sensor sites used in earlier trend tests.** I first also
  left out 22 sensor sites used in earlier trend tests (validation §19, long sensor records). They were never used
  for loads, and the protocol does not exclude them. Without them, only 11 sites qualified (1 for the monthly
  design).
  - The primary result follows the protocol as written: all 32 qualifying sites, 13 of them with the monthly design.
  - The result without the 22 sites is reported alongside.
- **24 December 2026, before any result was seen: running the WRTDS tests on several machines.** The WRTDS
  bootstrap needs about 350 processor-hours, so the arena A/B WRTDS tests are split by template across 8 machines
  (`run W FLOWCACHE 4 k 8`). Each machine rebuilds the inputs from the public USGS data (`fetch`, `rebuild`, `truth`,
  `make`) and must reproduce the first machine's datasets exactly (`checksum`) before it runs anything.
  - The rebuild reproduced every template except T020. EGRET's `run_WRTDS` adds random jitter to the sample
    (`jitterSam`) when a local regression fails, and that happens for T020, so its reference fit varies slightly
    from run to run (at most 0.003 in log concentration, on a few days). The other machines therefore copied the
    first machine's T020 fit values. With them, every machine's datasets matched the first machine's exactly.
  - So both methods were tested on the same datasets. The `fgta_wq` tests had already run on the first machine.
- **24 December 2026, before any result was seen: two implementation details made explicit.**
  - Arena D runs §15's `wrtds.R` unchanged, so WRTDS and WRTDS-K use EGRET's default windows (windowY 7, windowQ 2,
    windowS 0.5) for all 120 records. For the 6 records where the release used windowQ 1, this differs from arenas
    A and B.
  - In arena C, a grab sample's value is that day's daily mean sensor nitrate (the sensor record holds daily means).
- **24 December 2026, before any result was seen: arena D run on a separate machine.** Arena D runs on one other
  machine, which rebuilds its inputs from public data and checks them by checksum against the first machine
  (records and prepared inputs, both identical). It sends back the scored output only.

## Notes made after the results

No analysis was changed after any result was seen. These notes record failures and corrections to what the
protocol said it expected.

- **Failures, all dropped for both methods.**
  - T005 and T028: no sample in water year 2012, so `runPairs` cannot compare 1993 with 2012. All 22 datasets of
    each failed. The eligibility screen required quarterly samples in the last 2 years, but not a sample in the last
    year itself. A check of all 120 templates found no other record affected.
  - A_G4_T073_0, B_linear_m_T073, B_linear_m_T059 and B_linear_m_T070: fewer uncensored samples than EGRET's
    minimum of 50 (8–47).
  - Arena D: 36 of 120 records have 106–153 samples. EGRET's minimum of 100 is not met in every 80% training set of
    the random folds.
  - Arena C: 8 runs of the monthly design, at 4 sites, are below WRTDS's minimum of 100 samples. Six have 89–100
    grabs. In the other two, EGRET's own cross-validation falls below 100. One site lost all 4 replicates, so 12 of
    the 13 monthly sites are scored.
- **Arena B, the step.** The protocol expected `fgta_wq`'s linear trend to overstate a mid-window step about
  1.5-fold. That holds for ordinary least squares. GLS under persistent noise gives more weight to the ends of the
  record, and the median overstatement is 18%.
- **Arena C, one-site interval.** In the sensitivity check, the monthly design has only 1 site. Its "interval"
  resamples that one site and means nothing. The label "more accurate" on that row is not a result.
- **Why `fgta_wq` is conservative under G2 and G4.** This is a diagnosis made after the results. Both generators
  have little variance at periods longer than a few years, yet `fgta_wq` reads β of 0.49 and 1.05 (medians) from
  the shorter periods.

