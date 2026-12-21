# Long dense records: trend at monthly resolution, short-term slope from blocks — protocol

Written before any code for it existed and before any of its results were seen.

## Why

The two-slope noise option failed its pre-written check (`twoslope_calibration.py`). The exploratory study that
followed (`TWOSLOPE_STUDY.md`) found the cause:

- In a daily record of a few years, the long-period slope of the spectrum is fixed by the few Fourier ordinates
  beyond the break.
- It comes out too low, and the trend's SE with it.
- The record alone cannot show when this has happened.

**The design tested here takes each part of the spectrum from data that can measure it:**

- **Long-period slope, and the trend test, from a long record at monthly resolution.** The number of long periods
  a record holds grows with its length, not with its sampling density, so monthly data lose little of the trend
  information. A single power law with a nugget, fitted to a monthly series, is the package's best-validated case
  (docs/validation.md §2, §13–§18).
  - Point samples fold the short-period storm noise into near-white noise, which the nugget absorbs.
  - Monthly means are modelled exactly from the daily model, so averaging does not bend the spectrum.
  - The bend must lie well inside a month for this to work. Breaks of 7–30 days are what the sensor records seen
    so far show (docs/validation.md §19).
- **Short-period slope and break from many short blocks of the dense data** (averaged block spectra, Welch 1967).
  These are well measured. They describe day-to-week variability. Here they are only described; any use for daily
  loads or bands needs its own test.

This design came out of the study above, which used the simulated noises listed below. It is therefore tested on
new seeds and new record lengths (stage 1), and then on real records not used anywhere in this repository (stage 2).

## Two versions of the trend test

Both use the default engine settings: power-law grid, nugget grid and priors, null "h1", B = 199, design intercept
+ 2 annual harmonics, tested column a linear trend.

- **L1, point subsample.** One daily value per calendar month: the value on the 15th, or else the nearest day with
  data within 7 days (the earlier day on a tie). A month with no such day is left out. Times are the actual days.
  The months are tested with `signal_test` as they stand, as for grab samples.
- **L2, monthly means modelled exactly.**
  - A calendar month is kept if it has data on at least 15 days. Its value is the mean of those days.
  - The design columns are averaged over the same days.
  - The noise is the daily model, σ²(K_β + η I) on days. The covariance of the monthly means is A Σ_daily Aᵀ, where A
    averages each month's days with data. So the power-law part is averaged over all pairs of days, and the nugget
    adds η/n_a to month a, which has n_a days.
  - Everything else (grids, priors, posterior averaging, bootstrap) is as in the default engine.
  - This needs a new engine option. It will be written and checked before stage 1 runs:
    - the covariance against a direct average of the daily covariance matrix, on a small record;
    - and, with one day per month, it must reproduce the point-sample engine exactly.

## Stage 1: simulation

**Records.**

- Daily, with an annual cycle of amplitude 0.6 noise SD.
- About 10% of days missing, in outages of 5–31 days, 2 per year on average.
- Noise of unit variance, made as in `twoslope_diagnose.gen`: the same spectra, outer scale and normalisation.
- **Lengths:** 10, 15 and 25 years.

**Noises** (spectrum; white share):

| Noise | Spectrum | White share |
| :--- | :--- | :--- |
| `pl10` | 1/f at all periods | 25% |
| `pl15` | f^−1.5 at all periods | 10% |
| `ts_typical` | f^−2.5 below 14 d, f^−1.0 beyond | 10% |
| `ts_flat` | f^−2.0 below 30 d, f^−0.5 beyond | 10% |
| `ts_offgrid` | f^−2.2 below 20 d, f^−1.2 beyond | 10% |
| `ts_steep` | f^−2.5 below 7 d, f^−1.5 beyond | 10% |
| `steep0` | as `ts_steep` | 1% |
| `smooth` | S = f^−1 (1 + (14 f)²)^−0.75 | 10% |
| `ts_long` | f^−2.5 below 120 d, f^−1.0 beyond | 10% |

`ts_long` has its break beyond a month. It is the case this design is not meant to handle, and it is reported
without a criterion.

**Seeds.** Record i of noise N, length Y years and trend size T:
`zlib.crc32(f"longrec|{N}|{Y}|{i}|{T}".encode())`. These seeds are new; no earlier script used them.

**Null rows:** 150 records per noise and length, no trend, both versions on the same records.

**Power rows:** reported without a criterion.

- A trend of 1 noise SD over the record, added as in `twoslope_calibration.py`.
- 100 records each of `pl10`, `ts_typical`, `ts_flat` and `ts_steep`, at 15 years.

**Oracle.** For every record and version: the GLS trend estimate on that version's monthly data under their exact
true covariance. That covariance comes from the true daily spectrum, white share and the record's normalisation,
with the same design. Its 95% interval width is 2 × 1.96 × its true SD. This is the best width any test could give
on those data.

**Criterion C1** (per noise except `ts_long`, length and version): the false-positive rate at α = 0.05 is at most
7.5%, and its exact binomial 95% interval includes 5%. This is the criterion the two-slope option failed.

**Reported for every row without a criterion:**

- the median interval width of the test over the oracle's;
- the median fitted β, against the true long-period slope;
- for the power rows, power.

## Short-term slope from blocks (stage 1, same records)

**Blocks.** Non-overlapping 90-day windows from the start of the record.

- A window is used if at least 90% of its days have data and no gap is longer than 3 days.
- Gaps are filled by linear interpolation within the window.
- Each window is detrended (linear) and tapered (Hann).
- The periodograms of all used windows are averaged.

**Fit.** At periods of 2 to 45 days, a broken power law plus white noise:

S(f) = a · bpl(f; b_beyond, b_hi, break) + w,

with b_hi in [0.5, 4], b_beyond in [0, 3], break in [3, 45] days (fitted on log scale), and a, w ≥ 0.

- The fit is by the Whittle likelihood of the averaged periodogram. Each ordinate is gamma-distributed, with 2 ×
  (number of windows) degrees of freedom divided by the taper's variance inflation.
- Starting values come from a coarse grid.

**Criterion C2** (10 years; noises `ts_typical`, `ts_flat`, `ts_offgrid`, `ts_steep`, `steep0`):

- the median absolute error of b_hi is at most 0.25;
- the fitted break is within a factor of 2 of the true break in at least 75% of records.

**Reported without a criterion:** the same at 15 and 25 years; the fitted b_hi and break for `pl10`, `pl15`,
`smooth` and `ts_long`.

## What follows from stage 1

- **Minimum length.** For each version, L* is the shortest tested length at which it passes C1 for all eight noises
  and also passes at every longer tested length.
- **No version qualifies** (no L* up to 25 years): the design is reported as failed and stage 2 is not run.
- **Both versions qualify:**
  - the one with the smaller L* goes to stage 2;
  - if L* is equal, the one with the smaller median width over the oracle, pooled over the four power rows, goes;
  - if that too is equal to two decimals, L1 goes, as the simpler.
- **C2 alone decides whether the block estimate of the short-term slope is described in the documentation**, as a
  description of day-to-week variability, not as part of any test.

## Stage 2: real records (only if stage 1 yields a version and its L*)

**Records.** USGS continuous nitrate sensors: daily means (statistic 00003) of parameter 99133, with daily mean
discharge (00060) at the same site, from NWIS daily values.

- **Window:** the L* complete water years ending 30 September 2025.
- **Candidates:** from the NWIS site catalogue, queried for each of the 50 states, DC and Puerto Rico. Stream sites
  (site type starting "ST") with daily-mean series of both parameters that begin on or before the window's start and
  end on or after its end.
- **Order:** candidates sorted by site number, then put in random order by
  `numpy.random.default_rng(20261222).permutation`.
- **Selection:** walk that order. Keep a site if both of these hold for the chosen version:
  - at least 80% of the window's months are usable under its own rule (L1: a sampled day; L2: at least 15 days),
    counting a day only if it has approved nitrate and discharge values above 0;
  - no run of more than 12 consecutive unusable months.

  Stop at 30 kept sites, at most 6 per state. Only the presence of values is looked at during selection.
- The 21 sites chosen for the two-slope test (`../usgs/sensor_twoslope_sites.csv`, not analysed) are candidates
  like any other. Most will be too short.

**Test.** The placebo test of `../usgs/SENSOR_TWOSLOPE_PROTOCOL.md`, at monthly resolution:

- 12 placebos per record: synthetic daily 1/f^b series, b = 0.5, 1.0, 1.5, 4 draws each, seeds from the site number.
  Each is taken on the record's days and reduced to monthly values exactly as y is (L1: the same sampled days; L2:
  the same monthly means).
- Two designs:
  - as measured: intercept + 2 harmonics;
  - flow-adjusted: as measured plus log Q, (log Q)² and log Q × time. These are taken on the sampled days (L1) or as
    monthly means of the daily terms (L2).

**Criterion P1**, for each design: the false-positive rate at α = 0.05 is at most 7.5%, and its 95% interval (2,000
resamples of whole records) includes 5%.

**If fewer than 8 sites qualify**, P1 cannot be judged. The design is then reported as passing in simulation only,
labelled experimental, and not recommended.

**Reported without a criterion:** for each record, the trend's interval width under the chosen version, and the
block estimate of the short-term slope and break.

## What follows overall

The design is documented for dense records of at least L* years only if it passes C1 in stage 1 and P1 in stage 2.
The recommendation would read: test the trend on monthly data of the chosen version; describe short-term
variability by the block estimate if C2 passed.

Otherwise it is reported as failed in docs/validation.md and is not offered. It is not changed and rerun on these
records.

The default daily test and the existing guidance for sensor records (docs/validation.md §19) are unchanged either
way.

Reference: Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra.
*IEEE Transactions on Audio and Electroacoustics* 15, 70–73.
