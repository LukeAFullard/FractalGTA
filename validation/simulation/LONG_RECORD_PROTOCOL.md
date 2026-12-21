# Long dense records: trend at monthly resolution, short-term slope from blocks — protocol

Written before any code for it existed and before any of its results were seen. Revised once, after a review and
still before any code: see "Revision" at the end.

## Why

The two-slope noise option failed its pre-written check (`twoslope_calibration.py`). The exploratory study that
followed (`TWOSLOPE_STUDY.md`) found the cause:

- In a daily record of a few years, the long-period slope of the spectrum is fixed by the few Fourier ordinates
  beyond the break.
- It comes out too low, and the trend's SE with it.
- The record alone cannot show when this has happened.

**The design tested here takes each part of the spectrum from data that can measure it:**

- **Long-period slope, and the trend test, from a long record at monthly resolution.** The number of long periods
  a record holds grows with its length, not with its sampling density.
- **Short-period slope and break from many short blocks of the dense data**, whose spectra are averaged (Welch
  1967). These are described here, not used in any test.

This design came out of that study. The study also tried plain monthly means of 3-year records as if they were point
samples, which bent the spectrum (TWOSLOPE_STUDY.md §5). So the design is tested on:

- new seeds and new record lengths (stage 1);
- a grid of synthetic spectra with known structure (stage 1, accuracy grid);
- real records not used anywhere in this repository (stage 2).

## Choices and their reasons

| Choice | Reason |
| :--- | :--- |
| Monthly resolution for the trend | Monthly sampling resolves periods down to its Nyquist period of about 60 days. Spectral breaks in the sensor records seen so far lie at 7–30 days (docs/validation.md §19), so a monthly series holds only the long-period part, where one slope is the claim being tested. Monthly data of 10–25 years is also the setting in which the default test is validated (§2, §13–§18). |
| L1: the value on the 15th, else the nearest day within 7 days | Any fixed rule is valid. Mid-month keeps samples about a month apart; the 7-day window saves months broken by short outages without putting two samples within a week. A seeded random day per month (how grab samples fall) is reported as a sensitivity check. |
| L2: months with data on at least 15 days | The averaging is modelled exactly, so no threshold biases the test. The threshold only trades fewer months against noisier means; half a month is the middle. |
| Record lengths 5, 8, 10, 15, 25 years | Real sensor records set the short end. The NWIS catalogue (metadata only, no values looked at; `../usgs/sensor_catalogue_lengths.py`) lists stream sites with daily nitrate (99133) and discharge whose series span a window ending 30 September 2025 and hold values for at least 80% of its days: 38 for 5 years, 31 for 8, 22 for 10, 10 for 12, 2 for 15 and none for 20 or more. 25 years is the grab-record length the default test is validated on; 15 lies between. |
| Block length 180 days, 50% overlap, fitted at periods of 2–60 days | See "Block length" below. 90 and 360 days are reported as sensitivity checks. |
| First differences before the block periodogram | Pre-whitening: the steep short-period spectra (slopes up to 3) otherwise leak through the taper and flatten the estimated slope. Differencing makes them flat enough for a Hann taper; the periodogram is then divided by the difference filter's response, 4 sin²(πf) (Percival and Walden 1993). |
| 600 records per null row; pass at no more than 7.5% false positives | See "Criterion C1" below. |

**Block length.** The block sets two things.

- **The longest period the block spectrum resolves.** About a third of the block length, once detrending and taper
  have spoiled the lowest two ordinates.
  - This must reach the monthly design's Nyquist period, about 60 days. Then the block and monthly parts of the
    spectrum meet, and a break of up to 30 days is seen with a factor of 2 in period beyond it.
  - 180 days gives 60 days. A 90-day block would stop at 30 days, putting a 30-day break at the edge, where it
    cannot be located.
- **How many blocks are averaged.** The variance of each averaged ordinate falls with the number of blocks.
  - Longer blocks are fewer, and a block must lie between outages.
  - 180 days with 50% overlap gives about 4 blocks per gap-free year.

180 days is the shortest block that meets the first requirement. The sensitivity checks at 90 and 360 days show
what the choice changes.

## Two versions of the trend test

Both use the default engine settings: power-law grid, nugget grid and priors, null "h1", B = 199, design intercept
+ 2 annual harmonics, tested column a linear trend. A false positive is p < 0.05.

- **L1, point subsample.** One daily value per calendar month, chosen as in the table. A month with no such day is
  left out. Times are the actual days. The months are tested with `signal_test` as they stand, as for grab
  samples.
- **L2, monthly means modelled exactly.**
  - A calendar month is kept if it has data on at least 15 days. Its value is the mean of those days.
  - The design columns are averaged over the same days.
  - The noise is the daily model, σ²(K_β + η I) on days, with K_β normalised as the engine normalises a record's
    daily covariance. The covariance of the monthly means is A Σ_daily Aᵀ, where A averages each month's days with
    data. So the power-law part is averaged over all pairs of days, and the nugget adds η/n_a to month a, which has
    n_a days.
  - Everything else (grids, priors, posterior averaging, bootstrap) is as in the default engine.
  - This needs a new engine option. It will be written and checked before stage 1 runs:
    - the covariance against a direct average of the daily covariance matrix, on a small record;
    - with one day per month, it must reproduce the point-sample engine exactly.

## Stage 1: simulation

**Records.**

- Daily, with an annual cycle of amplitude 0.6 noise SD.
- About 10% of days missing, in outages of 5–31 days, 2 per year on average.
- Noise of unit variance, made as in `twoslope_diagnose.gen`: the same spectral construction, outer scale and
  normalisation.

**Named noises:**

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

`ts_long` has its break beyond the monthly Nyquist period. It is the case this design is not meant to handle, and
it is reported without a criterion.

**Seeds.** Record i of noise N, length Y years and trend size T (written as in the table, e.g. "0.0" or "1.0"):
`zlib.crc32(f"longrec|{N}|{Y}|{i}|{T}".encode())`. The accuracy grid uses
`zlib.crc32(f"longgrid|{b_lo}|{b_hi}|{break}|{white}|{i}".encode())`. No earlier script used these seeds.

**Null rows:** 600 records per named noise and length (5, 8, 10, 15 and 25 years), no trend, both versions on the same
records.

**Power rows:** reported without a criterion.

- A trend of 1 noise SD over the record, added as in `twoslope_calibration.py`.
- 200 records each of `pl10`, `ts_typical`, `ts_flat` and `ts_steep`, at 15 years.

**Oracle.** For every record and version: the GLS trend estimate on that version's monthly data under their exact
true covariance. That covariance comes from the true daily spectrum, white share and the record's normalisation,
with the same design. Its 95% interval width is 2 × 1.96 × its true SD. This is the best width any test could give
on those data.

**Criterion C1** (per named noise except `ts_long`, length and version): at most 45 of 600 false positives (7.5%).

- With 600 records, a test whose true rate is 5% fails one row with probability 0.003. Over all 40 rows of a version
  (8 noises, 5 lengths) that is 12%.
- A row whose true rate is 10% passes with probability 0.02.
- The earlier criterion (150 records, and an exact interval that must include 5%) would fail a perfectly calibrated
  test somewhere among 40 rows with probability 0.95. It would also fail a test that is merely conservative (true
  rate 2%) almost surely. Conservatism costs power, not validity, so it is reported through the width over the
  oracle instead.

**Reported for every row without a criterion:**

- the false-positive rate;
- the median interval width of the test over the oracle's;
- the median fitted β against the true long-period slope;
- for L1, the same with a seeded random day per month;
- for the power rows, power.

## Accuracy grid (stage 1): synthetic spectra with known structure

Spectra are made exactly as above, with every combination of:

- long-period slope b_lo: 0.5, 1.0, 1.5;
- short-period slope b_hi: 2.0, 2.5, 3.0;
- break: 3, 7, 14, 30, 60 days;
- white share: 1%, 10%, 25%.

That makes 135 bilinear cells. Twelve single-slope cells (slope 0.5, 1.0, 1.5 or 2.0 at the same three white
shares) are negative controls. Each cell has 50 records of 10 years, with no trend.

For every record, against the known truth:

- **Long-period slope:** the fitted β of L1 and of L2 against b_lo.
- **Short-period slope:** the block fit's b_hi against the true b_hi.
- **Break:** the block fit's break against the true break.
- **Spurious breaks (negative controls):** how often the block fit puts a slope change of more than 0.5 inside the
  fitted range.
- **Trend tests:** false positives of L1 and L2. With 50 records a cell, these are reported without a criterion, as
  a map of where the design holds.

**Block fit.**

- Blocks of 180 days, overlapping by 50%, are cut from stretches of the record with no gap longer than 3 days.
  Shorter gaps are filled by linear interpolation.
- Each block is differenced, detrended and Hann-tapered, then its periodogram is divided by 4 sin²(πf).
- The periodograms of all blocks are averaged.
- At periods of 2–60 days, a broken power law plus white noise is fitted, S(f) = a · bpl(f; b_beyond, b_hi, break)
  + w, by the Whittle likelihood of the averaged periodogram.
  - b_hi lies in [0.5, 4] and b_beyond in [0, 3].
  - The break lies in [3, 60] days and is fitted on log scale.
  - a, w ≥ 0, with starting values from a coarse grid.

**Criterion C2:** the block estimate is accurate where the design claims to work, meaning cells with a break of 3–30
days and a white share of at most 10% (72 cells). C2 passes if, in at least 90% of those cells, both:

- the median absolute error of b_hi is at most 0.25;
- the fitted break is within a factor of 2 of the true break in at least 75% of records.

The same summaries for the other cells are reported without a criterion, as is the spurious-break rate.

## What follows from stage 1

- **Minimum length.** For each version, L* is the shortest tested length at which it passes C1 for all eight named
  noises and also passes at every longer tested length.
- **No version qualifies** (no L* up to 25 years): the design is reported as failed and stage 2 is not run.
- **L* is longer than 12 years:** fewer than 8 real records are long enough (see the catalogue count above), so
  stage 2 cannot be run. The design is reported as passing in simulation only, labelled experimental, and not
  recommended.
- **Both versions qualify:**
  - the one with the smaller L* goes to stage 2;
  - if L* is equal, the one with the smaller median width over the oracle, pooled over the four power rows, goes;
  - if that too is equal to two decimals, L1 goes, as the simpler.
- **C2 alone decides whether the block estimate of the short-term slope is described in the documentation**, as a
  description of day-to-week variability, not as part of any test. Its use for daily loads or bands would need its
  own test.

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
  like any other.

**Test.** The placebo test of `../usgs/SENSOR_TWOSLOPE_PROTOCOL.md`, at monthly resolution:

- 12 placebos per record: synthetic daily 1/f^b series, b = 0.5, 1.0, 1.5, 4 draws each, seeds from the site number.
  Each is taken on the record's days and reduced to monthly values exactly as y is (L1: the same sampled days; L2:
  the same monthly means).
- Two designs:
  - as measured: intercept + 2 harmonics;
  - flow-adjusted: as measured plus log Q, (log Q)² and log Q × time. These are taken on the sampled days (L1) or as
    monthly means of the daily terms (L2).

**Criterion P1**, for each design: the false-positive rate at α = 0.05 is at most 7.5%, and the lower end of its 95%
interval (2,000 resamples of whole records) is at most 5%. The test fails if its rate is clearly above 5%. A test
that is clearly below 5% does not fail; its width is reported.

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

## Revision (after review, before any code)

The first version of this protocol was revised before any code was written or anything was run.

- **More records and a one-sided criterion (C1, P1).** It had 150 records per row and required the interval to
  include 5%. As shown above, that would almost surely have failed a correct method.
- **Block length from 90 to 180 days, with its reason stated.** A 90-day block could not locate a 30-day break.
  Blocks now overlap by 50% and are cut from gap-free stretches, and the data are pre-whitened. The degrees-of-freedom
  wording of the block fit was dropped: it does not affect the estimate.
- **The accuracy grid was added**, to test the estimates against known bilinear structure.
- **The L1 random-day check was added.**
- **Record lengths 5 and 8 years were added**, after a catalogue count showed that sensor records of 15 years or
  more barely exist. A minimum length that no real record reaches could never be tested on real data.

A side finding of this review concerns the earlier two-slope check: its rule, 150 records and 5 rows, would also
fail a correct method about 32% of the time. Its failure still stands on this ground alone:

- it failed with 14 and 13 of 150;
- for a correct method, two rows reaching 13 or more has probability 0.014;
- the mechanism was confirmed separately (TWOSLOPE_STUDY.md).

References:

- Percival, D. B. & Walden, A. T. (1993). *Spectral Analysis for Physical Applications*. Cambridge University
  Press.
- Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra. *IEEE Transactions on
  Audio and Electroacoustics* 15, 70–73.
