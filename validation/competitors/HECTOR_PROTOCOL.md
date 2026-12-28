# Protocol: `fgta_wq` against Hector, the geodesy trend software with the same noise model

Written on 28 December 2026, before any code for this comparison and before Hector had been run on any record.

## Why

- **What was missed.** A search of 28 December 2026 found that geodesy has fitted `fgta_wq`'s noise model
  for over twenty years: a straight-line trend, seasonal terms, and power-law plus white noise, by (restricted)
  maximum likelihood, with gaps (`docs/literature_review.md`). Hector (Bos et al. 2013; version 3.2.3,
  `hector-ts`) is the standard tool.
- **What differs.** The model is the same; the inference is not:
  - Hector reports the trend's uncertainty from the fitted model, with the noise parameters treated as known.
  - `fgta_wq` tests the trend by a parametric bootstrap that re-estimates β, the nugget and σ² in every replicate.
- **The bootstrap needs a reason to exist.** It costs about a hundred times more computing. If Hector's simpler
  interval is calibrated on water-quality records, the bootstrap is not justified by calibration, and the docs
  must say so. If Hector's interval is too narrow on short, gappy records, the bootstrap is justified, with numbers.
- **β.** Hector also estimates the spectral index. It joins study 1's comparison of β estimators as E6.

**Already known, disclosed.**
- Hector's documentation, licence, programs and bundled examples were read to write this protocol. It was not run.
- Bos et al. (2013) report that gaps push the fit towards pure power-law noise with a higher index.
- Every earlier result in this repository is known, including that `fgta_wq`'s β reads high on weekly samples.

## The competitor, as published

- **Installation:** `pip install hector-ts==3.2.3`, in the validation environment only.
  - Hector's licence is "free for non-commercial use". It is not a dependency of `fgta_wq`, and none of its code is
    copied into this repository.
- **Program:** `estimatetrend`, through its documented control file. Each record is written as a `.mom` file.
- **Monthly data, as Hector handles them:** a regular grid with a sampling period of 30.4375 days, the convention
  of its own monthly conversion (`convert_rlrdata2mom`, used for tide-gauge monthly means). Each sample goes in its
  calendar month; months without one are gaps. Where a month has two or more samples, their mean is used.
- **Daily grid (secondary):** sampling period 1 day, samples on their own days, every other day a gap. It is run only
  if the gate's timing run (below) finishes a 10-year record in at most 60 seconds on one core.
- **Noise models:**
  - primary: `Powerlaw` + `White`, the same model as `fgta_wq`;
  - secondary: `GGM` + `White` (generalised Gauss–Markov), common in geodesy.
- **Design:** offset, trend, and the annual and semi-annual terms (`seasonalsignal`, `halfseasonalsignal`). No
  offsets estimated, no outliers removed.
- **Test:** two-sided, p = 2(1 − Φ(|trend| / σ_trend)), with σ_trend as Hector reports it. The 90% interval is
  trend ± 1.645 σ_trend.
- **β:** Hector's spectral index of the power-law component, reported as β, with the sign convention checked in
  the gate.

## The comparison model

`fgta_wq` `signal_test` with the same design: intercept, two harmonics and the trend; the default noise model;
B = 199. Hector takes no covariates, so flow-adjusted designs cannot be compared. This protocol tests the
as-measured trend only.

## Gates, before any result

- **G-H1, reproduction:** Hector's bundled example 2 (monthly sea level at Cascais), run as shipped, must reproduce
  the trend and its uncertainty in its own `estimatetrend.json`, to the printed digits.
- **G-H2, sanity:** 200 simulated 10-year daily records with power-law noise (β = 1, white share 25%) on a full
  daily grid. The mean of Hector's β must be within 0.05 of 1, and this also fixes the sign convention.
- **Timing:** one 10-year monthly record on the daily grid, to decide whether the daily grid is run.
- **If G-H1 or G-H2 fails,** the comparison is not run, and the docs say Hector could not be tested faithfully.

## Data

**H1, simulation (truth known).** Fresh seeds `zlib.crc32(f"hectorsim|{noise}|{years}|{i}")`.
- **Noises:** the nine of `validation/simulation/long_record.py`.
- **Lengths:** 5, 10 and 20 years.
- **Sampling:** monthly grabs, the 15th or the nearest day with data within 7 days (`l1_days`).
- **Records:** 400 trend-free records per noise and length.
- **Power:** for the four power noises of `long_record.py`, 200 records per noise and length, each with a linear
  trend of one residual standard deviation over the record.

**H2, real records with a real null.**
- **Records:** the 120 head-to-head templates (`validation/wrtds/head_to_head_templates.csv`): their real sample
  dates and log concentrations.
- **The null:**
  - each record's residuals after an ordinary least-squares fit of intercept, two harmonics and a trend;
  - resampled in 5-year blocks of calendar time, as the head-to-head's G4;
  - with the fitted intercept and harmonics added back.

  The trend is zero by construction. 3 draws per template (360 records).
- **Power:** the same records plus a linear trend of one residual standard deviation over the record.

**H3, β against a reference.** Study 1's real records (the 18 sites of `study1_real_reference.csv`, monthly
subsamples), and study 1's simulation cells S2 (nugget 25% and 50%, β 0.5–1.5). E6 = Hector, primary model, scored
as E1–E5 were.

**Failures:** a record on which either method fails is dropped for both and listed.

## Criteria, fixed now

- **C1, calibration in simulation:** a method is calibrated in a cell if its rate at α = 0.05 is within 3.5–7.5%.
  Reported for every cell. ts_long (the 120-day break) is reported without a verdict, as in `long_record.py`.
- **C2, calibration on real records (H2):** the same band, with an interval that resamples templates.
- **C3, power at equal false positives:** in H1 (power noises) and H2, each method's α is set to its own 5%
  quantile of p under the matching null. The paired difference in detection, with an interval that resamples
  records (H1) or templates (H2).
- **C4, intervals:** coverage of the true trend by the 90% interval, and median interval width.
- **C5, β:** RMSE against the truth (H1 and S2) and against the reference (H3), and study 1's verdict rule applied
  again with E6 among the competitors.

## What follows, fixed now

- **If Hector is calibrated in every criterion cell of C1 and in C2,** and C3 shows no detection loss against
  `fgta_wq`, the README, methods and literature review say:
  - for as-measured trends on monthly records, Hector's model-based interval does as well as `fgta_wq`'s bootstrap;
  - the bootstrap's cost is justified by what Hector does not do (flow terms, non-detects, the other designs), not
    by calibration.
- **If Hector is outside 3.5–7.5% in any criterion cell of C1 or in C2,** the docs say where, with the rates. That is
  the evidence for the bootstrap.
- **If `fgta_wq` is outside the band where Hector is inside,** the docs say so.
- **β:** if E6 beats E1 under study 1's rule, the README and methods say Hector's β is better, and where.
- **Nothing in `fgta_wq` changes because of these results.** A change would need its own protocol.

## Limits, stated now

- **As-measured trends only.** Hector cannot include flow, so the comparison says nothing about flow-adjusted
  trends, which are `fgta_wq`'s default.
- **Hector's monthly grid moves each sample to its month.** On irregular grab dates this is an approximation, and it
  is how Hector is used for monthly data. The daily grid, if run, avoids it.
- **No non-detects.** Hector has no censoring; records are used as uncensored values, as in H1 and H2.
- **H2's null uses real residuals but a constructed zero trend,** as the head-to-head's G4 does.
- **Other geodesy tools (CATS, est_noise, GMWMX) are not run.** Hector is the most used and the closest in method.
