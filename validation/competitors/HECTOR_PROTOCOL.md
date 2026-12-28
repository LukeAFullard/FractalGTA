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

## Amendments

Written on 28 December 2026, after the gates and before any H1, H2 or H3 result.

- **~~Coverage is scored at 95%, not 90%.~~ Withdrawn on the same day.** This amendment said that `signal_test`
  returns only a 95% interval. That was wrong: `SignalTest.ci(level)` gives the inverted test at any level, and the
  harness had stored only `ci95`. `fgta_wq` was therefore rerun on every H1 and H2 record with the same seeds,
  storing `ci(0.90)` (`hector_compare.py rerun90`; rows `hector_h1_f90_rows.csv`, `hector_h2_f90_rows.csv`).
  The scorer stops unless every rerun p-value equals the first run's; all 13,920 did. C4 is scored at the
  protocol's 90% (Hector: trend ± 1.645 σ_trend), and 95% is also reported.
- **The daily grid is run.** The timing run took 0.3 s.
- **G-H1 failed as written.**
  - Example 2, run as shipped, gave a trend of 1.270 ± 0.076 mm/yr. That matches the "Expected output" printed in
    the example's README (1.270 ± 0.075) to the last digit but one.
  - It does not match the shipped `estimatetrend.json` (1.304 ± 0.069). That file's bias term is on a different
    datum (19,129 against 6,934 mm), so it appears to come from an older version of the data file.
  - The shipped `.mom` file is identical to the one the conversion produces.
  - Examples 1, 4, 5 and 7, run as shipped, reproduce their own JSON to 3–4 significant figures (example 1:
    16.7616 ± 1.0804 against 16.7618 ± 1.0807). Example 3's run stopped with an error and is not counted.
- **G-H2 failed as written.** The mean of Hector's β over the 200 records was 0.945 (sd 0.060), outside 1 ± 0.05.
  Its white fraction was 0.36, against a share of 0.25.
- **A diagnosis after the failure.**
  - Hector's power-law model is fractionally integrated noise. Its spectrum falls as (2 sin πf)^−β, which near the
    Nyquist frequency has less power than the exact f^−β of `long_record.py`'s generator.
  - The same check on records drawn from Hector's own model (d = 0.5, started at the first day, white fraction 0.25):
    mean β 0.970 (sd 0.040), white fraction 0.21. That passes.
  - The sign convention is confirmed: β = 2d.
  - Rows: `hector_gate_h2.csv` and `hector_gate_h2_own_model.csv`.
- **The user chose to run the comparison** with both gate failures disclosed, as was done for QWTREND.
- **H1 keeps `long_record.py`'s generator,** as fixed. Its noise is not exactly the model of either method, as real
  records are not. Its slight high-frequency excess is the same for both methods.

## Results (28 December 2026, recorded as read; `hector_scores.txt`)

No fit failed for either method in H1, H2 or H3.

**C1: calibration in simulation (H1, 400 trend-free records per cell, monthly grabs).**
- **Primary Hector** (monthly grid, power law + white) is in the 3.5–7.5% band in **2 of 24** criterion cells. Its
  false positives at a nominal 5% are 6.5–42.8%. They are worst at β = 1.5 (30–43%), because Hector's power-law
  index cannot exceed β = 1 (d < 0.5): 63% of its monthly fits sit at that bound.
- **The other Hector settings:**
  - daily grid, power law + white: 2 of 24 cells, up to 59.5%;
  - monthly grid, GGM + white: 2 of 24, 6.2–15.0%;
  - daily grid, GGM + white: 10 of 24, 4.5–13.0%.
- **`fgta_wq`** is in the band in **20 of 24** cells.
  - **Outside, on the liberal side:** 10.0% for 5-year pure power-law records (β = 1). This failure was already
    known from `long_record.py` (8.8% at 5 years).
  - **Outside, on the cautious side:** 2.5–3.2% in three cells.
- **The bootstrap is what calibrates `fgta_wq`.** Its own plug-in p, with the noise treated as known, gives
  1.0–7.0% in the criterion cells here, because its β reads high in simulation, which widens even the plug-in
  interval.
- **ts_long** (reported only): `fgta_wq` 1.2–2.8%, primary Hector 7.5–11.0%.

**C2: calibration on real residuals (H2, 360 trend-free records on the 120 templates).** Every method is cautious:
`fgta_wq` 0.0%, primary Hector 0.8% (0.0–1.9), the others 0.3–1.7%. The 5-year blocks leave little variance at
longer periods, as under the head-to-head's G4 (where `fgta_wq` gave 0.3%). This null cannot separate the methods'
calibration.

**C3: detection at equal false positives.**
- **H1:** primary Hector detects as many or more in all 12 cells. The paired difference is −2.0 to +13.5 points, with
  intervals including 0 in 10 cells. It exceeds 0 for ts_flat at 20 years (+13.5; 3.0–20.0), and reaches 0 for
  ts_steep at 20 years (+4.0; 0.0–9.0).
- **H2:** primary Hector 55.3% against `fgta_wq` 40.0% (+15.3; 8.1–23.1).
- **Equal false positives is not a setting a user has.** Hector reaches it only at the α set from the truth: below 0.05%
  in place of 5% at β = 1.5, and 0.06–4% elsewhere (`fgta_wq`: 1.5–13%). At the stated α of 0.05 on H2, Hector detects 26.7% of changes and
  `fgta_wq` 8.1%, on a null where both are cautious.

**C4: coverage of the true trend (H1), at the protocol's 90% and at 95%.**

| Method | 90%: trend-free / with trend | 90%: median width | 95%: trend-free / with trend | 95%: median width |
| :--- | :---: | :---: | :---: | :---: |
| `fgta_wq` | **91.2% / 89.5%** | 0.50 | **95.2% / 93.5%** | 0.63 |
| Hector monthly grid, power law + white | 72.6% / 74.5% | 0.29 | 79.5% / 81.2% | 0.35 |
| Hector monthly grid, GGM + white | 85.2% / 84.4% | 0.40 | 89.5% / 88.6% | 0.48 |
| Hector daily grid, power law + white | 67.0% / 73.3% | 0.26 | 73.7% / 78.8% | 0.31 |
| Hector daily grid, GGM + white | 88.8% / 87.5% | 0.45 | 92.5% / 91.1% | 0.54 |

Hector's coverage does not improve with record length (90%: 72.4%, 73.4% and 71.9% at 5, 10 and 20 years; 95%:
79.0%, 80.2% and 79.2%). On the H2 real-residual null every method's interval over-covers (90%: 97.2–99.4%).

**C5: β.**
- **H1:** `fgta_wq`'s bias is +0.03 to +0.41; primary Hector's is −0.05 to −0.52, capped at 1.
- **H3, study 1's simulated cells:** E1's median RMSE over the verdict cells is 0.235, against 0.497 (E6, monthly
  grid) and 0.413 (E6d, daily grid). **E1 holds up.** At β = 1.5 Hector reads 1.0 every time (bias −0.50, SD 0).
- **H3, real sensor records** (18 sites; each estimator scored on its own fits), RMSE (bias) against the daily
  reference:

  | Design | E1 | E6 Hector monthly grid | E6d Hector daily grid |
  | :--- | :---: | :---: | :---: |
  | weekly (36) | 0.49 (+0.42) | **0.16** (−0.01) | 0.28 (+0.16) |
  | irregular (72) | 0.47 (+0.39) | **0.27** (−0.13) | 0.28 (+0.17) |
  | monthly (72) | 0.26 (+0.16) | 0.28 (−0.13) | **0.23** (+0.09) |

  The reference β is 0.28–1.24 (median 0.81), mostly below Hector's bound, and 66% of E6d's fits sit at it.
  On weekly samples E6 averages to calendar months first, as `fgta_wq`'s monthly means do.

**What follows.**
- **Hector is outside 3.5–7.5% in 22 of 24 criterion cells of C1.** That is the evidence the protocol named for the
  bootstrap. A model-based trend interval, with the noise parameters treated as known, is too narrow on monthly
  water-quality records: its 90% interval covers the truth about 73% of the time, and its 95% interval about 80%.
- **`fgta_wq` is outside the band in 4 cells** (one liberal, known before; three cautious). Hector is inside the band
  in none of those four.
- **Where Hector does better:**
  - at equal false positives it detects as many changes or more, as QWTREND does;
  - on real sensor records sampled weekly or irregularly, its β is closer to the reference.

  Neither changes anything in `fgta_wq`, as fixed.
