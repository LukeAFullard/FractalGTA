# Flow coupling by timescale, with surrogates of the flow record — protocol

Written before any code or result of this study.

## The question

At which timescales does concentration follow flow? A river can dilute during storms (days), flush stored solutes
in wet seasons (months), and respond to wet and dry years (years), with different signs and strengths. The package
answers part of this already, with a model: one or two exponential flow stores with timescale τ (validation §11:
store detected in 80–98% of records with one, 4% falsely without one), the elasticity at mean flow, and a comparison
of both between two sites (§22, T2 and T3, both passed). That model assumes the response has the shape of an
exponential store. The question here is model-free: how strongly concentration follows the part of flow that
varies on each of a few fixed timescale bands, and whether each is more than chance.

## Why surrogates, and why here they might work

The surrogate trend test failed (SURROGATE_PROTOCOL.md) because the surrogates were made from the concentration
record, a short, persistent window whose ends do not match, and because the thing tested, a ramp, sits at the
lowest frequencies, where that mismatch does its harm. This study makes the surrogates from the **daily flow** record
instead, one band at a time:

- **The concentration noise model is not needed.** Under the null "no coupling in band k", concentration is
  independent of the band-k part of flow given the other bands. If the band-k Fourier phases of flow are
  independent and uniform (true for stationary Gaussian flow on a circle), replacing them with random phases gives
  copies of flow that are, jointly with the concentration record, distributed exactly as the real flow. The test is
  then exact **whatever the concentration noise is**, including the steepening spectrum on which `fgta_wq` gives
  19–30% false positives (§12). That is the reason, stated in advance, to test it.
- **The end mismatch is smaller.** The flow record is daily and longer than the concentration record, and the bands
  stop at 5 years, so even the slowest band repeats several times within it.

## What is expected to go wrong, said before running

- **Flow is not Gaussian.** Storms make log flow skewed and spiky, so its Fourier phases are not independent across
  frequencies. Randomising one band's phases then changes how storms look in that band. The test may lose level,
  most likely in the event band, which carries the storms. The direction is not known in advance.
- **The slowest band.** Periods of 1.5–5 years repeat only 5–16 times in a 24-year daily window, so the wrap-round
  effect that broke the trend test may still matter there.
- **Power.** The test reports a coefficient per band, not a fitted response curve, so where the exponential-store
  model is right it should have less power than that model. Its value is where the model is wrong: a response that
  changes sign with timescale, or noise the package's noise model cannot represent.
- **Monthly grabs see each band only on sample days.** The coefficient of a fast band rests on roughly 240 values of
  that band, one per sample; this lowers power but not level.

## The method

For a record with sample days t, concentration y (log scale) and daily discharge Q over a window that starts before
the first sample:
1. **Flow anomaly:** log Q minus its fit on two annual harmonics (day of year), over the whole daily window.
2. **Bands** (periods, fixed now): B1 2–30 days (events), B2 30–120 days (within a season), B3 120–548 days (four
   months to a year and a half), B4 548–1,826 days (one and a half to five years). Each band's series F_k is the
   inverse FFT of the anomaly's FFT kept only at the band's frequencies; F_k is then read on the sample days and
   standardised to unit variance on them.
3. **Statistic:** the OLS coefficient of F_k in the regression of y on [X0, F1, F2, F3, F4], where X0 is the
   intercept, the trend and two annual harmonics.
4. **Surrogates:** B = 199 copies of band k: the anomaly's FFT kept at band k's frequencies, with the amplitudes
   kept and the phases replaced by independent uniform phases; inverse FFT, read on the sample days, standardised
   with the observed F_k's mean and scale. The other bands stay as observed.
5. **p-value:** (1 + #{|b*| ≥ |b|}) / (B + 1), two-sided, for each band.

**The comparison: the same question with `fgta_wq`'s own test.** For each band, `signal_test(t, y, [X0, F_j for j ≠
k], F_k)` (default settings, B = 199): the band coefficient tested against the package's persistence-aware null.
Both are computed on every record.

## Simulation

**Flow:** the generator of `load_bands_sim.flow` (daily: an AR(1) base flow with a seasonal cycle and exponential
storm pulses, so it is skewed like real flow), 4 years of flow before the first sample, 20 years of monthly samples
on day 15 ± 0–5 (`sen_slope.make`'s schedule).

**Concentration:** y = 0.10 cos + 0.08 sin of the annual angle + Σ b_k F_k + noise. Noise: the persistent part at SD
0.15 plus a Gaussian nugget of SD 0.075 (20% of the variance), as in `sen_slope.make`. Coupling sizes b_k are in
log10 units per SD of the band series.

**Two coupling profiles,** so that every band is tested as a null somewhere:
- *fast:* b = (−0.05, −0.025, 0, 0): dilution at event and seasonal scales; the nulls are B3 and B4.
- *slow:* b = (0, 0, +0.025, +0.05): a response to wet and dry years; the nulls are B1 and B2.

**Noise:** power law β 0.5, 1.0, 1.5 (`fw.simulate_daily`, scaled as in `sen_slope.make`), and the steepening shape
of §12 (f^−0.3 to 2.5 years, f^−1.8 beyond; `steep_long_periods.spectrum`), scaled to the same SD.

**Null cells:** 4 noises × 2 profiles = 8 cells of 400 records, each giving two null band tests: 16 (cell, band)
checks of 400 tests.

**Power cells,** 300 records each, β 1.0: one per band, with only that band coupled, at θ₈₀ (the coefficient at
which GLS with the true noise covariance and the band regressors known has 80% power at α = 0.05, from 50 pilot
designs). Size adjustment for band k from that band's null tests in the β 1.0 cell where band k is a null.

Fresh seeds: "flow timescales " plus the cell and record.

### Scoring, fixed now

- **Level:** for each of the 16 (cell, band) checks, the exact binomial test of a 5% rate at 0.05 / 16, two-sided.
  Both methods are scored.
- **Power:** size-adjusted power of each method in each power cell, the difference with a 95% interval from 2,000
  paired resamples, and the raw powers.

## Real data, only for a method that passes the simulation

**R1: placebo flows.** The LAWA North Island records of the LAWA placebo test, each paired with the daily discharge
of three USGS sites (drawn at random by seed from the 35 development and out-of-sample sites), aligned by calendar
date. A river on another continent cannot drive the concentration, so every band null is true. Each record's own
design (intercept, trend, harmonics) is X0, and the four bands of the placebo flow enter together. A pairing is kept
only where the US flow covers the record and 4 years before it. **Pass:** a false-positive rate, pooled over bands,
of at most 7.5% with a 95% interval (resampling whole records) that includes 5%, and no band above 7.5%. Details not
fixed here are fixed in an amendment before R1 runs.

## Decisions, fixed now

1. **A method passes the simulation** if none of its 16 (cell, band) checks fails.
2. **A method that passes goes to R1.** If both pass the simulation and R1, the one with the higher mean
   size-adjusted power over the 4 power cells is used.
3. **If one passes both:** a function reporting, per band, the coefficient (the change in log concentration per SD
   of that band's flow) and its p-value, documented as a model-free complement to the flow-memory model, for records
   with daily discharge. No interval is offered unless a later protocol tests one.
4. **If neither passes:** nothing is added; the result goes into validation §11.
5. **No tuning.** The bands, B, the cells and the rules are as stated. Anything decided after a result is an
   amendment below, with its reason.

## What this does not claim

- Comparing two sites' band coefficients: not tested here.
- Causation: coupling in a band says concentration follows that part of flow, not why.
- Records without daily discharge, censored values.

## References

- Theiler, J., Eubank, S., Longtin, A., Galdrikian, B. and Farmer, J. D. (1992). Testing for nonlinearity in time
  series: the method of surrogate data. *Physica D* 58, 77–94. doi:10.1016/0167-2789(92)90102-S.
- Prichard, D. and Theiler, J. (1994). Generating surrogate data for time series with several simultaneously
  measured variables. *Physical Review Letters* 73, 951–954. doi:10.1103/PhysRevLett.73.951.
- Theiler, J. and Prichard, D. (1996). Constrained-realization Monte-Carlo method for hypothesis testing.
  *Physica D* 94, 221–235. doi:10.1016/0167-2789(96)00050-4.
- Lancaster, G., Iatsenko, D., Pidde, A., Ticcinelli, V. and Stefanovska, A. (2018). Surrogate data for hypothesis
  testing of physical systems. *Physics Reports* 748, 1–60. doi:10.1016/j.physrep.2018.06.001.

## Result (31 December 2026): both methods pass; `fgta_wq`'s band test is added

**Simulation** (`flow_timescales_output.txt`, rows in `flow_timescales_rows.csv`): no (cell, band) check fails for
either method. False-positive rates at 5%, 400 records per check: 3.5–5.8% for the surrogates and 3.2–6.5% for
`fgta_wq`, including the steepening noise (4.5–5.8% and 3.8–5.0%), where `fgta_wq`'s trend test gives 19–30%. The
difference is the regressor: the band series oscillate many times within the record, while a trend is a single
ramp, which is the shape that steepening noise imitates.

| Power cell (β 1.0, size at oracle 80%) | θ₈₀ (log10 per SD) | surrogate, size-adjusted | `fgta_wq`, size-adjusted | difference (95%) |
| :--- | ---: | ---: | ---: | :--- |
| events | 0.0268 | 0.683 | 0.760 | −7.7 points (−17.3 to +6.0) |
| within season | 0.0253 | 0.740 | 0.810 | −7.0 (−16.3 to −1.0) |
| seasonal to annual | 0.0286 | 0.780 | 0.803 | −2.3 (−12.0 to +1.7) |
| wet and dry years | 0.0417 | 0.650 | 0.800 | −15.0 (−20.0 to −3.7) |

`fgta_wq` comes within 0–4 points of the oracle's 80%; the surrogates lose 2–15 points more.

**R1** (`flow_timescales_real_output.txt`): 603 LAWA records, 1,809 pairings drawn and 1,651 kept, 6,604 tests per
method.

| Method | Pooled rate (95%) | By band | By constituent | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| surrogate | 4.9% (4.3–5.5%) | 3.8–6.1% | 4.1–6.8% | pass |
| `fgta_wq` | 4.9% (4.4–5.4%) | 4.2–5.7% | 3.7–6.0% | pass |

**Decisions 2 and 3 applied:** both pass; `fgta_wq`'s band test has the higher mean size-adjusted power (0.793
against 0.713), so it is the one added, as `fw.flow_timescales` (band series by `fw.band_flows`, checked identical to
this study's R1 code on 36 real record–flow pairs). The surrogate test stays in validation only. No interval is
offered.

## Amendments

### Amendment 1 (31 December 2026): R1 details, written after the simulation and before any R1 code or result

The simulation passed for both methods (all 16 checks each; `flow_timescales_output.txt`), so by decision 2 both go
to R1. The protocol left R1's details to an amendment; they are fixed here. None of them depends on the simulation
result.

- **Records:** every LAWA North Island record (site × constituent) that the package's LAWA placebo test uses:
  `usgs_data.load_series` with `FGTA_SITES=lawa` returns it (N ≥ 100, at most 40% censored) and `left_out(site,
  constituent, "placebo")` is false. Non-detects are imputed as in every LAWA placebo test. The null still holds:
  nothing in a New Zealand record depends on a US river's flow.
- **Design:** X0 is the intercept, `trend_column(t)` and two annual harmonics, as in the simulation; the record's own
  New Zealand flow is not used.
- **Placebo flows:** three US sites per record, drawn without replacement with the seed "flow timescales R1 <site>
  <constituent>" from the 35 USGS sites whose daily discharge is in the USGS cache (the development and
  out-of-sample sites). The daily window runs from 1,461 days (4 years) before the first sample to the last sample,
  by calendar date. A pairing is kept if the US site has positive discharge on at least 99% of the window's days;
  missing days are filled by linear interpolation of log discharge. Three of the 35 sites have long gaps, so some of
  their pairings will be dropped.
- **Tests:** for each kept pairing, each of the four bands is tested by both methods (B = 199), as in the
  simulation: up to 12 tests per record and method.
- **Scoring, per method:** the false-positive rate at α = 0.05 pooled over all bands and pairings, with a 95%
  percentile interval from 2,000 resamples of whole records; and each band's pooled rate. Pass as stated: pooled at
  most 7.5% with the interval including 5%, and no band's rate above 7.5%.

### Amendment 2 (31 December 2026): the addition is put under review, after the results

Decision 3 added `flow_timescales` for passing the level and power checks. After the results, the user asked what it
adds to the flow tools the package already has. This protocol never tested that, and the user guide wrongly said that
`flow_memory` cannot show dilution in storms with flushing in wet years. That sentence is corrected, and whether the
function stays is decided by BANDS_VS_MEMORY_PROTOCOL.md. The results above are unchanged.

### Amendment 3 (31 December 2026): the addition is removed

BANDS_VS_MEMORY_PROTOCOL.md found that on 551 real records the bands show nothing that the package's flow model misses
(5.4% of records depart, against 4.9% of records simulated from that model). `flow_timescales` and `band_flows` are
removed from the package. The results above are unchanged: the test is honest, but it is not needed.
