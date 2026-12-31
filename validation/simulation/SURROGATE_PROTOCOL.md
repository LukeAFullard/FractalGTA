# A surrogate-data trend test for evenly spaced records — protocol

Written before any code or result of this study.

## Why

`fgta_wq`'s trend test simulates its null from a fitted noise model: a power law plus a white nugget, with β
estimated from the record. That has two documented weaknesses:

1. **A noise shape the model cannot represent** (docs/validation.md §12): a spectrum nearly flat at short periods
   that steepens beyond a few years. On 25-year monthly records it gives 24.0% false positives at 5% with a break at
   2.5 years and f^−1.8 beyond it, and 28.5% with a break at 5 years (`steep_long_periods_output.txt`). The robust
   noise option does not fix it (19%).
2. **Estimating β.** Records whose β is read low get too narrow a null (validation §2): the test runs at 6.5–7.4%
   pooled, up to about 11% at β 1.75.

In Theiler and Prichard's (1996) terms the package's null is a *typical realisation*: simulated from a model fitted
to the record, so its level depends on how well the model and its estimates match the truth. The alternative is a
*constrained realisation*. Fourier-transform surrogates (Theiler et al. 1992) keep the record's periodogram exactly
and randomise only the phases of its Fourier components. For a stationary Gaussian process on a circle, the phases
are independent and uniform, and independent of the amplitudes. So, given the periodogram, the record is one draw
from the same set as its surrogates, and a test against them has exact level, **whatever the spectrum's shape and
without estimating anything**. Both weaknesses come from fitting a spectrum; this test fits none. That is the
reason, stated in advance, to test it.

## What is expected to go wrong, said before running

- **The record is not a circle.** Exactness needs the record to behave as if it wrapped round. A strongly
  persistent record (β ≥ 1, or the steep long-period part of the bent spectra) has ends at different levels. The
  wrap-round jump puts spurious power at all frequencies, and the surrogates do not reproduce the record's actual
  structure there. The level may be wrong exactly where it matters: strong persistence and short records. The
  direction is not known in advance.
- **Power.** The surrogates keep the record's periodogram, including the power a real trend adds at the lowest
  frequencies. Under a trend, the null therefore widens with the trend itself, so power is lost. Against a trend
  on noise that steepens at long periods, any test with the right level must have low power, because that noise
  makes trend-like excursions (§12); the question is how much power remains where the model's test is right.
- **Evenly spaced, complete records only.** The Fourier transform needs a regular grid without gaps. The surrogate
  methods for uneven sampling (Schmitz and Schreiber 1999) use simulated annealing and lose the exactness that is the
  point. So the test, if it passes, applies only to complete regular records: complete monthly series, or daily
  means of sensor records. Most grab-sample records have gaps and stay with `fgta_wq`'s test.
- **No escape from §12's limit.** A trend and long-period steepening can look the same in one record. A surrogate
  test can at best keep its level there, by having little power.

## The method

For a record y on a regular grid of n steps, nuisance design X0 (intercept and two annual harmonics), trend column
x1:
1. **Statistic:** the OLS coefficient of x1 in the regression of y on [X0, x1].
2. **Residuals** r: y minus its OLS fit on X0 alone (the trend is not removed, so that under H0 r is the noise and
   the exactness argument holds).
3. **Surrogates:** B = 199 Fourier-transform surrogates of r (Theiler et al. 1992): the real FFT of r, the
   amplitudes kept, the phases replaced by independent uniform phases, the zero-frequency term and (for even n) the
   Nyquist term kept as they are, then the inverse FFT.
4. **Null:** the OLS coefficient of x1 in the regression of each surrogate on [X0, x1].
5. **p-value:** (1 + #{|b*| ≥ |b|}) / (B + 1), two-sided.

**Choices fixed now:**
- **Plain FT surrogates**, not IAAFT (Schreiber and Schmitz 1996). IAAFT also matches the distribution of values,
  which matters for non-Gaussian noise; the noise here is Gaussian. If the method passes, IAAFT is a separate
  question for real records.
- **No end-point matching.** The known remedy for the wrap-round jump is to analyse a sub-segment whose ends match.
  It discards data and adds a tuning choice, so it is not used. If the test fails because of end effects, that is
  a finding, and a remedy would need its own protocol.
- **Not tested: surrogates of the detrended residuals.** That would restore power, but removing the fitted trend
  also removes low-frequency power from the noise, so the null would be too narrow (liberal) and the exactness
  would be lost: it becomes a typical realisation again.

## Simulation

The generator of `steep_long_periods.py` (validation §12): noise of unit variance, 75% persistent with the given
spectrum and 25% white, plus an annual cycle; design intercept + two harmonics. One change, which this method
needs: **every month is sampled, at the generator's mid-month day (day 15 + 30.44 k, rounded), with no jitter
and no missing months**, so the grid is regular in months (the one-day differences of rounding are kept, as a
monthly record would have them). Fresh
seeds: "surrogate " plus the cell and record. On each record both the surrogate test and `fgta_wq`'s default test
(`signal_test`, B = 199) are computed.

**Null cells**, 400 records each:

| cell | noise | years |
| :--- | :--- | :---: |
| pl-b0.5 | power law, β 0.5 | 25 |
| pl-b1.0 | power law, β 1.0 | 25 |
| pl-b1.5 | power law, β 1.5 | 25 |
| pl-b1.5-short | power law, β 1.5 | 10 |
| bent-2.5-1.4 | flat (f^−0.3) to 2.5 yr, then f^−1.4 | 25 |
| bent-2.5-1.8 | flat to 2.5 yr, then f^−1.8 | 25 |
| bent-5-1.8 | flat to 5 yr, then f^−1.8 | 25 |
| bent-10-1.8 | flat to 10 yr, then f^−1.8 | 25 |

The four bent cells include the two worst of §12 (24.0%, 28.5%); pl-b1.5-short is the case where the wrap-round jump
should be largest.

**Power cells**, 300 records each, at θ₈₀: the trend at which GLS with the cell's true covariance has 80% power at
α = 0.05, from 50 pilot designs of the same generator. The true covariance is the circular autocovariance of the
spectrum (the inverse FFT of the spectrum on the generator's grid), scaled to the generator's variances.
- pow-pl-b1.0: β 1.0, 25 years; size adjustment from pl-b1.0.
- pow-bent-2.5-1.8: the worst §12 shape, 25 years; size adjustment from bent-2.5-1.8.

### Scoring, fixed now

- **Level:** in each of the 8 null cells, the exact binomial test of a 5% rate at 0.05 / 8, two-sided. `fgta_wq` is
  scored by the same rule and reported.
- **Power:** in each power cell, size-adjusted power of the surrogate test and of `fgta_wq` (each at the level that
  gives 5% false positives in its matching null cell), the difference with a 95% interval from 2,000 paired
  resamples, and the raw powers.

## Decisions, fixed now

1. **The simulation passes** if the surrogate test passes the level rule in all 8 null cells **and** its
   size-adjusted power in pow-pl-b1.0 is at least half of `fgta_wq`'s (point estimates). The power floor: a test that
   finds fewer than half the trends `fgta_wq` finds on well-modelled noise would not be used even where its level is
   better.
2. **If it passes, a real-data check (R1):** a placebo test on daily means of the USGS sensor records used in
   validation §19 and the two-slope study (downloaded with the existing scripts). Each record's longest run of
   complete days of at least 5 years, the same nuisance design, and placebo signals of redness b = 0.5, 1.0 and 1.5
   (four of each per record, made as in `placebo_calibration.py`). **Pass:** a false-positive rate of at most 7.5%
   with a 95% interval (resampling whole records) that includes 5%, the criterion of every placebo test in this
   package. The details of R1 are fixed in an amendment before it runs, if it runs.
3. **If both pass:** added as an option for complete, evenly spaced records, recommended as the check to run where
   long-period steepening is suspected (validation §12), not as the default. Its documented costs: evenly spaced
   complete records only, and the power loss measured here.
4. **If the simulation fails:** not added. The result goes into validation §12 beside the other attempts on that
   noise shape.
5. **No tuning.** B, the cells, the method and the rules are as stated. Anything decided after a result is an
   amendment below, with its reason.

## What this does not claim

- Records with gaps or irregular dates: the method does not apply.
- Non-Gaussian noise, censored values, flow adjustment beyond the nuisance design.
- That passing would separate a trend from long-period steepening. It would only mean a test that keeps its level
  there.

## References

- Theiler, J., Eubank, S., Longtin, A., Galdrikian, B. and Farmer, J. D. (1992). Testing for nonlinearity in time
  series: the method of surrogate data. *Physica D* 58, 77–94. doi:10.1016/0167-2789(92)90102-S.
- Theiler, J. and Prichard, D. (1996). Constrained-realization Monte-Carlo method for hypothesis testing.
  *Physica D* 94, 221–235. doi:10.1016/0167-2789(96)00050-4.
- Schreiber, T. and Schmitz, A. (1996). Improved surrogate data for nonlinearity tests. *Physical Review Letters*
  77, 635–638. doi:10.1103/PhysRevLett.77.635.
- Schmitz, A. and Schreiber, T. (1999). Testing for nonlinearity in unevenly sampled time series. *Physical Review
  E* 59, 4044–4047. doi:10.1103/PhysRevE.59.4044.
- Lancaster, G., Iatsenko, D., Pidde, A., Ticcinelli, V. and Stefanovska, A. (2018). Surrogate data for hypothesis
  testing of physical systems. *Physics Reports* 748, 1–60. doi:10.1016/j.physrep.2018.06.001.

## Result (31 December 2026): both variants fail; not added

`surrogate_test_output.txt`, rows in `surrogate_test_rows.csv`. False positives at 5%, 400 records per cell:

| cell | surrogate A | surrogate B | fgta_wq |
| :--- | :---: | :---: | :---: |
| power law β 0.5 | 6.5% | 18.8% (fails) | 6.0% |
| power law β 1.0 | 16.5% (fails) | 35.8% (fails) | 3.8% |
| power law β 1.5 | 31.5% (fails) | 50.2% (fails) | 5.5% |
| power law β 1.5, 10 yr | 31.0% (fails) | 48.8% (fails) | 8.0% |
| flat to 2.5 yr, then f^−1.4 | 15.2% (fails) | 37.5% (fails) | 19.8% (fails) |
| flat to 2.5 yr, then f^−1.8 | 33.8% (fails) | 50.2% (fails) | 23.5% (fails) |
| flat to 5 yr, then f^−1.8 | 30.8% (fails) | 47.8% (fails) | 30.0% (fails) |
| flat to 10 yr, then f^−1.8 | 14.8% (fails) | 34.5% (fails) | 20.8% (fails) |

- **Variant A fails in 7 of 8 cells.** It is right only at β 0.5. On the steepening noise it is no better than
  `fgta_wq` (15–34% against 20–30%), and on plain power-law noise with β ≥ 1, where `fgta_wq` is right, it gives
  16–32%.
- **Why: the wrap-round effect named in advance.** An explanatory check added after the result (`python
  surrogate_test.py circular`, not part of any decision): on noise that really is circular, variant A is exact
  (5.5% at β 1.0, 5.6% at β 1.5, 1,000 records each), so the code does what the theory says. A real record is a
  window of a longer process. When it is persistent its two ends sit at different levels, and that difference looks,
  to the Fourier transform, like a sawtooth: a ramp across the record with a jump at the wrap. A ramp is exactly what
  the trend statistic measures. The surrogates scatter that structure into random phases, so they rarely contain a
  ramp as strong as the record's own, and the test reads ordinary persistence as trend.
- **Variant B is too liberal everywhere,** as predicted in amendment 1: 19–50%, and 13.3% even on white noise
  (explanatory check). Removing the fitted line removes exactly the variance along the trend, so its surrogates have
  too little of it.
- **Power** is not informative when the level fails. In pow-pl-b1.0, A's size-adjusted power was 0.627 against
  `fgta_wq`'s 0.563, with an interval of −54 to +18 points, because its size adjustment rests on a 16.5% null. In
  pow-bent-2.5-1.8 no method's size-adjusted power can be computed: more than 5% of null records reach the smallest
  p-value that B = 199 allows.
- **Implementation note.** θ₈₀ uses the spectrum's covariance scaled to unit expected variance. The generator scales
  each record by its own standard deviation, which makes its covariances at lags of 1–10 years 4–10% lower than that
  model (checked on 1,500 records). This changes only the trend size in the power cells.
- **Decision 4 applied:** not added; reported in validation §12 beside the other attempts on that noise shape. R1
  was not run.

## Amendments

1. **A second variant: surrogates of the detrended residuals (31 December 2026, before any code was written or
   run; at the user's request).** The section on choices above gave the reason not to test it: removing the fitted
   trend also removes some genuine low-frequency noise power, so the null should be too narrow. It is now tested
   anyway, because it is the version people naturally reach for ("copies with the same spectrum and seasonality but
   no trend") and a reviewer would ask about it. **Stated in advance: it is expected to be liberal,** most at strong
   persistence and in the bent cells, where the noise has the most trend-like power for the fitted line to take.
   - *Variant B, step 2:* r is y minus its OLS fit on [X0, x1] (the trend removed). Steps 1, 3, 4 and 5 are
     unchanged; the observed statistic is the same as variant A's.
   - *Variant A* is the method above, unchanged.
   - *Scoring and decisions:* both variants are run on the same records and judged by the same rules (decision 1).
     If both pass, the one with the higher size-adjusted power in pow-pl-b1.0 goes forward to R1; if neither
     passes, neither is added. Nothing else changes.
