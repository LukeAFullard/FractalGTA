# Trend tests on continuous sensor records: protocol

Written before any trend test was run on these records. The records are the high-frequency sensor records of
McDowell et al. (2025) already used for the load test (docs/validation.md §19). There they served only as load
truth; their trends, persistence and residuals have not been looked at.

## Records

The 18 records of §19 with at least 3 years of data: 6 nitrate-N records and 12 total-P records. Total P is computed
from turbidity by the paper's site-wide relation, so on a log scale it is turbidity up to a constant factor.

**Daily series.** One value per complete day (both concentration and discharge present for at least 90% of the
day's readings, as in §19): log10 of the day's mean concentration, with the day's mean discharge. Days with a mean
concentration of 0 or less are dropped.

## Questions

**1. Are the trend tests calibrated on daily sensor series?** (placebo test, scored)

- Placebos: the 12 placebos per record of `validation/usgs/placebo_calibration.py`. These are independent synthetic
  daily 1/f^b series (b = 0.5, 1.0, 1.5; 4 draws each), taken on the record's complete days.
- Test: `signal_test`, B = 199, default settings.
- Two designs:
  - as measured: intercept and 2 harmonics;
  - flow-adjusted: as measured plus log Q, (log Q)² and log Q × time, from the same day's mean discharge.
  - The storage terms are left out, because the discharge records start with the sensors and give no years of
    history for them.
- Criterion P1, for each design: the false-positive rate at α = 0.05 is at most 7.5%, and its 95% interval (2,000
  resamples of whole records) includes 5%.
- With 18 records the interval will be wide; that is reported as it comes out.

**2. What does daily data buy for a trend?** (descriptive)

- For each record, compare the daily series with the 4 monthly midday-grab replicates of §19 (days 5, 12, 19 and 26
  of the month), all with the flow-adjusted design:
  - the β estimate;
  - the width of the trend's 95% interval.
- Reported:
  - the median ratio of the interval widths (daily over monthly);
  - the ratio that independent errors would give, √(monthly n / daily n);
  - the median β difference.

**3. Why are the load bands too narrow?** (descriptive diagnostics; nothing in the method is changed because of
them)

On the daily series, with residuals from an ordinary least-squares fit of the flow-adjusted design plus a trend:

- (a) The share of the record's true load carried by the 10% of complete days with the highest flow. The share of
  the monthly grabs (all 4 replicates) that fall on those days; 10% would be unbiased.
- (b) The residual standard deviation on those high-flow days divided by that on the other days. 1 would mean
  constant variance, which the model assumes.
- (c) The correlation of daily residuals at lags of 1, 3, 7 and 14 days, against the correlation that the model
  fitted to the monthly grabs implies at those lags. That model is the REML optimum for replicate day 12, flow-adjusted
  design: σ²(K_β(ℓ)/sc + η·1[ℓ = 0]).

## What follows from the result

- A failed criterion in question 1 is reported as failed in this folder's results, in docs/validation.md and in the
  README. It is not fixed by changing the method and rerunning on these records.
- The diagnostics of question 3 can at most point to a mechanism. Any change to the load bands would need its own
  theoretical reason and a test on other data.

## Follow-up (exploratory): two-slope spectra

Added after the results above were seen. The question came from them: daily series read β higher than monthly
grabs, and reach the grid limit of 2 in three nitrate records. Perhaps the spectrum of continuous data is bilinear
on a log-log plot: steep at short periods (storm recessions) and less steep at long periods.

Because these records have already been seen, this follow-up is exploratory. It can show whether the idea holds
here. It cannot validate a change to the method; that would need a separate test on records not yet looked at.

Script `sensor_spectra.py`, on the same daily series. The model is the flow-adjusted design with the trend as the
tested column, fitted by REML with no prior, the noise variance profiled out, and the nugget on the package's grid.

- **Single power law:** β from −0.2 to 3.0 in steps of 0.05. This extends the package's limit of 2, so that a
  two-slope fit cannot win just by escaping that limit.
- **Two slopes** (`bpl`):
  - long-period exponent 0, 0.25, …, 2.0;
  - short-period exponent 0.5, 1.0, …, 3.0;
  - break at 3, 7, 14, 30, 60, 120 or 365 days.

Reported per record:

- **A.** Twice the gain in maximum log-likelihood of the two-slope fit over the single power law. The two-slope fit
  is called better when the gain exceeds 2 ln(m) (BIC for its 2 extra parameters, m the number of contrasts).
  Also reported: the best exponents and break.
- **B.** The best long-period exponent against the median β of the 4 monthly-grab replicates (from
  sensor_trends.py): the median difference, and the rank correlation.
- **C.** The plug-in standard error of the trend:
  - daily series under the best single power law;
  - daily series under the best two-slope shape;
  - monthly grabs under a single power law (median over the 4 replicates).

  Reported: the median ratios, daily over monthly.
