# Long-period β from calendar-month means: interval check — protocol

Written before any code for this check existed and before any of its results were seen. It follows stage 1 of
`LONG_RECORD_PROTOCOL.md`, whose accuracy grid showed the point estimate of β from monthly means (L2) to be a median
0.04–0.09 above the true long-period slope. That grid did not look at the interval reported with β.

## Why

`monthly_signal_test` reports β, the long-period slope, with its 95% profile-likelihood interval
(`FitResult.beta_ci95`). If β is to be reported as a finding about a catchment, that interval must cover the true
long-period slope at about its stated rate. For grab samples this was checked (94–100%); for monthly means of a daily
record it has not been.

Monthly means of a two-slope process are not exactly a single power law: a little of the short-period part enters
them. Some of the 0.06 bias may be that, not estimation error. The check therefore also reports the *pseudo-true*
β: the single power law closest to the true covariance of each record's monthly means.

## Records

As in stage 1 of `LONG_RECORD_PROTOCOL.md` (`long_record.gen`): daily records with outages and an annual cycle, the
nine named noises, lengths 5, 8, 10, 15 and 25 years, no trend. 400 records per noise and length.

- Seeds: `zlib.crc32(f"longbeta|{N}|{Y}|{i}".encode())`. No earlier script used them.
- Monthly values as L2: calendar months with data on at least 15 days, their means, the averaging modelled exactly.
- Design as `monthly_signal_test` is used for a trend: intercept, 2 annual harmonics and the trend column. β and
  its interval are read from the fit with the trend column (`fit(True)`), as `SignalTest.fit_h1` reports them.

## What is computed per record

- β (posterior median), the 95% profile interval and the 90% posterior interval.
- The pseudo-true β:
  - the true covariance of the record's monthly means, from the true daily spectrum, white share and the record's
    normalisation;
  - for every β and nugget on the engine's grid, the expected REML log-likelihood under that covariance, with the
    scale profiled out, on the contrasts of the nuisance design;
  - the pseudo-true β maximises it over the grid, refined by quadratic interpolation of its profile over β.

## Criterion B1

For each named noise except `ts_long`, and each length: the 95% profile interval covers the true long-period slope
in **at least 90%** of the 400 records.

- With 400 records a correct interval (95%) fails a row with probability below 10⁻⁴. One with true coverage 88%
  passes with probability about 0.1.
- Over-coverage (a conservative interval) does not fail; its width is reported.

**Minimum length:** the shortest tested length at which B1 passes for all eight noises and at every longer length.

## Reported without a criterion

For every row (all nine noises): coverage of the true slope by the 95% profile and 90% posterior intervals; coverage
of the pseudo-true β by the 95% interval; median and RMSE of β minus the true slope; median pseudo-true minus true
slope; median width of the 95% interval.

## What follows

- **B1 passes from a length L:** β and its 95% interval from monthly means are documented as estimates of the
  long-period slope for daily records of at least L years.
- **B1 fails at every length, or passes only beyond 25 years:** β from monthly means is documented with its measured
  bias and RMSE only; its interval is not claimed to cover the long-period slope.
- Either way the method is not changed and rerun on these records.
