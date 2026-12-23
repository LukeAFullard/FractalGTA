# Real placebos: Kendall tests and fgta_wq on New Zealand records — protocol

Written on 22 December 2026, before any of the tests below were computed.

## Why

The comparison with LAWA's published trends (validation §20) found fgta_wq far less confident than the Mann–Kendall
tests of LWP-TRENDS. Which to trust rests on calibration. The evidence that Kendall tests over-report trends in
persistent records came from simulation with 1/f noise: fgta_wq's own noise model. The real-river placebo tests of
fgta_wq used placebo signals generated as power-law series, again the model's own family. A reviewer can call both
circular.

This test uses no generated series at all. Every New Zealand record is tested against a real, unrelated series: the
monthly discharge of a US river. The two are independent (different hemispheres, no shared catchment), so any test
that is correct should call them related at its stated rate, 5% at α = 0.05.

A Kendall test against a placebo series has the same null distribution as the Mann–Kendall test against time, when
the observations are independent: Kendall's statistic depends only on the ranks. Persistence in the record breaks
that, by an amount that grows with the smoothness of the regressor. Time is the smoothest possible regressor, so the
over-reporting against a real placebo is expected to be smaller than against time. This test therefore gives a lower
bound on the over-reporting of the Mann–Kendall trend test. The bound is reported by placebo smoothness to show the
direction.

## Records

- **New Zealand records:** the rows of the LAWA trend comparison (validation/nz/lawa_trend_comparison.py; 10- and
  20-year monthly trends, 4,597 rows) with no censored values in their monthly series. The monthly values are
  exactly those of that comparison.
- **Placebos:** monthly means of log10 daily discharge at the 32 USGS gauges in the validation cache with at least 25
  days of discharge in every month of 1990–2024.
- **Pairing:** for each record and each of 4 draws, a gauge and a start month are drawn at random (seeded by site,
  indicator, period and draw), with the segment inside 1990–2024. Month k of the record's window takes the
  segment's month k. A sample takes the placebo value of its month.

## Tests, on each record and placebo

1. **Kendall, LWP rules:** Kruskal–Wallis seasonality test on y at p < 0.05, as LWP-TRENDS.
   - If seasonal, the seasonal Kendall statistic of y against the placebo: S summed over calendar months, Var(S)
     summed over months, with the ties correction for y. Otherwise the plain Kendall statistic.
   - Two-sided p from the normal approximation with continuity correction, as MannKS / LWP-TRENDS.
   - Check of the implementation: with the placebo replaced by time, it must reproduce MannKS's p-values on these
     records to within 1e-8.
2. **fgta_wq, no trend term:** `signal_test` of log10 y on the placebo, X0 = intercept + 2 annual harmonics, B = 199.
   This is the same question as the Kendall test (is y related to x?).
3. **fgta_wq, trend term:** the same with a linear trend in X0. This is the design of the earlier placebo tests.

## Reported

- **False positives at α = 0.05** for each test, overall and for 10 and 20 years. 95% intervals come from
  resampling sites (all rows of a site together).
- **The share of LAWA confidence categories** under the placebo (C = 1 − p/2 for the direction):
  - "very likely" (C > 0.90), expected 20%;
  - "likely" (0.67–0.90), expected 46%;
  - "indeterminate", expected 34%.
- **The same by placebo smoothness:** terciles of the lag-12-month autocorrelation of the placebo's monthly
  anomalies (deseasonalised by calendar month).
- **By indicator.**

## Criteria

- **H1:** the Kendall test's false-positive rate is above 7.5%, with its 95% interval above 5%. This would show, on
  real records and with no noise model, that independence-based Kendall tests over-report on these records.
- **H2:** each fgta_wq design is within 2.5–7.5%, with an interval including 5%.

Both are reported whatever the outcome. If H2 fails, the failure is reported in the validation document and the
README. No change to the method follows from this test.

## Amendment B: block-bootstrap Kendall (23 December 2026, before any block-bootstrap result)

After the run above, the block-bootstrap Mann–Kendall test is added. It is the correction for persistence that MannKS
offers (`autocorr_method="block_bootstrap"`), and the obvious question is whether it is enough. The records, placebo
segments and draws are exactly those above: each draw is regenerated from its seed and must match the gauge and
start month recorded in the first run.

**Test 4. Kendall, LWP rules, with MannKS's block bootstrap**, 1,000 resamples, two-sided p = (1 + #{|S*| ≥ |S|}) /
1,001. Seasonality from the same Kruskal–Wallis test.

- **Not seasonal:** MannKS's `block_bootstrap_mann_kendall`, with the record's values in time order and the placebo
  in the place of time. It removes the Sen slope of y on x, resamples the series in circular blocks in time order
  (block length from the autocorrelation of the residuals), and scores S against x.
- **Seasonal:** MannKS's cycle bootstrap, rebuilt because MannKS takes the time order from the resampled order and
  can't be given a placebo.
  - Remove the seasonal Sen slope of y on x.
  - Resample whole years in circular blocks, with MannKS's sampler and its block-length rule (autocorrelation of
    yearly means of the residuals).
  - Put the j-th resampled year in the j-th year of the window, each value keeping its month, and score the
    seasonal S against the placebo value of that slot.
  - Years are the July–June years of the LAWA windows, so every slot has a placebo value. MannKS uses calendar
    years.
- **Check of the implementation:** with time in the place of the placebo, calendar years and the same seed, the
  rebuilt seasonal test and the non-seasonal call must reproduce MannKS's `seasonal_trend_test` and `trend_test`
  p-values with `autocorr_method="block_bootstrap"` exactly.

**Criterion H3:** the block-bootstrap test is within 2.5–7.5% with a 95% interval including 5%. Reported whatever
the outcome, overall, for 10 and 20 years, by smoothness and by indicator, as for the other tests.

**Expectation, stated before the run:** with 10 or 20 years and blocks of 3–4 years, the resampling keeps
dependence only within blocks, so persistence on longer scales is lost and the test is expected still to
over-report, though less than the plain Kendall test.
