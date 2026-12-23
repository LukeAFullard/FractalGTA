# Real placebos for records with non-detects: protocol

Written on 23 December 2026, before any of the tests below were computed or coded. The only look at these records
was a count of their censored values.

## Why

The real-placebo test of [KENDALL_PLACEBO_PROTOCOL.md](KENDALL_PLACEBO_PROTOCOL.md) (validation §20) left out every
record with a non-detect. That is 41% of the LAWA trend comparison (1,892 of 4,597 records), and those are the
records where both methods change most:

- the Kendall test switches to its censored form (LWP-TRENDS' `GetKendal`, after NADA's `cenken`);
- `fgta_wq` imputes the non-detects by kriging and mirrors the censoring in its bootstrap (`censored_signal_test`).

The censored test of `fgta_wq` has been checked by simulation with the model's own noise (§5), and on 97 New Zealand
records with a power-law placebo (§20). This test uses the same real, unrelated placebos as the uncensored test, so
it needs no noise model.

## Records

- **Records:** the rows of the LAWA trend comparison (validation/nz/lawa_trend_comparison.py; 10- and 20-year
  monthly trends) with at least 24 monthly values and at least one value reported as "<" or ">". The monthly values
  are those of that comparison. Count before any test: 1,892 records at 432 sites.
  - Censored share: 1,141 records with at most 5%; 436 with 5–15%; 240 with 15–40%; 75 with more than 40%.
  - Kind: 1,707 records with "<" only; 129 with ">" only; 56 with both.
- **Primary set:** the 1,817 records (430 sites) with at most 40% of values censored. This is the cut used by the
  earlier New Zealand placebo test (§20). The 75 records above 40% are reported apart.
- **Placebos:** exactly as in the uncensored test. The bank is monthly mean log10 discharge at the 32 USGS gauges
  with at least 25 days in every month of 1990–2024. There are 4 draws per record. Each draw takes a gauge and a
  start month, seeded by site, indicator, period and draw, with the seed string of the uncensored test. These
  records were skipped there, so their seeds were never used.

## Tests, on each record and placebo

1. **Censored Kendall, LWP rules.**
   - Seasonality: MannKS's `check_seasonality` on the record (Kruskal–Wallis, p < 0.05), as in the LAWA comparison.
   - S and Var(S): MannKS's censored Kendall score (`_mk_score_and_var_censored`, its defaults), with the placebo
     in the place of time. If the record is seasonal, they are summed over calendar months.
   - p: two-sided, from the normal approximation with continuity correction.
   - Check of the implementation: with time in the place of the placebo, it must reproduce MannKS's
     `trend_test` / `seasonal_trend_test` p-values on these records to within 1e-8.
2. **`fgta_wq`, no trend term:** `censored_signal_test` of log10 y on the placebo.
   - X0 = intercept + 2 annual harmonics; B = 199.
   - A "<" value enters at its limit, flagged censored. Limits at the other dates come from `default_limits`, as in
     `site_report`.
   - A ">" value enters at its reported value. `fgta_wq` has no right-censoring, and `site_report` does the same.
     Records with ">" values are reported as a subgroup.
3. **`fgta_wq`, trend term:** the same with a linear trend in X0.

## Reported

- **False positives at α = 0.05** for each test, on the primary set. Also:
  - for 10 and 20 years;
  - by censored share (at most 5%, 5–15%, 15–40%, above 40%);
  - by kind ("<" only, any ">");
  - by indicator;
  - by placebo smoothness: the lag-12 autocorrelation of the placebo's monthly anomalies, cut at −0.09 and +0.06.
    These are the tercile cut-offs of the uncensored test.
- **95% intervals** by resampling sites (all rows of a site together).
- **The share of LAWA confidence categories** under the placebo: expected 20% "very likely", 46% "likely" and 34%
  "indeterminate".

## Criteria (primary set)

- **H1:** the censored Kendall test's false-positive rate is above 7.5%, with its 95% interval above 5%.
- **H2:** each `fgta_wq` design is within 2.5–7.5%, with a 95% interval that includes 5%.
- **H3:** in each censored-share band up to 40%, each `fgta_wq` design has a false-positive rate of at most 7.5%.
  These bands are smaller, so the criterion is on the estimate. Intervals are reported.

All are reported whatever the outcome. If H2 or H3 fails, the failure goes into the validation document and the
README, with the censoring at which it fails. No change to the method follows from this test.

## Expectation, stated before the run

- Kendall: over-reporting a little below the 17.2% of the uncensored records. Censoring adds ties, and ties carry
  no information about order.
- `fgta_wq`: within the criterion. Possibly conservative (3–5%), as on the 97 records of §20.
- In the 15–40% band: either method may move away from its uncensored rate. A rate of `fgta_wq` above 7.5% there
  would show that the censoring-aware bootstrap is not enough on real records.

## Limits, stated in advance

- **Real placebos give a lower bound for trend tests,** as in the uncensored test: time is smoother than any
  placebo.
- **Right-censored values are taken at face value by `fgta_wq`.** The ">" subgroup shows whether this matters.
- **Limits at uncensored dates are inferred** (`default_limits`). LAWA files carry the limit only on the censored
  values.
- **No block-bootstrap Kendall test.** MannKS's block bootstrap was rebuilt for a placebo only for uncensored data.
