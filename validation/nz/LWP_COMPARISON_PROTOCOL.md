# LAWA's published trends against fgta_wq — design

Written before any comparison was run. Read beforehand: LAWA's river trend results file (published 27 October 2026,
data to the hydrological year ending June 2025; CC BY 4.0) for its columns and category counts, and the date ranges
of the LAWA monitoring data already used in this repository (validation/nz/lawa_data.py). No trend was computed.

## Question

LAWA reports each site's trend as very likely / likely improving, indeterminate, or likely / very likely degrading,
from the Mann–Kendall or seasonal Kendall test of LWP-TRENDS. That test assumes independent samples. In persistent
records (validation §2, §20) it reports trends far too often. How do LAWA's published calls change when the same
monthly values are tested with persistence modelled?

There is no ground truth here, so there are no pass/fail criteria. The calibration of each method is shown elsewhere
(validation §2, §13, §20). This is a description of how much the two disagree on real New Zealand records.

## Records

- **Rows:** LAWA trend results with a score (not "Not assessed"), trend period 10 or 20 years, data frequency
  "Monthly", at North Island sites in the LAWA monitoring data held here.
- **Indicators:** total nitrogen, total oxidised nitrogen, nitrate nitrogen, dissolved inorganic nitrogen, total
  phosphorus, dissolved reactive phosphorus, E. coli, clarity (black disc) and turbidity (NTU). Ammoniacal nitrogen
  is left out: LAWA trends it pH-adjusted, and the data here are not.
- **Window:** hydrological years ending June 2025: 1 July 2015 – 30 June 2025 (10 years), 1 July 2005 – 30 June 2025
  (20 years).
- **Monthly values:** one per calendar month, the sample nearest the middle of the month (as LWP-TRENDS
  `UseMidObs`). "<" values are left-censored at their limit. ">" values (counts above a range) are taken at their
  limit as observed values.

## Three results per row, on the same monthly values

1. **LAWA:** the published category.
2. **Reproduction (MannKS 0.8.0):** Kruskal–Wallis seasonality test at p < 0.05. If seasonal, `seasonal_trend_test`,
   else `trend_test`, with continuous confidence. This checks that the data and windows line up with LAWA's.
3. **fgta_wq:** `signal_test` (or `censored_signal_test` with censoring) on log10 values. Design: intercept and two
   annual harmonics; tested column: a linear trend. B = 199. The confidence in direction C is `p_direction`.

For both 2 and 3, the confidence that the trend is improving is C if the improving direction is the estimated one,
else 1 − C. Improving means decreasing, except for clarity, where it means increasing. Categories use LAWA's
thresholds: very likely > 0.90, likely > 0.67, otherwise indeterminate.

## Reported

- Agreement of the reproduction with LAWA's category (exact, and within one category). If it is low, the comparison
  with fgta_wq is reported against the reproduction as well as against LAWA.
- Cross-tables of LAWA's category against fgta_wq's, for 10 and 20 years.
- The share of rows in each category under each method, overall, by period and by indicator.
- Of LAWA's "very likely" calls, the share that fgta_wq also calls very likely, likely, or indeterminate.
- How often the two methods disagree on direction among the calls both make with confidence above 0.67.
- fgta_wq's fitted persistence β by indicator, for context.
