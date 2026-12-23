# The USGS's published national river trends, re-tested: protocol

Written on 23 December 2026, before any `fgta_wq` result on these records was looked at. Read beforehand:
- the USGS data releases (their file layouts, the published likelihoods and their category counts);
- the report;
- the run time of `fgta_wq` on 8 records, whose results were deleted unread.

## Question

Oelsner et al. (2017, USGS SIR 2017-5006) reported trends in US rivers for four periods ending in 2012. The trends are
in flow-normalised concentration, estimated with WRTDS (De Cicco et al. 2017, ScienceBase data releases
582c7406e4b04d580bd377e2 (input) and 582c7affe4b04d580bd37805 (output)). Each trend comes with a likelihood from
the WRTDS bootstrap test:
- block bootstrap, 200-day blocks, 100 replicates;
- likelihood ≈ 1 − p/2 for the estimated direction;
- significance at α = 0.1.

On real US records with placebo signals (validation §13), a WRTDS-style 200-day block bootstrap gave 11.0% false
positives at α = 0.05, and called an unrelated signal "highly likely" 18% of the time instead of 10%. How do the
published likelihoods change when the same samples are tested with persistence modelled?

There is no ground truth here, so there are no pass/fail criteria. Calibration is shown elsewhere (validation §2,
§13, §20). This describes how far the two disagree, like the LAWA comparison in §20.

## Records

- **Rows:** the accepted flow-normalised concentration trends of the output release (`bootOut.csv`,
  `rejected_model` false). That is 8,389 trends at 1,234 sites: 19 constituents and four periods (water years
  1972 or 1973, 1982 or 1983, 1992 or 1993, or 2002 or 2003, to 2011 or 2012).
- **Left out, with counts reported:**
  - records with more than 2,300 sample days in the period (136 records), beyond the range tested (§21);
  - records without NWIS daily flow at the trend gauge on every sample day.
- **Samples:** the input release's `Sample` files, water years of the trend period only.
  - One value per day: the mean of detected log values, or, if all were censored, the highest limit.
  - A censored value enters as left-censored at its upper limit. Interval-censored values (a positive lower bound)
    are treated the same way; their number is reported.
- **Daily flow:** NWIS daily mean discharge at the release's trend gauge (`Gage_number`), 1960-10-01 to
  2012-09-30. Up to 10 years before the first sample are used as lead-in.
  - The release's own daily flows start at the first sample, too late for the storage terms, and the archive could
    not be downloaded whole.
  - Alignment check: the median ratio of NWIS flow (converted to m³/s) to the release's flow on sample days. Records
    with a ratio outside 0.95–1.05 are reported apart.

## `fgta_wq`

- `site_report` on log10 concentration, with B = 199. The other parts are off (steps, flow normalisation, memory,
  washout). With non-detects the tests are censoring-aware.
- **The comparison model is flow-adjusted.** It answers WRTDS's question: has concentration changed at a given
  flow? The flow- and storage-adjusted model (the package default) and the as-measured model are also reported.
- C is `p_direction`.
- Each record is seeded from its site, constituent and period.

## Reported

- **Data alignment:** flow ratios; records left out and why.
- **Category shares** for the published likelihood and for `fgta_wq`'s C, on the package's default scale (Snelder
  et al. 2022): highly likely > 0.95, very likely > 0.90, likely > 0.67, otherwise as likely as not. Overall, by
  period and by constituent.
- **A cross-table** of the two categories.
- **Of the published "highly likely" trends,** the share `fgta_wq` calls highly likely, very likely, likely, or as
  likely as not.
- **Significant at α = 0.1** (the report's level): published against `fgta_wq`.
- **Direction disagreements** among trends both call likely or more, and among those both call very likely or more.
- **Size:** rank correlation and sign agreement between the published change (`estC`, % over the period) and
  `fgta_wq`'s flow-adjusted change over the same years.
- **`fgta_wq`'s persistence β** by constituent.

## Expectation, stated before the run

- The published likelihood rates 53% of these trends "highly likely" (counted from the release). `fgta_wq`'s
  flow-adjusted model rates 20–30% so.
- Direction disagreements among trends both rate very likely or more: under 2%.
- The drop is largest for the most persistent constituents.

## Limits, stated in advance

- **No ground truth.** Calibration comes from the placebo tests, not from this comparison.
- **Different estimands.**
  - WRTDS fits the whole sample record and reports the change in a smooth flow-normalised curve between the first and
    last years.
  - `fgta_wq` fits the trend period only and reports a linear trend.
  - Both answer "did concentration change at a given flow?", but a curved history can give them different signs.
- **Today's NWIS flows,** not the 2016 values used by the USGS. The alignment check shows how much this matters.
- **Interval-censored values** are approximated as left-censored.
