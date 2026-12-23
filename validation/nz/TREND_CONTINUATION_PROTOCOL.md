# Do trends found in one decade continue into the next?

Protocol written on 23 December 2026, before any code for this test was written and before any trend in the
records below was computed. The only look at the data was a count of records that meet the completeness rule.

## Question

A trend test answers a question about the decade it was given: did the level drift up or down in that decade? In
persistent records much of an apparent drift is slow wander that later reverses, so a trend that is "very likely"
in one decade need not continue into the next. Trend reports are often read as if it would: a site listed as
"very likely degrading" is taken to be getting worse.

This test measures, on real records:

1. how often a trend rated confident by the Kendall test with LWP-TRENDS rules (as used for LAWA's reporting)
   keeps its direction in the following decade, against the confidence it was given;
2. whether trends rated confident by `fgta_wq` keep their direction more often.

Neither method claims that its confidence is about the next decade. The test measures how often confident
statements about one decade carry over into the next, which is how such statements are often used. Persistence
predicts that many apparent trends will not continue. A method that accounts for persistence should rate fewer of
them as confident.

## Records

**Primary set: New Zealand.** LAWA monitoring records (the download used in validation §20) for the nine LAWA
trend indicators: total nitrogen, total oxidised nitrogen, nitrate nitrogen, dissolved inorganic nitrogen, total
phosphorus, dissolved reactive phosphorus, E. coli, clarity and turbidity.

- Two windows of ten water years (July to June): window 1 from 1 July 2005 to 30 June 2015, window 2 from 1 July
  2015 to 30 June 2025. Window 2 is LAWA's own 10-year trend window. The download starts in 2005, so New Zealand
  gives one pair of windows.
- One value per calendar month, the sample nearest the middle of the month (as in validation §20). Values ≤ 0
  are dropped.
- A record is used if it has at least 96 of the 120 months (80%) in each window and no value reported as "<" or
  ">" in either window.
- The count before any trend was computed: 992 records at about 200 sites in 11 council areas.

**Secondary set: United States.** The 35 USGS rivers of validation §13–§18 (development and held-out sites), all
eight constituents, the same monthly reduction, three windows of ten water years (October to September):
1995–2005, 2005–2015 and 2015–2025. A record-pair is used if both windows meet the same completeness rule with no
non-detects. The count: 28 pairs for 1995–2005 → 2005–2015 and 53 for 2005–2015 → 2015–2025 (81 in all). These
records have daily discharge.

## Methods

Each method is run on each window separately, on the monthly values.

- **K: Kendall test with LWP-TRENDS rules.** The seasonal Kendall test when the Kruskal–Wallis test across months
  gives p < 0.05, otherwise the plain Kendall test; ties and continuity corrected. This is the implementation of
  `kendall_placebo.py`, which reproduces MannKS exactly (validation §20). Direction: the sign of S. Confidence:
  C = 1 − p/2, as in LAWA. Slope: the seasonal Sen slope or the Sen slope, by the same rule.
- **F: `fgta_wq`, as measured.** `site_report` with no discharge, log10 values, B = 499, and the step scan,
  flow normalisation and memory parts switched off. Direction: the sign of the trend estimate. Confidence: the
  report's C. Slope: the GLS trend estimate.
- **USGS only:** `site_report` with daily discharge, giving also the flow-adjusted and the flow- and
  storage-adjusted models (the latter the package's default primary model).

Confidence categories, LAWA's: very likely C > 0.90, likely 0.67 < C ≤ 0.90, indeterminate C ≤ 0.67. A record
with S = 0 in window 1 is indeterminate for K.

## Outcome

**A trend continues** if the slope in window 2 has the same sign as the window-1 direction. The window-2 slope is
measured in the same way for both methods, so neither is scored by its own estimator:

- primary: the window-2 Sen slope (seasonal Sen slope when the LWP rule calls the window seasonal), which is what
  the next LAWA report would show;
- sensitivity: the window-2 `fgta_wq` trend estimate.

Records whose window-2 Sen slope is exactly zero (possible with tied values) are left out of the continuation
rates; their number is reported.

## Measures

- **M1:** the continuation rate by window-1 confidence category, for each method, and overall.
- **M2 (the gap):** among trends rated very likely, the mean window-1 C minus the continuation rate. This is how
  far off a reader would be who took C as the chance that the direction holds.
- **M3:** the Brier score of window-1 C as a probability of continuation, over all records with a direction.
- **M4 (matched selection):** the continuation rate among the k records each method rates most confident, with k
  the number that F rates very likely. This separates "selects fewer trends" from "ranks trends better".
- **M5 (carry-over, method-free):** the slope of a straight line through the window-2 Sen slopes against the
  window-1 Sen slopes, across records, by indicator. A value of 1 means trends continue unchanged; 0 means no
  carry-over; a negative value means they tend to reverse.

**Intervals.** 95% intervals by resampling whole council areas (11 clusters, 2,000 resamples), paired between
methods: the same resample is used for both. This is the stricter choice, because records in one region share
weather. Intervals that resample sites are also reported. With 11 clusters the council intervals are rough.

## Criteria (New Zealand set)

- **H1 (Kendall confidence overstates continuation):** the gap M2 for K is above zero, with a council interval
  that excludes zero.
- **H2 (fgta_wq's confident trends continue more often):** among very likely trends, F's continuation rate minus
  K's is above zero, with a council interval that excludes zero.
- **H3 (fgta_wq's confidence is the better guide):** F's Brier score M3 is below K's, with a council interval of
  the difference that excludes zero.

M4 has no criterion. If H2 holds and M4 shows little difference, the gain comes from rating fewer trends as
confident, not from ranking them better. That is what a calibrated test should do, and the write-up will say so.

**Expectation, stated before any run:**
- H1 holds: among K's very likely trends, perhaps 55–75% continue, against a mean stated confidence near 0.97.
- H2 holds, by a modest margin, because F rates far fewer wander-driven trends as very likely (about 20% under no
  trend, against 36% for K; validation §20).
- H3 holds.
- M4 shows a small difference: both methods rank records by a standardised trend.
- M5 is well below 1 for most indicators.

## Secondary analyses (reported, no criteria)

- The USGS set, with intervals resampling rivers: K, F as measured, and F with flow and with flow and storage.
  The two USGS window pairs cover periods other than New Zealand's, so agreement between the sets is the only
  check that the result is not specific to 2005–2025.
- New Zealand with at least 108 of 120 months (90%) in each window.
- The window-2 `fgta_wq` estimate as the outcome.
- By indicator.
- A transition table: window-1 category against window-2 category, for each method.

## Limits, stated in advance

- **One pair of decades in New Zealand.** A shift that affected the whole country between the two decades (a run
  of wet or dry years, a change in national policy) affects every record at once. The council intervals do not
  cover that. The USGS set is the only check.
- **Trends can reverse for real reasons:** a new treatment plant, a change in land use. Continuation is not ground
  truth. Both methods face the same reality, so the comparison between them is fair, but neither continuation
  rate is a measure of correctness.
- **C is not a forecast.** The test measures how a common reading of C performs, not a claim either method makes.
- **Records without non-detects only**, as in the other New Zealand placebo tests.
- **No flow adjustment in New Zealand.** The download has no paired discharge for most sites.

## A possible stage 2 (not part of this protocol)

If both methods' C turns out to be a poor guide to continuation, a model-based probability that a trend continues
could be built: simulate window 2 from `fgta_wq`'s fitted persistence model, given window 1, and count how often
its slope keeps the sign. That would be a new method and would need its own protocol and a test on records not
used here.
