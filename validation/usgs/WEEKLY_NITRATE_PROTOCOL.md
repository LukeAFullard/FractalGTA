# Weekly grab records with seasonal gaps: nitrate follow-up — protocol

Written on 28 December 2026, after `WEEKLY_GRAB_PROTOCOL.md` had been run and before any code for this follow-up.

## Why

- **Where the first protocol stopped.** `WEEKLY_GRAB_PROTOCOL.md` found that testing calendar-month means of weekly
  samples (version M) met every criterion on 30 fresh specific-conductance records. It could not recommend M, because
  it also required a nitrate set, and none of the 21 fresh nitrate sensor sites met its presence rule: at least 80% of
  Tuesdays usable.
- **Why that rule fails for nitrate.** Most nitrate sensors in the Midwest are removed for the winter. A rule
  written for year-round records rejects them for a gap that is planned and that the method handles by design:
  M drops months without enough samples, and its noise model is averaged only over the days it uses.
- **What is the same as the first protocol:** the question, the versions and the tests. This follow-up changes the
  presence rule, adds a simulation with winter gaps, and splits the decision into two parts (below).

**Already seen, disclosed.**
- The first protocol's selection logs (`weekly_grab_selection_N_firstpass.csv`, `weekly_grab_selection_N.csv`) show
  each candidate's share of usable Tuesdays and its longest run of months without one. They use only whether
  approved values exist on a day; no value was looked at.
- The rule below is set from the method's own requirement (a usable month for M), not from those shares. The number
  of sites it keeps has not been computed.
- The results of set S (specific conductance) are known. They are not used here, except that set S's β result stands
  as reported.

## Question

On weekly grab records from nitrate sensors with seasonal gaps:
1. Are D (the default `signal_test` on the samples) and M (`monthly_signal_test`, `min_days = 3`) calibrated?
2. Is M's trend interval as narrow as D's?
3. Where a reference can be computed, is M's β closer to it?

Fortnightly sampling is not tested: M did not narrow fortnightly intervals in the first protocol.

## Records

- **Candidates:** as in the first protocol's set N:
  - USGS daily means of nitrate (99133) and discharge (00060);
  - stream sites with at least 5 complete water years of both in the catalogue;
  - windows of the latest complete water years, at most 8, ending by 30 September 2025;
  - every site used in this repository's sensor work excluded.

  The catalogue lists 21 such sites.
- **Usable day:** approved ("A") values of both series above 0.
- **Usable month:** at least 3 usable Tuesdays. This is the month M keeps.
- **Kept if:**
  - at least 50% of the window's months are usable;
  - every water year of the window has at least 4 usable months.

  Reason: M needs months, and a trend needs every year to contribute. Four months a year allows a sensor removed for
  up to eight months. No other rule applies, so winter gaps of any length within those limits are allowed.
- **Every candidate is walked, in site order.** Only presence is looked at.
- **If fewer than 12 sites are kept,** the follow-up gives no verdict and the recommendation stays withheld.

## Tests

As in the first protocol, weekly sampling only:
- **Designs:** as measured, and flow-adjusted.
- **Placebos:** 24 per record (b = 0.5, 1.0, 1.5; 8 draws each; seeds as before).
- **Own trend:** D, M and G (monthly grabs).
- **β:** D's and M's β against the reference, both weekly replicates (Tuesdays and Thursdays).
- **The reference** is computed as before: the longest piece with gaps of up to 30 days interpolated, and a
  Whittle fit at periods of 60 days and longer. Only pieces of 3 years or more give one. With winter removal few
  records will have one; B1 below is judged only if at least 8 do.

**Simulation S2,** seasonal gaps, with fresh seeds:
- the nine noises of `long_record.py`, 5 and 8 years, weekly sampling;
- December–March removed every year, on top of the generator's outages;
- 400 trend-free records per noise and length, seeds `zlib.crc32(f"weeklynitratesim|{noise}|{years}|{i}")`;
- D and M, as-measured design.

## Criteria, fixed now

- **P1:** as in the first protocol, for D and M and both designs: rate at most 7.5%, and the lower end of its 95%
  interval (2,000 resamples of sites) at most 5%.
- **S2:** for M, at most 30 false positives of 400 for every noise except the one with a 120-day break (reported
  only). D is reported without a criterion.
- **W1:** the median ratio of M's to D's interval width for the record's own trend (flow-adjusted). No material loss if
  the upper end of its 95% interval is at most 1.10.
- **B1:** the ratio of M's to D's RMSE against the reference, if at least 8 sites have one: "M closer", "D closer"
  or "not resolved", as in the first protocol.

## What follows, fixed now

The first protocol tied two uses of M to one decision. They are split here, because records with winter gaps rarely
allow a reference for β, while their trend test can still be checked fully. This split is decided after set S's
results were known; it is disclosed as such.

- **Trend test.** M is recommended for weekly grab records of 5 years or more if:
  - it passes P1 here, both designs;
  - it passes S2;
  - W1 shows no material loss here.

  Set S has already met the same criteria. The user guide and README then recommend `monthly_signal_test(...,
  min_days=3)` for weekly records, and `site_report` notes in its output, for records with a median of 3 or more
  samples per month, that this test is available and recommended. The default of `site_report` is not changed.
- **β.** β from monthly means is recommended for describing weekly records if B1 here says "M closer". If B1 cannot be
  judged, β from monthly means is described as tested on specific conductance only.
- **If D fails P1 here,** the README and user guide say so for weekly nitrate records with seasonal gaps.
- **If M fails P1 or S2:** M is not recommended for weekly records, and the reason is stated.

## Limits, stated now

- **At most 21 sites,** mostly in Iowa, Illinois, South Dakota and Missouri.
- **Daily means stand in for grabs.**
- **The reference β may be missing for most records.**
- **Winter-gap records sample only part of the year.** The trend then describes the sampled seasons.

## Results (28 December 2026, recorded as read; `weekly_nitrate_scores.txt`)

- **Records:** 9 of the 21 candidates were kept (65 water years; Iowa 5, Illinois 3, Indiana 1). That is fewer than
  12, so **the follow-up gives no verdict, and the recommendation of M stays withheld.** The rest is reported as
  description.
- **P1** (216 placebo tests per cell):
  - D: 4.2% as measured, 6.5% flow-adjusted;
  - M: 5.6% and 5.1%.
- **S2:** M passes all 16 cells, with at most 30 false positives of 400 (the limit, once). D gave at most 31.
- **W1:** M's interval is a median 1.28 times D's (95% interval 0.61–1.54). Against monthly grabs, D's weekly interval
  is 0.58 of the monthly-grab width and M's 0.74. On these records M loses power, the opposite of set S.
- **B1:** only 1 record has a reference piece of 3 years, so it is not judged.
- **What follows:** no verdict. Had there been 12 sites with these results, M would have failed W1. So M is not a
  general improvement for weekly records' trend tests: it narrowed intervals on specific conductance and widened them
  on nitrate with winter gaps.
