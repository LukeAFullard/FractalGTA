# Weekly and fortnightly grab records: long-period β and trend tests on monthly means — protocol

Written on 28 December 2026, before any code for this test and before any of its records were downloaded. The site
counts below come from the NWIS catalogue (series begin and end dates) only; no data value was looked at.

## Why

- **β from weekly samples reads high.** In study 1 (`validation/competitors/COMPETITORS_PROTOCOL.md`), on 18 USGS
  nitrate sensor records subsampled weekly or about every two weeks, `fgta_wq`'s β was about 0.4 above a reference
  fitted to the daily record at periods of 60 days and longer. All four other estimators were closer.
- **The likely cause:** samples a week or two apart see the storm-and-recession part of the spectrum, which in sensor
  records is much steeper (f⁻² to f⁻³) at periods shorter than 7–30 days. One power law fitted to all of it is pulled
  up.
- **A fix with a reason:** calendar-month means of the samples, with the averaging modelled exactly
  (`monthly_signal_test`). Averaging damps the short periods, and modelling the averaging exactly keeps the test
  valid. The same idea passed its protocol for daily sensor records (`validation/simulation/LONG_RECORD_PROTOCOL.md`,
  validation §19), where months need at least 15 daily values. It has never been tested on weekly grabs.
- **The default trend test on weekly grab records has never been placebo-tested either.** A β that reads high should
  make it cautious (too-wide null distribution), not liberal. That is a prediction, not a result.

**Already seen, disclosed.** An exploratory check (`validation/competitors/haar_weekly_explore.txt`, post hoc) ran
REML on monthly means on the 18 study 1 sites. It gave RMSE 0.24 weekly and 0.28 for irregular gaps, against 0.49 and
0.47 for REML on the samples. In simulation it was close to REML on the samples. Those 18 sites, and every other site
used in this repository, are excluded here. The exploratory numbers shaped the question, not the criteria below,
which follow earlier protocols (§19 and `LONG_RECORD_PROTOCOL.md`).

## Questions

1. **Calibration of the default on weekly and fortnightly grabs:** does `signal_test` on the samples (version D)
   give the stated false-positive rate on real records?
2. **Calibration of the monthly-means test** (version M) on the same records, and in simulation.
3. **β:** is M's β closer to the long-period reference than D's?
4. **Power:** is M's trend interval as narrow as D's? How much do weekly samples gain over monthly grabs?

## Versions

| | What | Settings |
| :--- | :--- | :--- |
| D | `signal_test` on the samples (the current default) | B = 199 |
| M | `monthly_signal_test` on the samples: calendar-month means, the noise averaged over the same days | `min_days` 3 for weekly, 2 for fortnightly; B = 199 |
| G | `signal_test` on one sample per month (the 15th, else the nearest usable day within 7 days; earlier on a tie) | width comparison only |

- **Why `min_days` 3 and 2:**
  - A month on a weekly schedule has 4 or 5 samples, so 3 keeps a month that misses one or two, while averaging at
    least 3.
  - A fortnightly month has 2 or 3, so 2 is the most that keeps every month on schedule.
  - These are fixed now, from the schedules alone, and not tuned.
- **β** is read from each version's fit with the tested column (`fit_h1.beta`).

## Records

Two sets, each from USGS daily means (statistic 00003) from NWIS daily values, with daily mean discharge (00060) at the
same site:

- **N, nitrate** (99133): every candidate is used. The catalogue lists 23 fresh stream sites with 5 or more complete
  water years of both series, in 8 states.
- **S, specific conductance** (00095): candidates sorted by site number, put in random order by
  `numpy.random.default_rng(20261229).permutation`, and walked until 30 sites are kept, at most 6 per state.

**Candidates.** Stream sites (site type starting "ST") whose catalogue entries for both series cover at least 5
complete water years together.

**Excluded:** every site used anywhere in this repository's sensor work:
- `validation/competitors/arena_c_sites.csv`;
- the kept sites of `validation/usgs/sensor_longrecord_sites.csv` and `validation/usgs/sensor_twoslope_sites.csv`;
- the sites of `validation/usgs/load_bands_rows.csv`.

**Window:** the latest complete water years covered by both series in the catalogue, at most 8 and at least 5. The
window is fixed from the catalogue before any value is downloaded; it is not moved afterwards.

**Kept if**, counting a day as usable only if it has approved ("A") values of both series above 0:
- at least 80% of the window's Tuesdays are usable;
- no run of more than 12 consecutive months without a usable Tuesday.

Only presence is looked at during selection.

**If a set has fewer than 12 kept sites,** it is reported without a verdict.

## Sampling

From the daily means of the window:

- **Weekly:** every Tuesday with a usable value. A missed Tuesday is a missed sample: no other day replaces it.
- **Fortnightly:** every other Tuesday, phase 0 (the window's first Tuesday) for the tests, both phases for β.
- **Monthly (G):** as in the table above.
- **For β only, a second weekly replicate:** Thursdays.

**A limit, stated now:** daily means are smoother than instantaneous grabs. Real grabs carry within-day variation on
top, which adds a nugget. The test sees slightly less white noise than real grab records would.

## Reference β

As in study 1:
- the daily values' residuals from ordinary least squares on the flow-adjusted design below;
- gaps of up to 30 days interpolated, longer gaps cut, the longest piece kept;
- a Whittle fit of c·f^−β at periods of 60 days and longer.

The reference is itself an estimate, and is noisier for short windows. Pieces shorter than 3 years give no reference;
those sites are left out of question 3.

## Tests

**Designs:**
- **as measured:** intercept + 2 annual harmonics;
- **flow-adjusted:** as measured, plus log Q, (log Q)² and log Q × time (Q is the day's mean discharge).

M averages these over each kept month's sample days, as it does y.

**Placebos (questions 1 and 2):**
- 24 per record: synthetic daily 1/f^b series, b = 0.5, 1.0, 1.5, 8 draws each, with seeds
  `zlib.crc32(f"weeklygrab|{site}|{b}|{k}")`, scaled to unit variance.
- Each placebo is the tested column: taken on the sample days for D and G, and averaged with y for M.
- Every placebo is tested under D and M, for weekly and fortnightly sampling, and both designs: 192 tests per record.

**The record's own trend:** a linear time column, under D, M and G, both schemes, both designs. Its interval width is
used for question 4.

**Simulation (question 2), with fresh seeds:**
- the nine noises of `long_record.py` (`long_record.gen`): single slopes, two slopes with breaks of 7–120 days, and a
  smooth bend;
- 5- and 8-year records, sampled weekly and fortnightly as above (the phase drawn from the seed);
- 400 trend-free records per noise, length and scheme, with seeds `zlib.crc32(f"weeklygrabsim|{noise}|{years}|{i}")`;
- tested under D and M, as-measured design.

## Criteria, fixed now

**P1, real calibration,** for each set, scheme, version and design:
- the false-positive rate at α = 0.05 is at most 7.5%;
- the lower end of its 95% interval (2,000 resamples of whole sites) is at most 5%.

A rate clearly below 5% does not fail. The test is then reported as cautious.

**S1, simulation calibration of M,** for each noise except the one with a 120-day break (whose break monthly means
cannot remove; reported only), each length and each scheme: at most 30 false positives of 400 (7.5%). D's simulation
rates are reported without a criterion.

**B1, β** (question 3), per set and scheme:
- the ratio of M's RMSE to D's, against the reference, with a 95% interval from 2,000 resamples of whole sites;
- "M closer" if the interval is wholly below 1, "D closer" if wholly above, otherwise "not resolved".

**W1, power** (question 4): the median over records of the ratio of M's to D's interval width for the record's own
trend (flow-adjusted design), with a 95% interval from resampling sites. "No material loss" if its upper end is at
most 1.10.

## What follows, fixed now

- **If D fails P1 for weekly or fortnightly grabs** in either set: the README and the user guide say so.
- **M is recommended for weekly and fortnightly grab records** (for that scheme) if all of these hold:
  - it passes P1 in both sets and both designs;
  - it passes S1;
  - B1 says "M closer" in both sets;
  - W1 shows no material loss.

  The user guide and README then recommend it for such records, and `site_report` notes in its output, for records
  with a median of 3 or more samples per month, that β from monthly means describes the long periods. The default
  test is not changed by this protocol.
- **If M passes calibration but not B1 or W1:** reported, with no recommendation.
- **If M fails P1 or S1:** reported as failing, and not recommended.
- **Each scheme is judged on its own.**

## Reported without a criterion

- G's interval width against D's and M's: what weekly and fortnightly samples gain over monthly grabs.
- The share of months M keeps.
- β from Haar (E5 of study 1) on the same samples, against the reference.
- Per-site rates.

## Limits, stated now

- **Two constituents** at US sites, 5–8 years long, most in the Midwest. Longer records and other countries are not
  covered.
- **Daily means stand in for grabs** (see Sampling).
- **The reference β is an estimate.**
- **Fixed weekdays.** Real programmes sample irregularly, and skip holidays and floods. Missed samples here come only
  from sensor outages.

## Clarification (28 December 2026, while writing the code, before any data were downloaded)

- **W1 is judged in each set,** like B1 (the stricter reading of "W1 shows no material loss"); the pooled ratio is
  reported as well.
- **Logs:** y is log10 of the daily mean (nitrate or specific conductance); Q in the design is natural-log discharge;
  time is in years from the window's midpoint.
- **The placebo** is drawn over all days of the window and scaled to unit variance there, then taken on, or averaged
  over, the sample days. The same draw serves every version, scheme and design of a record.

## Amendment (28 December 2026, after the first selection pass, before any data value was analysed)

- **The flaw:** the window rule took "the latest complete water years covered by both series in the catalogue".
  For active sites that is water year 2026, which ended on 30 September 2026 and whose values are mostly still
  provisional. The keep rule counts only approved values. So the window's last year looked largely missing, and none
  of the 23 nitrate candidates was kept (Tuesday shares 0–69%).
- **The fix:** windows end by 30 September 2025, as in every earlier sensor protocol here (`WY_CAP`). This removes an
  inconsistency between two rules of the protocol; it is not a new choice.
- **What had been seen:** the first pass's presence shares and gap runs (kept in
  `weekly_grab_selection_N_firstpass.csv`), which use only whether approved values exist on each day. No value of
  any series had been looked at. The specific-conductance pass was stopped before any download.
- Selection is repeated for both sets under the fixed rule.

## Results (28 December 2026, recorded as read; `weekly_grab_scores.txt`)

- **Records.** Nitrate: none of the 21 fresh candidates met the presence rule (Tuesday shares 6–75%, mostly winter
  gaps), so set N has no verdict. Specific conductance: 30 sites in 18 states, 217 water years; reference β for 29.
- **P1, set S:** all eight cells pass.
  - D (the default): 2.6–3.8% weekly, 3.1–4.6% fortnightly. Cautious, as predicted.
  - M: 4.6–5.0% weekly, 4.7–5.8% fortnightly.
- **S1:** M passes all 32 cells (at most 28 false positives of 400). D, without a criterion, gave at most 32 of 400.
- **B1, set S:** M is closer to the reference.
  - Weekly: RMSE 0.32 (bias +0.22) against 0.68 (+0.59); ratio 0.48 (0.41–0.57).
  - Fortnightly: 0.37 (+0.27) against 0.54 (+0.49); ratio 0.68 (0.60–0.77).
- **W1, set S:**
  - Weekly: M's interval is a median 0.80 of D's (0.69–1.07), so no material loss.
  - Fortnightly: 1.05 (0.99–1.19), so a loss.
- **Against monthly grabs:**
  - D's weekly interval is a median 0.97 of the monthly-grab interval, and M's 0.81.
  - Fortnightly: 0.87 and 0.91.
- **Reported:**
  - Haar's RMSE against the reference was 0.23–0.29 weekly, 0.30–0.33 fortnightly and 0.43 monthly.
  - Monthly grabs (G) gave 0.42 (bias +0.33).
  - M kept a median 98% (weekly) and 95% (fortnightly) of months.
- **What follows, by the rules above:**
  - D does not fail P1, so the README needs no warning for weekly or fortnightly grabs.
  - M meets every criterion for weekly records in set S. It is **not recommended**, because the protocol required
    both sets and set N could not be tested.
  - For fortnightly records M fails W1 and is not recommended.
