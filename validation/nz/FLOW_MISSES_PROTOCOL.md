# Why do flow-adjusted trends change more between decades than the model allows? Protocol

Written and committed on 1 January 2027, before any code for this study and before any trend was computed on the new records.
Later changes are listed at the end, with dates and reasons.

## The question

[DECADE_MISSES_RESULTS.md](DECADE_MISSES_RESULTS.md) fitted the 1/f model to one decade and asked how often the next
decade's trend fell outside its 95% range. As measured, US nutrients, carbon and sediment did what a right model would.
**Adjusted for flow, they did not:** 14.6% were outside, where 9.1% were expected, an excess of +5.5 points [+1.5, +11.0]. Removing
the effect of flow should make a trend steadier, not less so. A reviewer will ask why, and many users adjust for flow.

Trend change means b₂ − b₁, the trend of the second decade less that of the first, in log₁₀ units a year. z is that
change divided by the standard deviation the model predicts from the first decade. A miss is |z| beyond the 95% normal
quantile.

## The possible reasons

| | Reason | What it would mean |
| :--- | :--- | :--- |
| F0 | **Chance.** The US excess was noticed after the results, as the largest of several | nothing to explain |
| F1 | **Real changes,** easier to see once flow is removed | good: the adjustment works as intended |
| F2 | **The flow model is too simple** | a fault in the package's default flow adjustment |
| F3 | **The amount of noise changed** between the decades | the range is too narrow because it uses the first decade's noise only |

One reason is already excluded. The flow terms are fitted to each decade separately, and include a drift, so a
concentration–flow relation that differs between the decades, or changes steadily within one, does not by itself cause misses.

## Theory

Write the change as measured as Δ + f + e, and the flow-adjusted one as Δ + m + e. Here Δ is the real change, f the part due to
flow, m what is left of f after the adjustment, and e the remaining noise.

- **F0** predicts no excess in new records.
- **F1.** The same Δ is in both. The as-measured change has more noise (f), so the same Δ produces fewer misses there.
  How many fewer can be calculated. **One size of real change must explain both miss rates.** If a Δ large enough for the
  flow-adjusted misses would also have produced clearly more as-measured misses than were seen, F1 is refuted.
- **F2.** The misses come from m. A fuller flow model makes m smaller, and the excess should fall. Under F1 it should stay,
  apart from a small loss of precision from the extra terms.
- **F3.** The decades' scatter was found to differ typically by 21%, where the model produces 10%. A noisier second decade
  spreads the changes. If the range uses each decade's own scatter, the excess should fall. Under F1 and F2 it should mostly stay.

**A fuller model is not automatically a better one.** Every version is therefore compared with its own benchmark, simulated
with that version.

## What was known before this protocol

- The results above, and the same comparison for US major ions (+0.9 points [−1.1, +2.6]) and for New Zealand (+2.9
  [−3.3, +7.2]). Nitrate had the largest share: 19% against 8%.
- None of the three tests below has been run on any record. The old records have shown their excess, so they
  **cannot decide** whether there is one.
- For planning, samples were counted in the new sources: dates and non-detect flags only. No concentration was analysed.

## Data

All records: one value a month (the sample nearest the middle of the month), at least 60 months in each decade, no
non-detects in either, and daily flow from at least three years before the first sample to the last.

| | US, new decade | England, new country |
| :--- | :--- | :--- |
| Samples | US Geological Survey (Water Quality Portal) | Environment Agency Water Quality Archive (Open Government Licence) |
| Flow | the daily gauge with the same site number | National River Flow Archive |
| Decades | water years 2003–2012 and 2013–2022 | 2000–2009 and 2010–2019 |
| Variables | nitrate (with nitrite), orthophosphate, total N, total P, organic carbon, suspended sediment and solids | oxidised nitrogen (0116), orthophosphate (0180) |
| Site rule | development and holdout sites left out | river sampling point (type F6) within 1 km of the gauge, its name containing the river's; the point with most samples |
| Groups for the intervals | states | hydrometric areas |
| **Expected number** | **about 170 pairs at 90 sites** | **about 180 pairs** (from 55 random gauges of 768) |

- **The second decades are new to every study in this repository.** About a third of the US pairs are at sites whose first
  decade here served as a second decade in the last study. They are also reported apart.
- England ends in 2019 because sampling stopped for part of 2020.
- Two parameter codes for one variable at a site: the one with more months is used. England's method and rounding
  changes are not corrected.

### Enough records?

From the width of the earlier interval, and if the true excess is as large as it looked (+5.5 points):

| Pairs | Chance of confirming it | Chance of calling it not repeated if there is none |
| :---: | :---: | :---: |
| 350 | 67% | 59% |
| 500 | 82% | 74% |
| 700 | 92% | 87% |

The true excess is probably smaller than the one that caught our attention, and a 2-point excess would mostly remain
undecided. **The target is 500 pairs.** If the count falls short, sources are added in this order until it is reached, before any
trend is computed:

1. England within 2 km of the gauge instead of 1 km.
2. Canada's national long-term monitoring with Water Survey of Canada flow: 2000–2009 and 2010–2019, the US variables.
3. Records with up to 5% non-detects in each decade, entered at half their limit, with the lowest values of each simulated
   record treated in the same way.

If 500 cannot be reached, the study runs with what there is and states its power.

## Stage 0. Can the tests tell the reasons apart?

Before any real second decade is scored, 200 whole studies are simulated for each reason, on the real sample dates and flows:

| Simulated truth | How |
| :--- | :--- |
| nothing | 1/f noise around the default flow model |
| F1 | a real change Δ at every record, normal, with the spread that gives an excess of +5.5 points |
| F2 | the fuller flow model below, with the coefficients it takes in the record's first decade |
| F3 | the second decade's noise multiplied by a factor of random size, with the spread seen in the last study |

**A test is used only if it passes in at least 80% of the studies where its reason is true, and in at most 10% where
another is.** For T1 the two rates are: refuting F1 in at least 80% of the studies where F2 or F3 causes the excess, and in at
most 10% where F1 is true. A test that fails this is dropped and named as unable to decide.

If F2 as simulated produces no excess at all, a model that is too simple in this way cannot be the cause. That is reported
as a result.

## Stage 1. Is the excess there in new records?

The excess is the real share outside less the **benchmark**: the share for 200 simulated pairs of decades per record with the
default flow model, 1/f noise and no change of trend. The "corrected" spread of β, which decided in the last study, decides
here too.
All new records are pooled, each pair counting once. The 95% interval resamples states and hydrometric areas.

| Verdict | Rule |
| :--- | :--- |
| **Not repeated** | the upper end is at most +5 points |
| **Confirmed** | the lower end is above 0 |
| Confirmed, but small | both |
| Undecided | neither |

The US and England are also reported separately, and do not decide. The as-measured excess of the same records is reported beside it.

## Stage 2. Which reason?

Run whatever stage 1 says. It **decides only if stage 1 confirms an excess**; otherwise it is descriptive.

| Test | Reason | Rule |
| :--- | :--- | :--- |
| **T1. One size fits both.** Find the spread of Δ that reproduces the flow-adjusted miss share. Predict the as-measured share from it | F1 | F1 is **refuted** if the interval of (observed − predicted) is entirely below 0. Otherwise it **fits**, which is weaker than support |
| **T2. Fuller flow model:** cubic in log flow, a slope that changes with the season, and the 90- and 1,095-day storage terms (the design the package uses for flow normalisation) | F2 | the excess falls by at least half, and the interval of the fall is above 0 |
| **T3. Each decade's own noise level:** the second decade's variance scaled by the ratio of the residual scatters | F3 | the same |

T2 uses one fuller model, chosen now. Adding only the curve and season terms, or only the storage terms, is reported and
decides nothing.

Two more things are described without a rule: whether misses are more common where the sampled flows differed most between the
decades, and the excess for each variable.

## What follows from each outcome

| Outcome | Consequence |
| :--- | :--- |
| Not repeated | the lead is closed and said to be so; the estimate over all records, old and new, is given |
| Confirmed, T2 passes | the default flow adjustment is at fault. A change needs its own protocol, with false alarms and power on other records |
| Confirmed, T3 passes | the constant noise level is at fault. The same |
| Confirmed, T2 and T3 fail, F1 fits | real changes are the best remaining explanation. Nothing changes in the package |
| Confirmed, and F1 is refuted too | unexplained; users are warned |
| T2 and T3 both pass | both are reported; neither is preferred on this evidence |
| Undecided | said plainly, with the power |

**Nothing in the package changes because of this study alone.**

## Expectations, written now

- The excess shrinks in new records, probably to between +1 and +4 points. "Undecided" is the most likely single verdict.
- T1 has little power and may be dropped in stage 0.
- T2 fails: monthly samples leave little for the fuller model to add over ten years.
- T3 reduces the excess somewhat.

## What this cannot show

- **Whether there are too many false alarms.** That is measured separately: this flow model found a trend that was not there in 5.1%
  of tests on real rivers [3.6, 6.8], where 5% is right (validation §13). This study is about predicting the next decade.
- **Errors in the flow record,** such as a changed rating at a gauge. They would look like F1 or F2.
- **What caused a real change.** F1 covers land use, treatment works, climate effects beyond flow, and a changed laboratory method.

## Carrying it out

- Code goes in `validation/nz/flow_misses.py` and `flow_misses_score.py`, reusing `decade_misses.py`. Levels and limits are
  named constants. Raw data are not committed.
- Order: download and count; stage 0; commit its outcome; fit and simulate; commit the rows; score.
- Seeds are derived from the record's name and the words "flow misses".
- Results go in `FLOW_MISSES_RESULTS.md` and a short section of `docs/validation.md`, whatever they are.

## Amendments

**1 January 2027, before any trend or noise was computed on the new records:**

1. **Count.** 427 pairs with England within 1 km of the gauge. The first extension (2 km) gives **505 pairs**, above the target, so the
   others are not used: 200 in the US (102 sites, 31 states, 90 pairs at sites of the last study) and 305 in England (222 sites, 37
   hydrometric areas; 211 oxidised nitrogen, 94 orthophosphate). The count in the plan was too high for non-detects, because it
   included quality-control samples.
2. **Data rules not stated above.** US quality-control samples are left out. English samples are river water reported in mg/l. Daily
   flow must cover at least 95% of the days. A sampling point near two gauges belongs to the nearer one.
3. **The bootstrap** resamples states and hydrometric areas within each country, so that both keep their number of regions.
4. **T1** assumes one normal spread of Δ, in log₁₀ units a year, for all records. It is refitted in every bootstrap draw.
5. **Stage 0 simplifications.** Each simulated study is compared with the benchmark of the real records instead of a new one. Sites are
   simulated independently, although real neighbours change together, so the rates found are somewhat optimistic.
6. **Stage 0, F2:** the coefficients come from ten years of data and are noisy, which makes the relation look more complicated than
   it is. This gives F2 the best chance. **F3:** the factor has a log₁₀ standard deviation of 0.088, from the two mean scatter ratios
   of the last study (0.082 in real records, 0.043 from the model alone).
7. The analysis and scoring scripts were committed before the download had finished. They had been tried on made-up concentrations only.

**1 January 2027, after stage 0 and before any real second decade was scored:**

8. **Stage 0 outcome** ([output](flow_misses/stage0_output.txt)). Stage 1 works: it confirms an excess of 5.5 points in 93% of the simulated
   studies and says "not repeated" in 95% of those with none. **T1, T2 and T3 all fail the rule and are dropped.** They are still
   computed, and decide nothing.
9. **Two of the reasons are excluded at the size simulated.** A flow model that is too simple in the way tested (F2) gives an excess of
   −0.8 points, and a changed noise level of the size seen in real records (F3) gives +0.3. Neither can produce +5.5. T2 and T3
   therefore had nothing to detect.
10. T1 fails because it refutes F1 in 32% of the studies where F1 is true.

**1 January 2027, after the results.** Descriptive, and entering no decision (`flow_misses_posthoc.py`):

11. The excess of every flow model in simulated studies with and without real changes.
12. The direction of the misses, the trends of both decades, and the excess left without the median shift of each country and variable.
13. **Correction.** The protocol says the second decades are new to every study in this repository. That was too strong. No study had
    compared them with the first decade, but 25 of the 102 US sites appear in other studies, which may have used some of the same samples.
