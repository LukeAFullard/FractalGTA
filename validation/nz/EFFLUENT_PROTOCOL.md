# Protocol: do measured changes at sewage works explain the change in river phosphate trends?

*Written on 1 January 2027, before any code for the study and before any river trend was compared with any sewage works. Anything
decided later is listed under "Amendments" at the end.*

## The question

Flow-adjusted trends change between decades more often than the model allows
([flow-misses results](FLOW_MISSES_RESULTS.md): 16.0% against 9.4% expected). Real changes in the rivers were the best explanation,
but the evidence for that came from checks chosen after the results.

This study tests it where the cause was measured separately. Sewage works are a main source of phosphate in many English rivers, and
the Environment Agency samples the effluent of the works as well as the rivers. So the effluent can say **which rivers should have
changed, in which direction and by how much**, without looking at the rivers.

- **If the changes are real,** rivers with larger predicted changes show larger observed ones, in the same direction.
- **If something nationwide is responsible** (a laboratory method, the climate), rivers change whatever their own works did.

## What is known

- Civan et al. (2018) found a significant step decrease in phosphorus at 136 of 230 British river sites, most often in 1997, and
  thought improvements at sewage works the likely cause.
- The Environment Agency's national summary of phosphorus and ecology says its analyses "did not directly assess the effect of
  phosphorus reduction interventions" at sewage works on river phosphate.
- On one river, the Wensum, phosphorus in the water fell below two works after removal began in autumn 1999 (Demars and Harper 2002).
- Riverbed sediment there buffers phosphorus below sewage works (Roberts and Cooper 2018). **The observed change can therefore be
  smaller or later than the predicted one**, and a slope below 1 would not be surprising.

## What was looked at before writing this

Only the predictor side, and the number and noise of the river records:

1. **Dates in the permit register were the first plan, and were dropped.** The register holds a phosphorus limit for 227 of the 1,279
   works upstream of the river records. But a limit starts when it becomes a legal duty, which can be years after the upgrade: for the two
   Wensum works the register says December 2002 and January 2005, and removal began in autumn 1999. Effluent also more than halved
   in 9 of 33 well-sampled effluent series from works with no limit starting in the period.
2. **Measured effluent is used instead.** About 550 to 600 works had orthophosphate sampled at least twice a year from 2000 to 2008.
   After that, mostly larger works were sampled, for total phosphorus (about 110 in 2009, 170 in 2019).
3. **Predicted changes** were computed for a first version of the rules below. Among 92 records with works upstream the median predicted
   change of trend is +0.021 log₁₀ units a year, from −0.062 to +0.135.
4. **Noise.** The standard deviations of the change between decades came from the last study. Its observed changes were not opened.

From the last study it is already known that phosphate fell faster in the first decade than in the second in the 94 scored records
taken together. That is why the average change decides nothing here. Only the **differences between rivers** count.

## Data

| | Source | Use |
|---|---|---|
| River phosphate and flow | the English orthophosphate records of the last study's sources, 2000–2009 and 2010–2019, gauge within 2 km | observed change |
| Effluent | the same water quality archive, sampling points of type SA, final effluent, orthophosphate (0180) and total phosphorus (0348) | predicted change |
| Size of the works | dry weather flow in the register of consented discharges | predicted change |
| River network | OS Open Rivers, with flow directions | which works are upstream |

The raw register is under a conditional licence and is not put in this repository. Derived numbers for each river record are.

**Two sets of river records:**

- **Fresh: 74 records never scored.** They were set aside in the last study because up to 5% of the months in a decade are
  non-detects. No trend has been computed on them. About 55 are expected to pass the rules below. **These decide.**
- **Scored before: 94 records.** They are reported next to the fresh ones and do not decide, because their overall direction is known.

## The predicted change

For each river record, from the network, the register and the effluent only:

1. **Works upstream.** The river point and every works are attached to the nearest river link, works only within 500 m. All works on
   links upstream count.
2. **Effluent over time.** The median of each year with at least two samples, orthophosphate where there is any. Otherwise total
   phosphorus times the typical share of orthophosphate, from samples with both (0.86 in the first count). Between years it is
   interpolated in logarithms. Before the first and after the last year it stays constant.
3. **River concentration.** A background of 0.03 mg/l plus, for every works, its dry weather flow times its effluent concentration,
   divided by the median river flow over both decades. The river flow is fixed so that no change in flow enters the prediction.
4. **Predicted trends.** The slope of log₁₀ concentration in each decade at the river's own sample dates. **x is the second minus the
   first.**

**Which records count:** at least 80% of the upstream dry weather flow comes from works with three or more years of effluent data.
Records with no works upstream count with x = 0. A works with no effluent data after 2009 counts as sampled only if the register shows no
phosphorus limit taking effect from 2010 to 2019, since a limit means that the effluent probably changed.

**Check of the network:** the total length of river upstream is compared with the catchment area of the gauge. Records whose ratio differs
from the median by more than a factor of 3 are left out.

## The test

**Observed change d:** the second decade's trend minus the first's, with the package's current flow model, exactly as in the last study.
Non-detects are entered at half their limit.

**Regression:** d on x, with one intercept for each Environment Agency region. The intercepts take out anything a region shares,
including its laboratory and its weather. Each record is weighted by its predicted noise variance plus a variance for other real
changes, estimated from the residuals.

**Uncertainty:** 95% intervals from 2,000 bootstrap draws of whole hydrometric areas, because neighbouring rivers can share works.

**Decision, on the fresh records:**

| Slope b | Verdict |
|---|---|
| lower end above 0, and both controls pass | **Supported:** river trends changed between decades where, and in the direction that, the effluent did |
| lower end above 0, but a control fails | **Not decided:** something else could produce the relation |
| upper end below 0.5 | **Not supported:** less than half of the predicted change is there |
| anything else | **Not decided** |

b = 1 would mean that rivers changed exactly as predicted. Noise in the effluent data and buffering by the riverbed both pull b below 1.
It is reported without a correction.

**Controls:**

- **Wrong works.** Each river also gets the predicted change of another river, the nearest one in its region that shares no works with it.
  With both in the regression, the lower end for its own works must stay above 0.
- **Nitrate.** The same regression with the change in oxidised nitrogen at the same sites. Phosphorus removal should not change nitrate,
  so the nitrate slope must be lower than the phosphate slope, with the 95% interval of the difference above 0. If fewer than 30 fresh
  records have both, all records are used and this is said.

## Stage 0. Is the test good enough?

Before any real change is scored, 1,000 studies are simulated for each case, on the real dates, flows, regions and predicted changes, with
1/f noise of the kind fitted in the last study and effluent series resampled with their own scatter:

| Simulated truth | Must give |
|---|---|
| b = 0, no change | "supported" in at most 10% |
| b = 0, with a change shared by each region | "supported" in at most 10% |
| b = 0.5 | lower end above 0 in at least 80% |
| b = 1 | lower end above 0 in at least 80% |

- **If a b = 0 case fails,** the test is dropped and the study stops.
- **If only the b = 0.5 case fails,** the study runs, and its "not decided" says that half the effect would often be missed.
- **If the b = 1 case fails,** the fresh records alone are too few. All records then decide, if they pass the same four rows, and the
  verdict says that they are not all fresh.

A rough calculation gives the fresh records a standard error of 0.11 to 0.14 for b. That ignores links between neighbouring rivers, so the
real one is probably larger.

## Also reported, not deciding

1. **Do the extra misses go away?** The share of misses against the benchmark in English phosphate records, as observed and after
   subtracting x itself (not b times x). The records are few, so this will be imprecise.
2. The first decade alone: its observed trend against its predicted trend. The effluent is best sampled there.
3. The same regression on trends without flow adjustment, on the scored records, and on all records.
4. Sensitivity: background of 0.01 and 0.1 mg/l, orthophosphate share of 0.7 and 1, at least 50% of the works' flow sampled, records with
   works only.

All thresholds above are arguments with these defaults in the scripts, and quantiles are computed.

## What the result can and cannot mean

- **Supported** would show that decade changes of this kind happen for a real, measured reason in English phosphate. It would not show that
  they explain the misses in nitrate or in the US, and the results will say so.
- **Not supported** would weaken the explanation where it should be strongest. The guidance that a flow-adjusted trend is not a forecast
  stays, because it rests on the misses and not on their cause.
- **The package does not change** in either case. No model or default is being tested.

## Limits known in advance

- Dry weather flow is the permitted size of a works, not the flow it really had, and only the latest register values are used.
- Works closed before sampling, private works and storm overflows are missing.
- River and effluent samples may go to the same laboratory. The regional intercepts and the wrong-works control are there for that.
- England only, phosphate only.

## Files

`effluent_data.py` (downloads, network, predicted changes), `effluent_misses.py` (simulation and scoring), `effluent/` (derived rows and
outputs), `EFFLUENT_RESULTS.md`. Rows are committed before they are scored.

## References

- Civan, A., Worrall, F., Jarvie, H. P., Howden, N. J. K. and Burt, T. P. (2018). Forty-year trends in the flux and concentration of
  phosphorus in British rivers. *Journal of Hydrology*, 558, 314–327. https://doi.org/10.1016/j.jhydrol.2018.01.046
- Demars, B. O. L. and Harper, D. M. (2002). *Assessment of the impact of nutrient removal on eutrophic rivers.* R&D Technical Report
  P2-127/TR, Environment Agency, Bristol.
  https://www.gov.uk/government/publications/assessment-of-the-impact-of-nutrient-removal-on-eutrophic-rivers
- Environment Agency (2026). Exploring phosphorus concentrations and ecological improvements in English rivers: summary.
  https://www.gov.uk/government/publications/exploring-phosphorus-concentrations-and-ecological-improvements-in-english-rivers
- Roberts, E. J. and Cooper, R. J. (2018). Riverbed sediments buffer phosphorus concentrations downstream of sewage treatment works across
  the River Wensum catchment, UK. *Journal of Soils and Sediments*, 18, 2107–2116. https://doi.org/10.1007/s11368-018-1939-x

## Amendments

**1 January 2027, before any observed change of a river trend was computed for this study:**

1. **Correction: the Midlands.** The archive calls the Midlands `MD`, the permit register `MI`, and the first count missed this. With it
   corrected, 1,348 of the 1,375 works upstream of a phosphate record are in the register (not about 70%), 1,189 with a dry weather
   flow and 364 (not 227) with a phosphorus limit. The reason for not using permit dates is unchanged.
2. **Attaching river points.** The nearest river link was sometimes a side channel: a point on the Trent, draining 7,486 km², had 8.6 km of
   river upstream. Among the links within 500 m, the one whose length of river upstream fits the gauge's catchment area best is now
   taken. This uses the map only. The network check is unchanged and still leaves out 20 of the 168 records.
3. **Count.** 98 records pass all rules, 46 of them fresh (55 were expected), in 20 hydrometric areas. 21 of the 98 have no works upstream.
4. **Size of the works.** A works with effluent data but no dry weather flow in the register has an unknown size, and its records are left
   out. Works with neither are left out of the sums: a permit without numbers is normally for a very small works.
5. **"Taking effect from 2010 to 2019"** means any permit version with a phosphorus limit that starts in those years, also if it replaces an
   earlier limit. Effluent non-detects are entered at half their limit.
6. **Stage 0, all four rows,** also contain independent real changes for other reasons (SD 0.0096 log₁₀ units a year, the spread found in the
   last study). The shared change has an SD of 0.02 for each Environment Agency region and 0.01 for each hydrometric area, separately for
   phosphate and nitrate. The noise is simulated with the corrected shapes of the last study's method, fitted to the first decades.
   The effluent data are treated as the truth and their samples drawn again, each year around its median.
7. **Non-detects in simulated river records:** as many of the lowest values of each decade as the real record has non-detects are replaced
   by half of the next lowest value.
8. **The variance of other real changes** is estimated once from the sample (method of Paule and Mandel) and kept in the bootstrap draws.
9. **Nitrate:** 40 fresh records have both variables, above the minimum of 30, so the fresh records are used.
10. **Stage 0 passed, and the fresh records decide.** "Supported" came out in 1.0% of 1,000 studies without an effect, with and without
    shared changes. The lower end was above 0 in 98% at b = 1, but in only 60% at b = 0.5, below the 80% asked for. So a "not decided"
    has to say that half of the effect would often be missed. With all 98 records the same numbers are 1.5%, 1.2%, 100% and 98%. The
    average slope found is 0.92 at b = 1 and 0.46 at b = 0.5, because of the noise in the effluent data.
11. **Records for the sensitivity checks.** The observed changes are computed for all 168 phosphate records, because the check with 50% of the
    works' flow sampled uses more of them.

**1 January 2027, after the result:**

12. **Checks added after the decision** (`effluent_posthoc.py`): leaving out one river or one area at a time, shuffled predictions, ranks, and the
    means by predicted change. They are marked as such in the results and decide nothing.
