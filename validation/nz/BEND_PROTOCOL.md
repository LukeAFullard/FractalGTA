# Protocol: is a trend with a bend more useful than a straight one?

*Written on 1 January 2027, before any code for the study and before a bend was fitted to any real record. Anything decided later is listed
under "Amendments" at the end.*

## The question

The package describes change with one straight line. Real changes often start, slow down or stop:

- English river phosphate fell in the 2000s and then levelled off, where the sewage works upstream stopped improving
  ([results](EFFLUENT_RESULTS.md)).
- In the comparison with WRTDS, the straight trend found only 15% of changes that began late in the record
  ([docs/validation.md §15](../../docs/validation.md)). The text there calls the known-date ramp test "the right tool" for them. **That advice was
  never tested.**

A bilinear trend is two straight lines that meet at a date t₀:

> log concentration = level + season + (flow terms) + b₁ · (time before t₀) + b₂ · (time after t₀) + 1/f noise

| Quantity | What a user would ask |
|---|---|
| the bend, δ = b₂ − b₁ | Did the trend change? |
| **the recent slope, b₂** | **What has the river been doing since t₀?** |

**A bend describes the past. It does not forecast.** Nothing in this study tests the next decade.

## Theory

**What a straight line gets wrong.** If there is a bend in the middle of the record, a straight line reports about the average of both slopes. Its
error for the recent slope is about half the bend, however long the river is sampled.

**What a bend costs.** For 20 years of monthly samples with the noise known, bend in the middle:

| | β = 0.5 | β = 1 |
|---|:---:|:---:|
| SD of the bend, compared with the SD of a straight trend | 3.8 × | 3.2 × |
| SD of the recent slope: straight line | 0.0029 | 0.0081 |
| SD of the recent slope: bend | 0.0062 | 0.0153 |
| SD of the recent slope: a straight line through the last ten years only | 0.0076 | 0.0167 |

(log₁₀ units a year, residual SD 0.2, nugget 30%)

**So there is a break-even.** For the recent slope, the bend beats the straight line only if the real bend is larger than about 0.011 at β = 0.5 and
0.026 at β = 1. That is a change of trend by a factor of 1.3 and 1.8 a decade. Below that the straight line is closer to the truth, although it is the wrong
model. **The bend should therefore help where there is a good reason to expect one, and hurt elsewhere.** This is the prediction to test.

**Where the date comes from** decides whether the usual theory holds:

| Option | Date | Theory |
|---|---|---|
| **K** | known from outside, such as an upgrade | ordinary regression with known columns. Reinsel et al. (2002) used it with AR(1) noise for the recovery of ozone. |
| **M** | the middle of the record, fixed before looking | the same, but the true bend can be elsewhere |
| **S** | searched in the record | the date does not exist if there is no bend, so ordinary p-values are wrong (Davies 1987). The search has to be repeated in every simulated record. |

Persistent noise can look like a change of trend (Beaulieu and Killick 2018). For global temperature, Rahmstorf et al. (2017) warn that
searching for the date without allowing for the search, and trend lines that jump where they meet, give false changes. Here the two
lines meet, and the search is allowed for.

## What is already in the package

K and M need no new method: the recent slope is `signal_test` with the time before t₀ among the other columns, and the bend is `signal_test` with
`ramp_column` next to the trend. What is missing is evidence. S needs new code, modelled on `step_scan`. The step scan's own intervals
were too narrow on real records, so **we expect S to fail.**

## Stage 1. Are the answers valid?

**Simulation,** 1,000 records for each row, 20 years of monthly samples on the real sample dates of the fresh sites below:

- **Noise:** 1/f with β = 0, 0.5, 1 and 1.4. Also two kinds the method does not assume: AR(1), and the two-pool noise of docs/validation.md §1.
- **Truth:** no trend; a straight trend; a bend at t₀; a bend 3 years from t₀; a step; a smooth curve. The size of the bend is 0.03 log₁₀ units
  a year.

**Real noise:** placebo test on the 77 US records and the North Island records of §13 and §20, with the level, season, trend and flow terms of the
bend test and an unrelated red series as the tested column.

| Check | K and M | S |
|---|---|---|
| A. False bends at α = 0.05, no trend or straight trend, each β | at most 10%, and at most 2.5 points above the straight trend test on the same records | at most 10% |
| B. The same with AR(1) and two-pool noise | at most 2.5 points above the straight trend test | at most 2.5 points above the straight trend test |
| C. 95% intervals of δ and b₂ contain the truth, bend at t₀, each β | at least 90%, and at most 2.5 points below the interval of a straight trend | at least 90% |
| D. 95% interval of the date contains the truth | | at least 90% |
| E. False positives in the placebo test on real records | 2.5% to 7.5% | not possible: a red series has no date |

**Why against the straight trend:** that test is itself slightly liberal at some β (8% at β = 0.5 over 20 years, docs/validation.md §2) and 9% under
two-pool noise. The question is whether a bend makes it worse. With 1,000 records the error of such a difference is about 1 point.

**An option that fails any of its checks is dropped.** For a misplaced bend, a step and a curve, the error of b₂ is reported against the average
slope after t₀, and decides nothing: no bend can be right for those.

**A common habit is tested too:** fit a bend, keep it if p < 0.05, otherwise report the straight line. Choosing the model by its p-value should
make the interval of the recent slope too narrow. If it covers less than 90%, or 2.5 points less than the bend's own interval,
the docs will warn against it.

## Stage 2. Is it useful in real rivers?

The effluent of the sewage works gives an independent answer for English phosphate: the predicted slope of each decade, x₁ and x₂, and the
predicted bend x = x₂ − x₁, made without looking at the river ([method](EFFLUENT_PROTOCOL.md)).

**Fresh sites.** The last study needed a flow gauge near the river site. This one uses trends as measured, which need none, so many more sites can
be used. From sample counts and the map only, no concentrations:

| English river sites | Number |
|---|:---:|
| below a sewage works on the map | 7,796 |
| at least 70 orthophosphate samples in both decades | 969 |
| not used in the last study, works upstream confirmed | 780 |
| no works in common with any of its 168 sites | 452 |
| **one site for each separate set of works** | **242** |

The last row is the plan: no two of the 242 share a works, and none shares one with a site whose change is already known. Perhaps half will
pass the rules below. R2 needs at least 20 sites with a large predicted bend. If there are fewer, the 452 sites are used, with sites that share
works kept together in the bootstrap. If that is not enough either, R2 is not decided.

- **Rules for the river records:** at least 60 months in each of 2000–2009 and 2010–2019, and at most 5% non-detects in each, entered at half
  their limit. The works rules are those of the last study.
- **Side channels.** An ungauged site has no catchment area to check its place on the map. A site is left out if its river link is more than 200 m
  away, or if another link within 500 m has more than 3 times as much river upstream. Then it is unclear which river was sampled.
- **River flow at ungauged sites,** needed for the dilution, is the length of river upstream times the median flow per km at the three nearest
  gauges. Tested on 77 gauged sites of the last study: the predicted bends correlate 0.996 with those from the site's own gauge.

**Date:** t₀ = 1 January 2010, the middle of the record and the boundary used in the last two studies. That is option M.

**Three ways to state the recent slope** are compared with x₂: the straight line, the bend, and a straight line through 2010–2019 only.

| Test | Needed |
|---|---|
| **R1. Real bends are found.** The estimated bend δ on the predicted bend x, regional intercepts, as in the last study | slope's lower 95% end above 0, also with the works of the nearest unconnected river in the regression |
| **R2. The bend helps where one is expected.** At sites with abs(x) above 0.03: average of abs(straight − x₂) minus abs(bend − x₂) | lower 95% end above 0 |
| **R3. It does not help elsewhere.** The same at sites with abs(x) below 0.01 | reported; we expect the straight line to be closer |

The groups in R2 and R3 are formed from the effluent alone. 0.03 is just above the break-even at β = 1, which is near the median β of these records
(1.05, from the noise fits of the last study).

**Uncertainty:** 2,000 bootstrap draws of whole hydrometric areas, that of the nearest gauge.

**Power,** simulated with the predictions and noise of the last study's sites. If rivers respond by 0.7 of the prediction, as they did there, R2
succeeds in 96% of studies with 20 such sites and nearly always with 40. Averaged over *all* sites the bend would hardly win (11% power with
120 sites at a response of 0.6), which is why all sites together are not the test.

**Before the real records are scored,** the whole of stage 2 is simulated 1,000 times on the real dates with no bend and with a response of 0.7. R1 and R2
may each succeed in at most 10% without a bend. If not, that test is dropped.

## Decisions

| Result | What happens |
|---|---|
| K and M pass stage 1, and R1 and R2 succeed | the package gets a documented option to state the recent slope and the bend at a date **given by the user** |
| K and M pass stage 1, but R1 or R2 fails | no option. The docs say that `ramp_column` next to a trend is valid, and that we could not show it to be useful |
| K or M fails stage 1 | no option, and the advice about the ramp test in the docs is withdrawn |
| S passes all its checks | a second protocol for S on real records. It does not enter the package from this study |
| S fails | its code stays in `validation/` |

**The straight trend stays the default in every case.** It is the better choice when there is no reason to expect a bend, by the theory above.
The docs will give the break-even so that a user can see when a bend is worth its price.

All levels, dates and thresholds are arguments with the defaults above, and quantiles are computed.

## Also reported, not deciding

1. Late changes: the known-date test on the 118 US records with added late ramps, where the straight trend found 15%. These records were used
   before.
2. R1 to R3 on the 98 sites of the last study, with and without flow adjustment. Their change between decades is known, so they are not fresh.
3. R2 and R3 with the limits 0.02 and 0.04.
4. The bend against the 2010–2019 line: theory expects the bend to be slightly better, by too little to show here.
5. S on the fresh sites: is the date it finds near the year in which the effluent changed most?

## Known limits

- **R1 partly repeats the last study.** A difference between two decades followed the effluent there, so R1 should succeed. It is new in its sites
  and in its method. R2 is the new question.
- x₂ is a prediction and not the truth. Its error is the same for the three ways compared, but rivers that respond less than predicted favour the
  straight line.
- England and phosphate only. Theory and stage 1 are general.
- One bend only. Two or more bends cost still more precision.

## Files

`bend.py` (stage 1, and the three options), `bend_rivers.py` (stage 2), `bend/` (rows and outputs), `BEND_RESULTS.md`. Rows are committed before they
are scored.

## References

- Beaulieu, C. and Killick, R. (2018). Distinguishing trends and shifts from memory in climate data. *Journal of Climate*, 31, 9519–9543.
  https://doi.org/10.1175/JCLI-D-17-0863.1
- Davies, R. B. (1987). Hypothesis testing when a nuisance parameter is present only under the alternative. *Biometrika*, 74, 33–43.
  https://doi.org/10.1093/biomet/74.1.33
- Rahmstorf, S., Foster, G. and Cahill, N. (2017). Global temperature evolution: recent trends and some pitfalls. *Environmental Research Letters*,
  12, 054001. https://doi.org/10.1088/1748-9326/aa6825
- Reinsel, G. C., Weatherhead, E. C., Tiao, G. C., Miller, A. J., Nagatani, R. M., Wuebbles, D. J. and Flynn, L. E. (2002). On detection of turnaround
  and recovery in trend for ozone. *Journal of Geophysical Research: Atmospheres*, 107(D10). https://doi.org/10.1029/2001JD000500

## Amendments

**Before any result (1 January 2027), details that the protocol left open:**

1. Option K is tested with given dates of 2005, 2010 and 2015, since a known date is not always in the middle. It has to pass at all three.
   Option M is 2010 alone.
2. With a given date, every error is the same whatever the true level, season and slopes are (checked in the code). One noise record therefore
   serves "no trend", "a straight trend" and "a bend at t₀", and check C is almost the same check as A. Option S gets its own records with a bend.
3. Simulated residuals have SD 0.2 and a 30% nugget. AR(1) noise has a memory of 90 days, two-pool noise is that of docs/validation.md §1. The step
   and the curve change the level or the slope as much as the bend does. 199 bootstrap replicates; rejection means p ≤ α.
4. Option S tries 30 dates, evenly spaced, leaving at least 15% of the samples on either side. Its null and intervals follow `step_scan`.
5. In the placebo test the bend stays in the model beside the red series. Replacing it, as check E could be read, would repeat the placebo test
   of §13 exactly.
6. The side-channel rule leaves out 51 of the 452 sites, so 401 are left. 251 of them pass the river rules; 137 fail on non-detects and 13 on
   too few months.
7. **Sites.** 176 records pass the works rules, and 119 remain with one site for each separate set of works (the one with the most months is kept).
   44 have a predicted bend above 0.03 and 35 one below 0.01, so the 119 sites are used and no fallback is needed. In 31 of the 44 the predicted
   trend turned upwards, usually because a fall ended; in 13 it turned downwards.
8. **Simulated rivers.** The noise of each comes from a randomly chosen orthophosphate record of the last study, fitted to its first decade only, so
   that no fresh record is fitted before the gate. Besides "no bend" and a response of 0.7, the truths include real bends for other reasons (SD 0.0096)
   and bends shared by whole regions, as in the last study. R1 and R2 each have to stay at or below 10% in all three truths without a response.
9. Hydrometric areas that share a works would be drawn together in the bootstrap.
10. Also reported: R1 to R3 with other background concentrations, and with stricter effluent data.

**After stage 1 and the first run of the gate, before any bend of a real river was estimated (1 January 2027):**

11. **The power stated above for R2 was wrong.** The gate, with the noise of real records, gave 23% at a response of 0.7 and 41% at a response of 1, not 96%. The
    planning used residuals with an SD of 0.2 and known noise. The real records give the recent slope about twice the error, and it differs much
    between rivers. A plain average is then ruled by the noisiest rivers.
12. **R2 therefore weights each river by 1 / (SD² + variance of other real bends), the weights that R1 already uses.** Five summaries of the same simulated
    studies were compared: plain mean (25% and 43% in this comparison), these weights (89% and 74%), weights 1/SD (82% and 77%), the median, and the
    share of rivers where the bend is closer (64% to 73%). The weights were chosen because R1 has them, not as the strongest at both responses. The
    gate is run again with them. The plain average is reported beside it, as "R2, first version", and a difference between the two will be stated.

**After the result (1 January 2027), deciding nothing:**

13. Added: one hydrometric area left out at a time, bends up and down separately, tests of single rivers, and the widths of the intervals
    (`bend_posthoc.py`).
