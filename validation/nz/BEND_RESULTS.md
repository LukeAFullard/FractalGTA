# Results: is a trend with a bend more useful than a straight one?

*1 January 2027. [Protocol](BEND_PROTOCOL.md), written before any code; details and two amendments before any bend of a real river was estimated.*

## Answer

**Yes, where there is an outside reason to expect a bend, and only at a date given in advance.**

- **The answers are valid** for a date known from outside, or fixed in the middle of the record. A date searched in the record fails.
- **Estimated bends follow real changes.** In 119 English rivers not used before, they follow the change predicted from sewage effluent.
- **The recent trend is closer to the prediction** than that of a straight line, at the 44 rivers where a large bend was expected.

**Three limits matter as much:**

- **One river can hardly ever prove a bend.** At p ≤ 0.05 only 1 of the 119 rivers shows one, and 1 of the 44 with a large predicted bend.
- **A straight line through the last decade alone is as close to the prediction as the bend.** What the bend adds is a narrower interval, by about a
  quarter.
- **It describes the past.** Nothing here tests the next decade.

![Estimated bends against the change predicted from sewage effluent, and the error of the recent trend for a straight line, a bend and the last
decade only](../figures/bend_rivers.png)

## Stage 1. Are the answers valid?

1,000 simulated records for each kind of noise, on the sample dates of 251 English river sites. α = 0.05, 95% intervals.

| False positives, % | β = 0 | 0.5 | 1 | 1.4 | AR(1) | two-pool | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| straight trend, for comparison | 3.6 | 7.3 | 3.2 | 7.2 | 0.0 | 7.3 | |
| bend, date 2005 / 2010 / 2015: highest | 5.0 | 5.9 | 5.1 | 6.0 | 0.4 | 8.7 | passes |
| recent slope, same dates: highest | 5.0 | 7.3 | 4.3 | 6.6 | 0.5 | 8.6 | passes |
| bend, date searched | 2.0 | 3.8 | 3.0 | 1.5 | 0.0 | 3.6 | passes |

| Intervals that contain the truth, % | β = 0 | 0.5 | 1 | 1.4 | AR(1) | two-pool | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| straight trend, for comparison | 96.4 | 92.7 | 96.8 | 92.8 | 100.0 | 92.7 | |
| bend, given dates: lowest | 95.0 | 94.1 | 94.9 | 94.0 | 99.6 | 91.3 | passes |
| recent slope, given dates: lowest | 95.0 | 92.7 | 95.7 | 93.4 | 99.5 | 91.4 | passes |
| searched date: bend | 97.4 | 96.5 | 90.7 | **86.7** | 98.9 | 87.5 | **fails** |
| searched date: recent slope | 93.5 | 93.3 | 94.4 | 91.8 | 99.5 | 93.1 | passes |
| searched date: the date | 99.2 | 98.7 | 98.2 | 99.4 | 100.0 | 98.5 | passes |

- **Real noise:** with a bend in the model, an unrelated red series was called significant in 3.9% [1.7, 6.5] of 231 tests on 77 US records and
  5.3% [4.3, 6.4] of 1,809 tests on 603 North Island records. Both pass.
- **The searched date fails** on the size of the bend when persistence is high. It is not useful either: at β = 1 it finds a bend of 0.03 log₁₀
  units a year in 6% of records. Its interval for the date is honest because it covers most of the record. The code stays in `validation/`.

**A common habit fails badly.** Fitting a bend, keeping it if p ≤ 0.05 and otherwise reporting the straight line:

| The interval contains the recent slope, % | β = 0 | 0.5 | 1 | 1.4 | AR(1) | two-pool |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| no bend | 93.7 | 89.4 | 94.2 | 91.2 | 100.0 | 89.5 |
| bend 0.01 a year | **65.4** | **68.7** | 93.0 | 91.2 | 99.5 | 87.7 |
| bend 0.03 a year | **70.5** | **67.7** | **79.3** | **84.5** | 95.7 | **79.5** |
| bend 0.05 a year | 92.5 | 87.4 | **69.2** | **77.6** | **78.0** | **66.2** |

A bend that is not significant is usually still there, and the straight line then answers another question. **Decide on the bend by the reason for it, not by
its p-value, and report its recent slope either way.**

## Stage 2. Is it useful in real rivers?

**The prediction is independent of the river:** sewage effluent, works size and river flow give the trend of each decade. The 119 rivers share no
works with each other or with any river studied before.

**The gate came first.** In 1,000 simulated studies for each truth, R1 and R2 each succeeded in at most 3% when rivers did not respond. With a response of 0.7
or 1, R1 always succeeded, and R2 in 86% and 70%.

| Test | Result | |
| :--- | :--- | :--- |
| **R1** slope of estimated on predicted bend | **+0.48 [+0.28, +0.64]** | succeeds |
| … with the works of a neighbouring river beside it | +0.49 [+0.28, +0.67]; the wrong works −0.04 [−0.19, +0.09] | succeeds |
| **R2** how much closer the bend's recent slope is than the straight line's, 44 rivers | **+0.0098 [+0.0043, +0.0150]** | succeeds |

Mean distance between the estimated and the predicted trend of 2010–2019, log₁₀ units a year:

| Predicted bend | Rivers | Straight line | Bend | Last decade only | Bend over straight line | Bend over last decade |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| above 0.03 (R2) | 44 | 0.0327 | **0.0229** | 0.0211 | +0.0098 [+0.0043, +0.0150] | −0.0018 [−0.0042, +0.0005] |
| below 0.01 (R3) | 35 | 0.0091 | 0.0073 | 0.0075 | +0.0017 [−0.0025, +0.0051] | +0.0002 [−0.0022, +0.0030] |
| all | 119 | 0.0134 | 0.0123 | 0.0130 | +0.0011 [−0.0015, +0.0039] | +0.0007 [−0.0009, +0.0019] |

- **R2 does not depend on the amendment.** The plain average of the protocol gives +0.0185 [+0.0112, +0.0251], a larger gain.
- **R3: theory expected the straight line to win where no bend is predicted.** That was not shown. The plain average points that way
  (−0.0038 [−0.0077, +0.0009]) and the weighted one does not.
- **Averaged over all rivers the bend does not help** detectably. It needs a reason.

## What changed in the package

`bend_test(t, y, X0, t0)` states the slope since t₀ and the change of slope at t₀, with p-values and intervals at any level. The user gives the date. The
function has no search, warns if t₀ leaves less than 25% of the record on one side, and refuses a trend column in X0. **The straight trend stays the
default everywhere.**

When is a bend worth its price? Only if the expected change of slope is larger than about this, for 20 years of monthly samples with the bend in the
middle and a residual SD of 0.2 log₁₀ units (the limits grow in proportion to the SD):

| | β = 0.5 | β = 1 |
| :--- | :---: | :---: |
| change of slope, log₁₀ units a year | 0.011 | 0.026 |
| the same as a factor a decade | 1.3 | 1.8 |

## Also reported, not deciding

- **Changes that start late** (±40% in the last third of 79 US records without non-detects, used before; flow-adjusted): the straight trend finds 17%. A bend
  at the true date finds 46%, and the slope since that date 64%. With the date fixed in the middle instead it is 29% and 49%. `ramp_column` alone, without a
  trend, finds 63%, but it answers "flat, then a change", which assumes there was no trend before.
- **The 98 rivers of the last study** agree, as measured and flow-adjusted: R1 slope 0.62 [0.48, 0.77] and 0.65 [0.52, 0.76]; gain over the straight line at the
  23 rivers with a large predicted bend 0.0211 [0.0130, 0.0344] and 0.0237 [0.0148, 0.0357]; none over the last decade only.
- **Other predictions** (background 0.015 or 0.06 mg/l; at least 95% of the works' flow sampled): R1 slope 0.43 to 0.54 and R2 gain 0.0096 to 0.0115, all
  succeeding.
- **Searched dates** lie nearer the predicted ones than those of other rivers do (median 1.7 against 4.2 years), but only 2 of 119 rivers have a significant
  searched bend, and the median interval of the date is 13 years wide.

## Checks added after the result

- **No single river area carries it.** With one hydrometric area left out at a time, the R1 slope is 0.42 to 0.52 and the R2 gain 0.0080 to 0.0114,
  with every lower end above 0.
- **The gain is shown for trends that turned upwards** (31 rivers, mostly falls that ended): +0.0173 [+0.0119, +0.0221]. For the 13 predicted to turn downwards it
  is +0.0046 [−0.0065, +0.0109], which is not shown.
- **Single rivers:** the bend is closer than the straight line in 35 of the 44. The recent slope is significant in 9 of the 119 rivers with the bend, 4 with the last
  decade only. The straight trend is significant in 28.
- **Width of the interval of the recent slope,** median: 0.120 with the bend, 0.158 with the last decade only. It is narrower with the bend in 97 of 119
  rivers.

## What was wrong in the protocol

- **The power of R2 was overstated** (96% stated; 23% and 41% in the gate). The planning assumed too little noise. R2 was then given the weights
  of R1, before any real bend was estimated ([amendments 11 and 12](BEND_PROTOCOL.md#amendments)).

## Limits

- The river evidence is English phosphate only, with the bend in the middle of 20 years.
- R1 partly repeats the last study: rivers that followed their effluent there do so here.
- The prediction is not the truth. Its error affects all three ways of stating the recent trend.
- AR(1) noise makes every test here very cautious, the straight trend too.

## References

Given in the [protocol](BEND_PROTOCOL.md#references). Data as in the [sewage works study](EFFLUENT_RESULTS.md#references): Environment Agency Water Quality
Archive, Open Government Licence v3.0; Environment Agency register of consented discharges (conditional licence, not redistributed); UK National River
Flow Archive; OS Open Rivers, contains OS data © Crown copyright and database right 2026.
