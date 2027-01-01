# A climate index in the trend model: results

[Protocol](CLIMATE_INDEX_PROTOCOL.md) · run 1 January 2027 · full output:
[`lawa/climate_index_output.txt`](lawa/climate_index_output.txt)

**Decision 3 for both designs: the Southern Oscillation Index (SOI) is not recommended, and nothing enters the package.**

- As measured, the SOI is linked with the North Island records, but the Canterbury and Wellington records do not
  confirm it.
- With flow in the model, no link is shown.
- It does not make trends easier to detect.

| Rule, fixed in advance | As measured | Flow-adjusted |
| :--- | :--- | :--- |
| 1. Honest in simulation (seven cells) | passes: 4.3–6.6% | (same test) |
| 2. Honest on real rivers (at most 7.5%) | passes: 5.5% (4.9–6.1) | passes: 5.2% (4.7–5.7) |
| 3. Linked in the North Island (p ≤ 0.05, Holm) | passes: p = 0.007 | **fails:** p = 0.20 |
| 3. Confirmed in Canterbury and Wellington | **fails:** p = 0.19 | not applicable |
| U1. Detectable trend at least 10% smaller | **fails:** 1% larger (0.5% smaller to 2.5% larger) | **fails:** 3% larger (2 to 4) |
| U2. At least 5 points more trends keep their direction | **fails:** +4.5 (+1.4 to +8.2) | not tested |

Brackets are 95% intervals. p = 0.007 is the smallest value the test can give: no shifted SOI did as well.

## What it shows

- **North Island rivers, as measured, follow the SOI weakly.** Nitrate and total nitrogen were higher in La Niña
  conditions in 95% of records, turbidity in 91%, and clarity was lower in 90%. In the typical record the SOI explains
  under 1% of the variation left after season and trend.
- **The link goes through flow.** It is not seen once flow is in the model. Scarsbrook et al. (2003) did find one after
  removing flow, on 1989–2001 data.
- **U2 missed its limit narrowly and stays a fail.** The share of trends that keep their direction rose from 57.7% to
  62.3%. The gain was larger than with any of the 133 shifted SOIs, so it is probably not chance. It came from the 991
  records already scored (+6.2 points), and much less from the 482 others (+1.2, interval −3.4 to +11.8).
- **20-year trends hardly move:** by 0.05 standard errors in the median record, and 6.6% against 6.5% have p ≤ 0.05.
- **Trends over July 2015 – June 2025 do move,** by 0.29 standard errors. The direction changed in 12% of records and
  the confidence category in 44%. The share with p ≤ 0.05 rose from 5.3% to 10.6%.

The 57.7% without the SOI compares a GLS trend in both decades. The 64% of validation §20 uses a Sen slope for the
second decade and the 991 records only, so the two are not the same measure.

## Checks made after the results

These explain the results and decide nothing
([`climate_index_posthoc.py`](climate_index_posthoc.py), [output](lawa/climate_index_posthoc_output.txt)).

- **The second set was probably large enough.** Of 2,000 random groups of 22 North Island gauges, as many as in that
  set, 91% would have passed. This is generous, because those gauges share the North Island's weather. Nitrate there
  was higher in La Niña in 47% of records, against 95% in the North Island. So the link looks regional rather than
  merely missed.
- **The added recent trends are mostly falls.** With the SOI, 134 falling and 22 rising trends have p ≤ 0.05, against
  58 and 20 without. La Niña conditions late in the decade would have hidden part of a fall. With the noise model held
  fixed, the share goes from 6.7% to 8.8%. None of the 133 shifted SOIs reached that (largest 7.9%).
- **The simulated false-positive rate is a little above 5% with or without the SOI.** Over the four cells with no SOI
  effect it is 5.7% (5.0–6.5) without and 6.3% (5.5–7.1) with it. The difference is small but probably real (paired
  p = 0.04). All seven deciding cells passed the rule.

## Against the predictions

Honest tests, a failed U1 and a failed U2 were expected. The link was expected to hold in both sets, and it did not.
U2 came closer than expected.

## Limits

- One index, one 90-day memory, a linear link with no seasons. Failing here does not show that climate has no effect.
- All records share one 20-year stretch of weather.
- The North Island records were not new to `fgta_wq`.

## What could come next

The recent-trend result is a lead, not evidence, because it was singled out after it was seen. A fair test needs North
Island records from another period, such as 1989–2003, and its own protocol.
