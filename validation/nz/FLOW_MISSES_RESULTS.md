# Why do flow-adjusted trends change more between decades than the model allows? Results

Protocol: [FLOW_MISSES_PROTOCOL.md](FLOW_MISSES_PROTOCOL.md), written first. Output: [stage 0](flow_misses/stage0_output.txt),
[stages 1 and 2](flow_misses/flow_misses_output.txt), and the checks added later ([1](flow_misses/flow_misses_posthoc_output.txt),
[2](flow_misses/flow_misses_trends_output.txt)).

## In short

- **The excess is real.** In 505 new record-pairs from the US and England, 16.0% of flow-adjusted changes of trend fell outside the
  model's 95% range, where 9.4% were expected: +6.6 points [+2.1, +11.5]. We had expected it to shrink.
- **As measured there is no clear excess:** 10.7% against 9.3%.
- **A too-simple flow model and a changed noise level do not explain it** at the sizes simulated. Neither produced such an excess.
- **No planned test could settle the cause.** All three failed their own check before the real data were scored, and were dropped.
- **Checks added later point to real changes.** In England 42 misses went up and 8 down. Nutrients fell in the 2000s and then
  levelled off. Noise by itself has no preferred direction.
- **For users: a flow-adjusted trend describes its own period.** It is not a forecast, and the next decade differs by more than the
  model's range about one time in six.

## Data

505 pairs of decades at 324 sites. None had its second decade compared with its first before. 25 of the 102 US sites appear in
other studies here, on dated changes, loads and sensors, which may have used some of the same recent samples. The target was 500.

| | Pairs | Sites | Decades |
| :--- | :---: | :---: | :--- |
| US Geological Survey, 31 states | 200 | 102 | 2003–2012 and 2013–2022 |
| Environment Agency, England, 37 hydrometric areas | 305 | 222 | 2000–2009 and 2010–2019 |

## Stage 0. Could the tests tell the reasons apart?

200 whole studies were simulated for each reason, on the real dates and flows.

| Simulated truth | Excess it produces | Stage 1 confirms | Stage 1 says "not repeated" |
| :--- | :---: | :---: | :---: |
| nothing | +0.1 points | 2% | 95% |
| real changes, sized to give +5.5 | +5.5 | 93% | 3% |
| flow model too simple | −0.8 | 0% | 99% |
| noise level changed | +0.3 | 4% | 90% |

- **Stage 1 is a good test,** and passes its check.
- **T1, T2 and T3 were dropped** by the rule set in advance. T2 and T3 had nothing to find, because their reasons produce no excess. T1
  refuted real changes in 32% of the studies where they were true.
- So F2 and F3 are excluded as the main reason **at the size simulated.** A flow model wrong in another way is not.

## Stage 1. Is the excess there in new records?

| | Real | Expected | Excess, points | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **All, flow-adjusted (decides)** | **16.0%** | **9.4%** | **+6.6 [+2.1, +11.5]** | **confirmed** |
| US | 15.5% | 9.5% | +6.0 [−2.8, +15.2] | |
| England | 16.4% | 9.4% | +7.0 [+2.5, +12.1] | |
| *All, as measured* | 10.7% | 9.3% | +1.3 [−0.9, +3.8] | |

- The US alone would be undecided. Its 110 pairs at sites new to this question gave +9.8 [−0.8, +20.4], and the 90 at sites of the last
  study +1.3 [−7.4, +11.9].
- The last study found +5.5 in 315 US pairs and +2.9 [−3.3, +7.2] in 276 New Zealand pairs.

## Stage 2. Dropped tests, for the record

| Test | Result | Would have been |
| :--- | :--- | :--- |
| T1. One size of real change fits both miss rates | as-measured misses 3.6 points fewer than predicted [−6.6, −0.6] | F1 refuted, but see above |
| T2. Fuller flow model | the excess falls by 2.0 points [−2.0, +6.3] | fail |
| T3. Each decade's own noise level | it falls by 0.7 [−0.7, +2.1] | fail |

Adding only the curve and season terms lowered the excess by 2.8 points [+0.6, +5.1]. That had no rule, and the 3.8 that remain are
still within what real changes give in simulation (next table).

## Checks decided after the results

These enter no decision.

**1. Which simulated world looks like the real one?** Excess in points, with the middle 95% of 200 simulated studies.

| Model | Observed | No change | Real changes |
| :--- | :---: | :---: | :---: |
| default flow terms | +6.6 | +0.1 [−2.5, +2.8] | +6.7 [+3.4, +9.6] (set to match) |
| as measured | +1.3 | −1.6 [−3.6, +0.8] | +3.0 [+0.4, +5.7] |
| + curve and season | +3.8 | 0.0 [−2.7, +2.8] | +6.6 [+3.6, +9.5] |
| + storage | +6.1 | +0.9 [−1.4, +3.5] | +6.2 [+3.7, +9.1] |
| + both | +4.6 | +0.8 [−1.7, +3.2] | +6.0 [+3.2, +8.8] |

Every observed value lies in the range for real changes, and outside the range for no change. Two of them (as measured, and with curve
and season) are near the lower end of the first. The size needed is a typical (SD)
change of about 25% a decade in the trend. This also shows why the excess is hard to see as measured: **flow hides it.**

**2. Which way did the trends change?** Median flow-adjusted trend per decade, and misses by direction:

| | Pairs | First decade | Second decade | Misses up | Misses down |
| :--- | :---: | :---: | :---: | :---: | :---: |
| England, orthophosphate | 94 | −39% | −6% | 18 | 4 |
| England, oxidised nitrogen | 211 | −13% | +2% | 24 | 4 |
| US, nitrate | 33 | −25% | 0% | 6 | 2 |
| US, total nitrogen | 35 | −23% | +2% | 6 | 0 |
| US, total phosphorus | 56 | −16% | −14% | 2 | 5 |
| *all new pairs* | 505 | | | 60 | 21 |
| *US, last study (1983–2012)* | 315 | | | 11 | 35 |

- **Falls in nutrients slowed or stopped after about 2010.** The mean z is +0.43 [+0.23, +0.63].
- Noise alone gives as many misses up as down. So does a noise model that is too tame.
- In the earlier US decades the misses went the other way: trends became more downward.
- Taking out the median shift of each country and variable leaves an excess of +3.6 [−0.5, +8.2]. So about half of it is **shared
  across a country.**

## What we can and cannot say

| Reason | Standing |
| :--- | :--- |
| F0. Chance | excluded: confirmed in new records |
| F1. Real changes | **the best explanation, not proven.** It fits the pattern and the direction, but both were looked at afterwards |
| F2. Flow model too simple | excluded at the size simulated |
| F3. Noise level changed | excluded at the size simulated |

Three cautions remain:

- **"Real" means real in the data.** A nationwide change of laboratory method would look the same. So would a slow climate effect that
  the flow terms miss.
- **A shared direction can also come from shared noise.** The intervals resample regions, and do not cover something that moves the
  whole country at once.
- **The cause was not studied.** Phosphorus removal at sewage works, required since the 1990s by the Urban Waste Water Treatment
  Directive (see Civan et al. 2018), is an obvious candidate for English phosphate. It was not tested.

## What was expected, and what happened

| Expected | Result |
| :--- | :--- |
| The excess shrinks to between +1 and +4 points | **no: +6.6** |
| "Undecided" is the most likely verdict | **no: confirmed** |
| T1 has little power and may be dropped | dropped, for refuting F1 when it is true |
| T2 fails | dropped; would have failed |
| T3 reduces the excess somewhat | slightly (0.7 points) |

## What follows

- **Nothing in the package changes.** The trend test's false alarms are a separate question, and were right: 5.1% on real rivers (validation
  §13).
- Users are told that a flow-adjusted trend is not a forecast ([interpreting results](../../docs/interpreting_results.md#10-common-misreadings)).
- To settle F1, records with a known cause and date would be needed, such as treatment upgrades.

## Reference

Civan, A., Worrall, F., Jarvie, H. P., Howden, N. J. K. and Burt, T. P. (2018). Forty-year trends in the flux and concentration of
phosphorus in British rivers. *Journal of Hydrology* 558. https://doi.org/10.1016/j.jhydrol.2018.01.046

Data: US Geological Survey; Environment Agency Water Quality Archive, Open Government Licence v3.0; UK National River Flow Archive,
UK Centre for Ecology & Hydrology.

**Follow-up:** [do measured changes at sewage works explain the change in river phosphate trends?](EFFLUENT_RESULTS.md) Yes, in English
phosphate: the changes follow the effluent measured upstream, and most of the extra misses there go away. Nitrate and the US are not covered.
