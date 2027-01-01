# Can New Zealand's monitoring detect a 30% fall? Results

Protocol: [MONITORING_POWER_PROTOCOL.md](MONITORING_POWER_PROTOCOL.md), written first. Full output:
[monitoring_power_output.txt](lawa/monitoring_power_output.txt). Notebook:
[N12](../notebooks/10_fgta_wq/N12_monitoring_power.ipynb), whose first two sections need no data files.

## In short

- **Treating samples as independent overstates the power.** Where that calculation promises at least 80%, no linear
  unbiased test could do better than about 32% under long-memory noise, or 58% under short-memory noise (medians).
- **Sampling more often hardly helps.** Going from monthly to weekly for 20 years shrinks the smallest detectable fall
  by 5–8%, not the 52% expected of independent samples.
- **Real rivers contradict the independence assumption.** They do not contradict 1/f noise. AR(1) noise misses more often than it
  should, but not by enough to be called contradicted (corrected, see part 3).
- **For falls of this size, `fgta_wq` gets about all the power there is.** Large falls can be detected at one site; a 30%
  fall usually cannot.

![Left: share of records with at least 80% power, by samples a year, under three noise models. Right: share of
record-pairs whose trend changed more than each model allows.](../figures/monitoring_power.png)

## Their method was reproduced first

`gw-detect-power` (Dumont, Kittridge and McDowell 2026), the public package for this kind of calculation, and the formula
used here differ by at most 2.6 points in 96 scenarios (limit 3). The formulas for persistent noise agree with simulation
to within 0.4 points on average (limit 2).

The noise in our records is about as large as they published: median standard deviations of 0.43 (TN) to 1.25
(*E. coli*), against their 0.50 to 1.35. Ammonia is the exception (0.79 against 0.50). So the differences below come
from persistence, not from noisier records.

## Part 1. How much power is there?

603 North Island records at 94 gauges, a 30% fall over 20 years, monthly samples, one-sided 5% test.

| | Claimed (independent) | Best possible, AR(1) | Best possible, 1/f |
| :--- | :---: | :---: | :---: |
| Median power, all records | 74% | 32% | 20% |
| Records with at least 80% power | 42% | 13% | 5% |
| Median power at the 254 records claimed to reach 80% | | 58% [53, 68] | 32% [25, 34] |
| **Claim "the power is overstated"** (at most 70%, interval below 80%) | | **holds** | **holds** |

**Ordinary regression seems to do better, but only through false alarms.** It reports a fall at 56% of typical sites under
1/f noise, and also at 28% of sites where nothing has changed (AR(1): 60% and 17%). Corrected to a true 5% false-alarm
rate, it has the same power as the best test.

**Larger falls can be detected** (not in the protocol; from the same rows). Median best power over 20 years, monthly:

| Fall | AR(1) | 1/f | 1/f, flow-adjusted |
| :---: | :---: | :---: | :---: |
| 30% | 32% | 20% | 26% |
| 50% | 74% | 47% | 63% |
| 70% | 99% | 86% | 96% |

## Part 2. Do more samples help?

Smallest detectable fall with weekly samples divided by that with monthly samples (log scale). Independence predicts
0.48.

| | AR(1) | 1/f |
| :--- | :---: | :---: |
| 20 years | 0.92 [0.91, 0.93] | 0.95 [0.94, 0.96] |
| 5 years (reported only) | 0.85 [0.84, 0.86] | 0.86 [0.85, 0.87] |
| **Claim "much less than calculated"** (at least 0.75, interval above 0.60) | **holds** | **holds** |

Even daily sampling for 20 years gives 80% power at only 24% (AR(1)) or 15% (1/f) of records. Over 5 years it is 7% and
12%. Samples needed each year over 20 years, at the median record: 26 by the independent calculation, not reached by daily
sampling under either persistent model. Total nitrogen is the exception, with 26 under AR(1).

## Part 3. Which noise do real rivers support?

1,473 record-pairs at 394 sites in 9 regions. Each model, fitted to July 2005 – June 2015 only, says how far the next
decade's trend may differ. If a model is right and true trends do not change, 5% of pairs fall outside.

| Noise model | Outside | Standard deviation of z (1 if right) | By the rule |
| :--- | :---: | :---: | :--- |
| Independent | 29.7% [22.6, 39.4] | 2.24 | **contradicted** |
| AR(1) | 14.7% [11.1, 21.4] | 1.52 | **contradicted** |
| 1/f | 10.7% [7.3, 17.0] | 1.25 | neither contradicted nor too cautious |

**Corrected on 1 January 2027.** The 5% holds when the noise is known. Here it is estimated from ten years, so a right model
also misses more often. [DECADE_MISSES_RESULTS.md](DECADE_MISSES_RESULTS.md) works out how often, and tests the models on US
records not used for this before:

| Noise model | New Zealand: real / expected if right | US: real / expected if right | Corrected verdict |
| :--- | :---: | :---: | :--- |
| Independent | 29.7% / 5.3% | 34.8% / 5.4% | **contradicted** |
| AR(1) | 14.7% / 7.4% | 16.8% / 7.8% | misses too often, but **no longer called contradicted** |
| 1/f | 10.7% / 8.3% | 8.8% / 9.6% | not contradicted |

The verdicts in the first table are those of the original rule. That the misses are common at a low fitted β and rare at a
high one is also what a right model with estimated noise produces.

**This differs from the US records,** where plans were 15% too pessimistic (validation §4). We expected the same here and
did not find it.

## What `fgta_wq` loses by estimating the noise: almost nothing

100 random records, simulated with their own 1/f noise, a 30% fall:

| Plan | `fgta_wq` | Best possible | Claimed | `fgta_wq`'s false alarms (5% nominal) |
| :--- | :---: | :---: | :---: | :---: |
| 20 years, monthly | 17% | 17% | 68% | 5.7% |
| 20 years, weekly | 18% | 19% | 100% | 4.7% |
| 5 years, monthly | 16% | 14% | 27% | 6.9% |

We expected a clear loss and were wrong. Part of the 5-year figure comes from false alarms slightly above 5%. These
comparisons are at low power, where there is little to lose. At higher power the gap is larger (validation §4).

## Reported without a criterion

- **Flow-adjusted** (`flow_drift`): median best power 26% (1/f) and 44% (AR(1)), against 20% and 32% as measured. 80% is
  reached at 10% and 24% of records. Parts 1 and 2 hold here too.
- **Waiting longer for the same 30% does not help much:** 50 years of monthly samples are not enough at 90% (1/f) and 68%
  (AR(1)) of records. This is a fixed total fall. A steady fall that keeps going grows with time and does become
  detectable.
- **By indicator,** median best power under 1/f: TN 38%, TP 32%, DRP and NH₄-N 20%, clarity 19%, *E. coli* 17%, turbidity
  16%, NO₃-N 13%.

## A check added after the results

One record estimates β poorly, so the calculation was repeated with one β per indicator (`monitoring_power_posthoc.py`,
[output](lawa/monitoring_power_posthoc_output.txt)). The conclusions hold: best power 36% [33, 39] at the records claimed to
reach 80%, a weekly-to-monthly ratio of 0.93, and 12.4% of pairs outside in part 3. Part 3's excess over 5% stays,
but 5% was the wrong yardstick: see the correction there.

## What was expected, and what happened

| Expected | Result |
| :--- | :--- |
| The gate passes | yes |
| Part 1 holds for 1/f, median 30–60%; probably for AR(1) with more power | yes (32%; 58%) |
| Part 2 holds for 1/f, near 0.9; may fail for AR(1) | 1/f yes (0.95); AR(1) held too |
| Independence is contradicted; 1/f may prove too cautious | yes; 1/f was not too cautious in New Zealand |
| `fgta_wq` has clearly less power than the best | **no,** about the same |

## What this does not show

- **That McDowell et al. (2024) made a mistake in their calculation.** It is reproduced here. What differs is the
  assumption about the noise. They also studied 856 larger sites nationally and took their noise from a different
  model, so this is not a check of their results site by site.
- **That monitoring is not worth doing.** It also measures state and load, and finds larger changes.
- **That more samples never help.** They help where the nugget is large, and for loads, state and storm behaviour.
- Anything about South Island rivers in parts 1 and 2, or about changes other than a steady fall.
- That wander is noise in every case. Some of it is real change with causes. What these figures say is that a straight fall
  cannot be told apart from it.

The idea that extra samples stop helping is Lettenmaier's (1978). This study measures it on New Zealand records.
