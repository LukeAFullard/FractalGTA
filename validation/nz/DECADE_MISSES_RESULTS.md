# Why do trends change more between decades than the model allows? Results

Protocol: [DECADE_MISSES_PROTOCOL.md](DECADE_MISSES_PROTOCOL.md), written first. Full output:
[decade_misses_output.txt](decade_misses/decade_misses_output.txt).

## In short

- **As measured, the 1/f model misses about as often as a right model would.** On US records not used for this before, 8.8% of
  decade-to-decade changes fell outside its range, and 9.6% were expected. The 5% we quoted earlier was the wrong
  yardstick, because the noise has to be estimated from ten years of data.
- **New Zealand alone is undecided:** 10.7% against 8.3% expected.
- **A published claim is corrected.** AR(1) noise misses too often in both countries, but is no longer called contradicted
  under the same rule. Independent noise still is, by a wide margin.
- **Neighbouring sites change together.** They are not independent evidence.
- **Flow-adjusted US trends change more than the model allows** (14.6% against 9.1%). This was not expected and is
  unexplained.

## Checks

- With the noise known, simulated misses were 4.8–5.2% (5% ± 1 required).
- The published New Zealand shares were reproduced: 29.7%, 14.7% and 10.7%.
- 351 US pairs in 32 states were left for the decision (at least 300 in 15 required).

## Stage 1. How often should a right model miss?

Share of record-pairs whose change of trend was outside the model's 95% range. "Expected" is the share for simulated records
in which the model is exactly right, treated in the same way.

| | Real | Expected | Excess, points | By the rule (contradicted if the interval is above +5) |
| :--- | :---: | :---: | :---: | :--- |
| **US nutrients, carbon, sediment (decides)** | | | | |
| independent | 34.8% | 5.4% | +29.4 [+21.4, +36.8] | **contradicted** |
| AR(1) | 16.8% | 7.8% | +9.0 [+2.7, +15.9] | not contradicted |
| **1/f** | **8.8%** | **9.6%** | **−0.7 [−4.6, +3.5]** | not contradicted: **explained by estimation** |
| **New Zealand** | | | | |
| independent | 29.7% | 5.3% | +24.5 [+17.2, +33.6] | **contradicted** |
| AR(1) | 14.7% | 7.4% | +7.4 [+3.9, +14.5] | not contradicted |
| **1/f** | 10.7% | 8.3% | +2.4 [−0.9, +8.5] | not contradicted: undecided |
| **US major ions, conductance (reported only)** | | | | |
| independent | 39.6% | 5.3% | +34.2 [+28.4, +39.7] | contradicted |
| AR(1) | 15.8% | 8.9% | +7.0 [+3.9, +9.7] | not contradicted |
| **1/f** | 7.1% | 9.2% | −2.1 [−4.0, −0.4] | not contradicted: explained by estimation |

- **"Not contradicted" is not "supported".** In all three sets AR(1) misses more often than a right AR(1) model would, and the
  interval excludes zero. For 1/f it excludes zero only for the major ions, on the cautious side.
- **The pattern is mostly explained too** (added after the results, `decade_misses_posthoc.py`). Misses are common where
  the fitted β is low and rare where it is high, and simulated records from a right model show the same:

| Fitted β | US real | US simulated | New Zealand real | New Zealand simulated |
| :---: | :---: | :---: | :---: | :---: |
| up to 0.3 | 42% | 27% | 20% | 15% |
| 0.3–0.7 | 15% | 20% | 14% | 12% |
| 0.7–1.1 | 6% | 9% | 7% | 5% |
| above 1.1 | 1% | 1% | 2% | 1% |

  The scoring output also lists real and expected misses by fitted β. Its expected shares do not sort the simulated records
  by their own fitted β, so they should not be compared with the real ones. This table replaces them.

**What a user should take from this:** a low β from a ten-year record is often an accident, and a range built on it is often
too narrow.

## Stage 2. Where are the misses?

| Test | US | New Zealand | Verdict |
| :--- | :--- | :--- | :--- |
| S1. More misses where the recorded decimals changed | +2.5 points [−9.2, +8.8]: fail | −0.7 [−8.3, +16.3]: fail | not supported |
| S2. Flow terms remove at least half of the excess | excess rises from 0.0 to +5.5: fail | +3.0 to +2.9: fail | not supported |
| S3. Nearby sites change together | covariance 0.65 [0.11, 1.05]: pass | 0.21 [0.07, 0.64]: pass | **supported** |
| S4. The typical change is at least 10% too large | 0.92 [0.80, 1.09]: fail | 1.08 [1.01, 1.22]: fail | not supported |

**S3 needs care.** It passes by the rule, but the rule was weaker than it should have been. In the US there was no excess of
misses to explain. Neighbouring rivers share weather, so their noise agrees even when the model is right for each. The
safe conclusion is the practical one: **sites of one region and decade do not count as separate pieces of evidence**, and a
regional trend over one decade should not be read as many local ones.

**S4 in New Zealand came close to its limit** (1.08 against 1.10, interval above 1). The typical change may be slightly larger
than the model says there. It was not in the US.

**The intervals for S1 are wide.** A moderate effect of changed recording is not ruled out. The number of decimals is a crude
sign of a laboratory change.

## The package's own way

`fgta_wq` allows for the estimated noise by simulating each record from its own fit. Ranges built that way for the next
decade were missed by 6.6% [3.6, 10.1] of US pairs and 9.6% [6.8, 15.0] of New Zealand pairs, where 5% is nominal. In New
Zealand **the allowance is not quite enough.** The simulation starts from the fitted β, and where that is too low by
accident, so is the range. This concerns predicting the next decade. The false-alarm rate of the trend test on real
rivers is measured separately, and is in validation §13 and §20.

## Unexpected: flow-adjusted trends in the US

With flow terms, US misses rose from 9.5% to 14.6%, against 9.1% expected: an excess of +5.5 points [+1.5, +11.0] (interval
added after the results). Nitrate has the largest share of it (19% against 8%, 107 pairs). Major ions show no clear excess
(+0.9 [−1.1, +2.6]), nor does New Zealand on its own (+2.9 [−3.3, +7.2]).

Two explanations fit, and this study cannot separate them. Adjusting for flow removes noise, so real changes of trend, such
as those in US nitrate between the 1980s and 2012, may stand out more. Or the flow model may be too simple when the link between
concentration and flow changes over time. **It is a lead,** and needs its own protocol.

**Followed up on 1 January 2027** in [FLOW_MISSES_RESULTS.md](FLOW_MISSES_RESULTS.md): confirmed in 505 new record-pairs. Real changes are
the best explanation so far, not proven.

## Other results

- **Backwards,** fitted to the second decade and scored on the first: New Zealand 5.1% against 9.4% expected, US 11.4% against
  9.1% [excess −2.1, +6.7]. New Zealand's first decade varied less than its second predicts.
- **The month-to-month scatter changes more between decades** than in simulation: typically by 21% against 10% in the US, and
  22% against 9% in New Zealand. The model assumes that it stays the same.
- ***E. coli* in New Zealand** misses most (19% against 4%, 88 pairs).

## What was expected, and what happened

| Expected | Result |
| :--- | :--- |
| The benchmark for 1/f is 7–9% | 8.3% (New Zealand), 9.6% (US) |
| AR(1) stays above its benchmark; "contradicted" may not survive | yes; it did not survive |
| Independent noise stays contradicted | yes |
| S4 fails | yes, narrowly in New Zealand |
| S1 may pass for total nitrogen only | no, not there either (−3 points) |
| New Zealand alone is undecided | yes |

## What this does not show

- That the 1/f model is true. Another model could pass as well.
- That true trends did not change in particular rivers. This is about shares across many records.
- Anything about records with non-detects in the two decades, which were left out.

**Nothing in the package changes.**
