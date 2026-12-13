# Trend inference under uncertain persistence: `trend_test` and `realized_change`

`estimate_beta` showed that a single 10–15 yr monthly record rarely determines beta, the
persistence of the series. This document asks what that means for trend analysis, and it reports
two tools tested on the same simulator.

## The two questions a trend analysis can mean

1. **Is there a deterministic trend in the process?** Something that is pushing concentrations in
   one direction and will keep doing so.
   - This is a question about the mechanism.
   - In a persistent series, a trend competes with slow random wandering that looks like a trend.
2. **Has the water actually changed?** For example: is the mean level over the last few years
   higher than over the first few years?
   - This is a question about what happened.
   - It does not matter whether the rise came from a trend or from wandering: the water got worse
     either way.

The classical tests (Seasonal Kendall, OLS) answer question 1 but assume no persistence.
`trend_test` answers question 1 with the persistence modelled. `realized_change` answers
question 2.

## `trend_test`

The trend is a fixed effect in the REML-Bochner model used by `estimate_beta`:

    y = seasonal terms + slope * t + x(t) + e,   x with PSD proportional to f^-beta,   e white

For every beta on a grid, with the nugget profiled, it returns the GLS slope, its standard error
and the two-sided p-value (`p_by_beta`). This is a sensitivity curve. `significant_up_to_beta`
reads it as a sentence, such as "significant for any beta up to 1.4".

From that curve it gives three p-values:

| p-value | what it does |
|---|---|
| `p_plugin` | at the REML estimate of beta (the same likelihood as `estimate_beta`) |
| `p_marginal` | integrated over beta and the nugget with flat priors (beta in [0, 2.9]) |
| `p_robust` | Berger & Boos (1994): the largest p(beta) over the 99% likelihood-ratio set for beta, plus 0.01 |

The slope's variance includes the analytic "random trend" contribution of power below the
quadrature's lowest frequency. A unit test checks the eigen-shift algebra against dense GLS
solves to 1e-8.

### Size and power (300 replicates per cell, alpha = 0.05)

**Setup.**
- Same simulator as the beta validation: spectral synthesis on a 1-hour grid, white noise SD 0.3,
  annual cycle 0.8.
- A linear trend whose total change over the record is DELTA process SDs.
- `oracle` is the GLS test at the true beta: the most power any method can have once the
  persistence has to be allowed for.
- The full table is `benchmarks/exploratory/scaling_audit/trend_power_300rep.md`. Monte Carlo SE
  is about 1.3 points at 5%.

**False-positive rate (DELTA = 0):**

| record | beta | Seasonal Kendall | OLS | plug-in | integrated | robust | oracle |
|---|---|---|---|---|---|---|---|
| 12 yr monthly | 0.3 | 4.7% | 5.0% | 2.7% | 0.0% | 0.3% | 4.3% |
| 12 yr monthly | 0.6 | 7.7% | 9.7% | 5.3% | 0.0% | 3.3% | 6.3% |
| 12 yr monthly | 1.0 | **49%** | **53%** | 7.3% | 0.3% | 1.7% | 8.0% |
| 12 yr monthly (OU) | 1.0 | **46%** | **53%** | 10.0% | 0.3% | 1.3% | 7.7% |
| 12 yr monthly | 1.6 | **76%** | **81%** | 7.0% | 1.0% | 0.0% | 7.3% |
| 12 yr monthly | 2.2 | **86%** | **88%** | 9.7% | 5.7% | 0.0% | 3.3% |
| 30 yr monthly | 0.6 | 10.7% | 12.3% | 5.0% | 0.0% | 1.7% | 7.3% |
| 30 yr monthly | 1.0 | **68%** | **71%** | 7.7% | 0.7% | 0.0% | 8.0% |
| 30 yr monthly | 1.6 | **89%** | **90%** | 7.3% | 4.3% | 0.3% | 5.7% |

**Power (12 yr monthly):**

| beta | DELTA | Seasonal Kendall | plug-in | robust | oracle |
|---|---|---|---|---|---|
| 0.3 | 1.0 | 79% | 60% | 41% | 87% |
| 0.3 | 2.0 | 100% | 84% | 62% | 100% |
| 0.6 | 1.0 | 82% | 63% | 45% | 79% |
| 1.0 | 1.0 | (invalid) | 21% | 6% | 28% |
| 1.0 | 2.0 | (invalid) | 48% | 4% | 62% |
| 1.6 | 2.0 | (invalid) | 11% | 0% | 15% |
| 2.2 | 2.0 | (invalid) | 16% | 0% | 14% |

On 30 yr monthly records at beta 0.6 and DELTA 1, the plug-in detects 80% against the oracle's
97%.

### What the results say

**Classical tests.** Seasonal Kendall and OLS are not valid trend tests for persistent water
quality. At beta = 1, which is the typical value for stream solutes in the literature, they flag
a "significant trend" in 49–71% of records that have no trend at all. At beta 1.6–2.2 the rate is
76–90%. Longer records make it worse, not better. This is the effect Kirchner & Neal (2013)
described.

**The plug-in test** (`p_plugin`) is the usable trend test.
- Its false-positive rate is 3–10% everywhere. That is close to the oracle, and a little above
  nominal at beta ≥ 1 (7–10%).
- At beta ≥ 1 its power is close to the oracle's.
- At beta ≤ 0.6 it loses power against the oracle (for example 60% vs 87%), because the REML beta
  is often overestimated on such records.

**The robust and integrated p-values** have essentially no power at beta ≥ 1. The data rarely
exclude steep beta, and under steep beta a trend cannot be told apart from wandering. They are
valid, but too conservative to be useful. They are kept for transparency; do not use them for
decisions.

**The oracle sets the real limit.**
- Even knowing beta exactly, a 12 yr monthly record at beta = 1.6 detects a trend of 2 process
  SDs only 15% of the time.
- Not knowing beta is not what makes this hard. A deterministic trend about the size of the
  series' own natural swings cannot be attributed from one record.
- That is a statement about mechanism (question 1). Question 2 is answered below.

RESULTS_CHANGE_PLACEHOLDER
