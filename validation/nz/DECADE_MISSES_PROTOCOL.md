# Why do trends change more between decades than the model allows? Protocol

Written and committed before any code for this study existed. Changes made later are listed at the end, with dates and
reasons.

## The question

In [MONITORING_POWER_RESULTS.md](MONITORING_POWER_RESULTS.md), part 3, the 1/f model was fitted to the first decade of
1,473 New Zealand record-pairs and used to say how far the second decade's trend could differ. The difference was outside
its 95% range in 10.7% of pairs, where we said to expect 5%. A reviewer will ask why. There are five possible reasons:

| | Explanation | What it would mean |
| :--- | :--- | :--- |
| E1 | **The 5% is the wrong yardstick.** The noise is estimated from ten years of data, and a right model with estimated noise also misses more than 5% | the model may be fine; our description was wrong |
| E2 | **The measuring changed:** new laboratory method, new rounding | real in the data, not in the river |
| E3 | **Something shared changed:** weather, climate, a region-wide cause | real in the river, not local |
| E4 | **Something local changed:** land use, an upgrade | the changes that trend tests are meant to find |
| E5 | **Rivers wander more than the model says,** everywhere | the model is too tame, and our tests are somewhat too confident |

For one record, E4 and E5 cannot be told apart. Across many records they leave different traces, and those are tested here.

## Theory

z is the observed change of trend divided by its predicted standard deviation. If the noise is known and the true trend
does not change, z is standard normal, and 5% of pairs have |z| > 1.96. If the standard deviation is estimated, z has
heavier tails, as Student's t has for a mean. Here the effect is larger than for a mean. β sets how the noise grows from
months to decades, and ten years fix it poorly. The size of the effect is not known, and it can be simulated.

- **E1 alone** predicts the excess from simulation, including its pattern: too many misses where the fitted β is low, too
  few where it is high.
- **E5** makes every change too large, so the *typical* |z| rises as well as the share outside.
- **E2, E3 and E4** affect some records. The typical |z| hardly moves, and the tail grows.
- **E2** puts the excess in the records whose recording changed. **E3** makes the changes agree between sites of a
  region. **E4** does neither.

## What was known before this protocol

- New Zealand: 10.7% outside [7.3, 17.0]; 29.7% for independent noise and 14.7% for AR(1). The middle half of z ran from
  −0.60 to +0.67, close to the ±0.67 of a right model. 20% were outside at fitted β up to 0.3, 2% above 1.1. This pattern
  fits E1. With one β per indicator 12.4% were outside, which fits E1 less well.
- So New Zealand can no longer give a blind test. **The US records below have not been used for this question** and decide
  it.
- Counted for planning, without computing any trend: the number of eligible pairs, and the number of New Zealand pairs
  whose reported decimals differ between the decades (17%; 49% for total nitrogen).

## Data

- **New Zealand:** the same 1,473 pairs at 394 sites in 9 regions.
- **United States, fresh:** the samples published with the USGS national trends (Oelsner et al. 2017). Windows are water
  years 1983–1992, 1993–2002 and 2003–2012; a pair is two neighbouring windows. The rules are those of New Zealand: one
  value a month, at least 60 months in each window, no censored values. Sites of the package's development and holdout
  sets are left out. Before that exclusion there are 2,039 pairs at 549 sites. **The main group is nutrients, carbon and
  sediment (408 pairs).** Major ions and specific conductance are reported separately and decide nothing. They would
  otherwise dominate, and New Zealand has no counterpart.

These samples have been used before to re-test published trends (validation §15), never to compare one decade
with the next.

## Stage 1. How many misses should a right model have?

For each pair, 200 pairs of decades are simulated on its own sample dates with 1/f noise, a nugget and no change of trend.
Each is treated exactly like the real pair: fitted on the first decade only, then scored. The average share outside is the
**benchmark**.

The answer depends on how much β truly varies between records, so three versions are run:

| Version | True β of the simulated records |
| :--- | :--- |
| same | the median of the indicator |
| **corrected (decides)** | each record's fitted β, pulled towards the indicator's median until the spread of β is the observed spread less the estimation error found in "same" |
| as fitted | each record's own fitted β, which varies too much |

The nugget is refitted at the β used. The benchmark is computed the same way for AR(1) (with its time constant in
place of β) and for independent noise.

**Excess** = real share outside − benchmark. Its 95% interval resamples regions (New Zealand) or states (US;
the data give the state of each site).

| Verdict for 1/f | Rule |
| :--- | :--- |
| **Explained by estimation** | the upper end of the interval is at most +5 points |
| **Real excess** | the lower end is above 0 |
| Undecided | neither |

If both rules are met, the verdict is "a real but small excess". The US main group decides. New Zealand is reported
beside it.

**Correction of what we published.** The rule in the power study called a model contradicted when the lower end of its
interval was above 10%, which is 5 points above the assumed 5%. All three models are judged again at 5 points above their
own benchmarks. If AR(1) is no longer contradicted, the power results, validation §20 and the literature review are
corrected, and say so.

## Stage 2. Where is the excess?

Run whatever stage 1 says, because an undecided stage 1 still leaves the question open. Each pair has its own expected chance
of a miss from stage 1, so groups are compared by *misses found minus misses expected*.

| Test | Points to | Passes if |
| :--- | :--- | :--- |
| **S1. Recording change:** the usual number of decimals (90th percentile) differs between the decades; compared within each indicator | E2 | the excess is at least 5 points larger in changed records, and the interval is above 0 |
| **S2. Flow:** the same pairs with and without flow terms (`flow_drift`), each with its own benchmark; pairs with a daily flow gauge | E3, through weather | the flow terms remove at least half of the excess, and the interval of the reduction is above 0 |
| **S3. Shared:** the covariance of z between different sites of the same indicator and region (US: state) | E3 (or a regional laboratory) | it is at least half of the excess variance of z (real minus simulated), and its interval is above 0 |
| **S4. Everywhere:** median \|z\|, real over simulated | E5 | at least 1.10, and the interval is above 1 |

**An explanation is supported only if its test passes in both countries.** One pass is called a lead. This rule stands in
for a correction for testing four things. S2 in New Zealand uses the North Island records with flow, April 2004 – March
2014 and April 2014 – March 2024.

If there is an excess and no test passes, local change (E4) remains as the explanation by elimination. That is
weak evidence and will be described so.

**Shared noise also makes neighbouring sites agree,** even when the model is right for each of them. S3 therefore
locates an excess and does not prove a climate cause.

## Reported without a criterion

- **The package's own way.** `fgta_wq` does not use 1.96. It simulates each record to allow for the estimated noise. The share
  of pairs outside a 95% range built that way is reported (target 5%). This is the number that matters most to a user.
- Results by fitted β, by indicator, by pair of decades, and for major ions.
- Whether the month-to-month scatter changed between the decades more than in simulation.
- Forecasting backwards: fitted to the second decade, scored on the first.

## Checks

- With the true noise used instead of the fitted noise, simulated misses must be 5% (within 1 point). If not, the
  code is wrong and nothing is scored.
- The real New Zealand shares must reproduce the published 29.7%, 14.7% and 10.7%.
- At least 300 pairs and 15 states must remain in the US main group. Otherwise the US result is called
  underpowered, and no verdict is given.

## What follows from each answer

| Outcome | What we do |
| :--- | :--- |
| Explained by estimation | correct the text: the 1/f model misses as often as a right model would. Nothing else changes |
| Measuring changed | advise checking for laboratory changes, with the measured size of the effect |
| Shared cause | advise against reading one decade's regional trends as local |
| Model too tame everywhere | say so in the README and in `methods.md`, with the size. A change to the noise model needs its own protocol and fresh data |
| Undecided | say so, with the interval |

**No outcome changes the package by itself.**

## What is expected, said now

- **The benchmark for 1/f is above 5%,** probably 7–9%. So much of the excess is E1, but perhaps not all.
- **AR(1) stays above its benchmark,** but the margin shrinks, and "contradicted" may not survive.
- **Independent noise stays contradicted.** Its one parameter is well estimated, so its benchmark is near 5%.
- **S4 fails,** because the middle of the New Zealand z values already looked right.
- **S1 may pass for total nitrogen only,** and S3 finds some sharing. I have no firm expectation for S2.
- New Zealand alone will probably be undecided: nine regions give wide intervals.

## What a clean result would not show

- That the 1/f model is true. Another model could pass as well.
- That a given river's trend did not change. This is about the share across many records.
- Anything beyond two decades, or for records with many non-detects.

## Rules

Seeds are "decade misses " plus the country, record and version. Rows are committed before they are scored, and the scoring
script before the runs. Every level is a named argument or constant, and quantiles are computed exactly. The limits of 5
points, one half and 1.10 are judgements, fixed now. Anything decided after a result is an amendment below, with its
reason.

## Amendments

**1 January 2027, before any result was computed** (the code had been tried on 12 records of each country, for errors,
running time and the two checks; their shares were not looked at):

1. **Counts after the exclusions:** 1,787 US pairs at 512 sites, of which 351 at 180 sites in 32 states are in the main
   group (315 with flow). New Zealand records with flow: 276 at 77 sites.
2. **A simulated β is rounded to the package's grid of 0.05,** and an AR(1) time constant to the grid of 25 values of
   `baselines.py`.
3. **Indicators with fewer than 10 records** take the spread correction of the whole country.
4. **Backward forecasts** use the version with one β per indicator as their benchmark.
5. **S3** averages the product of z over all pairs of sites with the same indicator, region and decades.
6. The New Zealand samples with flow are those of the power study, with non-detects allowed outside the two windows only.
7. The scoring script, `decade_misses_score.py`, was committed with this amendment, before the runs.

**During the runs, 1 January 2027, before any result was scored:**

8. Two errors in the code were fixed. The regions of the New Zealand records with flow are now read from the site inventory. The
   flow model is skipped where a record has no flow. Neither changes a number that had already been computed.

**After the results, 1 January 2027.** These are descriptive and enter no decision:

9. Misses by fitted β, with the simulated records sorted by their own fitted β (`decade_misses_posthoc.py`). The table in the
   scoring output compares unlike groups and is replaced.
10. The excess of the flow-adjusted model with its interval, because flow made the US misses more common, not fewer.
