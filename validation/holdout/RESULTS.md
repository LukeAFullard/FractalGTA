# Out-of-sample test: results

The test of [PROTOCOL.md](PROTOCOL.md): the method frozen at commit `428752d`, applied to 25 USGS sites that were
chosen, and whose test and criteria were written down, before any of their data were downloaded. Nothing in the
method was changed after the download.

**Summary.** The tests do not give more false positives on the new rivers than they claim; if anything fewer.
Taken literally, the placebo criterion P1 fails for two of the three models, because their false-positive rate
is significantly *below* 5% (3.7% and 3.9%), the safe direction. Every criterion for injected changes (I1–I4)
passes. The step date interval covers the true date less often than on the development records (64% against 82%).
Three very long records (3,233–4,132 sample dates) were not computed.

## Data

From `inventory.py` ([inventory_output.txt](inventory_output.txt)): 25 sites, 200 site × constituent pairs.

- **127 placebo records** and **115 injected-change records** pass the protocol's rules (out of 200).
- **Sites with no usable record**: Apalachicola (at most 58 sample dates), Columbia (no samples under this site
  number) and Suwannee (at most 10). Most other exclusions are constituents with fewer than 100 dates or too many
  non-detects.
- **Not computed**: the three longest records, all suspended sediment, below. Memory grows with the square of the
  number of sample dates and run time with its cube.

| Record | Sample dates | Test left out | Reason |
| :--- | :---: | :--- | :--- |
| Rio Grande at Otowi Bridge, SSC | 4,132 | placebo and injected | ran out of memory on the 15 GB test machine, even alone |
| San Joaquin near Vernalis, SSC | 3,542 | placebo and injected | estimated 8–10 GB and over an hour per report; not run |
| Mohawk at Cohoes, SSC | 3,233 | injected | estimated 8 GB and about an hour per report; not run |

This is a deviation from the protocol, which included every record that passes the rules. It does not select
on the results: the records were left out by length alone, before any result for them was seen. The method has
therefore not been tested on records longer than about 2,300 sample dates (Maumee SSC, the longest computed:
17 minutes and 3.9 GB per report).

## 1. Placebo test

`FGTA_SITES=holdout python validation/usgs/trend_designs.py placebo` on 125 records × 12 placebos
([placebo_output.txt](placebo_output.txt)). An unrelated random signal is added as a covariate; the share of
records where it comes out significant at α = 0.05 should be 5%.

| Model | False positives | 95% interval | P1: at most 7.5% and interval includes 5% | p-value, 5% quantile |
| :--- | :---: | :---: | :---: | :---: |
| as measured (`raw`) | 3.7% | 2.9–4.8% | **fails** (below 5%) | 0.060 |
| flow-adjusted (`flow_drift`) | 3.9% | 3.0–4.9% | **fails** (below 5%) | 0.055 |
| flow- and storage-adjusted (`sponge_drift`) | 4.2% | 3.3–5.3% | passes | 0.055 |
| for reference: rich flow terms (not in `site_report`) | 4.7% | 3.7–5.9% | — | 0.050 |

- **No model is liberal.** The worst constituent is 6.5% (SSC, as measured), within the Monte Carlo error of 5%
  for 18 records.
- **Two models are slightly conservative.** A test at α = 0.05 behaves like one at about 0.04: the 5% quantile
  of the placebo p-values is 0.055–0.060. The cost is a little power, not wrong claims. On the development
  records the same models gave 4.8–5.1%.
- **The criterion was two-sided by design** and the result is reported as a failure, as the protocol requires.
  The method is not changed because of it: these sites would stop being out of sample.

## 2. Injected known changes

`FGTA_SITES=holdout python validation/usgs/injected_trends.py run|score` on 112 records
([injected_output.txt](injected_output.txt)), 54 of them uncensored. Each record is multiplied by a known change
and `site_report` runs with its defaults on the original and on the changed record; see §14 of
[docs/validation.md](../../docs/validation.md#14-real-rivers-injected-changes) for the design.

| Criterion | Result | |
| :--- | :--- | :---: |
| I1. Gradual change found within 10 points of predicted power | as measured 47% vs 49%; flow-adjusted 50% vs 51%; flow- and storage-adjusted 54% vs 58% | passes |
| I2. Wrong-direction detections at most 1% | 0 of 672 tests | passes |
| I3. Flow-normalised concentration change: median error within ±2, IQR width at most 4 | median error 0.0; IQR width 1.3 (decline), 0.8 (rise) | passes |
| I4. Unchanged records with a step at p < 0.05 at most 10%; detected steps dated within a year at least 70% | 8%; 82% | passes |

(I3 is in log10 units × 100: 2 units is about ±5%.)

Reported without a criterion:

- **Uncensored records shift exactly by the injected change** (to 10⁻¹⁵), with β unchanged: the equivariance check.
- **Power is lower than on the development records** (predicted 49–58% at 30% per decade, against 63–79%): the
  new records are shorter or noisier. The records still find what they predict, apart from records with
  non-detects, which find 3–6 points fewer (as on the development records).
- **"No change larger than ±25%"** was stated once in 672 tests where ±30% per decade had been injected; that
  record's net trend (its own trend plus the injected one) is within ±25%, so the statement is right.
- **Step scan**: finds 35% of the −40% steps (50% of uncensored records, 21% with non-detects). Detected steps are
  dated with a median error of 0.25 years. The 90% date interval covers the true date for 64% of the detected
  steps, against 82% on the development records and 91–95% in simulation: **the date interval is too narrow**
  on these records. The 90% size interval covers the true size in 74% of the detected steps (development: 64%).
- **Flow-normalised change across a step** is overstated, as on the development records: −26.3 against a true
  −22.2 (log10 × 100), about −45% against −40%.
- **Effluent-like cut at low flows**: flow-normalised concentration −12.5 against a true −11.3, flux −7.7 against
  −8.1; the trend tests detect it in 16–23% of records.

## What follows

- **The p-values hold on new rivers.** 125 records from 22 rivers across the US, none in the Chesapeake Bay basin,
  give no excess of false positives.
- **Detections, sizes and flow-normalised changes behave as on the development records.**
- **Two weaknesses are confirmed**: step sizes are rough, and the flow-normalised change overstates a step. One is
  new: the step date interval covers less often than stated. Read it as a rough range.
- **Record length is a practical limit.** Records of a few thousand sample dates (samples several times a week)
  need several GB and up to an hour per report; above about 4,000 dates they need more than 15 GB.

## Code version

These results were produced by the package as of commit `8dc635e` and are kept as run: rerunning a pre-registered
test with later code would no longer be the pre-registered test. One later change touches what this test reports:
the trend confidence interval became the inverted test (methods §4), and the parts of `site_report` received
separate random streams. No pass criterion uses the trend interval. The equivalence statements above (reported
without a criterion) used the earlier, equal-tailed interval, and a rerun would change the other numbers by Monte
Carlo noise only.

## Reproduction with the final code

Both tests were rerun from scratch with the published package, leaving out the same three records (now listed in
`usgs_data.HOLDOUT_LEFT_OUT`; the original run left them out by hand).

- **Placebo test**: output identical to the frozen [placebo_output.txt](placebo_output.txt), every row.
- **Injected changes** ([injected_output_rerun.txt](injected_output_rerun.txt)): every trend estimate, standard
  error and β is identical. P-values, intervals, power and the step scan move by Monte Carlo noise, as expected
  from the separate random streams (median change in p 0.01; the category changes in 11–12 of 560 runs per
  model, all near a threshold). Every criterion gives the same verdict:

| Criterion | Frozen | Rerun |
| :--- | :--- | :--- |
| I1. Found vs predicted power | 47 / 49%, 50 / 51%, 54 / 58% | 48 / 48%, 49 / 50%, 55 / 59% |
| I2. Wrong-direction detections | 0 of 672 | 0 of 672 (none against the record's net trend either) |
| I3. Flow-normalised change: median error; IQR width (decline, rise) | 0.0; 1.3, 0.8 | 0.0; 0.7, 0.4 |
| I4. Steps on unchanged records; detected steps dated within a year | 8%; 82% | 7%; 86% |

The other numbers move by similar amounts: the step scan finds 32% of steps (frozen 35%), its date interval covers
in 61% (64%), and the flow-normalised change across a step is −25.9 against a true −22.2 (−26.3).
