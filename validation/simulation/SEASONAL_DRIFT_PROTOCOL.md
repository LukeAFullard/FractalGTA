# Seasonality that changes over time — protocol

Written before any code or result of this study.

## Why

Every trend model in the package removes a fixed seasonal cycle: two annual harmonics with constant amplitude and
timing (docs/methods.md, "season"). Real seasonal cycles can grow, shrink or shift over the years, and a trend that
differs between seasons is exactly such a change. Nothing in the validation so far has tested what that does to the
trend test. The real-river placebo tests include whatever seasonal change those rivers have, but they cannot show a
bias in the trend itself: a placebo is unrelated to the season by construction. The sensitivity check (§17) varied
the number of harmonics, never their change over time.

## Theory

**The model and the truth.** The fitted mean has a_k cos(kωt) + b_k sin(kωt), k = 1, 2, with ω = 2π / year. Suppose
the truth has amplitudes that drift: a_k + d_k t_c, b_k + e_k t_c, with t_c centred time. The fit leaves
r(t) = t_c Σ_k (d_k cos kωt + e_k sin kωt) in the residual.

**Into the trend.** The GLS trend estimate moves by (x₁′ W r) / (x₁′ W x₁), with W the GLS weight after the nuisance
terms are removed. With sampling spread evenly over the year, t_c cos(kωt) averages to almost zero within each year,
so it is nearly orthogonal to the trend column, and the bias is small. With seasonal coverage that changes over the
record (months dropped in later years, a change of schedule), it no longer averages out, and part of r is read as
trend. The sign and size depend on which seasons go missing.

**Into the noise.** r sits at the one-year period and its harmonics. The noise fit can read it as extra short-term
scatter (nugget) or as a change in β. The direction of the effect on the test's level is not clear from theory.

**What the trend means.** Without drift terms the trend is an average over the sampled seasons, weighted by how often
each season was sampled. With the drift terms below it is the trend in the annual mean (the cos and sin terms average
to zero over a year), whatever the sampling. So the change also makes the estimand independent of the sampling
pattern.

**The candidate fix (M, "modulated" seasonality).** Add t_c cos(kωt) and t_c sin(kωt) for each harmonic: four more
columns with two harmonics. This is the first-order term of slowly drifting amplitude and timing, the same reasoning
as the drift in the concentration–flow slope (log Q × time) that the flow-adjusted model already includes. It was
proposed in earlier work on this method as an option called "modulated" seasonality, but never tested. Expected cost:
four degrees of freedom and, with even sampling, little else, because the new columns are nearly orthogonal to the
trend. With uneven sampling they share information with the trend, so its interval widens: that is the honest price
of not knowing the seasonal change. Linear drift does not capture an abrupt change in the seasonal cycle; one
robustness cell checks that.

## Simulation

### Generator

- Monthly sampling with the §22 sampler (±10-day jitter, 15% of months missing), 20 years unless stated; power-law
  noise with β = 1.0 unless stated and a nugget share of 25% of the contrast-space variance, as in the power-ceiling
  study.
- Seasonal cycle: one annual harmonic with amplitude 1 SD of the record's simulated noise, plus a second harmonic of
  0.3 SD.
- Seasonal change, applied to both harmonics:
  - `const`: none;
  - `amp`: amplitude rising linearly from 0.5 to 1.5 times its mean over the record;
  - `phase`: timing shifting linearly by 30 days over the record;
  - `step`: amplitude 0.5 times its mean in the first half and 1.5 times in the second (robustness).
- Sampling:
  - `even`: as above;
  - `late-gap`: as above, but in the second half of the record the three calendar months around the seasonal peak of
    the annual harmonic are not sampled.
- Tested by the package's trend test with the current seasonal terms (S) and with the drift terms added (M), on the
  same record, both with `signal_test`, B = 199, x₁ the trend column.
- Seeds: `zlib.crc32` of "seasonal-drift " plus the cell label and dataset number.

### Cells

Null cells (no trend in the annual mean), 400 records each:

| Label | Season | Sampling | β | Years | Scored for M |
| :--- | :--- | :--- | :--- | :--- | :--- |
| const-even | const | even | 1.0 | 20 | model |
| const-even-b0.5, const-even-b1.5 | const | even | 0.5, 1.5 | 20 | model |
| const-even-y10 | const | even | 1.0 | 10 | model |
| const-gap | const | late-gap | 1.0 | 20 | model |
| amp-even, phase-even | amp, phase | even | 1.0 | 20 | model |
| amp-gap, phase-gap | amp, phase | late-gap | 1.0 | 20 | model |
| step-even, step-gap | step | even, late-gap | 1.0 | 20 | robustness (reported) |

Power cells, 300 records each, at θ₈₀ (the trend at which GLS with the true covariance and the S design has 80% power
at α = 0.05 under even sampling, from 50 pilot designs):
- `pow-const-even` (size adjustment from const-even): the cost of M when nothing changes;
- `pow-amp-gap` (size adjustment from amp-gap): reported.

### Measures

- False-positive rate at α = 0.05 for S and M.
- Bias of the trend estimate in units of the trend's standard error: mean of (estimate − true annual-mean trend) / SE.
- Coverage of the 95% interval for the annual-mean trend.
- Size-adjusted power (each test at the α* giving it 5% false positives in the matching null cell), with a 95% interval
  for M − S from 2,000 paired resamples.

### Scoring, fixed now

- **Level of M:** in each of the 9 scored cells, the exact binomial test of a 5% rate at 0.05 / 9, two-sided.
- **S** gets the same test in every cell. Its results are the answer to the question this study asks, and are
  reported whatever they show.
- **Cost of M:** size-adjusted power in `pow-const-even`, M − S, point estimate and interval.

## Real data

### R1: placebo test on the LAWA North Island records (scored)

The 603 records and placebo design of the LAWA placebo test (validation/nz/LAWA_RESULTS.md §3): the flow- and
storage-adjusted model, 12 placebos per record (b = 0.5, 1.0, 1.5, four each), B = 199, new seeds ("seasonal-drift
placebo " plus the record). S and M on the same placebos. **Pass:** M's false-positive rate at most 7.5% with a 95%
interval (resampling whole records) that includes 5%.

### R2: trends on real records (reported, not scored)

The trend (not a placebo) on the 603 LAWA records and on the 77 US development records, with the flow- and
storage-adjusted model, S and M, B = 499:
- the change in the trend estimate from S to M in units of S's standard error;
- how many results significant at α = 0.05 under one are not under the other;
- the ratio of M's to S's standard error;
- how much the seasonal coverage changes: the share of samples in each calendar quarter in the first and second
  halves of each record.

## Decisions, fixed now

1. **M becomes an option** (`harmonics(t, n, drift=True)`, and a `seasonal_drift` switch where the package builds its
   own designs) if M passes the level rule in all 9 scored cells and R1 passes.
2. **M becomes the default** in the trend models (site_report and the documented designs) only if, in addition:
   - S fails the level rule in at least one scored cell, or its mean bias exceeds 0.5 SE in at least one scored
     cell (half a standard error: a shift that would move a borderline result across α);
   - M's size-adjusted power in `pow-const-even` is at most 5 points below S's (the margin of every head-to-head in
     this package);
   - in R2, S and M differ by more than 1 SE of S in at least 5% of the real records, so the problem is shown to occur
     on real rivers, not only in simulation.
3. **If M fails** the level rule or R1, it is not added, and the S results are reported as a known limit.
4. **No tuning.** The drift form, cells and rules are as stated. Anything decided after a result is an amendment
   below, with its reason.

## What this does not claim

- Abrupt changes in the seasonal cycle (only the `step` robustness cell looks at them), or changes faster than linear
  over the record.
- Noise whose variance changes with season: that was studied separately (docs/validation.md §12, "Would modelling
  seasonal variance add power?").
- Records sampled less than monthly, or with more than 40% non-detects.

## Result

**M is not added** (decision 3): it fails the level rule in one scored cell. The default rules (decision 2) were not
met either.

| Check | Result |
| :--- | :--- |
| Level of M, 9 scored cells | fails in `const-even-b1.5`: 10.2% (S: 9.8%); 2.8–5.5% in the other eight |
| S in the drifting-season cells | 5.0–6.8%, mean bias at most 0.16 SE (rule: 0.5 SE) |
| Cost of M, `pow-const-even` | −1.7 points (95% interval −9.0 to +7.3) |
| R1, 603 LAWA placebo records | M 5.4% (4.9–6.0%), S 5.6%: passes |
| R2, records where M moves the trend by more than 1 SE | 0 of 603 LAWA and 0 of 77 US records (rule: at least 5%) |

**A flaw in this protocol, noted after the result.** The failing cell has a constant seasonal cycle, so it tests the
trend test at β 1.5 and 20 years, not the seasonal terms. The package's test was already known to be liberal there
(9.2% in the GLS calibration map, docs/validation.md §2), and S fails in the same cell. Scoring M alone in that cell
was a mistake. The decision is left as the rules give it, because the result does not depend on it: M would not have
become the default, and on the real records it changes nothing that matters.

Outputs: `seasonal_drift_output.txt`, `seasonal_drift_rows.csv`; validation/nz/lawa/seasonal_drift_output.txt
(R1 and R2 LAWA) and validation/usgs/seasonal_drift_output.txt (R2 US), with their row files. Write-up:
docs/validation.md §2, "Seasonality that changes over time".

## Amendments

None.
