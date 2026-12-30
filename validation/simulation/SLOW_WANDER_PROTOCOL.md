# Comparing the slow wander of two sites — protocol

Written before any code or result of this study.

## The question

The two-site study (SITE_COMPARISON_PROTOCOL.md, docs/validation.md §22) found that a 10–20-year monthly record
cannot show whether two sites differ in persistence β. Its likelihood-ratio test was too conservative at low β and
almost powerless. This study asks a related question that the records may answer better:

> Does the persistent part of the noise wander more at one site than at the other, over a fixed timescale?

A site with more slow wander has larger multi-year swings that flow, season and trend do not explain. This is
what makes trends hard to detect there, and it is the size of the persistent part rather than its spectral slope.

## Why this may succeed where β failed

- **Theory.** β is the slope of the noise spectrum, set by how the variance changes across scales. A short record
  spans few scales, so the slope is poorly determined. The amplitude of the persistent part at one scale inside the
  record is determined by many more independent comparisons: a 10-year monthly record holds 9 steps between
  consecutive annual means. A steep spectrum with a small amplitude and a shallow one with a large amplitude can give
  nearly the same variance at that scale. Their estimates of β and of the scale σ² are therefore strongly negatively
  correlated, and a combination of the two that the data see directly is better determined than either alone.
  Whether that makes a usable test is what the simulation below checks; the power cells answer it.
- **It does not need β to be right.** Two sites with different β can wander equally at the chosen scale (cells
  dbeta below). The test must hold its level there.

## The measure

**h, the slow wander:** the standard deviation of the Haar fluctuation of the fractal part of the noise at
timescale s = 2 years. That is the SD of the difference between the means of the fractal part over two adjacent
1-year windows (Lovejoy and Schertzer 2012). y is log10 concentration, so h is in log10 units, and 10^h − 1 is the
typical relative swing between consecutive years' means that flow, season and trend leave over.

- **From the fitted model, not from the plotted component.** h is computed from the fitted covariance of the
  1/f^β part, in data units: the same covariance the likelihood uses. The slow component from `decompose` is a
  smoothed estimate whose spread is pulled toward the model, so its variance is not used.
- **The fractal part only.** The nugget is sampling-scale noise (measurement error and short-lived events). Its
  share of an annual mean depends on how many samples fall in the year, not on the river, so excluding it makes h
  comparable between a monthly and a quarterly site (cell quarterly below checks this).
- **Why 2 years.**
  - Each window is a whole year, so the seasonal cycle cancels, and any misfit of the seasonal harmonics does not
    enter.
  - A 10-year record, the shortest in scope, still holds 9 consecutive one-year steps.
  - It is the scale at which persistence matters for trend tests: the year-to-year wander that a trend has to stand
    out from.
  - Haar fluctuations exist for spectral slopes below 3 and do not depend on the outer scale M (Lovejoy and
    Schertzer 2012), so h is defined over the whole β grid (−0.2 to 2.0).
  - It is fixed now, for these reasons, and not chosen after any result. h at 4 years (2-year windows) is reported
    in the 20-year cells for information and does not decide.
- **Estimate at one site.** Over the (β, η) grid of the site's REML fit, with σ² profiled at each grid point, log h
  is computed at every grid point. ĥ is the posterior median of log h under the grid posterior (as β is reported
  as a posterior median), and s_h is its posterior SD. The site's interval for h is the central posterior interval
  at 1 − α.

## The test: H0 h_A = h_B

- **Statistic.** d = log ĥ_A − log ĥ_B, studentised: t = d / √(s_A² + s_B²). The log makes the ratio symmetric and
  stabilises its variance, so t is close to pivotal.
- **Null distribution: bootstrap-t** (Davison and Hinkley 1997, ch. 5), as for the validated flow-effect test.
  Each site is simulated from its own fit at its REML grid optimum (β, η and σ², flow design included), B = 199. In
  each replicate t* = (d* − d₀*) / √(s_A*² + s_B*²), with d₀* the true log-ratio of the bootstrap world, computed at
  the simulation parameters. Because t is centred on the truth of each replicate, the null distribution does not
  need the two sites to share β or h.
- **p** = (1 + #{|t*| ≥ |t|}) / (B + 1), two-sided.
- **Interval for the ratio h_A / h_B:** the bootstrap-t interval for d at 1 − α, [d − q_hi s_d, d − q_lo s_d] with
  q the α/2 and 1 − α/2 quantiles of t*, exponentiated.
- **Sites are simulated independently.** Shared weather should make the test conservative, as in §22; the
  correlated cells check this.
- **α.** Scored at α = 0.05. Rates at α = 0.10 are reported, and the documentation says whether they hold.

## Simulation

### Generator

The generator of SITE_COMPARISON_PROTOCOL.md (flow, sampling, seasonal and flow terms, b log10 Q with b = 0.3,
amendment 1), with these changes:
- **The fractal part is scaled to a fixed h.** The daily 1/f^β series (`simulate_daily`) is multiplied by a constant
  so that its theoretical Haar SD at 2 years equals the cell's h. True h is then known exactly in every record.
- **The nugget** is Gaussian with a fixed SD n, independent of h.
- **Base values h0 and n0** are the medians of ĥ and of the nugget SD over the Chesapeake development records, fitted
  with the flow design. They are computed from those fits alone, before any simulation, and written into an
  amendment before the first run. They set realistic sizes; they are not results of the test.
- **Seeds:** `zlib.crc32` of "slow-wander " plus the cell label and record number: none is shared with §22.

### Null cells (h_A = h_B), 400 pairs each

| Label | What differs | Role |
| :--- | :--- | :--- |
| base-b{0.5,1.0,1.5}-y{10,20} | β 0.5 / 1.0 / 1.5 at both sites, h0, × 10 / 20 years (6 cells) | model |
| dbeta-{0.5v1.5,0.25v1.0}-y{10,20} | equal h0 but different β: (0.5, 1.5) and (0.25, 1.0), × 10 / 20 years (4 cells) | model |
| nugget | β 1.0, 20 yr; nugget SD 0.5 n0 at A, 2 n0 at B | model |
| quarterly | β 1.0, 20 yr; B sampled quarterly | model |
| shorter | β 1.0; A 20 yr, B the last 10 yr only | model |
| flowvar | β 1.0, 20 yr; B's flow varies half as much | model |
| coh0.5, coh0.9 | β 1.0, 20 yr; coherence 0.5 / 0.9 of the fractal parts, shared flow | correlated |
| t3 | β 1.0, 20 yr; nugget from t with 3 df at both sites, same SD | robustness |
| bpl | 20 yr; the same broken power law at both sites (1/f^1.5 below 1/(4 yr), 1/f^0.5 above), scaled to h0 | robustness |
| storeA | β 1.0, 20 yr; A has a flow store (g 0.3, τ 60 d) that the design does not include | robustness |

storeA is expected to fail: flow memory left out of the design reads as extra wander. It is there to measure, and
document, how much.

### Power cells, 200 pairs each

- β 1.0 at both sites, h_A / h_B ∈ {1.25, 1.5, 2.0} (B at h0), × 10 / 20 years (6 cells).
- β_A 0.5, β_B 1.0, h_A / h_B ∈ {1.5, 2.0}, 20 years (2 cells): a difference in wander together with a different
  slope.

### Scoring rules, fixed now

- **Level, at α = 0.05, per cell:** the exact binomial test of a 5% rate at 0.05 / K, K the number of scored cells
  (model and correlated). Model cells fail if the rate is too high or too low; correlated cells fail only if too
  high. Robustness cells are reported with the same rule and do not decide.
- **Intervals, in every cell (null and power):** the interval for h_A / h_B, and each site's interval for h, fail a
  cell if their coverage of the true value is too low by the exact binomial test of 95% at 0.05 / K', one-sided
  (K' the number of cells times the intervals checked). Over-coverage is reported and does not fail.
- **Power** (reported, does not decide): the rejection rates in the power cells, and the ratio detected with 80%
  power at 10 and 20 years, interpolated between cells and marked as interpolated, if reached.

## Real data

The same 273 pairs as §22 (Chesapeake development records, same species, at least 10 calendar years in common).

### R1: level on the real designs (scored)

For each pair, 10 null datasets on the real sample dates, with the real flows and each site's fitted mean (the OLS
fit of its flow design, as in §22 amendment 1):
- Each site's noise is drawn from its own fit (REML grid optimum: β, nugget, scale).
- Both sites' fractal parts are then rescaled so that each has h equal to the geometric mean of the two sites' ĥ;
  each nugget stays as fitted.
- Shared weather: the fractal parts are drawn jointly, with the coherence of §22 amendment 1.
- The test is run on each null dataset exactly as on data.

**Pass:** the pooled false-positive rate lies within 2.5–7.5%.

### R2: the real comparisons (exploratory, not scored)

- Each site's ĥ with interval, and the ratio with interval and p, for all 273 pairs; ĥ by species.
- Agreement with a model-light measure: for each record, the SD of the differences between consecutive water-year
  means of the OLS residuals, with the nugget's expected share removed. Its Spearman correlation with ĥ is reported.
  It does not decide.

## Decisions, fixed now

1. **The test passes** if no model, correlated or interval cell fails and R1 passes. It then goes into
   `fgta_wq.compare_sites` as the slow-wander comparison, with p, interval, plain statement and each site's h. The
   documentation gives its level, coverage and power tables and its robustness results, including storeA; docs/
   validation.md §22 gets a subsection, and README limits and the user guide are updated.
2. **The test fails:** it does not go into the package. Each site's h and interval may still be reported side by
   side, labelled "not tested for a difference", only if the per-site intervals pass their coverage cells. The
   failure is reported by cell. Any remedy needs its own protocol and fresh seeds.
3. **No tuning.** s = 2 years, B, α, the grids and the designs are as stated. Anything changed after a result is an
   amendment below, with its reason.
4. **β stays as it is:** shown side by side, not tested, whatever this study finds.

## What this does not claim

- h is the wander of what flow, season and trend leave over, conditional on the design. A flow effect the design
  misses at one site appears as more wander there (cell storeA).
- A difference in h is not a difference in β: it can come from the slope, the amplitude or both.
- Different variables, more than two sites, and records with more than 40% censored values are not covered.

## References

- Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and their Application.* Cambridge University Press.
- Lovejoy, S. and Schertzer, D. (2012). Haar wavelets, fluctuations and structure functions: convenient choices for
  geophysics. *Nonlinear Processes in Geophysics* 19, 513–527. doi:10.5194/npg-19-513-2012.

## Amendments

1. **Base values, written before the first simulation or real-data run of the test.** From the 61 log10 records of
   the 273 pairs (DOC, NH4, NO3, SRP, SSC, TP, TURB; dissolved oxygen is not on a log scale and is left out), each
   fitted with the flow design: **h0 = 0.0997 log10** (a typical 26% swing between consecutive years' means) and
   **n0 = 0.0168 log10**, the medians of ĥ and of the nugget SD at the REML optimum. 30 of the 61 records have
   their REML optimum at zero nugget, which is why n0 is small; the nugget cell (0.5 n0 vs 2 n0) and the real-design
   check R1 (each nugget as fitted) cover larger nuggets. Per-record values: `slow_wander_base.json`.
   Details the protocol left open, fixed here before any run: the model-light measure of R2 uses water years
   (October to September) with at least 4 samples, consecutive years only; h at 4 years is reported for the 20-year
   cells where both sites cover the same 20 years.
2. **After the simulation result: outcome, decision and R1 not run.** The simulation failed by the rules above
   (`slow_wander_output.txt`): the test rejected 0.5–1% of true nulls in four model cells, all with β 0.5 or 0.25
   at a site. The interval for h_A / h_B covered the truth in only 55–68% of records in the six null cells with
   β 0.5 or 0.25 at a site, and too rarely in seven more (four null, three power).
   By decision 2 the test is not added. Each site's own interval for h failed in one model cell (quarterly: 87.5%
   coverage at the quarterly site), so by the same decision per-site h is not added either. R1 and R2 were not run:
   the decision is fixed by the simulation, and neither could change it. This choice was made after seeing the
   simulation result. The reason for the failure, found afterwards and not tested: at low β, h at the REML optimum,
   which builds the bootstrap world, varied about twice as much as the posterior median (log SD 0.90 against 0.46
   in 60 records of base-b0.5-y10), so the bootstrap distribution of t did not match the real one. h was also
   30–40% low at β 0.5 over 10 years (median ratio to the truth 0.59). The power cells show that even a valid version would be weak: 20 years of
   monthly data find a doubling of h with 82% power, and 10 years 41%. A remedy would need a new protocol and fresh
   seeds. `_wander_difference` stays private in `fgta_wq.compare`, only to reproduce this study.
