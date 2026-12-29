# Comparing two sites — protocol

Written before any code or result of this study.

## The question

Two sites measure the same variable. Which one is more affected by flow, which one is more persistent, and over what
timescale does flow keep acting at each? `fgta_wq` already estimates each quantity at one site, with an interval.
Comparing two sites by laying their intervals side by side is conservative, and it gives no p-value for "A differs
from B". This study builds three tests of a difference between two sites, then checks whether their false-positive
rates and intervals are honest before any of them goes into the package.

## The three tests

Notation: y is log10 concentration and x is log10 discharge on the sample day. Each site has its own design, fitted
separately:

- **Flow design** (used for T1 and T2): intercept, 2 seasonal harmonics, linear time, x − x̄ and (x − x̄)², with x̄
  the mean of x over that site's samples.
- **Measured design** (T1 only, when a site has no flow record): intercept, 2 harmonics, linear time.

The noise at each site is the package's model: 1/f^β plus a nugget, with its own β, nugget and scale.

### T1: persistence, H0 β_A = β_B

- **Why this statistic.** Each site's REML profile log-likelihood of β, ℓ_A(β) and ℓ_B(β), is the one the
  single-site β intervals already use (95–100% coverage, docs/validation.md §3). With the two sites independent,
  the joint log-likelihood is the sum. The likelihood-ratio statistic for the 1-degree-of-freedom restriction is
  LR = 2 [max ℓ_A + max ℓ_B − max_β (ℓ_A(β) + ℓ_B(β))].
- **Why a bootstrap, not χ²(1).** The nugget can sit on its boundary (zero), and β is bounded by the grid
  (−0.2 to 2.0). With nuisance parameters on a boundary, Wilks' χ² reference does not hold (Self and Liang 1987). The
  null distribution is therefore simulated by the parametric bootstrap (Davison and Hinkley 1997, ch. 4):
  - both sites at the common β̂0, the maximiser of ℓ_A + ℓ_B;
  - each site at its own nugget and scale, maximised at β̂0;
  - B = 199 replicates, each refitted exactly as the data were.
  - p = (1 + #{LR* ≥ LR}) / (B + 1).
- **Interval for Δβ = β_A − β_B.** The profile ℓ(δ) = max_β [ℓ_A(β + δ) + ℓ_B(β)], on δ in steps of the grid
  spacing (0.05). The interval is {δ : 2 (max ℓ − ℓ(δ)) ≤ c}, with endpoints linearly interpolated and c the 95%
  quantile of the null LR*. This inverts the same test, so the interval excludes 0 exactly when p < 0.05, up to grid
  rounding. Its coverage away from δ = 0 is checked below, not assumed.

### T2: flow effect, H0 b_A = b_B

- **The measure.** b is the coefficient of x − x̄: the C–Q elasticity at the site's mean flow, the percentage change
  in concentration per percentage change in discharge. It is the standard measure of how strongly concentration
  follows flow (the log-log C–Q slope; Godsey, Kirchner and Clow 2009). Its size compares chemostatic (b near 0)
  with chemodynamic behaviour, and its sign compares dilution (b < 0) with flushing (b > 0). It is dimensionless,
  so it can be compared between rivers of different size.
- **Why this statistic.** Each site's b̂ and its SD are the posterior-averaged GLS estimate and SD of
  `signal_test` (stat "bma"). The statistic is t_d = (b̂_A − b̂_B) / √(SD_A² + SD_B²).
- **Null distribution.** Each site is simulated at its own fitted noise, with the flow coefficient included in the
  fit, as `signal_test` does. B = 199.
  - The site's coefficient is set to 0. This loses nothing: b̂ − b and the posterior weights depend only on the
    residuals, so the null distribution of t_d is the same whatever the common value of b.
  - p is two-sided, as in `signal_test`.
  - The interval for Δb is the bootstrap-t: [d − q₀.₉₇₅ SD_d, d − q₀.₀₂₅ SD_d], with q the quantiles of t_d*.
- **Variance share** (descriptive only, not tested): the variance of the fitted flow terms over the variance of y.
  It answers "how much of the variation is flow", but depends on how much flow varied at the site.

### T3: timescale of flow memory, H0 τ_A = τ_B

- **The model.** This is the flow-memory model of `flow_memory`: an exponential store of log Q with e-folding
  memory τ added to the flow design, on the package's τ grid of 2–1,825 days. It uses the first (best single) store
  only.
- **Statistic.** From each site's ML profile ℓ(τ) (maximised over β and the nugget, as `flow_memory` computes it),
  LR = 2 [max ℓ_A + max ℓ_B − max_τ (ℓ_A(τ) + ℓ_B(τ))].
- **Null distribution.** Each site is simulated from its fit with the store at the common τ̂0, the maximiser of the
  sum, at its own store coefficient and noise. B = 199.
- **Applied only when both sites show a store.** τ is not identified without a store, so T3 is run only when both
  sites detect one at p ≤ 0.05 (the `flow_memory` detection test, B = 99). Otherwise the comparison reports each
  site's own memory result.
- **No interval for the ratio of memories.** The τ grid is uneven, so the comparison gives the p-value and each
  site's own half-life interval.

### Sites are treated as independent

All three nulls simulate the two sites independently. Nearby sites share weather, so their noise is positively
correlated. Under H0, positive correlation makes the two estimates' errors move together, and the difference varies
less than the independent null assumes. The tests should therefore become conservative, not liberal. This is a
prediction, and it is checked in the correlated cells below.

## Simulation

### Generator

Common to all cells, taken from the catchment-memory study (catchment_memory.py) so that the flow behaves as in that
validated study:
- **Flow.** Daily ln Q is a standardised 1/f^0.9 series plus 0.5 cos(season), after 10 years of burn-in. In the
  shared-flow cells both sites have the same flow series, as on one river.
- **Samples.** Monthly grabs on day 15 ± U(−10, 10), with 15% missing, unless the cell says otherwise.
- **Concentration (log10).** y = 0.4 sin(season) + b ln Q + g S_τ + noise. S_τ is the standardised EWMA of ln Q with
  memory τ, and the elasticity is reported on the log-log scale of the fit.
  - Noise variance is 0.34 in total (a SD of 0.58, as in the memory study).
  - It is split into a fractal part (`simulate_daily(β)`, scaled to its share at the samples) and a Gaussian
    nugget, with nugget fraction f.
  - Cross-site coherence ρ of the fractal parts is drawn as in `regional.simulate_joint_noise`. Nuggets are
    independent.
- **Defaults:** b = 0.3, g = 0 (no store), f = 0.25, ρ = 0, flows independent, both sites over the same years.
- **Seeds:** `zlib.crc32` of "site-compare " plus the cell label and record number.

### Cells for T1 and T2 (no store), 400 pairs per null cell

| Label | What differs | Null for |
| :--- | :--- | :--- |
| base-b{0.5,1.0,1.5}-y{10,20} | β 0.5 / 1.0 / 1.5 at both sites × 10 / 20 years (6 cells) | T1, T2 |
| nugget | β 1.0, 20 yr; f 0.10 at A, 0.50 at B | T1, T2 |
| quarterly | β 1.0, 20 yr; B sampled quarterly | T1, T2 |
| shorter | β 1.0; A 20 yr, B the last 10 yr only | T1, T2 |
| scale | β 1.0, 20 yr; noise SD at B twice A's, and B's flow varies half as much | T1, T2 |
| coh0.5, coh0.9 | β 1.0, 20 yr; coherence 0.5 / 0.9, shared flow | T1, T2 (expected conservative) |
| t3 | β 1.0, 20 yr; nugget drawn from t with 3 df, at both sites | T1, T2 (robustness) |
| bpl | 20 yr; the same broken power law at both sites (1/f^1.5 below 1/(4 yr), 1/f^0.5 above) | T1, T2 (robustness) |

### Power cells, 200 pairs each (T1 power cells are T2 null cells, and the reverse)

- **T1 power:** β_B = 1.0, β_A ∈ {0.25, 0.5, 0.75, 1.5}, × 10 / 20 years (8 cells). Elasticities are equal, so T2
  is null here.
- **T2 power:** β 1.0 at both, b_A = 0.3, b_B ∈ {0.35, 0.4, 0.5}, × 10 / 20 years (6 cells). βs are equal, so T1
  is null here.

### Cells for T3 (a store at both sites, g = 0.3, β 1.0, f 0.25)

- **Null, 400 pairs each:** τ_A = τ_B ∈ {7, 60} days, × 15 / 25 years (4 cells). One more cell at τ = 60 d over
  25 yr, with g 0.3 at A and 0.15 at B.
- **Power, 200 pairs each:** (τ_A, τ_B) ∈ {(7, 60), (15, 135), (60, 365)} days, over 25 years.
- **Also reported:** the share of pairs in which both sites detect a store.

### Scoring rules, fixed now

**Level, at α = 0.05, judged per cell** by the exact binomial test of a 5% rate, at 0.05 / K (Bonferroni over the
K scored cells of that test):
- **Model cells.** These are base, nugget, quarterly, shorter and scale for T1 and T2, plus the power cells of the
  other test, and the five null cells for T3. A rate that is too high fails, and so does one that is too low.
- **Correlated cells** (coh0.5, coh0.9). Only a rate that is too high fails, since theory predicts these to be
  conservative.
- **Robustness cells** (t3, bpl). They are reported with the same rule but do not decide; docs state them as
  limits.
- **T3 is scored among the pairs where both sites detect a store.** A cell with fewer than 100 such pairs is
  reported but does not decide.

**Intervals.**
- The 95% interval for Δβ (T1) is checked in every T1 cell, and the one for Δb (T2) in every T2 cell, null and
  power alike.
- An interval fails a cell if its coverage of the true difference is too low, by the exact binomial test of 95% at
  0.05 / K, one-sided. Over-coverage is reported but does not fail.

**Power** (reported, does not decide): the rejection rates in the power cells. Also the difference detected with
80% power at 10 and 20 years, interpolated between cells and marked as interpolated.

## Real data

The nine Chesapeake Bay tributaries of the development set, all eight species, as loaded by
`validation/usgs/usgs_data.load_series`. That means records with at least 100 samples and at most 40% censored,
non-detects imputed as there. The pairs are every two sites with the same species and at least 10 calendar years
in common.

### R1: level on the real designs (scored)

For each pair, 10 null datasets are drawn on the real sample dates, with the real flows and each site's fitted mean
(season, trend and flow terms):
- **T1 null:** both sites at the pair's common β̂0, with their own nugget and scale at β̂0.
- **T2 null:** each site's flow coefficient replaced by the pair's inverse-variance-weighted common value.
- **Shared weather:** the noise is drawn jointly, with the fractal coherence set to the correlation of the sites'
  annual-mean residuals (`regional._rho_from_resid`, clipped to 0–0.9). Nuggets are independent.
- **The tests** are run on each null dataset exactly as on data.

**Pass.** The pooled false-positive rate of each test lies within 2.5–7.5%, the band of the GLS-level study
(GLS_CALIBRATION_PROTOCOL.md).

T3 is not checked here. It needs a store at both sites of a pair, and it is checked in simulation only. This is
stated in the docs.

### R2: the real comparisons (exploratory, not scored)

- **All pairs:** β_A and β_B with intervals, Δβ with interval and p; b_A and b_B with intervals, Δb with interval
  and p; each site's flow-memory half-life, and the T3 p where both detect a store.
- **Half-split diagnostic for T1:** each record's first half against its second half. It is reported with the
  caveat that β can genuinely change over a record, through changes in sampling, laboratory methods or the
  catchment, so rejections here are not counted as false.

## Decisions, fixed now

Each test is decided on its own.

1. **A test passes** if it has no failed model cell, no failed correlated cell, no failed interval cell (where it
   has an interval) and passes R1 (T1 and T2). A passing test goes into `fgta_wq.compare_sites`:
   - with p-value, interval and a plain statement;
   - the documentation gives its level and power tables from this study, and its robustness results;
   - docs/validation.md gets a new section; README limits and the user guide get one paragraph each.
2. **A test fails:**
   - it does not go into the package as a test;
   - for that quantity, `compare_sites` (if any test passes) reports each site's estimate and interval side by
     side, labelled "not tested for a difference";
   - the failure, by cell, is reported in docs/validation.md.
   - Any remedy needs its own protocol, written before its code and tested on fresh seeds.
3. **No tuning.** B, α, the grids and the designs are the package defaults stated above, and none is changed after
   results are seen. Any deviation is written as an amendment below, with its reason, before it is applied.

## What this does not claim

- β is the persistence of what flow, season and trend leave over. A difference in β is a difference in that
  residual process, conditional on the design. A flow effect that the design misses at one site can show up as a
  higher β there.
- Comparisons of different variables, and of more than two sites, are not covered (for many sites see
  `regional_test`).
- Records with more than 40% censored values are not covered.

## Running

`validation/simulation/site_comparison.py {sim|real} [workers]`, resumable through `CACHE=DIR`. Outputs:
site_comparison_output.txt, site_comparison_rows.csv and site_comparison_real_rows.csv. The study is also
registered as a validation notebook so that it can be rerun on Colab.

## References

- Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- Godsey, S. E., Kirchner, J. W. and Clow, D. W. (2009). Concentration–discharge relationships reflect chemostatic
  characteristics of US catchments. *Hydrological Processes* 23, 1844–1864.
- Self, S. G. and Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio
  tests under nonstandard conditions. *Journal of the American Statistical Association* 82, 605–610.

## Amendments

**1. Clarifications, written before any run** (implementation details the text above left open; none changes a
test or a rule):
- **Generator.** The flow term is written as b log10 Q, so that the true elasticity in the fit's log10–log10 scale
  equals b exactly (b ln Q would make it b ln 10).
- **The scale cell.** B's whole noise (fractal part and nugget) is multiplied by 2.
- **R1.**
  - Each site's fitted mean is the OLS fit of its flow design, with the flow coefficient then set to the common
    value.
  - The coherence is the annual-mean correlation of those OLS residuals, from `regional._rho_from_resid` with its
    defaults (years with at least 4 samples, at least 8 years in common). It is not bias-corrected, and it is
    clipped to 0–0.9.

**2. A reading error in the report, found after the runs** (no method, rule or row changed): the report read the
value "null" of the `kind` column as a missing value, so its first R1 tally counted no null datasets. The reader now
keeps "null" as text, and R1 is scored on all 2,730 null datasets. The rows file is unchanged.
