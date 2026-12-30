# Comparing the persistence of two groups of sites — protocol

Written before any code or result of this study.

## The question

Are the sites of one group (for example forested catchments) more persistent than those of another (for example urban
catchments)? Two single sites cannot be told apart reliably: both tests of a difference between two sites in
persistence failed (docs/validation.md §22), because a 10–20-year record holds little information about its slow
wander. A group comparison gains information from replication across sites.

## Why this test, and why it may work where the pair tests failed

- **The site is the unit of replication.** The question is about groups of sites, so the evidence is how the sites'
  estimates spread within and between the groups. Each site's estimation error simply adds to the within-group
  spread, and the test measures that spread from the data. It does not need each site's own interval or noise fit
  to be right. The two failed pair tests did: both built their null from a fitted noise model at a point estimate.
- **The studentised permutation test.** The statistic is Welch's t on the sites' β̂. Its null distribution comes from
  permuting the group labels. With equal distributions in the two groups the test is exact. With equal means but
  different spreads (the Behrens–Fisher problem), the studentised statistic keeps the permutation test valid
  asymptotically, where the plain difference in means does not (Janssen 1997; Chung and Romano 2013).
- **What may go wrong.**
  - Small groups: the asymptotic result may not hold with 5 sites per group (cells n5v5, n5v15).
  - Designs that differ between groups: β̂ depends a little on record length and sampling, so groups sampled
    differently can differ in β̂ without differing in β (robustness cell design).
  - Weather shared more within groups than between them (groups that are also regions): the permutation null treats
    sites as exchangeable, so this can make the test liberal (robustness cell cluster).

## The test

- **Each site's β̂** is the posterior median that `FractalEngine.fit` reports (as in `site_report`), from the site's
  own design: the flow design of §22 when it has flow, otherwise the measured design (intercept, 2 harmonics, linear
  time).
- **Statistic:** Welch's t, T = (mean₁ − mean₂) / √(s₁²/K₁ + s₂²/K₂), with K_g the number of sites and s_g² the sample
  variance of β̂ in group g.
- **Permutation null:** all C(K₁ + K₂, K₁) relabellings when there are at most 20,000; otherwise the observed
  labelling plus 9,999 random ones. Both numbers are documented arguments. p = #{|T_π| ≥ |T|} / N, two-sided, with
  the observed labelling counted.
- **Interval for μ₁ − μ₂** (the difference in the groups' mean β): the values δ that the same test does not reject
  at α after subtracting δ from group 1's β̂, on a grid of step 0.01 with endpoints interpolated. It inverts the
  test, so it excludes 0 exactly when p ≤ α, up to the grid.
- **Several variables at the same sites** (stratified version): the statistic is the sum over variables of Welch's
  t, over variables with at least 2 sites in each group, and each permutation relabels sites, the same relabelling
  for every variable. The site stays the unit of replication, so the correlation between variables at one site is
  respected.
- **Reported with the test:** each group's mean β̂ and between-site SD, and each site's β̂.
- **α.** Scored at 0.05; rates at 0.10 reported.

## Simulation

### Generator

- Sites share one daily calendar. Each record: monthly sampling over 20 years unless stated (the §22 sampler:
  ±10-day jitter, 15% of months missing), y = 0.4 sin(2π t / 365.25) + noise.
- Noise as in §22: variance 0.34, nugget share 0.25, Gaussian; the fractal parts are drawn jointly
  (`simulate_joint_noise`) with each site's own β and the cell's coherence (0 unless stated).
- Each site's true β is μ_g + τ_g z, z standard normal, clipped to 0–1.8, drawn afresh for every dataset.
- Each site is fitted with the measured design. There is no flow in this generator; flow terms enter the mean model
  only and leave the noise estimation unchanged when the design is right.
- Seeds: `zlib.crc32` of "group-persistence " plus the cell label and dataset number.

### Null cells (μ₁ = μ₂), 400 datasets each

| Label | Sites | μ | τ (G1, G2) | Other | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| n5v5, n10v10, n15v15 | 5+5, 10+10, 15+15 | 1.0 | 0.2, 0.2 | | model |
| n5v15 | 5+15 | 1.0 | 0.2, 0.2 | | model |
| mu0.5 | 10+10 | 0.5 | 0.2, 0.2 | | model |
| tau0 | 10+10 | 1.0 | 0, 0 | | model |
| spread | 10+10 | 1.0 | 0.1, 0.3 | unequal spreads | model |
| mixed | 10+10 | 1.0 | 0.2, 0.2 | in each group, half 10 yr and half 20 yr, a quarter quarterly | model |
| coh0.5 | 10+10 | 1.0 | 0.2, 0.2 | coherence 0.5 between all sites | correlated |
| cluster | 10+10 | 1.0 | 0.2, 0.2 | coherence 0.7 within groups, 0.3 between | robustness |
| design | 10+10 | 1.0 | 0.2, 0.2 | G1 all 10 yr quarterly, G2 all 20 yr monthly | robustness |
| t3 | 10+10 | 1.0 | 0.2, 0.2 | nugget from t with 3 df | robustness |

### Power cells, 200 datasets each

5+5, 10+10 and 15+15 sites, τ 0.2, μ₂ = 0.8 and μ₁ = 0.8 + Δ with Δ ∈ {0.2, 0.4, 0.6} (9 cells).

### Scoring rules, fixed now

- **Level, at α = 0.05:** the exact binomial test of a 5% rate at 0.05 / K, K the number of scored cells (model and
  correlated). Model cells fail if too high or too low; correlated cells fail only if too high. Robustness cells are
  reported with the same rule and do not decide.
- **Interval:** the interval for μ₁ − μ₂ fails a cell if its coverage of the true difference is too low by the exact
  binomial test of 95% at 0.05 / K', one-sided, K' the number of model, correlated and power cells.
- **Power** (reported, does not decide): rejection rates, and the Δ detected with 80% power for each group size,
  interpolated and marked so, if reached.

## Real data

The nine Chesapeake development sites, all eight variables (DOC, DO, NH4, NO3, SRP, SSC, TP, TURB), each record
with the flow design, as loaded for §22.

### Groupings, fixed now from the USGS site file (not from any result)

- **size:** drainage area from the NWIS site file. The four largest (Rappahannock 1,595 mi², James 6,252, Potomac
  11,570, Susquehanna 27,100) against the five smallest (Choptank 113, Patuxent 348, Mattaponi 603, Pamunkey 1,078,
  Appomattox 1,342), split at the median.
- **state:** Maryland, DC and Pennsylvania sites (Choptank, Patuxent, Potomac, Susquehanna) against the Virginia sites
  (Rappahannock, Pamunkey, Mattaponi, James, Appomattox): a grouping by geography, where shared weather is most
  likely to differ between groups.

Each grouping has C(9, 4) = 126 relabellings, so the smallest attainable p is 1/126.

### R1: level on the real designs (scored)

400 null datasets on the real sample dates, flows and fitted means. In each, for each variable:
- every record's β is drawn as μ_v + τ_v z, with μ_v and τ_v the variable's regional mean and between-site SD from
  the package's β pooling (`regional`), so β does not depend on the group;
- each record's nugget share and scale are its own REML values at that β;
- the fractal parts are drawn jointly across the sites, with the pairwise annual-mean residual coherence of the
  regional module (pairwise estimates, projected to a valid correlation matrix, clipped to 0–0.9);
- each record is refitted and its β̂ recomputed.

The stratified test (all variables) and each variable's own test are run for both groupings. **Pass:** the
stratified test's false-positive rate lies within 2.5–7.5% for both groupings, and the per-variable tests' pooled
rate does too.

### R2: the observed comparisons (exploratory, not scored)

For both groupings: the stratified test, each variable's test, and the group means of β̂. Large basins storing more
water could be more persistent; that is a hypothesis to look at, not a claim this study can confirm with nine sites.

## Decisions, fixed now

1. **Pass** (every scored simulation cell, level and interval, and R1): the test goes into the package as
   `compare_groups`, with the stratified version.
2. **Fail:** not added; the failure is reported.
3. **No tuning.** The statistic, the permutation counts, α, the grid and the designs are as stated. Anything changed
   after a result is an amendment below, with its reason.

## What this does not claim

- A difference in group means of β, not a difference between any two particular sites.
- Groups sampled very differently, or groups that are also weather regions, are covered only as far as the
  robustness cells show.
- Records with more than 40% censored values are not covered.

## References

- Chung, E. and Romano, J. P. (2013). Exact and asymptotically robust permutation tests. *The Annals of Statistics*
  41, 484–507. doi:10.1214/13-AOS1090.
- Janssen, A. (1997). Studentized permutation tests for non-i.i.d. hypotheses and the generalized Behrens–Fisher
  problem. *Statistics & Probability Letters* 36, 9–21. doi:10.1016/S0167-7152(97)00043-6.

## Amendments

1. **Before the full real-data run: a reader fix, and the observed comparison already seen.** A smoke run of the
   real-data script (4 null datasets) showed that the report read the label "null" as a missing value, as in §22
   amendment 2; the report now reads the rows with that label kept. The same smoke run printed the observed
   comparisons (R2), so they were seen before the full R1 run. R2 is exploratory and decides nothing, and R1 is
   unchanged by it. A detail the protocol left open, fixed here: in the stratified test a variable contributes to a
   relabelling only if that relabelling leaves at least 2 sites with records in each group.
2. **After the simulation result: outcome, decision, and R1 stopped.** The test of equal group means held its level
   in every scored null cell (3.3–7.5% at 5%) and its interval covered 92.5–97% there, but the interval for μ₁ − μ₂
   failed the coverage rule in two power cells (10+10 and 15+15 sites, Δ = 0.4: 84.5% and 89.0%;
   `group_persistence_output.txt`). By decision 2 the test is not added. The full R1 run had been started; it was
   stopped before any result was written, because the simulation had fixed the decision and R1 could not change it
   (a choice made after seeing the simulation result). Found afterwards and not tested: β̂ is not equally accurate at
   every β. Its group means were about 0.05 high at β 1.2 and 0.04–0.08 low at β 0.5–0.8, so differences between
   groups were overstated by about 0.1 and the interval was off-centre once it was narrow. The null test does not
   need β̂ to be unbiased, only exchangeable under H0, which is why it held. Two robustness cells failed as
   anticipated: weather shared more within groups than between them (13.5% at 5%), and groups sampled differently
   (19.5%; β̂ at 10-year quarterly sites was 0.15 low). `_group_difference` stays private, only to reproduce this
   study.
