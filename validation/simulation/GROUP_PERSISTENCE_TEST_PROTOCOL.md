# Is one group of sites more persistent than another? A test on a common design — protocol

Written before any code or result of this study. It follows the group study of
[GROUP_PERSISTENCE_PROTOCOL.md](GROUP_PERSISTENCE_PROTOCOL.md) (stage 1), whose results it was written after.

## Why a second study, and what it changes

Stage 1 tested whether two groups of sites differ in mean persistence (β) with a studentised permutation test, and
gave an interval for the size of the difference. Its results (`group_persistence_output.txt`, amendment 2 there):

- the **test** held its level in every scored null cell (3.3–7.5% at 5%), and had useful power (a difference of
  0.36 in mean β found with 80% power with 10 sites per group);
- the **interval** under-covered in two power cells (84.5%, 89.0%), because β̂ is not equally accurate at every β,
  so the size of a difference comes out too large;
- **groups sampled differently** made the test liberal (19.5% at 5%: β̂ at 10-year quarterly sites was 0.15 low),
  and so did **weather shared more within groups than between** (13.5%).

This study makes two changes, each for a reason given here before any code or result:

1. **The test only, no interval.** The test's validity needs the sites' β̂ to be exchangeable between the groups
   when the groups do not differ, not to be unbiased; the interval needed unbiasedness and failed. So this study
   asks only "do the groups differ, and which is higher?", and reports no size for the difference.
2. **Every site is put on a common design before β is estimated,** so groups cannot differ in how they were sampled.
   β̂'s distribution depends on record length and sampling rate (stage 1, cell design). If every record covers the
   same calendar years and is thinned to the same sampling grid, design no longer differs systematically between
   the groups, and exchangeability under the null is restored by construction. It is built into the method, so the
   user does not have to judge whether groups are "sampled alike".

**Alternative considered and not chosen:** correcting each site's β̂ for its bias with a parametric bootstrap at its
own design. It would keep all the data and might also rescue the interval, but the bias depends on the unknown β
and nugget, so the correction is itself an estimate that would need its own validation. Putting sites on a common
design estimates nothing.

**The cost:** records are cut to the years all sites share and thinned to the coarsest site's grid, which removes
data. The power cells measure this cost.

Shared weather within groups is not removed by this design. It stays a stated condition of use, checked by the
robustness cell cluster and, on the real geography, by the state grouping of R1.

## The test

### Common design

For a comparison of K₁ + K₂ sites (for one variable):

- **Common period:** the calendar years in which every site has at least one sample. Fewer than `min_years`
  (documented argument, default 10, the same rule as `compare_sites` for trends) is an error that names the sites
  that limit it. Samples outside the common period are dropped.
- **Sampling grid:** calendar cells that tile the year, with `per_year` ∈ (24, 12, 6, 4, 3, 2, 1) cells a year
  (half-months, months, two months, quarters, four months, half-years, years; a documented argument). Each site's
  own grid is the one whose cell length (365.25 / per_year days) is nearest, on the log scale, to the site's median
  interval between samples in the common period. The common grid is the coarsest of the sites' grids. Half-months
  is the finest: sampling closer than about two weeks adds little about persistence at the scale of years, which β
  describes, and the real records here are sampled about twice a month.
- **Thinning:** in each cell of the common grid, each site keeps the one sample closest in time to the cell's
  midpoint (ties: the earlier). Cells with no sample stay empty. The choice uses dates only, never values, so it
  cannot select on concentration (storm samples are kept or dropped by date alone).

### Estimate and statistic

- **Each site's β̂:** the posterior median that `FractalEngine.fit` reports, fitted to the thinned record with the
  site's design as in stage 1 (the §22 flow design when it has flow, otherwise intercept, 2 harmonics, linear time).
- **Statistic:** Welch's t on the sites' β̂, T = (mean₁ − mean₂) / √(s₁²/K₁ + s₂²/K₂).
- **Null distribution:** all C(K₁ + K₂, K₁) relabellings when there are at most 20,000, otherwise the observed
  labelling plus 9,999 random ones (both documented arguments). p = #{|T_π| ≥ |T|} / N, two-sided, the observed
  labelling counted. Exact when the groups' β̂ have the same distribution; with equal means and different spreads,
  asymptotically valid because the statistic is studentised (Janssen 1997; Chung and Romano 2013).
- **Several variables at the same sites:** the sum over variables of Welch's t, each variable on its own common
  design. Each relabelling relabels sites, the same for every variable. A variable contributes to a relabelling only
  if it leaves at least 2 sites with records in each group (as stage 1, amendment 1).
- **Reported:** p, which group has the higher mean β̂, the common period and grid used for each variable, and each
  site's β̂ on the common design. **No interval and no size of the difference**, with the reason (stage 1).
- **α:** scored at 0.05; rates at 0.10 reported.

## Simulation

### Generator

As in stage 1, except where stated: monthly sampling (the §22 sampler: ±10-day jitter, 15% of months missing) over 20
years, y = 0.4 sin(2π t / 365.25) + noise; noise variance 0.34, nugget share 0.25, Gaussian; fractal parts drawn
jointly (`simulate_joint_noise`) with each site's own β and the cell's coherence; true site β = μ_g + τ_g z, clipped
to 0–1.8, drawn afresh for every dataset; measured design. Records shorter than 20 years end at the same date as the
others. Seeds: `zlib.crc32` of "group-persistence-test " plus the cell label and dataset number, so no dataset of
stage 1 is reused.

Not varied, with the reason: the noise scale. β̂ does not depend on it (σ² is profiled out), so groups differing only
in noise variance are already covered.

### Null cells (μ₁ = μ₂), 400 datasets each

| Label | Sites | μ | τ (G1, G2) | Other | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| n5v5, n10v10, n15v15 | 5+5, 10+10, 15+15 | 1.0 | 0.2, 0.2 | | model |
| n5v15 | 5+15 | 1.0 | 0.2, 0.2 | | model |
| mu0.5 | 10+10 | 0.5 | 0.2, 0.2 | | model |
| tau0 | 10+10 | 1.0 | 0, 0 | | model |
| spread | 10+10 | 1.0 | 0.1, 0.3 | unequal spreads | model |
| mixed | 10+10 | 1.0 | 0.2, 0.2 | in each group, half 10 yr and half 20 yr, a quarter quarterly | model |
| design | 10+10 | 1.0 | 0.2, 0.2 | G1 all 10 yr quarterly, G2 all 20 yr monthly (failed in stage 1) | model |
| nugget | 10+10 | 1.0 | 0.2, 0.2 | nugget share 0.1 in G1, 0.5 in G2 (bracketing 0.25) | model |
| coh0.5 | 10+10 | 1.0 | 0.2, 0.2 | coherence 0.5 between all sites | correlated |
| cluster | 10+10 | 1.0 | 0.2, 0.2 | coherence 0.7 within groups, 0.3 between | robustness |
| t3 | 10+10 | 1.0 | 0.2, 0.2 | nugget from t with 3 df | robustness |

The design cell is now a model cell: the common design is meant to remove exactly that failure. The nugget cell is
new: real groups (large against small rivers) can differ in how much short-term noise they carry, and a test of
equal persistence must not reject because of it.

### Power cells, 200 datasets each (reported, not deciding)

- 5+5, 10+10 and 15+15 sites, τ 0.2, μ₂ = 0.8 and μ₁ = 0.8 + Δ, Δ ∈ {0.2, 0.4, 0.6} (9 cells; all 20-yr monthly, so
  the common design changes nothing and these compare directly with stage 1).
- The cost of the common design: 10+10 and 15+15 sites, Δ = 0.4, with the mixed designs of cell mixed (2 cells).

### Scoring rules, fixed now

- **Level, at α = 0.05:** the exact binomial test of a 5% rate at 0.05 / K, K = 11 scored cells (10 model,
  1 correlated). Model cells fail if too high or too low; the correlated cell fails only if too high. Robustness
  cells are reported with the same rule and do not decide.
- **Power** (reported): rejection rates, and the Δ found with 80% power for each group size, interpolated and marked
  so, if reached.

## Real data

The nine Chesapeake development sites and their eight variables, with the flow design, as in stage 1. Design facts
looked at before writing this (no result of any test): every variable has 15–31 calendar years sampled at all its
sites; the sites' median intervals between samples are 7–20 days, so the common grid will be half-months for most
variables.

Groupings unchanged from stage 1: **size** (the four largest drainage areas against the five smallest) and
**state** (Maryland, DC and Pennsylvania against Virginia).

### R1: level on the real designs (scored)

The stage 1 generator, now with the common design applied to each simulated record before it is refitted: 400 null
datasets on the real sample dates, flows and fitted means; in each, each variable's β drawn as μ_v + τ_v z from the
regional β pooling (independent of the group); each record's nugget share and scale its own REML values at that β;
fractal parts drawn jointly with the pairwise residual coherence of the regional module (projected to a valid
correlation matrix, clipped to 0–0.9). The full record is simulated, then thinned, then fitted, as a user's record
would be. Seeds: "group-persistence-test null " plus the dataset number. Only 4 null datasets of stage 1's R1 were
ever run (a smoke run), on other seeds and without the common design.

**Pass:** the stratified test's false-positive rate lies within 2.5–7.5% for both groupings, and the per-variable
tests' pooled rate does too.

### R2: the observed comparisons (exploratory, not scored)

Both groupings, stratified and per variable, on the common design. Stage 1's smoke run printed the observed
comparisons without the common design (state grouping p = 0.008), so these are not unseen; R2 decides nothing.

## Decisions, fixed now

1. **Pass** (every scored simulation cell and R1): the test goes into the package as `compare_groups`, with the
   common design built in, the stratified version, and no interval. Docs state the conditions: groups that are not
   also separate weather regions (as far as the cluster cell and R1 show), records with no more than 40% censored
   values, and that it says whether and which way the groups differ, not by how much.
2. **Fail:** not added; the failure is reported.
3. **No tuning.** The common-design rules, the statistic, the permutation counts, α and the cells are as stated.
   Anything changed after a result is an amendment below, with its reason.

## What this does not claim

- A difference in the groups' mean persistence, on the years and grid they share. Not the size of the difference,
  and not a difference between any two particular sites.
- A difference found could come from persistence or from how β̂ responds to something else that differs between the
  groups and is not in the cells (the nugget cell covers one such thing).
- Groups that are also weather regions are covered only as far as the cluster cell and R1's state grouping show.

## References

- Chung, E. and Romano, J. P. (2013). Exact and asymptotically robust permutation tests. *The Annals of Statistics*
  41, 484–507. doi:10.1214/13-AOS1090.
- Janssen, A. (1997). Studentized permutation tests for non-i.i.d. hypotheses and the generalized Behrens–Fisher
  problem. *Statistics & Probability Letters* 36, 9–21. doi:10.1016/S0167-7152(97)00043-6.

## Amendments

1. **Before any full run: R1 one variable at a time, so seeds carry the variable.** A smoke run of R1 ran out of
   memory: holding the full-record engines of all 70 records and their common-design engines at once needs about
   twice the machine's 16 GB. R1 now runs one variable at a time and keeps only what the generator needs from each
   full-record fit (its likelihood grid, scales and fitted mean). Each null dataset's seed is therefore
   "group-persistence-test null " plus the dataset number and the variable. The generator, the common design, the
   tests and the scoring are unchanged; variables were drawn independently before as well. The smoke run (4
   datasets) also showed the common design chosen for the real records: half-months for every variable, 15–31
   shared years, 61–75% of samples kept. Its observed comparisons (R2) were not looked at.
2. **During the simulation, before its rates were looked at: datasets the method refuses.** The run stopped on a
   dataset whose sites shared only 9 sampled calendar years: in the cells with 10-year quarterly records, a site
   occasionally misses all four quarters of a year (each quarter is missing with probability 0.15), and the
   common-design rule then refuses, as it should with fewer than `min_years`. A user would get that refusal as an
   error, not a result, so such datasets are recorded as not computable: rates are over the computable datasets,
   and the number refused is reported for each cell. By then R1 had finished; its result had been seen (see 3).
3. **Outcome and decision.** Failed twice, independently (`group_persistence_test_output.txt`), so by decision 2 the
   test is not added.
   - **R1 failed** on the state grouping: the stratified test rejected 8.5% of 400 null datasets (34; 95% CI
     6.1–11.6%), outside 2.5–7.5%. The size grouping passed (2.8%), and so did the per-variable tests pooled (5.2%).
     R1 finished first, while the simulation was still running; the simulation was run to the end anyway, so that
     every pre-specified result is reported.
   - **The nugget cell failed:** 36% false positives at 5%. At equal true β (1.0), β̂ averaged 1.10 at sites with a
     10% nugget share and 0.86 at sites with 50% (1.03 at 25%). β̂ responds to how much of the variance is
     short-term noise as well as to persistence, so groups that differ in noise share differ in β̂. This is within
     the "about ±0.2" bias of β̂ already reported (docs/validation.md §3, verdict test), and enough to decide a group
     comparison.
   - **What worked:** the common design removed the design failure of stage 1 (cell design 2.6%, stage 1 19.5%;
     mixed 4.7%); every other scored cell passed (2.6–6.5%). Power on 20-year monthly records: 80% at a difference
     in mean β of 0.57, 0.37 and 0.30 with 5, 10 and 15 sites per group (interpolated). The common design's cost:
     with mixed designs (cut to 10 years, quarterly), power at Δ = 0.4 fell from 0.88 to 0.41 (10+10 sites) and from
     1.00 to 0.56 (15+15). The robustness cell cluster failed as in stage 1 (12.2%). Refused as not computable:
     12–14 of 400 datasets in the cells with 10-year quarterly records, 4–11 of 200 in the mixed power cells.
   - **Diagnostic after the result (not tested):** in the real records, the residual coherence between sites (the
     generator's own estimate) averaged 0.45 within the state groups and 0.27 between them; for the size groups,
     0.37 and 0.34. The variables with the largest gap had the highest rates (DO 11.7%, DOC 8.3%, TP 8.0%). This is
     the shared-weather failure the protocol anticipated, now on real geography.
   - `_common_design` and the `interval=False` option stay private, to reproduce this study. No third stage is
     proposed: both failures come from what β̂ and the sites share, not from the test, and neither has a fix
     justified in advance.
