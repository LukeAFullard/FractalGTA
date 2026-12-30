# Borrowing persistence from other sites in the trend test — protocol

Written before any code or result of this study.

## Why

The power-ceiling measurement ([POWER_CEILING_PROTOCOL.md](POWER_CEILING_PROTOCOL.md), docs/validation.md §2) found
that knowing a site's β would raise the trend test's size-adjusted power by 18–24 points in every cell tested, at the
trend the best possible test finds 80% of the time. A single record's β̂ is off by 0.19–0.31. In the Chesapeake
regional pools the between-site SD of true β is 0.04–0.15 for six of eight variables. On the LAWA North Island
records β is about 0.7–0.95 in every region (validation/nz/LAWA_RESULTS.md §1). So other sites measuring the same
variable in the same region know a good deal about a site's β.

## The method, from theory

**Hierarchical model.** Sites j = 1…K in a group (same variable, same region) have persistence β_j drawn from
N(μ, τ²). The site's own record gives a likelihood for β_j; the other sites give information about μ and τ, and so
about β_j. This is parametric empirical Bayes (Morris 1983), done here with the hyperparameters integrated out
rather than plugged in, because groups can be small.

**For a site i:**

1. **Each other site's β likelihood.** L_j(β) = log Σ_η exp(ℓ_j(β, η) + log w(η)) on the package's β grid, from
   the REML likelihood of site j's own record under its own design, with its trend column in the mean model as a
   nuisance (so a trend at site j is not read as persistence). w(η) is the package's nugget prior. Site i's own
   record is left out (leave-one-out), so its data are not counted twice.
2. **Hyperposterior.** p(μ, τ | others) ∝ Π_{j≠i} Σ_β exp(L_j(β)) N(β; μ, τ²), with μ flat over the β grid's range
   and τ uniform on (0, 1]. A uniform prior on τ is the recommended weakly informative choice for a group-level SD
   with few groups (Gelman 2006); a log-uniform one would pile mass at τ = 0 and over-shrink. The upper end 1 is the
   end of the package's existing pooling grid (`regional._beta_pool`), far beyond any between-site SD seen. The
   normal is normalised on the β grid, as in `_beta_pool`.
3. **Prior for site i.** The predictive π_i(β) = Σ_{μ,τ} p(μ, τ | others) N(β; μ, τ²) on the grid. With few other
   sites or a wide spread, p(τ) stays wide and π_i is wide, so the method borrows little by construction; no
   minimum group size or threshold is needed.
4. **The trend test with the prior.** `signal_test` as now, with π_i as the prior weight of each β grid value
   (the engine's `log_w_shape`):
   - the statistic is the posterior-averaged GLS t (BMA), now averaging over β under π_i;
   - the null is simulated at the H1 fit read under the prior: β = the posterior median of site i's β given its own
     likelihood and π_i; η and σ² the REML values at that β;
   - every bootstrap replicate is refitted with the same π_i (the other sites' data are fixed, as they are in use).
5. **Reported:** the site's own β̂ and its β under the prior, and the number of other sites used.

**What can go wrong, said before running:**
- **A site that differs from its group.** Shrinkage pulls its β toward the group. A site more persistent than its
  group gets too little long-period variance in its null, and the test becomes liberal; the package's test is
  already liberal when β is underestimated (§2: 10–21% in the lowest third of β̂ − β). A site less persistent than
  its group becomes conservative, which loses power but makes no false claims.
- **Nugget shares that differ between sites.** β̂ responds to the nugget share (§22: 1.10 against 0.86 at true β 1.0
  for 10% against 50%). Borrowing from sites with a different nugget share could mislead.
- **Shared weather.** The other sites' noise can be correlated with the site's own, so the prior is not independent
  of the record being tested.
- **Small groups.** The hyperposterior is wide, so little is borrowed; the power gain may vanish.

## Simulation

### Generator

- A group of K sites. Site 0 is the tested site; sites 1…K−1 supply the prior. Each record: monthly sampling with
  the §22 sampler (±10-day jitter, 15% of months missing) over 20 years unless stated; mean model intercept and two
  seasonal harmonics; the trend column is centred years.
- True β_j = μ + τ z_j, z standard normal, clipped to 0–1.8 (as the group studies), drawn afresh per dataset, unless
  the cell fixes site 0's β.
- Noise: `simulate_joint_noise` with the cell's coherence matrix (identity unless stated), each site's own β, and a
  nugget share of 25% of the contrast-space variance unless stated.
- Site 0 is tested by the package's test (C) and by the test with the borrowed prior (BR), on the same record. Power
  cells also run C with β known (O2) as the reference, as in the power-ceiling study.
- Seeds: `zlib.crc32` of "beta-borrowing " plus the cell label and dataset number; no dataset of any earlier study is
  reused.

### Null cells (no trend at site 0), 400 datasets each

| Label | K | μ | τ | Other | Scored |
| :--- | :--- | :--- | :--- | :--- | :--- |
| typical | 10 | 1.0 | 0.1 | | model, two-sided |
| k5, k20 | 5, 20 | 1.0 | 0.1 | | model, two-sided |
| mu0.5, mu1.5 | 10 | 0.5, 1.5 | 0.1 | | model, two-sided |
| tau0 | 10 | 1.0 | 0 | | model, two-sided |
| tau0.3 | 10 | 1.0 | 0.3 | | model, two-sided |
| short | 10 | 1.0 | 0.1 | site 0 has 10 years, the others 20 | model, two-sided |
| long | 10 | 1.0 | 0.1 | site 0 has 20 years, the others 10 | model, two-sided |
| above | 10 | 1.0 | 0.1 | site 0's β = μ + 0.2 (2 τ above its group) | departure, too high only |
| below | 10 | 1.0 | 0.1 | site 0's β = μ − 0.2 | departure, too high only |
| nug-high | 10 | 1.0 | 0.1 | site 0's nugget share 50%, the others 10% | departure, too high only |
| nug-low | 10 | 1.0 | 0.1 | site 0's nugget share 10%, the others 50% | departure, too high only |
| coh0.5 | 10 | 1.0 | 0.1 | coherence 0.5 between all sites | correlated, too high only |
| far-above | 10 | 1.0 | 0.1 | site 0's β = μ + 0.4 (4 τ) | robustness, reported |
| t3 | 10 | 1.0 | 0.1 | nugget from t with 3 df | robustness, reported |

Departure cells are scored "too high only": a test that is conservative there makes no false claims. The far-above
cell is beyond what a regional prior should be expected to absorb; it shows how fast the level degrades.

### Power cells, 300 datasets each

θ₈₀ (the trend at which GLS with the true covariance has 80% power at α = 0.05, from 50 pilot designs, as in the
power-ceiling study) at site 0; K = 10, τ = 0.1, μ ∈ {0.5, 1.0, 1.5}; and K = 5, μ = 1.0. The trend-free records of
the matching null cell set the size adjustment (the power cell for K = 10, μ = 1.0 uses typical; μ 0.5 and 1.5 use
mu0.5 and mu1.5; K = 5 uses k5).

### Scoring rules, fixed now

- **Level (C and BR), α = 0.05:** the exact binomial test of a 5% rate at 0.05 / K_s, K_s the number of scored cells
  (14: 9 model, 4 departure, 1 correlated). Model cells fail if too high or too low; departure and correlated cells fail only if too high. Robustness
  cells are reported with the same rule. C's rates are reported for comparison; only BR's decide.
- **Power:** size-adjusted power of BR, C and O2 (each at the α* giving it 5% false positives in the matching null
  cell), with paired 95% resampling intervals for BR − C.

## Real data

### R1: placebo test on the LAWA North Island records (scored)

The 603 records and the placebo design of the LAWA placebo test (validation/nz/LAWA_RESULTS.md §3): the flow- and
storage-adjusted model (`sponge_drift`), 12 placebos per record (independent daily 1/f^b series, b = 0.5, 1.0, 1.5,
four each), B = 199. New placebo seeds ("beta-borrowing placebo " plus the record), so no placebo of the earlier
test is reused. **Groups:** region × constituent; a record's prior comes from the other records of its group
(leave-one-out), each with its own model including its trend. Records alone in their group get a prior from the
hyperprior only, which is wide. Both C and BR are run on every placebo.

**Pass:** BR's false-positive rate over all placebos is at most 7.5% with a 95% interval (resampling whole records)
that includes 5%, the criterion of the LAWA placebo test. Rates by region, constituent and placebo b are reported.

### R2: placebo test on the Chesapeake records (reported, not scored)

The 9 Chesapeake sites × 8 variables with the same placebo design and groups by variable. These records were looked
at (their between-site spread) before this protocol was written, so they do not decide.

## Decisions, fixed now

1. **Pass** requires all of:
   - every scored simulation cell passes the level rule for BR;
   - in the power cell K = 10, μ = 1.0, BR's size-adjusted power exceeds C's by more than 5 points with the 95%
     interval of the difference above 0 (the margin of every head-to-head in this package; a smaller gain is not
     worth the added assumptions);
   - R1 passes.
   Then borrowing goes into the package as an option: `signal_test(..., beta_prior=)` and a helper that builds the
   leave-one-out prior from a group of records, with `site_report` able to use it. The default stays as it is; making
   borrowing the default would be a separate decision.
2. **Fail:** not added; the failure is reported, with which check failed.
3. **No tuning.** The hyperprior, the leave-one-out rule, the null and the cells are as stated. Anything changed after
   a result is an amendment below, with its reason.

## What this does not claim

- That a site's β is its group's: the prior is a weight, and a record with strong evidence of its own keeps it.
- That groups other than region × constituent (or the simulated exchangeable groups) are suitable.
- Records with more than 40% non-detects, and the noise shapes outside the model that no test can tell from a trend
  (§12), are not covered.

## References

- Gelman, A. (2006). Prior distributions for variance parameters in hierarchical models. *Bayesian Analysis* 1,
  515–534. doi:10.1214/06-BA117A.
- Morris, C. N. (1983). Parametric empirical Bayes inference: theory and applications. *Journal of the American
  Statistical Association* 78, 47–55. doi:10.1080/01621459.1983.10477920.

## Implementation notes (written before any full run; only a 4-dataset smoke run had been seen)

These fill in details the text above leaves open; none changes a rule.

- **Grids.** The hyperposterior uses μ on a grid of half the β step over the β grid's range, and τ on 100 equal
  steps of 0.01 up to 1 (`BORROW_TAU_N`, `BORROW_TAU_MAX`).
- **Null under the prior.** η is the grid nugget with the highest likelihood at the posterior-median β, and σ² its
  profiled value, as the package's own fit reads them.
- **O2** (β known) is run in the power cells and in the null cells that set their size adjustment.
- **θ₈₀** is computed at β = μ with the 25% nugget share and site 0's design.
- **Diagnostic, not scored:** BR0, the BR procedure with a flat prior, in the typical and the K = 10, μ = 1.0 power
  cells. It separates the effect of the prior from that of reading the null at the posterior median.
- **R1 groups.** The other records of a group are all LAWA records of that region and constituent that qualify for the
  regional pools (validation/nz/lawa_regions.py `pool`), whether or not they are among the 603 placebo records, each
  with the flow- and storage-adjusted design plus its own trend. The tested record itself is always left out.

## Result

**Failed: not added** (decision 2). Two of the three checks failed.

| Check | Result | Criterion |
| :--- | :--- | :--- |
| Level, 14 scored simulation cells | fails in `short`: 8.7%, binomial p = 0.0017 | p ≥ 0.05 / 14 = 0.0036 in every cell |
| Power gain, K = 10, μ = 1.0 | +6.0 points, 95% interval −0.3 to +24.3 | > 5 points with the interval above 0 |
| R1, 603 LAWA placebo records | 5.1% (4.5–5.6%) | at most 7.5%, interval includes 5% |

Outputs: `beta_borrowing_output.txt` and `beta_borrowing_rows.csv` (simulation),
validation/nz/lawa/beta_borrowing_placebo_output.txt and `_rows.csv` (R1), validation/usgs/
beta_borrowing_placebo_output.txt (R2, reported). Write-up: docs/validation.md §2, "Borrowing persistence from other
sites: tested and not added".

Because the method failed, the code that was added to the package for this study (`signal_test(beta_prior=)`,
`regional.beta_profile`, `regional.borrowed_beta_prior`) was moved, unchanged, to `borrowing.py` in this folder, and
the package was restored to its state before the study. The moved code gives identical p-values and β to the package
version on three datasets, and reproduces the stored row of a fourth.

## Amendments

None.
