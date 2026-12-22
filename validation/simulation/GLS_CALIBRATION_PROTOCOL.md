# Level of the GLS trend test at high persistence — protocol

Written before any code or result of this study. It concerns `signal_test`, the package's default trend test.

## Why

**The finding.** In the simulation of the Sen-slope revision (sen_slope_revision_output.txt; 300 trend-free
records per cell, B = 199), `signal_test` rejected 10.3% of records at α = 0.05 for β = 1.5 with 20-year records
(measured design), and 9.3% with the flow design. Against 5%, the first is beyond chance: exact binomial p = 0.0001,
below the Bonferroni level 0.05/60 across that run's 60 cell × method rates. The Sen tests share its construction
and failed in the same cells (9.7–11.3%).

**The conflict.** docs/validation.md §2 reports 6.0% at β = 1.5 for 25-year records (300 records, B = 199). The
two rates differ by about two standard errors, so chance cannot be excluded for the gap between the runs. The
dependence on record length is unknown.

**Not the simulator.** In the Gaussian cells, `simulate_daily` draws exactly the model's covariance: the same
1/f^β spectrum on the same 65,536-day outer grid that `FractalEngine` uses, plus a Gaussian nugget, as the model
assumes. An excess there is a property of the test, or chance.

**A likely mechanism (to be tested, not assumed).** `signal_test` is a parametric bootstrap-t: replicates are
simulated at the fitted (β, η, σ²) and refitted. Its level error comes from the dependence of the t statistic's
null distribution on the true parameters. That error shrinks with the information about β, which is small when β
is large: few independent long periods. If the tails of t grow with β, records whose β is underestimated get too
narrow a null and reject too often. The stage-1 Sen test failed by the same route in a cruder form
(sen_slope_diagnosis_output.txt).

**Standard remedies, with theory and no tuning constant:**
- **The fast double bootstrap** (FDB; Davidson and MacKinnon 2007), an approximation to the double bootstrap
  (prepivoting; Beran 1987, 1988). Each first-level replicate gets one second-level replicate, simulated at that
  replicate's own refitted parameters and refitted. The second-level statistics measure how far the first-level
  null moves when the parameters are estimated, and the p-value is corrected accordingly. Cost about twice the
  current test.
- **Posterior-predictive null** (`null="h1post"`, already in the package). The noise parameters of each replicate
  are drawn from the posterior instead of plugged in. It integrates over parameter uncertainty, but it is not
  designed to correct level error; it is included as the existing alternative.

**A lesson for the criteria.** The Sen protocols required every cell's false-positive rate to lie within
2.5–7.5%. With 300 records a cell, that band is about the 95% sampling range of a perfectly calibrated test, so a
perfect test passes all 16 cells only about half the time. Here every cell is judged against its own sampling
error, with a correction for the number of cells.

## D1, diagnosis: map the level

**Records.**
- Exact-model generator: `simulate_daily(β)` scaled to SD 0.15 within the record, plus a Gaussian nugget of 20% of
  the noise variance, and a season (0.10 cos + 0.08 sin, annual). No trend.
- Monthly grabs on day 15 ± U{−5, …, 5}, as the Sen simulations.
- Design: intercept, 2 harmonics, trend.
- Cells: β ∈ {0.5, 1.0, 1.25, 1.5, 1.75} × record length ∈ {10, 15, 20, 25, 30} years, 25 cells. 400 records per
  cell (10,000 in all; the standard error of a 5% rate is 1.1 points).
- Seeds: `zlib.crc32` of "gls-d1 " plus the record label.

**On every record, B = 199 throughout:**
- `default`: `signal_test` as shipped (stat "bma", null "h1").
- `h1post`: `signal_test(null="h1post")`.
- `fdb`: the fast double bootstrap p-value on the default's replicates.
  - For each first-level replicate b, its REML refit (β̂*_b, η̂*_b, σ̂²*_b) with the trend in the design.
  - One second-level replicate drawn at those parameters and refitted, giving |t**_b|.
  - With p1 the default p-value and q the (1 − p1) quantile of |t**|, p_FDB = (1 + #{|t*_b| ≥ q}) / (B + 1).
- Stored: β̂ and η̂ of the fit, for the mechanism checks.

**Rule for a cell.** A method is miscalibrated in a cell if the exact two-sided binomial test of a 5% rate rejects
at 0.05 / 25 (Bonferroni over the 25 cells). This applies in both directions, so too conservative counts as well.
Rates are reported with 95% intervals.

**Mechanism checks** (reported, not decisive):
- rejection rate of `default` by tercile of β̂ − β within each β;
- the null replicates' |t*| 95% quantile against the true one (from the 400 records of the cell).

## Decisions, fixed now

1. **`default` has no miscalibrated cell.**
   - The β = 1.5 excess is not reproduced; it is reported with both runs, and no method changes.
   - docs/validation.md §2 is updated with the D1 map in place of its single-length rows.
2. **`default` has at least one miscalibrated cell.** The problem is confirmed and mapped by β and length.
   - **Candidates.** `fdb` and `h1post` qualify if neither has a miscalibrated cell in D1.
   - **Choice.** If both qualify, `fdb` goes forward, because it is the method designed to correct bootstrap level
     error with estimated nuisance parameters. `h1post` goes forward only if `fdb` does not qualify.
   - **D2, confirmation on fresh data,** written now:
     - simulation with fresh seeds ("gls-d2 "): the D1 cells at 10, 20 and 30 years × β 0.5, 1.0, 1.5, with the
       measured and the flow design (the storm-flow generator of the Sen simulations), and a heavy-tailed (t₃)
       nugget at β = 1.0 (10 and 20 years); 400 records per cell; the same rule;
     - real-data placebo: the placebo test of trend_designs.py (designs raw and flow_drift; 12 placebos per record;
       B = 199) on the USGS development, USGS holdout, first New Zealand and LAWA placebo sets. Each set's
       false-positive rate must lie within 2.5–7.5%. Each set has 900–7,200 tests, so its sampling error is small
       against that band.
   - **The candidate passes D2:**
     - it becomes `signal_test`'s default null (the current one stays available as `null="h1"`);
     - the main validation tables that rest on `signal_test` (§2, the placebo tests of §13 and §18) are rerun and
       reported, with the change and its reason in docs/methods.md §4;
     - the Sen test can then be re-examined under a new protocol on fresh data.
   - **No candidate qualifies, or the candidate fails D2:**
     - no method change;
     - docs/validation.md and the limitations state the level error by β and record length from D1;
     - `site_report` gains a caveat for records whose fitted β lies in the miscalibrated region, with the
       region's bounds taken from D1 and stated as such.
3. **Either way, the Sen option is decided separately.** It failed its own protocol (sen_slope_revision_output.txt)
   and stays unmerged and provisional until that decision is made.

## References

- Beran, R. (1987). Prepivoting to reduce level error of confidence sets. *Biometrika* 74, 457–468.
- Beran, R. (1988). Prepivoting test statistics: a bootstrap view of asymptotic refinements. *Journal of the
  American Statistical Association* 83, 687–697.
- Davidson, R. and MacKinnon, J. G. (2007). Improving the reliability of bootstrap tests with the fast double
  bootstrap. *Computational Statistics & Data Analysis* 51, 3259–3281.
