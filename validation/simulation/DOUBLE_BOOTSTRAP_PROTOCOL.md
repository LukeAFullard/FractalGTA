# The full double bootstrap for the trend test's level — protocol

Written before any code or result of this study.

## Why

The trend test is close to its level but not at it. In the calibration map (docs/validation.md §2,
[GLS_CALIBRATION_PROTOCOL.md](GLS_CALIBRATION_PROTOCOL.md), `gls_calibration_output.txt`) it runs at 6.5% pooled over
25 cells of β and record length, and two cells are beyond chance: β 1.5 at 20 years (9.2%) and β 1.75 at 10 years
(10.0%). The seasonality study found 9.8% at β 1.5 and 20 years again. The cause is known. The null is simulated at
the record's own estimate of β, and when β is read too low the null has too little long-period variance: rejection is
10–21% in the lowest third of β̂ − β and about 0% in the highest. "Calibrated" in the README claims more than this.

## What was tried before, and why this is different

The same calibration study tried the **fast** double bootstrap (Davidson and MacKinnon 2007). It was worse than the
default: 11 of 25 cells beyond chance, all liberal, up to 12.5%. The fast version draws one second-level sample per
first-level one and assumes that the test statistic is independent of the second-level noise parameters. Here they
are strongly dependent, as the mechanism above shows: a record whose β is read low is also the record whose |t| is
large against its null. That is a reason, stated now, for the fast version's failure.

The **full** double bootstrap (Beran 1987, 1988) does not need that assumption. It estimates, by simulation from the
fitted model, how the bootstrap p-value is distributed when the truth is the fitted model, and maps the observed
p-value through that distribution. If the bootstrap test's level error changes smoothly with the noise parameters,
this removes its leading part. The calibration map suggests that it does change smoothly: from 4.4% at β 1.0 to
8.2% at β 1.75, pooled over lengths.

**What could stop it working, said before running:**
- **Rough level error.** The level error is not a smooth function everywhere: the β grid ends at 2.0 and the nugget
  share is capped at 0.8, so near those bounds (β 1.75) the correction may be poor.
- **A conditional problem treated unconditionally.** The excess comes from which records get β read low. The double
  bootstrap corrects the average rate at the fitted parameters, not that conditional effect. It can fix the rate per
  cell while leaving individual records' p-values only partly corrected.
- **Monte Carlo noise.** With a finite inner bootstrap, the inner p-values are themselves noisy, which blurs the
  correction (Booth and Hall 1994 analyse the Monte Carlo error of the iterated bootstrap).
- **Cost.** Each outer replicate needs its own inner bootstrap. At the sizes below a monthly record of 10–30 years
  takes about 8–26 seconds, against under half a second now.

## The method

For a record, with the package's test as it is (`signal_test`, null = "h1", statistic the BMA t):
1. **First level.** The observed |t| and the B₁ = 199 first-level replicates t*_b, simulated at the H1 fit, as now.
   The default p-value is p̂ = (1 + #{|t*_b| ≥ |t|}) / (B₁ + 1).
2. **Second level.** For each first-level replicate b: refit H1 on it, read its fit as the package reads any fit
   (the grid optimum of β, nugget and scale), simulate B₂ = 99 second-level replicates there, and compute that
   replicate's own bootstrap p-value p*_b = (1 + #{|t**_bj| ≥ |t*_b|}) / (B₂ + 1).
3. **Double bootstrap p-value.** p_DB = (1 + #{p*_b ≤ p̂}) / (B₁ + 1).

B₁ is the size used throughout the validation. B₂ = 99 is fixed now from the timing above, the smallest size that
gives the inner p-values steps of 0.01.

## Simulation

The calibration map's generator, unchanged: `sen_slope.make` family G (daily 1/f^β at SD 0.15, a Gaussian nugget of
20% of the noise variance, an annual season), monthly grabs on day 15 ± 0–5, design intercept + two harmonics + trend.
Fresh seeds: "double-bootstrap " plus the cell and record. On each record both the default and the double bootstrap
are computed, the double bootstrap reusing the default's first-level replicates.

**Null cells**, 400 records each: β ∈ {0.5, 1.0, 1.5, 1.75} × {10, 20} years. This takes both cells that were beyond
chance (β 1.5 at 20 years, β 1.75 at 10 years), the calibrated reference (β 1.0), and low persistence, within a few
hours of computing. The other 17 cells of the map are not rerun.

**Power cell**, 300 records: β 1.0, 20 years, at θ₈₀ (the trend at which GLS with the true covariance has 80% power at
α = 0.05, from 50 pilot designs of the same generator), size adjustment from the β 1.0, 20-year null cell.

### Scoring, fixed now

- **Level of the double bootstrap:** in each of the 8 null cells, the exact binomial test of a 5% rate at 0.05 / 8,
  two-sided. Pass: no cell fails.
- **The default** is scored by the same rule and reported, as a fresh check of the map.
- **Cost:** size-adjusted power of the double bootstrap minus the default in the power cell, with a 95% interval from
  2,000 paired resamples. The raw power is reported too: where the default is liberal, the raw power of a corrected
  test must fall.
- **Runtime:** seconds per test for monthly records of 10, 20 and 30 years, and for a record of about 1,000 dates.

## Real data, only if the simulation passes

**R1: placebo test on the LAWA North Island records.** The 603 records of the LAWA placebo test, the flow- and storage-
adjusted model, B₁ = 199, B₂ = 99. To fit the cost (about 10 seconds per placebo), each record gets three placebos,
one per placebo persistence b = 0.5, 1.0, 1.5, instead of the usual twelve. New seeds ("double-bootstrap placebo "
plus the record). The default is computed on the same placebos. **Pass:** the double bootstrap's false-positive rate is
at most 7.5% with a 95% interval (resampling whole records) that includes 5%, the criterion of every placebo test in
this package.

If the simulation fails, R1 is not run: the decision would not change.

## Decisions, fixed now

1. **Pass** (no null cell fails, and R1 passes): the double bootstrap goes into the package as an option,
   `signal_test(..., double_bootstrap=True)` with `B_inner` a documented argument, recommended where a record's
   p-value matters near the threshold. It is not made the default here: it costs about fifty times the time. Making it
   a default would be a separate decision.
2. **Fail:** not added. The level error stays documented, and the README's "calibrated" is reworded to say what the
   evidence shows: close to the level, slightly liberal at some persistence levels and record lengths.
3. Whatever happens, the README's wording is checked against the result.
4. **No tuning.** B₁, B₂, the cells and the rules are as stated. Anything decided after a result is an amendment
   below, with its reason.

## What this does not claim

- Misspecified noise. The double bootstrap corrects level error that comes from estimating the parameters of the
  right model, not from the wrong model. The spectrum that steepens at long periods (§12) is out of reach, as is the
  two-pool noise, which the robust option handles.
- The 17 cells of the map not rerun here, records with non-detects, and the flow-adjusted designs beyond R1.

## References

- Beran, R. (1987). Prepivoting to reduce level error of confidence sets. *Biometrika* 74, 457–468.
  doi:10.1093/biomet/74.3.457.
- Beran, R. (1988). Prepivoting test statistics: a bootstrap view of asymptotic refinements. *Journal of the American
  Statistical Association* 83, 687–697. doi:10.1080/01621459.1988.10478649.
- Booth, J. G. and Hall, P. (1994). Monte Carlo approximation and the iterated bootstrap. *Biometrika* 81, 331–340.
  doi:10.1093/biomet/81.2.331.
- Davidson, R. and MacKinnon, J. G. (2007). Improving the reliability of bootstrap tests with the fast double
  bootstrap. *Computational Statistics & Data Analysis* 51, 3259–3281. doi:10.1016/j.csda.2006.04.001.

## Result (31 December 2026): fails; not added

`double_bootstrap_output.txt`, rows in `double_bootstrap_rows.csv`.

| cell | default | double bootstrap |
| :--- | :---: | :---: |
| β 0.5, 10 yr | 6.2% | 6.0% |
| β 0.5, 20 yr | 8.5% (fails) | 8.0% |
| β 1.0, 10 yr | 5.2% | 6.0% |
| β 1.0, 20 yr | 4.8% | 5.5% |
| β 1.5, 10 yr | 6.5% | 7.7% |
| β 1.5, 20 yr | 7.7% | 7.7% |
| β 1.75, 10 yr | 9.0% (fails) | 8.3% (fails) |
| β 1.75, 20 yr | 11.5% (fails) | 10.0% (fails) |

- **Level:** the double bootstrap fails in 2 of 8 cells (binomial p 0.0055 and < 0.0001, against 0.0063). The
  simulation fails, so R1 was not run (decision rule above).
- **Pooled** over the 3,200 trend-free records: 7.4% for both.
- **Why:** the risk named in advance under "a conditional problem treated unconditionally". The rejections are in
  the lowest third of β̂ (11–25% in every cell, for both methods) and the double bootstrap leaves that unchanged.
- **Cost:** size-adjusted power −3.3 points (−11.0 to +2.7) in the β 1.0, 20-year power cell; raw power 53.7% for
  both. Median CPU per test 16.9 s against 0.18 s.
- **Runtime** (timing check): 8.8, 21.1 and 29.0 s for monthly records of 10, 20 and 30 years and 136 s for a
  weekly 20-year record (1,040 dates): 80–120 times the default, more than the "about fifty times" estimated above.
- **Decision 2 applied:** not added. The README's "calibrated" is reworded, and `docs/validation.md` §2 carries the
  result. The default's own rates on these fresh seeds (7.4% pooled; 3 cells beyond chance) are reported beside it.

## Amendments

None.
