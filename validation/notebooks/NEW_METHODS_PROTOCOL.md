# Protocol: methods not yet compared

Written on 29 December 2026, before any code for these methods and before any result. **Approved on
29 December 2026** with the default answer to each of the four review questions at the end: yes to all four. No result
of any of these methods had been seen. Changes after approval are added at the end, with their date and whether any
result had been seen.

## Why

The literature searches ([literature review](../../docs/literature_review.md)) found trend tests, change-point
tests, load estimators and β estimators in use that the validation had not compared with `fgta_wq`. They are the
methods marked **new** in [INVENTORY.md](INVENTORY.md). This protocol fixes, before any run:
- the software and settings of each method;
- the records each method runs on;
- how it is scored;
- what result would count against `fgta_wq`.

## Rules

These rules carry over from the earlier comparisons
([HEAD_TO_HEAD_PROTOCOL.md](../wrtds/HEAD_TO_HEAD_PROTOCOL.md),
[COMPETITORS_PROTOCOL.md](../competitors/COMPETITORS_PROTOCOL.md)).

- **The records are the existing studies' records, unchanged.** A new method runs on the frozen inputs of the
  study it joins, beside the methods already there. `fgta_wq`'s rows are those of the study's rerun notebooks; it is
  not run again.
  - S02: 300 records per scenario and trend size.
  - R01: the 924 (record, placebo) pairs.
  - S05, S08, S09, R05, N08, W04C, N01 and C01: their own records.
- **Published software, pinned, with its authors' defaults.**
  - R packages come from the CRAN snapshot of 20 December 2026, as in the other notebooks.
  - Packages no longer on CRAN come from the CRAN archive, pinned by version and sha256.
  - USGS packages come from their GitHub repositories, pinned by commit, with their USGS dependencies pinned the
    same way.
  - Python packages come from PyPI, pinned by version.
  - Where a setting is left to the user, the choice is fixed in this protocol.
- **Code written here only where no published implementation exists.** Each such implementation must first pass
  a gate: it must reproduce a published number or a published program's output. A method that fails its gate is
  reported as "not reproduced" and is not compared.
- **Failures:** each method's failures are counted and listed in its row. A comparison with `fgta_wq` uses the
  records where both ran.
- **No changes to `fgta_wq` because of these results.** A change would need its own protocol and a test on fresh
  data.
- **Not applicable is a result.** Where a method's assumptions or its software exclude a study's records, the row
  says so and why. A method is not modified to make it run.

## How every method is given the data

These rules are the same for all methods and keep the comparison like for like.

1. **Season and flow.**
   - **Tests without covariates** (the Mann–Kendall family, the sieve bootstrap, the change-point tests) run on the
     residuals of the study's mean model without its trend term. This is how the existing Seasonal Kendall,
     Hamed–Rao and Hamed 2008 rows were run (`standard_methods.py`). Every test then gets the same adjustment for
     season and flow as `fgta_wq`.
   - **Regression methods** (ARMA errors, fixed-b, Harvey–Leybourne–Taylor, INLA) use the same design columns as
     `fgta_wq` and test the trend (or placebo) coefficient.
   - **Methods whose purpose is the adjustment itself** take the raw record and do it their own way:
     - partial Mann–Kendall, with same-day log flow as the covariate;
     - ESTREND, with its own flow adjustment;
     - SEAWAVE-Q, with its seasonal wave and flow anomalies.
2. **Irregular sampling.**
   - Software that takes a series without times gets the samples in time order, as the existing rows did and as a
     user would.
   - Software that accepts missing values on a regular grid gets a monthly grid: statsmodels' state-space ARMA,
     INLA, and pyMannKendall's seasonal tests. Each month holds the sample nearest the 15th, and months without a
     sample are missing.
   - Software that needs times gets the sample dates: `rkt`, restrend, NADA2, Pioran.
3. **Seasons** are calendar months.
4. **Censored values** (S05, N08) are passed as value plus censoring indicator to the methods built for them.
5. **Decision:** a method reports a trend when its two-sided p < 0.05. For INLA, it reports a trend when the 95%
   credible interval excludes zero.

## Methods

### Mann–Kendall family: S02 and R01 (N07 where marked)

| Method | Software | Settings |
| :--- | :--- | :--- |
| Seasonal Kendall with the Hirsch and Slack (1984) covariance correction | `rkt` 1.9, `rkt(year, y, month, correct = TRUE)` | `trend::csmk.test` implements the same correction but refuses missing months, so it is used only as a check on complete records. Also in N07, on its frozen records. |
| Yue and Wang (2004), effective sample size | `modifiedmk` 1.6, `mmky` | defaults |
| Pre-whitening (Kulkarni and von Storch 1995) | `modifiedmk::pwmk` | defaults |
| Bias-corrected pre-whitening (Hamed 2009) | `modifiedmk::bcpw` | defaults. Not in the literature review; found in `modifiedmk` while writing this protocol, and added for completeness. |
| Trend-free pre-whitening (Yue et al. 2002) | `modifiedmk::tfpwmk` | defaults |
| TFPW of Wang and Swail (2001), VCTFPW (Wang et al. 2015), 3PW (Collaud Coen et al. 2020) | `mannkendall` 1.1.1 (PyPI; the 3PW authors' code, Zenodo-archived), which reports all three | its default 3PW settings, monthly resolution, α = 0.05 |
| TFPWcu (Serinaldi and Kilsby 2016) | no published implementation found; written here from the paper | **gate:** reproduce the rejection rates the paper reports for one of its simulation designs, within two Monte Carlo standard errors. The design is chosen from the paper's tables before anything runs, and recorded here as an amendment. |
| Block-bootstrap Mann–Kendall (Önöz and Bayazit 2012) | `modifiedmk::bbsmk` | defaults (block length from the significant lags, 2,000 resamples) |
| Sieve bootstrap, t and Mann–Kendall (Noguchi, Gel and Duguay 2011) | `funtimes` 10.0, `notrend_test(test = "t")` and `(test = "MK")` | defaults (AR order by AIC, 1,000 bootstrap samples) |
| Correlated Seasonal Kendall (Hipel and McLeod 1994) | `pymannkendall` 1.4.3, `correlated_seasonal_test(period = 12)` | the monthly grid |
| Partial Mann–Kendall, flow as covariate (Libiseller and Grimvall 2002) | `trend` 1.1.10, `partial.mk.test` | covariate: same-day log10 flow. Only where flow exists: S02's two storage scenarios and R01. |

### USGS methods: S05, R01, S02 storage scenarios

| Method | Software | Settings |
| :--- | :--- | :--- |
| ESTREND: Seasonal Kendall on flow-adjusted values, and Tobit regression (Schertz, Alexander and Ohe 1991) | `restrend` 0.4.2 (USGS GitHub, commit 1c0ff8a): `flowAdjust`, `SKTrends`, `censSeaken`, `tobitTrends` | its defaults. On S05 (censored); on R01 and S02's storage scenarios (uncensored, `SKTrends`). |
| SEAWAVE-Q (Vecchia et al. 2008) | `seawaveQ` 2.0.2 (CRAN archive) | its default selection of wave shapes and flow anomalies. Built for pesticides, so the row reports first how many records meet the package's own data requirements. On R01 and S02's storage scenarios. |

### Regression and change points: S02, R01, S08

| Method | Software | Settings |
| :--- | :--- | :--- |
| Regression with ARMA(p, q) errors (Abaurrea et al. 2011) | `statsmodels` 0.15.0, `SARIMAX` with the design as exogenous columns | p, q ≤ 2 chosen by AIC; t-test from the maximum likelihood standard error; the monthly grid |
| Fixed-b test of the trend coefficient (Kiefer, Vogelsang and Bunzel 2000), Bartlett kernel, b = 1 | written here (no maintained package) | **gate:** the 5% critical value simulated under i.i.d. errors (100,000 replicates) is within 1% of the published value |
| Harvey, Leybourne and Taylor (2007) robust trend test | written here | **gate:** the same, against their published critical values |
| Pettitt (1979); Buishand (1982) range and U tests | `trend::pettitt.test`, `br.test`, `bu.test` | defaults. On S08's residuals in time order. |
| EnvCpt (Beaulieu and Killick 2018) | `EnvCpt` 1.1.5 | its twelve models; it reports a change when the model with the lowest AIC has a change point. On S08. |

### Censored values: S05 and N08

| Method | Software | Settings |
| :--- | :--- | :--- |
| Censored Seasonal Kendall | `restrend::censSeaken` | defaults |
| Kendall test with the Akritas–Theil–Sen slope | `smwrQW` 0.7.14 (USGS GitHub, commit 7f9d3f2), `kendallATS.test`; NADA2 2.0.2, `cenken` (and `censeaken` for seasons) | defaults |
| Censored regression with autoregressive errors | `carx` 0.7.1 (CRAN archive) | AR(1) errors; the trend coefficient's t-test; the monthly grid |

### Regional tests: S09 and R05

| Method | Software | Settings |
| :--- | :--- | :--- |
| Regional Kendall (Helsel and Frans 2006) | `rkt(time, y, site, correct = TRUE)` | each site's residuals; the correction allows for correlation between sites |
| Multisite Mann–Kendall (Lettenmaier 1988) | `trend::mult.mk.test` | defaults |

### Loads: W04C and N01

| Method | Software | Settings |
| :--- | :--- | :--- |
| LOADEST | `rloadest` 0.4.5 (USGS GitHub, commit 8a8119f) | the best of its nine models by AIC (`selBestModel`), AMLE |
| loadflex composite method (Aulenbach and Hooper 2006) | `loadflex` 1.9.5 (USGS GitHub, commit 1cb86c8) | `loadComp` with the LOADEST model above and its default interpolation |

### Other fields

| Method | Software | Studies | Settings |
| :--- | :--- | :--- | :--- |
| Bayesian trend with fractional Gaussian noise | R-INLA (stable build; version recorded) | S02 | `f(month, model = "fgn")` with its default priors; the monthly grid. Its range is 0.5 < H < 1, i.e. β between 0 and 1, so it is scored only where that holds (as E3 in study 1). |
| MIDAS (Blewitt et al. 2016) | written here | S19 | pairs one year apart, chosen as the paper describes. **Gate:** reproduce the Nevada Geodetic Laboratory's published MIDAS velocities for 10 GNSS stations, chosen before download (the first 10 alphabetically with at least 10 years of data), within 0.1 mm/yr. If those files cannot be downloaded, MIDAS is not compared. |
| Weatherhead et al. (1998) years to detect a trend | the published formula | S03, S04 | a table beside the existing ones, with the AR(1) coefficient of each scenario's monthly residuals. No runs and no verdict. |

### Estimators of β: C01 (study 1)

| Estimator | Software | Settings |
| :--- | :--- | :--- |
| E7 Pioran (Lefkir et al. 2025), Gaussian-process power spectrum for irregular samples | `Pioran.jl` 1.2.0 (Julia) | a single power law plus white noise if its model set allows it; otherwise one bend, with β read below the bend. The authors' default priors and sampler. |
| E8 PSRESP (Uttley, McHardy and Papadakis 2002) | written here | No published number exists to reproduce, so it is reported as "written here, not gated" and kept out of the verdict. |

## Scoring

- **S02, R01 and the other null scenarios:**
  - the rejection rate at α = 0.05, with its 95% Wilson interval;
  - for S02, power at the existing trend sizes;
  - interval coverage where a method gives intervals.
- **Size-adjusted power (S02).** Each method's power is also reported at its own empirical 5% critical value,
  taken from its p-values on the same scenario's trend-free records. Without this, a test that over-rejects looks
  powerful, which is exactly what happened with the standard tests in §2. `fgta_wq` is scored the same way.
- **S08:** false alarms on step-free records, and detection of the existing steps.
- **S09, R05:** the same scores as those studies.
- **W04C, N01:** arena C's scores of annual loads against the sensor-derived loads.
- **C01:** study 1's bias, standard deviation and RMSE of β.

## Verdicts, fixed now

- **Calibrated in a scenario:** the rejection rate without a trend lies between 2.5% and 7.5%.
  - The rule is applied to every method, `fgta_wq` included. On the documented results, `fgta_wq` falls outside it
    at 1/f^0.5 (8.0%) and under the two-pool noise (9.3%), and that will be stated.
- **A new method counts against `fgta_wq`** if both of the following hold:
  - it is calibrated in every S02 null scenario where `fgta_wq` is;
  - its size-adjusted power is higher in at least one of S02's two power scenarios, significantly so on the paired
    records (McNemar's test, p < 0.05), and not significantly lower in the other.
  The README and the methods then say so: which method, and where it is better.
- **R01, for the Kendall-type methods:** these tests are run with the placebo in place of time, as in
  [KENDALL_PLACEBO_PROTOCOL.md](../nz/KENDALL_PLACEBO_PROTOCOL.md). Their rejection rates are reported as lower
  bounds on their over-reporting against time, by that protocol's argument: time is the smoothest regressor. They
  enter no verdict. The regression methods take the placebo as a column, as the existing R01 rows do, and their R01
  rates are read directly.
- **Loads (W04C, N01):** a new load method counts against `fgta_wq` if its median absolute error of annual loads
  is more than 10% (relative) below `fgta_wq`'s, and its 95% intervals cover the sensor-derived load at least as
  often.
- **β (C01):** study 1's verdict is re-applied with E7 among the competitors. E1 holds up if its median RMSE over
  the S2 cells with a 25% or 50% nugget and β from 0.5 to 1.5 is no more than 10% (relative) above the best
  competitor's.
- **The rest** (S05, S08, S09, R05, N08, INLA outside its range, the Weatherhead table) is reported per scenario
  without a verdict.
- **Many methods are compared,** so no claim is made from one method's result in one scenario. The verdicts above
  are the only claims.

## Order

1. Gates: TFPWcu, fixed-b, HLT, MIDAS. Plus the check of the Hirsch–Slack correction in `rkt` against
   `trend::csmk.test` on complete records (they must agree to 1e-8).
2. S02 and R01.
3. S05, S08, S09, R05, N08.
4. W04C, N01, C01.

Each step's notebooks follow the layout of [PROTOCOL.md](PROTOCOL.md): one notebook per method, results in the
shared folder, and comparison notebooks last.

## Questions for review before approval (answered: yes to all four)

1. **R01 for the Kendall-type methods:** run them with the placebo in place of time and report the rates as lower
   bounds outside the verdicts (above)? The alternative is to leave them out of R01; S02 and N07 then carry their
   real-record evidence.
2. **The calibration band of 2.5–7.5%,** applied to `fgta_wq` as to everyone else?
3. **Methods without published code** (TFPWcu, fixed-b, Harvey–Leybourne–Taylor, MIDAS, PSRESP): write them here
   behind the gates above, or leave them out and say why?
4. **SEAWAVE-Q,** built for pesticides, run on nutrient and sediment records after its applicability count?

## Amendments

**29 December 2026, clarifications while writing the S02 code; no result of any new method had been seen.** Each
one follows from how the published software works, not from a choice made here.

1. **`mannkendall`'s `resolution` argument is the measurement resolution used to count ties, not a time step.** The
   table above wrongly said "monthly resolution". The package counts ties by binning the values at that resolution,
   so the number of bins is the range divided by the resolution. The values are continuous residuals, so it is set
   to 10⁻⁵ of each record's range (100,000 bins). Only values closer than that count as tied, which changes Var(S)
   negligibly. Each record is passed as one series. A first setting, 10⁻⁸ of the standard deviation, made several
   hundred million bins and ran out of memory in the smoke test before producing any result.
2. **`modifiedmk::bbsmk` returns the ordinary Mann–Kendall p-value under the name "P-value".** Its block-bootstrap
   result is an interval for Z. Its documented decision is a trend when the observed Z lies outside that 95%
   interval, and that decision is what is counted. It gives no p-value, so its size-adjusted power is not computable.
3. **The check of `rkt` against `trend::csmk.test` (Order, step 1).** S and the corrected variance agree to 7×10⁻¹⁵
   (relative) on 20 complete records. The p-values differ by up to 0.005 because `rkt` applies the continuity
   correction (|S| − 1) and `csmk.test` does not; the existing Seasonal Kendall row applies it too. The rule "agree
   to 1e-8" is therefore applied to S and the variance, and `rkt` is used as it is. The check runs again in the
   method's notebook before every run.
4. **`pymannkendall.correlated_seasonal_test` drops every year that has a missing month** (listwise deletion). With
   15% of months missing, most years of an S02 record are dropped. This is how the package behaves for a user, so
   it runs unchanged, and the number of years it used is recorded with each result.
5. **R01: how the Kendall-type software meets the placebo.** Those functions take one series and treat its order
   as time. The residuals of the R01 script's design are therefore passed **ordered by the placebo**, so each method
   sees the placebo as its time axis. Kendall's S of the residuals against the placebo is then exactly the
   function's S, and its serial-dependence correction is estimated along that axis, which is the axis that sets
   Var(S). Partial Mann–Kendall gets the record and its same-day flow in the same order. As approved, these rates are
   lower bounds and enter no verdict.
6. **R01: the seasonal tests are not applicable.** `rkt`'s Hirsch–Slack correction and the correlated Seasonal
   Kendall test pair the seasons by year, and a placebo axis has no years. Running them would mean changing the
   methods, which the rules forbid. S02 and N07 carry their evidence.
7. **Seen in the smoke tests (27 S02 records; 90 R01 pairs on 3 sites), with no change made because of it:**
   `modifiedmk::mmky` (Yue and Wang) rejected 58% of the R01 smoke pairs. A check on simulated series showed why,
   in the package itself: it rejects 54% of white-noise series of length 300 at the 5% level. Its effective sample
   size sums (1 − k/n)·ρ̂ₖ over every lag from 1 to n − 1, and the sample autocorrelations of any series sum to
   exactly −1/2, so its variance factor comes out near zero. Under the rules it runs unchanged, and its rows will
   say this.
8. **The gates (29 December 2026; no result of these methods on any study's records had been seen).**
   - *Fixed-b.* The protocol named the 5% critical value of the trend model. That value is tabulated in Vogelsang
     and Franses (2005), which could not be reached from here; the papers we could read (Kiefer and Vogelsang
     2005, CAE working paper 05-08; Bunzel and Vogelsang 2005) do not give it for the Bartlett kernel at b = 1. The
     gate therefore uses the published location-model value: 4.771, the analytical 97.5% point for the Bartlett
     kernel at b = 1 (Kiefer and Vogelsang 2005, Table I). The code is the same for any design. **Result: 4.791
     from 100,000 replicates at T = 1,000 (0.42% above), passed.** Because the fixed-b limit depends on the
     design, each record's p-value is simulated (9,999 draws) with the record's own design under i.i.d. normal
     errors, the errors the limit is a function of.
   - *HLT.* z_λ uses standard normal critical values, so there is no table of critical values to reproduce; the
     gate uses the paper's own finite-sample check instead: the empirical sizes of z_λ in its Table 2 (design (22),
     θ = 0, c = 0 and c = T, T = 100 and 200), each within two combined Monte Carlo standard errors (50,000
     replications there, 20,000 here). **Result: 0.1175 (paper 0.117), 0.0963 (0.098), 0.0327 (0.031), 0.0280
     (0.027); all four passed.** The specification is the working paper's (Granger Centre 06/01, sections 2 to 4).
     On S02 it runs on the residuals of the mean model without the trend, in time order, one sample per step, as
     the protocol fixes for tests without covariates; on R01 in placebo order, so its R01 rate is a lower bound.
   - *TFPWcu.* The paper (Serinaldi and Kilsby 2016) could not be retrieved: the publisher returned HTTP 503 and
     the TUHH repository record holds no full text. Its gate, and therefore the method, waits for a copy of the
     paper. It is not written until then, and the design for its gate will still be chosen before anything runs.
   - *MIDAS.* Its gate (the Nevada Geodetic Laboratory's published velocities) is built with study S19.
9. **S09 and R05: how the regional software gets the data (29 December 2026, before any full run).**
   - *Regional Kendall.* `rkt`'s documentation says the block can be "a code combining both sites and
     seasons/months", and its correction truncates dates to the year with at most one value per block per year.
     The blocks are therefore site × calendar month and the date is the year. `rkt`'s default refuses a
     block-year with two samples ("Analysis not performed"), and the real USGS records of R05 have several samples
     in many months, so the choice the package leaves to the user is fixed here: `rep = "m"`, the median of a
     block-year's samples (one value per season, as in Seasonal Kendall practice). This was decided when the R05
     smoke test returned no result at all; no p-value of this method had been seen. S09's records have at most
     one sample a month, so it changes nothing there. Any method whose software returns no p-value is now counted
     as a failure rather than a missing value.
   - *Multisite Mann–Kendall.* `trend::mult.mk.test` needs one matrix with a value for every site at every time,
     and refuses missing values. Sites are sampled on different days, so each site goes on the monthly grid and
     only the months in which every site has a sample are kept. On S09 that is 66 to 102 of 300 months in the
     smoke regions; the number is recorded with each result. This is what the function requires, not a choice.
10. **S05: how the censored methods get the data (29 December 2026, before any full run).**
    - Each method gets the record as a user would hold it: the values, with censored ones at their reporting
      limit and a censoring flag. The rank-based tests (censSeaken, kendallATS.test, cenken, censeaken) take no
      covariates, so they test the raw censored record; the storage scenario's flow enters only the two methods
      that take covariates, ESTREND's Tobit regression and carx.
    - ESTREND's Tobit test runs inside a restrend project (`setProj(type = "tobit")`, then `tobitTrends`). Its
      default `use.logs = TRUE` would take logarithms of values that are already logarithms (and negative), so
      `use.logs = FALSE`. `Flow = TRUE` where the record has flow (storage_mod), `FALSE` elsewhere.
    - censSeaken needs a regular series, so it gets the monthly grid starting in a January. Its run time grows
      steeply with length (0.7 s at 120 months, 25 s at 240, about 70 s at 300). When the series is not a whole
      number of years, censSeaken pads it with missing months itself, warns, and then stops with a parse error
      inside the package (2 of the 24 smoke records). The grid is therefore padded to whole years (ending in a
      December) before it is passed, which is the padding the package intends; the values are unchanged.
    - carx gives standard errors only from its own bootstrap (`CI.compute = TRUE`, default 1,000 resamples),
      about 4 minutes a record. That is its documented route to the t-test the protocol names, so it is kept.
    - The USGS packages are installed from their GitHub repositories at the pinned commits (smwrBase be5eda6,
      smwrGraphs ef457c3, smwrStats dbd276f, smwrQW 7f9d3f2, restrend 1c0ff8a), and carx 0.7.1 from the CRAN
      archive with sha256 70bf82a7e35980faa232cb756d286584c21ad9dbdf1c60a4f2f87f778dd4d8e3.
11. **ESTREND's uncensored route and the Weatherhead table (29 December 2026, before any full run).**
    - ESTREND's flow-adjusted Seasonal Kendall (`flowAdjust`, then `SKTrends`) runs on S02's two storage
      scenarios with the record and its same-day flow, `use.logs = FALSE` as in amendment 10. It does not run on
      R01, for the reason of amendment 6: a Seasonal Kendall test pairs each season across years, which a placebo
      axis does not have. Its evidence comes from S02 and S05.
    - Weatherhead et al. (1998) gets its own small study, S03W (`vnb/s03w.py`), rebuilding the null records of
      S03's scenarios and S04's designs. Eq. 3 is turned round for the record's length; besides the published
      constant 3.3 (probability 0.90) the table gives the same expression with 2.84 (2 + z₀.₈₀), because S03 and
      S04 report the trend detected with 80% power. σ_N and φ come from the residuals of the scenario's mean model
      on the monthly grid. S04's schedules place each monthly sample at the start of a month, so on calendar months
      a 3-day jitter moved about half of them into the previous month and only 69% of months were filled; the grid
      is shifted by half a month for S04, which fills 90% (its 10% missing samples). Found in the smoke run, which
      printed the table; no verdict depends on it.
12. **R-INLA, LOADEST and loadflex (29 December 2026, before any full run).**
    - *R-INLA* is installed from its own repository (`inla.r-inla-download.org/R/stable`), which has no dated
      snapshot; the version (26.08.07 in the smoke run) is written into every row. Months without a sample have a
      missing response (their design values are set to zero, which carries no information when the response is
      missing). The row's p is the two-sided posterior tail probability of the trend coefficient, below 0.05
      exactly when the equal-tailed 95% credible interval excludes zero, so the protocol's decision is unchanged
      and the size-adjusted power can be computed. Only the β = 0.5 scenario lies in fGn's range, and both S02
      power scenarios have β = 1, so R-INLA enters no S02 verdict: it is reported.
    - *LOADEST* is calibrated on each grab with that day's mean discharge, as it is used with daily flow. Its
      `predLoad` documents grouping by a column of the prediction data, but in rloadest 0.4.5 a `match.arg` check
      rejects any such name before the code that handles it; the loads are therefore computed with `by = "total"`
      on each period's scored days separately, which is the same computation.
    - *loadflex* 1.9.5's `aggregateSolute` returns a summed load without an interval, so loadflex cannot meet the
      coverage condition of the loads verdict and its error is reported only.
    - *Coverage of fgta_wq.* The W04C fgta_wq notebook now also writes the 95% band, from the same 200 draws that
      give the documented 90% band (which is unchanged). N01's fgta_wq rows come from the documented run, which
      keeps only the 90% band; there LOADEST's 95% coverage is set beside fgta_wq's 90% coverage. A wider interval
      covers more often, so this comparison favours LOADEST, which is the safe direction for the verdict.
13. **SEAWAVE-Q (29 December 2026, before any full run).**
    - SEAWAVE-Q needs daily flow to build its flow anomalies, and S02's stored records keep flow on sample days
      only. The storage scenarios' daily log flow is rebuilt from each record's seed with the generator's own draws
      (`trend_calibration.gen`), and each rebuild is checked against the record's same-day flow column before use.
    - The package has no default set of flow anomalies (`iwcav = "none"`). It is given the pair used in its own
      examples, the 30-day and 1-day anomalies (`flowa30`, `flowa1`), computed with the USGS function it is
      documented with, `waterData::compAnom(which = 1)` (its `mtfa` and `stfa`). The seasonal wave and half-life
      are the package's own choice; the trend is linear (`mclass = 1`); its p-value is the trend coefficient's.
    - The records are log10 concentrations; SEAWAVE-Q gets the concentrations and takes logarithms itself.
    - Every S02 storage record meets the package's own requirement of at least 10 uncensored values.
    - It does not run on R01, for the reason of amendment 6: its model has time in it (the seasonal wave and the
      trend), and a placebo axis cannot stand in for time there.
    - Smoke observation, recorded because it explains rather than changes anything: on the trend-free storage
      records the test reported strong trends (p near 0). The slow store (a gamma kernel with a 2-year mean) drifts
      over the record, and anomalies of 30 days and 1 day do not reach that time scale. That is the failure the
      storage scenarios exist to show; the settings above stay as fixed.
14. **MIDAS: the authors' code instead of a version written here (29 December 2026, before any full run).**
    - The protocol listed MIDAS as "written here" because no implementation had been found. While building the
      gate, the Nevada Geodetic Laboratory's own release turned up (https://geodesy.unr.edu/MIDAS_release.tar:
      `midas.f`, the authors' Fortran, with a test input and its expected output). The authors' code is used
      instead, compiled with gfortran as the release's script does, and the tarball is checked by sha256.
    - The gate becomes the release's own test: the compiled program must reproduce `DUTC.IGS08.vel` from
      `DUTC.IGS08.tenv` and its step file exactly. It did, character for character, and the notebooks repeat
      this check before every use. The protocol's gate against 10 stations' published velocities was designed to
      test a version written here; with the authors' code it is no longer needed. (The published velocity files
      also now redirect to a broken address on the laboratory's server.)
    - MIDAS runs on S19, the records of the Sen slope revision, rebuilt from their seeds, with the residuals of
      each record's mean model without the trend, as for the other tests without covariates. Time is in decimal
      years (days / 365.25). Monthly samples are never exactly one year apart, so the code's pair rule falls back
      to the next unused partner, as written.
    - The test is z = v / σ_v with MIDAS's own uncertainty. That uncertainty includes an ad hoc factor of 3 in the
      code ("to be realistic", set for daily GPS series). It is kept, as published; the smoke run already shows a
      very conservative test on monthly records (no rejections in 120 records).
    - S19 is not among the studies with a verdict, so MIDAS is reported per cell.
15. **N08: which censored methods can take a placebo, and carx's subset (29 December 2026, before any run on
    LAWA records).**
    - N08's test puts a real discharge segment in the place of time. Methods that test against any regressor take
      it: `kendallATS.test`, `cenken`, `censeaken` (the placebo as its "time" argument; seasons are calendar
      months) and carx (the placebo as the design column). restrend's censSeaken (a regular series, time
      implicit) and ESTREND's Tobit regression (sample dates) test against time only, so they are not run on N08;
      they remain in S05.
    - Every placebo test reuses the documented draw (gauge and start month from `censored_placebo_rows.csv`), so
      the new methods are paired with the documented censored Kendall and fgta_wq on the same tests. The record is
      the documented one, on log10, "<" values at their limit and flagged; ">" values enter at their reported value,
      as in the documented run, because none of these methods takes right-censoring.
    - carx takes about 84 s per test (smoke timing). All 7,568 tests would cost about 177 CPU-hours, so carx runs
      on the first draw of every record (1,892 tests), and the documented methods are also reported on exactly
      those tests. This was fixed before any run.
    - Rejection is p < 0.05, the documented study's rule; rates carry a 95% interval from resampling sites.
      Reported without a verdict, as the protocol says for N08.
16. **rkt is not run on N07 (29 December 2026, before any run).**
    - N07 tests each record against a real discharge segment in the place of time. `rkt` takes only time: its
      first argument must be a positive year (or year plus fraction), and with `correct = TRUE` it truncates that
      argument to whole years and pairs the seasons by year to estimate the Hirsch–Slack covariances (rkt 1.9
      source). A placebo cannot stand in for it, and a version adapted to a placebo would be a new method, not
      rkt. The Hirsch–Slack test's evidence is S02 (and R01, read as a lower bound), as the table already allows.
17. **C01: E7 Pioran and E8 PSRESP settings (29 December 2026, before any run of E7 and before E8's smoke run).**
    - Both run on study 1's design S2 (2,160 series, the script's generator and seeds), the design of the verdict.
      Design S1 (7,200 series) and the real design R are not run: E7 costs about a minute per series after
      Julia's compilation (smoke timing), so S2 alone is about 30 CPU-hours.
    - **E7.** Pioran 1.2.0 from the Julia General registry, with Turing and AdvancedHMC, in a Julia 1.11.9
      environment whose resolved versions are committed (vnb/jl/Manifest.toml: Turing 0.45.0, AdvancedHMC 0.8.8, MCMCChains 7.8.1). Pioran's documentation gives
      different priors on different pages; its only complete inference script is
      `examples/turing_distributed/single_pl.jl`, and E7 follows it: a single bending power law approximated by 20
      SHO basis functions, frequency limits from the record (f_min = 1/T, f_max = 1/(2 min Δt), bend between
      f_min/5 and 5 f_max), NUTS with target acceptance 0.8, 500 adaptation steps, 1,000 draws, one chain per
      series. Pioran's model set has no plain power law in its examples, so the bending law is used and β is the
      posterior median of α₁ (the slope below the bend), as the protocol says for that case.
    - Three settings had to be chosen. (1) The series have no measurement errors, so every sample gets σ = 1 after
      standardising; ν then is the white-noise variance in units of the series' variance, with the script's
      Gamma(2, 0.5) prior. (2) The script's log transform of fluxes is left out: the series are Gaussian.
      (3) The script's prior on α₁ is Uniform(0, 1.25), which excludes β = 1.5, a cell of the verdict; E7 uses
      Uniform(0, 2), so that every design β lies inside it. All other priors are the script's.
    - **E8.** PSRESP written here (vnb/psresp.py): the binned Lomb–Scargle periodogram (0.2-decade bins), a grid of
      β (0 to 2 by 0.1) and white-noise share (0 to 0.6 by 0.1), 100 Timmer–König simulations per grid point on a
      daily grid 4 times the record span, and the success fraction of Uttley et al. (2002); β is read at the
      largest success fraction. These settings were written before the 9-series smoke run (which showed estimates
      far noisier than E1's) and were not changed after it. E8 is reported, not gated, and kept out of the verdict.
    - The verdict is study 1's, paired: each competitor against E1 on the series both have, over the cells with a
      25% or 50% nugget and β 0.5 to 1.5. The comparison notebook's scoring reproduces study 1's published ratios
      for E2, E3, E4 and E5 to three digits.
18. **TFPWcu: the gate design and the method's specification (30 December 2026, before any TFPWcu code was
    written or run).** The user supplied the paper (Serinaldi and Kilsby 2016, open access under CC BY), so the
    gate of amendment 8 can be set.
    - *Where the published numbers come from.* The paper has no tables: its results are bar charts. Amendment 8
      said the design would be chosen "from the paper's tables"; the published numbers are read from Fig. 1
      instead. Fig. 1 is vector graphics, so each bar's height is read exactly from the PDF's drawing commands, not
      by eye (pdfplumber; the axis is set by the tick marks at 0 and 1, and the dashed nominal line then reads as
      0.0500). Every bar comes out as a whole number of thousandths, as 1,000 series per cell imply. The PDF is not
      committed; the extracted values of the cells below are written into the code with their source.
    - *Design.* Fig. 1d: the Mann–Kendall test after TFPWcu, on Gaussian AR(1) series without trend, 1,000 series
      per cell, nominal 5%. Four cells, chosen to cover a cell near the nominal rate and cells where TFPWcu
      over-rejects, at a short and a moderate length: ρ = 0.5 and 0.9 at T = 20 and 100. The published rates are
      0.098 (ρ 0.5, T 20), 0.054 (ρ 0.5, T 100), 0.243 (ρ 0.9, T 20) and 0.136 (ρ 0.9, T 100). The high-ρ cells
      are where the parts of TFPWcu that are new (the bias correction of ρ and the re-inflation of the residuals)
      change the rate most, so a mistake in them shows there: the uncorrected TFPW of Fig. 1c rejects 0.6–0.8 at
      ρ = 0.9.
    - *Rule.* As for HLT: each cell within two combined Monte Carlo standard errors of the published rate
      (1,000 series there, 20,000 here). All four must pass. The other 76 cells of Fig. 1d are reproduced too and
      reported (how many differ by more than two combined standard errors, against the 5% expected by chance),
      without entering the gate.
    - *The method, from the paper's sections 2 and Appendix.* (1) Sen's slope b of the series against time
      1..T. (2) Detrended series x_t = y_t − b t; its lag-1 autocorrelation ρ̂ by the paper's Eq. 19.
      (3) The two-stage bias correction: ρ̂* is the value of ρ that solves
      ρ̂ (1 − 1/T′(ρ)) + 1/T′(ρ) = E(ρ), with T′ from Eq. 23 and E from Eq. 24 (White's expression below
      ρ = 0.88, Mudelsee's above), which is the "unique function … solved numerically" of the Appendix. It is
      solved on (−1, 1) by bracketing on a grid of step 0.001 from −0.999 to 0.999 and refining with Brent's
      method; if there are several roots the one nearest ρ̂ is used; if there is none, the grid point with the
      smallest absolute difference. (4) Residuals ε′_t = x_t − ρ̂* x_{t−1}, t = 2..T. (5) The series tested is
      b t + ε′_t / (1 − ρ̂*) (Eq. 10 with the paper's inflation; the same combination as its Eq. 14 for Pettitt).
      (6) The Mann–Kendall test, two-sided, normal approximation with Var(S) = n(n − 1)(2n + 5)/18 and the
      continuity correction, no tie correction (the series are continuous).
    - *Two choices the paper leaves open, fixed now.* (a) **Unconditional pre-whitening:** step (5) is applied
      whatever ρ̂*. The TFPW of Yue et al. (2002) tests the original series when ρ is not significant, but the
      paper's own statement of TFPWcu for Pettitt (Sect. 3.1, steps 1–4) has no such test, and it notes that for
      Mann–Kendall unconditional pre-whitening did better (Kulkarni and von Storch 1995) and was Hamed's (2009)
      choice. (b) **The normal approximation** of Mann–Kendall at every length. The paper does not name its
      Mann–Kendall code; at T = 20 an exact small-sample p-value could differ slightly, which is one reason the
      gate includes T = 100.
    - *If the gate fails,* TFPWcu is reported as "not reproduced" and is not compared, as for every gated method.
      The specification above is not changed after the gate's result is seen.
    - *Where it runs if it passes:* S02 and R01, as the table says. It is a Kendall-type test, so its R01 rows are
      lower bounds (amendment 6), and it takes the residuals of the mean model without the trend, in time order,
      as the other pre-whitening tests do.
    - **Result (30 December 2026): passed.** 20,000 series per cell. ρ 0.5, T 20: 0.1031 (paper 0.098);
      ρ 0.5, T 100: 0.0605 (0.054); ρ 0.9, T 20: 0.2323 (0.243); ρ 0.9, T 100: 0.1246 (0.136). All four within two
      combined standard errors (0.0096, 0.0073, 0.0139, 0.0111). **Reported outside the gate:** of the other 76
      cells, 9 differ by more than two combined standard errors, where about 3.5 would by chance (binomial
      p = 0.008; the sum of squared standardised differences over all 80 cells is 117 on 80 degrees of freedom,
      p = 0.004). The differences have no common direction (4 above, 5 below; mean standardised difference −0.13)
      and the reproduced rates rise with ρ and fall with T as the paper's do, so the method's behaviour is
      reproduced, but the paper's cells scatter around ours more than 1,000 binomial draws each would explain.
      The largest share of it is in the paper's T = 80 column, whose rates sit below ours on average (mean
      standardised difference +0.97 for ours above theirs; the other columns −0.13 to −0.42). The reasons cannot
      be checked from the paper (it gives no code, seeds or Mann–Kendall implementation). The rule was set before
      the run and is applied as written; this is recorded so that a reader can weigh it.
19. **R01: four placebos per β, not two (2 January 2027, before any run of a new method on R01).** The rules above give
    R01's new methods the 924 (record, placebo) pairs of the documented run. `vnb/r01.py` drew 2 placebos per β, the
    script's default, which makes 462 pairs. The documented run used 4. The code now uses 4. For one record (Patuxent
    NH4) the rebuilt placebos were checked against the committed rows: OLS and GLS AR(1) p-values agree within 1e-8.
