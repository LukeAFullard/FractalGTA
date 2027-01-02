# Methods

How `fgta_wq` computes each result. For what the results mean, see
[interpreting_results.md](interpreting_results.md); for the evidence that each method works, see
[validation.md](validation.md).

Contents:
1. [The model](#1-the-model)
2. [Estimating persistence](#2-estimating-persistence)
3. [Mean-model terms](#3-mean-model-terms)
4. [The bootstrap test](#4-the-bootstrap-test)
5. [Detectable trend and equivalence](#5-detectable-trend-and-equivalence)
6. [Censored values](#6-censored-values)
7. [Known-date changes](#7-known-date-changes)
8. [Unknown-date step scan](#8-unknown-date-step-scan)
9. [Regional pooling](#9-regional-pooling)
10. [Decomposition and prediction](#10-decomposition-and-prediction)
11. [Bands, loads and flow normalisation](#11-bands-loads-and-flow-normalisation)
12. [Catchment memory](#12-catchment-memory)
13. [The robust noise option](#13-the-robust-noise-option)
14. [Relation to existing methods](#14-relation-to-existing-methods)
15. [References](#15-references)

## 1. The model

Each record is modelled as

```
y = X b + e,      e ~ N(0, σ² (K_β + η I))
```

- `y`: the samples (usually log10 concentration), at irregular sample days.
- `X b`: the mean model: intercept, seasonal harmonics, flow and storage terms, and whatever is tested (a trend,
  a step, a driver).
- `K_β`: the covariance of a **daily-resolution 1/f^β process**, evaluated at the exact separation in days of
  each pair of samples. The spectrum is S(f) ∝ f^−β for f from 1/M to 1/2 cycles per day, with outer scale
  M = 65,536 days (about 180 years; halving it or making it four times longer changes no conclusion on the real
  records, validation §17); the autocovariance row comes from one inverse FFT of that spectrum. Because
  the daily process is sampled exactly at the sample days, the aliasing that irregular point sampling causes is
  part of the model, not an error to correct afterwards.
- `η I`: a white "nugget": laboratory and sampling error, within-day variation and grab-to-grab scatter that no
  other sample shares.

1/f noise is the form found in long stream-chemistry records: catchments store and release solutes over a wide
range of travel times, and the sum of many such stores is close to a power law (Kirchner, Feng and Neal 2000;
Kirchner and Neal 2013). With β ≈ 1 a record has as much variance per octave at decades as at months, which is why
slow wander so easily looks like trend.

**Contrast-space REML.** All inference about the noise uses the contrasts of `y` orthogonal to the nuisance
design `X0`: z = U0ᵀ y, where U0 is an orthonormal basis of the complement of `X0`. For each β on a grid, one
eigendecomposition of U0ᵀ K_β U0 is computed. It depends only on the sample days and `X0`, never on `y`, so the
likelihood over the (β, η) grid, the GLS estimates and every bootstrap refit are cheap vector operations. This is
what makes a fully re-estimated bootstrap affordable for every series.

## 2. Estimating persistence

- **Grid.** β from −0.2 to 2.0; η on a log grid with the nugget fraction f = η / (1 + η) capped at 0.8. σ² is
  profiled out analytically.
- **Prior.** A Beta(1.2, 3) prior on the nugget fraction, integrated over each grid bin. With a flat prior the
  likelihood has a ridge toward "very red signal plus a large nugget", which biases β upward; the prior removes
  most of that bias (+0.08 at β = 1).
- **Point estimate.** The posterior median of β, read from the grid posterior at bin edges. **Interval.** The
  profile-likelihood 95% interval.
- **Measurement-error anchor** (optional): field-duplicate pairs give the variance of measurement error, which
  enters as a log-normal prior on the nugget variance (`nugget_prior=(variance, log_sd)`).
- **Which design.** β is reported from the flow-adjusted model with a trend, so that neither flow-driven variance
  nor a trend is read as persistence. Storm-targeted sampling then has no material effect on β (routine-only and
  all-sample β differ by a median of 0.005 on the USGS records).

## 3. Mean-model terms

| Term | Construction |
| :--- | :--- |
| season | 2 annual harmonics (cos and sin of 2πt/365.25 and 4πt/365.25) |
| trend | centred time in years; its coefficient is a slope per year |
| same-day flow | log Q on the sample day, standardised over the sample days, and (log Q)² |
| C–Q drift | log Q × centred time in years: lets the concentration–flow slope change linearly over the record; the trend coefficient is then the trend at mean log Q |
| rich flow terms | also (log Q)³ and log Q × (cos, sin) of the annual cycle: a curved, season-dependent concentration–flow relation |
| storage ("sponge") | causal exponential memories of daily log Q, S_τ(t) = a S_τ(t−1) + (1 − a) log Q(t) with a = e^(−1/τ), for τ = 90 days and 1,095 days; standardised over the sample days; antecedent-flow terms of an established kind (§14) |

The storage filters represent catchment wetness: S90 the seasonal wetting-up of soils and shallow groundwater,
S1095 the multi-year state of deeper stores. A 30-day and a 90-day filter are almost the same covariate at trend
time scales (correlation about 0.99), so one short and one long filter suffice.

**Designs used by `site_report`:**

| Model | Nuisance design X0 (trend tested on top) |
| :--- | :--- |
| as measured | intercept, season |
| flow-adjusted | intercept, season, log Q, (log Q)², log Q × time |
| flow- and storage-adjusted | the above, plus S90 and S1095 |

Flow normalisation, loads and the decomposition use the rich flow terms with the storage terms, which predict
held-out samples best.

**Where β comes in.** The table lists only the mean model `X b`. All three models also have the noise model of §1,
with β, the nugget and σ² estimated afresh for each model, jointly with its mean terms (§2). β describes the
persistence of what the listed terms leave unexplained, and it sets how large a trend must be to stand out.

**Storage terms and β are not the same thing.** Both describe a catchment that remembers, but:

| | Storage terms (S90, S1095) | β |
| :--- | :--- | :--- |
| what it is | memory of past flow | persistence left over from any other source |
| built from | the measured daily flow record | the pattern of the residuals |
| effect on the trend test | removes the slow variation that past flow explains | allows for the slow variation that remains |

Nothing is counted twice: what the storage terms explain is no longer in the residual. If the two were the same
thing, adding the storage terms would bring β close to zero. On real records it falls only a little:

| Median over records | As measured | Flow-adjusted | Flow- and storage-adjusted |
| :--- | :---: | :---: | :---: |
| β, USGS (78 records) | 0.80 | 0.88 | 0.74 |
| β, LAWA, New Zealand (682 records) | 0.79 | 0.85 | 0.82 |
| detectable trend, % per decade, USGS (68 records) | 52 | 49 | 33 |
| detectable trend, % per decade, LAWA (682 records) | 152 | 117 | 114 |

- **Most persistence is not explained by past flow**, at least not by these two terms, so both parts are needed.
- **Same-day flow terms raise the median β.** A likely reason is that they remove quick storm scatter, so the slow
  variation left behind stands out more.
- **The storage terms change the question slightly.** If flow itself has drifted over the record, S1095 can take up
  part of a slow change in concentration. The trend is then the change beyond what past and present flow explain.

Sources: `validation/usgs/results_rows.csv` and `validation/nz/lawa/results_rows.csv` (columns `raw_`, `flow_` and
`sponge_`, `_beta` and `_mdt80`). The USGS detectable trends leave out the 10 dissolved oxygen records, whose trends
are in mg/L. The detectable trend is the one found with 80% power at the level those reports used (α = 0.05).

## 4. The bootstrap test

`signal_test(t, y, X0, x1)` tests H0: θ = 0 for a single column x1 (a trend, a step, a driver) given the nuisance
design X0.

1. **Statistic.** The GLS coefficient of x1 divided by its standard error, averaged over the (β, η) posterior
   grid (a posterior-averaged t). Averaging stabilises the statistic along the β–nugget ridge.
2. **Null distribution.** B replicates of pure noise are simulated in contrast space with the noise parameters
   (β, η, σ²) of the REML fit that **includes** x1, with θ set to 0. Every replicate is refitted from scratch: β, η
   and σ² are re-estimated and the statistic recomputed. The p-value is (1 + #{|t*| ≥ |t|}) / (B + 1).

   The fit with x1 matters: a fit without it reads a real trend as extra persistence, which makes the null too
   wide and the test badly conservative.
3. **Interval.** The test inverted. Adding θ0·x1 to a record shifts the estimate by θ0 and changes nothing else
   (§5), so testing θ = θ0 compares (θ̂ − θ0) / SE with the same null replicates. The (1 − α) interval is the set
   of θ0 the test does not reject: θ̂ ± c·SE, with c the bootstrap critical value. It excludes 0 exactly when
   p ≤ α, so the interval and the p-value never disagree, and it needs no simulation of its own. A symmetric
   bootstrap-t interval also has smaller coverage error than an equal-tailed one (Hall 1992). With censored values
   the shift property holds only approximately, because the reporting limits do not move with a trend; the
   censored test uses the same construction, so it too agrees with its p-value, and validation §5 checks its
   coverage.
4. **Direction.** P(increase) is the share of null replicates below the observed t, (#{t* < t} + ½ #{t* = t} + ½) /
   (B + 1), counted the same way in both directions so that a rise and a fall with the same evidence get the same
   confidence. The confidence in direction is C = max(P(increase), 1 − P(increase)), between 0.5 and
   1 − ½/(B + 1). With a symmetric null distribution C = 1 − p/2, the
   measure of Choquette et al. (2019) and Snelder, Fraser and Whitehead (2022); numerically it is the
   "probability of direction" of a flat-prior posterior. Here it is a frequentist bootstrap confidence; the WRTDS
   bootstrap (Hirsch, Archfield and De Cicco 2015) reports direction the same way. By default C is worded on the
   scale of Snelder et al. (2022, Table 2) and the LWP-TRENDS functions, used in New Zealand water-quality trend
   reporting: *highly likely* C > 0.95, *very likely* C > 0.90, *likely* C > 0.67, *as likely as not* otherwise
   (classes closed on the right, so C = 0.95 is "very likely"). `confidence_scale="lawa"` gives the five
   categories of LAWA trend reporting: very likely improving / degrading above 0.90, likely above 0.67, otherwise
   indeterminate (no direction named). `confidence_scale="ipcc"` gives the IPCC
   calibrated language instead (Mastrandrea et al. 2010: virtually certain ≥ 0.99, very likely ≥ 0.90, likely
   ≥ 0.66). With `better` set, the direction is reported as improving or degrading. C comes from the same
   calibrated null replicates as p, so it carries the record's persistence (validation §13).

Because the null replicates have this record's own sample days, design and fitted persistence, the p-value is
calibrated for this record, not for an idealised regular series. A plug-in p-value (t against a t distribution) is
also reported for reference; under 1/f noise it over-rejects, most for short records and trend columns.

### The Sen slope (descriptive)

`site_report` also gives the Sen slope (Theil 1950; Sen 1968) and the seasonal Sen slope (Hirsch, Slack and Smith
1982) of the record as measured: the median of the pairwise slopes, over all pairs or within calendar months. They
are reported for comparison with Sen-based reporting and carry no test.

With non-detects a pairwise slope is often undetermined, and two versions are given:
- **The LWP-TRENDS rule.** A "<" value is replaced by half its limit (Snelder et al. 2021). A pair is counted as a zero
  slope when the censoring leaves its sign undetermined: both values censored, or a censored value later and higher,
  or earlier and lower, than a detected one (LWP-TRENDS `GetInterObservationSlopes`). This compares with LAWA.
- **The Akritas–Theil–Sen slope** (Akritas, Murphy and LaValley 1995; Helsel 2012). It is the slope b at which
  Kendall's S between time and the residual intervals [L − bx, U − bx] is zero, a "<" value being the interval below
  its limit. A pair scores only when its residual intervals do not overlap. The estimate is the midpoint of the set
  where S = 0, as NADA's `cenken`. Seasonal versions sum the within-month scores.

A Sen test with uncertainty from the persistence model was built and withdrawn, because neither version met the
criteria of its protocol (validation §2):
- **First version.** The slope's null distribution was simulated directly, with β, η and σ² drawn from the
  posterior. On real records it was conservative: 2.0–3.5% false positives at α = 0.05.
- **Second version.** A studentised bootstrap (Beran 1987; Hall 1992): T = S / s(θ̂), every replicate refitted. In
  simulation it was liberal where the GLS test is (up to 11% at β = 1.5 over 20 years), because both depend on the
  same estimate of β.

Protocols: [SEN_SLOPE_PROTOCOL.md](../validation/simulation/SEN_SLOPE_PROTOCOL.md) and
[SEN_SLOPE_REVISION_PROTOCOL.md](../validation/simulation/SEN_SLOPE_REVISION_PROTOCOL.md).

### Daily sensor records: calendar-month means

On daily data the spectrum of stream concentration is often bilinear: steep (f^−2 to f^−3) at periods shorter than a
break of 7–30 days, from storms and recessions, and close to 1/f beyond (Kirchner and Neal 2013). One power law fitted
to all those short periods overstates the long-period variance a trend's uncertainty depends on. The short and long
parts cannot both be estimated from a few years of daily data: the long-period slope is fixed by the few Fourier
ordinates beyond the break, and comes out too low (validation §19).

`monthly_signal_test` therefore tests calendar-month means. A month is kept if it has values on at least 15 days.
Calendar-month means keep only periods of about 60 days and longer, beyond the break, where one slope holds. The
averaging is modelled exactly. With A the matrix that averages each kept month's days,

```
ȳ = A y,   X̄ = A X,   Cov(ē) = σ² A (K_β + η I) Aᵀ
```

where K_β is the daily 1/f^β covariance, normalised as for a daily record on the same days. Entry (a, b) of
A K_β Aᵀ is the sum of the daily autocovariance over all pairs of days of months a and b, over n_a n_b. It is
computed exactly from the runs of consecutive days, by double cumulative sums of the autocovariance row. The nugget
adds η / n_a to month a. Rows are scaled by √n_a, so the engine, grids, priors and bootstrap are those of the default
test. Gaps and the varying number of days per month enter the covariance and do not bias the test. β is then the
slope at periods of about two months and longer.

## 5. Detectable trend and equivalence

The refit of every replicate keeps x1 in the REML model. Adding θ·x1 to a record then shifts its estimate by
exactly θ and changes nothing else: the standard error, the β posterior and the critical value are unchanged.
Each null replicate therefore also says whether the test would have rejected had the true slope been θ:
|t* + θ/SE*| > c, with c the observed critical value. So, with no extra simulation:

- `power(θ)` is the share of null replicates that would reject;
- `mdt(p)` inverts it: the smallest |θ| detected with power p (in each direction);
- `equivalence(m)` is a two one-sided tests (TOST) statement: the (1 − 2α) confidence interval lies inside ±m;
- `statement(margin=m)` gives the verdict: *detected* (p ≤ α), *no change larger than m* (equivalence shown), or
  *inconclusive*.

The detectable trend is a property of the record's sampling and persistence. It is right on average but uncertain
for any one record (roughly ×0.6 to ×1.7), because it inherits the uncertainty of β.

These are established ideas applied under 1/f noise. Weatherhead et al. (1998) give the number of years needed to
detect a trend under AR(1) noise, and Lettenmaier (1976) the effective sample size of dependent samples. Lettenmaier
(1978) already found that sampling more often than every two weeks adds little to trend detection. Equivalence
tests were argued for in New Zealand water-quality and environmental management by McBride (1999, 2005) and Cole
and McBride (2004).

### Planning a step: `fixcheck`

`fixcheck` asks which step a planned record would detect, before the change is made.

- **Data.** Days on which both sites were sampled, one a month (nearest the 15th), from the last 8 years. For each site,
  every value at or below the common detection limit (the 95th percentile of the reported limits) is set to half that
  limit. One level throughout means that a limit which falls over time does not create a step.
- **Tested quantity.** y = log10 downstream − log10 upstream (sign reversed where higher is better), with an intercept and
  two seasonal harmonics. There is no trend term: with a few years on each side, a step and a trend can hardly be told
  apart.
- **Noise.** β, the white share and the size of the noise come from the existing record (`NoiseModel.from_record`, whose fit
  includes a trend, so that a steady drift does not count as noise).
- **Detectable fall.** B null records are simulated with that noise on the existing and the planned days, and refitted. With
  c the 95th percentile of |t*|, a fall θ is found when t* − θ/SE* < −c. The fall found with 80% power is therefore the
  80th percentile of SE*·(c + t*).
- **Margin.** This treats the estimated noise as known, and 8 years of monthly samples do not determine it well. The fall is
  multiplied by 1.26 on the log scale, a value set on real records
  ([validation §20](validation.md#planning-an-upgrade-does-fixcheck-name-the-right-fall)).
- **Whole effect.** 1 − 10^(−ȳ), the fall if the mean of y went to zero. Removing a share s of what the discharge adds takes
  away the share s of this fall, so the fall needed divided by the whole effect is the share that must go.

## 6. Censored values

The exact censored likelihood needs multivariate normal probabilities with one dimension per non-detect, often
hundreds. Instead:

- **Kriging imputation (approximate EM).** Each non-detect is replaced by its expected value given that it lies
  below its limit and given every other sample, under the fitted 1/f + nugget model with the full mean design: the
  leave-one-out universal-kriging mean and variance, truncated at the limit. Imputations and the REML fit are
  iterated (5 outer steps). A non-detect in a low period is imputed low; one between two high values is imputed
  near its limit.
- **Censoring-aware bootstrap** (`censored_signal_test`). Every null and interval replicate is simulated around
  the fitted mean, censored at the same limits as the data, and re-imputed before it is refitted. The p-value and
  interval therefore carry whatever the censoring does, including a reporting limit that changes over time.
- **Limits for detected samples.** Records often give a limit only for non-detects. `default_limits` uses the
  limit of the nearest non-detect in time, lowered to the value where a reported value lies below it.

## 7. Known-date changes

A planned test of a change at a known date is intervention analysis (Box and Tiao 1975; Hipel and McLeod 1994), here
with 1/f noise in place of ARMA noise.

`change_tests` runs several planned single-column tests through the same calibrated machinery, reusing one engine:

| Column | Builder | Coefficient |
| :--- | :--- | :--- |
| step at t0 | `step_column(t, t0)` | level change at t0 |
| ramp | `ramp_column(t, t0, t1)` | change per year after t0 (until t1) |
| driver | `driver_column(day, value, t, lag_days, smooth_days)` | effect per unit of an external series (fertiliser sales, population), lagged and smoothed |
| C–Q drift | `cq_drift(t, logq)` | change per year of the concentration–flow slope |
| C–Q step | `cq_step(t, logq, t0)` | change of the concentration–flow slope at t0; returns the level step at t0 as a nuisance column, which must go in X0 |

**A trend with a bend** (`bend_test`; validation §20) is y = X0·γ + b₁·min(t − t0, 0) + b₂·max(t − t0, 0) + noise, two lines that meet at a given t0, as Reinsel
et al. (2002) used for ozone. Each answer is an ordinary `signal_test`. The slope since t0, b₂, tests max(t − t0, 0) with min(t − t0, 0) in X0; the bend, b₂ − b₁,
tests the same column with a linear trend in X0. The errors do not depend on the true level, slopes or bend. If t0 were searched, it would not exist under the null
hypothesis and these p-values would be wrong (Davies 1987).

**Against comparison rivers** (`step_against_rivers`, experimental; validation §6). Comparing with unaffected places is
standard in impact assessment (Stewart-Oaten et al. 1986; Underwood 1991) and in economics (Conley and Taber 2011;
Abadie et al. 2010). Null hypothesis: at t0 the river changed no more than comparable rivers do.

1. Every record is cut to the river's years. Its step b_i at t0 is the `signal_test` coefficient of `step_column`,
   with intercept, linear trend, two annual harmonics and its own flow terms in X0. Its SD s_i is that of the
   coefficient over the bootstrap replicates, because the stated SE is off by a factor that depends on β (validation
   §22).
2. With w_i = 1/s_i², the K comparison rivers have mean step c = Σ w b / Σ w and Birge (1932) ratio
   φ = Σ w (b − c)² / (K − 1): how much their steps really scatter, relative to their SDs. φ is not floored at 1: it
   is below 1 when rivers share weather and above 1 when the noise model understates slow noise.
3. T = (b_0 − c) / √(φ (s_0² + 1/Σ w)).
4. Each of the K + 1 rivers takes the river's role in turn. p is the share whose |T| is at least the river's own, so
   level α needs at least 1/α − 1 comparison rivers.

The level holds if the river is like its comparisons apart from the change. Ferman and Pinto (2019) describe what goes
wrong when it is not.

## 8. Unknown-date step scan

`step_scan` asks whether the level changed abruptly at some date in the record.

- **Candidates.** Every sample date leaving at least 15% of samples on each side, thinned to at most 300.
- **Statistic.** At each candidate a step is fitted on top of X0 by the posterior-averaged GLS of §4; the scan
  statistic is the largest t² (a sup-Wald statistic). A likelihood ratio is not used because the REML
  log-determinant changes with the date.
- **Null.** Each replicate draws (β, η, σ²) from the posterior of the fit **without** a step, simulates noise only,
  and re-runs the whole scan. The selected step sits exactly where the noise made its largest slow excursion, so a
  fit with that step reads part of the noise as signal and would make the null too smooth.
- **Date and size.** A second bootstrap simulates the fitted step at the best date and re-scans. The date
  interval is the percentile interval of the re-found dates; the size interval is a basic bootstrap interval, which
  removes the first-order selection bias of the size at the best date.

All candidates and replicates reuse the per-β eigendecompositions: a full scan with B = 499 takes about 15 s at
N ≈ 260.

## 9. Regional pooling

`regional_test` pools one common signal across sites whose noise is correlated through shared weather.

- Each site keeps its own fitted 1/f + nugget model. The sites' fractal parts are joined with one cross-site
  coherence ρ, estimated from the correlation of annual-mean residuals and bias-corrected by simulation (detrending
  and the nugget pull the raw correlation toward zero).
- B joint draws of all sites' noise are simulated on one daily calendar and refitted site by site, as in §4.
- The pooled statistic combines **studentised** site estimates (each divided by its own SE); each site is simulated
  at its pooled β; each draw gets its own coherence, spread like the estimator's error; and the between-site SD
  τ is drawn from its likelihood for the random-effects null.
- The weights use the correlation of the sites' t-values over the same B draws, so the pooled estimates vary with the
  seed. For the common estimate the SD is about √(Q/B) standard errors, Q being the heterogeneity statistic of the
  sites. This is the error from inverting an estimated covariance matrix (Dodelson and Schneider 2013). It is printed
  with the result and falls with B (validation §8).
- Three pooled estimates: `random` (random-effects mean, the headline), `common` (fixed-effect GLS, a test of "no
  change anywhere") and `naive` (independent meta-analysis, for comparison). Per-site shrunken estimates are the
  random-effects BLUPs; per-site β uses an empirical-Bayes normal prior across sites.

## 10. Decomposition and prediction

`decompose` fits all mean-model blocks jointly by GLS under the fitted noise model, then splits the residual into
the best linear prediction (kriging) of the 1/f part and the nugget. The kriged 1/f part is split by period into
`fractal_slow` (periods over a year) and `fractal_fast`. Every component is available at the sample days and on a
daily grid, with variance shares and plug-in standard errors (use the bootstrap test for inference).

`predict` is universal kriging of new samples under the fitted covariance, with prediction intervals.

## 11. Bands, loads and flow normalisation

`decompose_bands` returns joint posterior draws of everything `decompose` estimates, on a daily grid, by
conditional simulation. Each of B draws:

1. takes the noise parameters (β, η) from the REML grid posterior and σ² from its posterior;
2. simulates a daily 1/f series with exactly the model covariance, plus nugget on the sample days;
3. runs the same linear estimator (GLS coefficients, kriged daily residual and its slow band) on the simulated data;
4. adds the difference between the simulated truth and its estimate to the estimate from the real data.

Under the model this is an exact joint draw of coefficients and daily residual. Every output is a function of the
same draws, so the bands are coherent: daily components, the daily concentration (with its lognormal correction),
trend plus slow 1/f, daily loads Q × C, and water-year loads and mean concentrations. The nugget is treated as
measurement error and left out of loads (`nugget_in_load=True` treats it as real within-day variation).

The load bands are experimental. They carry the uncertainty within the model: one noise variance at all flows, and a
power law extended below the shortest gap between grabs. Against sensor-measured loads they were too narrow, because
the noise is larger on high-flow days and the grabs cannot show it at days to weeks (validation §19).

**Flow normalisation** (`flow_normalise=("flow", "sponge")`), per draw:
- the flow and storage blocks for a target day take the values of every grid day with the same calendar date
  (stationary normalisation, as in WRTDS), and the model is averaged over them. The log Q × time column is rebuilt
  as log Q of the source day times the time of the target day, so a drifting concentration–flow slope is kept;
- the fast 1/f part enters as its lognormal mean factor;
- the annual flow-normalised series includes the slow 1/f wander. The **change** is computed with the slow part
  set to zero, from the last against the first full water year, so it measures trend plus C–Q drift only.

**Moving flow window** (`fn_window=w`): year Y is normalised over the flows of years Y−w … Y+w only (EGRET's
generalised flow normalisation; at the ends of the record the window shifts to keep its full width). The same
draws give both normalisations, so the total change splits into a C–Q part (the stationary change) and a
flow-regime part (total / C–Q part).

## 12. Catchment memory

**Flow memory** (`flow_memory`). An exponential store of daily log Q with e-folding memory τ is added to season +
same-day flow + trend, under the 1/f + nugget noise model, and the REML likelihood is profiled over τ (2 days to
5 years). Half-life = τ ln 2, with a profile-likelihood 95% range. Because τ is profiled, the usual χ² reference does
not apply: detection is tested against parametric-bootstrap nulls. A second, slower store (τ ≥ 90 days) is tested
the same way once the first is in the model.

**Travel-time profile and washout** (`ttd_profile`, `pool_ttd`, `washout_envelope`). The residual spectrum is
fitted with the gamma travel-time form S(f) = (1 + (2πf τ0)²)^−α (white input passed through a gamma travel-time
distribution with shape α and scale τ0; Kirchner, Feng and Neal 2000), plus a nugget, by REML, and profiled over τ0
(0.1 to 64 years, maximised over α). After a total input shut-off, concentration declines along the gamma survival
curve with that α and τ0. The envelope is the range of washout curves over the τ0 values in the 95% profile
interval; an interval that reaches the edge of the grid is reported as open ("at least"). `pool_ttd` adds
per-site profiles (a common τ0, each site keeping its own α) and reports a likelihood-ratio heterogeneity p-value.
`TTDProfile.to_dict()` stores a site's profile, so any set of catchments can be re-pooled later without refitting.
With a flow-independent share, the "two-speed" curve removes that share at once and washes out the rest.
The reading of the residual spectrum as travel times assumes white inputs and a conservative solute. Neither can be
checked from concentration and flow, and no washout time has been compared with a real shut-off: experimental.

**Flow-independent share** (`load_apportionment`). The load apportionment model of Bowes et al. (2008),
C = A·Q^(b−1) + C_d·Q^(d−1) with b ∈ [0, 1] (load nearly independent of flow, so diluted) and d ≥ 1 (load rising
with flow), fitted to ln C with seasonal harmonics and a trend multiplying both terms, so that season and
long-term change are not read as flow dependence. Shares of time-averaged concentration and of load are averaged
over the daily flow record. Intervals are parametric-bootstrap percentile intervals whose residual noise is the
1/f + nugget model fitted to the residuals.

## 13. The robust noise option

`noise="robust"` widens the noise model beyond the power law: 24 extra spectral shapes join the β grid with half
the prior mass: broken power laws that steepen or flatten below a 1-, 4- or 10-year period, and two-store
(two-pool Ornstein–Uhlenbeck) recessions with 30–100-day and 3–27-year memories. With `null="h1post"` the null
replicates draw their noise shape and parameters from the posterior of the fit with the tested column, rather than
using one best-fitting shape, which can understate long memory. β is still reported from the power-law family.

## 14. Relation to existing methods

**Persistence and false trends.** That long-term persistence (the Hurst phenomenon) makes standard trend tests
report too many trends is well established in hydrology (Koutsoyiannis 2003; Cohn and Lins 2005), and Kirchner and
Neal (2013) drew the same conclusion for 1/f stream chemistry. `fgta_wq` does not claim that finding; it builds a
test for grab-sample records that takes it into account.

**Existing corrections.** Hamed and Rao (1998) correct the Mann–Kendall variance for short-range autocorrelation;
Hamed (2008) corrects it for long-term persistence (fractional Gaussian noise with a Hurst exponent estimated from
the series). Cohn and Lins (2005) test trends by a likelihood ratio under long-memory noise. Earlier, Lettenmaier (1976) used an effective sample size, and Hirsch and Slack (1984) corrected the Seasonal
Kendall test for dependence between months; its authors found that correction unreliable under strong long-term
persistence. Pre-whitening (Yue, Pilon, Phinney and Cavadias 2002; Serinaldi and Kilsby 2016), effective sample
sizes (Yue and Wang 2004) and block and sieve bootstraps (Önöz and Bayazit 2012; Noguchi, Gel and Duguay 2011) are
the other common corrections; all model short-range dependence only. These methods assume an
evenly spaced, complete series, no white measurement error separate from the persistent part, no covariates (or
only a trend), and they rely on asymptotic distributions. Monthly water-quality records break each assumption:
samples are irregular and gappy, laboratory and grab scatter is large, and flow and season must be in the model.

**What `fgta_wq` does differently.**
- The noise is a daily 1/f^β process sampled on the actual sample days, plus a nugget, so irregular sampling and its
  aliasing are part of the model (§1).
- Any generalised least squares mean model (season, flow, storage, steps) is allowed; inference uses REML
  contrasts orthogonal to it (§1–3).
- The test is calibrated by a parametric bootstrap that re-estimates β, the nugget and the scale in every replicate
  (§4), rather than by asymptotics. The plug-in version of the same test, which corresponds to the asymptotic
  approach, over-rejects in short records (validation §2).

**Long memory in other fields.** Climate science tests trends under long memory by likelihood (Løvsletten and
Rypdal 2016), wavelets (Craigmile, Guttorp and Percival 2004), detrended fluctuation analysis with Monte Carlo
(Rybski and Bunde 2009; Tamazian, Ludescher and Bunde 2015) and Bayesian models of fractional Gaussian noise
(Myrvoll-Nilsen et al. 2019, in R-INLA). Regression with ARMA errors has been used for water-quality trends
(Abaurrea et al. 2011). None of these has been compared with `fgta_wq` yet; the plan is in
[literature_review.md](literature_review.md#test-plan-for-the-third-search).

The ingredients are standard: generalised least squares with a power-law covariance, REML (Patterson and Thompson
1971) and the parametric bootstrap. The contribution is their combination for irregular grab-sample records with
flow covariates, and the evidence that the result is calibrated on real rivers (validation §13 and §18).

**Confidence in direction.** Snelder, Fraser and Whitehead (2022) report C = 1 − p/2 from the (Seasonal)
Mann–Kendall test in place of a significant / not significant verdict, and aggregate it over sites with a
correction for correlation between sites. The site-level C inherits the Mann–Kendall variance, which assumes
independent samples, so in persistent records it is too high in the same way as the p-value. `fgta_wq` reports the
same quantity on the same scale, computed from its calibrated null (§4 item 4). The aggregate over sites (C_T,
the confidence that most sites change in the modal direction) is not reported: in simulation neither Snelder's
formula, with or without the correction of Douglas et al. (2000), nor a version computed from the joint
bootstrap draws of `regional_test` was calibrated when sites share noise (validation §8).

**Antecedent flow (the storage terms).** Using past flow to explain concentration is not new. Vecchia (2003, 2005)
introduced flow anomalies: trailing means of log flow over a year and over 45 days, relative to the long-term mean.
They are the flow terms of the USGS models QWTREND (Vecchia and Nustad 2020) and SEAWAVE-Q (Vecchia, Martin and
Gilliom 2008; Vecchia 2018).
- **Discounted flow:** Wang, Kuhnert and Henderson (2011) use an exponentially discounted flow in load regression.
- **In WRTDS:** Murphy, Hirsch and Sprague (2014) showed that the previous year's flow explains WRTDS residuals for
  nitrate. Zhang and Ball (2017) added 12 antecedent-flow variables to WRTDS and found the long-term flow anomaly
  and an average discounted flow most useful. The USGS package WRTDSplus (DeCicco et al. 2024) adds such a variable
  as a fourth dimension of WRTDS.
- **Ours:** `fgta_wq`'s storage terms (exponential memories of log flow over 90 days and 3 years, §2) are variables
  of this kind.
- **Short-memory errors:** QWTREND and SEAWAVE-QEX also model serial correlation, with periodic ARMA errors and an
  exponential correlation function respectively. Both are short-memory models.

**Estimating β from irregular samples.** Zhang, Harman and Kirchner (2018) compared estimators of the spectral
exponent for irregularly sampled water-quality series.
- **What they found:** interpolation followed by standard estimators is biased, and Lomb–Scargle underestimates β.
  The wavelet method of Kirchner and Neal (2013), which uses Foster's (1996) weighted wavelet transform with an
  aliasing filter (Kirchner 2005), was best. But no method fully accounted for irregular sampling.
- **Other estimators:** continuous-time long-memory models (CARFIMA; Tsai and Chan 2005) give maximum likelihood
  estimates from irregular samples. Haar fluctuation analysis (Lovejoy and Schertzer 2012) reads the exponent from
  how the difference of means over adjacent intervals grows with the interval, and works on irregular series.
- **How `fgta_wq` differs:** it estimates β by REML from the covariance of a daily process sampled on the sample days,
  jointly with a nugget and the mean model, rather than from a spectrum.
- **Comparison:** these estimators and the antecedent-flow models above were compared with `fgta_wq` under a
  protocol written before any result ([COMPETITORS_PROTOCOL.md](../validation/competitors/COMPETITORS_PROTOCOL.md)):
  the β estimators in validation §3, and WRTDSplus, Zhang and Ball's variable and QWTREND in validation §15.
  Hector, the geodesy software with the same noise model, was compared under its own protocol
  ([HECTOR_PROTOCOL.md](../validation/competitors/HECTOR_PROTOCOL.md); validation §3 and §15).

**Flow-based methods.** WRTDS (Hirsch, Moyer and Archfield 2010) models the mean flexibly in time, discharge and
season. Its bootstrap (Hirsch, Archfield and De Cicco 2015) resamples blocks of about 200 days, which cannot carry
persistence at decade scales. WRTDS-K (Zhang and Hirsch 2019) adds an AR(1) residual model. GAM-based trend models
(Murphy et al. 2019) model the mean flexibly; where they model serial correlation it is short-memory (AR(1) or
continuous-time AR(1), the error model of the CAR(1) comparison in validation §2 and §13; GAMs and a structural
state-space model are compared on real New Zealand placebos in validation §20). `fgta_wq` borrows the flow-normalisation idea of WRTDS
and the generalised flow normalisation of Choquette et al. (2019), and replaces the short-memory error model with
the 1/f model. Validation §2, §13 and §15 compare them on the same records.

## 15. References

- Abaurrea, J., Asín, J., Cebrián, A. C. and García-Vera, M. A. (2011). Trend analysis of water quality series based
  on regression models with correlated errors. *Journal of Hydrology* 400, 341–352.
- Abadie, A., Diamond, A. and Hainmueller, J. (2010). Synthetic control methods for comparative case studies:
  estimating the effect of California's tobacco control program. *Journal of the American Statistical Association*
  105(490), 493–505. doi:10.1198/jasa.2009.ap08746.
- Akritas, M. G., Murphy, S. A. and LaValley, M. P. (1995). The Theil–Sen estimator with doubly censored data and
  applications to astronomy. *Journal of the American Statistical Association* 90, 170–177.
- Alexander, R. B., Smith, R. A. and Schwarz, G. E. (1993). Correction of stream quality trends for the effects of
  laboratory measurement bias. *Water Resources Research* 29, 3821–3833.
- Bayazit, M. and Önöz, B. (2007). To prewhiten or not to prewhiten in trend analysis? *Hydrological Sciences Journal*
  52(4).
- Beaulieu, C. and Killick, R. (2018). Distinguishing trends and shifts from memory in climate data. *Journal of
  Climate* 31, 9519–9543.
- Beck, M. W., de Valpine, P., Murphy, R. and Wren, I. (2022). Multi-scale trend analysis of water quality using error
  propagation of generalized additive models. *Science of the Total Environment* 802, 149927.
- Beran, R. (1987). Prepivoting to reduce level error of confidence sets. *Biometrika* 74, 457–468.
- Birge, R. T. (1932). The calculation of errors by the method of least squares. *Physical Review* 40(2), 207–227.
  doi:10.1103/PhysRev.40.207.
- Blewitt, G., Kreemer, C., Hammond, W. C. and Gazeaux, J. (2016). MIDAS robust trend estimator for accurate GPS
  station velocities without step detection. *Journal of Geophysical Research: Solid Earth* 121, 2054–2068.
- Bloomfield, P. and Nychka, D. (1992). Climate spectra and detecting climate change. *Climatic Change* 21, 275–287.
- Bos, M. S. Hector, version 3.2.3 (`hector-ts`): a collection of programs to analyse geodetic time series.
  Software, https://gitlab.com/machielsimonbos/hector-ts (accessed 28 December 2026).
- Bos, M. S., Fernandes, R. M. S., Williams, S. D. P. and Bastos, L. (2013). Fast error analysis of continuous GNSS
  observations with missing data. *Journal of Geodesy* 87, 351–360.
- Bowes, M. J., Smith, J. T., Jarvie, H. P. and Neal, C. (2008). Modelling of phosphorus inputs to rivers from
  diffuse and point sources. *Science of the Total Environment* 395, 125–138.
- Box, G. E. P. and Tiao, G. C. (1975). Intervention analysis with applications to economic and environmental
  problems. *Journal of the American Statistical Association* 70, 70–79.
- Buishand, T. A. (1982). Some methods for testing the homogeneity of rainfall records. *Journal of Hydrology* 58,
  11–27.
- Burt, T. P., Howden, N. J. K., Worrall, F. and Whelan, M. J. (2008). Importance of long-term monitoring for
  detecting environmental change: lessons from a lowland river in south east England. *Biogeosciences* 5, 1529–1535.
- Choquette, A. F., Hirsch, R. M., Murphy, J. C., Johnson, L. T. and Confesor, R. B. (2019). Tracking changes in
  nutrient delivery to western Lake Erie: approaches to compensate for variability and trends in streamflow.
  *Journal of Great Lakes Research* 45, 21–39.
- Cohn, T. A. and Lins, H. F. (2005). Nature's style: naturally trendy. *Geophysical Research Letters* 32, L23402.
- Cole, R. G. and McBride, G. (2004). Assessing impacts of dredge spoil disposal using equivalence tests: implications
  of a precautionary (proof of safety) approach. *Marine Ecology Progress Series* 279, 63–72.
- Conley, T. G. and Taber, C. R. (2011). Inference with "difference in differences" with a small number of policy
  changes. *Review of Economics and Statistics* 93(1), 113–125. doi:10.1162/REST_a_00049.
- Craigmile, P. F., Guttorp, P. and Percival, D. B. (2004). Trend assessment in a long memory dependence model using
  the discrete wavelet transform. *Environmetrics* 15, 313–335.
- Cucci, D. A., Voirol, L., Kermarrec, G., Montillet, J.-P. and Guerrier, S. (2023). The generalized method of
  wavelet moments with exogenous inputs: a fast approach for the analysis of GNSS position time series. *Journal of
  Geodesy* 97, 14.
- Darken, P. F., Zipper, C. E., Holtzman, G. I. and Smith, E. P. (2002). Serial correlation in water quality
  variables: estimation and implications for trend analysis. *Water Resources Research* 38(7), 1117.
- Davidson, R. and MacKinnon, J. G. (2007). Improving the reliability of bootstrap tests with the fast double
  bootstrap. *Computational Statistics & Data Analysis* 51, 3259–3281.
- Davies, R. B. (1987). Hypothesis testing when a nuisance parameter is present only under the alternative.
  *Biometrika* 74, 33–43. doi:10.1093/biomet/74.1.33.
- De Cicco, L. A., Sprague, L. A., Murphy, J. C., Riskin, M. L., Falcone, J. A., Stets, E. G., Oelsner, G. P. and
  Johnson, H. M. (2017). *Water-quality and streamflow datasets used in the Weighted Regressions on Time,
  Discharge, and Season (WRTDS) models to determine trends in the Nation's rivers and streams, 1972–2012* (ver.
  1.1). U.S. Geological Survey data release, https://doi.org/10.5066/F7KW5D4H.
- DeCicco, L. A., Diebel, M. W., Podzorski, H. L., Murphy, J. C. and Hirsch, R. M. (2024). *WRTDSplus: extensions
  to the WRTDS method* (version 1.0.0). U.S. Geological Survey software release, https://doi.org/10.5066/P14PE5AN.
- Dodelson, S. and Schneider, M. D. (2013). The effect of covariance estimator error on cosmological parameter
  constraints. *Physical Review D* 88, 063537. https://doi.org/10.1103/PhysRevD.88.063537.
- Douglas, E. M., Vogel, R. M. and Kroll, C. N. (2000). Trends in floods and low flows in the United States:
  impact of spatial correlation. *Journal of Hydrology* 240, 90–105.
- Dumont, M., Kittridge, M. and McDowell, R. (2026). Gw-detect-power: a Python package to predict the detectability of
  land management changes on freshwater contaminants despite lag. *Journal of Open Source Software* 11(123), 9390.
- Dupas, R., Minaudo, C., Gruau, G., Ruiz, L. and Gascuel-Odoux, C. (2018). Multidecadal trajectory of riverine
  nitrogen and phosphorus dynamics in rural catchments. *Water Resources Research* 54, 5327–5340.
- Esterby, S. R. (1996). Review of methods for the detection and estimation of trends with emphasis on water quality
  applications. *Hydrological Processes* 10, 127–149.
- Fang, K., Caers, J. and Maher, K. (2024). Modeling continental US stream water quality using long-short term memory
  and weighted regressions on time, discharge, and season. *Frontiers in Water* 6, 1456647.
- Fatichi, S., Barbosa, S. M., Caporali, E. and Silva, M. E. (2009). Deterministic versus stochastic trends: detection
  and challenges. *Journal of Geophysical Research: Atmospheres* 114, D18.
- Ferman, B. and Pinto, C. (2019). Inference in differences-in-differences with few treated groups and
  heteroskedasticity. *Review of Economics and Statistics* 101(3), 452–467. doi:10.1162/rest_a_00759.
- Foreman-Mackey, D., Agol, E., Ambikasaran, S. and Angus, R. (2017). Fast and scalable Gaussian process modeling with
  applications to astronomical time series. *The Astronomical Journal* 154, 220.
- Foster, G. (1996). Wavelets for period analysis of unevenly sampled time series. *The Astronomical Journal* 112,
  1709–1729.
- Goutali, D. and Chebana, F. (2024). Multivariate overall and dependence trend tests, applied to hydrology.
  *Environmental Modelling & Software* 179, 106090.
- Franzke, C. (2012). Nonlinear trends, long-range dependence, and climate noise properties of surface temperature.
  *Journal of Climate* 25, 4172–4183.
- Granger, C. W. J. and Newbold, P. (1974). Spurious regressions in econometrics. *Journal of Econometrics* 2,
  111–120.
- Graves, T., Gramacy, R. B., Franzke, C. L. E. and Watkins, N. W. (2015). Efficient Bayesian inference for natural
  time series using ARFIMA processes. *Nonlinear Processes in Geophysics* 22, 679–700.
- Guo, D. et al. (2020). A data-based predictive model for spatiotemporal variability in stream water quality.
  *Hydrology and Earth System Sciences* 24, 827–847.
- Hall, P. (1992). *The Bootstrap and Edgeworth Expansion*. Springer, New York.
- Hamed, K. H. (2008). Trend detection in hydrologic data: the Mann–Kendall trend test under the scaling
  hypothesis. *Journal of Hydrology* 349, 350–363.
- Hamed, K. H. (2009). Exact distribution of the Mann–Kendall trend test statistic for persistent data. *Journal of
  Hydrology* 365, 86–94.
- Hamed, K. H. (2016). The distribution of Spearman's rho trend statistic for persistent hydrologic data.
  *Hydrological Sciences Journal* 61, 214–223.
- Hamed, K. H. and Rao, A. R. (1998). A modified Mann–Kendall trend test for autocorrelated data. *Journal of
  Hydrology* 204, 182–196.
- Harvey, D. I., Leybourne, S. J. and Taylor, A. M. R. (2007). A simple, robust and powerful test of the trend
  hypothesis. *Journal of Econometrics* 141, 1302–1330.
- Hébert, R., Rehfeld, K. and Laepple, T. (2021). Comparing estimation techniques for temporal scaling in
  palaeoclimate time series. *Nonlinear Processes in Geophysics* 28, 311–328.
- Helsel, D. R. (2012). *Statistics for Censored Environmental Data Using Minitab and R*, 2nd edn. Wiley, Hoboken.
- Helsel, D. R., Hirsch, R. M., Ryberg, K. R., Archfield, S. A. and Gilroy, E. J. (2020). *Statistical Methods in
  Water Resources*. U.S. Geological Survey Techniques and Methods 4-A3.
- Helske, J., Nyblom, J., Ekholm, P. and Meissner, K. (2013). Estimating aggregated nutrient fluxes in four Finnish
  rivers via Gaussian state space models. *Environmetrics* 24, 237–247.
- Hipel, K. W. and McLeod, A. I. (1994). *Time Series Modelling of Water Resources and Environmental Systems*.
  Elsevier, Amsterdam.
- Hirsch, R. M. and Slack, J. R. (1984). A nonparametric trend test for seasonal data with serial dependence. *Water
  Resources Research* 20, 727–732.
- Hirsch, R. M., Archfield, S. A. and De Cicco, L. A. (2015). A bootstrap method for estimating uncertainty of
  water quality trends. *Environmental Modelling & Software* 73, 148–166.
- Hirsch, R. M., Moyer, D. L. and Archfield, S. A. (2010). Weighted regressions on time, discharge, and season
  (WRTDS). *Journal of the American Water Resources Association* 46, 857–880.
- Hirsch, R. M., Slack, J. R. and Smith, R. A. (1982). Techniques of trend analysis for monthly water quality
  data. *Water Resources Research* 18, 107–121.
- Hussain, M. M. and Mahmud, I. (2019). pyMannKendall: a python package for non parametric Mann Kendall family of
  trend tests. *Journal of Open Source Software* 4, 1556.
- Kallache, M., Rust, H. W. and Kropp, J. (2005). Trend assessment: applications for hydrology and climate research.
  *Nonlinear Processes in Geophysics* 12, 201–210.
- Kelly, B. C., Becker, A. C., Sobolewska, M., Siemiginowska, A. and Uttley, P. (2014). Flexible and scalable methods
  for quantifying stochastic variability in the era of massive time-domain astronomical data sets. *The Astrophysical
  Journal* 788, 33.
- Khaliq, M. N., Ouarda, T. B. M. J., Gachon, P., Sushama, L. and St-Hilaire, A. (2009). Identification of
  hydrological trends in the presence of serial and cross correlations: a review of selected methods and their
  application to annual flow regimes of Canadian rivers. *Journal of Hydrology* 368, 117–130.
- Kirchner, J. W. (2003). A double paradox in catchment hydrology and geochemistry. *Hydrological Processes* 17,
  871–874.
- Kirchner, J. W. (2005). Aliasing in 1/f^α noise spectra: origins, consequences, and remedies. *Physical Review E*
  71, 066110.
- Kirchner, J. W. and Neal, C. (2013). Universal fractal scaling in stream chemistry and its implications for
  solute transport and water quality trend detection. *PNAS* 110, 12213–12218.
- Kirchner, J. W., Feng, X. and Neal, C. (2000). Fractal stream chemistry and its implications for contaminant
  transport in catchments. *Nature* 403, 524–527.
- Koirala, S. R., Gentry, R. W., Perfect, E., Mulholland, P. J. and Schwartz, J. S. (2011). Hurst analysis of
  hydrologic and water quality time series. *Journal of Hydrologic Engineering* 16, 717–724.
- Koutsoyiannis, D. (2003). Climate change, the Hurst phenomenon, and hydrological statistics. *Hydrological
  Sciences Journal* 48, 3–24.
- Koutsoyiannis, D. and Montanari, A. (2007). Statistical analysis of hydroclimatic time series: uncertainty and
  insights. *Water Resources Research* 43, W05429.
- Kundzewicz, Z. W. and Robson, A. J. (2004). Change detection in hydrological records – a review of the methodology.
  *Hydrological Sciences Journal* 49, 7–19.
- Laaha, G. and Laimighofer, J. (2026). Trend or persistence: what are we really detecting in annual low-flow time
  series? EGU General Assembly 2026, abstract EGU26-13518.
- Lamon, E. C., Qian, S. S. and Richter, D. D. (2004). Temporal changes in the Yadkin River flow versus suspended
  sediment concentration relationship. *Journal of the American Water Resources Association* 40, 1219–1229.
- Langbein, J. (2017). Improved efficiency of maximum likelihood analysis of time series with temporally correlated
  errors. *Journal of Geodesy* 91, 985–994.
- Lefkir, M., Vaughan, S., Huppenkothen, D., Uttley, P. and Anilkumar, V. (2025). Modelling variability power spectra
  of active galaxies from irregular time series. *Monthly Notices of the Royal Astronomical Society*,
  doi:10.1093/mnras/staf532. Software: Pioran.jl, https://github.com/mlefkir/Pioran.jl.
- Lettenmaier, D. P. (1976). Detection of trends in water quality data from records with dependent observations.
  *Water Resources Research* 12, 1037–1046.
- Lettenmaier, D. P. (1978). Design considerations for ambient stream quality monitoring. *Water Resources Bulletin* 14,
  884–902.
- Lettenmaier, D. P. (1988). Multivariate nonparametric tests for trend in water quality. *Water Resources
  Bulletin* 24, 505–512.
- Lovejoy, S. and Schertzer, D. (2012). Haar wavelets, fluctuations and structure functions: convenient choices for
  geophysics. *Nonlinear Processes in Geophysics* 19, 513–527.
- Ludescher, J., Bunde, A. and Schellnhuber, H. J. (2017). Statistical significance of seasonal warming/cooling
  trends. *Proceedings of the National Academy of Sciences* 114, E2998–E3003.
- Løvsletten, O. and Rypdal, M. (2016). Statistics of regional surface temperatures after 1900: long-range versus
  short-range dependence and significance of warming trends. *Journal of Climate* 29, 4057–4068.
- Mastrandrea, M. D. et al. (2010). *Guidance Note for Lead Authors of the IPCC Fifth Assessment Report on
  Consistent Treatment of Uncertainties*. Intergovernmental Panel on Climate Change.
- McBride, G. B. (1999). Equivalence tests can enhance environmental science and management. *Australian and New
  Zealand Journal of Statistics* 41, 19–29.
- McBride, G. B. (2005). *Using Statistical Methods for Water Quality Management: Issues, Problems and Solutions*.
  Wiley, Hoboken.
- McBride, G. B. (2019). Has water quality improved or been maintained? A quantitative assessment procedure.
  *Journal of Environmental Quality* 48, 412–420.
- McDowell, R. W., Noble, A., Kittridge, M., Ausseil, O., Doscher, C. and Hamilton, D. P. (2024). Monitoring to
  detect changes in water quality to meet policy objectives. *Scientific Reports* 14, 1914.
- Morton, R. and Henderson, B. L. (2008). Estimation of nonlinear trends in water quality: an improved approach using
  generalized additive models. *Water Resources Research* 44(7).
  doi:10.1029/2007WR006191.
- Mudelsee, M. (2000). Ramp function regression: a tool for quantifying climate transitions. *Computers & Geosciences*
  26, 293–307.
- Mudelsee, M. (2019). Trend analysis of climate time series: a review of methods. *Earth-Science Reviews* 190,
  310–322.
- Murphy, J. C., Hirsch, R. M. and Sprague, L. A. (2014). Antecedent flow conditions and nitrate concentrations in
  the Mississippi River basin. *Hydrology and Earth System Sciences* 18, 967–979.
- Murphy, R. R., Perry, E., Harcum, J. and Keisman, J. (2019). A generalized additive model approach to evaluating
  water quality: Chesapeake Bay case study. *Environmental Modelling & Software* 118, 1–13.
- Myrvoll-Nilsen, E., Fredriksen, H.-B., Sørbye, S. H. and Rypdal, M. (2019). Warming trends and long-range dependent
  climate variability since year 1900: a Bayesian approach. *Frontiers in Earth Science* 7, 214.
- Noguchi, K., Gel, Y. R. and Duguay, C. R. (2011). Bootstrap-based tests for trends in hydrological time series, with
  application to ice phenology data. *Journal of Hydrology* 410, 150–161.
- Oelsner, G. P., Sprague, L. A., Murphy, J. C., Zuellig, R. E., Johnson, H. M., Ryberg, K. R., Falcone, J. A., Stets,
  E. G., Vecchia, A. V., Riskin, M. L., De Cicco, L. A., Mills, T. J. and Farmer, W. H. (2017). *Water-quality trends
  in the Nation's rivers and streams, 1972–2012: data preparation, statistical methods, and trend results*. U.S.
  Geological Survey Scientific Investigations Report 2017–5006, https://doi.org/10.3133/sir20175006.
- Onderka, M., Mrafková, L., Krein, A. and Hoffmann, L. (2012). Long-term persistence of stream nitrate
  concentrations (memory effect) inferred from spectral analysis and detrended fluctuation analysis. *Water, Air, &
  Soil Pollution* 223, 241–252.
- Pettitt, A. N. (1979). A non-parametric approach to the change-point problem. *Journal of the Royal Statistical
  Society, Series C (Applied Statistics)* 28, 126–135.
- Önöz, B. and Bayazit, M. (2012). Block bootstrap for Mann–Kendall trend test of serially dependent data.
  *Hydrological Processes* 26, 3552–3560.
- Patterson, H. D. and Thompson, R. (1971). Recovery of inter-block information when block sizes are unequal.
  *Biometrika* 58, 545–554.
- Reinsel, G. C., Weatherhead, E. C., Tiao, G. C., Miller, A. J., Nagatani, R. M., Wuebbles, D. J. and Flynn, L. E. (2002).
  On detection of turnaround and recovery in trend for ozone. *Journal of Geophysical Research: Atmospheres* 107(D10).
  doi:10.1029/2001JD000500.
- Rybski, D. and Bunde, A. (2009). On the detection of trends in long-term correlated records. *Physica A* 388,
  1687–1695.
- Sayginsoy, Ö. and Vogelsang, T. J. (2011). Testing for a shift in trend at an unknown date: a fixed-b analysis of
  heteroskedasticity autocorrelation robust OLS-based tests. *Econometric Theory* 27, 992–1025.
- Scarsbrook, M. R., McBride, C. G., McBride, G. B. and Bryers, G. G. (2003). Effects of climate variability on
  rivers: consequences for long term water quality analysis. *Journal of the American Water Resources Association*
  39, 1435–1447.
- Schulz, M. and Mudelsee, M. (2002). REDFIT: estimating red-noise spectra directly from unevenly spaced paleoclimatic
  time series. *Computers & Geosciences* 28, 421–426.
- Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. *Journal of the American
  Statistical Association* 63, 1379–1389.
- Serinaldi, F. and Kilsby, C. G. (2016). The importance of prewhitening in change point analysis under persistence.
  *Stochastic Environmental Research and Risk Assessment* 30(2).
- Serinaldi, F., Kilsby, C. G. and Lombardo, F. (2018). Untenable nonstationarity: an assessment of the fitness for
  purpose of trend tests in hydrology. *Advances in Water Resources* 111, 132–155.
- Snelder, T., Fraser, C., Larned, S. and Whitehead, A. (2021). *Guidance for the analysis of temporal trends in
  environmental data*. NIWA Client Report 2021017WN, prepared for Horizons Regional Council and MBIE Envirolink.
- Snelder, T. H., Fraser, C., Larned, S. T., Monaghan, R., De Malmanche, S. and Whitehead, A. L. (2022). Attribution
  of river water-quality trends to agricultural land use and climate variability in New Zealand. *Marine and
  Freshwater Research* 73, 1–19.
- Snelder, T. H., Fraser, C. and Whitehead, A. L. (2022). Continuous measures of confidence in direction of
  environmental trends at site and other spatial scales. *Environmental Challenges* 9, 100601.
- Snelder, T. H., Larned, S. T., Fraser, C. and De Malmanche, S. (2022). Effect of climate variability on water
  quality trends in New Zealand rivers. *Marine and Freshwater Research* 73, 20–34.
- Sørbye, S. H., Myrvoll-Nilsen, E. and Rue, H. (2019). An approximate fractional Gaussian noise model with O(n)
  computational cost. *Statistics and Computing* 29, 821–833.
- Sørbye, S. H., Myrvoll-Nilsen, E. and Rue, H. (2026). Bayesian identification of early warning signals for
  long-range dependent climatic time series. arXiv:2602.09731.
- Stewart-Oaten, A., Murdoch, W. W. and Parker, K. R. (1986). Environmental impact assessment: "pseudoreplication" in
  time? *Ecology* 67(4), 929–940. doi:10.2307/1939815.
- Tamazian, A., Ludescher, J. and Bunde, A. (2015). Significance of trends in long-term correlated records. *Physical
  Review E* 91, 032806.
- Theil, H. (1950). A rank-invariant method of linear and polynomial regression analysis, I, II and III.
  *Proceedings of the Koninklijke Nederlandse Akademie van Wetenschappen* 53, 386–392, 521–525, 1397–1412.
- Tsai, H. and Chan, K. S. (2005). Maximum likelihood estimation of linear continuous time long memory processes
  with discrete time data. *Journal of the Royal Statistical Society B* 67, 703–716.
- Tyralis, H. and Koutsoyiannis, D. (2011). Simultaneous estimation of the parameters of the Hurst–Kolmogorov
  stochastic process. *Stochastic Environmental Research and Risk Assessment* 25, 21–33.
- Underwood, A. J. (1991). Beyond BACI: experimental designs for detecting human environmental impacts on temporal
  variations in natural populations. *Marine and Freshwater Research* 42(5), 569–587. doi:10.1071/MF9910569.
- Uttley, P., McHardy, I. M. and Papadakis, I. E. (2002). Measuring the broad-band power spectra of active galactic
  nuclei with RXTE. *Monthly Notices of the Royal Astronomical Society* 332, 231–250.
- Vecchia, A. V. (2003). *Water-quality trend analysis and sampling design for streams in North Dakota*. U.S.
  Geological Survey Water-Resources Investigations Report 2003–4094, https://doi.org/10.3133/wri034094.
- Vecchia, A. V. (2005). *Water-quality trend analysis and sampling design for streams in the Red River of the North
  Basin, Minnesota, North Dakota, and South Dakota, 1970–2001*. U.S. Geological Survey Scientific Investigations
  Report 2005–5224, https://doi.org/10.3133/sir20055224.
- Vecchia, A. V. (2018). *Model methodology for estimating pesticide concentration extremes based on sparse
  monitoring data*. U.S. Geological Survey Scientific Investigations Report 2017–5159,
  https://doi.org/10.3133/sir20175159.
- Vecchia, A. V. and Nustad, R. A. (2020). *Time-series model, statistical methods, and software documentation for
  R–QWTREND, an R package for analyzing trends in stream-water quality* (ver. 1.2, March 2023). U.S. Geological
  Survey Open-File Report 2020–1014, https://doi.org/10.3133/ofr20201014.
- Vecchia, A. V., Martin, J. D. and Gilliom, R. J. (2008). Modeling variability and trends in pesticide
  concentrations in streams. *Journal of the American Water Resources Association* 44, 1308–1324.
- Vogelsang, T. J. (1998). Trend function hypothesis testing in the presence of serial correlation. *Econometrica* 66,
  123–148.
- Wang, C. and Chan, K.-S. (2018). Quasi-likelihood estimation of a censored autoregressive model with exogenous
  variables. *Journal of the American Statistical Association* 113, 1135–1145.
- Wang, Y.-G., Kuhnert, P. and Henderson, B. (2011). Load estimation with uncertainties from opportunistic sampling
  data – a semiparametric approach. *Journal of Hydrology* 396, 148–157.
- Weatherhead, E. C. et al. (1998). Factors affecting the detection of trends: statistical considerations and
  applications to environmental data. *Journal of Geophysical Research* 103(D14), 17149–17161.
- Wellen, C., Van Cappellen, P., Gospodyn, L., Thomas, J. L. and Mohamed, M. N. (2020). An analysis of the sample
  size requirements for acceptable statistical power in water quality monitoring for improvement detection.
  *Ecological Indicators* 118, 106684.
- Wilks, D. S. (2016). "The stippling shows statistically significant grid points": how research results are
  routinely overstated and overinterpreted, and what to do about it. *Bulletin of the American Meteorological
  Society* 97, 2263–2273.
- Williams, S. D. P. (2003). The effect of coloured noise on the uncertainties of rates estimated from geodetic time
  series. *Journal of Geodesy* 76, 483–494.
- Williams, S. D. P. (2008). CATS: GPS coordinate time series analysis software. *GPS Solutions* 12, 147–153.
- Yue, S. and Wang, C. Y. (2004). The Mann–Kendall test modified by effective sample size to detect trend in serially
  correlated hydrological series. *Water Resources Management* 18, 201–218.
- Yue, S., Pilon, P., Phinney, B. and Cavadias, G. (2002). The influence of autocorrelation on the ability to detect
  trend in hydrological series. *Hydrological Processes* 16, 1807–1829.
- Zhang, Q. and Ball, W. P. (2017). Improving riverine constituent concentration and flux estimation by accounting
  for antecedent discharge conditions. *Journal of Hydrology* 547, 387–402.
- Zhang, Q. and Hirsch, R. M. (2019). River water-quality concentration and flux estimation can be improved by
  accounting for serial correlation through an autoregressive model. *Water Resources Research* 55, 9705–9723.
- Zhang, Q., Harman, C. J. and Kirchner, J. W. (2018). Evaluation of statistical methods for quantifying fractal
  scaling in water-quality time series with irregular sampling. *Hydrology and Earth System Sciences* 22,
  1175–1192.
- Zhang, Q., Hirsch, R. M., DeCicco, L. A. and Murphy, J. C. (2026). Fifteen years of WRTDS for advancing
  water-quality science: a review of methodological developments and global applications. *Environmental Science &
  Technology* 60, 11170–11182.
- Zhao, K. et al. (2019). Detecting change-point, trend, and seasonality in satellite time series data to track abrupt
  changes and nonlinear dynamics: a Bayesian ensemble algorithm. *Remote Sensing of Environment* 232, 111181.
