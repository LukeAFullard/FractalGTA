# Repository assessment against the three goals

Assessed 2026-12-16 against three goals:

1. **An accurate β**
2. **A reliable trend assessment for fractal series**
3. **A decomposition**: climate (WRTDS-like flow) + sponge + what is left

Every verdict points to a reproducible script. Numbers come from `studies/fgta_wq/validation/` (simulation),
`studies/fgta_wq/usgs/` (77 USGS series) and `review/` (the earlier test of the v5 methodology document).

## 1. Verdicts

### Keep: the main line

| Item | Goal | Why |
| :--- | :---: | :--- |
| `src/fgta_wq/engine.py`, `estimate_beta` | 1 | Alias-exact REML on actual sample spacing, with posterior median and profile CI. Since roadmap A3 (Beta(1.2, 3) nugget-fraction prior): all-β RMSE 0.204 at 25 yr (was 0.253), bias at β = 1 +0.08 (was +0.19); CI coverage 95–100%. Best estimator in the repository over β 0–1.5 and nugget 0–0.5 (0.215 vs 0.251 for the `fgta_scaling` GP on identical data), and about 30× faster |
| `fgta_scaling.estimate_reml_bochner_gp` | 1 | The best estimator at β ≈ 0.5–0.75 (RMSE 0.11–0.16). Biased +0.25 to +0.48 at β ≤ 0.25 and poor with large nuggets, so second overall (A3). Its value is as a cross-check, and for bilinear-break testing and its robust (Student-t) mode. Its Beta(1.2, 3) nugget prior is what fixed `fgta_wq`'s bias |
| `fgta_wq.changes` (`change_tests`, steps, ramps, drivers, C–Q changes) | 2 | Roadmap B1. Pre-specified change tests, all calibrated (3–7% under null). A known-date step is about 3.5–4× more detectable than a linear trend. The drift-protected C–Q test stops gradual drift being attributed to a date (18% → 4.3%) |
| QA-replicate nugget anchor (`nugget_prior=`) | 1 | The biggest single gain in β accuracy: persistent-zone RMSE 0.14–0.19 instead of 0.18–0.26. 27 of 77 USGS series have replicates |
| `src/fgta_wq/trend.py`, `signal_test` | 2 | Near nominal across fractal, storage-driven and heavy-tailed noise: 4–8% false positives (9% under 2-OU), CI coverage 89–95%. Every standard test gives 12–86% on the same data (§2.1). Fast enough for a 77-series study. Accepts any single test column: trend, known-date step, driver, C–Q interaction. Each result also gives its minimum detectable trend, power curve and an equivalence statement at no extra cost (C3, guide §4d) |
| `fgta_stage1` frequentist Case A/B | 2 | An independent implementation with a different covariance (decoupled-roughness intrinsic variogram), and equally well calibrated: 2–8% false positives (10.5% under 2-OU), with similar power (18–21% vs 17%). Keep it as the reference cross-check, and as the Bayesian (credible-interval / Bayes-factor) route; its Case B unknown-date test is now matched by the much faster `fgta_wq.step_scan` (B3). Not the primary engine: about 4 s per fit, so a full bootstrap takes minutes to hours per series, and its β is unreliable at β ≈ 0.5 (RMSE 0.74) |
| `src/fgta_wq/decompose.py` | 3 | Additive, sums exactly, daily reconstruction. Same-day flow R² 0.99 and sponge 0.86–0.98 in simulation. Slow and fast 1/f parts separated |
| `src/fgta_wq/design.py` (`flow_features`) | 2, 3 | Causal storage filters with a burn-in check. On real rivers the sponge cuts trend SEs by 35–47% for DOC, TP, SSC and turbidity |
| Same-day flow always in the mean model when storm grabs are present | 1, 2 | 45% of USGS grabs are storm-targeted. With Q in the model, β on all grabs equals β on routine grabs (median difference −0.01) |
| `review/` (T1–T7) | — | Independent record of what the v5 claims did and did not reproduce. Keep as the audit trail |
| `tests/` (46 fast tests pass) | — | Includes the Stage-0 numerical proofs, which remain the reference for the covariance mathematics |

### Needs more work

| Item | Goal | Work needed |
| :--- | :---: | :--- |
| Misspecified noise | 2 | **Done (A2), guide §3.2a.** Optional `noise="robust", null="h1post"`: broken-power-law and 2-OU shapes in the average, null drawn from the H1 posterior. ≤ 7% on every `trend_calibration` DGP (2-OU 10% → 5%) at about half the power, so it is a sensitivity check, not the default. Open: a spectrum flat at sub-annual scales and steep beyond a few years gives 19–27% for every variant; even with the true shape on offer it needs 99% prior weight to be calibrated. Monthly grabs cannot separate that from a trend |
| Regional pooling (`fgta_wq.regional_test`, B2) | 1, 2 | Built and simulation-checked: 2.5–9.5% false positives with correlated sites, against 28–43% for a standard meta-analysis. Doubles power at coherence 0.5; quadruples it for independent sites. Remaining work: bring the pooled test from about 7–9% to nominal at moderate coherence |
| Censoring | 1, 2 | **Done (C2), guide §4e.** Kriging imputation under the fitted 1/f model plus a bootstrap whose replicates are censored at the same limits: calibrated at 30% and 50% censoring with a falling limit (within one point of uncensored data), where the old Tobit gave up to 10.7% and half-limit substitution 18%. β reads +0.03 to +0.08 high on censored data. The 77-series table still uses the old Tobit; only Potomac NH4 (flow-adjusted) and Kansas NH4 change |
| Catchment memory (`fgta_wq.memory`, C5) | 3 | **Done, guide §4f.** Flow-memory half-life (detection calibrated, 4% false alarms), zero-input washout envelopes from Kirchner's gamma travel-time spectrum (single sites give only "at least"; pooling catchments narrows it), and the flow-independent share of nutrients (unbiased, intervals cover 0.92–0.96). Open: the pooling heterogeneity test has almost no power; flow-independent ≠ effluent (groundwater nitrate reads 100%); water ages need a tracer |
| Standard site report (`fgta_wq.site_report`, C6) | 1, 3 | **Done, guide §4g.** One call per record gives the summary, a nine-panel figure each panel titled with its question and answer, and a table row; the final 78-series USGS table (`final_usgs_table.md`) is built from it. Open: the figure is static (no interactive version); per-site washout times are mostly lower limits until catchments are pooled |
| Unknown-date step detection | 2 | **Done (B3), guide §5b.** `fgta_wq.step_scan`: a sup-t scan on the grid engine, seconds to minutes per series instead of an hour. Calibrated (2.0–6.3% false positives in simulation) with a null from the no-step posterior; the H1-based null over-rejected (8–9%). The limit is power: at β ≈ 1 a 1-SD step is found 11% of the time, against 67% with the date known. Use it to find where to look, then test documented dates with `change_tests` |
| Speed of `signal_test` at large N | 2 | B = 299 at N ≈ 700 takes minutes per series. Fine for a 77-series study, slow for a national one. Reuse eigendecompositions across sites with identical sampling, or use low-rank updates |
| Decomposition uncertainty | 3 | Components carry plug-in SEs only. Add conditional-simulation bands for the slow parts and for daily loads |
| Twins / reference-site normalisation (notebook) | 2 | Halves SE when references share forcing, but gives a 22.8% false-trend rate if references trend on their own (review T5). Needs a reference-trend screen before use |
| STP regime-flip (notebook) | 2 | The C–Q interaction is a real anthropogenic signature. But a gradual drift is flagged as a dated flip 28% of the time (review T4). Needs a gradual-drift alternative, then calibration with `signal_test` |

### Retire (or keep only as a benchmark comparator)

| Item | Goal | Why |
| :--- | :---: | :--- |
| Plug-in p-values of any kind (notebook cosine-GLS, "full-sample REML-GLS", averaged BMA p-values, Birch and legacy-depletion tests) | 2 | 7–11% false positives at nominal 5% |
| Standard tests on persistent data (OLS, WRTDS-style block bootstrap, Seasonal Kendall, Hamed–Rao MK, CAR(1)/GAM errors) | 2 | Over-reject on every fractal DGP (§2.1). Keep them only as comparators |
| `fgta_stage1.flow_covariates` | 2, 3 | Superseded by `fgta_wq.flow_features` (adds storage filters and burn-in checks) |
| `fgta_scaling` MAD-Haar and multitaper-NUFFT estimators | 1 | Benchmark comparators only. Spectral and wavelet β on monthly grabs are biased low by ~0.5 (review T2) |
| Subsampling to `max_n` 200–280 with storm-pair priority (notebook) | 1, 2 | Unnecessary now that full fits are fast. It over-weights storm grabs |
| Oracle QA anchor (notebook benchmark) | 1 | Centred on the true nugget, so its accuracy cannot be achieved with real duplicates |
| 30-day and 90-day storage filters together | 2, 3 | r ≈ 0.99 in the trend band: one covariate, not two |

### Housekeeping

- `scripts/validate_usgs.py` and `scripts/benchmark_scaling.py` belong with `fgta_scaling`. Move them to
  `studies/fgta_scaling/` with their outputs, mirroring `studies/fgta_wq/`.
- `docs/fgta_end_to_end_plan_v5.md` still names `fgta_stage1` as the Stage 1 engine, with its benchmark gates
  unrun. Add an amendment recording that `fgta_wq` now plays that role and which gates its studies meet.
- `pyproject.toml` is still named `fgta-stage1`. Rename it when the package boundaries settle.

## 2. Evidence

### 2.1 Trend tests on identical simulated data

`benchmark_vs_standard.py`: 200 records per row, generated exactly as in `trend_calibration.py` (25 yr, ~255 irregular
monthly grabs). Every test gets the same mean model (season [+ same-day Q, Q², S90, S1095 for the storage DGPs]).
The `fgta_wq` column is the bootstrap rate from `trend_calibration_output.txt` (300 records from the same generator
and seeds; the first 200 are the ones used here). **Rows with trend 0 are false-positive rates; the target is 5%.**

| DGP | trend | OLS | WRTDS-style block bootstrap | Seasonal Kendall | Hamed–Rao MK | CAR(1) GLS | `fgta_stage1` LR (χ²) | `fgta_stage1` bootstrap | **`fgta_wq`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1/f, β = 0.5 | 0 | 16.5% | 14.5% | 14.5% | 18.0% | 12.0% | 2.0% | 2.0% | **8.0%** |
| 1/f, β = 1.0 | 0 | 62.5% | 48.5% | 59.0% | 38.5% | 24.0% | 6.5% | 4.5% | **4.3%** |
| 1/f, β = 1.5 | 0 | 85.5% | 66.5% | 84.5% | 52.0% | 29.0% | 7.5% | 3.0% | **6.3%** |
| two-pool OU (misspecified) | 0 | 74.0% | 56.0% | 71.5% | 42.0% | 30.0% | 10.5% | 10.5% | **9.0%** |
| 1/f + Student-t outliers | 0 | 62.5% | 48.0% | 61.0% | 40.0% | 24.5% | 6.0% | 2.5% | **3.7%** |
| storage-dominated | 0 | 74.5% | 60.5% | 59.0% | 32.5% | 19.5% | 5.0% | 1.5% | **6.0%** |
| storage-moderate | 0 | 60.5% | 43.0% | 46.0% | 28.5% | 18.0% | 7.0% | 7.5% | **6.0%** |
| 1/f, β = 1.0 | 1 SD | 78.0% | 71.5% | 78.0% | 66.0% | 45.5% | 21.0% | 18.0% | **17.3%** |
| storage-moderate | 1 SD | 76.0% | 65.5% | 59.5% | 45.5% | 43.5% | 20.5% | 21.0% | **17.0%** |

Monte Carlo SE ≈ 1.5 points at 5% (200 records). Notes:
- The block bootstrap mimics the WRTDS Bootstrap Test's 200-day blocks on a parametric fit; it is not EGRET itself.
- The `fgta_stage1` bootstrap column is a warp-speed estimate of the size of its bootstrap test (one draw per record).
- The high "power" of the standard tests in the last two rows is not usable. At their nominal 5% they also reject
  24–86% of trendless records, so a rejection carries little information.

**Reading:** ignoring persistence (OLS, Seasonal Kendall) gives false trends in 60–85% of records at β ≥ 1. The
usual remedies are not enough:
- short blocks (the WRTDS-style bootstrap): 49–67%;
- rank-autocorrelation correction (Hamed–Rao): 39–52%;
- continuous-time AR(1) errors, as in GAM trend packages: 24–30%.

Only the two fractal-aware tests hold near 5%.

### 2.2 β estimators on identical simulated data

> **Superseded for `fgta_wq` by roadmap A3.** The table below used the old flat nugget prior. With the
> Beta(1.2, 3) default, on a wider design (β 0–1.5, nugget 0–0.5; `a3_beta_prior.py`), the all-β RMSE is
> `fgta_wq` 0.215 against the `fgta_scaling` GP's 0.251. Details are in `docs/fgta_wq_guide.md` §3.1a.

`benchmark_vs_standard.py`, pure 1/f DGPs with a 25% nugget, 25 yr monthly, trend in the mean model; 200 records each.

| true β | `fgta_wq` (posterior median) | `fgta_scaling` REML-Bochner GP | `fgta_stage1` MLE |
| :---: | :---: | :---: | :---: |
| 0.5 | bias −0.07, RMSE 0.246 | bias +0.08, **RMSE 0.138** | bias +0.15, RMSE 0.740 |
| 1.0 | bias +0.19, RMSE 0.275 | bias +0.08, **RMSE 0.259** | bias +0.03, RMSE 0.318 |
| 1.5 | bias −0.01, **RMSE 0.179** | bias +0.03, RMSE 0.272 | bias −0.01, RMSE 0.289 |
| mean RMSE | 0.233 | **0.223** | 0.449 |
| time per fit | ≈ 0.1 s | ≈ 3 s | ≈ 2 s (one model) |

There are two good β estimators, and each is stronger at a different end. Report both, and treat disagreement
greater than the CI width as a reason to look harder at that series. `fgta_stage1`'s β is not reliable at low β. That
does not hurt its trend test, which integrates over the noise parameters.

### 2.3 What specifying the change buys (`step_vs_trend_power.py`)

Pure 1/f¹ + 25% nugget, 25 yr of monthly grabs, 150 trials. The same total change (1 SD of y) is added, then
tested with the calibrated `signal_test` (B = 199):

| Truth | Tested as | Detected (p_boot < 0.05) |
| :--- | :--- | :---: |
| no change | step at mid-record | 6.7% (false positives) |
| linear trend | linear trend | 18.0% |
| step at mid-record | linear trend (wrong shape) | 14.7% |
| step at mid-record | step at the known date | **62.7%** |
| step at year 18 | step at the known date | **64.7%** |

**Under 1/f noise, a change whose date and shape are specified in advance is about 3.5–4× more detectable than a
generic linear trend.** A step has most of its energy above the lowest frequencies, where natural wander is weaker.
A 25-year linear trend sits exactly where 1/f noise is strongest. This is the quantitative case for
hypothesis-driven attribution (intervention dates, driver series), and against "is there any trend?" screening.

## 3. New things worth trying (ranked by value per effort)

1. **Placebo calibration on real rivers: done (roadmap A1), passed.** The `fgta_wq` bootstrap rejects 5.0% of 924
   placebo tests on the 77 series, against CAR(1) 8.1%, block bootstrap 11.0% and OLS 17.2%
   (`docs/fgta_wq_guide.md` §3.4). Original idea: On each USGS series, test an *independent* simulated 1/f covariate, or a
   step at a random date, as `x1`. The truth is then known to be zero, so the rejection rate measures calibration on real
   data. Naive tests are expected to fail badly here (spurious regression). This is the single most convincing piece
   of evidence the method could add.
2. **Hypothesis-driven change tests: done (roadmap B1).** Known-date steps and ramps, driver series (fertiliser, livestock, population
   served, point-source returns) and C–Q interaction terms, all through `signal_test`. §2.3 shows why: specifying
   the shape and date multiplies power. Add small helpers (`step_column`, `ramp_column`, `interaction_column`).
3. **Regional partial pooling: done (roadmap B2),** as `fgta_wq.regional_test` (guide §5a). The cross-site
   correlation proved decisive: ignoring it gives 28–43% false regional trends in simulation, and on the Chesapeake
   sites it would have declared regional SRP and NH4 declines that the calibrated pooling does not support.
4. **Head-to-head with WRTDS-K / EGRET: done (roadmap A4),** guide §4a. On 77 USGS series, 44,682 held-out grabs:
   - fgta_wq (sponge + kriged 1/f) has median skill +10% over WRTDS for random gaps and +5% for whole held-out years.
     It is the best of five methods in 44 and 48 of 77 series, and beats WRTDS-K in 82% and 71%.
   - WRTDS-K's 90% intervals cover only 84–86%; fgta's cover 91%.
   - Flow-normalised trends agree (Spearman 0.81). The WRTDS trend lies inside the fgta 95% CI in 76 of 77 series.
   - The parametric fgta mean model alone is worse than the WRTDS surface. The hybrid follow-up (guide §4a.1) found
     that a richer parametric flow model (cubic log Q, season- and time-varying C–Q, sponge) with the 1/f residual
     reaches +16% / +11% and is the best method in 60 and 51 of 77 series. The WRTDS surface + 1/f hybrid does not
     help for whole held-out years. The richer flow terms (`flow_features(rich=True)`) keep the trend test calibrated on
     real rivers (placebo 5.0%) and give the same trends (Spearman 0.98), so they are recommended with the sponge.
5. **Misspecification-robust noise family: done (roadmap A2),** guide §3.2a. Broken-power-law and 2-OU shapes in
   the average, with a posterior null, give ≤ 7% on every simulated DGP (2-OU 10% → 5%), at about half the power.
   Offered as a sensitivity check. A low-frequency-steepening spectrum remains unidentifiable from monthly grabs.
6. **Loads: done (roadmap C1),** guide §4b. `decompose_bands` gives joint posterior draws of the daily
   decomposition, concentration and loads. Water-year loads are calibrated in simulation (90% bands cover
   0.89–0.90) and agree with WRTDS-K on 59 USGS series (median total 0.98), with a median annual band of ±15%.
   **Flux trends: done,** guide §4c. Flow-normalised (WRTDS-style) flux and concentration from the same draws, with
   a band on the first-to-last change: calibrated in simulation (0.905–0.95 against 0.891, 5–9% flagged under no
   change), and in agreement with WRTDS on 59 series (FNConc r 0.85, FNFlux r 0.72; every clear FN flux change has
   WRTDS's sign). A moving flow window (`fn_window`, guide §4c.1) handles a changing flow regime and splits the
   change into C–Q and flow-regime parts, calibrated in simulation; the flow-regime part is model-dependent at
   extreme flows, so check it against the plain design.
7. **Unknown-date steps: done (roadmap B3),** guide §5b. `step_scan` is calibrated (2.0–6.3% false positives in
   simulation) and fast. Not knowing the date costs most of the power at β ≈ 1 (a 1-SD step: 11% against 67%).
   On 77 USGS series, 9 show an abrupt change (3.9 expected by chance), 6 beyond a linear trend (not above
   chance). Abrupt changes are rare in these rivers; most change is gradual.
8. **Equivalence reporting: done (roadmap C3),** guide §4d. Every `signal_test` result now gives its minimum
   detectable trend, power curve and a TOST "no change larger than m" statement from its own replicates, correct
   on average in simulation. On the 77 USGS series the typical MDT80 is about ±35% per decade (sponge-normalised),
   and only 4 series rule out ±10% per decade. "No significant trend" can now be reported as what it is: usually
   "smaller than about ±35% per decade", rarely "no change".
9. **Censored data: done (roadmap C2),** guide §4e. Kriging imputation plus a censoring-aware bootstrap keeps the
   trend test calibrated at 30–50% non-detects with a changing reporting limit, where the old Tobit imputation
   over-rejected (up to 10.7%) and half-limit substitution invented trends.
10. **Catchment memory: done (roadmap C5),** guide §4f. From C and Q alone: how long a wet or dry spell keeps
   acting on concentration (median 1–15 days by species, months to years at a few sites), "at least" washout times
   after a hypothetical total input shut-off (narrower when catchments are pooled: DOC halves in about 7 months,
   SRP takes at least years), and the share of concentration that does not rise with flow. Not available: water
   ages or new/medium/old fractions, which need a tracer with a known input.
11. **One standard report per site: done (roadmap C6),** guide §4g. `site_report` runs every part with the
   recommended defaults and gives a plain-words summary, a figure a scientist can read without the guide, and a
   table row. The final 78-series USGS table: the flow + storage model detects 14 changes (10 decreases), rules
   out ±25% per decade in 30 and is inconclusive in 34; the significant set is unchanged from the first table.

## 4. Is this cutting edge, and is it a more reliable way to report trends?

**Is it more reliable? On the evidence, yes, clearly.**

- On identical simulated records, every trend test in routine use reports false trends 12–86% of the time at a
  nominal 5% whenever the noise is persistent (§2.1). That includes the WRTDS-style 200-day block bootstrap,
  Seasonal Kendall, the "autocorrelation-corrected" Hamed–Rao MK and CAR(1)/GAM-style errors.
  - At β ≈ 1, the median of real USGS series, even the best of them (CAR(1)) is at 24%.
- The two fractal-aware tests in this repository stay near 5%:
  - `fgta_wq.signal_test`: 4–8%, or 9% under the misspecified 2-OU noise;
  - `fgta_stage1`: 1.5–7.5% (bootstrap), or 10.5% under 2-OU.
- This is the practical meaning of Cohn & Lins (2005) and Kirchner & Neal (2013): with 1/f chemistry, standard
  tests find "significant" trends far more often than they should. Here that is quantified on irregular monthly
  grabs with flow covariates and storm-targeted sampling, and fixed with a test whose calibration is checked.

**The honest price is power.** A calibrated test cannot find a generic 1-SD, 25-year linear trend more than about 17% of the
time at β ≈ 1. The standard tests "find" it more often only because they also find trends that are not there. Two
levers raise power legitimately:
1. specifying the change (§2.3: about 3.5–4×);
2. pooling sites and using the sponge for flow-driven constituents (−35 to −47% SE for DOC, TP, SSC and turbidity).

**Is it cutting edge?** The ingredients are known; the combination is not routine practice.

- *Known:* long-range dependence inflates trend significance (Hurst; Cohn & Lins 2005; Hamed 2008). 1/f scaling
  of stream chemistry (Kirchner, Feng & Neal 2000; Kirchner & Neal 2013). Aliasing of sampled 1/f series (Kirchner 2005).
  REML for intrinsic random functions (Kitanidis 1983). WRTDS, its bootstrap test (Hirsch et al. 2015) and its
  AR(1) residual kriging, WRTDS-K (Zhang & Hirsch 2019).
- *Not routine:* operational trend tools for grab samples model serial dependence as short memory: AR(1) in
  WRTDS-K, 200-day blocks in the WRTDS bootstrap, CAR(1) in GAM trend packages. None of them combines
  1. an exact band-limited 1/f covariance evaluated at the actual irregular sampling days,
  2. REML with a bounded nugget,
  3. a bootstrap that re-estimates the memory on every replicate,
  4. flow and multi-year storage covariates, and
  5. a kriged daily decomposition,
  checked for calibration against the tools people use.
- That makes it a defensible **applied-methods contribution** (a hydrology or environmental-statistics journal),
  not a new statistical theory. `fgta_stage1` reaches similar calibration with a more elaborate covariance, which
  confirms the idea rather than competing with it.

**Worth pursuing?** Yes. The real-data placebo test has passed: 5.0% false positives on 924 tests on real
rivers (5.3% with the A3 prior), against 8–17% for the standard methods. The β bias is fixed (A3).

The first pre-specified real-data question (B1) shows what the calibrated machinery is for. On the same 77 series,
the C–Q slope drifted in 31 series against 3.9 expected by chance. The drift is robust to C–Q curvature,
seasonality and storm sampling, and points the same way within each species (TP and SRP mobilisation up). That is
a finding a miscalibrated test could not support, because its false-positive rate would explain a large part of it.

There is a clear publishable core and a short list of things to finish first:
1. ~~the misspecification fix for 2-OU noise~~ done (A2), as a sensitivity option;
2. ~~a head-to-head with WRTDS-K/EGRET on shared sites~~ done (A4): better held-out prediction than WRTDS-K and
   agreeing trends;
3. tightening the regional pooled test (now about 7–9% at moderate coherence) to nominal.

The message to lead with is not "more trends found". It is **"standard tests report false trends at 5–12× the
nominal rate on water-quality records with β ≈ 1; here is a test that does not, a decomposition that says what
drives each series, and a recipe (pre-specified changes, storage covariates, pooling) for getting power back
honestly."**
