# Every study and every method: what the notebooks must cover

The complete list of what is rerun in notebooks under [PROTOCOL.md](PROTOCOL.md). Each row of the study tables is
one study: one data notebook, one notebook per method in its "Methods" column, and one comparison notebook. A study
is done when all of its notebooks exist, have run, and their results are in the shared folder.

Status: **built** (notebooks exist and pass a local smoke run; see the README for which smoke runs ran records and which only imported the scripts), **to build**, or **new** (a method not yet compared,
which needs [NEW_METHODS_PROTOCOL.md](NEW_METHODS_PROTOCOL.md) before it runs on study data).

Where it runs: **Py** (Python in Colab), **R** (R packages, called from the Colab notebook), **Win** (Windows only:
QWTREND, on GitHub's Windows runners as now; the notebook collects and scores the committed outputs).

## Methods

Every method compared anywhere, the notebook folder it lives in, and the studies that use it.

### fgta_wq (`10_fgta_wq/`)

| Method | Studies |
| :--- | :--- |
| `signal_test`: as measured, flow-adjusted, flow- and storage-adjusted; noise default, robust, `h1post` | S02–S08, S16–S18, S20–S22, R01–R09, R13–R17, W04, N02, N04–N10 |
| `censored_signal_test` | S05, R06, N08 |
| `estimate_beta` (E1) | S01, C01 |
| `step_scan` | S08, R03, R06 |
| `regional_test`, `aggregate_direction` | S09, S10, R05, N05 |
| `decompose`, `decompose_bands`, `predict`, flow normalisation | S11–S14, S23, W01–W04, N01 |
| memory, washout, load apportionment | S15, R06 |
| `detectable_trend`, `mdt`, `equivalence` | S03, S04, R08, N12 |
| Sen and seasonal Sen slopes (LWP rule, ATS) | S19, N09, R16 |
| `fixcheck` | N11 |

### Mann–Kendall family (`20_mann_kendall/`)

| Method | Software | Status | Studies |
| :--- | :--- | :--- | :--- |
| Mann–Kendall | `baselines.py` | built for S02 | S02, R01 |
| Seasonal Kendall (Hirsch, Slack and Smith 1982) | `baselines.py` | built for S02 | S02, R01 |
| Seasonal Kendall with the Hirsch–Slack (1984) covariance correction | `rkt` (checked against `trend::csmk.test`) | new (R) | S02, R01, N07 |
| Kendall test with LWP-TRENDS rules (seasonal if Kruskal–Wallis says so) | MannKS port | built for N06, N07, N10 (inside the original scripts) | N06, N07, N10 |
| Censored Kendall, LWP-TRENDS rules | MannKS port | built for N08 | N08 |
| Block-bootstrap Kendall (MannKS), and the seasonal cycle bootstrap | MannKS 0.8.0 | built for N07 | N07 |
| Hamed and Rao (1998) | `baselines.py` | built for S02 | S02, R01 |
| Hamed (2008), long-term persistence | `baselines.py` | built for S02 | S02, R01 |
| Yue and Wang (2004), effective sample size | `modifiedmk`, `pyMannKendall` | new | S02, R01 |
| Pre-whitening (Kulkarni and von Storch 1995) | `modifiedmk` | new | S02, R01 |
| Trend-free pre-whitening (Yue et al. 2002); bias-corrected pre-whitening (Hamed 2009) | `modifiedmk` | new (R) | S02, R01 |
| TFPW of Wang and Swail (2001), VCTFPW (Wang et al. 2015), 3PW (Collaud Coen et al. 2020) | `mannkendall` (the 3PW authors' code) | new | S02, R01 |
| TFPWcu (Serinaldi and Kilsby 2016) | written from the paper, behind a gate | new | S02, R01 |
| Block-bootstrap Mann–Kendall (Önöz and Bayazit 2012) | `modifiedmk::bbsmk` | new | S02, R01 |
| Sieve-bootstrap Mann–Kendall and t (Noguchi, Gel and Duguay 2011) | `funtimes::notrend_test` | new | S02, R01 |
| Correlated Seasonal Kendall (Hipel and McLeod 1994) | `pyMannKendall` | new | S02, R01 |
| Partial Mann–Kendall with flow as covariate (Libiseller and Grimvall 2002) | `trend::partial.mk.test` | new | S02, R01 |
| Regional Kendall | `rkt` | new | S09, R05 |
| Multisite Mann–Kendall (Lettenmaier 1988) | `trend::mult.mk.test` | new | S09, R05 |
| Censored Seasonal Kendall (USGS `restrend::censSeaken`) | `restrend` | new (R) | S05, N08 |
| Kendall test with the Akritas–Theil–Sen slope (USGS `smwrQW::kendallATS.test`; NADA2 `cenken`, `censeaken`) | `smwrQW`, `NADA2` | new (R) | S05, N08 |

### USGS methods (`30_usgs/`)

| Method | Software | Status | Studies |
| :--- | :--- | :--- | :--- |
| WRTDS, flow-normalised change (`runPairs`) | EGRET 3.0.12 | built for W01, W02, W04, W04C (R) | W01, W02, W04, W04C |
| WRTDS bootstrap test (WBT; `runPairsBoot`) | EGRETci | built for W04 (R) | W04 (arena A, B) |
| WRTDS-K (`WRTDSKalman`) | EGRET | built for W01, W02, W04, W04C (R) | W01, W02, W04 (arena D), W04C |
| Generalised flow normalisation (GFN) | EGRET | built for W02 (R) | W02 |
| WRTDSplus with long-term and mid-term flow anomalies (C1, C1b), with average discounted flow (C2) | WRTDSplus 1.0.0 | built for C02 (R; WRTDSplus pinned by commit, `waterData` 1.0 by checksum) | C02 |
| QWTREND (C3) | R–QWTREND 2018 V4 | built for C03 (Win: GitHub Windows runner results, collected) | C03 |
| ESTREND: Seasonal Kendall and Tobit regression (Schertz, Alexander and Ohe 1991) | `restrend` | new (R) | S05, R01, S02 (storage scenarios) |
| SEAWAVE-Q | `seawaveQ` (CRAN archive) | new (R); built for pesticides, so checked for applicability first | R01, S02 (storage scenarios) |
| LOADEST (`rloadest`), loadflex composite method | `rloadest`, `loadflex` | new (R) | W04C, N01 |
| OLS with moving-block bootstrap ("WBT-like" stand-in used before the real WBT) | `baselines.py` | built for S02 | S02, R01 |

### Regression and smoothing (`40_regression/`)

| Method | Software | Status | Studies |
| :--- | :--- | :--- | :--- |
| OLS t-test | `baselines.py` | built for S02 | S02, R01 |
| GLS with continuous-time AR(1) errors and a nugget | `baselines.py` | built for S02 | S02, R01, N11, N12 |
| Regression with ARMA(p, q) errors (Abaurrea et al. 2011) | `statsmodels` | new | S02, R01 |
| GAM with baytrends' settings (gam2) | `mgcv` via baytrends rules | built for N07 (R) | N07 |
| GAM with continuous-time AR(1) errors (`gamm`) | `mgcv` | built for N07 (R) | N07 |
| Basic structural model (Harvey 1989) | `statsmodels` | built for N07 | N07 |
| Half-limit substitution, independent-errors Tobit imputation | `baselines.py` | built for S05 | S05 |
| Censored autoregression with covariates | `carx` (CRAN archive) | new (R) | S05, N08 |
| Pettitt (1979) and Buishand (1982) change-point tests | `trend` | new (R) | S08 |
| EnvCpt | `EnvCpt` | new (R) | S08 |

### Other fields (`50_other_fields/`)

| Method | Software | Status | Studies |
| :--- | :--- | :--- | :--- |
| Hector (geodesy): power-law + white noise, MLE | Hector 3.2.3 (`hector-ts` from PyPI, installed at run time, never vendored) | built for C04 | C04 |
| Bayesian trend with fractional Gaussian noise | R-INLA | new (R) | S02 |
| Fixed-b and Harvey–Leybourne–Taylor tests | written from the papers | new | S02, R01 |
| MIDAS (geodesy) | the authors' Fortran (Nevada Geodetic Laboratory release), gated by its own test output | new | S19 |
| Weatherhead et al. (1998) years-to-detect formula | formula | new (no runs; a table beside S03, S04) | S03, S04 |

### Estimators of β (`60_beta/`)

| Method | Software | Status | Studies |
| :--- | :--- | :--- | :--- |
| E1 `fgta_wq` REML | this package | built for S01, C01 | S01, C01 |
| E2 weighted wavelet Z-transform spectrum with the Kirchner and Neal (2013) aliasing filter | Pyleoclim 1.3.1 (`wwz_psd`) | built for C01 | C01 |
| E3 CARFIMA(1, H, 0) | `carfima` | built for C01 (R; its optimizer is unseeded, so it differs run to run) | C01 |
| E4 Lomb–Scargle slope | `astropy` | built for C01 | C01 |
| E5 Haar structure function, and the authors' RScaling code | written here; RScaling v1.0.0 (Zenodo, md5-checked) | built for C01 (R for RScaling) | C01 |
| E6 Hector | Hector 3.2.3 | built for C04 (H3) | C01, C04 |
| Pioran (Gaussian-process power spectrum); PSRESP | `Pioran.jl` (Julia); PSRESP written from the paper, not gated | new | C01 |

## Studies

### Simulation (truth known)

| ID | Study | Script(s) | docs/validation.md | Methods | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| S01 | β accuracy | `simulation/beta_accuracy.py` | §3 | E1 | built |
| S02 | Trend test: false positives, power, coverage | `trend_calibration.py`, `standard_methods.py` | §2 | fgta_wq, OLS, OLS block bootstrap, Seasonal Kendall, Hamed–Rao, Hamed 2008, GLS CAR(1); new: Hirsch–Slack SK, Yue–Wang, PW, TFPW, TFPWcu, VCTFPW, 3PW, block-bootstrap MK, sieve bootstrap, correlated SK, partial MK (storage scenarios), ARMA errors, INLA fGn, fixed-b | built, with the new methods |
| S03 | Detectable trend and equivalence | `detectable_trend.py` | §4 | fgta_wq; Weatherhead table | built; Weatherhead table in S03W (`50_other_fields/S03W_weatherhead.ipynb`) |
| S04 | Monitoring design | `monitoring_design.py` | §4 | fgta_wq; Weatherhead table | built; Weatherhead table in S03W |
| S05 | Censored values | `censoring.py` | §5 | fgta_wq censored, half-limit, Tobit; new: `carx`, `censSeaken`, `kendallATS.test`, ESTREND Tobit | built, with the new methods |
| S06 | Known-date step power | `known_date_power.py` | §6 | fgta_wq | built |
| S07 | C-Q slope changes | `change_tests.py` | §6 | fgta_wq | built |
| S08 | Unknown-date step scan | `step_scan.py` | §7 | fgta_wq; new: Pettitt, Buishand, EnvCpt | built, with the new methods |
| S09 | Regional pooling | `regional_pooling.py` | §8 | fgta_wq pooled, naive; new: regional Kendall, multisite MK | built, with the new methods |
| S10 | Aggregate direction | `aggregate_direction.py` | §8 | fgta_wq C_T, Snelder normal approximations | built |
| S11 | Decomposition recovery | `decomposition_recovery.py` | §9 | fgta_wq | built |
| S12 | Component and load bands | `uncertainty_bands.py`, `bands_flow_variance.py` | §10 | fgta_wq | built |
| S13 | Flow-normalised change | `flow_normalised_change.py` | §10 | fgta_wq | built |
| S14 | Moving flow window | `moving_flow_window.py` | §10 | fgta_wq | built |
| S15 | Catchment memory | `catchment_memory.py` (flow, ttd, sources) | §11 | fgta_wq | built |
| S16 | Robust noise | `robust_noise.py` | §12 | fgta_wq default and robust | built |
| S17 | Steep long periods | `steep_long_periods.py` | §12 | fgta_wq | built |
| S18 | Stress tests | `stress_tests.py` | §12 | fgta_wq default and robust | built |
| S19 | Sen slope option and its revision (failed) | `sen_slope.py`, `sen_stage1.py`, `sen_slope_revision.py`, `sen_slope_diagnosis.py` | §2 | Sen test, studentised Sen test, GLS; new: MIDAS | built, with MIDAS (amendment 14) |
| S20 | GLS level study | `gls_calibration.py` | §2 | fgta_wq | built |
| S21 | Long records, monthly means | `long_record.py`, `long_record_report.py` | §19 | fgta_wq | built |
| S22 | Long-period β from monthly means | `long_beta.py` | §19 | fgta_wq | built |
| S23 | Load bands in simulation | `load_bands_sim.py` | §19 | fgta_wq | built |
| S24 | Two-slope option (failed) and its study | `twoslope_*.py` | §19 | the withdrawn two-slope engine | built |
| S25 | Run time and memory | `run_time.py` | user guide §14 | fgta_wq | built (Colab's hardware differs: reported, not compared) |

### Real USGS records

| ID | Study | Script(s) | docs/validation.md | Methods | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R01 | Placebo calibration, 77 records | `usgs/placebo_calibration.py` | §13 | fgta_wq, OLS, OLS block bootstrap, GLS CAR(1); add: Seasonal Kendall, Hamed–Rao, Hamed 2008, and the new Mann–Kendall family, ARMA errors, fixed-b, ESTREND, SEAWAVE-Q (if applicable) | built, with the new methods (ESTREND and SEAWAVE-Q not applicable: amendments 6, 13) |
| R02 | Trend designs (placebo and detectable trend) | `usgs/trend_designs.py` | §13 | fgta_wq flow designs | built |
| R03 | Injected changes | `usgs/injected_trends.py` | §14 | fgta_wq site report | built |
| R04 | C-Q drift | `usgs/cq_drift.py` | §6 | fgta_wq | built |
| R05 | Regional pooling, Chesapeake | `usgs/regional.py` | §8 | fgta_wq; new: regional Kendall, multisite MK | built, with the new methods |
| R06 | Site reports, 78 records | `usgs/site_reports.py` | §16 | fgta_wq site report | built |
| R07 | Specification range | `usgs/specification_range.py` | §17 | fgta_wq | built |
| R08 | Monitoring design check | `usgs/monitoring_design_check.py` | §4 | fgta_wq | built |
| R09 | Seasonal noise variance | `usgs/seasonal_variance.py` | §12 | fgta_wq | built |
| R10 | Long sensor records | `usgs/sensor_longrecord.py`, `sensor_catalogue_lengths.py` | §19 | fgta_wq | built |
| R11 | Load bands on USGS records | `usgs/load_bands.py` | §19 | fgta_wq | built |
| R12 | Weekly grabs, nitrate follow-up | `usgs/weekly_grab.py` | §3 | fgta_wq, Haar | built |
| R13 | Out-of-sample test, 25 sites | `holdout/`, with `trend_designs.py` and `injected_trends.py` | §18 | fgta_wq | built |
| R14 | USGS published national trends | `usgs/national_trends.py` | §15 | fgta_wq against the published WRTDS results | built |
| R15 | Dated wastewater changes (EPA; Water Quality Portal) | `usgs/dated_changes.py`, `dated_changes_wqp.py` | §21 | fgta_wq | built (from the committed selections: the selection stage reads the EPA's bulk files for every state and is not rerun) |
| R16 | Sen placebo (revision, real records) | `usgs/sen_placebo_revision.py` | §2 | studentised Sen test | built |
| R17 | Sensor two-slope sites (chosen, not run) | `usgs/sensor_twoslope.py` | §19 | none (option withdrawn) | listed only |

### Against WRTDS and other competitors

| ID | Study | Script(s) | docs/validation.md | Methods | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| W01 | Prediction of held-out samples, development records | `wrtds/compare_prediction.py`, `wrtds.R` | §15 | WRTDS, WRTDS-K, fgta_wq | built |
| W02 | Loads and flow-normalised change; GFN | `wrtds/loads_and_flow_normalisation.py`, `egret_flux.R`, `egret_gfn.R` | §15 | WRTDS, WRTDS GFN, fgta_wq | built (`egret_flux.R` calls WRTDSKalman unseeded, EGRET's default, as the documented run did: run unchanged, so WRTDS-K loads differ by Monte Carlo noise) |
| W03 | Richer flow terms for prediction | `wrtds/prediction_flow_terms.py` | §15 | fgta_wq | built |
| W04 | Head-to-head on 120 fresh records: arenas A (5 noise generators), B (injected changes), D (fresh prediction) | `wrtds/head_to_head.py`, `head_to_head.R`, `prediction_fresh.py`, `wrtds.R` | §15 | WRTDS + WBT, WRTDS-K, fgta_wq | built |
| W04C | Head-to-head arena C: annual loads at 32 sensor sites | `wrtds/sensor_loads.py`, `head_to_head.R` | §15 | WRTDS, WRTDS-K, fgta_wq; new: LOADEST, loadflex | built, with LOADEST and loadflex |
| C01 | Estimators of β (study 1) | `competitors/beta_estimators.py`, `carfima_fit.R`, `haar_rscaling.R` | §3 | E1–E6; new: Pioran, PSRESP | built, with Pioran and PSRESP (amendment 17) |
| C02 | WRTDS with antecedent flow (study 2) | `competitors/antecedent.py`, `antecedent.R` | §15 | WRTDSplus C1, C1b, C2; fgta_wq with LTFA (secondary); fgta_wq, WRTDS and WRTDS-K from W04 and W04C | built |
| C03 | QWTREND | `competitors/qwtrend_*.R/py`, `.github/workflows/qwtrend*.yml` | §15 | QWTREND (Win), fgta_wq; fgta_wq and WRTDS from W04 | built (collect and score) |
| C04 | Hector comparison H1–H3 | `competitors/hector_compare.py` | §15 | Hector, fgta_wq | built |

### New Zealand records

| ID | Study | Script(s) | docs/validation.md | Methods | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| N01 | Loads against high-frequency sensors | `nz/high_frequency_loads.py` | §19 | fgta_wq; new: LOADEST, loadflex | built, with LOADEST and loadflex |
| N02 | Trend tests on sensor records | `nz/sensor_trends.py` | §19 | fgta_wq | built |
| N03 | Sensor spectra (two-slope check) | `nz/sensor_spectra.py` | §19 | fgta_wq | built |
| N04 | Council records: describe, reports, placebo | `nz/inventory.py`, `nz_reports.py`, `trend_designs.py` (`FGTA_SITES=nz`) | §20 | fgta_wq | built |
| N05 | LAWA North Island: reports, regions, placebo, pooling | `nz/lawa_data.py`, `lawa_regions.py`, `nz_reports.py`, `trend_designs.py` (`FGTA_SITES=lawa`) | §20 | fgta_wq | built |
| N06 | LAWA's published trends | `nz/lawa_trend_comparison.py` | §20 | LWP-TRENDS Kendall and Sen, fgta_wq | built |
| N07 | Kendall placebo and other competitors | `nz/kendall_placebo.py`, `competitors.py`, `competitors_gam.R` | §20 | LWP-TRENDS Kendall, MannKS block bootstrap and cycle bootstrap, GAM (baytrends), GAM AR(1), basic structural model, fgta_wq; new: Hirsch–Slack SK | built (rkt not applicable: amendment 16) |
| N08 | Censored placebo | `nz/censored_placebo.py` | §20 | LWP-TRENDS censored Kendall, fgta_wq censored; new: `censSeaken`, `kendallATS.test`, `carx` | built, with the new censored methods (amendment 15) |
| N09 | Sen placebo | `nz/sen_placebo.py` | §2 | Sen test, MannKS Sen slopes | built |
| N10 | Trend continuation, stages 1 and 2 | `nz/trend_continuation.py`, `trend_continuation_stage2.py` | §20 | LWP-TRENDS Kendall, fgta_wq | built |
| N11 | `fixcheck` | `nz/fixcheck_check.py` | §20 | fgta_wq, OLS, GLS AR(1) | built |
| N12 | Can monitoring detect a 30% fall? | `nz/monitoring_power.py`, `monitoring_power_explore.py` | §20 | McDowell et al. (2024) power calculation, `gw-detect-power`, fgta_wq | built |

## Not applicable, with the reason

- **WRTDS on S02's pure-noise scenarios.** WRTDS needs a daily flow record; those scenarios have none. WRTDS's
  false-positive rate is measured where it applies: W04 arena A, on real templates with WRTDS's own surfaces.
- **WRTDS on the placebo tests (R01, N07).** WRTDS has no term for an external covariate, so it cannot test a
  placebo. That is why W04 arena A tests it on simulated nulls instead.
- **Machine-learning predictors** (random forest, XGBoost, LSTM): they give no trend test (literature review).

## Order of building

1. Done: every study of the tables above has its notebooks (W04, W04C, C02 and C03 with their own modules; the
   others through the generic runner `vnb/script.py`, which reruns the original scripts unchanged).
2. Next: [NEW_METHODS_PROTOCOL.md](NEW_METHODS_PROTOCOL.md) (approved 29 December 2026), then the new methods (status **new**), first in S02 and R01: the Mann–Kendall
   family and the USGS tests on real and simulated records.

Each new method runs only after NEW_METHODS_PROTOCOL.md states its settings and pass criteria.
