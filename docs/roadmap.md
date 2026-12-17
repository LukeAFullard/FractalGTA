# fgta_wq roadmap (from 2026-12-16)

Follows [`repository_assessment.md`](repository_assessment.md). Steps are ordered by how much the conclusions depend on
them: credibility first, then power and attribution, then products. Each step names its exit criterion.

## Phase A — Credibility (before any publication or operational use)

| # | Step | Why | Exit criterion |
| :--- | :--- | :--- | :--- |
| **A1** | **Placebo calibration on the 77 real USGS series** | Every calibration number so far comes from simulators that share the model's noise family. Real rivers are the only test that does not. Testing an *independent* synthetic covariate on real data has a known true answer (zero), so the rejection rate measures calibration with no ground truth needed | `signal_test` placebo false-positive rate within 5% ± 2.5 points pooled over series, and no species clearly above 10%. Standard tests reported alongside |
| A2 | Misspecification-robust noise | 9% FPR under two-pool OU noise in simulation. A1 will show whether this matters on real data | Average over 1/f^β + bilinear (`fgta_scaling`) + 2-OU spectra. `trend_calibration.py` ≤ 7% on all DGPs |
| A3 | Reconcile the β estimators | `fgta_wq` is biased +0.19 at β = 1 (25% nugget), while the `fgta_scaling` GP is better at low β | Understand the cause. Combined or corrected estimator with all-β RMSE ≤ 0.20 at 25 yr |
| A4 | Head-to-head with WRTDS-K / EGRET on shared sites | The community's reference tool | Held-out-sample prediction skill and trend agreement on the 10 sites |

## Phase B — Power and attribution

| # | Step | Why | Exit criterion |
| :--- | :--- | :--- | :--- |
| B1 | Hypothesis-driven change tests: step, ramp, driver and C–Q-interaction helpers plus a worked example | A known-date step is 3.5–4× more detectable than a generic trend (`step_vs_trend_power.py`) | Helpers, tests and a guide section. Placebo-calibrated through A1 |
| B2 | Regional partial pooling of β and trends | Single-site β ±0.25. Single-site trend power ≈ 17% at 1 SD | Pooled species-level trend with cross-site correlation, calibrated in simulation |
| B3 | Unknown-date step scan on the fast engine | Only `fgta_stage1` Case B does this, and slowly | sup-t scan with H1-null bootstrap. FPR ≤ 7% |

## Phase C — Products

| # | Step | Exit criterion |
| :--- | :--- | :--- |
| C1 | Decomposition uncertainty bands (conditional simulation) and daily loads | Bands with ≥ 90% coverage in `decomposition_recovery.py` |
| C2 | Censored (Tobit) likelihood in place of imputation | FPR and bias unchanged at 30% censoring |
| C3 | Minimum detectable trend / equivalence statements per series | Reported in the USGS table |
| C4 | Housekeeping | `studies/fgta_scaling/`, plan v5 amendment, package rename |

## Phase D — Publication

Pre-register the analysis on held-out sites, then draft the applied-methods paper. Lead with "standard tests report
false trends at 5–12× nominal on β ≈ 1 records; here is a calibrated alternative and a decomposition."

## Status

| Step | Status | Result |
| :--- | :--- | :--- |
| A1 | **done: passed** | 924 placebo tests on 77 real series. `fgta_wq` bootstrap 5.0% (95% CI 3.5–6.7, clustered by series), p-values uniform. CAR(1) 8.1%, WRTDS-style block bootstrap 11.0%, OLS 17.2% (29% for trend-like placebos). SSC 10% is driven by one series (Choptank SSC, where all methods over-reject); the other SSC series give 7.4%. `studies/fgta_wq/usgs/placebo_calibration_output.txt` |
| A1 rerun | passed | With the A3 prior: 5.3% (3.8–6.9) |
| A3 | **done: passed** | Cause: a flat nugget-fraction prior with 22% of its mass piled on the cap lets the posterior slide along the β–nugget ridge. New default Beta(1.2, 3) prior on f (as in `fgta_scaling`), plus correct median read-off. All-β RMSE 0.253 → 0.204 and bias at β = 1 +0.19 → +0.08 on the same data. Beats the `fgta_scaling` GP overall (0.215 vs 0.251). Trend calibration unchanged (3.0–9.3%) |
| B1 | **done** | `fgta_wq.changes`: `step_column`, `ramp_column`, `driver_column`, `cq_drift`, `cq_step`, `change_tests`. C–Q tests calibrated (3–5% under null). A drift-protected dated test stops a gradual drift being misattributed to a date (18% → 4.3%). First real-data use: the C–Q slope drifted in 31/77 series (3.9 expected by chance; 38/77 in a robust model, same signs). TP, SRP and DOC slopes steepen and DO slopes fall. See guide §5 |
| B2 | **done, with a caveat** | `fgta_wq.regional_test`: joint parametric bootstrap with cross-site coherence (bias-corrected annual-mean estimate), studentised pooling, pooled-β null, per-draw coherence and τ. Simulation (8 sites): 2.5–9.5% false positives under every null, against 28–43% for a standard meta-analysis with correlated sites. Power for a 1-SD trend: 14% → 60% for independent sites, 16% → 32% at coherence 0.5. Pooled β RMSE 0.21 → 0.15. Caveat: about 7–9% at moderate coherence, not 5%. Chesapeake: guide §5a |
| A4 | **done: passed** | EGRET 3.0.12 vs fgta_wq on 77 series, 44,682 held-out grabs, two CV designs. fgta (sponge + kriged 1/f) median skill +10% (random gaps) and +5% (held-out years) over WRTDS; WRTDS-K +3.3% and −0.8%. fgta beats WRTDS-K in 82% / 71% of series. 90% interval coverage: fgta 0.91, WRTDS 0.88–0.90, WRTDS-K 0.84–0.86. Trends: Spearman 0.81, WRTDS trend inside the fgta CI in 76/77. The fgta parametric mean alone is 7–12% worse than the WRTDS surface. Guide §4a |
| A2 | **done: passed, as an option** | `signal_test(noise="robust", null="h1post")`: broken-power-law and 2-OU shapes plus a posterior null. ≤ 7% on every `trend_calibration` DGP (2-OU 10% → 5%, coverage 84% → 92%), but power at β = 1 falls from 15.5% to 8%, so it is a sensitivity check and the default stays. A spectrum flat at sub-annual scales and steep beyond 2.5 yr gives 19–27% for every variant; with the true shape on offer the test is calibrated only at 99% prior weight. Not identifiable from monthly grabs. Guide §3.2a |
| A4 hybrid | **done** | A richer parametric fgta mean (cubic log Q, log Q × season, log Q × time, sponge, linear trend) with kriged 1/f: +16% (random gaps) and +11% (held-out years) over WRTDS, best of six methods in 60 and 51 of 77 series, 91% interval coverage. A WRTDS surface + 1/f hybrid only matches the old fgta model for gaps (+10%) and fails for whole years (+1%). The sponge carries the whole-year skill. Guide §4a.1 |
| rich flow design | **done: passed** | `flow_features(rich=True)`. 77 series: trends match the current design (Spearman 0.97–0.98, median shift 0.08 SE, SEs equal), A1 placebo 5.0% (3.6–6.5). Recommended with the sponge for decomposition, prediction and the sponge-normalised trend. Default unchanged. Guide §4a.2 |
| C1 | **done: passed for loads, with caveats** | `decompose_bands`: conditional simulation of coefficients and daily 1/f residual, integrating over (β, η, σ²). Simulation (200 records, B = 200, nominal 0.891 at that B): water-year loads and mean concentrations 0.886–0.902 in every scenario, including a misspecified sponge; components 0.86–0.91; daily latent concentration 0.83–0.86 (0.896 with the true θ); plug-in θ under-covers by 3–5 points. Real rivers (59 series): annual fluxes agree with WRTDS-K (median total 0.98, log correlation 0.99, WRTDS-K inside the 90% band in 89% of years), median band ±15%. Caveats: high-flow C–Q shape (design choice) moves totals by > 10% in 5/59 series, which is outside the bands; trend bands are Bayesian, so use `signal_test` for inference. Guide §4b |
| C1b | **done: flux trends** | `decompose_bands(..., flow_normalise=("flow", "sponge"))`: WRTDS-style flow-normalised flux and concentration by water year, plus the first-to-last change of the smooth part (trend + C–Q drift) with a band and P(decrease). Simulation (200 records × 7 scenarios, B = 200): change coverage 0.905–0.95 (nominal 0.891), 5–9% flagged under no change; annual FN flux bands 0.88–0.90, 0.76 with a misspecified sponge. Real rivers (59 series) vs WRTDS: FNConc change r 0.85, 97% inside the band; FNFlux change r 0.72, 88% inside; 12 clear FN flux changes, all with WRTDS's sign; one FN conc sign disagreement (Pamunkey DOC). Guide §4c |
| C1c | **done: moving flow window** | `fn_window=w` (EGRET `windowSide`): generalised FN, and in the same draws the split of the change into a C–Q part (stationary FN, CQTC) and a flow-regime part (QTC, as a ratio). Simulation (5 scenarios × 200 records, flows trending ±0.8 sd): total and C–Q coverage 0.935–0.97, flow part 0.87–0.90, C–Q part flags 4.5–5% under no change; reading the stationary band as the total covers only 55–63%. Real rivers vs EGRET `runSeries(windowSide = 7)`: total FN flux r 0.76 (92% inside the band), FN conc r 0.86; flow-regime part r 0.78 but only 58% inside its narrow band, because it depends on the C–Q shape at extreme flows (global curve vs WRTDS's local surface). Guide §4c.1 |
| B3 | **done: passed** | `fgta_wq.step_scan`: BMA sup-t² over every admissible date (15% trim), with the whole scan re-run on each bootstrap replicate; about 15 s per series at N ≈ 260. The null is drawn from the posterior of the *no-step* fit: the H1-based null in the exit criterion over-rejected (8.7% at β 0.5, 8.3% at β 1.5), because the selected step absorbs the noise's largest slow excursion. Simulation (300 records per row, B = 199): 2.0–6.3% false positives under every null, including two-pool OU noise and a trend; power for a 1-SD step at β = 1 is 11% (67% with the date known), for 2 SD 87%, and at β = 0.5 89%. 90% date intervals cover 0.91–0.95 (0.72 near the trim boundary); size intervals 0.83–0.93. 77 USGS series: 9/77 abrupt changes (3.9 expected, P = 0.015), 6/77 beyond a linear trend (P = 0.19); none within a year of a reporting-limit change, but see guide §5b for artefact checks |
| C3 | **done: passed** | `SignalTest.power`, `mdt`, `ci`, `equivalence`, `statement`. Because the refit keeps the trend column in the REML model, adding a trend shifts the estimate exactly and leaves the SE and the bootstrap null unchanged, so power at any size comes from the test's own null replicates at no extra cost; the same identity gives exact true power curves for validation. Simulation (7 scenarios × 300 records): median per-record MDT80 within 13% of the true value, including misspecified noise; mean predicted power 0.75–0.80 where the truth is 0.8; single-record MDTs scatter ×0.55–1.7; TOST false-equivalence rate 3.0–6.7% (8.7% under two-pool OU). 77 USGS series (`mdt_usgs_rows.csv`): median MDT80 +34% per decade sponge-normalised (+48% flow-adjusted); 31/77 rule out ±25% per decade, 4/77 rule out ±10%. At α = 0.10 (placebo-calibrated on real data: 9.6%): MDT80 +28%, 23 detected, 37 rule out ±25%. Guide §4d |
| next | C2 (censored likelihood) | |
