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
| next | A3 (β reconciliation) and B1 (pre-specified change tests) | A1 shows the noise model holds on real rivers, so A2 (misspecification) drops in urgency |
