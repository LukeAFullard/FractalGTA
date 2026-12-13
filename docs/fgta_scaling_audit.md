# Audit of `fgta_scaling` (origin/main d920ab8, "Add standalone fgta_scaling module ... (#2)")

Date: 2026-12-13. Scope: everything the commit added:
- `src/fgta_scaling/` (9 modules, about 2,800 lines);
- `tests/test_fgta_scaling.py`;
- `scripts/benchmark_scaling.py` and `scripts/validate_usgs.py`;
- the three docs (`fgta_scaling.md`, `fgta_scaling_guide.md`, `fgta_scaling_technical.md`);
- the README and pyproject changes.

The audit ran in a read-only worktree of origin/main. Its scripts are in
`benchmarks/exploratory/scaling_audit/` (see "Reproducing" at the end).

## Verdict in one paragraph

The numerical engine is sound. Each of the following was checked and is correct:
- the PSD models and their derivatives;
- the Bochner contrast factorization and the quadrature;
- the aliasing-tail treatment;
- the REML likelihood and gradients;
- the Laplace evidence;
- the conditioning and the optimizer settings.

The statistical output is weaker than the docs suggest. On typical records (10–15 years of
monthly grab samples) the likelihood carries almost no information about beta <= 1 once the
nugget is free: the 95% profile interval spans most of [0.05, 2.9]. The reported `beta_single` is a posterior mode taken in logit coordinates. Its
effective prior is centred on beta = 1.475, and the nugget estimate sits at its prior mode
(about 0.29). The result is that true values of 0.3–0.8 all come out at about 0.55–0.70, and the
module reports no interval. The "confidence" tier does not reflect how precisely beta is known.

The module's own benchmark has three weaknesses:
- it uses 12–20 replicates per cell;
- it simulates with the module's own PSD family, cutoff and masks;
- it centres most cells on beta = 1.0, close to the prior's centre.

Together these flatter the RMSE figures. Two of its claims hold up under our neutral generators
(120 replicates per cell): the GP selection rule's low false-break rate (0–6.7%), and the
detection of strong convex kinks. Recommendation: fine as an
exploratory characterization tool. Do not use its `beta_single` as a plug-in or as a precise
input to FGTA Stage 1 until it reports an uncertainty interval (fixes are listed at the end).

## 1. What was verified as correct

| Item | How checked | Result |
|---|---|---|
| PSD models: single, convex softplus (kappa = 4), concave additive; normalization at 1/yr | Derived d log S / d theta by hand for each model and compared with `_log_psd_and_log_derivs` | Correct. Convex: d/d beta1 = phi(-kx) = softplus(-kx)/kappa; d/d log f_b = beta1 + (beta2 - beta1) sigma(kx). Concave: softmax weights. |
| Intrinsic contrast covariance | For sum(lambda) = 0, lambda' Gamma lambda = integral of abs(sum lambda e^{2 pi i f t})^2 S df. Replacing cos with cos - 1 = -2 sin^2(pi f t_c) is exact because Q'1 = 0 | Correct; the test reproduces -Q' Gamma Q to < 1e-10 |
| Quadrature accuracy (4 GL panels) | Compared Q'(UDU')Q with a dense reference (8-point GL on panels of 0.5/T) on 4 masks and beta = 0.5, 1, 1.8 | Relative error 2e-4 to 1e-3 |
| High-frequency tail treated as white "aliasing variance" | KL divergence between the model and the exact Bochner covariance (tail resolved up to 0.5 per day) after scale profiling | 0.004–0.036 nats when f_split = 2.5 f_Nyq, even for perfectly regular monthly sampling. Dropping the tail would cost 0.2–4.3 nats, so the tail term matters and is right. |
| REML profile likelihood, trace normalization and gradients | Read against the derivation; module tests (central differences < 1e-6, with and without W_nug) | Correct, including the s_ref (trace) normalization chain rule |
| Laplace evidence | Taken in logit space with the Jacobian in the prior density, which makes it invariant. The module's test compares it with 2-D quadrature (< 0.3 nats). | Correct for M0 |
| f_b marginalization (7-node trapezoid) | Re-ran with 25 nodes on 48 series | logBF changed by at most 0.02. Selected model unchanged. |
| L-BFGS-B with maxiter = 25 | Recorded every optimizer call (864 calls) | Never hit the cap. Largest final gradient 0.04. |
| SPD and conditioning | All 3,480 audit fits | No jitter ever used. Largest dpocon condition number about 8,000. |
| Robust Student-t IRLS on clean Gaussian data (30-yr mask) | 24 series, robust vs Gaussian | Some weights fall below 1 in 62% of fits but the warning note never fires. Median abs(delta beta) = 0.002, max 0.08. |
| Unit tests | `pytest tests/test_fgta_scaling.py` | 11 passed in 45 s. They need `pip install -e .` or `PYTHONPATH=src`, as the rest of the repo does. |

## 2. Findings

### F1 (high). beta is weakly identified, and the reported value is prior-driven

**Evidence: likelihood flatness.** For three 12.4-yr monthly series (beta = 0.3, 0.5, 0.8),
the REML log-likelihood profiled over the nugget varies by less than 0.9 nats across the
whole range beta in [0.05, 2.90]. The 95% profile interval is the entire range. The grid MLE
puts the nugget at 0.92–0.97 of the contrast trace.

In the 120-replicate study (table in section 3), at 12.4 yr monthly:
- the profile interval spans the whole range (median width 2.85) for every beta <= 0.8;
- the profile interval reaches the upper bound 2.9 in 65–99% of replicates for beta <= 1.0;
- the profile MLE has SD 0.6–0.9.

This is the same identifiability limit our plan records in A16 (the tau0 issue for beta < 1
from monthly grab samples). Monthly sampling cannot separate a weakly red process from a
white nugget plus a redder one.

**Evidence: what the module reports instead.** `beta_single` is the L-BFGS-B mode of the
posterior in u = logit(s) coordinates. The density in those coordinates is
s^a (1 - s)^b with the Jacobian included, so its mode is at s = a / (a + b):
- for Beta(1.1, 1.1) on beta, the mode is s = 0.5, i.e. **beta = 1.475**. In beta units this
  acts like a Beta(2.1, 2.1) prior with SD about 0.6.
- for Beta(1.2, 3.0) on the nugget, the mode is s = 0.286, i.e. **nugget = 0.28**.

In the study the median `nugget_fraction` is 0.30–0.31 in every single-power-law cell
regardless of beta. The point estimates are compressed:

| true beta | 0.3 | 0.5 | 0.8 | 1.0 | 1.3 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|---|
| mean `beta_single` (spectral DGP, 12.4 yr) | 0.55 | 0.58 | 0.69 | 1.00 | 1.42 | 1.70 | 1.90 |
| SD of `beta_single` | 0.12 | 0.13 | 0.14 | 0.28 | 0.24 | 0.22 | 0.25 |
| SD of the profile MLE (same series) | 0.76 | 0.85 | 0.92 | 0.63 | 0.33 | 0.34 | 0.38 |

Below beta = 1, the estimate's SD (0.12–0.14) is 6–7 times smaller than the SD of the profile
MLE. That precision comes from the prior, not from the data: true values 0.3, 0.5 and 0.8
yield mean estimates of 0.55, 0.58 and 0.69.

The nugget estimate does not respond to the true nugget. With no added noise, with SD 0.3
noise, and with SD 1.0 noise (about half the variance), the median `nugget_fraction` at
beta = 1.0 is 0.29, 0.30 and 0.30. The heavy-noise case pushes beta down instead (mean 0.81).

Changing only the priors on the same series (section 3.3) moves beta by 0.34–0.52 on average
for beta <= 1, and by 0.09 at beta = 1.6.

**Consequences.**
1. A user cannot tell a data-determined beta from a prior-determined one: there is no SE,
   interval or posterior.
2. The `confidence` tier is "high" for any record of 10 yr or more where GP and SF agree.
   That happens even when the profile interval covers [0.4, 2.9].
3. The module's benchmark puts most cells at beta = 1.0, close to the prior's effective
   centre, which flatters RMSE. Its claimed positive bias at beta = 1.0 (+0.08 to +0.21) and
   our values below 1 are both signs of the pull.
4. The docs say the nugget "explicitly separates measurement error from catchment memory"
   (guide section 4). On monthly data the separation is set mostly by the prior.

### F2 (high for FGTA integration). No uncertainty output; definitions differ from Stage 1

- FGTA uses beta in three ways:
  - as a nuisance profiled or integrated in Case A/B;
  - as a posterior over (beta, alpha_f, zeta) in Mode A;
  - to choose the regional class.

  `fgta_scaling` gives only a point value, so it cannot feed any of them as it stands.
- Its beta is the exponent of a continuous power-law PSD with an intrinsic (variogram)
  covariance. Stage 1's beta is the exponent of the Box-Cox variogram with a fixed tau0. The
  two agree asymptotically for 1 < beta < 3 but not for beta < 1, where Stage 1's value
  depends on tau0 (A16).
- `nugget_fraction` is a share of the contrast-space trace. Stage 1's zeta is the logit of the
  nugget share at delta_ref = 30 days. The two numbers are not interchangeable.
- The docs say the module shares "fgta_stage1's exact data conventions". That holds for
  times, period, harmonics and covariates, not for beta or the nugget.

### F3 (medium). The module's benchmark cannot support its precision claims

- **Replicates.** `benchmark_scaling.py` defaults to 20 replicates (15 for the 30-yr and
  outlier cells), and percentages such as 6.7% and 8.3% imply 15 and 12. With n = 15:
  - a reported "0.0%" false-break rate has a 95% upper bound of about 20% (3/n rule);
  - "6.7%" has a Monte Carlo SE of about 6.5 points.
- **Inverse crime.** Data come from `synthetic.simulate_continuous_psd`. It uses the same PSD
  family (the same softplus kappa = 4 for convex breaks), the same 0.5 per day cutoff as the
  estimator's `f_cut_day`, and the same masks. Convex detection power and break-frequency
  error are therefore measured under a correctly specified model.
- **Our check with neutral generators** (FractalGTA `benchmarks/generators.py`; hard-kink
  broken power law, OU superposition, 1-hour grid), with 120 replicates per cell: see
  section 3. The GP selection rule holds up. Its false-break rate is 0–6.7% across 23
  unbroken cells, the same as the module claims. The SF cross-check's false-break rate is
  25–54% at beta >= 1.6, also as the module documents. Detection of breaks is in section 3.2.

### F4 (medium). Regularized SF cross-check: ad hoc statistics

- BIC is computed from about 18 log-spaced lag bins that share pairs, so the bins are strongly
  correlated. A weighted log-SF residual sum is not a likelihood, so the delta-BIC threshold 4
  has no calibrated meaning.
- At each break node the fit minimizes loss plus lambda (delta beta)^2, but the BIC uses the
  unpenalized residuals.
- The forward model is the SF of the undetrended process, but the data are OLS-detrended
  residuals. This causes the documented false convex breaks at steep beta (40–58% in the
  module's own runs), as the docstring admits.
- The triage uses the SF as an agreement check. When the two disagree at beta >= 1.45, the
  triage tells the user to trust the GP. In practice the cross-check therefore mostly feeds
  the confidence tier, and that tier is not informative about beta (F1).

### F5 (low). Resolved-mode cap on long records

`max_resolved_modes = 520` lowers f_split to 1.27 f_Nyq on the 30-yr mask (N = 342). The KL
from the exact covariance rises to 0.12 / 0.36 / 0.58 nats at beta = 0.5 / 1.0 / 1.8.

Raising the cap to 1400 on 36 30-yr series:
- beta moved by <= 0.03 in most cases, and by up to 0.12 at worst (median about 0.01);
- logBF moved by up to 0.5;
- the selected model never changed.

Suggested fix: scale the cap with N, or default to 2.5 f_Nyq when N >= 300.

### F6 (low). Concave breaks are undetectable at monthly cadence

The docs say this and it is correct physics: power above Nyquist folds into the nugget.
Concave power is 0% in the module's benchmark. In ours, a hard 1.6 -> 0.6 break at 1 per yr
is detected in 0% of replicates at 12.4 yr and 9% at 30 yr. This break sits well below the
monthly Nyquist frequency, so aliasing is not the whole explanation. A near-white
high-frequency branch (beta = 0.6) is confounded with the nugget, which the prior holds at
about 0.3 (F1).
This is a limitation, not a bug.

### F7 (low). Documentation and citations

- **"Kozlowski (2021)"** is presumably Kozłowski (2017, A&A 597, A128). That paper's rule is a
  baseline of at least 10 DRW timescales tau. The module's "T / P_b >= 5 and
  f_b <= 0.4 f_Nyq" is a heuristic adapted from it, not the paper's criterion. With
  P_b = 2 pi tau, 10 tau is about 1.6 P_b.
- **"Bhattacharjee et al. (2026)"** exists (arXiv:2604.27200; regularized SF inversion for
  ocean kinetic-energy spectra). The docs should give the arXiv id. The paper does not address
  bilinear breaks or water quality.
- **"77% of USGS gauges convex (Tu et al., 2023)".** The paper (7,504 gauges) reports red
  daily and white annual flow noise. That is consistent with convex breaks, but I could not
  confirm the 77% figure.
- **USGS validation.** It has 17 cases and no ground truth. The "daily FFT reference" fills
  gaps by linear interpolation onto the daily grid (`np.interp`), which the guide itself
  warns inflates beta. Several GP values sit above the published references, e.g. Biscuit
  Brook Cl 1995–2004: GP 1.39 / 1.30 vs 0.98 ± 0.27. The guide's statement that both methods
  "recovered that exact convex break" at Raccoon (GP 0.92 -> 2.28 vs daily 1.19 -> 1.77) is
  too strong.
- **Wording.** "Exact" and "calibrated" are used for things that were checked by quadrature
  or tested on 12–20 replicates. The `nugget_fraction` docstring describes a quantity that is
  prior-dominated at monthly cadence.
- **Dependencies.** `scripts/validate_usgs.py` imports `matplotlib` and `fgta_stage1`; neither
  is a declared dependency. This is fine for a script but undocumented.

### F8 (info). MAD-Haar and M2NuFFT (benchmark comparators)

Neither handles aliasing. Both use OLS residuals, whose bias at large lags comes from the
detrending. The multitaper "Gamma-Whittle" weighting K/(2NW) is a rough effective-dof
correction. They are not part of `estimate_scaling` and need no action.

## 3. Independent simulation (neutral generators, 120 replicates per cell)

Setup:
- **Mask:** FractalGTA's `mask_jittered_monthly_gaps`: 150 months, ±7 d jitter, 3 gaps of
  3–8 months, so N ≈ 134 over 12.4 yr. Variants: 50 months (4 yr), 360 months (30 yr), and
  regular monthly.
- **Signal:** a unit-SD stationary process plus white noise with SD 0.3, plus an annual
  cosine with amplitude 0.8 and random phase. The DGPs are `spectral` (1-hour grid, so the
  cutoff is 12 per day, not the module's 0.5), `ou` (exact OU superposition at the sample
  times) and `fgn_fbm`.
- **Estimator:** `estimate_reml_bochner_gp` with defaults. The profile interval uses the
  module's own likelihood, profiled over the nugget on a 40-point beta grid.

### 3.1 Single power law

Cell names: `sp` = spectral, `ou` = OU superposition, `fgn_fbm` = Davies-Harte. Masks:
`m12` = 12.4 yr, `m4` = 4 yr, `m30` = 30 yr, `reg12` = regular monthly, 12.5 yr.
`_dt1` = daily simulation grid (cutoff 0.5 per day, the module's own). `_nug0` / `_nug1` =
added white-noise SD 0 / 1.0 instead of 0.3.

| cell | N | true beta | mean beta_single (SD) | RMSE | profile MLE SD | 95% profile CI: coverage / median width / reaches 2.9 | median nugget | GP false-break | SF false-break |
|---|---|---|---|---|---|---|---|---|---|
| sp_m12_b0.3 | 134 | 0.3 | 0.55 (0.12) | 0.28 | 0.76 | 97% / 2.85 / 98% | 0.31 | 0.0% | 0.0% |
| ou_m12_b0.3 | 134 | 0.3 | 0.57 (0.12) | 0.29 | 0.84 | 98% / 2.85 / 98% | 0.30 | 0.0% | 0.0% |
| sp_m12_b0.5 | 134 | 0.5 | 0.58 (0.13) | 0.15 | 0.85 | 99% / 2.85 / 97% | 0.30 | 0.0% | 0.0% |
| ou_m12_b0.5 | 134 | 0.5 | 0.56 (0.12) | 0.13 | 0.76 | 100% / 2.85 / 99% | 0.31 | 0.0% | 0.0% |
| sp_m12_b0.8 | 134 | 0.8 | 0.69 (0.14) | 0.18 | 0.92 | 100% / 2.85 / 94% | 0.30 | 0.0% | 0.0% |
| ou_m12_b0.8 | 134 | 0.8 | 0.70 (0.15) | 0.18 | 0.87 | 99% / 2.85 / 94% | 0.30 | 0.0% | 0.0% |
| sp_m12_b1.0 | 134 | 1.0 | 1.00 (0.28) | 0.28 | 0.63 | 97% / 2.19 / 70% | 0.30 | 0.0% | 0.8% |
| ou_m12_b1.0 | 134 | 1.0 | 0.99 (0.29) | 0.29 | 0.68 | 96% / 2.19 / 65% | 0.30 | 0.0% | 0.0% |
| sp_m12_b1.3 | 134 | 1.3 | 1.42 (0.24) | 0.27 | 0.33 | 100% / 1.21 / 17% | 0.24 | 2.5% | 10.0% |
| ou_m12_b1.3 | 135 | 1.3 | 1.40 (0.23) | 0.25 | 0.33 | 98% / 1.17 / 13% | 0.23 | 1.7% | 5.0% |
| sp_m12_b1.6 | 134 | 1.6 | 1.70 (0.22) | 0.24 | 0.34 | 95% / 1.17 / 29% | 0.15 | 4.2% | 30.8% |
| ou_m12_b1.6 | 134 | 1.6 | 1.66 (0.20) | 0.21 | 0.32 | 98% / 1.10 / 21% | 0.15 | 4.2% | 25.0% |
| sp_m12_b2.0 | 134 | 2.0 | 1.90 (0.25) | 0.27 | 0.38 | 95% / 1.32 / 51% | 0.14 | 0.0% | 34.2% |
| fgn_fbm_m12_b2.0 | 134 | 2.0 | 1.91 (0.26) | 0.27 | 0.38 | 97% / 1.24 / 51% | 0.15 | 3.3% | 34.2% |
| sp_m4_b1.0 | 44 | 1.0 | 1.01 (0.28) | 0.28 | 0.99 | 99% / 2.85 / 98% | 0.30 | 0.0% | 0.8% |
| sp_m4_b1.6 | 44 | 1.6 | 1.68 (0.32) | 0.33 | 0.58 | 98% / 1.75 / 83% | 0.23 | 2.5% | 0.8% |
| sp_m30_b1.0 | 339 | 1.0 | 1.04 (0.25) | 0.25 | 0.30 | 96% / 1.10 / 9% | 0.31 | 1.7% | 0.0% |
| sp_m30_b1.6 | 339 | 1.6 | 1.63 (0.17) | 0.17 | 0.22 | 95% / 0.73 / 2% | 0.13 | 4.2% | 54.2% |
| sp_reg12_b1.0 | 150 | 1.0 | 1.00 (0.29) | 0.29 | 0.58 | 98% / 2.12 / 55% | 0.30 | 0.8% | 3.3% |
| sp_reg12_b1.6 | 150 | 1.6 | 1.67 (0.20) | 0.21 | 0.30 | 98% / 1.10 / 17% | 0.16 | 6.7% | 51.7% |
| sp_m12_b0.5_dt1 | 134 | 0.5 | 0.63 (0.14) | 0.19 | 0.84 | 97% / 2.85 / 95% | 0.31 | 0.0% | 0.0% |
| sp_m12_b1.0_nug0 | 134 | 1.0 | 1.00 (0.22) | 0.22 | 0.56 | 99% / 2.01 / 48% | 0.29 | 2.5% | 0.0% |
| sp_m12_b1.0_nug1 | 135 | 1.0 | 0.81 (0.14) | 0.24 | 0.81 | 100% / 2.56 / 82% | 0.30 | 0.0% | 0.8% |

How to read this table:
- **Spectral vs OU.** The two generators agree within Monte Carlo error. The results are not
  an artefact of one simulation method.
- **Simulation cutoff.** Simulating on the module's own daily grid (`_dt1`) changes little.
  The cutoff mismatch is therefore not the cause of the compression.
- **Beta = 1.0 is the module's best case.** The estimate is unbiased there, but its SD is
  0.28 at 12.4 yr and still 0.25 at 30 yr. The module's own benchmark puts most cells at 1.0.
- **Intervals are honest but wide.** The profile interval from the module's own likelihood
  covers at 95–100% in every cell. The likelihood is correct; it is just uninformative on
  short monthly records. This is why recommendation 1 (report that interval) is cheap and
  safe.
- **When data become informative.** The nugget leaves its prior mode only when beta >= 1.3
  or the record is long, and even at 30 yr it stays at 0.31 for beta = 1.0.

### 3.2 Broken power law (hard kink, not the module's softplus)

`brk_*_04_18`: beta 0.4 below and 1.8 above f_b = 0.67 per yr (P_b = 1.5 yr), the module's
headline convex case. `brk_*_16_06`: beta 1.6 below and 0.6 above f_b = 1 per yr (concave).
`sp` = spectral with a hard kink. `ou` = OU superposition with piecewise weights, whose
transition is smooth and whose local slope cannot exceed 2.

| cell | N | GP convex | GP concave | SF convex | median beta_low / beta_high (GP) | median f_b per yr (true) |
|---|---|---|---|---|---|---|
| brk_sp_m12_04_18 | 134 | 70.8% | 0% | 70.0% | 0.67 / 2.05 | 0.91 (0.67) |
| brk_ou_m12_04_18 | 134 | 20.8% | 0% | 25.8% | 1.30 / 1.39 | 1.06 (0.67) |
| brk_sp_m30_04_18 | 339 | 98.3% | 0% | 95.0% | 0.51 / 2.15 | 0.83 (0.67) |
| brk_ou_m30_04_18 | 339 | 70.0% | 0% | 67.5% | 0.67 / 1.86 | 0.88 (0.67) |
| brk_sp_m12_16_06 | 134 | 0% | 0% | 0% | 0.76 (single) | (1.0) |
| brk_sp_m30_16_06 | 339 | 0% | 9.2% | 0% | 0.87 / 0.81 | 0.28 (1.0) |

The beta_low / beta_high medians are over all replicates, using the single slope when no
break is selected.

What this shows:
- **Strong convex kinks.** Detection with the neutral spectral generator (71% at 12.4 yr, 98%
  at 30 yr) is at least as good as the module claims (47–60% at 10 yr, 100% at 30 yr).
- **Smooth convex transitions** (OU superposition) are detected much less often: 21% and 70%.
- **Break frequency.** f_b is overestimated by about 0.1–0.2 decades, and beta_high by about
  0.25–0.35 at a hard kink.
- **Concave breaks** are essentially undetectable at monthly cadence (F6).

### 3.3 Prior sensitivity (same series, 30 per beta, 12.4 yr spectral)

Each series is refitted three ways:
- the default priors;
- near-MLE priors: Beta(0.001, 0.001) on both the beta and nugget coordinates, so the
  logit-space mode is close to the bounded MLE;
- a Beta(3, 3) prior on beta.

| true beta | 0.3 | 0.5 | 0.8 | 1.0 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|
| default: mean beta (median nugget) | 0.57 (0.31) | 0.55 (0.31) | 0.72 (0.30) | 0.99 (0.29) | 1.69 (0.20) | 2.02 (0.15) |
| near-MLE: mean beta (median nugget) | 0.66 (0.96) | 0.61 (0.95) | 0.90 (0.79) | 1.25 (0.21) | 1.68 (0.04) | 2.23 (0.11) |
| Beta(3, 3) on beta: mean beta | 0.68 | 0.66 | 0.80 | 1.03 | 1.65 | 1.92 |
| mean abs(default - near-MLE) per series | 0.46 | 0.52 | 0.34 | 0.39 | 0.09 | 0.23 |

Without the nugget prior, the likelihood puts 80–96% of the contrast variance in the nugget
for beta <= 0.8. The default prior holds the nugget at about 0.3 and lets beta absorb the
rest.

## 4. Recommendations (in priority order)

1. **Report uncertainty.** Return a 95% profile-likelihood interval for beta_single, or the
   Laplace SD from the Hessian already computed in `_optimize_and_laplace`. Better: return
   the posterior over beta on a grid with the nugget marginalized. This is cheap: 40
   evaluations took under 1 s at N = 134.
2. **Report the posterior mean or the profile MLE rather than the logit-space mode.** At
   least document that the mode in logit coordinates is not the mode in beta. Alternatively
   use a flat-in-beta prior and take the mode in beta.
3. **Make the confidence tier depend on beta precision**, e.g. downgrade when the profile
   interval is wider than 0.6 or reaches a bound. Do not assign "high" from GP/SF agreement
   alone.
4. **Re-run the benchmark** with at least 200 replicates per cell, a neutral generator (hard
   kinks, OU superposition, a finer simulation grid than `f_cut_day`) and beta spread over
   0.3–2.0. Report Monte Carlo SEs. Fix the doc tables accordingly.
5. **For FGTA use:** treat `fgta_scaling` as exploratory. Do not use its beta or nugget as
   inputs to Stage 1, whose own beta/zeta treatment is calibrated in notebook 05. If a bridge
   is wanted, it should pass the beta posterior (recommendation 1), not the point value.
6. **Minor:** scale `max_resolved_modes` with N (F5); fix the citations (F7); document the
   script dependencies.

## 5. Fix: `estimate_beta` (added after the audit)

Recommendations 1–3 and 6 (F5) are implemented in `fgta_scaling.estimate_beta`; see
[`fgta_scaling_beta.md`](fgta_scaling_beta.md).

**What it does.**
- Computes the exact REML likelihood on a beta grid with the nugget profiled continuously.
- Reports the profile MLE, likelihood-ratio intervals, a flat-prior posterior, and a `status`
  (`resolved`, `weak` or `unresolved`).

**Validation.** 300 replicates in each of 70 cells, using neutral generators.
- With a free nugget, 95% LR coverage is 95.3–100% in every cell.
- On 12 yr monthly records with beta ≤ 0.8, the interval spans essentially the whole grid in
  97–100% of records. This confirms finding F1: there, beta is not identified by the data, and
  the old point value came from the prior.

**Integration.** `estimate_scaling` runs it by default and caps `confidence` by its status.

**Known nugget.** The known-nugget option is valid only if the white variance includes sub-daily
natural variability. With a lab-error SD alone it undercovers: 70–85% coverage at beta 0.8–1.0.

**Not done.**
- Recommendation 4 (re-run the bilinear/break benchmark): the break machinery is unchanged.
- Recommendation 5: Stage 1 still does not use `fgta_scaling` output.

## Reproducing

Run these scripts from a checkout that contains `src/fgta_scaling` (origin/main at d920ab8 or
later). Set `FGTA_SCALING_SRC` to its `src` directory if it differs from this repo's `src`.
- `benchmarks/exploratory/scaling_audit/audit_sim.py NREP OUT.csv WORKERS`: the section 3
  study (the audit used 120 replicates, about 1.5 h on 2 cores).
- `analyze.py OUT.csv`: the summary tables. The audit's raw output is `audit_results_120rep.csv`.
- `numerics.py`: quadrature accuracy and the white-tail KL.
- `prior_sens.py`: section 3.3; output in `prior_sens_results.txt`.
- `check_prof.py`: the profile-flatness check in F1.
- `numerics2.py`: the 30-yr white-tail KL in F5.
- `numerics3.py`: the mode cap, optimizer convergence and f_b grid checks.
- `robust_check.py`: the IRLS check on clean data.
