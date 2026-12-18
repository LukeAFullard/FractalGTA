# fgta_wq: β, calibrated trends and flow/sponge decomposition for monthly water-quality grabs

This guide covers `src/fgta_wq`. The module is rebuilt from the v5 Colab notebooks
(`irregular_beta_estimation_benchmark`, `fractal_wq_storage_engine_v5`) and keeps only the parts that
survived independent testing. Every number below comes from scripts in `studies/fgta_wq/validation/`
(simulation) and `studies/fgta_wq/usgs/` (real USGS data). Section 6 lists what was dropped and why.

## 1. What it does

| Goal | Function | What you get |
| :--- | :--- | :--- |
| Accurate β | `estimate_beta(t, y, X)` | Alias-exact REML. Posterior-median β, profile-likelihood 95% CI, nugget fraction. Optional QA-replicate nugget anchor. |
| Trend assessment | `signal_test(t, y, X0, trend_column(t), B=499)` | Slope, bootstrap-calibrated p-value, bootstrap-t 95% CI, P(direction), LAWA-style category. Works for any single signal: a known-date step, or a before/after slope-flip column. |
| Decomposition | `decompose(t, y, {"flow": F, "sponge": S})` | `level + seasonal + flow + sponge + trend + fractal + noise`, at the sample dates and on a daily grid, with variance shares and coefficient SEs. |
| Human-caused change | `change_tests(t, y, X0, {"upgrade": step_column(t, t0), ...})` | Several **pre-specified** tests at once: steps or ramps at known dates, driver series, changes in the concentration–discharge (C–Q) slope. All calibrated, sharing one engine. See §5. |
| Abrupt change, date unknown | `step_scan(t, y, X0, B=499)` | Scans every admissible date for one level step: date and size with 90% intervals, and a p-value that pays for the search (2–6% false positives in simulation). See §5b. |
| Regional statements | `regional_test({site: (t, y, X0, x1), ...})` | One trend or change pooled across correlated sites: common and random-effects pooled estimates, shrunken site estimates, pooled β. See §5a. |
| Bands and loads | `decompose_bands(t, y, blocks, daily, q=Q)` | Posterior draws of every daily component, the daily concentration and daily / water-year loads, with pointwise bands. Annual loads agree with WRTDS-K, and their 90% bands cover 0.89–0.90 in simulation. See §4b. |
| Flux trends | `decompose_bands(..., flow_normalise=("flow", "sponge"), block_names=...)` | WRTDS-style flow-normalised flux and concentration by water year, and the change from first to last year with a calibrated band and P(decrease). `fn_window=7` uses a moving flow window and splits the change into C–Q and flow-regime parts. See §4c. |
| What could be detected | `r.mdt(0.8)`, `r.power(θ)`, `r.equivalence(m)`, `r.statement(margin=m)` on any `signal_test` result | Minimum detectable trend, power curve and a TOST "no change larger than m" statement, from the test's own replicates (no extra cost). Right on average in simulation. See §4d. |
| Values below a reporting limit | `impute_censored(t, y, cens, dl, X)`, `censored_signal_test(t, y, cens, dl, X0, x1)` | Kriging imputation of non-detects under the fitted 1/f model, and a trend test whose replicates are censored at the same (possibly changing) limits. Calibrated at 30–50% censoring. See §4e. |
| Catchment memory | `flow_memory(t, y, q_day, q)`, `ttd_profile` + `pool_ttd` + `washout_envelope`, `load_apportionment(t, c, q)` | Half-life of the wet/dry-spell effect; zero-input washout envelopes (single site: "at least"; pooled catchments: narrower); flow-independent vs flow-dependent share of concentration. No water ages without a tracer. See §4f. |
| One standard report per site | `site_report(t, y, q_day, q, censored=, storm=)` | Everything above with the recommended defaults: plain-words summary, a nine-panel figure (each panel a question with its answer) and a table row. Used for the final 78-series USGS table. See §4g. |
| Gap filling / prediction | `predict(t, y, X, t_new, X_new)` | Universal kriging of new grabs under the fitted 1/f covariance. Beats WRTDS-K on held-out USGS grabs; see §4a. |
| Covariates | `flow_features(q_day, q, t, taus=(90, 1095), rich=True)` | Same-day log Q (+ Q²; `rich=True` adds Q³, season- and time-varying C–Q), the "climatic"/WRTDS-like part. Causal exponential storage filters, the "sponge". Checks burn-in. |

Times are integer days (any epoch). Concentrations should be on a log scale.

```python
import fgta_wq as fw
from fgta_wq.design import harmonics, trend_column

feats = fw.flow_features(q_day, q_cfs, t, taus=(90.0, 1095.0))     # start Q >= 6-10 yr before t[0]
one, H, tr = np.ones((t.size, 1)), harmonics(t, 2), trend_column(t)

# 1) beta, flow-adjusted (season + same-day Q + trend in the mean model)
fit = fw.estimate_beta(t, y, np.column_stack([one, H, feats["flow"], tr]))
print(fit.beta, fit.beta_ci95, fit.nugget_fraction)

# 2) trends: flow-adjusted (WRTDS-like) and sponge-normalised
r_flow   = fw.signal_test(t, y, np.column_stack([one, H, feats["flow"]]), tr, B=499)
r_sponge = fw.signal_test(t, y, np.column_stack([one, H, feats["flow"], feats["sponge"]]), tr, B=499)
print(r_flow.summary(), r_sponge.summary(), fw.pct_per_decade(r_sponge.estimate))

# 3) decomposition (+ daily reconstruction)
dec = fw.decompose(t, y, {"flow": feats["flow"], "sponge": feats["sponge"]},
                   daily={"day": feats["day"], "flow": feats["flow_daily"], "sponge": feats["sponge_daily"]})
print(dec.table())
```

## 2. The model in one paragraph

y = Xb + e. Here e = σ²(K_β + ηI): K_β is the exact covariance of a daily-resolution 1/f^β process,
looked up at the exact separation of each pair of samples, so point-sampling aliasing is modelled rather
than corrected after the fact. η is a white nugget covering assay error, sub-daily variability and
grab-to-grab scatter. β and η are estimated by REML on contrasts orthogonal to X. One
eigendecomposition per grid β depends only on the sample times and design. After that, fits and
thousands of bootstrap refits are cheap.

Defaults, each chosen by benchmark:
- β grid from −0.2 to 2.0.
- Nugget fraction f ≤ 0.8, with a **Beta(1.2, 3) prior on f** (since roadmap A3; previously flat). Without a cap
  and a prior the likelihood has a flat ridge toward "very red signal + huge nugget" solutions, which biased β
  upward (+0.19 at β = 1).
- Posterior-median β as the point estimate, read from the grid CDF at bin edges.
- Outer scale 65,536 d.

## 3. Validated performance (simulation)

### 3.1 β accuracy

Design: 25 yr of irregular monthly grabs (N ≈ 255), ±10 d jitter, 15% gaps, 25% nugget, season + trend
removed. Figures are RMSE of β̂.

| Estimator | β ∈ [0.75, 1.5] | all β ∈ [0, 1.5] | Source |
| :--- | :---: | :---: | :--- |
| Lomb–Scargle / irregular Haar | 0.55 (bias ≈ −0.52) | 0.46 | review T2 |
| Notebook alias-exact REML, MAP | 0.257 | 0.322 | `beta_vs_notebook` |
| Notebook alias-exact REML, posterior mean | **0.185** | **0.202** | `beta_vs_notebook` |
| fgta_wq, nugget ≤ 0.8, posterior mean | 0.187–0.198 | 0.199–0.206 | `beta_variants` |
| fgta_wq with QA nugget anchor (true nugget, log-sd 0.5) | **0.139–0.163** | **0.171–0.224** | `beta_vs_notebook` |
| fgta_wq with QA anchor when duplicates see only 40% of the nugget | 0.157–0.189 | 0.175–0.230 | `beta_vs_notebook` |

On a second, model-consistent design (`beta_point_estimates`), every estimator was worse: RMSE ≈ 0.25
for posterior median and mean, 0.33–0.37 for MAP. That held whether the true outer scale was 65,536 d or
16,384 d.

What this means:
- **The notebook's free-nugget posterior-mean estimator was already about as good as free-nugget
  estimation gets.** fgta_wq matches it. It adds honest intervals (profile 95% CI coverage 95–100%),
  uses every sample (no subsampling to 280), runs fast, and can take a real QA anchor.
- **A single site's β is uncertain by about ±0.2–0.3** for 25 yr of monthly data. **Below β ≈ 0.5 it is
  not identified** without nugget information: the profile is flat to within about 1.5 log-likelihood
  units from β 0.4 to 2.2.
- **QA field replicates are the single biggest accuracy gain.** USGS Samples data tag
  `Quality Control Sample-*Replicate` activities, and `studies/fgta_wq/usgs/usgs_data.py` turns them into a nugget
  prior. Few sites have more than a handful of pairs. Even an anchor that captures only 40% of the
  nugget still helps.

#### 3.1a The A3 fix: an informative prior on the nugget fraction

Roadmap A3 asked why β ran high (+0.19 at β = 1) and whether the `fgta_scaling` GP was better. On identical data
(`a3_beta_prior.py`, 60–100 data sets per cell, true β 0–1.5, true nugget 0–0.6) the answers were:

1. **The cause was the prior on the nugget fraction f.** A flat prior lets the posterior slide along the
   β–nugget ridge ("redder signal + bigger nugget").
2. **The old grid made this worse.** Its last bin ran from f ≈ 0.79 to 1, which put 22% of the prior mass on the cap.
3. **The half-bin offset in reading the median** was real (−0.025) but happened to offset the upward bias.
   Fixing it is right in principle and makes no measurable difference once the prior is fixed.

| prior on f (posterior median) | all-β RMSE, nugget 0–0.6 | nugget ≤ 0.25 | nugget 0.6 | bias at β = 1, nugget 0.25 |
| :--- | :---: | :---: | :---: | :---: |
| flat, mass piled at the cap (old default) | 0.239 | 0.22–0.23 | 0.27 | +0.19 |
| flat, no pile-up | 0.234 | 0.22 | 0.27 | +0.19 |
| Beta(1, 2) | 0.224 | 0.20–0.21 | 0.28 | +0.12 |
| **Beta(1.2, 3), new default (as in `fgta_scaling`)** | **0.222** | **0.19–0.20** | 0.29 | **+0.09** |
| `fgta_scaling` REML-GP (pass 1, nugget 0–0.5) | 0.251 | 0.23–0.24 | — | +0.08 |

- The `fgta_scaling` GP is excellent at β ≈ 0.5–0.75, but biased +0.25 to +0.48 at β ≤ 0.25 and poor with large
  nuggets (RMSE up to 0.45). Over the whole range the new `fgta_wq` default beats it (pass 1: 0.215 vs 0.251) at
  about 1/30 of the cost.
- The price of the informative prior is a downward bias of 0.1–0.2 when the true nugget is 50–60%. Real USGS
  series mostly have small fitted nuggets (median 0). Where QA replicates exist, the replicate anchor overrides
  the prior.
- On the model-consistent design (`beta_point_estimates.py`, same seeds as before), the new default gives:

  | | old | new |
  | :--- | :---: | :---: |
  | all-β RMSE | 0.253 | **0.204** |
  | persistent zone (β 0.75–1.5) | 0.259 | **0.196** |
  | bias at β = 1 | +0.19 | **+0.08** |
  | profile CI coverage | 95–100% | 95–100% |

### 3.2 Trend test calibration

> Head-to-head on the same simulated records (`studies/fgta_wq/validation/benchmark_vs_standard.py`, details in
> [`repository_assessment.md`](repository_assessment.md) §2.1). At β = 1 the false-positive rates are: OLS 62%,
> WRTDS-style 200-day block bootstrap 49%, Seasonal Kendall 59%, Hamed–Rao MK 39%, CAR(1) GLS 24%,
> `fgta_stage1` 4.5–6.5% and `fgta_wq` 4.3%.

Design: 300 trials per scenario, B = 199, nominal α = 5% (`trend_calibration`, `trend_options*`).

| Data-generating process | Plug-in REML-GLS t-test (old) | **fgta_wq bootstrap**, Beta(1.2,3) prior (current) | flat prior (before A3) | Bootstrap CI coverage (current) |
| :--- | :---: | :---: | :---: | :---: |
| 1/f^0.5 | 5.3% | 8.0% (4.9–11.1) | 8.0% | 90% |
| 1/f^1.0 | 6.7% | 3.7% | 4.3% | 96% |
| 1/f^1.5 | 10.0% | 6.0% | 6.3% | 92% |
| Student-t(3) storm-outlier nugget | n/a | 3.0% | 3.7% | 96% |
| Storage-dominated (Gamma store, 90 d + 3 yr filters) | 10.7% | 5.7% | 6.0% | 93% |
| Storage minor | n/a | 5.7% | 6.0% | 94% |
| *Misspecified*: two-pool OU noise | 10.0% | 9.3% | 9.0% | 89% |
| **Power**: 1 SD trend over record, β = 1 | 23% (inflated FPR) | 14.7% (10.7–18.7) | 17.3% | 95% |
| **Power**: 1 SD trend, storage-minor catchment | n/a | 16.0% | 17.0% | 90% |

The A3 prior change leaves calibration intact. Power moves by less than its Monte Carlo error (±4 points).

How the test design was arrived at:
- **Null simulated under the no-trend fit:** over-conservative (0–1% at β ≤ 1) with about half the
  power. That fit reads any real trend as extra persistence.
- **Null simulated under the trend-included fit, with the trend set to 0:** this is the chosen design.
- **The posterior-averaged statistic:** stabilises the flat β–nugget ridge.

Still open:
- The test is near nominal for 1/f and storage data, but runs at about 9% under two-pool OU noise. §3.2a adds
  an optional robust noise family that closes this gap, at a cost in power.
- **Power is low by nature.** A trend of 1 SD over 25 years is found about 15–17% of the time at β ≈ 1. That
  is the information limit of a persistent monthly series, not a defect. Report the CI and equivalence
  bounds, not only p.

### 3.2a Robust noise option (roadmap A2)

`signal_test(..., noise="robust", null="h1post")` widens the noise model beyond 1/f^β + nugget:
- **24 non-power-law shapes** (`covariance.ROBUST_SHAPES`) are added to the β grid with half the prior mass:
  - broken power laws that steepen or flatten below a 1, 4 or 10 yr period;
  - two-pool OU storages (30–100 d fast, 3–27 yr slow).
- **The null parameters are drawn from the H1 posterior** for each bootstrap replicate (`null="h1post"`), rather
  than fixed at the single best fit. A first run with the robust family and the single-optimum null raised false
  positives at 1/f^1.5 from 8% to 12%: one best-fitting flexible shape can understate long memory.
- β is still reported conditional on the power-law family, so `estimate_beta` output is unchanged.

`studies/fgta_wq/validation/a2_robust_noise.py`, 200 records per row, B = 199, the same records for every variant
(Monte Carlo SE ±1.5 points). Two DGPs are deliberately *not* in the robust family: three OU storages (7 d, 200 d,
14 yr) and a broken power law off the grid (f^-0.3 above a 2.5-yr period, f^-1.8 below it).

| DGP | default (powerlaw, optimum null) | powerlaw, posterior null | **robust, posterior null** | robust (breaks ≤ 4 yr), posterior null |
| :--- | :---: | :---: | :---: | :---: |
| 1/f^0.5 | 7.5% | 7.5% | **3.5%** | 5.5% |
| 1/f^1.0 | 7.0% | 3.0% | **2.0%** | 2.5% |
| 1/f^1.5 | 8.0% | 7.0% | **7.0%** | 8.0% |
| two-pool OU | 10.0% (cov 84%) | 8.0% | **5.0%** (cov 92%) | 7.0% |
| Student-t(3) nugget | 3.0% | 1.5% | **1.0%** | 2.0% |
| storage-dominated | 3.0% | 3.0% | **2.0%** | 2.0% |
| storage minor | 5.0% | 5.0% | **2.5%** | 3.0% |
| *off-family*: three OU storages | 2.5% | 2.0% | **2.0%** | 1.5% |
| *off-family*: broken power law, steep below 2.5 yr | **23.5%** | 27.0% | **19.0%** | 19.0% |
| **Power**: 1 SD trend, β = 1 | 15.5% | 12.0% | 8.0% | 11.0% |
| **Power**: 1 SD trend, storage minor | 11.5% | 8.0% | 6.5% | 9.0% |
| median CI width vs default | 1 | 0.75–1.17 | 0.81–1.24 | 0.81–1.17 |

- **The roadmap exit criterion (≤ 7% on every `trend_calibration` DGP) is met by the robust option**, and two-pool
  OU noise goes from 10% to 5% with 92% CI coverage. The default does not meet it (8–10% at 1/f^1.5 and 2-OU).
- **The price is power.** At β = 1 a 1-SD trend is found 8% of the time instead of 15.5% (part of the default's
  figure is its own 7% false-positive rate). Intervals are about 20% wider, except for storage-dominated records,
  where they are narrower.
- **One misspecification cannot be fixed from the data.** If the spectrum is nearly flat at sub-annual scales and
  steep beyond a few years, every variant gives 19–27% false positives.
  - Even with the *true* shape added to the model, the test gives 9.0% at prior weight 0.5. It is calibrated
    (2.5%) only when the analyst puts 99% prior weight on that shape (`a2_robust_noise.py oracle`).
  - The likelihood prefers a plain power law in 60% of these records even when the true shape is offered.
  - 25 years of monthly grabs simply cannot tell low-frequency steepening from a trend. Only outside information
    can: a longer or daily record of the same constituent (sensor conductance or turbidity) or the spectrum pooled
    over a region.
- On real rivers the default passed the placebo test (§3.4, 5.3%), so this failure mode is not common in the 77
  USGS series. It is a reason to check the long-period spectrum before claiming a trend in a record whose short-term
  variability looks white.
- **Recommendation:** keep the default for routine reporting, because it is calibrated on real rivers and has more
  power. Use `noise="robust", null="h1post"` as a sensitivity check for headline claims. A trend significant
  under both is robust to the noise shape. A trend significant only under the default should be reported as
  "sensitive to the noise model".

### 3.3 Decomposition recovery

Design: 150 trials (`decomposition_recovery`). DGP: season + 0.3·same-day log Q + sponge + 1 SD trend +
1/f^1 residual + nugget, 25 yr monthly, 10 yr flow burn-in. Figures are median R² of each recovered
component against the truth.

| Sponge in truth | flow | sponge | trend | slow 1/f (>1 yr band, kriged) | trend CI coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exactly 90 d + 3 yr filters | 0.99 | 0.98 | 0.73 | 0.57 | 89% |
| Gamma store (mean 2 yr), not spanned exactly | 0.99 | 0.86 | 0.60 | 0.26 | 89% |

The 1/f residual is split into a **slow band** (periods > 1 yr, `fractal_slow`) and a **fast band**
(`fractal_fast`). With monthly grabs the fast band cannot be told apart from white noise, so REML
often puts the nugget near zero and lets the fast band absorb the noise. The slow band is the
interpretable "unexplained multi-year persistence". When the true store is not spanned by the two
filters, the leftover storage signal goes into the slow band and the trend, which lowers both R².

- **Same-day flow and sponge are recovered well.** The split between slow parts (sponge, trend,
  1/f residual) is moderately accurate: they compete for the same low-frequency variance. The
  decomposition's own coefficient SEs are plug-in, so use `signal_test` for inference on the trend.

### 3.4 Calibration on real rivers (placebo test, roadmap A1)

`studies/fgta_wq/usgs/placebo_calibration.py`. On each of the 77 real USGS series, the test signal is an
**independent synthetic daily 1/f^b series** (b = 0.5, 1.0, 1.5; 4 draws each) sampled on the real grab dates.
It cannot be related to the river, so the true coefficient is zero and the rejection rate is the real-data
false-positive rate. No ground truth is needed. Mean model: full sponge-normalised design including the trend.
That makes 924 tests, with intervals that resample whole series.

| test | all placebos | b = 0.5 | b = 1.0 | b = 1.5 (trend-like) |
| :--- | :---: | :---: | :---: | :---: |
| **`fgta_wq` bootstrap** | **5.3%** (3.8–6.9) | 6.5% | 4.5% | 4.9% |
| `fgta_wq` plug-in | 5.2% (3.8–6.8) | 7.1% | 4.9% | 3.6% |
| CAR(1) GLS (GAM-style errors) | 8.1% (6.4–9.8) | 5.8% | 9.1% | 9.4% |
| OLS + 200-day block bootstrap (WRTDS-style) | 11.0% (9.0–13.2) | 7.1% | 9.7% | 16.2% |
| OLS | 17.2% (14.2–20.5) | 7.5% | 14.9% | 29.2% |

- The `fgta_wq` bootstrap p-values are uniform: 5/10/25/50% quantiles 0.045 / 0.105 / 0.265 / 0.510, KS D = 0.022.
- Per-series rejection counts match the binomial expectation for a correct 5% test.
- **The noise model holds on real rivers, not only in simulation.** The standard methods over-reject most for red,
  trend-like signals, which is exactly the case that matters for trends.
- By species, the `fgta_wq` bootstrap ranges from 1% (turbidity) to 10% (SSC). The SSC figure comes mainly from one
  series, Choptank SSC, where every method over-rejects (OLS 6/12, CAR(1) 5/12, `fgta_wq` 4/12). The other nine SSC
  series give 7.4%. Watch SSC, which is heavy-tailed and storm-dominated.
- The standard tests' inflation here is milder than in the trend simulations (§3.2 note). A placebo shares only part
  of its variance with the lowest frequencies, whereas a linear trend puts all of its variance there.
- The plug-in test is also near nominal on these long records (median N = 625). The bootstrap's advantage shows
  for trend columns and shorter records (§3.2).

## 4. Real data: 10 USGS rivers × 8 species, 1995–2025

`studies/fgta_wq/usgs/run_usgs_fgta_wq.py` fetches USGS Samples-API grabs and NWIS daily Q, with Q from 1985 so the
3-yr store has a 10-yr burn-in. It covers 10 sites: Choptank, Susquehanna, Patuxent, Potomac,
Rappahannock, Pamunkey, Mattaponi, James, Appomattox and Kansas. Species are NO3, NH4, TP, SRP, SSC,
TURB, DO and DOC. A series is used if N ≥ 100 and censoring ≤ 40% (non-detects imputed by an independent Tobit;
see §4e for the censoring-aware method that replaces it), which leaves 77 series with median
N = 625. Storm-flagged grabs make up a median of 45% of samples (range 3–60%). Results:
`studies/fgta_wq/usgs/usgs_fgta_wq_results.csv`. Figures: `studies/fgta_wq/figures/` (made by `studies/fgta_wq/usgs/plot_usgs_fgta_wq.py`).
All numbers below are from the run with the A3 default nugget prior (Beta(1.2, 3)); the pre-A3 run differed by
≤ 0.05 in every median β and by ≤ 2 series in every count.

**β**

| Mean model | median β | median 95% CI width | series with nugget fraction > 0.05 |
| :--- | :---: | :---: | :---: |
| season only (raw) | 0.80 | 0.29 | 9 / 77 |
| + same-day Q (flow-adjusted) | 0.86 | 0.37 | 31 / 77 |
| + same-day Q + S90 + S1095 (sponge) | 0.75 | 0.41 | 23 / 77 |
| flow-adjusted, routine grabs only | 0.83 | — | — |

- Flow-adjusted β on all grabs differs from routine-only β by a median of +0.005. **With same-day Q in
  the model, storm targeting does not bias β.**
- Median flow-adjusted β by species: DOC 1.04, SRP 0.97, NO3 0.96, TP 0.87, TURB 0.81, SSC 0.81,
  NH4 0.73, DO 0.72. This is the red-noise regime the method targets.
- Adding the sponge lowers β in most series. That is consistent with antecedent storage carrying part
  of the long memory. It is the attribution the sponge idea promised, and here it is measured.
- 27 series have field replicates. Their QA-anchored β has a median of 0.86.

**Trends** (bootstrap-calibrated, B = 299)

- p < 0.05: raw 13/77, flow-adjusted 12/77, sponge-normalised 14/77. The plug-in BMA t-test gives
  10/8/13; the bootstrap is not uniformly more conservative, only correctly calibrated.
- Sponge-normalised confidence categories: Virtually certain 10, Very likely 23, Likely 29, As likely
  as not 15.
- **Adding the sponge shrinks the trend SE in 58/77 series** (median −13%). By species: DOC −49%,
  TP −38%, TURB −37%, SSC −36%, NH4 −10%, NO3 −7%, SRP −4%, DO −3%. For flow-driven particulate and
  organic constituents, this is a real precision gain, roughly equivalent to doubling the record length.

**Decomposition** (median variance share of each component at the sample dates; shares need not sum to 1)

| species | seasonal | same-day flow | sponge | trend | slow 1/f | fast 1/f + nugget |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DO | 0.83 | 0.02 | 0.01 | 0.00 | 0.02 | 0.17 |
| DOC | 0.28 | 0.52 | 0.23 | 0.02 | 0.04 | 0.28 |
| NH4 | 0.26 | 0.19 | 0.05 | 0.01 | 0.03 | 0.52 |
| NO3 | 0.15 | 0.32 | 0.04 | 0.03 | 0.06 | 0.35 |
| SRP | 0.19 | 0.15 | 0.03 | 0.13 | 0.10 | 0.30 |
| SSC | 0.06 | 0.91 | 0.07 | 0.00 | 0.01 | 0.17 |
| TP | 0.18 | 0.80 | 0.12 | 0.01 | 0.03 | 0.25 |
| TURB | 0.10 | 0.85 | 0.07 | 0.00 | 0.02 | 0.14 |

The sponge carries a noticeable share only for DOC (23%) and TP (12%). Its large effect on the trend
SE for particulates comes from removing slow, flow-history-driven wander that would otherwise be
confounded with trend, even when its variance share is small. Per-site figures show the observed grabs
(routine filled, storm hollow) with the daily reconstruction, then each component on its own axis:
`decomposition_Choptank_NO3.png`, `decomposition_Potomac_DOC.png`, `decomposition_Susquehanna_TP.png`
and `decomposition_James_SSC.png`.

## 4a. Head-to-head with WRTDS and WRTDS-K (roadmap A4)

`studies/fgta_wq/a4_wrtds/` runs EGRET 3.0.12 (WRTDS and WRTDS-K, the USGS reference tools) and `fgta_wq` on the
same 77 series. Every sample is held out once, in two cross-validation designs:
- **random:** 5 folds of random samples. This is gap filling: neighbouring samples are close in time, the use case
  WRTDS-K was built for.
- **year:** 5 folds of whole calendar years. Every held-out year sits between training years, so a prediction must
  come from the mean model and the long-memory residual, not from close neighbours.

All methods are scored in log10 on the 44,682 held-out uncensored samples. WRTDS-K is scored by its log-space
conditional mean, from a copy of `EGRET::WRTDSKalman` that also averages log concentration over its Monte Carlo
iterations. `fgta_wq.predict` is universal kriging under the fitted 1/f covariance. DO is modelled in log10 here.

Held-out skill (median over series of 1 − MSE / MSE_WRTDS; "best" = lowest RMSE of the five methods; "beats K" =
share of series where the method beats WRTDS-K; 90% prediction-interval coverage):

| method | random: skill | best | beats K | cov90 | year: skill | best | beats K | cov90 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WRTDS | 0 | 10/77 | 29% | 0.90 | 0 | 17/77 | 78% | 0.88 |
| WRTDS-K (AR(1) residual kriging) | +3.3% | 12/77 | — | **0.84** | −0.8% | 6/77 | — | 0.86 |
| fgta: level, season, logQ, logQ², trend (no kriging) | −11.7% | 0/77 | 13% | 0.94 | −7.1% | 4/77 | 29% | 0.93 |
| fgta: same + kriged 1/f residual | +6.5% | 11/77 | 69% | 0.91 | −2.4% | 2/77 | 44% | 0.91 |
| **fgta: + sponge (S90, S1095) + kriged 1/f** | **+10.0%** | **44/77** | **82%** | 0.91 | **+5.2%** | **48/77** | **71%** | 0.91 |

- **The full fgta_wq model is the best predictor of held-out grabs in both designs.** Against WRTDS-K its median
  skill is +6% (interquartile range +1.5 to +15%) for random gaps and +6% (−2 to +18%) for whole held-out years.
  - The biggest gains are for flow-history-driven constituents. For DOC it is +29% over WRTDS in both designs. For
    whole years, TP gains +17% and turbidity +12%.
  - For DO, NH4 and SSC the methods are close (≤ 7%).
- **Where the gain comes from:**
  - The parametric mean model alone (the same covariates as WRTDS) is *worse* than WRTDS's flexible weighted
    surface, by 7–12%.
  - Kriging the residual with the 1/f covariance beats WRTDS-K's AR(1) kriging in 69% of series for random gaps.
    WRTDS-K adds nothing over WRTDS for whole held-out years, because its AR(1) correlation (ρ = 0.9 per day) has
    decayed by then; a 1/f residual still carries information a year away.
  - The sponge covariates turn a small deficit into a clear gain for whole years.
  - The hybrid follow-up below shows that a richer *parametric* flow model closes this gap and more.
- **Calibrated intervals:**
  - fgta 90% prediction intervals cover 91% of held-out grabs, and WRTDS's cover 88–90%.
  - **WRTDS-K's intervals are too narrow (84–86%).** AR(1) kriging is over-confident between samples, which matters
    for WRTDS-K daily-load uncertainty.
- **Trend agreement** (WRTDS flow-normalised concentration trend vs fgta flow-adjusted trend, both per decade):
  - Spearman correlation 0.81 (0.85 with the sponge-normalised trend), with the same sign in 81% of series.
  - The WRTDS trend lies inside the fgta 95% CI in 76 of 77 series.
  - All 12 series where fgta finds p < 0.05 have the same sign in WRTDS.
  - The 15 sign disagreements are all far from significant in fgta (p ≥ 0.33). They are mostly turbidity and SSC,
    where WRTDS reports declines of 9–21%/decade that the fgta intervals show cannot be told apart from 1/f wander.
- Outputs: `a4_output.txt` (summary and per-series trend table), `a4_rows.csv` (per series and design: RMSE and
  coverage of each method) and `a4_trend_rows.csv`.
- Reproduce: `a4_compare.py prep`, `wrtds` (needs R with EGRET), `fgta`, `score`. The WRTDS stage takes about
  8 CPU-minutes per series.

### 4a.1 Hybrids: a flexible mean with the 1/f residual

`a4_hybrid.py` scores three more models on the same folds and held-out grabs:
- **WRTDS replica + 1/f.** A Python copy of the WRTDS surface, whose predictions correlate 0.994–0.997 with
  EGRET's, plus its jackknife residuals kriged under the fitted 1/f covariance. This is WRTDS-K with the 1/f
  covariance in place of AR(1).
- **Rich fgta mean.** The fgta GLS with a more flexible but still parametric mean:
  - season (2 harmonics);
  - log Q, (log Q)², (log Q)³;
  - log Q × season (1 harmonic), log Q × time;
  - a 4-df natural spline of time;
  - the sponge (S90, S1095);
  - plus the kriged 1/f residual.
- **Ablations of the rich mean:** a linear trend in place of the spline, and no sponge.

| method (skill vs WRTDS, median over 77 series) | random: skill | best of 6 | beats WRTDS-K | year: skill | best of 6 | beats WRTDS-K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| WRTDS-K | +3.3% | 2 | — | −0.8% | 1 | — |
| fgta: sponge + kriged 1/f (§4a) | +10.0% | 3 | 82% | +5.2% | 9 | 71% |
| WRTDS replica + kriged 1/f | +10.0% | 10 | 90% | +1.1% | 10 | 70% |
| **rich fgta mean + sponge + kriged 1/f** | **+15.8%** | **60** | **95%** | **+9.8%** | **51** | **81%** |
| ablation: rich, linear trend instead of spline | +16.2% | | 95% | +10.7% | | 86% |
| ablation: rich, no sponge | +12.6% | | 91% | +2.6% | | 71% |

- **The rich fgta model is the best predictor in 60 of 77 series for random gaps and 51 of 77 for whole held-out
  years.** Its 90% intervals cover 91%. It beats the §4a fgta model in 94% and 77% of series.
  - Gains over WRTDS are largest for DOC (+30%), TP (+24%) and turbidity (+16–20%) in both designs.
- **Swapping the WRTDS surface into the 1/f model helps for gap filling but not for whole years.** Its +10% for
  random gaps equals the §4a fgta model, but it gives only +1% for held-out years.
  - The local surface has no sponge and cannot carry flow-history information across a missing year.
  - The 1/f residual alone recovers little of that.
- **The ablations locate the gain:**
  - The time spline is unnecessary: a linear trend does as well (+16% / +11%), and better in 64% / 81% of series.
  - The gain comes from the flexible flow terms: a curved C–Q relation, season-dependent C–Q and C–Q drift.
  - Without the sponge, the whole-year skill falls from +11% to +3%. The sponge is what carries information
    across a missing year.
- **Consequence for trend reporting:** the linear-trend version is a valid `signal_test` design. Its trend
  coefficient is the flow-adjusted trend at mean log Q (log Q is standardised). §4a.2 checks it on real data.
- Outputs: `a4_hybrid_output.txt` and `a4_hybrid_rows.csv`. Reproduce with `a4_hybrid.py run`, then `ablate`,
  then `score`, using the A4 work directory; this takes about 1.5 CPU-hours.

### 4a.2 The richer flow terms for trends, and how they differ from the sponge

`flow_features(..., rich=True)` returns the richer flow block:
- log Q, (log Q)², (log Q)³;
- log Q × cos and log Q × sin of the annual cycle;
- log Q × time.

The sponge columns (S90, S1095) are unchanged.

**In plain words.** Both describe how flow drives concentration, but they look at different moments:
- **The richer flow terms are about today's flow.** How does the river respond to the water passing on the day
  of the sample?
  - The basic model draws one curve: more flow, more (or less) concentration.
  - The richer model lets that curve bend harder at the extremes (a big storm can flush sediment or dilute
    nitrate beyond what a gentle curve allows).
  - It lets the response differ by season: a spring storm on bare fields is not an autumn storm under leaf
    litter.
  - It lets the response change slowly over the years (C–Q drift), for example a river that has become more
    storm-responsive for phosphorus.
- **The sponge is about past flow.** How wet has the catchment been over the last 3 months (S90) and 3 years
  (S1095)? After wet years, soils and groundwater are full, so the river carries different concentrations even on
  a day of ordinary flow.
- **Picture a kitchen sponge.** The richer flow terms describe how hard you are squeezing it right now, and how its
  drip depends on the squeeze, the season and its age. The sponge terms describe how full of water it already was.
- **They do different jobs** (ablation, §4a.1):
  - The richer flow terms improve prediction everywhere: +5–6 points of skill, both for random gaps and for held-out years.
  - Only the sponge carries information across a missing year. Without it, whole-year skill falls from +11% to
    +3%. Today's flow says nothing about the samples a year away; the catchment's memory does.
- **For trends**, both are adjustments, so that a wet decade or a change in storm response is not reported as a
  trend. The sponge also shrinks trend SEs by 35–47% for DOC, TP, SSC and turbidity (§4). The richer flow terms
  leave SEs about the same (below).

**Real-data checks** (`studies/fgta_wq/usgs/rich_design_usgs.py`, 77 series, B = 299, same seeds):

| design | median trend SE | per-series SE ratio vs current (IQR) | trends with p < 0.05 |
| :--- | :---: | :---: | :---: |
| flow-adjusted, current | 0.0063 | — | 11/77 |
| flow-adjusted, rich | 0.0074 | 1.00 (0.93–1.16) | 9/77 |
| sponge-normalised, current | 0.0045 | — | 15/77 |
| **sponge-normalised, rich** | 0.0048 | 0.99 (0.94–1.07) | 16/77 |
| sponge-normalised, rich without log Q × time | 0.0049 | 0.98 | 14/77 |

- **The trend estimates barely move.**
  - Spearman correlation 0.97 (flow-adjusted) and 0.98 (sponge-normalised) between current and rich slopes.
  - The median shift is 0.08 of an SE, and the sign is the same in 94–96% of series.
  - Only one series moves by more than 1 SE.
  - Conclusions change only for 1–3 borderline series per design (p between 0.02 and 0.15):
    - Choptank DOC and SSC lose flow-adjusted significance;
    - Patuxent NH4 and Mattaponi DOC gain sponge-normalised significance;
    - Susquehanna turbidity loses it.
- **The test stays calibrated with the extra columns.** The A1 placebo test with the rich sponge design and the
  same 924 placebos gives 5.0% (95% CI 3.6–6.5). The A1 result with the current design was 5.3%. p-value
  quantiles: 0.050 / 0.107 / 0.265 / 0.500 (uniform: 0.05 / 0.10 / 0.25 / 0.50).
  - By species, DO is 1.7%, turbidity 2.1%, DOC 8.3% and TP 7.5% (12 tests per series, so ±3–4 points per
    species).
- **Recommendation:** use `rich=True` with the sponge for decomposition, prediction and the sponge-normalised trend.
  - It predicts best, it is calibrated, and it gives the same trends with a better-specified flow adjustment.
  - Its log Q × time column also gives the C–Q drift estimate (§5) inside the same model.
  - The `flow_features` default stays `rich=False`, so earlier outputs reproduce. The §4 USGS table was made with
    the current design.
  - Outputs: `rich_design_output.txt`, `rich_design_rows.csv` and `rich_design_placebo_rows.csv`.

### 4a.3 Which flow terms for the trend test: plain + C–Q drift (`usgs/drift_design_usgs.py`)

The rich terms raise the detectable trend of the flow-adjusted model (§4g). The curvature and seasonal C–Q terms
remove storm-scale variance, so the residual looks more persistent and the calibrated test widens; the C–Q drift
term costs nothing. So the trend tests were rerun on the 77 series with six designs built by `flow_features`
exactly as `site_report` builds them (B = 299), and the A1 placebo test was run on three of them (the same 924
placebos, B = 199):

| Design (+ season, + trend) | Placebo false positives | Significant | Median MDT80 (log species) | MDT vs plain + drift (geometric mean) |
| :--- | :---: | :---: | :---: | :---: |
| flow-adjusted, plain (log Q, log Q²) | (not run; A1 plain sponge 5.3%) | 11/77 | ±47% per decade | 0.99 |
| **flow-adjusted, plain + drift** | **5.1% (3.6–6.8)** | 10/77 | ±47% | 1.00 |
| flow-adjusted, rich | 4.5% (3.2–6.2) | 9/77 | ±62% | 1.12 (≥ 1.2 in 20 of 67) |
| flow + storage, plain | 5.3% (A1) | 15/77 | ±31% | — |
| **flow + storage, plain + drift** | **4.8% (3.2–6.4)** | 15/77 | ±32% | 1.00 |
| flow + storage, rich | 5.0% (§4a.2) | 16/77 | ±35% | 1.02 |

- **All designs are calibrated.** No design is safer than another, so choose on power and meaning.
- **Plain + drift recovers the flow-adjusted power.** The rich terms enlarge its MDT by 12% on average and by 20% or
  more in 20 of 67 series. With storage terms the designs are equivalent (the storage filters absorb the slow
  wander either way).
- **Estimates do not move** (Spearman 0.98–0.99 between designs, median shift 0.03–0.06 SE); significance changes
  only for borderline series (p 0.03–0.09), e.g. Choptank DOC and SSC regain flow-adjusted significance.
- **Recommendation and the `site_report` default:** trend tests with `trend_flow="drift"` (log Q, log Q², log Q ×
  time: the trend at mean flow, with the C–Q slope free to drift); the rich terms for flow normalisation,
  prediction, loads and decomposition, where their better fit matters and the trend is not tested.
  Outputs: `drift_design_output.txt`, `drift_design_rows.csv`, `drift_design_placebo_rows.csv`.

## 4b. Uncertainty bands and loads (roadmap C1)

`decompose_bands(t, y, blocks, daily, q=Q, log_base=10, load_factor=...)` returns **joint posterior draws** of
everything `decompose` estimates, on a daily grid. From them it gives pointwise bands and water-year totals.

```python
feats = fw.flow_features(q_day, q_cfs, t, taus=(90.0, 1095.0), rich=True)
s = (feats["day"] >= day0) & (feats["day"] <= day1)            # daily grid covering the samples
r = fw.decompose_bands(t, y, {"flow": feats["flow"], "sponge": feats["sponge"]},
                       {"day": feats["day"][s], "flow": feats["flow_daily"][s], "sponge": feats["sponge_daily"][s]},
                       B=500, q=q_daily[s], log_base=10.0, load_factor=2.446576)   # mg/L x cfs -> kg/day
lo, hi = r.band("slow", 0.9)        # trend + slow 1/f, 90% band;  also "conc", "load", "flow", "sponge", ...
print(r.table())                    # water-year load and mean concentration with 90% bands
```

**How it works (conditional simulation).** Each of the B draws does four things:
1. It takes the noise parameters (β, nugget ratio) from the REML grid posterior, and σ² from its posterior.
2. It simulates a daily 1/f series with exactly the model covariance, plus nugget at the sample days.
3. It runs the *same* linear estimator (GLS coefficients, kriged daily residual and its slow band) on those fake
   data.
4. It adds the difference between the simulated truth and its estimate to the estimate from the real data.

Under the model this is an exact draw of coefficients and daily residual together. Every output is a function of
the same draws, so the bands are coherent: daily components, the latent daily concentration, trend + slow 1/f,
daily loads Q × C, and water-year loads and mean concentrations. The grab-scale nugget is treated as measurement
error and left out of the loads; `nugget_in_load=True` treats it as real within-day variability.

**Coverage in simulation** (`studies/fgta_wq/validation/c1_bands.py`):
- Each record is 25 years of ~255 monthly grabs, with known daily truth.
- The share of days, or water years, whose truth lies inside the pointwise 90% band is averaged over 200 records.
- With B = 200 draws, even a perfectly calibrated band covers only **0.891** on average (finite-draw effect). It is
  0.896 at B = 500.
- The three scenarios:
  - the model's own sponge filters;
  - a redder 1/f^1.5 residual;
  - a Gamma-store sponge that the 90 d + 3 yr filters cannot represent (misspecified).

| quantity | sponge exact: posterior | plug-in θ | **true θ (oracle)** | 1/f^1.5: posterior | sponge misspecified: posterior |
| :--- | :---: | :---: | :---: | :---: | :---: |
| flow component | 0.885 | 0.870 | 0.880 | 0.885 | 0.890 |
| sponge component | 0.885 | 0.864 | 0.878 | 0.877 | *0.503* |
| linear trend | 0.910 | 0.855 | 0.875 | *0.845* | 0.895 |
| slow 1/f (periods > 1 yr) | 0.907 | 0.874 | 0.884 | 0.871 | 0.858 |
| trend + slow 1/f | 0.887 | 0.866 | 0.887 | 0.879 | *0.702* |
| latent daily concentration (and daily load) | *0.862* | 0.820 | 0.896 | 0.913 | *0.829* |
| **water-year load** | **0.894** | 0.852 | 0.892 | **0.892** | **0.888** |
| **water-year mean concentration** | **0.902** | 0.855 | 0.891 | **0.886** | **0.899** |

- **The machinery is exact.** With the true noise parameters, every quantity covers 0.875–0.896 (plus 0.91 at
  1/f^1.5), which is the nominal level for B = 200. The oracle column for the other scenarios is in
  `c1_bands_output.txt`.
- **Integrating over the noise parameters is necessary.** Fixing them at the REML optimum (plug-in) under-covers
  everything by 3–5 points. The default `theta="posterior"` recovers most of that.
- **Water-year loads and mean concentrations are calibrated in every scenario** (0.886–0.902), including the
  misspecified sponge. These are the headline numbers for load reporting.
- **Daily latent concentration is the weakest:** 0.83–0.86 with a 1/f^1 residual. Separating the nugget from
  fast 1/f variation is hard with monthly grabs, and the true-θ band reaches 0.896. Read daily bands as slightly
  optimistic, and annual ones as reliable.
- **The trend band is a Bayesian interval, not the calibrated test.** It under-covers at 1/f^1.5 (0.845). Use
  `signal_test`'s bootstrap-t CI for trend inference (§3.2) and the bands for display.
- **Component bands need a correct sponge form.** If the true catchment memory is not spanned by the filters, the
  sponge and slow-component bands miss (0.50 and 0.70), because part of the true sponge is absorbed into the slow
  1/f part. Loads and concentrations are unaffected. This is the §2 caveat that slow components trade variance,
  now quantified.

**Real rivers: loads against EGRET** (`studies/fgta_wq/a4_wrtds/c1_loads_usgs.py`):
- 59 series (NO3, NH4, TP, SRP, SSC, DOC at 10 sites), 1,702 water years.
- fgta uses the rich flow terms plus the sponge, B = 200. It is compared with EGRET's WRTDS and WRTDS-K annual
  fluxes, full-record fits by `c1_egret_flux.R`.

| species | series | total flux fgta / WRTDS | fgta / WRTDS-K | log-flux correlation with WRTDS-K | WRTDS-K inside fgta 90% band | fgta 90% band width |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DOC | 10 | 0.97 | 0.99 | 0.98 | 82% | ±7% |
| NH4 | 9 | 0.92 | 0.97 | 0.99 | 96% | ±19% |
| NO3 | 10 | 1.07 | 1.03 | 1.00 | 89% | ±11% |
| SRP | 10 | 0.95 | 0.97 | 0.99 | 94% | ±15% |
| SSC | 10 | 0.86 | 0.97 | 0.98 | 90% | ±22% |
| TP | 10 | 0.87 | 0.94 | 0.98 | 82% | ±13% |
| **all** | 59 | 0.94 | **0.98** | **0.99** | **89%** | ±15% |

(Medians over series. "Width" is half of (95th − 5th percentile) / median of the water-year flux.)

- **fgta loads agree with WRTDS-K**, the USGS method for annual loads:
  - the median series total is within 2%;
  - year-to-year log fluxes correlate 0.99;
  - WRTDS-K's annual flux falls inside the fgta 90% band in 89% of series-years.
- WRTDS without kriging runs 6% higher, and higher still for TP and SSC (13–14%); its fluxes fall inside the band in
  only 64% of years. The kriged residual matters for loads as it did for prediction (§4a).
- **The bands are informative.**
  - The median band is ±15% of the annual flux. The narrowest series are about ±5% (DOC), and the widest tenth are
    ±30% or more.
  - Kansas NO3 is ±100%: monthly grabs on a flashy prairie river cannot pin down daily nitrate, and its total flux
    is 37% above WRTDS-K.
  - WRTDS and WRTDS-K give no comparable annual interval out of the box.
- **Design sensitivity is a separate check.** Swapping the rich flow terms for plain log Q + (log Q)² changes the
  total flux by a median of only 0.6%, but by more than 10% in 5 of 59 series and by more than 20% in 4. Kansas NO3 and
  James TP are among them.
  - High-flow days dominate loads and few grabs sample them, so the shape of the C–Q curve at extremes is uncertain.
    That model-structure uncertainty is not inside the bands.
  - Report loads from the rich design, and flag series where the plain design moves the total by more than the band.
- Figures: `figures/c1_loads_Potomac_TP.png`, `c1_loads_Choptank_NO3.png` and `c1_loads_Kansas_NO3.png`. Each shows
  the daily concentration band over the last 3 years, trend + slow 1/f with its band, water-year flux against
  WRTDS and WRTDS-K, and the flow-normalised flux against WRTDS FNFlux (§4c).
- Outputs: `c1_loads_output.txt` and `c1_loads_rows.csv`. Reproduce in this order:
  1. `c1_loads_usgs.py egret` (R with EGRET; about 1 min per series);
  2. `fgta` (about 30 s per series at B = 200);
  3. `fgta_plain`;
  4. `score`;
  5. `c1_plot.py`.

![Potomac TP: bands and loads](../studies/fgta_wq/figures/c1_loads_Potomac_TP.png)

## 4c. Flow-normalised flux and concentration trends

WRTDS reports trends as **flow-normalised (FN)** flux and concentration: for each day, average the model over every
flow that has been seen on that calendar day in the record, so that wet and dry years stop moving the series. What
is left is change in the river's response to flow: a trend, a shift in the C–Q relation, or both. `decompose_bands`
now does the same, inside the same posterior draws as the loads, so the FN series and its change come with bands.

```python
dec = fw.decompose_bands(t, y, blocks, daily, q=q_daily, B=500, log_base=10.0,
                         block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]},
                         flow_normalise=("flow", "sponge"))
print(dec.fn_table())          # FN flux / conc by water year, and the first-to-last change with its band
dec.fn["flux_change_pct"]      # quantiles of the % change; also conc_*, *_change_per_decade_pct, p_*_decrease
```

How it works, per draw:
- **Flow and sponge blocks are normalised.** For a target day they take the values from every grid day with the same
  calendar date. The flow-by-time column (`logQ·time` in the rich design) is rebuilt as log Q of the source day
  times the time of the target day, so a drifting C–Q slope is kept, as in WRTDS.
- **The fast 1/f part** (periods under a year) enters as its lognormal mean factor; it is stationary and cancels in
  any ratio.
- **Two FN series.** The annual FN series includes the slow 1/f wander, like WRTDS FNFlux. The **change** is
  computed from the smooth series with the slow part set to zero: last vs first full water year, so it measures
  trend + C–Q drift only. The slow wander is uncertainty about the change, not part of it.

**Simulation** (`studies/fgta_wq/validation/c1_flux_trend.py`): the c1_bands world (25 yr of monthly grabs, ln
concentration, 1/f residual, nugget sd 0.35), plus a C–Q slope that can drift. 200 records per scenario, B = 200;
the nominal coverage of an empirical 90% band at that B is 0.891.

| scenario | true FN flux change | coverage | band excludes 0 | true FN conc change | coverage | band excludes 0 | annual FN flux band coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| no change, β = 1 | 0% | 0.950 | 0.050 | 0% | 0.945 | 0.055 | 0.901 |
| trend, β = 1 | −62% | 0.950 | 0.330 | −62% | 0.945 | 0.340 | 0.900 |
| C–Q drift only | +58% | 0.950 | 0.135 | +22% | 0.945 | 0.065 | 0.900 |
| trend + drift | −40% | 0.950 | 0.135 | −54% | 0.945 | 0.245 | 0.899 |
| no change, β = 1.5 | 0% | 0.910 | 0.090 | 0% | 0.915 | 0.085 | 0.883 |
| trend, β = 1.5 | −62% | 0.910 | 0.145 | −62% | 0.915 | 0.135 | 0.883 |
| trend, wrong sponge shape | −62% | 0.905 | 0.215 | −62% | 0.905 | 0.205 | 0.761 |

- **The change bands are calibrated or slightly conservative** (0.905–0.95 against 0.891). With no change, a change is
  flagged in 5–9% of records. Median log-ratio bias is within ±0.11.
- The trend and drift scenarios share noise draws, and the log change is linear in the coefficients, so their
  coverage is the same by construction. There are effectively three independent checks: β = 1, β = 1.5 and the
  wrong sponge shape.
- A drift in the C–Q slope shows up in FN flux more than in FN concentration, because flux weights high flows.
- **Annual FN flux bands** cover 0.88–0.90, but 0.76 when the sponge has the wrong shape: FN averages the sponge
  over the record's flows, so a misspecified sponge moves the annual level. The change, a ratio, is barely affected.
- The simulated bands are wide (median 2.7 ln units at β = 1): 25 years of strongly persistent noise cannot pin a
  trend well. On real rivers the median is 0.9.

**Real rivers: against WRTDS FNFlux and FNConc** (`c1_loads_usgs.py score_fn`, the same 59 series as §4b; change
from first to last full water year, identical in both methods):

| | Spearman r with WRTDS | same sign | WRTDS change inside fgta 90% band | fgta band excludes 0 | of those, WRTDS same sign | median fgta change per decade |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FN flux | 0.72 | 73% | 88% | 12 / 59 (7 down, 5 up) | 12 / 12 | −0.3% |
| FN concentration | 0.85 | 85% | 97% | 20 / 59 (13 down, 7 up) | 19 / 20 | −5.9% |

- **FN concentration trends agree well with WRTDS; FN flux trends agree more loosely**, as expected: flux depends on
  the C–Q curve at rarely sampled high flows (the design sensitivity of §4b). Every FN flux change fgta calls
  clear has WRTDS's sign.
- By species, the median FN concentration change per decade is SRP −16%, NH4 −10%, NO3 −8%, TP −7%, DOC −1% and
  SSC +5%.
- Examples: James SRP FN flux −81% [90%: −92, −44] (WRTDS −79%); Patuxent NO3 −53% [−72, −13] (WRTDS −55%);
  Choptank TP +105% [+24, +247] (WRTDS +128%).
- **Potomac TP**: FN concentration −40% [−61, −10] while FN flux is flat (−5% [−38, +52]). Concentration fell at
  ordinary flows while high-flow concentrations did not, consistent with the steepening C–Q slope found in §5.
  WRTDS shows the same pattern more weakly (FNConc −17%).
- **The one disagreement**: Pamunkey DOC FN concentration −18% [−29, −2] in fgta, +34% in WRTDS. Treat a single
  method's call there as unresolved.
- The bands are what WRTDS lacks out of the box (the EGRETci block bootstrap gives intervals for WRTDS trends, at much
  higher cost). They do **not** include design uncertainty: check FN flux changes with the plain design too.

Caveats:
- Stationary FN assumes the flows of the whole record are a fair sample of every year. When the flow regime itself
  changes, use the moving flow window of §4c.1.
- The change is measured between the first and last full water year of a linear trend plus linear C–Q drift. A
  step or a reversal needs the change-test tools of §5.
- Outputs: `c1_fn_output.txt` and `c1_fn_rows.csv`, after the §4b stages: `c1_loads_usgs.py fgta` (writes
  `c1_fn.csv` and `c1_fn_change.csv` per series), then `score_fn`.

![Potomac TP: the bottom panel is the FN flux](../studies/fgta_wq/figures/c1_loads_Potomac_TP.png)

### 4c.1 A moving flow window (generalised flow normalisation)

Stationary FN averages each day over the flows of **every** year. If the flow regime changes (wetter decades, more
extreme storms, regulation), that hides a real part of the change in flux. EGRET's answer is generalised flow
normalisation (GFN): year Y is normalised over the flows of years Y−w … Y+w only. `fn_window=w` does the same
(EGRET's `windowSide`; at the ends of the record the 2w+1-year window shifts to keep its full width, as in EGRET's
`makeDateInfo`):

```python
dec = fw.decompose_bands(t, y, blocks, daily, q=q_daily, B=500, block_names=..., flow_normalise=("flow", "sponge"),
                         fn_window=7)                           # 15-yr window, a common EGRET choice
print(dec.fn_table())   # adds: "of which C-Q part (stationary FN) ...; flow-regime part (15-yr window) ..."
```

The same draws give both normalisations, so the total change splits into two parts:
- **total**: the change of the windowed FN series;
- **C–Q part**: the change of the stationary FN series, which is trend + C–Q drift (EGRET's CQTC);
- **flow-regime part**: total / C–Q part (EGRET's QTC, as a ratio here, so the two parts multiply).

The flow-regime part has a much narrower band than the C–Q part. Flows are observed, so only the C–Q curve is
uncertain.

**Simulation** (`studies/fgta_wq/validation/c1_gfn.py`): the §4c world (β = 1), plus a flow regime that gets wetter
or drier by 0.8 sd of log Q over the 25-yr record. Window 15 yr; 200 records per scenario; B = 200 (nominal 0.891).

| scenario | total FN flux: coverage | band excludes 0 | C–Q part: true | coverage | band excludes 0 | flow part: coverage | stationary band read as total: coverage | annual GFN flux coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| no change | 0.955 | 0.46 | 0% | 0.950 | 0.050 | 0.870 | 0.63 | 0.903 |
| wetter | 0.970 | 0.52 | 0% | 0.955 | 0.045 | 0.885 | 0.55 | 0.898 |
| trend, wetter | 0.970 | 0.42 | −62% | 0.955 | 0.280 | 0.885 | 0.55 | 0.898 |
| trend + C–Q drift, wetter | 0.965 | 0.47 | −39% | 0.960 | 0.095 | 0.880 | 0.57 | 0.898 |
| trend + C–Q drift, drier | 0.935 | 0.68 | −39% | 0.935 | 0.125 | 0.900 | 0.56 | 0.902 |

- **All three parts are calibrated.** Total and C–Q coverage is 0.935–0.97; the flow part is 0.87–0.90, so just
  under the nominal level. The C–Q part flags a change in 4.5–5% of records when there is none, even while flows
  trend strongly.
- **The windowed total is usually not zero, even with no imposed change.** Simulated flows are 1/f too, so the
  flows of the last 15 years differ from the first 15 in almost every record. With no imposed trend, the true flow
  part ranges from −88% to +557% (10th–90th percentile) in this deliberately flow-sensitive world. A band that
  excludes 0 for the total or the flow part is a real change in the flux the river delivers, not a false positive.
- **Reading the stationary band as the total change is wrong whenever flows move**: it covers the true total in only
  55–63% of records.
- Real rivers are far less flow-sensitive than this world: their median flow part is 7% (below).

**Real rivers against EGRET GFN** (`c1_loads_usgs.py egret_gfn`, `fgta_gfn`, `score_gfn`; EGRET `runSeries` with
`windowSide = 7` on the same full-record WRTDS surface):

| | Spearman r with EGRET | same sign | EGRET inside fgta 90% band | fgta band excludes 0 | of those, EGRET same sign | median size, fgta / EGRET |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FN flux, total | 0.76 | 81% | 92% | 11 | 11 | 22% / 25% |
| FN flux, C–Q part | 0.72 | 73% | 88% | 12 | 12 | 23% / 23% |
| FN flux, flow-regime part | 0.78 | 75% | **58%** | 38 | 30 | 6.6% / 3.9% |
| FN conc, total | 0.86 | 81% | 90% | 22 | 21 | 27% / 23% |
| FN conc, C–Q part | 0.85 | 85% | 97% | 20 | 19 | 27% / 25% |
| FN conc, flow-regime part | 0.53 | 76% | 63% | 24 | 20 | 3.0% / 2.0% |

- **The total and C–Q changes agree with EGRET** as well as stationary FN did (§4c). Every FN flux total that fgta
  calls clear has EGRET's sign.
- **The flow-regime part is usually small** (median 7% of FN flux, 3% of FN conc) but not always:
  Potomac TP −30% [−34, −26] (EGRET −19%), Susquehanna SSC −48% (EGRET +3%). On these Chesapeake records, the later
  window mostly delivers *less* flux for the same river behaviour (28 of 38 clear flow parts are decreases),
  although mean log Q rose slightly (median +0.08). The flow part follows the flows that dominate flux, the extremes,
  not the mean (rank correlation with mean log Q only 0.26).
- **Potomac TP**: total −32% [−57, +7] = C–Q −5% × flow regime −30%. EGRET: total +0.4% = C–Q +24% × flow −19%.
  Both put a large negative flow-regime part on Potomac TP; they disagree on the C–Q part, as in §4c.
- **The flow-regime part is model-dependent, and its band does not show it.** EGRET falls inside the fgta band in
  only 58% of series, because the band covers only C–Q parameter uncertainty (flows are known). The size of the flow
  part depends on how flux responds at the extreme flows that differ between windows. That is the C–Q shape at
  extremes: a global curve (fgta) against WRTDS's surface, which is local in time.
  - The sponge is not the main cause. Refitting without it leaves Susquehanna SSC at −49% and TP at −24%, against
    EGRET's +3% and 0%; only Rappahannock SSC moves most of the way (+28% → +10%, EGRET +4%).
  - The plain flow design moves them part of the way (−37%, −19%).
  - Report the flow-regime part with the design check of §4b, and treat a large disagreement with WRTDS as
    unresolved.
- Outputs: `c1_gfn_output.txt` and `c1_gfn_rows.csv`.

## 4d. What could each record have detected? Minimum detectable trend and equivalence (roadmap C3)

"No significant trend" is not "no trend". Under 1/f noise a 25-year monthly record often cannot detect even a
large change, and the result should say so. Every `signal_test` result now carries its own power curve:

```python
r = fw.signal_test(t, y, X0, tr, B=499)
r.mdt(0.8)                      # minimum detectable trend: smallest |slope| detected with 80% power at alpha 0.05
r.power(0.01)                   # power against a slope of 0.01 per yr (scalar or array)
r.ci(0.90)                      # bootstrap-t interval at any level
m = np.log10(1.25) / 10         # +-25% per decade, in log10 per yr
r.equivalence(m)                # True if the change is shown to lie inside +-m (TOST at 5%)
print(r.statement(margin=m, scale=fw.pct_per_decade, units="% per decade"))
# e.g. "inconclusive: changes from -18 to +31 % per decade are consistent with the data;
#       detectable with 80% power: -26 / +35 % per decade"
```

How it works:
- The refit on every bootstrap replicate keeps the trend column in the REML model. Adding a trend θ to a record
  therefore shifts its estimate by exactly θ and changes nothing else: the SE, the β posterior and the bootstrap
  critical value are unchanged (checked to 1e-13).
- Each of the B null replicates thus also says whether the test would have rejected had the true slope been θ:
  |t* + θ/SE*| > c. `power(θ)` is the share that would; `mdt(power)` inverts it. No extra simulation is needed.
- `equivalence(m)` is the two-one-sided-tests (TOST) statement: the 90% bootstrap-t interval lies inside ±m.
  `statement` gives one of three categories:
  - **detected** (p_boot < 0.05);
  - **no trend larger than m** (equivalence shown);
  - **inconclusive**, with the largest change consistent with the data and the MDT.
- The margin m is a policy choice (what size of change matters). State it before looking at the results.

**Does the MDT a record reports match the power the test really has?** (`validation/c3_mdt.py`; 300 null records
per scenario, B = 199; sizes are linear trends in SD of y over the record, as in §3.2.) The same invariance gives
exact ground truth: for each null record, the actual test outcome had it carried any trend θ. Averaged over
records, that is the test's true power curve.

| scenario | true MDT80 | record's own MDT80: median [10%, 90%] | mean predicted power where the true power is 0.2 / 0.5 / 0.8 | false equivalence claims at the margin | power at 1 SD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| β 0.5 | 1.05 | 0.92 [0.61, 1.78] | 0.19 / 0.51 / 0.78 | 6.7% | 79% |
| β 1.0 | 2.85 | 2.79 [2.10, 4.77] | 0.24 / 0.52 / 0.77 | 3.0% | 16% |
| β 1.5 | 4.90 | 4.99 [3.22, 7.88] | 0.30 / 0.59 / 0.76 | 6.7% | 9% |
| β 1.0, first 10 yr only | 3.60 | 3.39 [1.92, 6.09] | 0.32 / 0.56 / 0.77 | 5.3% | 12% |
| heavy-tailed nugget | 2.90 | 2.80 [2.05, 4.87] | 0.22 / 0.53 / 0.77 | 5.0% | 17% |
| storage-moderate catchment | 3.35 | 2.93 [2.01, 5.36] | 0.24 / 0.55 / 0.80 | 6.3% | 15% |
| two-pool OU (misspecified) | 3.20 | 3.30 [2.47, 4.73] | 0.24 / 0.58 / 0.75 | 8.7% | 15% |

"False equivalence claims" counts records with a true trend of exactly ±m (m = the true MDT80) that claim "no
trend larger than m". This is the TOST error rate, nominally ≤ 5%; the larger of the two directions is shown.

- **The MDT is right on average.** The median per-record MDT80 is within 13% of the true value in every scenario,
  including the misspecified ones. Mean predicted power matches true power within 0.05 at 80% (0.75–0.80) and
  within 0.09 at 50% (0.51–0.59). It over-predicts somewhat at low power (0.19–0.32 where the truth is 0.20).
- **A single record's MDT is uncertain:** the 10–90% range is roughly ×0.55 to ×1.7 of the truth. It inherits the
  uncertainty of β. Report it rounded, as an order of magnitude ("about ±35% per decade"), not to two digits.
- Drawing the replicates' noise from the β posterior instead of the REML point did not help (mean predicted power
  0.71–0.81 at true 0.8), so `power` and `mdt` use the test's own replicates.
- **Equivalence claims are close to calibrated:** 3.0–6.7% false claims at the margin on model-consistent noise.
  They reach 8.7% under the misspecified two-pool OU noise. For a strict claim, use `equivalence(m, alpha=0.025)`.
- **What the numbers mean:** at β ≈ 1, a 25-year monthly record detects a linear change of about 3 SD of y from
  start to end with 80% power, and a 1-SD change only 16% of the time. A 10-year record needs a similar change in
  SD units, but its SD covers far less of the slow wander, so that is a much steeper trend per year.

**The 77 USGS series** (`studies/fgta_wq/usgs/mdt_usgs.py`, B = 499; % per decade for log10 species, mg/L per
decade for DO). Detected trends match the main table (p-values correlate at r = 0.995; three series move across
0.05).

| | flow-adjusted | sponge-normalised |
| :--- | :---: | :---: |
| MDT80, median over the log10 series (10–90%) | +48% per decade (22–117) | **+34% per decade (18–88)** |
| MDT50, median | +31% | +23% |
| trend detected (p < 0.05) | 11 | 15 |
| no trend larger than ±25% per decade shown (DO ±0.25 mg/L) | 21 | **31** |
| no trend larger than ±10% per decade shown (DO ±0.1 mg/L) | 0 | 4 |
| inconclusive at ±25% per decade | 45 | 31 |
| median power against ±25% per decade | 0.38 | 0.60 |

MDT80 by species (sponge-normalised; median, and range over sites):

| species | MDT80 | range | shown < ±25%/decade | shown < ±10%/decade |
| :--- | :---: | :---: | :---: | :---: |
| TP | 22% | 13–29% | 7/10 | 1 (Mattaponi) |
| DOC | 19% | 6–237% | 7/10 | 2 (Rappahannock, Pamunkey) |
| NH4 | 33% | 21–47% | 4/9 | 0 |
| SSC | 33% | 18–79% | 3/10 | 1 (Susquehanna) |
| NO3 | 37% | 19–243% | 3/10 | 0 |
| TURB | 49% | 39–329% | 1/8 | 0 |
| SRP | 59% | 30–101% | 2/10 | 0 |
| DO | 0.43 mg/L | 0.20–1.9 mg/L | 4/10 | 0 |

- **Most "no trend" results are weak statements.** A typical 30-year record of these rivers can reliably detect
  only a change of about ±35% per decade (sponge-normalised), or ±50% flow-adjusted. Only 4 of 77 series can rule
  out a change of ±10% per decade.
- **The sponge buys detectability.** The median MDT80 falls from 48% to 34% per decade, and more for the
  constituents whose SEs it cuts (§4): TP 35% → 22%, DOC 43% → 19%, SSC 64% → 33%, turbidity 90% → 49%. Ten more
  series can rule out ±25% per decade.
- The MDT grows with β (r = 0.48 across series) and is largest where records are short or sparse (Kansas NO3 and
  SRP, about 265 samples; Patuxent turbidity, 191) or very persistent (Potomac DOC, β ≈ 1.7).
- **At α = 0.10**, a level often used for water-quality trend reporting, every function takes `alpha=0.10`
  (`mdt(0.8, alpha=0.10)`, `equivalence(m, alpha=0.10)` from the 80% interval, `statement(..., alpha=0.10)`). The
  test holds that level on real rivers: the A1 placebo tests reject 9.6% of the time at 0.10 (95% CI 7.8–11.7%,
  clustered by series), against 14.1% for CAR(1), 18.1% for the WRTDS-style block bootstrap and 23.8% for OLS.
  On the 77 series (sponge-normalised; `_a10` columns in `mdt_usgs_rows.csv`):

  | | α = 0.05 | α = 0.10 |
  | :--- | :---: | :---: |
  | MDT80, median (10–90%) | +34% per decade (18–88) | +28% per decade (16–71) |
  | trend detected | 15 | 23 |
  | no trend larger than ±25% per decade shown | 31 | 37 |
  | no trend larger than ±10% per decade shown | 4 | 8 |
  | inconclusive at ±25% per decade | 31 | 17 |

  The price is a doubled false-positive rate: about 8 of the 77 series would show a "trend" at 0.10 even if no
  river changed. Choose the level before looking, and report it.
- **What to report per series:** the slope and 95% CI, p_boot, the MDT80, and the three-way category at a stated
  margin. Pooling sites (§5a) or pre-specifying the change (§5) is the way to get below these MDTs.
- Output: `mdt_usgs_output.txt`. Per-series rows in `mdt_usgs_rows.csv`: for each design, slope, CI, p, MDT80
  (up and down), MDT50, largest consistent change, β, and category and power at each margin.

## 4e. Values below the reporting limit (roadmap C2)

Grab-sample records often report "< limit" instead of a value. The limit itself often changes as laboratory
methods change: Potomac NH4 has limits of 0.01, 0.04, 0.02, 0.01 and 0.02 mg/L in different years, and is 88%
censored in 2002. Two simple fixes are common:
- **substituting half the limit** invents a trend whenever the limit changes;
- **an independent-errors Tobit conditional mean** (the old `fgta_wq` default) ignores the serial correlation, and
  the test then treats the imputed values as measured.

```python
# y: log10 values, with the limit in place of each non-detect; cens: True where "< limit"; dl: the limit at every
# sample date (for uncensored samples: the limit in force that day)
X = np.column_stack([X0, tr])                                     # full mean design, trend included
y_imp, fit = fw.impute_censored(t, y, cens, dl, X)                # kriging imputation; fit.beta is the censored-data β
r = fw.censored_signal_test(t, y, cens, dl, X0, tr, B=499)        # trend test aware of the censoring
print(r.summary())
```

How it works:
- **The exact censored likelihood is out of reach.** It needs multivariate normal probabilities of dimension
  equal to the number of non-detects, often hundreds.
- **Kriging imputation (approximate EM).** Each non-detect is replaced by its expected value given that it lies
  below its limit and given every other sample, under the fitted 1/f + nugget model with the full mean design. That
  value is the leave-one-out universal-kriging mean and variance, truncated at the limit. Imputations and the REML
  fit are iterated five times. A non-detect in a low period is imputed low; one between two high values is imputed
  near its limit.
- **Censoring-aware bootstrap.** Every null and interval replicate is simulated around the fitted mean, censored
  at the same limits as the data, and re-imputed before it is refitted. The p-value and interval therefore carry
  whatever the censoring does, including a changing limit. The imputation is batched across replicates: about
  2 s per series at N ≈ 255 with B = 199 plus intervals, and seconds to a minute at N ≈ 1,000.
- **Reporting limits for uncensored samples.** USGS records give a limit only for non-detects.
  `studies/fgta_wq/usgs/censored_usgs.py` uses the limit of the nearest non-detect in time, lowered to the value
  where a reported value lies below it.

**Simulation** (`validation/c2_censoring.py`; 300 records per row, B = 199, 25 yr of monthly grabs; limits from
quantiles of the trend-free record). "falling 45→15%": the limit sits at the 45% quantile in the first half of the
record and the 15% quantile in the second (a laboratory improving its method), about 30% censored overall.
Rejection rate at 5% (false positives where there is no trend, power for the 1-SD trend rows):

| scenario | uncensored | half the limit | Tobit (old) | kriging | Tobit + censoring-aware bootstrap | **kriging + censoring-aware bootstrap** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| β 1.0, constant limit, 30% | 3.7% | 3.3% | 5.3% | 4.0% | 2.7% | 4.0% |
| β 1.0, falling limit | 3.7% | 4.0% | 5.0% | 4.0% | 2.7% | 4.0% |
| β 0.5, falling limit | 7.0% | **18.0%** | **10.7%** | 9.7% | 8.0% | 7.7% |
| β 1.5, falling limit | 7.0% | 7.7% | **10.7%** | 6.7% | 7.7% | 6.0% |
| storage catchment, falling limit | 3.7% | 5.0% | 7.0% | 4.0% | 2.7% | 3.7% |
| β 1.0, falling 65→35% (50% censored) | 3.7% | 6.7% | **9.3%** | 2.7% | 2.0% | 2.7% |
| β 1.0, constant limit, 1-SD trend | 11.3% | 13.3% | 17.7% | 12.7% | 11.7% | 13.0% |
| β 1.0, falling limit, 1-SD trend | 11.3% | 8.3% | 19.7% | 11.7% | 14.3% | 11.7% |

- **C2's exit criterion is met by kriging + the censoring-aware bootstrap.** At 30% censoring its false-positive
  rate is within one point of the uncensored data in every scenario (3.7–7.7% against 3.7–7.0%), and its power
  matches (11.7–13.0% against 11.3%). 95% CI coverage is 0.90–0.95. The slope bias is at most 0.06 SD of y over
  the record (uncensored: up to 0.03).
- **The old Tobit pipeline over-rejects at 30% censoring:** 10.7% at β 0.5 and 1.5, and 7.0% in the storage
  catchment, against 3.7–7.0% uncensored, with coverage 0.89–0.93. Its slope is unbiased, but deterministic imputed
  values look less noisy than real ones, so the test is too confident. The censoring-aware bootstrap alone mostly
  repairs it (2.7–8.0%).
- **Half-limit substitution is biased** by −0.20 to −0.46 SD of y whenever the limit falls, or when the series
  trends past a fixed limit (so the censored share changes). It gives 18% false positives at β 0.5. Do not use it.
- **At 50% censoring** (beyond the 40% cap of the original USGS study) kriging stays calibrated (2.7%); Tobit
  reaches 9.3%. The slope bias grows to −0.08 SD, and power is lower; the intervals widen honestly.
- **β on censored data:** uncensored 1.08 (true 1.0) → kriging 1.11–1.16, Tobit 1.01–1.05, half 1.03–1.05. At
  true β 0.5: 0.30 → 0.32 kriging, 0.29 Tobit. At 1.5: 1.47 → 1.51 kriging, 1.44 Tobit. Censoring hides
  short-term variation, so kriging reads β slightly high (+0.03 to +0.08); Tobit and half read it low.
- With kriging imputation, the plain bootstrap is already close: null t statistics correlate at 0.99 with the
  censoring-aware ones, and the two disagree on rejection in about 1% of records. The difference matters for
  persistent-noise records with changing limits (β 0.5: 9.7% → 7.7%). Use the censoring-aware test whenever
  censoring exceeds about 15% or the limit changes.

**Real data: the 10 USGS series with ≥ 5% non-detects** (`studies/fgta_wq/usgs/censored_usgs.py`, B = 499).
This includes Kansas NH4 (58% censored), which the original study excluded.

| series | censored | limit changes | old: trend %/decade, p | kriging + censoring-aware bootstrap: trend %/decade [95% CI], p |
| :--- | :---: | :--- | :---: | :---: |
| Potomac SRP, flow-adjusted | 23% | 2001, 2004, 2006, 2008, 2011 | −44, p = 0.028 | −44 [−67, +11], p = 0.048 |
| Potomac SRP, sponge-normalised | | | −46, p = 0.002 | −46 [−61, −18], p = 0.002 |
| Potomac NH4, flow-adjusted | 35% | 1999, 2001, 2007, 2011, 2021 | −24 [−43, −2], p = 0.064 | −21 [−44, +11], p = 0.18 |
| Potomac NH4, sponge-normalised | | | −27, p = 0.004 | −25 [−39, −9], p = 0.018 |
| Kansas NH4, flow-adjusted | 58% | 2001–03, 2012, 2021 | −15, p = 0.15 (β 0.34) | −6 [−73, +265], p = 0.86 (β 0.79) |
| Kansas NH4, sponge-normalised | | | −16 [−28, −0.4], p = 0.054 | −12 [−32, +13], p = 0.25 |

- **For 7 of the 10 series nothing material changes** (7–26% censoring): slopes move by ≤ 1.2 points per decade,
  and no p-value crosses 0.05 (the largest change is 0.10, at p ≈ 0.9).
- **The Potomac SRP and NH4 decreases survive in the sponge-normalised model.** The flow-adjusted NH4 decrease
  does not: under the old pipeline its 95% CI (−43 to −2) excluded zero while its p was 0.064. The censoring-aware
  interval (−44 to +11) is consistent with its p. These are the two series whose limits changed most often, so the
  wider intervals are the honest answer.
- **Kansas NH4 shows what heavy censoring does.** The old Tobit pulled β to 0.34 (flow) and 0.18 (sponge),
  against 0.79 and 0.42 with kriging, and nearly declared a decrease. The censoring-aware test says the record
  cannot tell (flow-adjusted CI −73% to +265%).
- β is 0.01–0.08 higher with kriging in every series except Kansas NH4, as in the simulation.
- **The 77-series table** (`usgs_fgta_wq_results.csv`) was produced with the old Tobit imputation and is kept as
  recorded. Its conclusions change only for Potomac NH4 (flow-adjusted) and Kansas NH4. New analyses should use
  `censored_signal_test`.
- Output: `censored_usgs_output.txt` and `censored_usgs_rows.csv` (for each series and model: slope, CI, p and β
  under the old, kriging and censoring-aware methods, and the years the limit changed).

## 4f. Catchment memory: flow-memory half-lives, zero-input washout and flow-independent sources

Three questions that a grab-sample record with daily flow can answer, and one it cannot.

| Question | Function | What you get |
| :--- | :--- | :--- |
| How long does a wet or dry spell keep acting on concentration? | `flow_memory(t, y, q_day, q)` | Half-life of the flow-storage effect (an exponential store of log Q added to season + same-day flow + trend), with a 95% range and a bootstrap detection p-value; a second, slower store when the data support one |
| If all inputs stopped today, how long would concentration keep falling? | `ttd_profile(t, y, X0)`, `pool_ttd([...])`, `washout_envelope(profile)` | Kirchner's gamma travel-time scale τ0 (profile over τ0, best shape α at each), and the washout curve with an envelope: time to half and to 10%, with open ends marked as "at least" |
| How much of the concentration comes from sources that do not rise with flow? | `load_apportionment(t, c, q)` | Bowes et al. (2008) load apportionment with seasonal and trend nuisance terms: flow-independent share of time-averaged concentration and of load, with bootstrap intervals under 1/f residual noise |
| What share of today's water is new, medium or old? | none | Not identifiable without a tracer with a known input (chloride or stable isotopes in rainfall). Flow responds through pressure waves within days while the water itself is old (Kirchner 2003), so C and Q alone carry no age information |

```python
import fgta_wq as fw
fm = fw.flow_memory(t, y, q_day, q)                 # B = 199 null replicates; slow=True also tests a slower store
print(fm.statement("SRP"))                          # half-life, its range, p, and the effect of wetter antecedents
fm.remaining(90)                                    # share of a spell's effect left after 90 days

X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"]])
p = fw.ttd_profile(t, y, X0)                        # one catchment; store p.to_dict() and re-pool any set later
P = fw.pool_ttd([p_site1, p_site2, ...])            # any catchments you have reason to group, new ones included
env = fw.washout_envelope(P)                        # or point_share=la.conc_share_tuple for a two-speed washout
print(env.statement("SRP"))

la = fw.load_apportionment(t, 10 ** y, q_on_sample_days, q_daily=q_record)
print(la.statement("SRP"))
```

Nothing is fixed to the USGS sites: every function takes a single record, profiles are saved per catchment with
`TTDProfile.to_dict()` and re-pooled with `pool_ttd`, and the grids (store memories, α, τ0) are arguments.

### What each one means

- **Flow memory** is about weather, not about inputs. A half-life of 40 days means that 40 days after a wet spell
  ends, half of its effect on concentration is still there. A half-life at the 2-day grid edge means the series
  responds to the last day or two of flow only.
- **Washout** is a thought experiment: if every input stopped today, concentration would decline along the gamma
  survival curve. Early on it falls fast and then ever more slowly; for α ≈ 0.5 the decline grows as √t, so each
  fourfold stretch of time only doubles it. The scale τ0 sets the timing, and it is the hard part: a single record
  of 25–30 years almost never bounds it from above, so single-site answers are "at least" values.
- **Pooling** assumes the catchments share one τ0 (each keeps its own α). It narrows the range a lot, but the
  heterogeneity test can only reject: in simulation it rejected 0–5% of pools that mixed 1-yr and 16-yr
  catchments. Pool catchments that you have physical reasons to group (geology, size, land use); read a small p as
  "do not pool"; use each site's own profile for site-level statements.
- **Flow-independent is not the same as point source.** Effluent and septic loads do not rise with flow and are
  diluted by it, but neither does nitrate delivered steadily by groundwater baseflow. Coastal-plain farm catchments
  read 100% "flow-independent" for NO3 for that reason. Removing the share at once in the washout (the "two-speed"
  curve) is only right where it is known to be effluent.

### Validation (`validation/d1_memory.py`; 25 yr of ~255 monthly grabs after 10 yr of flow burn-in)

**Flow memory** (200 records per row, B = 99):

| Truth | Store detected | 95% range covers τ | Median τ̂ / τ | Second store detected |
| :--- | ---: | ---: | ---: | ---: |
| no store | 4% | – | – | 1% |
| 7-day store | 98% | 0.93 | 1.00 | 7% |
| 60-day store | 94% | 0.92 | 1.00 | 2% |
| 365-day store only | 80% | 0.94 | 1.00 | 2% |
| 7-day + 365-day stores | 99% | 0.77 | 1.4 | 60% (slow range covers 0.91) |

With two memories, a single store reads between them; the fast memory is read from the joint two-store profile
only once the second store is detected (in the 40% of records where it is not, the fast half-life reads high).

**Travel-time scale τ0** (gamma noise, α ~ U(0.4, 0.6), 200 records per row; pooled = groups of 10):

| True τ0 | Site range covers | Site upper end open | Site lower limit valid | α̂ (true 0.5) | Pooled covers | Pooled range (median) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 yr | 0.96 | 85% | 100% | 0.55 | 1.00 | 0.5–2 yr |
| 4 yr | 0.98 | 97% | 100% | 0.55 | 0.90 | 2–24 yr |
| 16 yr | 0.94 | 94% | 100% | 0.55 | 0.95 | 2–64+ yr |
| none (1/f) | 0.96 | 96% | 100% | 0.55 | 0.95 | 4–64+ yr |

The Beta(1.2, 3) nugget-fraction prior (the A3 fix) matters here too: without it α̂ was 0.62–0.80. Pools that mix
1-yr and 16-yr catchments keep their lower limit below the faster τ0 in only 62% of pools.

**Flow-independent share** (200 records per row, B = 99, 1/f^0.5 or 1/f^1.0 residuals, season and trend):
bias ≤ 0.011; 95% percentile intervals cover 0.92–0.96 (basic intervals 0.76–0.79, bias-corrected 0.80–0.94, so
percentile is the default); width about ±0.15 at shares of 15–40%; a lower limit above 5% when the true share is 0
in 0% of records, and in 92–100% when it is 15% or 40%.

### The USGS rivers (`usgs/memory_usgs.py`, 77 series)

- **Flow memory** is detected in 66/77 series, a second slower store in 34. Median half-lives: SSC 1 day, DO and
  NO3 2, SRP 3, TP 4, turbidity 5, DOC 9, NH4 15 days. The long ones: Kansas DOC 187 days, Patuxent DOC 125 days
  plus a slower memory of 3.5 years or more, Patuxent SRP 42 days, Pamunkey SRP and James NH4 31 days. (An earlier
  exploratory profile with a 3-day grid floor and no trend term read longer, e.g. DOC about a month.)
- **Flow-independent share** (nutrients): lower limit above 5% in 16/39 series. Large shares: Susquehanna NH4 97%,
  Patuxent NH4 94%, Appomattox SRP 77% and TP 47%, Susquehanna TP 61%, Pamunkey SRP 52%. NO3 at Choptank,
  Mattaponi, Pamunkey and Patuxent reads 100%: groundwater-fed nitrate, not effluent.
- **τ0 per site**: the upper end is open in 61/77 (63/77 with a trend term); the lower limit is ≥ 2 yr in 16
  (3 with a trend term). Site tables of "at least" washout times are in `memory_usgs_output.txt`.
- **Pooled by species** (heterogeneity p, τ0 range, time to half / to 10% after a total shut-off):
  - **DOC** (p 0.50): τ0 1–2 yr (1–4 with a trend term); half after about 7 months (3–12), 10% after about
    3 years (1.5–5.6). The one species bounded on both sides with or without a trend term.
  - **SRP** (p 0.39): τ0 ≥ 32 yr, so half after at least 7 years and 10% after at least 43 years; but with a trend
    term only ≥ 2 yr (half after at least 5 months). Whether SRP's slow drift is memory or a trend decides between
    "years" and "decades", and the record cannot.
  - **TP** (p 0.21): ≥ 4 yr (≥ 1 yr with a trend term). **SSC, turbidity**: open above without a trend term; SSC
    0.5–2 yr with one.
  - **NO3, NH4, DO**: p ≤ 0.02, do not pool. Single sites differ: Appomattox and James NO3 have bounded τ0 of
    about 0.1 yr (half within about two weeks), while Patuxent NO3 needs ≥ 1.8 years to halve.

### Worked example: Patuxent SRP (`usgs/memory_example.py`, figure `figures/memory_example_Patuxent_SRP.png`)

1. A wet or dry spell keeps acting on SRP with a half-life of about 42 days (16–172); wetter antecedent conditions
   lower SRP by 12% per SD (dilution).
2. About 33% of time-averaged SRP (25–83%) comes from sources that do not rise with flow; the Patuxent receives
   large wastewater discharges, so effluent is the likely reading here.
3. Pooled over the 10 catchments, if all inputs stopped SRP would take at least 7 years to halve. If the
   flow-independent third is effluent and stops at once, at least 1.6 years. If the slow drift is a trend rather
   than memory, at least 5 months. The record cannot rule out much longer in any case.

## 4g. One standard report per site, and the final results table

`site_report` runs everything above on one record, with the defaults this guide recommends, and returns one
object with three views: a plain-words summary, a nine-panel figure and a flat table row.

```python
import fgta_wq as fw
rep = fw.site_report(t, y, q_day, q, censored=cens, storm=storm, name="Patuxent", what="SRP", units="mg/L as P",
                     sources=True, load_factor=2.446576, flux_units="kg/day")     # B = 499 by default
print(rep.summary())              # trends with MDT and category, flow-normalised change, steps, catchment memory
rep.figure("Patuxent_SRP.png")    # nine panels: each titled with its question and the answer from the record
row = rep.row()                   # ~90 columns, for a table of many sites
```

What it runs, in order (each part is optional, and a part that fails is recorded in `rep.errors`, not raised):

| Part | What is reported | Guide |
| :--- | :--- | :---: |
| β | flow-adjusted β with its 95% CI; β on routine grabs only when storm grabs are flagged | §3.1 |
| Trends | three models (as measured; flow-adjusted with the rich flow terms; flow + 90 d and 3 yr storage), each with p, 95% CI, P(direction), MDT at 80% power and a category: increase / decrease / no change larger than the margin (TOST) / inconclusive. Censoring-aware whenever any value is "< limit" | §3.2, 4a.2, 4d, 4e |
| Flow-normalised change | concentration and flux by water year with 90% bands; first-to-last change and P(decrease) (log species with daily flow) | §4c |
| Sudden shift | unknown-date step scan, alone and beyond a linear trend | §5b |
| Catchment memory | flow-memory half-life (and a slower store); flow-independent share (`sources=True`); zero-input washout from this site alone (`washout=False` for quantities that are not delivered as inputs, e.g. DO) | §4f |

The default margin is ±25% per decade (log species) or `margin_per_decade` in natural units. When the p-value
and the bootstrap interval fall on opposite sides of the line (7 of 234 trend results below), the summary says so
and calls the result marginal.

**The figure.** Readers asked for a figure they could read without the guide, so every panel is titled with a
question and the answer from this record is written under the title:

| Panel | Question | What is drawn |
| :---: | :--- | :--- |
| A | What was measured? | samples (non-detects as triangles at the limit) and the flow-normalised annual mean with its 90% band |
| B | Is there a trend once season and flow are removed? | the adjusted samples, their annual medians and the fitted trend with its 95% CI fan |
| C | Do the adjustments agree, and what could be detected? | the three trend estimates and CIs over grey bars for the minimum detectable trend, with the 'no change' margin |
| D | Is the load changing, at average flows? | flow-normalised flux by water year |
| E | Was there a sudden shift at some date? | the adjusted samples with the best step drawn as before/after levels (dashed grey when it is no larger than noise produces) |
| F | Key numbers, in words | record, β and what it means for ordinary tests, the detectable change, the margin, the wet-spell effect |
| G | How long does a wet or dry spell keep acting? | the memory curve with its half-life marked |
| H | If all inputs stopped today, how fast would it fall? | the washout band on a log time axis (1 day to 30 yr), with the two-speed fastest case |
| I | How much comes from sources that don't rise with flow? | concentration and load shares with 95% ranges |

Reports pickle (about 0.1 MB each), so figures can be redrawn without re-running the analysis
(`python final_usgs.py redraw`).

### The final results table (`usgs/final_usgs.py`; `final_usgs_table.md`, `final_usgs_rows.csv`, `final_usgs_reports.md`)

All 78 USGS series (the 77 of the first table plus Kansas NH4, 58% censored, which the censoring-aware tests now
admit), B = 499, 4 workers: 3 h of CPU, about 50 minutes wall time, no failed parts. `final_usgs_table.md` has one
line per series; `final_usgs_reports.md` has the 78 plain-words summaries; example figures:
`figures/site_report_Patuxent_SRP.png` and `figures/site_report_Pamunkey_SRP.png`.

| Model | Decrease | Increase | No change > ±25%/decade | Inconclusive | Median MDT80 (log species) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| as measured | 7 | 3 | 22 | 46 | ±51% per decade |
| flow-adjusted (rich flow terms) | 6 | 4 | 18 | 50 | ±58% |
| flow + storage adjusted | 10 | 4 | 30 | 34 | ±36% |

What the table says:

1. **The flow + storage model is the most informative.** It detects the most changes (14) and rules out the most
   (30), because the storage terms soak up slow flow-driven wander that otherwise looks like trend. The rich
   flow-adjusted model has the widest MDT, 1.1–1.2× the plain flow terms (median; 2× in a few series,
   `usgs/flow_terms_power.py`). The cause is not the C–Q drift term (alone it costs nothing, ratio 0.96) and not
   overlap with the trend column (variance inflation 1.03). The curvature and seasonal C–Q terms remove
   storm-scale variance, so what is left looks more persistent (β +0.05 to +0.07 median, up to +0.2) and the
   calibrated test widens accordingly. Estimates barely move and both designs are placebo-calibrated, so a change
   found with the rich terms stands; an inconclusive flow-adjusted result can be a power loss, not an absence of
   change. The storage terms recover the loss (flow + storage MDT ratio 1.00).
2. **Detected changes are mostly nutrient decreases in the western-shore rivers:** SRP falls at Patuxent,
   Potomac, Pamunkey and James; NH4 at Patuxent and Potomac; TP at Potomac and James; NO3 at Patuxent.
   Increases: Choptank TP and DOC, Mattaponi NO3, Appomattox SSC. Kansas turbidity falls.
3. **Significance is stable against the first table:** in the flow + storage model the same 14 series are
   significant (0 changes). In the other two models 3 and 4 series cross the 5% line, all from p 0.03–0.06 to
   0.06–0.16 or the reverse (censoring-aware tests and the rich flow terms), so none was a strong result.
4. **The flow-normalised change agrees in direction:** 17 clear concentration decreases and 5 increases
   (P ≥ 0.95), 10 and 6 for flux. It is first-to-last and includes C–Q drift, so it can be clear where the
   linear trend is not (e.g. Pamunkey NO3 and DOC).
5. **Sudden shifts are rare beyond chance:** 4 series step at p < 0.05 (Pamunkey SRP Dec 2005–Jan 2006, James
   SRP Nov 2002, Patuxent DOC Oct 2019, Choptank DOC Jul 2022) and 6 step beyond a linear trend, against about
   4 expected by chance. Three of the beyond-trend steps fall in 2002 (James DO and SRP, Susquehanna NO3,
   Rappahannock DO): check those dates against method and reporting-limit changes before reading them as
   catchment change.
6. **Catchment memory:** flow memory is detected in 67 of 78 series (median half-life: SSC 1 d, DO 2, NO3 3,
   SRP 3, TP 4, TURB 5, DOC 9, NH4 15 d) and a slower store in 33. The flow-independent share has a lower limit
   above 5% in 16 of 40 nutrient series. The single-site zero-input half-time (68 series; not DO) has only a
   lower limit in 57 (13 of them with an open fast end too), only an upper limit in 8, and is bounded on both
   sides in 3 (Mattaponi DOC 3 mo–1.4 yr, Patuxent SSC 4 mo–1.4
   yr, Potomac NO3 1–4 mo): pool catchments (§4f) for ranges.
7. **Agreement between the three models:** all three give the same category in 45 of 78 series; most
   disagreements are inconclusive vs no-change or detected vs inconclusive, never opposite directions.

## 5. Testing a pre-specified change (roadmap B1)

Under 1/f noise a generic trend competes with the river's own slow wander. A change whose **shape and date are
stated in advance** is far easier to detect: a 1-SD step at a known date is detected about 3.5–4× more often than a
1-SD linear trend (`step_vs_trend_power.py`). `fgta_wq.changes` builds the test columns. `change_tests` runs a
planned set of them on one series with the calibrated bootstrap, reusing one engine.

```python
X0 = np.column_stack([one, H, feats["flow"], feats["sponge"], tr])     # sponge-normalised, trend included
logq = feats["flow"][:, 0]
t0 = np.datetime64("2010-07-01")                                      # date fixed BEFORE looking at the data
cq_x, cq_nuis = fw.cq_step(t, logq, t0)
tab = fw.change_tests(t, y, X0, {
    "step at upgrade":            fw.step_column(t, t0),              # level change at t0
    "ramp after upgrade":         fw.ramp_column(t, t0),              # change per year after t0
    "fertiliser sales (2-yr lag)": fw.driver_column(sales_day, sales, t, lag_days=730),
    "C-Q drift":                  fw.cq_drift(t, logq),               # gradual change of the C-Q slope
    "C-Q change at upgrade":      (cq_x, np.column_stack([cq_nuis, fw.cq_drift(t, logq)])),  # beyond drift
}, B=999)
print(tab.table())
```

Rules:
1. **Fix dates and drivers before looking at the data,** and report every planned test. A date chosen from the
   same record invalidates the p-value; use the unknown-date scan (`step_scan`, §5b) for that question.
2. **C–Q changes:** `cq_step` returns the level step at t0 as a nuisance column, which must go in X0. Without
   it, a level shift masquerades as a slope change. To attribute a C–Q change *to the date*, also put `cq_drift`
   in X0. Otherwise a gradual drift is flagged as a dated change (table below).
3. No multiplicity correction is applied across a planned set. Apply Holm yourself if you want family-wise control.

**Calibration and power of the C–Q tests** (`b1_change_tests.py`, 300 records per row, B = 199). The DGP is the
storage-moderate catchment of §3.2, with the C–Q slope constant, drifting from 0.45 to 0.15, or stepping from 0.45
to 0.15 at mid-record. Rejection rate at 5%:

| truth | `cq_drift` | `cq_step` | `cq_step` with `cq_drift` in X0 |
| :--- | :---: | :---: | :---: |
| no C–Q change | 3.7% | 3.3% | 5.0% |
| gradual drift, no event | 18.3% (power) | **18.0% (misattributed to the date)** | **4.3%** |
| step at the known date | 37.7% | 46.3% (power) | 15.7% (power) |

- Every test is calibrated under the null.
- `cq_step` alone answers "did the C–Q slope differ after t₀?" It is the most powerful test for a real dated
  change, but it also fires under a gradual drift.
- The drift-protected version answers "did something happen *at* t₀?" It stays at nominal under a pure drift, at
  about a third of the power.
- Report both. Attribute a change to the date only when the protected test supports it.
- For known-date **level** steps, see `step_vs_trend_power.py`: false-positive rate 6.0%, power 62–63% for a 1-SD
  step, against 17% for a 1-SD linear trend.
- For **driver** columns, the real-data placebo study (§3.4) is itself a test of an arbitrary persistent driver
  with true effect zero: 5.3% false positives.

**First real-data application: has the C–Q relationship changed since 1995?** (`studies/fgta_wq/usgs/cq_change_usgs.py`)

This hypothesis is pre-specified and needs no date: `cq_drift` is tested on top of the sponge-normalised model
*with* trend in X0, so a plain level trend cannot produce it. Slopes are in log10 C per SD of log Q.

- **31/77 series reject at p < 0.05** (expected by chance: 3.9; binomial P = 1.5 × 10⁻²⁰). 24/77 reject at
  p < 0.01. The same machinery gave 5.3% on placebo drivers on these same series (§3.4), so this is not
  miscalibration.
- Significant series by species: SRP 8/10, TP 6/10, DOC 5/10, NO3 5/10, DO 3/10, TURB 2/8, SSC 1/10, NH4 1/9.
- **The direction is coherent.** Among the significant series:
  - TP: 6 C–Q slopes steepen and 0 flatten (Potomac +0.36 → +0.56; James +0.32 → +0.67).
  - SRP: 7 steepen and 1 flattens. Several turn from dilution to mobilisation (James −0.15 → +0.30;
    Pamunkey −0.25 → +0.04; Mattaponi −0.05 → +0.06).
  - DOC: 5 steepen and 0 flatten. NO3: 5 and 0.
  - DO: all 3 become more negative.
- **Robustness** (`--robust`): the model adds a cubic in log Q, a seasonally varying C–Q slope
  (log Q × annual harmonics) and a storm-sample flag. It gives 38/77 significant (23 at p < 0.01).
  - 28 series are significant under both models; 3 lose significance (Choptank DOC, Rappahannock TP,
    Mattaponi TURB).
  - Signs agree in all 28, and the change estimates correlate at r = 0.96.
  - The drift is therefore not an artefact of C–Q curvature, a seasonal C–Q shape or storm sampling.
- **Interpretation (hypothesis, not proof):**
  - For P, a steepening C–Q slope is what declining point-source loads would produce. Point-source P is diluted
    at high flow and pulls the slope down; removing it leaves the flow-mobilised diffuse or legacy P, whose
    slope is positive. Wastewater P limits were tightened across the Chesapeake basin over this period. The
    test does not separate this from growing storm-driven diffuse export.
  - The DOC and DO patterns are consistent with warming and changing storm-event export, but this analysis cannot
    separate those causes.
  - Attribution to a *specific* upgrade needs the dated, drift-protected test (rule 2) with dates taken from
    permit records, not from these data. That is the natural follow-up.
- Outputs: `cq_change_usgs_output.txt` and `cq_change_usgs_robust_output.txt`. Per-series rows:
  `cq_change_rows.csv` and `cq_change_rows_robust.csv`.

## 5a. Regional pooling across sites (roadmap B2)

A single 25-year record finds a 1-SD trend only about 17% of the time at β ≈ 1. Pooling sites raises power,
but only if it is done honestly. Rivers in one region share weather: a wet decade moves every site at once, so
their trend *errors* are correlated. A textbook meta-analysis treats the sites as independent and counts one
regional wet decade as K separate pieces of evidence.

`fgta_wq.regional_test` pools any common signal: a trend, a step, a driver, or a C–Q drift.

```python
sites = {name: (t_days, y, X0, x1) for name, ... in region}   # t on one calendar (days since 1970)
r = fw.regional_test(sites, B=499)
print(r.table())     # per-site rows (estimate, p, shrunken estimate, pooled beta) + three pooled estimates
```

How it works:
- Each site keeps its own fitted 1/f^β + nugget model.
- The fractal parts are joined with one cross-site coherence ρ. It is estimated from the correlation of the
  sites' annual-mean residuals, then bias-corrected by simulation, because detrending and the nugget both pull the
  raw correlation towards zero.
- B joint draws of all sites' noise are simulated on one daily calendar and refitted site by site, exactly as in
  `signal_test`. Four details keep the pooled null honest; each was found necessary in the simulation study below:
  1. **Pool studentised estimates** (each draw's estimate divided by its own SE). Pooling raw estimates against
     their raw bootstrap spread over-rejected (14% at nominal 5%, with independent sites), because that spread
     depends on the uncertain fitted β.
  2. **Simulate each site at its pooled β.** Single-site β estimates scatter more than the true βs, which
     understates how correlated the sites' trend errors are.
  3. **Give each draw its own coherence,** spread like the estimator's simulated error.
  4. **Draw the between-site SD τ from its likelihood** for the random-effects null, not the (often zero) point
     estimate.

Three pooled estimates are reported:

| estimate | question it answers | use |
| :--- | :--- | :--- |
| `random` | Is the regional **mean** change non-zero, allowing sites to differ (τ = between-site SD)? | **Headline** |
| `common` | Is there a change at **any** site, with power aimed at a shared direction? GLS weights (`weight_common`) can be uneven or negative when sites differ | Test of "no change anywhere"; read the estimate only when τ ≈ 0 |
| `naive` | Textbook independent inverse-variance meta-analysis | Comparison only: not calibrated |

The per-site `shrunken` estimates are the random-effects (BLUP) estimates: each site borrows strength from the
region. `beta_pooled` is each site's β under an empirical-Bayes normal prior across sites. `beta_mu` is the regional
mean β, with an interval widened for correlated errors.

**Calibration and power** (`studies/fgta_wq/validation/b2_regional_pooling.py`; 8 sites, 25 yr each, sampled on
different days; 200 regions per row, B = 199). Rejection rate at 5%:

| sites' noise | true change | common | random | naive | one site | common CI coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| independent | none | 4.0% | 2.5% | 4.0% | 3.8% | 95% |
| coherence 0.5 (βᵢ 0.7–1.3) | none | 8.5% | 7.0% | **28.5%** | 5.1% | 90% |
| coherence 0.8 | none | 4.5% | 2.5% | **29.5%** | 4.6% | 95% |
| *misspecified*: regional 1/f^1.4 + local 1/f^0.8 | none | 8.0% | 8.5% | **42.5%** | 7.3% | 91% |
| storage catchments, regional Q (coherence 0.8) | none | 7.0% | 9.5% | **33.5%** | 4.9% | 91% |
| coherence 0.5 | site trends ~ N(0, 0.5 SD), mean 0 | 14.0%¹ | 9.5% | 33.0% | 8.3% | — |
| independent | 1 SD, all sites | **59.5%** | 54.5% | 64.5% | 14.1% | 93% |
| coherence 0.5 | 0.5 SD, all sites | 10.5% | 11.0% | 41.0% | 6.6% | 93% |
| coherence 0.5 | 1 SD, all sites | **32.0%** | 31.0% | 72.0% | 16.0% | 94% |
| storage catchments | 1 SD, all sites | 23.5% | 26.0% | 65.0% | 15.3% | 93% |

¹ Real site trends exist here, so the common test ("no change at any site") is right to reject. The random-effects
test is the one whose null holds (regional mean zero).

- **The textbook meta-analysis reports false regional trends 28–43% of the time** whenever the sites' noise is
  correlated. The calibrated pooled tests run at 2.5–9.5% under every null, including the two settings the model
  does not match. They are not exactly nominal: allow for about 7–9% when coherence is moderate, and treat a pooled
  p between 0.01 and 0.05 as moderate evidence.
- **Pooling buys most where sites are independent:** 60% power for a 1-SD trend, against 14% at one site.
  - With coherence 0.5 it doubles power (16% → 32%). Shared weather is shared noise, so a correlated region carries
    less independent information than its site count suggests.
  - A 0.5-SD regional trend remains essentially undetectable at 8 sites.
- Coherence estimates after bias correction: 0.49 (true 0.5) and 0.82 (true 0.8). The raw annual-mean correlation
  was 0.36 and 0.61.
- **β pooling** cuts per-site β RMSE from 0.20–0.22 to 0.14–0.16 when the true βs differ (U(0.7, 1.3)), and to 0.03
  when they are equal. The interval for the regional mean β covers the truth in 99–100% of regions, so it is
  conservative.

**Chesapeake application** (`studies/fgta_wq/usgs/regional_usgs.py`, 9 tributary sites, B = 499):

- **The sites' fractal noise is correlated:** coherence 0.14–0.63 (median 0.29). The naive meta-analysis is
  therefore over-confident here. It declares regional declines that the calibrated pooling does not support:

  | | naive meta-analysis | calibrated (random effects) |
  | :--- | :--- | :--- |
  | SRP, flow-adjusted | −14%/decade, p = 0.002 | −14%, 95% CI −32 to +12, p = 0.20 |
  | SRP, sponge-normalised | −16%/decade, p < 0.001 | p = 0.11 |
  | NH4, sponge-normalised | −9%/decade, p = 0.001 | p = 0.12 |
  | SSC, sponge-normalised | p = 0.009 | p = 0.22 |

  In each case the sites genuinely differ (for SRP, between-site SD τ ≈ 24%/decade), and shared weather is not
  independent evidence.
- **Regional trends:**
  - **SSC** rises +12%/decade flow-adjusted (random effects 95% CI +0.6 to +24, p = 0.040; common p = 0.026).
    After the sponge it is +6% (p = 0.22): part of the rise follows antecedent storage rather than a change in the
    catchments.
  - **DOC** rises +4.8%/decade flow-adjusted. The common test supports a shared rise (p = 0.014; p = 0.022 after the
    sponge), but the random-effects mean interval still includes zero (−0.9 to +12, p = 0.10). Read it as likely,
    not established.
  - NO3, NH4, TP, SRP, TURB and DO show no regional mean trend.
- **The C–Q drift found site by site in §5 is a regional pattern:**

  | species | regional C–Q change (log10 C per SD log Q, per decade) | 95% CI | p (random effects) |
  | :--- | :---: | :---: | :---: |
  | TP | +0.045 | +0.018 to +0.073 | 0.004 |
  | SRP | +0.055 | +0.016 to +0.095 | 0.016 |
  | DOC | +0.020 | +0.009 to +0.031 | 0.006 |
  | DO | −0.069 | −0.129 to −0.008 | 0.034 |

  - NO3 is significant under the common test (p = 0.002) but not as a regional mean (p = 0.06): James carries much
    of it.
  - NH4, SSC and TURB show no regional C–Q drift.
  - Given the pooled tests' 7–9% false-positive rate at this coherence, TP and DOC (p < 0.01) are the strongest
    regional statements.
- **Regional β** (sponge model): NH4, TP, SSC, TURB and DO 0.65–0.70, with between-site SD ≤ 0.15; NO3 and SRP
  0.93–0.95; DOC 0.85, with a large between-site spread (0.37).
  - For species with a small spread, the pooled per-site β is far more precise than the single-site ±0.25: in
    simulation, pooling cut per-site β RMSE from about 0.21 to 0.14–0.16.
- Outputs: `regional_usgs_output.txt`, `regional_usgs_rows.csv` (one row per species and test) and
  `regional_usgs_sites.csv` (per-site estimates, shrunken estimates and weights).

## 5b. Unknown-date step scan (roadmap B3)

§5 needs the date fixed in advance. When the question is "did the level change abruptly *somewhere*, and when?",
use `step_scan`. It tries every admissible date, keeps the one with the largest t, and calibrates that maximum by
re-running the **whole scan** on every bootstrap replicate. Searching many dates makes a large t easy to find by
chance; the bootstrap accounts for that.

```python
X0 = np.column_stack([one, H, feats["flow"], feats["sponge"]])          # "any abrupt change"
r = fw.step_scan(t, y, X0, B=499)                                        # add tr to X0: "a step beyond a linear trend"
print(r.summary("log10"))
# step of +0.24 log10 between 1998-05-12 and 1998-06-09 (90% CI for the size ... to ...; date ... to ...);
#   sup-t p_boot = 0.040 over 300 candidate dates; beta = 0.71
r.day, r.prev_day      # the change happened after prev_day, on or before day
r.day_ci, r.size_ci    # 90% bootstrap intervals for the date and the size
r.t_profile            # t at every candidate date (plot it: several peaks mean the date is not well identified)
```

How it works:
- **Candidates.** Every sample date that leaves at least `trim` (default 15%) of the samples on each side, thinned
  to at most 300. A step cannot be dated in the first or last 15% of the record: there it is indistinguishable
  from an outlier run.
- **Statistic.** At each candidate the step is fitted on top of X0 by REML-GLS, posterior-averaged over (β, η)
  exactly as in `signal_test`. The scan statistic is the largest t² (a sup-Wald statistic). A likelihood ratio
  is not used, because the REML log-determinant changes with the date and is not comparable across candidates.
- **Speed.** All candidates and replicates reuse the per-β eigendecompositions, which depend only on the sample
  times and X0. A full scan with B = 499 plus the intervals takes about 15 s at N ≈ 260 and a few minutes at
  N ≈ 1,400. `fgta_stage1` Case B takes an hour or more for the same job.
- **Null.** Each replicate draws (β, η, σ²) from the posterior of the fit *without* a step, simulates noise only,
  and re-runs the scan, re-estimating everything. This differs from `signal_test`, which simulates from the fit
  *with* the signal (table below).
- **Date and size.** A second bootstrap simulates the fitted step at the best date and re-scans. The date interval
  is the percentile interval of the re-found dates. The size interval is a basic bootstrap, which removes the
  first-order selection bias of the size at the best date.
- **What is being asked depends on X0.** Without a trend column, a gradual change is reported as a step
  somewhere in the middle of the record. With a trend column in X0, the question is "an abrupt change beyond a
  linear trend". Report both.

**Why the null comes from the no-step fit** (`b3_null_variants.py`, 300 records each, B = 199, 25 yr of
monthly grabs, no step). False-positive rate at 5%:

| null replicates drawn from | β = 0.5 | β = 1.5 |
| :--- | :---: | :---: |
| fit with the step at the best date, REML optimum (`"h1"`) | **8.7%** | **8.3%** |
| fit with the step, posterior draws (`"h1post"`) | 7.0% | 7.3% |
| fit without a step, REML optimum (`"h0"`) | 1.7% | 5.0% |
| fit without a step, posterior draws (`"h0post"`, **default**) | 4.0% | 6.3% |

The step the scan selects is placed exactly where the noise made its largest slow excursion. A fit with that
step therefore treats part of the noise's persistence as signal: at true β = 0.5 its median β was 0.23. A null
built from it is too smooth and over-rejects.

**Calibration, power and recovery** (`b3_step_scan.py`; 300 records per row, B = 199; 25 yr of monthly grabs;
β = 1 unless stated; sizes in SD of y; 90% intervals). "known date" is `signal_test` with the true date
supplied, as in §5.

| scenario | rejects at 5% | known date | median date error | date covered | size covered | size bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| no step, β 0.5 / 1.0 / 1.5 | 4.0% / 2.0% / 6.3% | — | — | — | — | — |
| no step, heavy-tailed nugget | 2.0% | — | — | — | — | — |
| no step, trend column in X0 | 2.7% | — | — | — | — | — |
| no step, storage-moderate catchment | 3.0% | — | — | — | — | — |
| no step, two-pool OU noise (misspecified) | 3.7% | — | — | — | — | — |
| 1-SD linear trend, no trend in X0 | 3.7% | — | — | — | — | — |
| 1-SD linear trend, trend in X0 | 2.7% | — | — | — | — | — |
| 1-SD step at 40% of the record | 11.3% | 67.0% | 0.65 yr | 0.95 | 0.86 | +20% |
| 1-SD step at 80% | 10.7% | 64.3% | 0.30 yr | **0.72** | 0.85 | +23% |
| 2-SD step at 40% | **86.7%** | 100% | 0.00 yr | 0.95 | 0.86 | −2% |
| 2-SD step at 40%, trend in X0 | 62.3% | 98.7% | 0.00 yr | 0.95 | 0.93 | +1% |
| 1-SD step at 40%, β 0.5 | **89.0%** | 99.0% | 0.15 yr | 0.91 | 0.84 | 0% |
| 1-SD step at 40%, storage-moderate | 17.7% | 65.7% | 0.57 yr | 0.93 | 0.83 | +21% |

- **Calibrated: B3's exit criterion (≤ 7%) is met.** False positives are 2.0–6.3% under every null, including
  the misspecified two-pool OU noise, which pushes `signal_test` to 9%. At β ≈ 1 the scan is conservative (2%).
- **Not knowing the date is expensive under persistent noise.** At β = 1 a 1-SD step is found 11% of the time,
  against 67% with the date known. A 2-SD step is found 87% of the time (100% with the date known). Under 1/f
  noise the slow wander produces step-like excursions somewhere in almost every 25-year record, so the scan must
  demand a very large t. At β = 0.5, where the noise wanders less, a 1-SD step is found 89% of the time.
  **If the date is known from records (a permit, an upgrade, a method change), use §5, not the scan.**
- **A gradual trend is not reported as a step** (3.7% with no trend in X0). At this size a trend does not look
  abrupt enough to beat the scan's threshold. The earlier null (`"h1"`) flagged it 9.7% of the time.
- **Dates are accurate when the step is clear:** median error 0–0.65 yr, and exact for 2-SD steps. The 90% date
  interval covers the true date 91–95% of the time, but only 72% when the step lies near the end of the trimmed
  range (80%): the re-scanned dates pile up against the trim boundary. Treat dates in the last fifth of a record
  as approximate.
- **The size interval under-covers somewhat: 0.83–0.93 against 0.90.** Read it as roughly an 85% interval. For
  weak (1-SD) steps the size at the best date is biased up by about 20%, even after the basic-bootstrap
  correction: the scan chooses the date where noise and step add up.
- Putting a trend column in X0 costs power (2-SD: 87% → 62%), because a step and a trend overlap. That is the
  price of asking for a change "beyond a trend".

**Real data: abrupt changes in the 77 USGS series** (`studies/fgta_wq/usgs/step_scan_usgs.py`; sponge-normalised
design [1, season, flow, sponge], with and without a trend column; B = 499). Because of the 15% trim, steps can be
dated only between about mid-1999 and mid-2020.

| question | p < 0.05 | expected by chance | binomial P | p < 0.01 |
| :--- | :---: | :---: | :---: | :---: |
| any abrupt change (no trend in X0) | 9/77 | 3.9 | 0.015 | 3 |
| abrupt change beyond a linear trend | 6/77 | 3.9 | 0.19 | 0 |

- **Abrupt changes are rare.** The count of "any abrupt change" is above chance (9 against 3.9). The count
  "beyond a linear trend" is not distinguishable from chance. Most long-term change in these rivers is gradual
  (§4, §5).
- The clearest steps (p < 0.01) are:
  - James SRP: −71% at 2002.9 (90% date interval 2002.4–2003.6);
  - Pamunkey SRP: −49% at 2006.0 (2005.4–2006.4);
  - Kansas turbidity: −61% at 2005.1 (2004.5–2007.3).
  Others at p < 0.05 are Patuxent SRP (−54%, 1999.5), Choptank TP (+63%, 1999.9), Mattaponi NO3 (+61%, 2002.3),
  Potomac DOC (+110%, 2005.7), Choptank DOC (+10%, 2020.7) and Rappahannock TP (−26%, 2020.1).
  - Beyond a trend: Susquehanna NO3 (+83%, 2002.8), Susquehanna DO (−2.8 mg/L, 2006.9) and Potomac DOC (+121%,
    2005.7), each at p = 0.010, plus Pamunkey SRP, Potomac NO3 and Kansas turbidity at p < 0.05.
- **Checks for analytical artefacts.** A step can be a laboratory change rather than a river change:
  - *Reporting limits.* The script flags years in which the median reporting limit changed by more than ×1.5.
    None of the significant steps lies within a year of such a change. Only Patuxent SRP has one (2001, 2006)
    inside its wide date interval. The near-misses point the other way: Potomac TP beyond a trend (p = 0.066)
    falls in mid-1998, the year its reporting limit changed. At B = 99 that series was significant. A step that
    coincides with a reporting-limit change should be treated as an artefact until shown otherwise.
  - *James and Pamunkey SRP* both fall sharply in 2003, after high 2001–02 values. Annual medians:
    - James: 0.025 → 0.052 → 0.055 → 0.020 mg/L (2000–03);
    - Pamunkey: 0.030 → 0.046 → 0.070 → 0.018 mg/L.
    The other three Virginia sites (Rappahannock, Mattaponi, Appomattox) show no such pattern. A shared
    laboratory change is therefore unlikely, though not excluded. 2001–02 was a severe drought. The flow
    covariates should absorb that, but may not fully when point sources dominate at low flow.
  - *Kansas turbidity* was sampled 31–51 times a year in 2000–02, then 1–15 times a year through 2005–11, with
    no samples in 2006, 2008 or 2010. The "step" separates two sampling eras: read it as a change between eras,
    not a dated event.
- **Read these as leads to check against records, not findings.** The scan says where to look. Attributing a
  step needs a documented event (an upgrade, a method change). Once the event is known, the dated test of §5
  gives the inference. The scan's own p-value has already paid for the search, and should not be reused for
  the dated test.
- Outputs: `step_scan_usgs_output.txt` and `step_scan_rows.csv` (one row per series, both questions: p, date,
  date interval, size, size interval, t, β, and the reporting-limit change years).

## 6. Pursue / do not pursue

**Pursue**
1. **Alias-exact REML β** with posterior-median point estimate and profile CI, reported per site
   *with* its interval. For regional statements, pool across sites with `regional_test` (§5a): pooled per-site β
   RMSE falls from about 0.21 to 0.15.
2. **QA-replicate nugget anchor** wherever replicates exist. This is the biggest available gain in β accuracy.
3. **Bootstrap-calibrated REML-GLS trend test** (`signal_test`), reported three ways: raw, flow-adjusted
   (WRTDS-like) and sponge-normalised. Show the CI and P(direction), not just p.
4. **The decomposition** (seasonal / same-day flow / sponge / trend / slow 1/f / what is left) for interpretation
   and communication. Show the raw series alongside, and present the slow components together.
5. **One short filter plus the 3-yr filter**, fixed in advance. 30 d and 90 d filters are almost the same
   covariate in the trend band (r ≈ 0.99).
6. **The robust noise option** (`noise="robust", null="h1post"`, §3.2a) as a sensitivity check on headline trend
   claims. It closes the two-pool OU gap (10% → 5%) at about half the power.
7. **Regional pooling with cross-site correlation** (`regional_test`) for any regional trend or change claim.
   Never use an independent-sites meta-analysis on sites that share weather: 28–43% false positives.
8. **The richer flow terms** (`flow_features(..., rich=True)`) with the sponge, for prediction, gap filling,
   decomposition and flow normalisation: the best held-out predictor in most series (§4a.1) and placebo-calibrated
   (5.0%). For trend *tests* use log Q, log Q² and log Q × time (`cq_drift=True`, §4a.3): equally calibrated
   (4.8–5.1%), same estimates, 12% smaller MDT in the flow-adjusted model. Do not bolt the WRTDS surface onto the
   1/f model: it adds nothing for whole missing years.
9. **Annual loads with bands** from `decompose_bands` (§4b), reported with a plain-vs-rich design-sensitivity
   check. Use B ≥ 500 for published bands.
10. **Flow-normalised flux and concentration trends** from `decompose_bands(..., flow_normalise=("flow", "sponge"))`
   (§4c): calibrated change bands, and agreement with WRTDS FNConc (r 0.85) and FNFlux (r 0.72) on real rivers.
   Where the flow regime changes, add `fn_window=7` (§4c.1). Report the total with its C–Q and flow-regime parts,
   and check the flow-regime part against the plain design.
11. **The unknown-date step scan** (`step_scan`, §5b) to find *where* to look for an abrupt change, with and
   without a trend column in X0. Calibrated (2.0–6.3%), but weak at β ≈ 1 (a 1-SD step is found 11% of the time,
   against 67% with the date known). Check every hit against reporting-limit and method changes, then test a
   documented date with §5.
12. **Report the minimum detectable trend and an equivalence category with every trend** (`mdt`, `statement`,
   §4d), so that "no significant trend" is read correctly. On these rivers it usually means "smaller than about
   ±35% per decade"; only 4 of 77 series rule out ±10%.
13. **Kriging imputation and the censoring-aware test for non-detects** (`censored_signal_test`, §4e) whenever
   censoring exceeds about 15% or the reporting limit changes. Calibrated at 30% and 50% censoring with a changing
   limit, where the old Tobit imputation gave up to 10.7% false positives.

14. **Catchment memory** (§4f): report the flow-memory half-life where it is detected, zero-input washout as
   "at least" values per site and as ranges only for pooled catchments you have reason to group, and always
   alongside the trend-term version. Report the flow-independent share with its interval, and call it effluent
   only with outside knowledge.

15. **`site_report` as the standard output per site** (§4g): the same parts, defaults and wording for every
   series, a figure readable without this guide, and a row for multi-site tables. Lead with the flow + storage
   model; show the other two as sensitivity.

**Do not pursue (or stop relying on)**
1. **Plug-in p-values:** cosine-GLS and "full-sample REML-GLS" plug-in t-tests, and averaged plug-in
   p-values. This includes the notebook's Birch-shock and legacy-depletion covariate tests. All
   over-reject (7–11%) unless bootstrap-calibrated.
2. **Subsampling to `max_n = 200–280`** with priority for ≤14-day storm pairs. It is unnecessary now that
   full-data fits are fast. It also over-weights storm-targeted grabs: **45% of Choptank NO3 samples are
   flagged "Storm"**.
3. **β estimated on all grabs without a same-day flow covariate.** Storm targeting then biases β upward
   and inflates trend FPR to about 18% (review T7). Always include same-day Q when storm grabs are present, and
   check β on routine grabs only (done automatically in the USGS script).
4. **The oracle QA anchor** from the notebook benchmark: a prior on the nugget *fraction* centred on the
   true value. Real duplicates give a nugget *variance* that usually undercounts the nugget.
5. **Expecting the sponge to help every constituent.** On real rivers it cuts trend SEs by 35–47% for
   DOC, TP, SSC and turbidity, but by only 3–10% for DO, SRP, NO3 and NH4. Use it where flow history
   matters.
6. **Interpreting single-site β < 0.5 or differences in β of less than about 0.3** without intervals.
7. **Substituting half the reporting limit** for non-detects. It turns a falling limit into a spurious decrease
   (bias −0.2 to −0.5 SD of y) and gives 18% false positives at β 0.5 (§4e).

8. **Reading water ages, new/medium/old fractions or a definite washout time from C and Q alone**, and
   classifying sites into washout regimes by thresholds on β or on the drop in β after a storage term. β sets the
   shape, not the timescale; per-site β intervals are about 0.4 wide, so such classes are mostly noise (§4f).