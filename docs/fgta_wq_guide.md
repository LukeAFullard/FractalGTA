# fgta_wq: β, calibrated trends and flow/sponge decomposition for monthly water-quality grabs

This guide covers `src/fgta_wq`. The module is rebuilt from the v5 Colab notebooks
(`irregular_beta_estimation_benchmark`, `fractal_wq_storage_engine_v5`) and keeps only the parts that
survived independent testing. Every number below comes from scripts in `studies/fgta_wq/validation/`
(simulation) and `studies/fgta_wq/usgs/run_usgs_fgta_wq.py` (real USGS data). Section 5 lists what was dropped and why.

## 1. What it does

| Goal | Function | What you get |
| :--- | :--- | :--- |
| Accurate β | `estimate_beta(t, y, X)` | Alias-exact REML. Posterior-median β, profile-likelihood 95% CI, nugget fraction. Optional QA-replicate nugget anchor. |
| Trend assessment | `signal_test(t, y, X0, trend_column(t), B=499)` | Slope, bootstrap-calibrated p-value, bootstrap-t 95% CI, P(direction), LAWA-style category. Works for any single signal: a known-date step, or a before/after slope-flip column. |
| Decomposition | `decompose(t, y, {"flow": F, "sponge": S})` | `level + seasonal + flow + sponge + trend + fractal + noise`, at the sample dates and on a daily grid, with variance shares and coefficient SEs. |
| Covariates | `flow_features(q_day, q, t, taus=(90, 1095))` | Same-day log Q (+ Q²), the "climatic"/WRTDS-like part. Causal exponential storage filters, the "sponge". Checks burn-in. |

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
- Nugget fraction capped at 0.8. Without a cap the likelihood has a flat ridge toward "tiny very-red
  signal + huge nugget" solutions.
- Posterior-median β as the point estimate.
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

### 3.2 Trend test calibration

> Head-to-head on the same simulated records (`studies/fgta_wq/validation/benchmark_vs_standard.py`, details in
> [`repository_assessment.md`](repository_assessment.md) §2.1). At β = 1 the false-positive rates are: OLS 62%,
> WRTDS-style 200-day block bootstrap 49%, Seasonal Kendall 59%, Hamed–Rao MK 39%, CAR(1) GLS 24%,
> `fgta_stage1` 4.5–6.5% and `fgta_wq` 4.3%.

Design: 300 trials per scenario, B = 199, nominal α = 5% (`trend_calibration`, `trend_options*`).

| Data-generating process | Plug-in REML-GLS t-test (old) | **fgta_wq bootstrap** | Bootstrap CI coverage |
| :--- | :---: | :---: | :---: |
| 1/f^0.5 | 5.3% | 8.0% (4.9–11.1) | 91% |
| 1/f^1.0 | 6.7% | 4.3% | 94% |
| 1/f^1.5 | 10.0% | 6.3% | 92% |
| Student-t(3) storm-outlier nugget | n/a | 3.7% | 95% |
| Storage-dominated (Gamma store, 90 d + 3 yr filters) | 10.7% | 6.0% | 93% |
| Storage minor | n/a | 6.0% | 92% |
| *Misspecified*: two-pool OU noise | 10.0% | 9.0% | 89% |
| **Power**: 1 SD trend over record, β = 1 | 23% (inflated FPR) | 17% | 94% |
| **Power**: 1 SD trend, storage-minor catchment | n/a | 17% | 90% |

How the test design was arrived at:
- **Null simulated under the no-trend fit:** over-conservative (0–1% at β ≤ 1) with about half the
  power. That fit reads any real trend as extra persistence.
- **Null simulated under the trend-included fit, with the trend set to 0:** this is the chosen design.
- **The posterior-averaged statistic:** stabilises the flat β–nugget ridge.

Still open:
- The test is near nominal for 1/f and storage data, but runs at about 9% under two-pool OU noise. A
  2-OU family in the average, as the notebook attempted, would be the next step.
- **Power is low by nature.** A trend of 1 SD over 25 years is found about 17% of the time at β ≈ 1. That
  is the information limit of a persistent monthly series, not a defect. Report the CI and equivalence
  bounds, not only p.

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
| **`fgta_wq` bootstrap** | **5.0%** (3.5–6.7) | 6.2% | 4.2% | 4.5% |
| `fgta_wq` plug-in | 5.3% (3.8–6.9) | 6.8% | 4.9% | 4.2% |
| CAR(1) GLS (GAM-style errors) | 8.1% (6.4–9.8) | 5.8% | 9.1% | 9.4% |
| OLS + 200-day block bootstrap (WRTDS-style) | 11.0% (9.0–13.2) | 7.1% | 9.7% | 16.2% |
| OLS | 17.2% (14.2–20.5) | 7.5% | 14.9% | 29.2% |

- The `fgta_wq` bootstrap p-values are uniform: 5/10/25/50% quantiles 0.050 / 0.100 / 0.265 / 0.515, KS D = 0.025.
- Per-series rejection counts match the binomial expectation for a correct 5% test.
- **The noise model holds on real rivers, not only in simulation.** The standard methods over-reject most for red,
  trend-like signals, which is exactly the case that matters for trends.
- By species, the `fgta_wq` bootstrap ranges from 0% (turbidity) to 10% (SSC). The SSC figure comes mainly from one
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
TURB, DO and DOC. A series is used if N ≥ 100 and censoring ≤ 40%, which leaves 77 series with median
N = 625. Storm-flagged grabs make up a median of 45% of samples (range 3–60%). Results:
`studies/fgta_wq/usgs/usgs_fgta_wq_results.csv`. Figures: `studies/fgta_wq/figures/` (made by `studies/fgta_wq/usgs/plot_usgs_fgta_wq.py`).

**β**

| Mean model | median β | median 95% CI width | series with nugget fraction > 0.05 |
| :--- | :---: | :---: | :---: |
| season only (raw) | 0.78 | 0.29 | 9 / 77 |
| + same-day Q (flow-adjusted) | 0.85 | 0.37 | 31 / 77 |
| + same-day Q + S90 + S1095 (sponge) | 0.76 | 0.41 | 23 / 77 |
| flow-adjusted, routine grabs only | 0.88 | — | — |

- Flow-adjusted β on all grabs differs from routine-only β by a median of −0.01. **With same-day Q in
  the model, storm targeting does not bias β.**
- Median flow-adjusted β by species: DOC 1.06, SRP 0.96, NO3 0.93, TP 0.89, TURB 0.86, SSC 0.81,
  DO 0.71, NH4 0.70. This is the red-noise regime the method targets.
- Adding the sponge lowers β in most series. That is consistent with antecedent storage carrying part
  of the long memory. It is the attribution the sponge idea promised, and here it is measured.
- 27 series have field replicates. Their QA-anchored β has a median of 0.84.

**Trends** (bootstrap-calibrated, B = 299)

- p < 0.05: raw 12/77, flow-adjusted 13/77, sponge-normalised 14/77. The plug-in BMA t-test gives
  8/9/13; the bootstrap is not uniformly more conservative, only correctly calibrated.
- Sponge-normalised confidence categories: Virtually certain 11, Very likely 23, Likely 27, As likely
  as not 16.
- **Adding the sponge shrinks the trend SE in 59/77 series** (median −11%). By species: DOC −47%,
  TP −38%, TURB −37%, SSC −35%, NH4 −10%, NO3 −7%, SRP −4%, DO −3%. For flow-driven particulate and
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

## 5. Pursue / do not pursue

**Pursue**
1. **Alias-exact REML β** with posterior-median point estimate and profile CI, reported per site
   *with* its interval. Pool within species guilds (the notebook's empirical-Bayes pooling) for regional
   statements. Untested here, but it addresses the ±0.25 single-site noise directly.
2. **QA-replicate nugget anchor** wherever replicates exist. This is the biggest available gain in β accuracy.
3. **Bootstrap-calibrated REML-GLS trend test** (`signal_test`), reported three ways: raw, flow-adjusted
   (WRTDS-like) and sponge-normalised. Show the CI and P(direction), not just p.
4. **The decomposition** (seasonal / same-day flow / sponge / trend / slow 1/f / what is left) for interpretation
   and communication. Show the raw series alongside, and present the slow components together.
5. **One short filter plus the 3-yr filter**, fixed in advance. 30 d and 90 d filters are almost the same
   covariate in the trend band (r ≈ 0.99).
6. **A 2-OU noise family inside the posterior average**, to close the remaining misspecification gap (9% FPR).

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
