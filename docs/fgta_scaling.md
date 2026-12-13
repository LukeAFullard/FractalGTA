# `fgta_scaling`: Continuous-Time Fractal & Bilinear Spectral Scaling Module

> **Documentation Suite:**
> - **Plain-English Guide for Domain Scientists:** [`docs/fgta_scaling_guide.md`](fgta_scaling_guide.md) — physical intuition, output field cheat sheet, copy-paste water-quality recipes, USGS stories, and FAQ.
> - **Technical & Mathematical Reference:** [`docs/fgta_scaling_technical.md`](fgta_scaling_technical.md) — exact PSD models, Bochner quadrature, REML contrast projections & analytical gradients, Beta priors, Laplace evidence, Student-$t$ IRLS, and SF inversion details.

> **Estimating beta: use `estimate_beta`.** An audit ([`fgta_scaling_audit.md`](fgta_scaling_audit.md)) found that the `beta_single` point value of `estimate_reml_bochner_gp` is largely set by its priors on typical monthly records, and that it comes with no uncertainty. To estimate beta with a calibrated likelihood-ratio interval and a `status` that says whether the record determines beta, use `fgta_scaling.estimate_beta`; see [`fgta_scaling_beta.md`](fgta_scaling_beta.md). `estimate_scaling` now runs it by default and caps `confidence` by its status. The bilinear (break) machinery below is unchanged. Some statements in the guide about the precision of `beta_single` predate the audit.

`fgta_scaling` is a standalone sibling package inside the `FractalGTA` project (`src/fgta_scaling/`) for estimating single-slope ($\beta$) and bilinear (convex or concave) $1/f^\beta$ spectral scaling directly from **irregularly sampled** environmental time series—such as grab-sampled river water quality, sensor subsamples, or variable-cadence hydrologic records—with **no grid interpolation or gap filling**.

It depends solely on `numpy` and `scipy` (zero runtime dependency on `fgta_stage1`), while sharing `fgta_stage1`'s exact data conventions (`times` in **days**, `period=365.25`, `harmonics=2`, trend nuisance removal, and optional `covariates` directly compatible with [`fgta_stage1.covariates.flow_covariates`](../src/fgta_stage1/covariates.py)).

---

## When to Use `fgta_scaling`

- **Exploratory characterization & regime checking:** Measure the spectral exponent $\beta$ and test whether a record exhibits a convex or concave scaling break before or alongside running `fgta_stage1` trend/step attribution.
- **Sub-annual vs. multi-year regime shifts:** Separate short-scale storm-recession / seasonal smoothing slopes ($\beta_{\text{high}}$) from interannual persistence ($\beta_{\text{low}}$) and report break period $P_b$ with Kozlowski/Nyquist resolvability checks ($T / P_b \ge 5$ and $f_b \le 0.4 f_{\text{Nyq}}$).
- **Flow-adjusted scaling:** Pass discharge covariates from `fgta_stage1.flow_covariates` to evaluate residual water-quality scaling after concentration–discharge conditioning.

---

## Quick Start

### Recommended Production Workflow (`estimate_scaling`)

```python
import numpy as np
from fgta_stage1 import flow_covariates
from fgta_scaling import estimate_scaling

# t_days: sample timestamps in days, shape (N,)
# log_conc: log-transformed concentration, shape (N,)
# q_matched: river discharge matched at sample timestamps
cov = flow_covariates(q_matched, times=t_days, log_transform=True, harmonics=2)

# Primary REML-Bochner GP paired with fast Regularized SF cross-check
assessment = estimate_scaling(
    t_days,
    log_conc,
    harmonics=2,
    period=365.25,
    include_trend=True,
    covariates=cov,
    robust=True,       # enables tail-thresholded Student-t IRLS (df=4.0) for storm/flood spikes
    cross_check=True,  # pairs GP with ~0.4s Regularized SF inversion
)

print(assessment.summary())
payload = assessment.to_dict()  # JSON-serializable dict
```

### Direct Single-Estimator Entry Points

```python
from fgta_scaling import estimate_reml_bochner_gp, estimate_regularized_sf

# Primary calibrated estimator (set robust_t_df=4.0 for outlier resistance)
gp_res = estimate_reml_bochner_gp(t_days, log_conc, robust_t_df=4.0)

# Fast (~0.3–0.5s) empirical structure-function to PSD inversion
sf_res = estimate_regularized_sf(t_days, log_conc)

print(gp_res.summary())
print(sf_res.summary())
```

---

## Key Parameters & Interpreting `ScalingAssessment`

### Main Options on `estimate_scaling`

| Parameter | Default | Description |
|---|---:|---|
| `harmonics` | `2` | Number of annual + sub-harmonic Fourier nuisance pairs projected out in REML / OLS. |
| `period` | `365.25` | Fundamental seasonal period in days. |
| `include_trend` | `True` | Include a linear time trend in the nuisance design matrix. |
| `covariates` | `None` | Optional `(N,)` or `(N, q)` array (e.g., from `fgta_stage1.flow_covariates`). |
| `robust` | `False` | Convenience switch setting `robust_t_df=4.0` when `robust_t_df` is `None`. |
| `robust_t_df` | `None` | Positive Student-$t$ degrees of freedom for leave-one-out IRLS outlier down-weighting. |
| `cross_check` | `True` | Run `estimate_regularized_sf` alongside REML–Bochner GP for topology triage. |
| `log_bf_threshold` | `2.0` | Minimum Laplace log Bayes factor ($\ln B_{10}$) required to select a bilinear model over single $1/f^\beta$. |
| `delta_bic_threshold` | `4.0` | Minimum $\Delta\mathrm{BIC}$ required for `Regularized SF` to select a bilinear model (reported in `delta_evidence = 0.5 * delta_bic`). |

### Interpreting Output Fields

- **`selected_model`**: `"single"`, `"convex"` ($\beta_{\text{low}} < \beta_{\text{high}}$), or `"concave"` ($\beta_{\text{low}} > \beta_{\text{high}}$) chosen by `primary` (`estimate_reml_bochner_gp`).
- **`beta_single` / `beta_low` / `beta_high`**: Always populated from `primary`; when `selected_model == "single"`, `beta_low == beta_high == beta_single`.
- **`f_break_yr` / `period_break_yr` / `kozlowski_ratio` / `break_resolvable`**: Break location in $\mathrm{yr}^{-1}$ and $\mathrm{yr}$, record-span ratio $T / P_b$, and whether both Kozlowski ($T/P_b \ge 5$) and Nyquist ($f_b \le 0.4 f_{\text{Nyq}}$) resolvability gates pass.
- **`nugget_fraction`**: Estimated high-frequency / measurement nugget variance share separating white noise from latent scaling.
- **`topology_agreement` / `beta_single_diff`**: Agreement (`bool | None`) between GP and Reg. SF topologies and `GP - SF` single-slope difference.
- **`confidence` & `notes`**: Automated triage tier (`"high"`, `"moderate"`, `"low"`) and explanatory warnings (e.g., short `< 10 yr` span, unresolvable break, steep-spectrum Reg. SF rollover at $\beta \ge 1.5$, or Student-$t$ outlier down-weighting).

---

## Verified Benchmark & USGS Validation Summary

Detailed reports live in the benchmark validation suite; headline verified metrics are summarized below:

1. **Synthetic Benchmark (326 continuous daily series across 4 irregular monthly masks, 4–30 yr):**
   - **False-break restraint:** `REML–Bochner GP` holds false-break rates at **`0.0%–6.7%`** on unbroken $1/f$ ($\beta = 1.0$), **`0.0%`** on flat ($\beta = 0.5$) and $45\%$-nugget ($\beta = 1.2$) traps, and **`8.3%–13.3%`** on steep non-stationary $\beta = 1.6$ (whereas `Regularized SF` triggers `40.0%–58.3%` false breaks on steep $\beta = 1.6$ due to finite-span lag rollover, making GP the essential primary decision rule).
   - **Unbroken slope accuracy:** For $\beta = 1.0$, GP RMSE ranges from **`0.179`** (`10 yr` gapped) to **`0.207`** (`30 yr`) and **`0.301`** (`4 yr`, $N=48$), vs. Reg. SF RMSE `0.246–0.439`.
   - **Convex break power:** For `0.4 -> 1.8` (`P_b = 1.5 yr`) and `0.8 -> 2.2` (`P_b = 2.0 yr`), GP detection rises from **`6.7%`** at `4 yr` and **`46.7%–60.0%`** at `10 yr` to **`100.0%`** at `30 yr` (`0.096–0.144` decades break-frequency MAE; Reg. SF reaches `91.7%–100.0%` at `30 yr`).
   - **Physical concave-break limit on monthly data:** For `1.8 -> 0.5` (`P_b = 1.5 yr`), **`58.9%`** of continuous-time variance lies above the monthly Nyquist frequency (`6 yr^-1`), aliasing onto observed lags as an effective `~43%` nugget floor (`0.0%` detection in both nugget-aware estimators; sub-monthly sampling is required to resolve concave transitions).
   - **Flood spikes (`3% ±4σ` outliers):** Enabling `robust=True` (`robust_t_df=4.0`) eliminates `1/f` bias (`-0.004`, RMSE `0.084`, `0.0%` FBR) and restores **`100.0%`** convex break power (vs. `80.0%` Gaussian GP and `60.0%` Reg. SF).

2. **Real USGS Validation (17 discrete water-quality grab, continuous sensor, and streamflow series):**
   - **Water quality ($1/f$ benchmarks):** Matches Kirchner & Neal (2013) (`1.05 ± 0.15`) and Shaw et al. (2008) (`0.98 ± 0.27` / `1.12 ± 0.14`) across Biscuit Brook $\mathrm{Cl}^-$ (`SF = 1.02–1.14`, `30 yr GP = 1.20` and `1.19` with `flow_covariates`), Potomac $\mathrm{Cl}^-$ (`GP = 1.01`, `SF = 0.83`), and Loch Vale $\mathrm{NO}_3+\mathrm{NO}_2$ (`GP = 1.05`, `SF = 1.00`), while isolating convex sub-annual smoothing breaks on Raccoon River UV $\mathrm{NO}_3$ sensor data (`0.92 -> 2.28 @ 1.36 yr`) and Mississippi River grabs (`0.62 -> 2.03 @ 0.54 yr`).
   - **Streamflow regimes & sub-annual breaks:** Monthly Newhalem Creek WA (`GP = 0.70`, `SF = 0.55` vs. daily FFT `0.68`) and New River CA (`GP = 0.97`, `SF = 0.73` vs. `1990–2019` daily FFT `0.79`) track daily spectra cleanly; at a **4-day cadence** (`N ≈ 352`, `4 yr`), both estimators pinpoint Satilla River GA's Black-to-White rollover at **`62–64 d`** (`GP = 0.88 -> 2.85`, `logBF = 27.64`; `SF = 0.84 -> 2.46`, `ΔBIC = 20.00`) and Raccoon River IA's storm-to-baseflow break at **`54–62 d`** (`GP = 1.07 -> 2.35`; `SF = 1.05 -> 2.04`).

---

## Module Layout

- [`src/fgta_scaling/workflow.py`](../src/fgta_scaling/workflow.py) — `estimate_scaling(...)` and `ScalingAssessment` triage wrapper
- [`src/fgta_scaling/reml_bochner_gp.py`](../src/fgta_scaling/reml_bochner_gp.py) — primary `REML–Bochner GP` estimator (Gaussian & Student-$t$ IRLS)
- [`src/fgta_scaling/regularized_sf.py`](../src/fgta_scaling/regularized_sf.py) — fast regularized 2nd-order structure-function inversion
- [`src/fgta_scaling/psd_models.py`](../src/fgta_scaling/psd_models.py) — continuous single/convex/concave PSDs & Bochner quadrature grids
- [`src/fgta_scaling/types.py`](../src/fgta_scaling/types.py) — `BilinearScalingResult`, series validation, design/contrast projection, Kozlowski metrics
- [`src/fgta_scaling/mad_haar.py`](../src/fgta_scaling/mad_haar.py), [`multitaper_nufft.py`](../src/fgta_scaling/multitaper_nufft.py), [`synthetic.py`](../src/fgta_scaling/synthetic.py) — comparative estimators and continuous-time generators
- [`tests/test_fgta_scaling.py`](../tests/test_fgta_scaling.py) — quadrature, gradient, conditioning, Laplace evidence, workflow, and interop tests
