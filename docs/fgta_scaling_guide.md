# Understanding `fgta_scaling`: A Guide for Environmental & Water-Quality Scientists

> **Navigation:** This is the plain-English field guide for hydrologists, ecologists, and water-quality scientists. For equations, quadrature rules, priors, and algorithmic proofs, see the **[Technical & Mathematical Reference](fgta_scaling_technical.md)**. For a concise API summary, see [`docs/fgta_scaling.md`](fgta_scaling.md).

---

> **Estimating beta: use `estimate_beta`.** An audit ([`fgta_scaling_audit.md`](fgta_scaling_audit.md)) found that the `beta_single` point value of `estimate_reml_bochner_gp` is largely set by its priors on typical monthly records, and that it comes with no uncertainty. To estimate beta with a calibrated likelihood-ratio interval and a `status` that says whether the record determines beta, use `fgta_scaling.estimate_beta`; see [`fgta_scaling_beta.md`](fgta_scaling_beta.md). `estimate_scaling` now runs it by default and caps `confidence` by its status. The bilinear (break) machinery below is unchanged. Some statements in the guide about the precision of `beta_single` predate the audit.

## 1. The 30-Second Summary

When you sample river chemistry every few weeks—or whenever field crews can get out—two questions come up before running trend or step-change tests:

1. **How "sticky" (persistent) is this variable?** Does a wet year or elevated nitrate concentration linger for months and years, or bounce back randomly right away? That memory strength is the **spectral scaling slope $\beta$** (often called the "color" of the time series noise).
2. **Does the stickiness change across timescales (a bilinear break)?** For example, catchment soils might smooth concentrations over weeks and seasons, while multi-year climate swings behave more like steady `1/f` wandering.

`fgta_scaling` estimates both directly from your **irregular sample dates** without interpolating gaps, filling missing months, or warping data onto an artificial weekly/monthly grid. It works alongside [`fgta_stage1`](fgta_end_to_end_plan_v5.md) or completely on its own.

---

## 2. What Does Spectral Scaling ($\beta$) Actually Mean?

Imagine zooming in and out on a time-series graph of concentration or river flow. Every wiggle in your plot is a mix of fast fluctuations (storms, day-to-day sampling noise) and slow fluctuations (droughts, multi-year groundwater recharge).

The spectral slope $\beta$ measures **how fast variability shrinks as you go from slow (interannual) swings to fast (weekly/monthly) wiggles** in a $1/f^\beta$ power spectrum:

| $\beta$ Value | Hydrology "Noise Color" | What the Time Series Looks Like | Typical Catchment Examples |
|---:|---|---|---|
| **$\beta \approx 0$** (`[-0.5, 0.5]`) | **White noise** | Rapid, memoryless scatter around a flat baseline; knowing today tells you almost nothing about next month. | Pure analytical lab noise, rain events in tiny impermeable basins, uncorrected flashy desert streams (`Hubbard Creek` raw $Q$). |
| **$\beta \approx 1$** (`(0.5, 1.5]`) | **Pink / $1/f$ noise** | Classic balanced wandering: broad multi-year dry/wet cycles overlaid with real month-to-month variation. | Most stream solutes globally (`Cl⁻`, `NO₃⁻`: published mean $\beta \approx 1.05 \pm 0.15$; e.g., Biscuit Brook NY, Potomac River, Loch Vale). |
| **$\beta \approx 2$** (`(1.5, 2.5]`) | **Red / Brownian noise** | Very smooth trajectories from visit to visit; big storms take weeks to recede and short-term values stay close to recent values. | Buffered subsurface/soil nitrate drainage over days–weeks, groundwater levels, continuous river stage/log-flow over $< 90$ days. |
| **$\beta > 2.5$** | **Black noise** | Extremely smooth, slow hydrograph curves between storms with tiny day-to-day jumps compared to seasonal swings. | Low-gradient, floodplain/wetland-buffered rivers at daily-to-monthly timescales (`Satilla River GA` daily $Q$, $\beta \approx 3.0$). |
| **$\beta < -0.5$** | **Blue noise** | Anti-persistent at long timescales: wet years tend to alternate below/above the mean more regularly than random chance (e.g., snowpack memory or reservoir regulation). | Interannual streamflow totals in snowy mountain watersheds (`Newhalem Creek WA` annual $Q$, $\beta \approx -0.7$). |

**Why this matters for trend detection:** Standard trend tests like **Mann–Kendall** assume successive data points are basically independent ($\beta \approx 0$). In real rivers ($\beta \approx 1$), slow natural droughts and multi-year groundwater cycles stay high or low for years at a time, fooling standard tests into reporting "statistically significant trends" far too often. Knowing $\beta$ (and feeding residuals or covariates into [`fgta_stage1`](../README.md)) keeps trend attribution honest.

---

## 3. Single Slopes vs. Bilinear Breaks (Convex vs. Concave)

Sometimes one slope $\beta$ describes variability cleanly from weeks to decades. Other times, a river switches behavior at a characteristic **break period $P_b$** (for example, $P_b \approx 2\text{ months}$ for storm hydrograph storage, or $P_b \approx 1\text{–}2\text{ years}$ for agricultural tile-drainage memory):

```text
  Log Power
    ^
    |   1. Single Power Law        2. Convex Break (low -> high)       3. Concave Break (high -> low)
    |   (same slope across scales)    (flatter years, smooth storms)      (drifting years + noisy visits)
    |
    |   \                             \                                  \
    |     \   slope = beta              \  beta_low (gentle)               \  beta_high (steep)
    |       \                             \______                           \
    |         \                                  \  P_b                       \__   P_b
    |           \                                  \  beta_high (steep)           \__  beta_low (flat)
    +---------------------->      +---------------------->              +---------------------->
                  Log Frequency (slow/years -> fast/days)
```

1. **`single`:** One constant scaling law across all resolved timescales (plus short-scale lab/field measurement error).
2. **`convex` ($\beta_{\text{low}} < \beta_{\text{high}}$):** The spectrum bends **downward** at high frequencies. Physically, short-term weather/runoff events are strongly smoothed by watershed storage (steep $\beta_{\text{high}} \approx 1.7\text{–}3.0$ over days to months), while multi-year storage runs out of memory and looks flatter ($\beta_{\text{low}} \approx 0.4\text{–}1.1$ over years to decades). **Most real hydrologic breaks are convex** (reported across 77% of USGS gauges by Tu et al., 2023).
3. **`concave` ($\beta_{\text{low}} > \beta_{\text{high}}$):** Steep multi-year drift sits above a flat, noisy short-term floor.

### The Sampling Blind Spot: Why Monthly Grabs Miss Concave & Storm-Scale Breaks

Every time you collect a grab sample once a month ($\Delta t \approx 30.4\text{ days}$), the fastest cycle you can observe directly without folding is the **Nyquist period** ($2 \Delta t \approx 61\text{ days}$, or $f_{\text{Nyq}} \approx 6\text{ yr}^{-1}$). Think of it like photographing a spinning bicycle wheel once every second: rapid oscillations blur ("alias") onto slower apparent motion or look like random snapshot-to-snapshot noise.

- For **storm breaks at 18–65 days** (like storm hydrographs in Raccoon River or Satilla River): monthly visits literally step right over the storm cycle. To locate a `60-day` break cleanly, you need visits **at least ~2.5× faster** than the break period (for example, every **4 days** to **biweekly**).
- For **concave breaks ($1.8 \to 0.5$) on monthly samples**: in continuous time, **58.9% of total signal variance** lives at faster-than-monthly timescales! When sampled monthly, all that rapid jitter folds onto monthly lags as a flat white-noise floor (`~43%` effective nugget). From monthly data alone, it is physically indistinguishable from an unbroken $1/f$ river sampled with noisy lab/field visits. Both methods in `fgta_scaling` therefore **refuse to guess** a false break (`0.0%` false-break rate even with a `45%` measurement-noise trap), whereas weekly/daily data reveals concave breaks clearly.

---

## 4. Why Standard Tools Fail on Grab Data — and What `fgta_scaling` Uses Instead

- **Never interpolate missing grabs onto a regular calendar grid** just to run a standard FFT. Linear or spline interpolation creates fake smoothness between sparse visits, artificially inflating $\beta$ toward $2$ or creating fake high-frequency breaks.
- **Classic un-regularized Lomb–Scargle or binned periodograms** struggle when sampling gaps or switches occur (for example, quarterly visits switching to monthly visits) and often confuse real $1/f$ meandering with bilinear curvature.

`fgta_scaling`'s recommended workflow, [`estimate_scaling`](../src/fgta_scaling/workflow.py#L162-L258), runs **two complementary continuous-time methods** directly on your irregular timestamps:

1. **Primary Judge — `REML–Bochner GP` (`estimate_reml_bochner_gp`):**
   - Evaluates the exact statistical correlation implied by each candidate $1/f$ or bilinear curve directly at your real sampling dates, after mathematically factoring out seasonal cycles (`harmonics=2`), linear trends, and optional discharge covariates.
   - Explicitly separates **random visit-to-visit measurement error (`nugget_fraction`)** from genuine catchment memory, preventing lab noise or aliasing from falsely flattening $\beta$.
   - Uses Bayesian model comparison (`logBF > 2.0`) so it stays conservative when records are short (`< 10 yr`) or gapped, avoiding false break claims.
   - Setting **`robust=True`** shields against isolated flood spikes, sampling errors, or agricultural flush pulses without needing manual outlier deletion.
2. **Fast Sanity Check — `Regularized SF` (`estimate_regularized_sf`, `~0.25–0.55 s`):**
   - Bins all pairs of sample differences $(y(t_j) - y(t_i))^2$ across time lags (the second-order structure function) and inverts them back to the same continuous single or bilinear PSD family.
   - Takes under half a second and independently checks whether a convex rollover stands out clearly—except on very steep unbroken spectra ($\beta \gtrsim 1.5$), where finite record length causes empirical variograms to bend at large lags (which `estimate_scaling` automatically catches and warns about).

---

## 5. Practical How-To Recipes

### Recipe 1: Basic Irregular Water-Quality Series

Always convert timestamps to numeric **days** and **log-transform** right-skewed concentrations (use `np.log(c)` for strictly positive solutes, or `np.log1p(q)` for streamflow or intermittent zero-flow records).

```python
import numpy as np
import pandas as pd
from fgta_scaling import estimate_scaling

# Load CSV with columns ['date', 'conc_mgL']
df = pd.read_csv("nitrate_grabs.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["date", "conc_mgL"])
df = df[df["conc_mgL"] > 0]  # log requires strictly positive values

# Convert dates to elapsed days from first measurement
t_days = (df["date"] - df["date"].min()).dt.total_seconds().to_numpy() / 86400.0
y = np.log(df["conc_mgL"].to_numpy())

# Run primary REML-Bochner GP + Regularized SF cross-check
assessment = estimate_scaling(
    t_days,
    y,
    harmonics=2,       # remove annual + 6-month seasonal cycle
    include_trend=True,# factor out any overall multi-year linear drift
    robust=True,       # protect against flood/storm concentration spikes
)

print(assessment.summary())
```

### Recipe 2: Flow-Adjusted Water Quality (`fgta_stage1` Integration)

If concentration varies strongly with river discharge $Q$, pass matched daily/instantaneous flow through `fgta_stage1.flow_covariates` first so scaling is measured on flow-adjusted residuals:

```python
import fgta_stage1 as fg
from fgta_scaling import estimate_scaling

# q_matched: river discharge aligned to the same dates as t_days
cov = fg.flow_covariates(
    q_matched,
    times=t_days,
    log_transform=True,
    seasonal_interaction=False,  # set True if C-Q slope shifts by season
    harmonics=2,
)

assessment_flowadj = estimate_scaling(
    t_days,
    y,
    covariates=cov,
    robust=True,
)
print(assessment_flowadj.summary())
```

### Recipe 3: Saving Results cleanly for Batch Workflows

Every assessment and individual estimator result converts directly to JSON-safe Python dictionaries:

```python
import json

result_dict = assessment.to_dict()
with open("site_scaling.json", "w") as f:
    json.dump(result_dict, f, indent=2)
```

---

## 6. Reading the Output (`ScalingAssessment` Cheat Sheet)

Calling `print(assessment.summary())` prints four lines like this (real USGS Satilla River 4-day streamflow example):

```text
Primary     : reml_bochner_gp: convex (beta=0.88->2.85, P_b=0.17yr [resolvable], nugget=0.1%, logBF=27.64, 6.83s)
Cross-check : regularized_sf: convex (beta=0.84->2.46, P_b=0.17yr [resolvable], nugget=0.0%, deltaBIC=20.00, 0.41s)
Confidence  : high (agreement=True, beta_single_diff=+0.97)
```

*(Note: on Satilla 4-day, GP and SF agree strongly on `convex` scaling and break period `0.17 yr`, even though their single-slope fallback numbers differ; see below for how single vs. bilinear fields work.)*

### What Each Field Means

| Field / Metric | Plain-English Meaning | What to Look For |
|---|---|---|
| `selected_model` | `"single"`, `"convex"`, or `"concave"` from the primary GP estimator. | `"single"` means one $1/f^\beta$ law fits well; `"convex"` means flatter interannual variability and smoother short-term behavior. |
| `beta_single` | Best single overall $\beta$ slope if you force one straight line on log-log PSD. | Compare directly to published single-$\beta$ literature (e.g., $\sim 1.05$ for stream solutes). |
| `beta_low` | Interannual / slow-timescale slope (to the left of the break period $P_b$). | Tells you long-memory persistence over multiple years (equals `beta_single` if `"single"`). |
| `beta_high` | Short-term / high-frequency slope (to the right of $P_b$). | Captures smoothing over storms, weeks, or seasons (equals `beta_single` if `"single"`). |
| `period_break_yr` | Break period $P_b$ in **years** (multiply by `365.25` for days). | Example: `0.17 yr` $\approx 62\text{ days}$ (hydrograph/storm-recession timescale); `1.36 yr` $\approx 16\text{ months}$ (seasonal-to-annual storage). |
| `kozlowski_ratio` & `break_resolvable` | Whether $P_b$ is genuinely resolved by your record length $T$ and median visit spacing $\Delta t$. | Requires **both** at least 5 break cycles in the record ($T / P_b \ge 5$) and sampling much faster than $P_b$ ($f_b \le 0.4 f_{\text{Nyq}}$). If `False`, treat the exact $P_b$ number as approximate! |
| `nugget_fraction` | Share (`0.0` to `0.98`) of residual variance explained by uncorrelated visit-to-visit jitter + above-Nyquist aliasing. | Low (`< 0.15`) on clean sensor records; moderate/high (`0.20–0.45`) on discrete lab grabs like nitrate or dissolved ions. |
| `delta_evidence` | Laplace **log Bayes factor** ($\ln B_{10}$) favoring bilinear over single power law (GP selects bilinear when `> 2.0`). | Everyday odds scale: `logBF = 2.0` $\approx 7.4:1$ odds (moderate evidence), `3.0` $\approx 20:1$ (strong), `5.0` $\approx 148:1$ (decisive). |
| `confidence` & `notes` | Combined triage tier (`"high"`, `"moderate"`, `"low"`) plus plain-text warnings. | Read `notes` first whenever `confidence` is `"moderate"` or `"low"`. |

### Why GP $\hat{\beta}$ Can Look `0.15–0.30` Steeper Than Classical FFT/Welch or `Reg. SF`

When a grab-sampled water-quality series has `20%–40%` measurement/aliasing nugget (`nugget_fraction = 0.20–0.40`), `Regularized SF` and standard Welch FFTs often absorb part of that flat high-frequency floor into a slightly shallower effective slope (`~0.85–1.15`). `REML–Bochner GP` separates the flat nugget floor out so `beta_single` reflects the latent watershed curve underneath (`~1.15–1.40`), plus a modest `+0.08` to `+0.21` upward tendency on short finite spans. **Neither is "wrong"**—report both (`assessment.summary()` shows both side-by-side!), and watch how closely `Reg. SF` tracks classical un-nuggeted Welch slopes while GP isolates the intrinsic catchment scaling.

### How to Handle `confidence` & Disagreements (`notes`)

| Situation | How `fgta_scaling` Triage Responds | What You Should Do |
|---|---|---|
| GP & SF agree (`confidence="high"`) | Both models agree on `"single"` or `"convex"`, span $\ge 10\text{ yr}$, and slopes agree closely. | High confidence in both topology and $\beta$. |
| GP says `"single"` with $\beta \ge 1.45$, SF says `"convex"` | Flags `"moderate"` and explains that `Reg. SF` suffers `40%–58%` false convex breaks on steep unbroken records due to lag-edge rollover. | **Trust `REML–Bochner GP` (`single`).** |
| GP Gaussian vs. `robust=True` disagree (e.g., Loch Vale NO₃⁻ or biweekly Raccoon NO₃⁻) | Extreme snowmelt or storm pulses can pull Gaussian REML toward a single slope or sharpen short lags. | Run with **`robust=True`** and report both if snowmelt/flood spikes are physically meaningful vs. contamination. |
| Short record ($< 10\text{ yr}$) or `break_resolvable == False` | Downgrades confidence (`"moderate"` or `"low"`). | Report `beta_single` cleanly; treat bilinear breaks as exploratory until longer or higher-cadence sampling is available. |

---

## 7. Realistic Expectations & Real-World USGS Proof Points

### What Accuracy Can You Expect? (Verified Synthetic Benchmarks across 326 Series)

| Sampling Regime | Typical Unbroken `1/f` Error (GP RMSE) | False-Break Rate (Unbroken `1/f`, `β=1.0`) | Convex Break Detection Power (`0.4→1.8` / `0.8→2.2`) | Best Practice Tip |
|---|---:|---:|---:|---|
| **Short irregular (`4 yr`, `N = 48`)** | `0.301` | `0.0%` | `6.7%` (almost no power) | Use **`beta_single`** only; 4 years of monthly grabs is too short to detect a `1.5 yr` break. |
| **Gapped decadal (`10 yr`, `N ≈ 96`)** | `0.179` | `6.7%` | `46.7%–60.0%` (GP), `33.3%–86.7%` (SF) | Good slope precision; moderate power to catch strong convex bends. |
| **Cadence switch (`15 yr`, quarterly $\to$ monthly, `N ≈ 120`)** | `0.297` | `0.0%` | `73.3%` (GP), `80.0%` (SF) | Immune to spurious breaks caused purely by monitoring frequency changes! |
| **Long monthly (`30 yr`, `N ≈ 342`)** | `0.207` (`0.115` at `β=1.6`) | `0.0%` | **`100.0%`** (GP, `0.096–0.144` decades MAE) | Gold standard for multi-year/seasonal convex breaks (`P_b ≈ 1–3 yr`). |
| **Long monthly + `3%` storm spikes (`±4σ`)** | `0.084` (**with `robust=True`**) | `0.0%` | **`100.0%`** (**with `robust=True`**, vs. `80%` Gaussian) | Always set `robust=True` on flashy storm-driven water chemistry. |
| **4-day sub-monthly (`4 yr`, `N ≈ 352`)** | Very tight (`< 0.10` in daily comparison) | Calibrated | **`100%`** on real Satilla & Raccoon $Q$ breaks | Resolves **sub-annual storm breaks (`~20–90 d`)** cleanly in just 4 years! |

### Three Real USGS Case Studies

1. **Biscuit Brook, NY Chloride (`USGS-01434025`) — Classic $1/f$ Tracer**
   - *Published benchmark:* Shaw et al. (2008) found $\beta = 0.98 \pm 0.27$ (dealiased FFT, 95% CI) and $1.12 \pm 0.14$ (Welch) on 1995–2004 data; Kirchner & Neal (2013) established $\beta = 1.05 \pm 0.15$ across stream solutes globally.
   - *`fgta_scaling` results:* On 1995–2004 grabs, `Reg. SF` gave **`1.14`** (biweekly, $N=239$) and **`1.02`** (monthly, $N=114$); `REML–Bochner GP` isolated a `14%–28%` nugget and estimated **`1.30–1.39`**. Over the 30-year monthly record (`1993–2022`, $N=329$), GP converged to **`1.20`** (**`1.19`** after flow-adjusting with `flow_covariates`, which also pushed spurious break evidence down to `logBF = -0.34`), and `Reg. SF` gave **`1.03`**.
2. **Raccoon River, IA Nitrate UV Sensor (`USGS-05484500`, 2012–2024) — Sub-Annual Tile-Drainage Break**
   - *Published benchmark:* Zhang & Schilling (2005) found $\beta \approx 1.0$ on 1972–2000 grab nitrate and a convex streamflow break around `~18–45 days`.
   - *`fgta_scaling` results:* Continuous daily sensor records ($N=4{,}536$) show steep sub-annual persistence (`1.77` below 90 days) rolling over to `1.19` at multi-year scales. Subsampled once per month ($N=130$), **both** estimators recovered that exact convex break: GP found **`0.92 -> 2.28`** breaking at **`1.36 yr`** (`logBF = 2.07`), and `Reg. SF` found **`0.69 -> 1.70`** at **`1.44 yr`** (`deltaBIC/2 = 4.61`). On 4-day discharge ($N=353$, 4 yr), both placed the storm-to-baseflow break right at **`54–62 days`** (`GP: 1.07 -> 2.35`, `SF: 1.05 -> 2.04`).
3. **Satilla River, GA Streamflow (`USGS-02228000`) — Catching Sub-Annual "Black to White" Rollover**
   - *Published benchmark:* Tu et al. (2023) classified Satilla River as **Black daily ($\beta > 2.5$)** rolling over to **White annual ($[-0.5, 0.5]$)**; full 30-year daily FFT confirms `<90 d` slope `3.02` vs. annual slope `0.18`.
   - *`fgta_scaling` results:* On monthly samples ($N=338$, 30 yr), GP detected a macro rollover **`0.53 -> 1.97`** at `1.07 yr`. With the same budget of points ($N=352$) spaced every **4 days** over 4 years, `REML–Bochner GP` pinpointed **`0.88 -> 2.85`** at **`64 days`** (`logBF = 27.64`, `resolvable=True`) and `Reg. SF` pinpointed **`0.84 -> 2.46`** at **`62 days`** (`deltaBIC/2 = 20.00`).

---

## 8. Frequently Asked Questions

- **Should I log-transform concentration and flow?**
  Yes, almost always. Water-quality concentrations and river discharge span orders of magnitude and are strongly right-skewed; scaling exponents on `np.log(C)` (or `np.log1p(Q)` when zeros occur) match standard $C\text{–}Q$ hydrology literature and keep REML residuals far closer to Gaussian. For bounded/near-normal quantities (like temperature or pH), keep raw units.
- **How do I handle missing values (`NaN`), same-day field duplicates, or unsorted dates?**
  Drop `NaN`/infinite rows first (`times`, `y`, and any `covariates` must be finite and aligned). You do **not** need to remove same-day field duplicates or sort timestamps yourself—`fgta_scaling` sorts automatically and handles duplicate timestamps cleanly in both REML and structure-function steps.
- **What about censored values (`< Detection Limit`)?**
  `fgta_scaling` expects continuous finite numbers. If `< 5%–10%` of samples are below a single fixed detection limit, substituting $\text{DL}/2$ (before `np.log`) works well as exploratory input; heavy multi-DL censoring (>20%) creates artificial flat plateaus at low concentration and will flatten high-frequency scaling toward `0` (censoring-aware likelihoods are planned for later FGTA stages).
- **When should I turn `robust=True` on vs. off?**
  Keep **`robust=True`** on by default for storm-responsive constituents (`NO₃⁻`, turbidity, sediment, phosphorus, unregulated flow). Turn `robust=False` when comparing against strictly Gaussian benchmarks or when processing already well-behaved temperature/piezometric time series to save ~3× runtime.
- **What units must `times` use?**
  **Days** (matching `period=365.25`). If you accidentally pass years instead of days without updating `period=1.0`, harmonic removal (`harmonics=2`) and default frequency cutoffs (`f_cut_day=0.5`) will be wrong!
