# FGTA Stage 2 Design Note: Unified Irregular-Grid Fractal Hydrologic Interferometer

**Status:** Draft for Review (Pre-Implementation Gate per [fgta_end_to_end_plan_v5.md §4](file:///home/antigravity/LukeAFullard/FractalGTA/docs/fgta_end_to_end_plan_v5.md#L299-L338))
**Prerequisite Gates:**
- **Stage 0 & Stage 1 (v5.5 / A19):** COMPLETE (PR #1: `v5.3-stage0-stage1` $\to$ `main`).
- **Stage 2 Entry Gate (Amendment A7):** **PASSED** on Round 2 real-world USGS validation (**10/128 pairwise GO** + **5 multi-band MIMO GO** *after* Stage 1 A16 nonlinear & antecedent flow adjustment).
**Scope:** Closes all four Stage 2 redesign requirements (§4 items 1–4) plus the §4.5 (A8) continuous-reference extension and Round 2 MIMO extension before any code is written in `src/fgta_stage2/`.

---

## 1. Empirical Anchor: What Round 1 & Round 2 Real-World USGS Pilots Proved

Before specifying equations, Stage 2's architecture is anchored directly to the real-world coherence structure measured by [a7_coherence.py](file:///home/antigravity/LukeAFullard/FractalGTA/benchmarks/a7_coherence.py) across 40-year USGS records after Stage 1 A16 flow adjustment (`log Q`, nonlinear `(log Q)^2`, season interactions, and 7d/30d/90d/365d causal antecedent flow):

* **Round 1 Negative Control & Positive Control** ([a7_coherence_summary_usgs.csv](file:///home/antigravity/LukeAFullard/FractalGTA/benchmarks/results/a7_coherence_summary_usgs.csv)):
  * Raw `Cl vs log Q` hit $r = 0.81\text{--}0.86$ (`-40%` $T_{\text{detect}}$); Stage 1 A16 flow adjustment collapsed residual coherence with $\log Q$ to noise ($0.15\text{--}0.25$).
  * Distant Chesapeake basins ($50\text{--}250\text{ km}$) and road-salt-contaminated `Cl` produced **0/10** flow-adjusted GO pairs.
* **Round 2 Discovery Pilot — Same-Site Geogenic/Storage-Age Tracers, Same-River BACTI & MIMO** ([a7_round2_pairwise_summary.csv](file:///home/antigravity/LukeAFullard/FractalGTA/benchmarks/results/a7_round2_pairwise_summary.csv), [a7_round2_mimo_summary.csv](file:///home/antigravity/LukeAFullard/FractalGTA/benchmarks/results/a7_round2_mimo_summary.csv)):
  * **10/128 Pairwise A7 GO** (7 `GO_MODEL_1A` + 3 `GO_MODEL_1B_FORCED_REF`) and **5 robust multi-band MIMO GO** hits *(excluding `illinois_vc__DOC` over 21.9 yr, where `multiyear` had null ceiling $r_{\text{null}} = 0.98$ and all 3 shorter bands were null)*.

### Table 1.1 — Core Round 2 Real-World Benchmark Targets (Post-A16 Flow Adjustment)

| Target & Reference(s) | Overlap ($N_Y, N_R$) | Stage 1 $\hat\beta_Y, \hat\beta_R$ ($\hat f_R$) | Band Coherence ($60\text{--}240\text{d} \to \text{ann} \to \text{interann} \to 4\text{--}10\text{yr}$) | Group Delay $\hat\tau_g$ | Ref Trend `p_tail` | A7 Regime & Implied $\Delta T_{\text{detect}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`miss_thebes__SO4` vs `SC`** | 40.9 yr (380, 368) | 1.19, 0.71 (0.00) | **0.54 → 0.77 → 0.65 → 0.81** (4/4 $p=0.005$) | $+3\text{ to }+248\text{ d}$ | 0.142 | **Model 1A** (`-44.4%`) |
| **`delaware_trenton__SO4` vs `Ca`** | 40.6 yr (379, 379) | 0.64, 0.02 (1.00\*) | **0.55 → 0.61 → 0.59 → 0.80** (4/4 $p=0.005$) | $-1\text{ to }+15\text{ d}$ | 0.930 | **Model 1A** (`-35.7%`) |
| **`delaware_trenton__SO4` vs `Mg`** | 40.6 yr (379, 379) | 0.64, 0.02 (1.00\*) | **0.55 → 0.60 → 0.56 → 0.78** (4/4 $p=0.005$) | $-2\text{ to }+23\text{ d}$ | 0.523 | **Model 1A** (`-32.6%`) |
| **`susq_harrisburg__TN` vs `SC`** | 36.7 yr (367, 374) | 0.61, 0.85 (0.75) | 0.17 → 0.44 → **0.75** ($p=0.005$) → 0.23 | **$+87.3\text{ d}$** (interann) | 0.540 | **Model 1A** (`-29.0%`) |
| **`miss_thebes__SO4` vs `Alk`** | 16.5 yr (380, 120) | 1.19, 2.32 | 0.17 → 0.25 → **0.75** ($p=0.005$) → 0.46 | $-102\text{ d}$ (interann) | 0.964 | **Model 1A** (`-36.5%`, async $N_R=120$) |
| **`delaware_trenton__NO3` vs `Ca`** | 40.3 yr (379, 379) | 0.51, 0.02 (1.00\*) | **0.33 → 0.43 → 0.55 → 0.71** (4/4 $p\le 0.035$) | $+2\text{ to }+10\text{ d}$ | 0.930 | **Model 1A** (`-24.3%`) |
| **`delaware_trenton__NO3` vs `SC`** | 40.3 yr (379, 380) | 0.51, 0.44 | **0.54 → 0.57 → 0.59 → 0.72** (4/4 $p\le 0.010$) | $+20\text{ to }+120\text{ d}$ | **0.002** | **Model 1B (forced `SC`)** (`-25.6%`) |
| **`miss_thebes__SO4` vs `Mg`** | 40.9 yr (380, 380) | 1.19, 0.68 | **0.56 → 0.71 → 0.56** (3/4 $p=0.005$) → 0.60 | $+8.4\text{ d}$ (ann) | **0.027** | **Model 1B (forced `Mg`)** (`-32.0%`) |
| **MIMO `delaware_trenton__NO3`** vs `[SC, Ca, Cl]` | 40.3 yr ($N_Y=379$) | 0.51 | $R_{\text{ex}}$: **0.60 → 0.58 → 0.70 → 0.82** (4/4 $p\le 0.010$) | — | mixed (Ca unforced; SC/Cl forced) | **Mixed MIMO** (`0.72 → 0.82`, `-35.8%`) |
| **MIMO `delaware_trenton__SO4`** vs `[Ca, Mg, SC]` | 40.6 yr ($N_Y=379$) | 0.64 | $R_{\text{ex}}$: **0.66 → 0.67 → 0.53 → 0.77** (4/4 $p\le 0.030$) | — | mixed (Ca/Mg unforced) | **Mixed MIMO** (`-31.4%`) |
| **MIMO `susq_harrisburg__TN`** vs `[SC, Danville_TN, SSC]` | 24.6 yr ($N_Y=367$) | 0.61 | $R_{\text{ex}}$: **0.56 → 0.69 → 0.74** (3/4 $p\le 0.015$) | — | mixed (SC unforced; Danville forced) | **Hybrid Geogenic+BACTI MIMO** (`-28.3%`) |
| **MIMO `miss_thebes__TN`** vs `[Ca, SiO2, SC]` | 40.9 yr ($N_Y=375$) | 0.59 | $R_{\text{ex}}$: **0.57 → 0.47 → 0.53 → 0.71** (4/4 $p\le 0.050$) | — | unforced | **Model 1A MIMO** (`0.67 NO_GO → 0.71 GO`, `-25.3%`) |

*\*Crucial empirical finding:* Univariate Stage 1 MLE hit the white-noise boundary $\hat f_R = 1.0, \hat\beta_R = 0.02$ on `delaware_trenton__Ca` and `Mg` because high-frequency analytical/storm variance masked their multi-year $1/f^{\beta_C}$ storage component. Cross-spectral pairing with `SO4` and `NO3` averaged out independent white noise and exposed $r = 0.71\text{--}0.80$ ($p = 0.005$) multi-year coherence!

### Five Architectural Mandates Dictated by Real River Data

1. **Frequency-dependent coherence & joint borrowing of strength:** Proportional intrinsic coregionalization (forcing a single $\beta_C = \beta_V$ with constant coherence across frequency) is falsified by `delaware_trenton__NO3_vs_Ca` ($0.33 \to 0.71$) and `miss_thebes__SO4_vs_SC` ($\hat\beta_Y = 1.19 > \hat\beta_R = 0.71$). The joint likelihood must allow distinct shared ($\beta_C$) and idiosyncratic ($\beta_{V,Y}$) scaling exponents plus independent nuggets, and must optimize **jointly** so cross-series covariance lifts noisy references (`Ca`, `Mg`) off the univariate $f_R = 1$ boundary.
2. **Non-zero causal transit-time lags ($\mu_\tau \in [0, 180]\text{ d}$):** Real pairs exhibit both near-zero lags (`SO4 vs Ca/Mg`: $0\text{--}20\text{ d}$) and multi-month storage/routing lags (`susq_harrisburg__TN_vs_SC`: $+87.3\text{ d}$; `delaware_trenton__NO3_vs_SC`: $+20\text{ to }+120\text{ d}$).
3. **Three distinct reference-forcing regimes (not two!):** Real forced references split into two fundamentally different physical cases:
   * **Shared-pathway forcing (`Model 1B-Shared`):** e.g., upstream BACTI gauge (`susq_danville__TN`) or climate-driven discharge trend (§4.5 A8), where $\theta_R$ physically propagates into $Y$ via $\mathcal{H}_\psi$ and the estimand is the differential trend $\theta_{\text{extra}} = \theta_Y - \gamma\theta_R$.
   * **Idiosyncratic reference contamination (`Model 1B-Decoupled` / SUR):** e.g., road-salt-trending `SC` or `Cl` paired with `NO3` (`delaware_trenton__NO3_vs_SC`, `ref_p = 0.002`), where `SC` and `NO3` share baseflow storage noise $U(t)$ but road salt does **not** drive `NO3`. Naively applying Model 1A injects a spurious bias $-\hat\gamma\theta_R$ into $\hat\theta_Y$; naively applying Model 1B-Shared mislabels road salt as a negative differential `NO3` trend!
4. **Same-bottle high-frequency noise guard ($r_\epsilon$):** Same-site grab solutes are analyzed from the **same water bottle** on the same date $t_i$. Without an explicit lag-0 nugget cross-correlation parameter $r_\epsilon \in (-1, 1)$ on $\mathbb{I}(t_{Y,i} = t_{R,j})$, short-scale storm-event correlation can trick a model into estimating a spurious multi-year gain $\hat\gamma \neq 0$ (the exact high-to-low frequency transfer failure flagged in Plan §4 item 4).
5. **Asynchronous irregular grids & Mixed-Status MIMO ($P = 1\text{--}3$):** Different sample counts/spans (`SO4` $N=380$ vs `Alk` $N=120$; `Harrisburg` 36.7 yr vs `Danville` 24.6 yr) and mixed unforced + forced references (`[SC, Ca, Cl]`) must be handled natively without interpolation or binning.

---

## 2. Mathematical Specification (Closing Plan §4 Items 1 & 3)

### 2.1 Bounded Causal Transit-Time Transfer Operator $\mathcal{H}_\psi$

We replace v3's diluted statistical smoother $\mathbf{A}\tilde{\mathbf{s}}_R$ and unbounded fractional integration ($\propto t^{\Delta d}$ on a step) with a **signed-gain, unit-normalized causal Gamma/Erlang transit-time convolution operator**:

$$\mathcal{H}_\psi = \gamma\,\bar{\mathcal{H}}_{\mu_\tau, k}, \qquad \big(\bar{\mathcal{H}}_{\mu_\tau, k} f\big)(t) = \int_0^\infty h_{\mu_\tau, k}(\tau)\, f(t - \tau)\, d\tau,$$

where:
* $\gamma \in \mathbb{R}$ is the dimensionless log–log transfer elasticity ($\partial \log C_Y / \partial \log C_R$, signed to allow dilution or co-mobilization),
* $h_{\mu_\tau, k}(\tau) = \dfrac{(k/\mu_\tau)^k}{\Gamma(k)}\,\tau^{k-1}\exp(-k\tau/\mu_\tau) \ge 0$ for $\tau > 0$ satisfies $\int_0^\infty h_{\mu_\tau, k}(\tau)\,d\tau = 1$, mean transit lag $\mu_\tau \ge 0$, and dispersion shape $k > 0$ (default fixed $k = 2$ Erlang-2 dispersion, with optional $k \in \{1, 2, 4\}$ discrete model check; as $\mu_\tau \to 0^+$, $h_{\mu_\tau, k} \to \delta(\tau)$ smoothly recovers zero-lag synchronous transfer).

**Exact Deterministic Forcing Properties:**
1. **Strictly Bounded Step Breakthrough (No $t^{\Delta d}$ Divergence):** For a continuous step $s_{\text{step}}(t; t_0) = \mathbb{I}(t \ge t_0)$,
   $$\big(\bar{\mathcal{H}}_{\mu_\tau, k} s_{\text{step}}\big)(t; t_0) = P\!\left(k,\, \frac{k\,(t - t_0)_+}{\mu_\tau}\right) \in [0, 1],$$
   where $P(k, x)$ is the regularized lower incomplete gamma function (`scipy.special.gammainc`). It is strictly monotone in $[0, 1]$, physically matches a catchment breakthrough curve, and converges uniformly to $\mathbb{I}(t \ge t_0)$ as $\mu_\tau \to 0^+$.
2. **Exact Contrast Invariance on Linear Ramps:** For a continuous ramp $s_{\text{ramp}}(t) = (t - t_{\text{ref}})/T$,
   $$\big(\bar{\mathcal{H}}_{\mu_\tau, k} s_{\text{ramp}}\big)(t) = s_{\text{ramp}}(t) - \frac{\mu_\tau}{T}.$$
   Because $\mathbf{1} \in \operatorname{col}(\mathbf{X}_{0,Y})$ and $\mathbf{Q}_{0,Y}^T \mathbf{1} = \mathbf{0}$, the lag offset $-\mu_\tau/T$ is **annihilated identically** in contrast space:
   $$\mathbf{Q}_{0,Y}^T\big[\mathcal{H}_\psi s_{\text{ramp}}\big](\mathbf{t}_Y) = \gamma\,\tilde{\mathbf{s}}_{0,Y}^{\text{ramp}}.$$
   *(For truncated piecewise-linear ramps starting at a known date $t_0$, $\bar{\mathcal{H}}_{\mu_\tau, k}[(t - t_0)_+/T]$ has an exact closed-form Gamma-CDF integral that stays smoothly rounded around $t_0$ and linear for $t - t_0 \gg \mu_\tau$.)*

---

### 2.2 Exact CND-Preserving Intrinsic Cross-Variogram (Tier 1 Engine)

To unify Stage 2 directly inside Stage 1's decoupled intrinsic family ([variograms.py](file:///home/antigravity/LukeAFullard/FractalGTA/src/fgta_stage1/variograms.py)), let $U(t)$ be a continuous-time zero-mean IRF-0 with Stage 1's exact normalized decoupled Box–Cox semi-variogram:

$$\bar\gamma(\Delta; \beta, \alpha_f, \tau_0) \equiv \frac{\gamma(\Delta; \beta, \alpha_f, \tau_0)}{\gamma(\Delta_{\text{ref}}; \beta, \alpha_f, \tau_0)}, \qquad (\beta, \alpha_f) \in \mathcal{D}_{\text{CND}}, \quad \Delta_{\text{ref}} = 30\text{ d}.$$

Using the exact IRF-0 limit $C_U(\Delta) = C_0 - \bar\gamma_U(\Delta)$ ($C_0 \to \infty$) and the normalization $\int_0^\infty h(\tau)\,d\tau = 1$, all $C_0\mathbf{1}\mathbf{1}^T$ terms are annihilated identically by per-series zero-sum contrasts $\mathbf{Q}_{0,R}^T \mathbf{1} = \mathbf{0}$ and $\mathbf{Q}_{0,Y}^T \mathbf{1} = \mathbf{0}$. Because $h_{\mu_\tau, k}(\tau)$ decays exponentially while $\bar\gamma_U(\Delta) = O(\Delta^{\beta-1})$ grows at most quadratically for $\beta \in (0, 3)$, all filtered variogram integrals converge absolutely across the entire Stage 1 domain $\beta \in (0, 3)$:

$$\begin{aligned}
\Gamma_{UU}(t_i, t_j) &= \bar\gamma_U(|t_i - t_j|), \\
\Gamma_{HU,U}(t_i, t_j; \psi) &= \int_0^\infty h_{\mu_\tau, k}(\tau)\, \bar\gamma_U(|t_i - \tau - t_j|)\, d\tau, \\
\Gamma_{HU,HU}(t_i, t_j; \psi) &= \int_0^\infty\!\!\int_0^\infty h_{\mu_\tau, k}(\tau_1)\,h_{\mu_\tau, k}(\tau_2)\,\bar\gamma_U(|t_i - t_j - (\tau_1 - \tau_2)|)\, d\tau_1\,d\tau_2.
\end{aligned}$$

> [!IMPORTANT]
> **Theorem 2.1 (Exact Machine-Precision PSD & $O(L)$ Evaluation via Uniform Causal Quadrature):**
> Discretize $h_{\mu_\tau, k}(\tau)$ on $L$ uniform midpoint nodes $\tau_\ell = (\ell - \tfrac{1}{2})\Delta_\tau$ ($\ell = 1, \dots, L$, covering $[0, \mu_\tau + 6\sigma_\tau]$ capturing $>99.9\%$ mass; default $L = 16$ when $\mu_\tau > 0$ and $L = 1$ when $\mu_\tau = 0$) with strictly positive normalized weights $w_\ell = h_{\mu_\tau, k}(\tau_\ell) / \sum_{j=1}^L h_{\mu_\tau, k}(\tau_j) > 0$, $\sum_{\ell=1}^L w_\ell = 1$. Define the discrete causal operator $(\tilde{\mathcal{H}} U)(t) = \sum_{\ell=1}^L w_\ell\, U(t - \tau_\ell)$. Then:
> 1. **Guaranteed Exact PSD on Any Asynchronous Grid:** Letting $\mathbf{t}_{\text{aug}} = [\mathbf{t}_R;\, \mathbf{t}_Y - \tau_1;\, \dots;\, \mathbf{t}_Y - \tau_L]$ and $\mathbf{W} = \operatorname{diag}(\mathbf{Q}_{0,R},\, \mathbf{w} \otimes \mathbf{Q}_{0,Y})$, every column of $\mathbf{W}$ sums to zero ($\mathbf{1}^T\mathbf{W} = \mathbf{0}^T$), so the projected joint covariance block
>    $$\mathbf{K}_U^{\text{joint}}(\psi) = \begin{pmatrix} -\mathbf{Q}_{0,R}^T \mathbf{\Gamma}_{UU} \mathbf{Q}_{0,R} & -\mathbf{Q}_{0,R}^T \tilde{\mathbf{\Gamma}}_{U,HU} \mathbf{Q}_{0,Y} \\ -\mathbf{Q}_{0,Y}^T \tilde{\mathbf{\Gamma}}_{HU,U} \mathbf{Q}_{0,R} & -\mathbf{Q}_{0,Y}^T \tilde{\mathbf{\Gamma}}_{HU,HU} \mathbf{Q}_{0,Y} \end{pmatrix} = \mathbf{W}^T\big(-\mathbf{\Gamma}_U(\mathbf{t}_{\text{aug}}, \mathbf{t}_{\text{aug}})\big)\mathbf{W} \succeq \mathbf{0}$$
>    is **strictly positive semi-definite to machine precision** for every $(\beta_C, \alpha_{f,C}) \in \mathcal{D}_{\text{CND}}$, every $\tau_0 > 0$, every $\mu_\tau \ge 0$, and arbitrary $(\mathbf{t}_Y \neq \mathbf{t}_R)$—no numerical PSD violation is mathematically possible at finite $L$.
> 2. **$O(L)$ Auto-Block Cost (Not $O(L^2)$):** Because the uniform nodes satisfy $\tau_\ell - \tau_m = d\,\Delta_\tau$ for $d \in \{-(L-1), \dots, L-1\}$, letting $a_d = \sum_{\ell - m = d} w_\ell w_m$ (`np.correlate(w, w, mode='full')`), the filtered target auto-variogram reduces from $L^2$ to **$L$ unique shifted-lag evaluations**:
>    $$\big[\tilde{\mathbf{\Gamma}}_{HU,HU}\big]_{ij} = a_0\,\bar\gamma_U(|t_i - t_j|) + \sum_{d=1}^{L-1} a_d\,\Big[\bar\gamma_U(|t_i - t_j - d\Delta_\tau|) + \bar\gamma_U(|t_i - t_j + d\Delta_\tau|)\Big].$$

*Note on negative apparent group delays:* When a target leads a reference (or bidirectional mixing occurs, e.g. `miss_thebes__SO4_vs_Alk` $-102\text{ d}$), we preserve strict causality by keeping $\mu_\tau \ge 0$ and offering an explicit discrete direction check (`R -> Y` causal vs `Y -> R` / zero-lag) rather than non-causal acausal filtering.

---

### 2.3 Pairwise (`S2-P`) & MIMO Factor-Model (`S2-MIMO-FM`) Covariance Coupling

**Explicit Design Decision (Plan §4 Item 1):** *Does the stochastic cross-covariance $\mathbf{\Omega}_{YR}(\psi)$ share the same physical operator $\mathcal{H}_\psi$ as the deterministic transfer in Model 1B-Shared, or is it parameterized separately?*
**Answer: Shared ($\mathcal{H}_\psi^{\text{cov}} \equiv \mathcal{H}_\psi^{\text{mean}}$) in Model 1B-Shared, guarded by an explicit same-bottle nugget correlation $r_\epsilon$.**
* *Why shared:* On a linear ramp, $\theta_{\text{extra}} + \gamma_{\text{mean}}\theta_R = \theta_Y$ is mathematically unidentifiable unless $\gamma_{\text{mean}} = \gamma_{\text{cov}} = \gamma$. Physically, a catchment storage-pathway perturbation propagates at the same elasticity $\gamma$ and transit-time distribution $\bar{\mathcal{H}}_{\mu_\tau, k}$ whether driven by multi-year stochastic climate variability or a deterministic forcing $\theta_R s_R$.
* *Why $r_\epsilon$ is required:* To prevent same-bottle high-frequency storm correlation from corrupting $\hat\gamma$, we include a separate exact-coincidence nugget correlation $r_\epsilon \in (-1, 1)$ acting solely on $\mathbf{I}_{YR}$ where $[I_{YR}]_{ij} = \mathbb{I}(t_{Y,i} = t_{R,j})$.

#### A. Pairwise Latent-Denoised Transfer Model (`S2-P`, $P = 1$)
$$e_R(t) = \sigma_R\big[U(t) + \sqrt{\rho_R}\,\epsilon_R(t)\big], \qquad e_Y(t) = \gamma\,\sigma_R\,(\tilde{\mathcal{H}}_{\mu_\tau, k} U)(t) + \sigma_{V,Y}\big[V_Y(t) + \sqrt{\rho_Y}\,\epsilon_Y(t)\big],$$
with $\operatorname{Cov}(\epsilon_Y(t_i), \epsilon_R(t_j)) = r_\epsilon\,\mathbb{I}(t_i = t_j)$, $U \sim \text{IRF-0}(\beta_C, \alpha_{f,C}, \tau_0)$, and independent idiosyncratic $V_Y \sim \text{IRF-0}(\beta_{V,Y}, \alpha_{f,V,Y}, \tau_0)$. Factoring out the overall scale $\sigma^2 \equiv \sigma_{V,Y}^2$ with dimensionless variance ratio $\lambda_R = \sigma_R^2 / \sigma_{V,Y}^2 > 0$, the exact dimensionless joint contrast covariance $\tilde{\mathbf{\Sigma}}_0(\boldsymbol{\nu}) = \mathbf{\Sigma}_0 / \sigma^2$ is:

$$\tilde{\mathbf{\Sigma}}_0(\boldsymbol{\nu}) = \begin{pmatrix} \lambda_R\big(\mathbf{K}_{UU} + \rho_R \mathbf{I}_{m_R}\big) & \gamma\lambda_R\,\mathbf{K}_{U,HU} + r_\epsilon\sqrt{\lambda_R\rho_R\rho_Y}\,\mathbf{Q}_{0,R}^T\mathbf{I}_{RY}\mathbf{Q}_{0,Y} \\ \gamma\lambda_R\,\mathbf{K}_{HU,U} + r_\epsilon\sqrt{\lambda_R\rho_R\rho_Y}\,\mathbf{Q}_{0,Y}^T\mathbf{I}_{YR}\mathbf{Q}_{0,R} & \gamma^2\lambda_R\,\mathbf{K}_{HU,HU} + \mathbf{K}_{VV} + \rho_Y \mathbf{I}_{m_Y} \end{pmatrix}.$$

**Properties of `S2-P`:**
1. **Strict positive-definiteness** whenever $\lambda_R, \rho_R, \rho_Y > 0$ and $|r_\epsilon| < 1$ (sum of PSD $\mathbf{K}_U^{\text{joint}}$ + PD $\mathbf{K}_{VV}$ + PD $2\times 2$-Kronecker nugget block).
2. **Exact Stage 1 collapse:** As $\gamma \to 0, r_\epsilon \to 0$, $\tilde{\mathbf{\Sigma}}_0$ becomes block-diagonal and $Y$'s marginal likelihood reduces **identically** to Stage 1's univariate likelihood.
3. **White-noise errors-in-variables correction:** Because $\rho_R \mathbf{I}_{m_R}$ is separated from $\mathbf{K}_{UU}$, $\hat\gamma$ estimates the **unattenuated** transfer on latent $U$, lifting references like `delaware_trenton__Ca/Mg` off the univariate $f_R = 1$ boundary.
4. **Honest Common-Mode Dilution Analysis (when $R$ contains unshared correlated noise $V_R$):** If true $e_R = \sigma_U U + \sigma_{V,R} V_R + \sigma_{\epsilon,R}\epsilon_R$ with $\beta_{V,R} = \beta_C$, bivariate second-order statistics cannot separate $\sigma_{V,R}$ from $\sigma_U$ (3 observables, 4 unknowns). Under `S2-P`, $\hat\gamma \approx \kappa_R \gamma_{\text{true}}$ where $\kappa_R = \sigma_U^2 / (\sigma_U^2 + \sigma_{V,R}^2) \le 1$, producing:
   * **Model 1A ($\theta_R \equiv 0$):** $\operatorname{bias}(\hat\theta_Y) = \mathbf{0}$ identically (zero bias even when $\kappa_R < 1$).
   * **Model 1B-Shared ($\theta_R \neq 0$):** Exact common-mode dilution bias
     $$\operatorname{bias}(\hat\theta_{\text{extra}}) = (1 - \kappa_R)\,\gamma_{\text{true}}\,\theta_R.$$
   This gives an exact, falsifiable formula for the Plan §4 item 2 dilution gate ($|\text{bias}(\hat\theta_{\text{extra}})| < 0.1\,\text{SE}$) and directly motivates MIMO factor identification below! *(For Model 1A pairs like `miss_thebes__SO4_vs_SC` where $\hat\beta_Y > \hat\beta_R$, we also test an optional `S2-P-2scale` variant adding a fast-scale reference component $V_R$ constrained to $\beta_{V,R} \le \beta_C - 0.25$ so no $\beta_{V,R} = \beta_C$ ridge exists.)*

#### B. Parsimonious MIMO Shared-Storage Factor Model (`S2-MIMO-FM`, $P \in \{2, 3\}$)
For $P$ references $R_1, \dots, R_P$ (e.g., `[Ca, Mg, SC]`, `[SC, Ca, Cl]`, or `[SC, susq_danville__TN, SSC]`), an unrestricted $(P+1)\times(P+1)$ coregionalization model explodes to $>30$ parameters. Instead, we use a **$K$-factor continuous-time intrinsic factor model** (default $K = 1$ shared storage mode $U(t)$, extensible to $K = 2$):

$$\begin{aligned}
e_{R_p}(t) &= \ell_p\, U(t) + \sigma_{V,p}\big[V_{R_p}(t) + \sqrt{\rho_{R_p}}\,\epsilon_{R_p}(t)\big], \qquad p = 1, \dots, P, \\
e_Y(t) &= \gamma_U\, (\tilde{\mathcal{H}}_{\mu_\tau, k} U)(t) + \sigma_{V,Y}\big[V_Y(t) + \sqrt{\rho_Y}\,\epsilon_Y(t)\big],
\end{aligned}$$
fixing the scale of $U$ by $\ell_1 = \sigma_{U,1} > 0$ (or unit variance $\operatorname{Var}(U) = 1$ with $\ell_1 > 0$ for sign identification) and adding optional same-bottle nugget correlations among coincident channels via a small Cholesky correlation factor $\mathbf{L}_\epsilon$.

> [!TIP]
> **Theorem 2.2 ($P \ge 2$ MIMO Factor Identification Breaks Errors-in-Variables Dilution):**
> With $P \ge 2$ references loading onto a shared latent storage mode $U(t)$ with mutually independent idiosyncratic correlated errors $V_{R_1} \perp V_{R_2} \perp V_Y$, the three cross-covariances $(c_{12} = \ell_1\ell_2,\; c_{1Y} = \ell_1\gamma_U,\; c_{2Y} = \ell_2\gamma_U)$ uniquely identify **all** latent loadings and idiosyncratic variances:
> $$\ell_1^2 = \frac{c_{12}\,c_{1Y}}{c_{2Y}}, \qquad \ell_2^2 = \frac{c_{12}\,c_{2Y}}{c_{1Y}}, \qquad \gamma_U^2 = \frac{c_{1Y}\,c_{2Y}}{c_{12}}, \qquad \gamma_{Y|U_1} = \frac{\gamma_U}{\ell_1} = \frac{c_{2Y}}{c_{12}},$$
> **even when $\beta_C = \beta_{V,1} = \beta_{V,2} = \beta_{V,Y}$!** Thus MIMO (`Ca + Mg + SC` or `Ca + SiO2 + SC`) not only increases coherence ($R_{\text{ex}}: 0.67 \to 0.71$ and $0.72 \to 0.82$), it mathematically eliminates the pairwise errors-in-variables dilution bias in Model 1B-Shared while requiring only $d_\nu \approx 12\text{--}15$ parameters for $P=3, K=1$.

---

### 2.4 Space-Consistent Contrast Projection, Exact Mean Equations & SUR Boundary

Every series $j \in \{R_1, \dots, R_P, Y\}$ retains its own Stage 1 nuisance design $\mathbf{X}_{0,j}$ (intercept, 2-harmonic seasonality, Stage 1 A16 nonlinear + antecedent $\log Q$ covariates at timestamps $\mathbf{t}_j$) and exact compact Householder WY contrast space $\mathbf{Q}_{0,j}$ (`build_contrast_space` from [reml.py](file:///home/antigravity/LukeAFullard/FractalGTA/src/fgta_stage1/reml.py#L112-L143)). Stack $\mathbf{z}_0 = [\mathbf{z}_{0,R};\, \mathbf{z}_{0,Y}] \in \mathbb{R}^{m_R + m_Y}$ where $\mathbf{z}_{0,j} = \mathbf{Q}_{0,j}^T \mathbf{y}_j$.

We define **three clean, mutually explicit mean models** (generalizing seamlessly to Mixed-Status MIMO where each reference channel $p$ is tagged as `unforced`, `shared_forced`, or `idiosyncratic_forced`):

| Model | Reference Mean $\boldsymbol{\mu}_{0,R}$ | Target Mean $\boldsymbol{\mu}_{0,Y}$ | Primary Estimand | When Valid (A7 Pre-Flight) | Variance Reduction vs. Stage 1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1A (Unforced Ref)** | $\mathbf{0}$ (asserted $\theta_R \equiv 0$) | $\theta_Y\,\tilde{\mathbf{s}}_{0,Y}$ | Absolute $\theta_Y$ | A7 `ref_p > 0.10` + domain confirmation of no reference forcing (e.g., `Ca`, `Mg`, `Alk`, unforced `SC`) | **Full Schur reduction:** $(1 - r_{\text{eff}}^2)$ |
| **1B-Shared (BACTI / Shared-Pathway)** | $\theta_R\,\tilde{\mathbf{s}}_{0,R}$ | $\theta_{\text{extra}}\,\tilde{\mathbf{s}}_{0,Y} + \theta_R\,\mathbf{Q}_{0,Y}^T[\mathcal{H}_\psi s_R](\mathbf{t}_Y)$ | Differential $\theta_{\text{extra}} = \theta_Y - \gamma\theta_R$ *(and $\theta_R$)* | Reference trend physically propagates into $Y$ (upstream gauge BACTI, climate-driven flow 1B-F) | **Full Schur reduction** on $\theta_{\text{extra}}$ plus joint-Fisher term $+\theta_R^2\operatorname{Var}(\hat\gamma)$ |
| **1B-Decoupled (Contaminated Ref / SUR)** | $\theta_R\,\tilde{\mathbf{s}}_{0,R}$ | $\theta_Y\,\tilde{\mathbf{s}}_{0,Y}$ | Absolute $\theta_Y$ *(immune to road-salt $\theta_R$!)* | Reference has idiosyncratic forcing (e.g., road-salt `SC`/`Cl` paired with `NO3`, `ref_p < 0.05`) | **Honest SUR boundary:** $0\%$ if synchronous identical-design ICM; **positive** when $N_R \gg N_Y$ (daily `SC`/`Q`), longer span $T_R > T_Y$, non-zero lag $\mu_\tau > 0$, or mixed with unforced MIMO channels (`[Ca, SC, Cl]`) |

**Exact Block-Schur Marginalization of Overall Scale $\sigma^2$:**
Let $\mathbf{S}_0(\psi)$ be the $(m_R + m_Y) \times q_\theta$ stacked signal design matrix ($q_\theta = 1$ in Model 1A; $q_\theta = 2$ in pairwise 1B; $q_\theta = 1 + P_{\text{forced}}$ in Mixed-Status MIMO). At every covariance/transfer node $\boldsymbol{\nu}$, factoring $\tilde{\mathbf{\Sigma}}_0(\boldsymbol{\nu}) = \mathbf{L}\mathbf{L}^T$ (or block Schur $\tilde{\mathbf{\Sigma}}_{RR} = \mathbf{L}_{RR}\mathbf{L}_{RR}^T$ and $\tilde{\mathbf{\Sigma}}_{Y|R} = \mathbf{L}_{Y|R}\mathbf{L}_{Y|R}^T$):
1. Under the Jeffreys scale prior $p(\sigma^2) \propto 1/\sigma^2$ and flat (Case A) or physically anchored $g$-prior (Case B) on $\boldsymbol{\theta}$, $\sigma^2$ integrates out **analytically in closed form**, giving an exact $q_\theta$-variate Student-$t$ conditional posterior for $\boldsymbol{\theta} \mid \mathbf{z}_0, \boldsymbol{\nu}$ with $\nu_{\text{df}} = m_R + m_Y - q_\theta$ degrees of freedom!
2. Under Model 1A, the exact conditional GLS precision of $\hat\theta_Y \mid \boldsymbol{\nu}$ is:
   $$\operatorname{Prec}(\hat\theta_Y \mid \boldsymbol{\nu}) = \sigma^{-2}\,\tilde{\mathbf{s}}_{0,Y}^T \tilde{\mathbf{\Sigma}}_{Y|R}^{-1}\,\tilde{\mathbf{s}}_{0,Y} = \frac{\operatorname{Prec}_{\text{Stage 1}}(\hat\theta_Y)}{1 - r_{\text{eff}}^2(\boldsymbol{\nu})},$$
   providing an exact, computable **effective interferometric coherence** $r_{\text{eff}}^2 \in [0, 1)$ directly in trend-estimand space (accounting for irregular spacing, lag $\mu_\tau$, asynchronous grids, and nuggets!).

---

### 2.5 Two-Tier Scalability Architecture (Closing Plan §4 Item 3 & §4.5 A8)

```mermaid
flowchart LR
    A["Input: Target Y + P Refs R_1..R_P"] --> B["A7 Pre-Flight: Coherence + Stage 1 Ref Trend & Step Check"]
    B -->|"Fail A7"| S1["Stay on Stage 1 + A16 Flow Adjustment"]
    B -->|"Pass A7"| C{"Total Sample Count N_tot"}
    C -->|"Tier 1: N_tot <= 2,500 (Grab / Weekly / 7-hr / MIMO)"| T1["Exact Block-Intrinsic CND Engine (Unified tau0, alpha_f + Uniform Causal Quadrature)"]
    C -->|"Tier 2: N_R > 2,500 (Daily/15-min Continuous SC or Q, Sec 4.5 A8)"| T2["State-Space Kalman Surrogate (beta-Adaptive Matern-3/2 Mixture, under 1% Tail Mass + Erlang Lag States)"]
    T1 --> INF["Joint Likelihood Inference: Mode A (Rotated-IS + PSIS-k) & Mode B (Joint-Fisher LR + Bootstrap)"]
    T2 --> INF
    INF --> REP["Attribution Report + Common-Mode Dilution & Variance-Gain Audit"]
```

* **Tier 1 (Stage 2.0–2.1 — Priority):** Exact block-intrinsic CND engine using Stage 1's exact variogram and compact WY Householder projections. Matrix size $m_{\text{tot}} \approx 740$ (pairwise USGS) to $1{,}480$ (3-ref MIMO) takes $\sim 2.5\text{--}15\text{ ms}$ per FP64 Cholesky on CPU ($\sim 0.3\text{--}1.5\text{ ms}$ on Colab GPU). Covers **all** Round 2 USGS pairwise & MIMO targets, Plynlimon 20-year weekly ($N \approx 1{,}000$), and Plynlimon 22-month 7-hourly ($N \approx 2{,}200$) with **zero spectral-mixture approximation error**.
* **Tier 2 (Stage 2.2 / §4.5 A8 Models 1A-F / 1B-F):** Continuous daily/15-min `SC` or discharge `Q` ($N_R \sim 10^4\text{--}10^5$) where dense Cholesky is infeasible. Uses an $\mathcal{O}(N M^2)$ continuous-time Markovian / Matérn-3/2 spectral mixture ($M$ log-spaced rates with $\beta$-adaptive rate margins keeping omitted spectral tail mass $< 1\%$ across $[1/T,\, 1/(2\tau_0)]$, unified $\tau_0$, plus $k$-state Erlang lag augmentation for $\bar{\mathcal{H}}_{\mu_\tau, k}$). Per Plan §4 item 3, Tier 2 is treated and **null-calibrated separately** from Tier 1 (and explicitly audited for broken-power-law flow spectra and $C\text{--}Q$ hysteresis).

---

## 3. Full Joint Fisher Information, Identifiability Audits & Attribution Reporting (Closing Plan §4 Item 2)

### 3.1 Non-Orthogonal Full Joint Fisher Information

In Model 1A and Model 1B-Decoupled, $\psi = (\gamma, \mu_\tau, k)$ enters only $\mathbf{\Sigma}_0$, so the Fisher information is block-diagonal between $\boldsymbol{\theta}$ and $\boldsymbol{\nu}$. In **Model 1B-Shared**, $\gamma$ (and $\mu_\tau, k$ on steps) enters **both** the mean $\boldsymbol{\mu}_0(\boldsymbol{\theta}, \psi)$ and the covariance $\mathbf{\Sigma}_0(\boldsymbol{\nu})$, breaking mean–covariance orthogonality!

For the exact Gaussian contrast log-likelihood $\ell(\boldsymbol{\theta}, \boldsymbol{\nu}, \sigma^2)$, the full joint Fisher information over $\boldsymbol{\phi} = (\boldsymbol{\theta}, \boldsymbol{\nu}, \log\sigma^2)$ has exact Slepian–Bangs entries:

$$\begin{aligned}
\big[\mathbf{I}_{\theta\theta}\big]_{ab} &= \frac{\partial\boldsymbol{\mu}_0^T}{\partial\theta_a}\mathbf{\Sigma}_0^{-1}\frac{\partial\boldsymbol{\mu}_0}{\partial\theta_b}, \\
\big[\mathbf{I}_{\theta\nu}\big]_{aj} &= \frac{\partial\boldsymbol{\mu}_0^T}{\partial\theta_a}\mathbf{\Sigma}_0^{-1}\frac{\partial\boldsymbol{\mu}_0}{\partial\nu_j} \;\neq\; \mathbf{0} \quad (\text{for } \nu_j \in \{\gamma, \mu_\tau\}), \\
\big[\mathbf{I}_{\nu\nu}\big]_{jk} &= \frac{\partial\boldsymbol{\mu}_0^T}{\partial\nu_j}\mathbf{\Sigma}_0^{-1}\frac{\partial\boldsymbol{\mu}_0}{\partial\nu_k} + \frac{1}{2}\operatorname{tr}\!\left(\mathbf{\Sigma}_0^{-1}\frac{\partial\mathbf{\Sigma}_0}{\partial\nu_j}\mathbf{\Sigma}_0^{-1}\frac{\partial\mathbf{\Sigma}_0}{\partial\nu_k}\right).
\end{aligned}$$

**Key Analytical Insight (Why Naive Plug-In $\hat\gamma$ Fails):**
In Model 1B-Shared on a linear ramp, $\partial\boldsymbol{\mu}_{0,Y}/\partial\gamma = \theta_R\,\tilde{\mathbf{s}}_{0,Y}$. Applying block inversion to $\mathbf{I}_{\text{full}}$, the true asymptotic variance of $\hat\theta_{\text{extra}}$ is:
$$\operatorname{Var}_{\text{full}}(\hat\theta_{\text{extra}}) \;\approx\; \operatorname{Var}_{\text{fixed }\gamma}(\hat\theta_{\text{extra}}) \;+\; \theta_R^2\,\operatorname{Var}(\hat\gamma) \;+\; 2\,\theta_R\,\operatorname{Cov}(\hat\theta_{\text{extra}|\gamma}, \hat\gamma).$$
Treating $\hat\gamma$ as fixed understates $\operatorname{SE}(\hat\theta_{\text{extra}})$ whenever $|\theta_R|$ is large, causing severe anti-conservative Type I error under $H_0: \theta_{\text{extra}} = 0, \theta_R \neq 0$!
* **Mode A (Bayesian):** Integrates jointly over $(\boldsymbol{\nu}, \gamma, \mu_\tau)$ via Hessian-aligned Rotated Student-$t$ Importance Sampling (generalizing Stage 1 A13 to $d_\nu = 8\text{--}15$ with mandatory **PSIS-$\hat k \le 0.5$** convergence audit and exact conditional Student-$t$ marginalization of $(\boldsymbol{\theta}, \sigma^2)$ at every node — automatically propagating $\theta_R^2\operatorname{Var}(\hat\gamma)$ into the posterior CrI!). When PSIS-$\hat k > 0.5$ (multimodal or curved ridge), fall back to adaptive MCMC/NUTS on the marginal $(\boldsymbol{\nu})$ density.
* **Mode B (Frequentist):** Computes profile-likelihood ratio (PLR) over $\theta_{\text{extra}}$ while **re-optimizing ALL parameters $(\theta_R, \gamma, \mu_\tau, \boldsymbol{\nu})$ jointly** under both $H_0$ and $H_1$ (never fixing $\hat\gamma$), calibrated via parametric/conditional bootstrap from the $H_0$ joint fit (and cross-checked against $\mathbf{I}_{\text{full}}^{-1}$).

### 3.2 Mandatory Identifiability Ridge Audit Plan

Before approving any Stage 2 model variant for real data, run 2D profile-likelihood slices and full-Hessian eigenvalue/condition audits on synthetic + USGS Round 2 records across:
1. $(\gamma, \beta_C)$ and $(\gamma, \lambda_R)$: verify absence of non-identifiable variance-splitting ridges in `S2-P` and `S2-MIMO-FM`.
2. $(\mu_\tau, \gamma)$ and $(\mu_\tau, \alpha_{f,C})$: verify that lag $\mu_\tau$ is identifiable only when $\mu_\tau \gtrsim 0.5\,\text{median}(\Delta t)$ and weakly regularized (half-normal / exponential prior on $\mu_\tau$) when data are monthly with near-zero lag (preventing boundary pile-up at $\mu_\tau \to 0$).
3. $(\gamma, r_\epsilon)$: verify separation of multi-year persistent transfer $\gamma$ from same-bottle white-noise storm correlation $r_\epsilon$ when $N \ge 150$.

### 3.3 Mandatory Attribution Output Schema & Quantitative Exit Gates

Every Stage 2 result object **must** emit structured attribution flags separating statistical detectability from causal attribution:
* `differential_status`: `"DIFFERENTIAL_DETECTED"` | `"DIFFERENTIAL_NOT_DETECTED"` (in Model 1B-Shared; or `"TARGET_TREND_DETECTED"` | `"TARGET_TREND_NOT_DETECTED"` in Model 1A / 1B-Decoupled).
* `common_mode_status`: `"COMMON_MODE_ABSENT"` | `"COMMON_MODE_PRESENT_CAUSE_UNATTRIBUTED"` (emitted whenever $|\hat\theta_R|$ is non-null, e.g., Stage 1 or joint $p_{\text{tail}, R} < 0.10$, explicitly preventing statistical trend cancellation from being misread as proof of a specific causal mechanism).
* `reference_guard`: `"UNFORCED_CONFIRMED"` | `"REFERENCE_TREND_DETECTED_USE_1B"` | `"REFERENCE_STEP_DETECTED"` (hard guardrail preventing silent Model 1A use when A7 `ref_p < 0.10` or Stage 1 Case B flags a step in $R_p$).
* `efficiency_audit`: `se_ratio_vs_stage1`, `r_eff_squared`, `implied_dt_change_pct`, `psis_khat`, `cond_pocon`, `dilution_sensitivity_note`.

**Explicit Quantitative Stage 2 Exit Gates (Replacing Untestable "Zero Bias"):**
1. **Common-Mode Dilution Gate:** Across synthetic Model 1B-Shared stress cells with true $\theta_{\text{extra}} = 0$ and strong common forcing $|\theta_R| \in \{0, 3\,\text{SE}, 6\,\text{SE}\}$:
   * Well-specified `S2-P` ($\kappa_R = 1$) and `S2-MIMO-FM` ($P \ge 2$, even with $\kappa_{R_p} = 0.6$ unshared correlated reference noise!): $|\operatorname{bias}(\hat\theta_{\text{extra}})| < \mathbf{0.10\,\text{SE}}$ and Mode B Type I error within $[3.5\%, 6.5\%]$ (Mode A 95% CrI coverage within $[93.5\%, 96.5\%]$).
   * Misspecified pairwise `S2-P` ($\kappa_R < 1$): report the exact measured dilution bias against the theoretical prediction $(1 - \kappa_R)\gamma\theta_R$ and document the $\kappa_R$ threshold where `S2-MIMO-FM` is required.
2. **Road-Salt Contamination Gate (Model 1B-Decoupled vs Model 1A):** Under $\theta_Y = 0$ and strong idiosyncratic $\theta_R = 6\,\text{SE}$ (emulating Delaware `NO3 vs SC`), Model 1B-Decoupled maintains $|\operatorname{bias}(\hat\theta_Y)| < 0.10\,\text{SE}$ and calibrated 5% size (while explicitly quantifying the bias catastrophe of misapplying Model 1A).
3. **Empirical Efficiency Gate Over Stage 1 A16:** On Round 2 USGS GO targets (`miss_thebes SO4~SC`, `delaware_trenton SO4~Ca/Mg`, `NO3~(SC,Ca,Cl)`, `susq_harrisburg TN~(SC,Danville,SSC)`), demonstrate **verifiable SE reduction** ($\ge 20\%$ on multi-band GO pairs) AND **out-of-sample expanding-origin CRPS / withheld-period forecast-variance improvement** relative to Stage 1 A16.

---

## 4. Step-Safe Transfer Calibration & Case B Interferometric Step Scanning (Closing Plan §4 Item 4)

Naive transfer calibration fails under unknown-date steps: raw irregular differences $\Delta y_i / \Delta t_i$ break $1/f^\beta$ scaling on jittered/burst grids, while $\mathbf{Q}_{0,Y}^T$-projected residuals globally scramble time ordering via Householder reflectors.

### 4.1 Exact Common-$\mathbf{z}_0$ Joint-Likelihood Profiled Step Scanning (Tier 1)
Because $\mathbf{z}_0 = [\mathbf{z}_{0,R};\, \mathbf{z}_{0,Y}]$ is constructed **purely** from nuisance designs $\mathbf{X}_{0,R}, \mathbf{X}_{0,Y}$ (independent of candidate step date $t_0$), Stage 1's common-$\mathbf{z}_0$ nesting theorem ([fgta_end_to_end_plan_v5.md §2.2.3](file:///home/antigravity/LukeAFullard/FractalGTA/docs/fgta_end_to_end_plan_v5.md#L106-L135)) extends verbatim to Stage 2:
1. **Differential / Target Step Scanning (Model 1A & 1B-Shared):** For each candidate date $t_0 \in \mathcal{T}$ (time-trimmed to $[0.15\,T, 0.85\,T]$ with Stage 1 A9 physical time-uniform date prior $w(t_0) \propto \Delta t_0$ and physically anchored $g$-prior $g_{\text{eff}}(t_0, \boldsymbol{\nu})$), the step enters only via $\tilde{\mathbf{s}}_{0,Y}(t_0) = \mathbf{Q}_{0,Y}^T \mathbb{I}(\mathbf{t}_Y \ge t_0)$. At each covariance/transfer node $\boldsymbol{\nu}$, **one** Cholesky factorization of $\tilde{\mathbf{\Sigma}}_0(\boldsymbol{\nu})$ scores all $|\mathcal{T}|$ dates in a single batched triangular solve (generalizing CR5!), profiling (Mode B, top-$k$ time-separated peaks per CR4/A12) or integrating (Mode A) $(t_0, \theta_{\text{extra}})$ **jointly** with $(\gamma, \mu_\tau, \boldsymbol{\nu})$. An unknown-date step in $Y$ therefore cannot leak into or bias $\hat\gamma$!
2. **Joint Common-Mode Step Scanning:** When scanning for a shared catchment step at $t_0$, the reference sees $\tilde{\mathbf{s}}_{0,R}(t_0)$ while $Y$ sees the **bounded causal breakthrough curve** $\gamma\,\mathbf{Q}_{0,Y}^T P\big(k,\, k(\mathbf{t}_Y - t_0)_+ / \mu_\tau\big)$ — giving direct joint identifiability of transit lag $\mu_\tau$ from step response timing!
3. **Mandatory Pre-Flight Reference Step Screen:** Before fitting Model 1A or linear-ramp Model 1B, run Stage 1 Case B (`fit_case_b_gprior_bayesian`) on every reference $R_p$. If $P(M_1 \mid \mathbf{z}_{0,R_p}) > 0.5$ (instrument shift, gauge move, lab change), emit `REFERENCE_STEP_DETECTED` and either absorb the documented artifact as a nuisance column in $\mathbf{X}_{0,R_p}$ or model the step jointly.

### 4.2 Tier 2 Sequential Innovations & Step-Safety Tolerances
For Tier 2 high-$N$ state-space Kalman models ($N_R > 2{,}500$), transfer calibration uses **time-ordered one-step-ahead Kalman prediction innovations** $e_{t|t-1}$ (preserving strict chronological localization with zero time scrambling).

**Mandatory Quantitative Step-Safety Gates** (tested under unknown-date differential steps of $4\,\text{SE}$ and $8\,\text{SE}$ in $Y$ at $t_0 = 0.5\,T$ across $\beta_C \in \{0.5, 1.0, 1.6\}$ and $\gamma \in \{0.5, 1.0\}$):
* Transfer gain bias: $|\mathbb{E}[\hat\gamma] - \gamma| \le \mathbf{0.05}$ (or $\le 10\%$ relative).
* Step amplitude attenuation bias: $|\mathbb{E}[\hat\theta_{\text{extra}}] - \theta_{\text{extra}}| / |\theta_{\text{extra}}| \le \mathbf{5\%}$.
* Null Case B calibration: empirical `BF10 > 10` rate $\le 1.5\%$ (Mode A) and sup-LR size within $[3.5\%, 6.5\%]$ (Mode B), matching Stage 1 A9/A12.

---

## 5. Package Architecture, Stage 2.0 Numerical Proofs & Validation Roadmap

### 5.1 Clean Separation from Frozen Stage 1 (`src/fgta_stage2/`)
`src/fgta_stage1/` remains **frozen and untouched** (preserving all Stage 0/1 v5.5 guarantees). Stage 2 lives in a sibling package `src/fgta_stage2/` importing Stage 1's proven primitives (`boxcox_variogram`, `build_contrast_space`, `project_intrinsic_variogram`, `extract_cholesky_lower`, `estimate_psis_khat`, `flow_covariates`, `fit_case_b_gprior_bayesian`):

* `src/fgta_stage2/transfer.py`: Bounded Gamma/Erlang operator $\bar{\mathcal{H}}_{\mu_\tau, k}$, exact step breakthrough $P(k, k\Delta/\mu_\tau)$, uniform causal quadrature nodes/weights $(w_\ell, \tau_\ell)$ & autocorrelation weights $a_d$.
* `src/fgta_stage2/covariance.py`: Exact block-intrinsic CND builder (`S2-P`, `S2-MIMO-FM`), $O(L)$ filtered cross-/auto-variogram assembly, block Householder WY projection, `dpocon`-audited block/Schur Cholesky.
* `src/fgta_stage2/models.py`: Space-consistent mean builders (`Model 1A`, `Model 1B-Shared`, `Model 1B-Decoupled`, `Mixed-Status MIMO`), exact scale-marginalized conditional Student-$t$ likelihood, full joint Fisher information $\mathbf{I}_{\text{full}}$ via analytical/central-difference score derivatives.
* `src/fgta_stage2/inference.py`: Mode A (Hessian-aligned Rotated-IS + PSIS-$\hat k$ gate + optional MCMC fallback) and Mode B (joint-likelihood PLR + conditional bootstrap), Case A ramps/steps & Case B common-$\mathbf{z}_0$ profiled step scanning, mandatory attribution reporter.
* `src/fgta_stage2/diagnostics.py`: Profile-likelihood ridge auditor, effective trend coherence $r_{\text{eff}}^2$, Stage 1 comparison & withheld-period CRPS evaluator.

### 5.2 Stage 2.0 Mandatory Numerical Proof Suite (`tests/test_stage2_proofs.py`)
Before running any Monte Carlo sweep or real-world fit, `tests/test_stage2_proofs.py` must pass **7 numerical proofs**:
1. **Exact Machine-Precision PSD Proof:** Verify $\lambda_{\min}(\mathbf{K}_U^{\text{joint}}) \ge -10^{-12}\lambda_{\max}$ across 50 random asynchronous grids, $\beta_C \in [0.05, 2.85]$, $\mu_\tau \in \{0, 5, 60, 180\}\text{ d}$, $k \in \{1, 2, 4\}$, and verify `dpocon` conditioning $\kappa \le 10^{10}$ on realistic `S2-P` and `S2-MIMO-FM` grids.
2. **$O(L)$ vs $O(L^2)$ Algebraic Identity:** Verify the $O(L)$ autocorrelation formula for $\tilde{\mathbf{\Gamma}}_{HU,HU}$ matches the explicit double sum $\mathbf{W}^T(-\mathbf{\Gamma}_U)\mathbf{W}$ to $\le 10^{-13}$ relative error.
3. **Exact Stage 1 Reduction Proof:** Verify that as $\gamma \to 0, r_\epsilon \to 0$, Stage 2 Mode A/B point estimates, SEs, and log-evidence match `fgta_stage1` identically to $\le 10^{-11}$.
4. **Ramp Contrast Invariance & Step Boundedness Proof:** Verify $\mathbf{Q}_{0,Y}^T[\bar{\mathcal{H}} s_{\text{ramp}}] = \tilde{\mathbf{s}}_{0,Y}^{\text{ramp}}$ to machine precision and $\bar{\mathcal{H}} s_{\text{step}} \in [0, 1]$ for all $t, t_0, \mu_\tau, k$.
5. **Schur-Complement Variance & SUR Zero-Gain Identity:** Verify exact Model 1A variance reduction $(1 - r_{\text{eff}}^2)$, exact Model 1B-Decoupled SUR equality ($0\%$ gain on synchronous identical-design ICM), and strict positive gain under asynchronous/dense $R$ or mixed MIMO.
6. **Full Joint Fisher Information Proof:** Verify numerical Hessian of the joint log-likelihood matches analytical Slepian–Bangs $\mathbf{I}_{\text{full}}$ (including non-zero $\mathbf{I}_{\theta,\gamma}$) to $\le 10^{-6}$ relative error.
7. **$P \ge 2$ MIMO Factor Identification Proof:** Verify noiseless/large-$N$ recovery of unattenuated $\gamma_{Y|U_1}$ under $\kappa_{R_1} = \kappa_{R_2} = 0.6$ and $\beta_C = \beta_{V,1} = \beta_{V,2} = \beta_{V,Y}$.

### 5.3 Sequential Validation Roadmap (GPU FP64 Colab Budget: ~350+ hrs Available)
1. **Stage 2.0 (CPU, local):** Implement `src/fgta_stage2/` Tier 1 core (`S2-P` + `S2-MIMO-FM`) + pass all 7 numerical proofs in `tests/test_stage2_proofs.py`.
2. **Stage 2.1a (Synthetic Calibration, Colab FP64 GPU):**
   * Synthetic Model 1A, 1B-Shared, 1B-Decoupled, Mixed MIMO, lagged ($\mu_\tau \in \{0, 30, 90\}\text{ d}$), same-bottle storm-noise guard ($r_\epsilon = 0.7, \gamma = 0$), and unknown-date step ($4\,\text{SE}, 8\,\text{SE}$) sweeps verifying all §3.3 and §4.2 gates.
3. **Stage 2.1b (Real-World USGS Round 2 Benchmark Suite, Colab):**
   * Fit Tier 1 Stage 2 vs Stage 1 A16 on all 10 pairwise GO + 5 multi-band MIMO GO records (Table 1.1) plus 5 negative-control `NO_GO` pairs.
   * Evaluate **expanding-origin out-of-sample CRPS** and **withheld-period trend SE / stability** (final 30% holdout, zero leakage) + publishable empirical map of where same-site geogenic & MIMO interferometry works vs. breaks down.
4. **Stage 2.1c (Paired Control–Impact Basins & High-Frequency Archives):**
   * Plynlimon 20-yr weekly and 22-month 7-hourly archives (analyzed strictly separately, with seasonally modulated diurnal cycles on 7-hourly) + New Zealand LAWA paired surface-water/groundwater catchments (testing both same-analyte BACTI and same-site geogenic tracers).
5. **Stage 2.2 (Conditional on A7/A8 Continuous Flow/SC Coherence):**
   * Tier 2 state-space Kalman surrogate for daily continuous `SC` and discharge `Q` (Models 1A-F / 1B-F), separately null-calibrated and benchmarked against Tier 1 on $N \le 2{,}000$ overlaps before scaling to $N_R \sim 15{,}000$.

---

## 6. Key Design Decisions for Review & Sign-Off

Before writing Stage 2.0 code, please confirm or adjust these three choices:

1. **Default Pairwise + MIMO Scope for Stage 2.0–2.1:** Build Tier 1 Exact Block-Intrinsic CND covering **both** Pairwise (`S2-P`) **and** Mixed-Status MIMO Factor Model (`S2-MIMO-FM`, $P \le 3, K = 1$) from day one, while keeping Tier 2 Kalman (`N_R > 2,500` daily continuous `SC`/`Q`) as Stage 2.2? *(Recommended: Round 2 proved MIMO lifts `NO3` to $R_{\text{ex}}=0.82$ and breaks the pairwise errors-in-variables dilution ridge.)*
2. **Three-Regime Reference Semantics (`1A` / `1B-Shared` / `1B-Decoupled`):** Adopt the explicit split between `Model 1B-Shared` (BACTI / common-pathway differential $\theta_{\text{extra}}$) and `Model 1B-Decoupled` (road-salt-contaminated `SC`/`Cl` SUR protection for absolute $\theta_Y$), plus the same-bottle nugget guard $r_\epsilon$? *(Recommended: directly prevents road-salt bias on Delaware `NO3 vs SC` and high-frequency storm leakage.)*
3. **Default Transit-Time Shape $k$:** Fix Erlang dispersion shape at $k = 2$ by default (fitting $\mu_\tau \ge 0$ continuously, with $k \in \{1, 2, 4\}$ offered as an optional discrete comparison) rather than freeing continuous $k > 0$? *(Recommended: prevents a weak $(\mu_\tau, k)$ ridge on monthly grab records while preserving exact causal breakthrough physics.)*
