# Fractal Gauge Trend Attribution (FGTA): Research & Implementation Plan (v5.3 — v5 Locked Specification + Amendments A1–A17)

**Programme Status:**
* **GO (Execute Immediately):** Stage 0 numerical proof verification (`test_stage0_proofs.py`) and Stage 1 standalone univariate fractional inference core (`fgta_stage1`).
* **[A10–A16] GO NEXT (audit 2026-12-05):** calibration pilot, β-recovery study (with the A16 τ0/aliasing and β < 1 size studies) and scaling-break study (Colab notebooks `notebooks/01`–`04`) **before** the full 96-cell grid. No calibration claim is made anywhere until the §3.4 gates pass.
* **HOLD (Gated Behind Stage 1):** Stage 2 Hydrologic Interferometer (dedicated Design Note required before coding), Stage 3 censoring and environmental realism, Stage 4 prospective monitoring design, and any universal claims of detection-time reduction.

> **v5.2 provenance.** This document is the v5 plan *verbatim* (source SHA-256 `6f23cf93fec00934456dd21f72dc50fc2d1c18adeb759fd01823a65ffaaeddc5`) with amendments applied as tracked edits: A1–A5 (pre-benchmark review) and A6–A8 (flow and single-site multi-variable extensions, 2026-11-30). Deleted v5 text is shown as ~~strikethrough~~; inserted text is marked **[A1]**–**[A8]**. No other v5 text has been changed. Recorded limitations L1–L4 and code-review implementation requirements are appended as Appendices A and B.
>
> **v5.3 provenance.** Amendments A9–A17 (independent audit, 2026-12-05; A16 and A17 added the same day from follow-up experiments) are applied with the same convention (inserted text marked **[A9]**–**[A17]**, deletions struck through). The audit findings and the evidence behind each amendment are recorded in Appendix C.
>
> | ID | Section amended | Change |
> | :--- | :--- | :--- |
> | A1 | §2.3 Case B Mode A | Candidate-date prior uniform in **time**, not over candidates |
> | A2 | §1 novelty; §3.3 competitor (2) | Switching baseline defined as FGTA family + REML regime selection; contribution = inference package |
> | A3 | §3.3 calibration DGPs 1–2 | Explicit, reported high-frequency cutoff for β ≤ 1 generators |
> | A4 | §2.3 Case A; §3.4 gate 1 | Case A Mode B procedure: common-z₀ profile LR + parametric bootstrap |
> | A5 | §3.4 gates 1–2 | Pooled MAD ≤ 0.60 pp plus mean-signed-deviation check |
> | A6 | §2.3 model; §3.3 benchmark | Flow (log-discharge) as an optional known covariate in $\mathbf{X}_0$ (Stage 1, implemented) |
> | A7 | §4 (new 4.0) | Band-by-band coherence pilot (flow and conservative tracers) as the Stage 2 entry go/no-go |
> | A8 | §4 (new 4.5) | Flow as a jointly modelled fractal reference (Model 1A-F / 1B-F), state-space, broken-power-law flow covariance |
> | A9 | §1 prior art; §2.1; App. A L1 | Variogram family is Schlather (2014); cite it; domain extension to α_f ∈ [0.25, 2] for all β, conditional on verifying the proof |
> | A10 | §2.4; README | Evidence policy (no calibration claims before gates); independent reference check for Mode A quadrature |
> | A11 | §2.3 Case B Mode B; §3.4 gate 3 | Post-selection interval is selection-biased; percentile and basic intervals reported as provisional; coverage gated |
> | A12 | §3.3 (new cells); §5.2 | β as a reported estimand: synthetic β-recovery study and literature reproduction (Plynlimon, NZ NRWQN) |
> | A13 | §3.3 (new cells); §4.5 | Scale-dependent β (scaling breaks): consequences, diagnostics, experimental OU-mixture broken power law |
> | A14 | §3.3 competitors | OU/CAR(1)-GLS and Mann–Kendall/Seasonal Kendall across the full β range |
> | A15 | §3.1; §3.3 budget; App. A L4 | Compute plan: single-threaded BLAS, Householder projection, α_f collapse, pilot-before-grid, daily-burst mask |
> | A16 | §2.1 τ0; §3.3 (new cells); App. A L5 | For β < 1, fixed τ0 biases β (model limitation); aliasing limits β from grab samples; β < 1 does not by itself validate Mann–Kendall; trend-SE sensitivity across the β interval as a per-record diagnostic |
> | A17 | §2.3 Case A Mode B; App. C | Bootstrap null simulated from the M1 (trend-fitted) nuisance estimates by default; the M0 null loses most of the power (confirmed by notebook 05: at β = 0.5 M0 power stays at 1–14% up to θ = 4). Case A size gate open: M1 runs 6–8% at β 1–1.5; basic bootstrap interval reported |

**Objective:** Build, mathematically verify, and benchmark an open-source continuous-time statistical framework for trend detection, step-change localization, and attribution in irregularly sampled, persistent ($1/f^\beta$) environmental time series.

---

## Executive Summary of Design Lock (v1 $\to$ v5)

Four rounds of adversarial mathematical and statistical review resolved every structural defect before coding began:

| Design Area | Locked v5 Solution |
| :--- | :--- |
| **Architecture & Risk Isolation** | Stage 1 (univariate fractional inference core) is completely decoupled from Stage 2 (cross-tracer interferometer) and independently publishable. |
| **Short-Scale Roughness & Long Memory** | **Decoupled roughness-generalized intrinsic variogram** with $\alpha_f$ free inside the provably CND interior $[\max(0.25,\, \beta - 1 + \varepsilon_\alpha),\, 2.0]$, eliminating both v3 analyticity ($\alpha_f = 2$) and v4 burst-mask $\hat{\beta}$ bias ($\alpha_f(\beta) = (1+\beta)/2$). |
| **Nugget Parameterization & Priors** | Scale-invariant nugget fraction $f = \rho / (\rho + \gamma(\Delta_{\text{ref}}))$ anchored at a **fixed physical lag** $\Delta_{\text{ref}} = 30\text{ d}$ (independent of burst sampling density), with proper $\operatorname{Beta}(a_f, b_f)$ prior and exact logit Jacobian. |
| **Bayesian & Frequentist Unknown-Date Steps** | Both Mode A ($g$-prior) and Mode B (`sup-LR`) operate on the **same nuisance-free contrast vector** $\mathbf{z}_0 = \mathbf{Q}_0^T \mathbf{y}$ (eliminating REML cross-design tilt), with **time-span trimming** (preventing burst-mask collapse) and strict Bayesian vs. frequentist terminology. |
| **Adaptive Quadrature** | Non-overlapping composite Simpson panels (mode-centered dense panel + coarse outer panels + boundary/multimodality handling) with nested panel-halving checks and scale-free tolerances. |
| **Benchmark Fairness & Exit Gates** | Neutral DGPs covering $\beta = 1.0$ (dense multi-decade OU/Matérn superposition + $10\times T$-embedded spectral synthesis), regularized switching baseline near $\beta = 1$, Lennartz & Bunde (2011) across $\beta \in (0, 2)$, Chang et al. (2022) on regular grids, warp-speed bootstrap, and harmonized $\pm 3.8\,\text{SE}$ gates on an explicit calibration set. |

---

## 1. Scientific Problem, Prior Art, and Narrow Novelty Positioning

Environmental time series across river chemistry, groundwater, hydrology, ecology, and climate exhibit persistent $1/f^\beta$ scaling spanning hours to decades (e.g., $\beta \approx 0.8\text{ to }1.4$ across river solutes in Plynlimon and Kervidy-Naizin; Kirchner & Neal 2013). Under $1/f^\beta$ scaling, adjacent block-average differences scale as $\sigma(\tau) \propto \tau^{(\beta - 1)/2}$ for $\beta \in (-1, 3)$. Consequently:
* Standard rank tests (Mann–Kendall, Seasonal Kendall) and short-memory AR(1) pre-whitening suffer severe Type I error inflation.
* Naive before/after averaging for policy step interventions stops gaining power with record length at $\beta = 1$ and degrades for $\beta \gt 1$.
* Stationary Hurst-modified rank tests suffer circular trend-vs-$H$ bias, are restricted to $\beta \lt 1$, and fail to exploit transition-window information for step changes.

### Prior Art & Defensible Contribution
Intrinsic random functions with generalized covariances estimated by REML on irregular contrasts are classical (Matheron 1973; Kitanidis 1983, 1985; Stein 1999), including the $\beta = 1$ de Wijs logarithmic variogram and $\beta \in (1, 3)$ fractional Brownian motion power variograms. Closely related time-series methods include:
* **CARFIMA (Tsai & Chan 2005):** Continuous-time MLE for irregularly spaced stationary long-memory regression ($0 \lt d \lt 0.5$, i.e., $\beta \lt 1$). Crossing $\beta \ge 1$ requires differencing, which is ill-defined on irregular grids.
* **CARMA & Matérn GP Mixtures (Kelly et al. 2014; Foreman-Mackey et al. 2017):** Scalable continuous-time spectral mixtures for irregular astronomical time series.
* **Fractional Trend Tests Across the Stationarity Boundary (Chang, Perron & Xu 2022):** Regular-grid robust trend tests covering $d \in (-0.5, 1.5) \setminus \{0.5\}$ ($\beta \in (-1, 3) \setminus \{1\}$).
* **Fractional Unobserved Components (Hartl 2026, online 2025):** Regular-grid state-space separation of fractionally integrated trends from persistent cycles.
* **Wavelet & Unevenly Spaced Trend Operators (Craigmile, Guttorp & Percival 2004; Eckner 2018):** Discrete wavelet trend inference under long memory (direct prior art for Layer 1) and unevenly spaced trend/seasonal operators.

**Stage 1's Narrow, Defensible Novelty:** Rather than claiming novelty for intrinsic GLS or merely "crossing $\beta = 1$," Stage 1 contributes a **single smooth, decoupled-roughness intrinsic variogram family spanning $\beta \in (0, 3)$** (avoiding discrete regime switching at $\beta = 1$), integrated with:
1. A physically anchored, scale-invariant nugget-fraction parameterization separating short-scale hydrological roughness from replicate measurement error;
2. Signal-consistent adaptive Bayesian quadrature and common-$\mathbf{z}_0$ frequentist `sup-LR` bootstrap calibration propagating full $(\beta, \alpha_f, f)$ uncertainty; and
3. Time-trimmed unknown-date step detection and burst-aware inference on realistic irregular monitoring masks (later extended to exact interval censoring).

**[A9] Prior art for the variogram family.** The decoupled-roughness variogram of §2.1 is, up to normalization, the "bridging" variogram of Schlather (2014), $\gamma_{\alpha,b}(h) = \big((1+\|h\|^{\alpha})^{b/\alpha} - 1\big)/(2^{b/\alpha} - 1)$ with $b = \beta - 1$, including the logarithmic (modified de Wijs) limit at $b = 0$. For $b < 0$ it is the generalized Cauchy model of Gneiting & Schlather (2004). Proposition 1 restates the Bernstein-function argument behind that result and must cite it. Persistence-aware trend testing in hydrology also has direct prior art that must be cited and discussed: Cohn & Lins (2005) and Koutsoyiannis & Montanari (2007).

**[A2]** Because a $\tau_0$-regularized switching baseline built from the same $(1 + (\Delta/\tau_0)^{\alpha_f})$ regularization spans the same family as FGTA (in contrast space the regimes differ only by a constant and a scale absorbed by $\mathbf{Q}$ and $\sigma^2$), the variogram family itself is **not** claimed as the contribution. The contribution is the **inference package**: physically anchored nugget handling, decoupled roughness, full $(\beta, \alpha_f, f)$ uncertainty propagation (marginalization across $\beta = 1$ rather than regime selection), and burst-safe unknown-date step detection.

**Honest Physical Limit on Ramps Near $\beta \to 3$:** Under both stationary ($\beta \lt 1$) and intrinsic ($\beta \gt 1$) power-law noise, the variance of a linear ramp estimator scales as $\sim T^{\beta - 3}$ (standard error $\sim T^{(\beta - 3)/2}$), so **precision (inverse variance) improves only as $\sim T^{3 - \beta}$**. As $\beta \to 3$, deterministic linear ramps become nearly confounded with the stochastic low-frequency field (a random linear slope at $\beta = 3$). Wide credible and confidence intervals for ramps at $\beta \gt 2$ are honest uncertainty quantification, not method failure.

---

## 2. Stage 0: Verified Mathematical Specification (Univariate Core)

All Stage 1 equations below are locked for immediate verification in `test_stage0_proofs.py` and implementation in `fgta_stage1`.

### 2.1 Decoupled Roughness-Generalized Intrinsic Variogram
Let $\Delta = |t - t'| \ge 0$ be the lag between observations, $\tau_0 \gt 0$ be a short-scale crossover constant, $\beta \in (0, 3)$ be the long-memory spectral exponent, and $\alpha_f \in (0, 2]$ be an independent short-scale roughness index (inspired by Gneiting & Schlather 2004). Define the **Decoupled Roughness-Generalized Semi-Variogram**:
$$\gamma(\Delta; \beta, \alpha_f, \tau_0) = \begin{cases} \dfrac{\left(1 + (\Delta / \tau_0)^{\alpha_f}\right)^{(\beta - 1)/\alpha_f} - 1}{\beta - 1} & \beta \in (0, 3) \setminus \{1\} \\[8pt] \dfrac{1}{\alpha_f} \ln\!\left(1 + (\Delta / \tau_0)^{\alpha_f}\right) & \beta = 1 \end{cases}$$

Define the **provably valid feasible domain** (with boundary margin $\varepsilon_\alpha = 0.05$ and $\alpha_{\min} = 0.25$):
$$\mathcal{D}_{\text{CND}} = \left\{(\beta, \alpha_f) : \beta \in [0.02, 2.90], \;\; \alpha_f \in \left[\max\!\left(\alpha_{\min},\, \beta - 1 + \varepsilon_\alpha\right),\, 2.0\right]\right\}$$

**Proposition 1 (Self-Contained Proof of Strict CND on $\mathcal{D}_{\text{CND}}$):**
1. For every $(\beta, \alpha_f) \in \mathcal{D}_{\text{CND}}$, $\kappa = (\beta - 1)/\alpha_f \lt 1$ strictly, and $\gamma(\Delta; \beta, \alpha_f, \tau_0)$ is $C^\infty$-smooth across $\beta = 1$ and strictly conditionally negative definite (CND) on $\mathbb{R}$.
2. Let $\mathbf{X} \in \mathbb{R}^{N \times p}$ be a full-rank design matrix with $\mathbf{1}_N \in \operatorname{col}(\mathbf{X})$, let $\mathbf{Q} \in \mathbb{R}^{N \times (N-p)}$ be an orthonormal null-space basis ($\mathbf{Q}^T \mathbf{X} = \mathbf{0}$, $\mathbf{Q}^T \mathbf{Q} = \mathbf{I}_{N-p}$), and let $\Gamma_{ij} = \gamma(|t_i - t_j|; \beta, \alpha_f, \tau_0)$. Then for all $(\beta, \alpha_f) \in \mathcal{D}_{\text{CND}}$ and $\rho \ge 0$,
   $$\tilde{\mathbf{V}}(\beta, \alpha_f, \rho) = \mathbf{Q}^T \left(-\mathbf{\Gamma}(\beta, \alpha_f, \tau_0) + \rho\,\mathbf{I}_N\right)\mathbf{Q}$$
   is symmetric positive definite whenever either (a) all timestamps $t_1, \dots, t_N$ are distinct, or (b) $\rho \gt 0$.

**Proof:**
1. Set $\kappa = (\beta - 1)/\alpha_f \lt 1$. For any $s \ge 0$, consider the Bernstein integral representation with strictly positive measure $\mu_\kappa(du) = \frac{u^{-1-\kappa} e^{-u}}{\Gamma(1 - \kappa)}\,du$ on $(0, \infty)$:
   $$h_\kappa(s) = \int_0^\infty \left(1 - e^{-u s}\right) \frac{u^{-1-\kappa} e^{-u}}{\Gamma(1 - \kappa)}\,du$$
   Near $u = 0$, $(1 - e^{-us})u^{-1-\kappa} \sim s\,u^{-\kappa}$ is integrable because $\kappa \lt 1$; exponential decay $e^{-u}$ ensures integrability as $u \to \infty$. Differentiating under the integral yields $h'_\kappa(s) = \frac{1}{\Gamma(1-\kappa)}\int_0^\infty u^{(1-\kappa)-1} e^{-u(1+s)}\,du = (1 + s)^{\kappa - 1}$ with $h_\kappa(0) = 0$. Integrating from $0$ to $s$ gives $h_\kappa(s) = ((1 + s)^\kappa - 1)/\kappa$ for $\kappa \neq 0$ and $h_0(s) = \ln(1 + s)$ at $\kappa = 0$.
2. Because $\gamma(\Delta; \beta, \alpha_f, \tau_0) = \alpha_f^{-1} h_\kappa((\Delta/\tau_0)^{\alpha_f})$, for any nonzero $\mathbf{c} \in \mathbb{R}^N$ satisfying $\mathbf{1}_N^T \mathbf{c} = 0$, the constant $1$ inside $(1 - e^{-us})$ annihilates ($\mathbf{c}^T \mathbf{1}\mathbf{1}^T \mathbf{c} = 0$), yielding:
   $$-\mathbf{c}^T \mathbf{\Gamma} \mathbf{c} = \frac{1}{\alpha_f} \int_0^\infty \left(\mathbf{c}^T \mathbf{K}_{u, \alpha_f} \mathbf{c}\right) \frac{u^{-1-\kappa} e^{-u}}{\Gamma(1 - \kappa)}\,du$$
   where $[\mathbf{K}_{u, \alpha_f}]_{ij} = \exp\!\left(-u (|t_i - t_j|/\tau_0)^{\alpha_f}\right)$. For $\alpha_f \in (0, 2]$ and $u \gt 0$, $\exp(-u|\Delta|^{\alpha_f})$ is the characteristic function of a symmetric $\alpha_f$-stable distribution with everywhere-positive Fourier density on $\mathbb{R}$, hence strictly positive definite at distinct timestamps (Berg, Christensen & Ressel 1984, Ch. 3).
3. Therefore $-\mathbf{c}^T \mathbf{\Gamma} \mathbf{c} \gt 0$ for all $\mathbf{c} = \mathbf{Q}\mathbf{v} \neq \mathbf{0}$ when timestamps are distinct, and $\mathbf{v}^T \tilde{\mathbf{V}} \mathbf{v} \ge \rho \|\mathbf{v}\|_2^2 \gt 0$ whenever $\rho \gt 0$ under coincident timestamps. $\blacksquare$

**Implementation & Variant Policy:**
* **Exact numerical evaluation:** Let $u = \alpha_f^{-1}\ln(1 + (\Delta/\tau_0)^{\alpha_f})$ and $\delta = \beta - 1$. Compute $\gamma = \operatorname{expm1}(\delta u)/\delta$ for $\delta \neq 0$ and $\gamma = u$ for $\delta = 0$.
* **Decoupled primary model vs. ablations:** Primary Stage 1 treats $\alpha_f$ as a free parameter on $\mathcal{D}_{\text{CND}}$ (integrated out in Mode A; maximized in Mode B). Stage 1 benchmarks compare it against two ablations: (a) fixed $\alpha_f \equiv 1$ (valid on $\beta \le 1.95$), and (b) coupled $\alpha_f(\beta) = (1+\beta)/2$, explicitly reporting the burst-mask $\hat{\beta}$ bias of the coupled variant. ~~(Validity outside $\beta \le 1 + \alpha_f$ is an open mathematical question and is never assumed.)~~ **[A9]** Schlather (2014, Proposition 1) claims validity in every dimension for all $0 < \alpha \le 2$ and $b = \beta - 1 \le 2$, which includes $\beta - 1 > \alpha_f$. The audit checked 1,800 random irregular configurations up to $\kappa = (\beta - 1)/\alpha_f = 7.6$; every contrast covariance was positive definite (Appendix C). **Action:** (i) verify Schlather's proof for the case $\alpha < b$, and that it gives *strict* CND at distinct timestamps; (ii) if it holds, replace $\mathcal{D}_{\text{CND}}$ by the rectangle $\beta \in [0.02, 2.90]$, $\alpha_f \in [0.25, 2.0]$. This removes limitation L1, the $\beta = 1.20$ corner of $\alpha_{\text{lo}}(\beta)$ and its forced panel break, and makes the $\alpha_f$ prior independent of $\beta$. (iii) Until the proof is verified, $\mathcal{D}_{\text{CND}}$ as stated stays in force.
* **Short-scale cutoff $\tau_0$:** Treated as a consequential modeling parameter (default $\tau_0 = 1\text{ day}$ for daily/monthly water quality), evaluated via a dedicated $\tau_0$ sensitivity sweep across grab, replicate, and burst masks.
  **[A16]** For $\beta \lt 1$ the process has a finite sill, and at lags $\Delta \gg \tau_0$ the variogram is $\gamma \approx (1 - (\Delta/\tau_0)^{\beta-1})/(1-\beta)$: the correlation remaining at the sampling interval is fixed by $\beta$ *and* $\tau_0$ together. With $\tau_0$ fixed, a series that is strongly correlated between grab samples and has a shallow spectrum lies outside the family, and $\beta$ absorbs the misfit (the nugget can only weaken correlation, never strengthen it). Example: exact fGn on a monthly lattice with $\beta = 0.4$ has lag-1 correlation $2^{\beta} - 1 = 0.32$; matching it with $\tau_0 = 1$ d requires $30^{\beta - 1} = 0.32$, i.e. $\beta \approx 0.66$. For $\beta \gt 1$ the overall scale absorbs $\tau_0$ to leading order. Consequences and actions are in §3.3 [A16].

---

### 2.2 Physically Anchored Nugget Fraction, Proper Priors, and Composite Adaptive Quadrature

1. **Physically Anchored Nugget Fraction ($f \in (0, 1)$):** Anchor the reference lag $\Delta_{\text{ref}}$ on **fixed physical grounds** (default $\Delta_{\text{ref}} = 30\text{ days}$, user-configurable and always reported)—never the median consecutive sampling interval, which collapses on burst-augmented records. Define:
   $$f = \frac{\rho}{\rho + \gamma(\Delta_{\text{ref}}; \beta, \alpha_f, \tau_0)} \in (0, 1) \quad \Longleftrightarrow \quad \rho(\beta, \alpha_f, f) = \frac{f}{1 - f}\,\gamma(\Delta_{\text{ref}}; \beta, \alpha_f, \tau_0)$$

2. **Proper Priors with Integrable Tails:**
   * $\beta \sim \operatorname{Uniform}(0.02, 2.90)$.
   * $\alpha_f \mid \beta \sim \operatorname{Uniform}\!\left(\alpha_{\text{lo}}(\beta),\, 2.0\right)$, where $\alpha_{\text{lo}}(\beta) = \max(0.25,\, \beta - 1 + 0.05)$.
   * $f \sim \operatorname{Beta}(a_f, b_f)$ (default $\operatorname{Beta}(1, 1)$, with sensitivity check against $\operatorname{Beta}(0.5, 1.5)$). Transforming to $\zeta = \operatorname{logit}(f) = \ln(f/(1-f))$ with exact Jacobian $df/d\zeta = f(1 - f)$ gives:
     $$\pi_\zeta(\zeta) \propto f(\zeta)^{a_f}\left(1 - f(\zeta)\right)^{b_f}$$
     Because $\pi_\zeta(\zeta)$ decays exponentially as $\zeta \to \pm\infty$ while the contrast likelihood approaches finite constants, the joint posterior is strictly proper with zero arbitrary box-edge mass artifacts. Report **prior-to-posterior variance contraction** $1 - \operatorname{Var}_{\text{post}}(\beta)/\operatorname{Var}_{\text{prior}}(\beta)$ so users immediately see when noisy, nugget-dominated data leaves $\beta$ prior-driven.

3. **Coincident-Timestamp Replicate Policy:** When duplicate timestamps ($\Delta_{ij} = 0$, $i \neq j$) exist, enforce $f \ge 10^{-5}$ ($\zeta \ge -11.51$) and report within-timestamp empirical replicate variance alongside $\hat{\sigma}_0^2$.

4. **Composite Non-Overlapping Adaptive Quadrature (Mode A):**
   * **Coarse global scan & MAP refinement:** Evaluate the log-posterior on a coarse global grid over $(\beta, \zeta)$ (integrating or profiling $\alpha_f \mid \beta$) to detect boundaries or secondary modes along the $(\beta, f)$ ridge, then refine all modes via bounded L-BFGS-B.
   * **Non-overlapping composite panels:** Partition $[0.02, 2.90]$ and $[-11.5, 11.5]$ into **strictly non-overlapping panels**—a dense interior panel spanning $\pm 5\,\text{SD}$ around the mode (or the union of modes if bimodal, using one-sided panels when a mode sits on a domain boundary) plus coarse outer panels covering the remainder. Apply odd-node composite Simpson's rule on each panel so no region is double-counted.
   * **Inner $\alpha_f \mid \beta$ integration:** At each $(\beta, \zeta)$ node, integrate over $\alpha_f \in [\alpha_{\text{lo}}(\beta), 2.0]$ via a 7-node Gauss–Legendre rule (nested check against 13-node rule), preserving a genuine marginal posterior over $(\beta, \alpha_f, \zeta)$.
   * **Nested refinement & scale-free tolerances:** Verify convergence by halving panel spacing on every panel (e.g., doubling subintervals on each Simpson panel). Require changes $\le 1\%$ of posterior SD on $\theta$ median and 95% CrI bounds, and $\le 10^{-3}$ absolute on probabilities ($P_{\text{tail}}$, $P(M_1 \mid \mathbf{z}_0)$). Report this explicitly as **numerical quadrature**, never an exact integral.

---

### 2.3 Signal-Specific Inference & Strict Mode A / Mode B Separation

Model $\mathbf{y} = \mathbf{X}_0 \boldsymbol{\gamma} + \theta \mathbf{s} + \boldsymbol{\varepsilon}$, where $\mathbf{X}_0 \in \mathbb{R}^{N \times p_0}$ holds nuisance terms (intercept and stationary or modulated seasonal harmonics) and $\mathbf{V}_*(\boldsymbol{\psi}) = -\mathbf{\Gamma}(\beta, \alpha_f, \tau_0) + \rho(\beta, \alpha_f, f)\mathbf{I}_N$ with $\boldsymbol{\psi} = (\beta, \alpha_f, \zeta)$. Let $\mathbf{Q}_0 \in \mathbb{R}^{N \times m_0}$ ($m_0 = N - \operatorname{rank}(\mathbf{X}_0)$) be an orthonormal basis for $\ker(\mathbf{X}_0^T)$, defining the **shared nuisance-free contrast vector** $\mathbf{z}_0 = \mathbf{Q}_0^T \mathbf{y}$, $\tilde{\mathbf{s}}_0 = \mathbf{Q}_0^T \mathbf{s}$, and $\tilde{\mathbf{V}}_0(\boldsymbol{\psi}) = \mathbf{Q}_0^T \mathbf{V}_*(\boldsymbol{\psi})\mathbf{Q}_0$.

**[A6] Flow Adjustment (Optional Known Covariate).** $\mathbf{X}_0$ may include known regressors evaluated at the sample times, principally standardized log-discharge $\ell q_i = (\log Q(t_i) - \overline{\log Q})/\operatorname{sd}(\log Q)$, optionally with seasonal interactions $\ell q_i \cos(2\pi k t_i/P)$, $\ell q_i \sin(2\pi k t_i/P)$ so the concentration–discharge slope can vary by season. Discharge is taken from the continuous gauge record at each chemistry sample time. All Case A/Case B formulas are unchanged; the covariate columns are simply projected out by $\mathbf{Q}_0$. Rationale and consequences:
* Flow-adjusted water-quality residuals still exhibit fractal scaling (e.g. analyses of WRTDS concentration residuals), so flow adjustment **complements** rather than replaces the intrinsic covariance model.
* Flow adjustment removes much of the short-timescale dilution/flushing variance; unknown-date steps (rich in high-frequency content) are expected to gain more than ramps.
* **Estimand change:** with a flow covariate, $\theta$ is a **flow-adjusted** trend or step. If discharge itself trends (e.g. climate), that part of the concentration change is attributed to flow. Every flow-adjusted result must state this, and both adjusted and unadjusted estimates are reported.
* **Identifiability guard:** the software warns when less than 5% of a fixed signal's centred variation survives projection onto the nuisance null space (e.g. a trending flow covariate nearly collinear with a ramp).
* A time-varying concentration–discharge slope (WRTDS-style) is out of scope for Stage 1; Stage 1 supports only fixed and seasonally varying slopes.

#### Case A: Fixed Forcing Signal $\mathbf{s}$ (Linear Ramp, Known-Date Step, Broken Stick)
Let $\mathbf{X}_1 = [\mathbf{X}_0, \mathbf{s}]$, $\mathbf{Q}_1 \in \mathbb{R}^{N \times m_1}$ ($m_1 = m_0 - 1$, $\mathbf{Q}_1^T \mathbf{X}_1 = \mathbf{0}$), $\mathbf{z}_1 = \mathbf{Q}_1^T \mathbf{y}$, and $\tilde{\mathbf{V}}_1(\boldsymbol{\psi}) = \mathbf{Q}_1^T \mathbf{V}_*(\boldsymbol{\psi})\mathbf{Q}_1$.

* **Case A (Flat-Prior Estimation Mode — No $\text{BF}_{10}$):** Under the intrinsic contrast likelihood on $\mathbf{z}_1$ (Kitanidis 1983) with reference prior $p(\boldsymbol{\gamma}, \theta, \sigma^2) \propto \sigma^{-2}$, the signal-consistent marginal likelihood is:
  $$p(\mathbf{z}_1 \mid \boldsymbol{\psi}, M_s) \propto \left|\tilde{\mathbf{V}}_1(\boldsymbol{\psi})\right|^{-1/2} \left(\operatorname{RSS}_1(\boldsymbol{\psi})\right)^{-m_1 / 2}$$
  where $\operatorname{RSS}_1 = \mathbf{z}_1^T \tilde{\mathbf{V}}_1^{-1} \mathbf{z}_1 \equiv (\mathbf{z}_0 - \hat{\theta}\tilde{\mathbf{s}}_0)^T \tilde{\mathbf{V}}_0^{-1} (\mathbf{z}_0 - \hat{\theta}\tilde{\mathbf{s}}_0)$, and:
  $$\theta \mid \mathbf{y}, \boldsymbol{\psi}, M_s \sim t_{m_1}\!\left(\hat{\theta}(\boldsymbol{\psi}), \; \operatorname{SE}(\hat{\theta} \mid \boldsymbol{\psi})\right)$$
  with $\hat{\theta} = (\tilde{\mathbf{s}}_0^T \tilde{\mathbf{V}}_0^{-1} \mathbf{z}_0) / (\tilde{\mathbf{s}}_0^T \tilde{\mathbf{V}}_0^{-1} \tilde{\mathbf{s}}_0)$ and $\operatorname{SE}^2 = \operatorname{RSS}_1 / (m_1 \tilde{\mathbf{s}}_0^T \tilde{\mathbf{V}}_0^{-1} \tilde{\mathbf{s}}_0)$. Integrating over the composite quadrature weights $w(\boldsymbol{\psi}) \propto a(\boldsymbol{\psi})\,p(\mathbf{z}_1 \mid \boldsymbol{\psi}, M_s)\,\pi(\boldsymbol{\psi})$ yields the marginal posterior $p(\theta \mid \mathbf{y}, M_s)$. Because $\theta$ has an improper flat prior, $\text{BF}_{10}$ is undefined and never reported here.
* **Case A-$g$ (Fixed-Signal Hypothesis Testing):** Whenever $\text{BF}_{10}$ is requested for a fixed signal, use the exact common-$\mathbf{Q}_0$ proper $g$-prior formulation below with fixed $\mathbf{s}$.
* **[A4] Case A Mode B (Frequentist, Fixed Signal):** Test $\theta = 0$ with the common-$\mathbf{z}_0$ profile likelihood ratio $T_{\text{LR}} = 2[\sup_{\boldsymbol{\psi}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_s) - \sup_{\boldsymbol{\psi}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_0)]$ (same $\ell_{\mathbf{z}_0}$ definitions as Case B Mode B, with fixed $\mathbf{s}$), calibrated by **parametric bootstrap** from ~~$\tilde{\mathbf{V}}_0(\hat{\boldsymbol{\psi}}_0)$~~ **[A17]** $\tilde{\mathbf{V}}_0(\hat{\boldsymbol{\psi}}_s)$, the covariance parameters estimated under $M_s$ (θ = 0 in the mean). The $M_0$ estimate absorbs the signal as extra persistence under the alternative and collapses power (Appendix C). The null draws use θ = 0 with $\boldsymbol{\psi}$ **refitted on every draw** ($N_{\text{boot}} \ge 1{,}000$ for real data; warp-speed inside Monte Carlo sweeps). A plug-in Wald test with estimated $\boldsymbol{\psi}$ is not used (Kackar–Harville size inflation at $N \approx 150$). The 95% CI is obtained by parametric bootstrap under $\hat{M}_s$ (refitting $\boldsymbol{\psi}$ on every draw); the interval method (percentile, basic, or studentized) is reported with the result.

#### Case B: Unknown-Date Step Intervention $\mathbf{s}_{t_0}$
* **Time-Span Trimming (Burst-Safe):** Define the candidate date set $\mathcal{T}_{\text{trim}}$ by **elapsed time** rather than observation count:
  $$\mathcal{T}_{\text{trim}} = \left\{t_0 \in [t_{\min} + \delta_{\text{trim}} T,\, t_{\max} - \delta_{\text{trim}} T] : n_{\text{left}}(t_0) \ge n_{\min},\; n_{\text{right}}(t_0) \ge n_{\min}\right\}$$
  with default $\delta_{\text{trim}} = 0.12$ ($T = t_{\max} - t_{\min}$) and $n_{\min} = \max(10, p_0 + 2)$ (optional information-balance threshold). Always report $|\mathcal{T}_{\text{trim}}|$ and its covered time span.

* **Mode A (Bayesian — Common-$\mathbf{Q}_0$ Proper $g$-Prior):** For each $t_0 \in \mathcal{T}_{\text{trim}}$, let $D_{t_0} = \tilde{\mathbf{s}}_{t_0}^T \tilde{\mathbf{V}}_0^{-1} \tilde{\mathbf{s}}_{t_0}$, $\operatorname{RSS}_0 = \mathbf{z}_0^T \tilde{\mathbf{V}}_0^{-1} \mathbf{z}_0$, and place the unit-information $g$-prior $\theta \mid \sigma^2, \boldsymbol{\psi}, t_0 \sim \mathcal{N}(0, g\,\sigma^2 / D_{t_0})$ (default $g = m_0$; hyper-$g$ sensitivity check). Integrating $(\theta, \sigma^2)$ analytically on the shared vector $\mathbf{z}_0$ gives:
  $$p(\mathbf{z}_0 \mid t_0, \boldsymbol{\psi}, M_1) = p(\mathbf{z}_0 \mid \boldsymbol{\psi}, M_0) \cdot (1 + g)^{-1/2} \left(1 - \frac{g}{1 + g}\,R^2_{t_0}(\boldsymbol{\psi})\right)^{-m_0 / 2}$$
  where $p(\mathbf{z}_0 \mid \boldsymbol{\psi}, M_0) \propto |\tilde{\mathbf{V}}_0|^{-1/2} \operatorname{RSS}_0^{-m_0 / 2}$ and $R^2_{t_0}(\boldsymbol{\psi}) = (\tilde{\mathbf{s}}_{t_0}^T \tilde{\mathbf{V}}_0^{-1} \mathbf{z}_0)^2 / (D_{t_0} \operatorname{RSS}_0)$. Conditional on $(t_0, \boldsymbol{\psi}, M_1)$:
  $$\theta \mid \mathbf{z}_0, t_0, \boldsymbol{\psi}, M_1 \sim t_{m_0}\!\left(\frac{g}{1+g}\hat{\theta}_{\text{GLS}}(t_0), \; \sqrt{\frac{g}{1+g}\cdot\frac{\operatorname{RSS}_0\left(1 - \frac{g}{1+g}R^2_{t_0}\right)}{m_0\,D_{t_0}}}\right)$$
  **Case B Quadrature Grid:** Because a real step shifts the $(\beta, f)$ mode upward under $M_0$, construct the composite dense panel as the union covering the $M_0$ mode and the top candidate $M_{t_0}$ modes (or evaluate per-$t_0$ panels alongside a high-accuracy shared $p(\mathbf{z}_0 \mid M_0)$ integral).
  **[A1] Time-Uniform Date Prior:** The candidate-date prior is uniform in **elapsed time**, not over candidates (a count-uniform prior places $\approx 92\%$ of prior mass on the $\approx 11\%$ of the window covered by a 7-hourly burst). Because the step regressor $\mathbf{1}\{t \ge t_{0,k}\}$ is identical for every true change date in $(t_{\text{prev}}(k), t_{0,k}]$, where $t_{\text{prev}}(k)$ is the last observation strictly before $t_{0,k}$, set $\pi(t_{0,k}) \propto t_{0,k} - \max(t_{\text{prev}}(k),\, t_{\min} + \delta_{\text{trim}} T)$, normalized over $\mathcal{T}_{\text{trim}}$. Applies to Mode A only (Mode B is calibrated by bootstrap).
  **Strict Reporting Separation:** Report $\text{BF}_{10}$, $P(M_1 \mid \mathbf{z}_0)$, the date distribution $p(t_0 \mid \mathbf{z}_0, M_1)$, and the **conditional-on-$M_1$** amplitude posterior $p(\theta \mid \mathbf{z}_0, M_1)$ (median, 95% CrI, $P_{\text{tail} \mid M_1}$) without mixing $M_0$'s point mass at zero into $P_{\text{tail}}$.

* **Mode B (Frequentist — Common-$\mathbf{z}_0$ Profiled `sup-LR` & Parametric Bootstrap):**
  Never compare REML likelihoods across different $M_{t_0}$ contrast spaces $\mathbf{Q}_1(t_0)$ (which adds a date-dependent design log-determinant tilt). Evaluate the profile likelihood strictly on the **common** $m_0$-dimensional contrast vector $\mathbf{z}_0 \sim \mathcal{N}(\theta \tilde{\mathbf{s}}_{t_0}, \sigma^2 \tilde{\mathbf{V}}_0(\boldsymbol{\psi}))$, profiling $\theta$ analytically by GLS and $\sigma^2$ by $\hat{\sigma}^2 = \operatorname{RSS}_1(t_0; \boldsymbol{\psi})/m_0$:
  $$\ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_{t_0}) = -\frac{1}{2}\ln\left|\tilde{\mathbf{V}}_0(\boldsymbol{\psi})\right| - \frac{m_0}{2}\ln\!\left(\frac{\operatorname{RSS}_1(t_0; \boldsymbol{\psi})}{m_0}\right)$$
  $$\ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_0) = -\frac{1}{2}\ln\left|\tilde{\mathbf{V}}_0(\boldsymbol{\psi})\right| - \frac{m_0}{2}\ln\!\left(\frac{\operatorname{RSS}_0(\boldsymbol{\psi})}{m_0}\right)$$
  $$T_{\text{sup-LR}} = 2 \max_{t_0 \in \mathcal{T}_{\text{trim}}} \left[\sup_{\boldsymbol{\psi} \in \mathcal{D}_{\text{CND}}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_{t_0}) - \sup_{\boldsymbol{\psi} \in \mathcal{D}_{\text{CND}}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_0)\right]$$
  Calibrate $p$-values via mask-exact parametric bootstrap from $\tilde{\mathbf{V}}_0(\hat{\boldsymbol{\psi}}_0)$, repeating the full parameter fit and trimmed date scan on every draw (**[A17]** whether Case B also gains from simulating under the best-date alternative's $\hat{\boldsymbol{\psi}}$ is open; Case B kept $\hat{\boldsymbol{\psi}}_0$, with pilot size 2.5–4.5%) ($N_{\text{boot}} \ge 1{,}000$ for real-data runs; **warp-speed bootstrap** of Giacomini, Politis & White 2013 inside large Monte Carlo sweeps).
  **Post-Selection Interval Policy:** For an unknown-date step, either construct unconditional post-selection intervals by bootstrapping the full select-then-estimate pipeline, or explicitly label the profile interval as `ci_95_cond_t0_hat` (conditional on the selected date $\hat{t}_0$).
  **[A11] Selection bias in the bootstrap interval.** The implemented pipeline simulates from $\hat{\theta}(\hat{t}_0)$, which the date search inflates (winner's curse). In the audit probe (monthly $N = 120$, $\beta = 1.2$, true $\theta = 0$, 40 replicates), the selected-date estimate averaged $|\hat{\theta}(\hat{t}_0)| = 2.3$, about one noise SD. A percentile interval re-applies this bias. The software now returns both the percentile interval (`ci_95_post_selection`) and the basic, reflected interval (`ci_95_post_selection_basic`) from the same draws, together with the raw draws, and labels both as provisional. The calibration pilot (notebook 03) measures their coverage at $\theta = 0$ and at $\theta \ne 0$. If neither meets gate 3, evaluate in order: (a) inverting the sup-LR test over $\theta$; (b) a bias-corrected (iterated) bootstrap; (c) reporting only `ci_95_cond_t0_hat`, explicitly labelled as conditional.

#### Strict Terminology Rules
* **Mode A (Bayesian):** Posterior median, 95% credible interval (CrI), posterior tail probability $P_{\text{tail}}$ (or $P_{\text{tail} \mid M_1}$), Bayes factor $\text{BF}_{10}$ (Case B / Case A-$g$ only), $P(M_1 \mid \mathbf{z}_0)$. Never call $P_{\text{tail}}$ a $p$-value.
* **Mode B (Frequentist):** ML/REML/GLS estimate, 95% confidence interval (CI; labeled conditional if post-selection), bootstrap-calibrated $p$-value. Never call a CI a credible interval or treat normalized profile likelihood as a posterior.

---

### 2.4 Stage 0 Numerical Verification Gate (`test_stage0_proofs.py`)
Before coding Stage 1 benchmarks, run `test_stage0_proofs.py` verifying:
1. **Strict CND & Conditioning:** Minimum eigenvalues and condition numbers $\kappa(\tilde{\mathbf{V}})$ across $\mathcal{D}_{\text{CND}}$ on irregular and 7-hourly burst masks, confirming decoupled $\alpha_f$ achieves condition numbers $\le 10^{10}$ on realistic hydrological $(\beta, \alpha_f)$ pairs (with documented jitter fallback above $10^{10}$).
2. **Condition-Scaled Algebraic Identities:** Agreement between $\mathbf{Q}_1$ $\operatorname{RSS}_1$ and $\mathbf{Q}_0$ GLS residuals within relative tolerance $10^2 \cdot \kappa(\tilde{\mathbf{V}}) \cdot \epsilon_{\text{mach}}$; smooth continuity across $\beta = 1$; verification that common-$\mathbf{z}_0$ `LR` has null mean $\approx 1$ across all trimmed dates (unlike REML-difference tilt).
3. **Prior Integrability & Composite Quadrature Convergence:** Stability of Mode A posterior as $|\zeta_{\max}|$ increases from $10$ to $16$; nested panel-halving convergence ($\le 1\%$ posterior SD on $\theta$/CrI, $\le 10^{-3}$ on probabilities) at both $N = 120$ and $N = 1{,}500$; verification of time-span trimming on 7-hourly and daily burst masks.
4. **[A10] Independent quadrature reference.** The convergence check in item 3 compares two grids built on the *same* panel layout, so it cannot detect a mode that both grids miss. On at least three small-$N$ cases (one bimodal in $(\beta, f)$, one with $\beta$ near a bound, one burst mask), compare Mode A summaries against an independent reference, either a brute-force dense tensor grid or long MCMC runs, to the same tolerances.
5. **[A10] Evidence policy.** Until the §3.4 gates pass, no document, README or output may describe FGTA results as "calibrated". Passing tests demonstrate internal consistency, not statistical validity.

---

## 3. Stage 1: Standalone Univariate Core Prototype & Benchmark (**GO**)

Implement **only** the univariate inference core first. Do not build censoring, the Hydrologic Interferometer, or Kalman approximations until Stage 1 passes its exit gates.

### 3.1 Minimal Package Blueprint & API
```text
fgta_stage1/
├── pyproject.toml                  # Dependencies: numpy, scipy (pandas optional)
├── src/fgta/
│   ├── __init__.py
│   ├── data.py                     # IrregularSeries, replicate/gap audit, design matrices
│   ├── variograms.py               # Decoupled roughness variogram, anchored f-nugget
│   ├── contrasts.py                # Layer 1 geometry-normalized wavelet contrasts
│   ├── likelihood.py               # Contrast-space Q_1 REML, common-Q_0 g-prior & sup-LR
│   ├── quadrature.py               # Non-overlapping composite Simpson + inner alpha_f GL
│   ├── matched_filter.py           # Case A, Case A-g, Case B (Mode A & Mode B bootstrap)
│   └── signals.py                  # LinearRamp, StepChange, BrokenStick, UnknownStep
├── tests/
│   ├── test_stage0_proofs.py       # Stage 0 numerical proof, conditioning & LR-tilt checks
│   └── test_stage1_core.py         # Replicates, burst trimming, tau_0 & Mode A/B contracts
└── benchmarks/
    ├── generators.py               # Neutral DGPs (10x-embedded FFT, fGn/fBm, OU/Matern beta=1)
    ├── competitors.py              # Oracle, Regularized Switching, CARFIMA, Chang, Hartl, LB11, MK
    └── run_stage1_mc.py            # Warp-speed MC harness (N_MC = 3,000)
```

```python
import fgta

# Mode A: Bayesian Adaptive Composite Quadrature (Decoupled Roughness)
res_a = fgta.analyze_univariate(
    t=dates,
    y=log_no3,
    signal=fgta.signals.UnknownStep(time_trim_frac=0.12),  # Time-span trimming
    seasonality="modulated",                               # "none", "stationary", "modulated"
    tau0_days=1.0,
    delta_ref_days=30.0,                                   # Fixed physical reference lag
    roughness="decoupled",                                 # Free alpha_f in D_CND
    inference="bayesian_quadrature",
)
# Outputs (Case B): bf10, p_m1, posterior_date_probs, theta_median_m1, cri_95_m1,
#                   p_tail_m1, beta_median, beta_contraction, alpha_f_median,
#                   f_nugget_median, n_candidates, trim_span, quad_rel_err

# Mode B: Frequentist Common-z0 Sup-LR & Parametric Bootstrap
res_b = fgta.analyze_univariate(
    t=dates,
    y=log_no3,
    signal=fgta.signals.UnknownStep(time_trim_frac=0.12),
    seasonality="modulated",
    tau0_days=1.0,
    delta_ref_days=30.0,
    roughness="decoupled",
    inference="frequentist_bootstrap",
    n_boot=1000,
)
# Outputs: estimate, ci_95_cond_t0_hat, ci_95_post_sel_boot, p_value_boot,
#          t_stat_sup_lr, beta_mle, alpha_f_mle, f_nugget_mle
```

### 3.2 Layer 1 Geometry-Normalized Contrast Diagnostic
1. For log-spaced window widths $\tau$, form local nuisance basis $\mathbf{B}_k = [1, u, u^2]$ for $\tau \lt 1.0\text{ yr}$ and $[1, u, u^2, \cos(2\pi t), \sin(2\pi t)]$ only for $\tau \ge 1.0\text{ yr}$ (avoiding short-window harmonic collinearity), with null space $\mathbf{N}_k$.
2. Project a centered Mexican-hat template $\boldsymbol{\psi}_k$ onto $\mathbf{N}_k$: $\mathbf{w}_k = \mathbf{N}_k \mathbf{N}_k^T \boldsymbol{\psi}_k / \|\mathbf{N}_k^T \boldsymbol{\psi}_k\|_2$.
3. **Geometry Audit & Normalization:** Because $\|\mathbf{w}_k\|_2 = 1$ holds white-noise variance constant at $\sigma^2$ while correlated variance scales with local sampling density $\nu$ (yielding expected log-slope $\beta/2$ for correlated fluctuations and $0$ for white noise), compute the theoretical correlated contrast variance $v_{\text{corr}, k} = \mathbf{w}_k^T (-\mathbf{\Gamma}_{\beta_{\text{pilot}}}) \mathbf{w}_k$ relative to a uniform reference layout. Flag windows where $v_{\text{corr}, k}$ departs from uniform by $\gt 25\%$, and normalize contrasts by $\sqrt{v_{\text{corr}, k} / v_{\text{unif}}(\tau)}$ before computing centered MAD $\hat{S}(\tau) = 1.4826 \cdot \operatorname{median}_k(|c_k - \operatorname{median}(c)|)$. (Optionally offer $\Delta t$-quadrature-weighted templates where correlated variance is density-independent and white noise scales as $1/(\nu\tau)$, stating both theoretical slopes explicitly.)

### 3.3 Stage 1 Uncircular Benchmark Protocol
* **Calibration DGPs (Gated):**
  1. **Extended-Domain Spectral Synthesis:** Continuous $1/f^\beta$ synthesis on an extended span $\ge 10 \times T$ sliced to an interior window of length $T$ (eliminating circular FFT periodicity and low-frequency loss for $\beta \ge 1$), evaluated on target irregular masks. **[A3]** For $\beta \le 1$ a continuous $\omega^{-\beta}$ spectrum has infinite variance, so the synthesis sub-grid spacing (the high-frequency cutoff) is an explicit DGP parameter, recorded alongside $\beta$ in every benchmark cell.
  2. **Exact fGn / fBm + Dense Multi-Decade OU/Matérn at $\beta = 1.0$:** Continuous-time fBm increments over a fixed short lag $\delta$ for $\beta \lt 1$ (**[A3]** $\delta$ acts as the high-frequency cutoff and is recorded alongside $\beta$ in every cell), exact fBm for $\beta \gt 1$, and a dense log-uniform multi-decade OU/Matérn superposition (rates spanning $\ge 3$ decades beyond both ends of the record) specifically providing a second neutral generator at $\beta = 1.0$ where standard fGn/fBm are degenerate.
  3. **Decoupled FGTA Variogram:** Correctly specified sanity cell (including mismatched-roughness burst tests, e.g., true $\beta = 1.9, \alpha_f = 1.0$).
* **Robustness & Boundary DGPs (Reported, Not Hard-Gated):**
  4. **Broken Power Law:** Finite low-frequency correlation rollover (outside the pure power-law family).
  5. **Boundary White Noise ($\beta = 0.0$):** Explicitly outside the open model domain $(0, 3)$.
* **Sampling Masks & Parameters:**
  * Core Calibration Grid = **96 cells**: 8 truth $\beta \in \{0.2, 0.5, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4\}$ $\times$ 4 masks (regular monthly $N = 150$, jittered monthly with multi-month gaps, quarterly $\to$ monthly cadence switch, monthly + 1-year 7-hourly/daily burst around intervention) $\times$ 3 calibration DGPs at $\tau_0 = 1\text{ d}$.
  * Dedicated **$\tau_0$ Sensitivity Grid** (24 cells across $\tau_0 \in \{1\text{ d},\, 0.25\times\text{median lag},\, 0.5\times\text{min lag}\}$), **Replicate-Noise Recovery Check**, and **Roughness Ablation** (decoupled $\alpha_f$ vs. fixed $\alpha_f = 1$ vs. coupled $\alpha_f(\beta)$).
* **Competitor Suite (Split Strictly by Valid Domain):**
  * **Full $\beta \in (0, 2.4]$ Comparison:** (1) **Oracle GLS** (known covariance), (2) ~~**Normalized $\tau_0$-Regularized REML Switching Baseline** (regularized generalized-Cauchy $\beta \lt 1$, regularized de Wijs $\beta = 1$, regularized power variogram $\beta \gt 1$, sharing FGTA's $\tau_0$ crossover so $\beta \approx 1$ comparison is completely fair),~~ **[A2] REML Regime-Selection Baseline:** the FGTA family with REML selection of the regime ($\beta \lt 1$ / $\beta = 1$ / $\beta \gt 1$) and inference **conditional on the selected regime**. Expected to give nearly identical point performance; it tests marginalization across $\beta = 1$ versus regime selection and is not the primary evidence of novelty, (3) **FGTA Stage 1 (Mode A & Mode B)**.
  * **$\beta \in (0, 2.0)$ Extended Comparison:** (4) **Lennartz & Bunde (2011)** DFA2-calibrated surrogate test (**[L]** closed-form Student-$t$ significance law for record lengths 400–2200 in Tamazian, Ludescher & Bunde 2014, i.e. ≥ 33 years of regular monthly data) (valid across $\alpha \in (0.5, 1.5)$, i.e., $\beta \in (0, 2)$).
  * **Regular-Grid Sub-Benchmark ($\beta \in (0, 2.4] \setminus \{1\}$):** (5) **Chang, Perron & Xu (2022)** robust fractional trend test and (6) **Hartl (2026)** fractional unobserved-components model.
  * **$\beta \lt 1$ Stationary Sub-Benchmark:** (7) **CARFIMA / stationary fGn-GLS** (Tsai & Chan 2005), (8) **Self-Normalized Wilcoxon** (Betken 2016), (9) **Hamed–Rao (1998) / Hamed (2008) MK4**, and (10) **Seasonal Mann–Kendall**.
* **[A6] Flow-Adjustment Cells (Reported, Not Hard-Gated):** (i) DGPs with $\log C = b\,\ell q + \theta s + \varepsilon$ ($b \in \{0, 0.5, 1.5\}$) on the monthly and burst masks, fitted with and without the flow covariate, reporting step/ramp RMSE, SE inflation versus the no-flow oracle, Type I error, and the change in $\hat\beta$; (ii) a trending-flow cell (flow ramp correlated with the trend signal) documenting estimand change and the identifiability warning. Real-data demonstration: flow-adjusted versus unadjusted trends on Plynlimon and a New Zealand monitoring site.
* **[A12] β-Recovery Study (Reported, Not Hard-Gated).** β is estimated jointly in both modes (Mode B maximum likelihood, Mode A marginal posterior) and is of scientific interest in its own right. For example, Kirchner & Neal (2013) report spectral slopes of $1.05 \pm 0.15$ (mean ± SD) for 45 stream solutes at Plynlimon. The study has three parts:
  1. **Synthetic, known β:** the three neutral generators × masks × $\beta \in \{0.3, 0.6, 0.9, 1.0, 1.2, 1.5, 1.8, 2.2\}$ × nugget levels. Estimators: FGTA ML with an asymptotic profile-likelihood 95% interval (`fgta_stage1.fit_scaling`); Mode A posterior mean, median and CrI; and two non-FGTA comparators, the Lomb–Scargle log-log slope (expected to be biased low on irregular red noise; Kirchner 2005) and the Haar fluctuation slope (Lovejoy & Schertzer 2012). Metrics: bias, RMSE and interval coverage of β by cell. The audit probe already found an upward pull at monthly $N = 120$ with true $\beta = 1.2$: posterior mean 1.45 and ML estimate 1.29. The uniform prior on $[0.02, 2.90]$ dominates when contrasts carry little low-frequency information, so posterior-mean β must not be reported without its CrI and its prior-to-posterior contraction.
  2. **Literature reproduction:** reanalyse the public Plynlimon 7-hourly data (Neal, Kirchner & Reynolds 2013, EIDC doi:10.5285/551a10ae-b8ed-4ebd-ab38-033dd597a374) and weekly data (doi:10.5285/44095e17-43b0-45d4-a781-aab4f72da025) per solute, and compare with Kirchner & Neal (2013). Their estimates came from a spectral method, not likelihood, so agreement is expected within their reported spread, not exactly. Repeat on New Zealand NRWQN monthly records.
  3. **Reporting rule:** every reported β carries its interval, the band of time scales the data actually inform (shortest lag to record span) and the contraction statistic.
* **[A13] Scale-Dependent β (Scaling Breaks; Reported, Not Hard-Gated).** In natural systems the spectral slope often changes at a characteristic frequency: loss of 1/f scaling below about 1/yr for some Kervidy-Naizin solutes (§4.0), discharge spectra breaking at days to weeks (§4.5), and the weather/macroweather/climate regimes of atmospheric series. Consequences for a single-β model:
  * The single-β Gaussian likelihood converges to the pseudo-true β that minimizes Kullback–Leibler divergence. Most Fourier frequencies, and hence most of the information, lie at short time scales, especially with high-frequency bursts, so $\hat{\beta}$ tracks the high-frequency slope. The standard error of a ramp or step, however, is governed by spectral density near $1/T$.
  * **Spectrum flattens at low frequency** ($\beta_{\text{lo}} < \beta_{\text{hi}}$): the single-β model overstates long-scale variance, so intervals are conservative and power is lost (detection times are overestimated).
  * **Spectrum steepens at low frequency** ($\beta_{\text{lo}} > \beta_{\text{hi}}$): it understates long-scale variance, so intervals are anti-conservative and trends are falsely detected. Burst sampling makes this worse.
  * The parametric bootstrap does not repair either case, because it simulates from the misspecified fitted model.
  * **Actions:**
    * (a) **Diagnostics:** a band-by-band local-slope plot (Haar fluctuations). Naive periodogram slopes in the lowest decade of a record are biased low (audit: 0.41–0.45 for true 0.5, all generators), so an apparent low-frequency flattening in a periodogram is not by itself evidence of a break.
    * (b) **Model (experimental):** an OU-mixture broken power law (prior art: Sørbye, Myrvoll-Nilsen & Rue 2019 approximate fGn by four weighted AR(1) components at $O(n)$ cost), $\gamma(\Delta) = \sum_k v_k (1 - e^{-\lambda_k \Delta})$ with log-spaced rates and $v(\lambda) \propto \lambda^{1-\beta}$ piecewise about $\lambda_c = 2\pi/\tau_c$ (`fgta_stage1.fit_broken_scaling`). It is a valid variogram by construction (a Bernstein function of the lag) for both break directions, with local slopes in $(0, 2)$. The break LR has no $\chi^2$ reference because $\tau_c$ is unidentified under the null (the Davies problem), so it is calibrated by parametric bootstrap. For flattening breaks with $\beta_{\text{hi}} > 1$ only, a composition $g_{\kappa_2} \circ g_{\kappa_1}$ of Box-Cox Bernstein functions stays inside the FGTA family (low-frequency exponent $b_{\text{lo}} = \kappa_2\, b_{\text{hi}}$, $\kappa_2 < 1$).
    * (c) **Benchmark cells:** break scenarios $(\beta_{\text{hi}}, \beta_{\text{lo}}, \tau_c) \in \{(1,1,\cdot), (1.5,0.5,1\text{ yr}), (0.5,1.5,1\text{ yr}), (1.5,0.5,30\text{ d}), (0.5,1.5,30\text{ d})\}$ × monthly and daily-burst masks. Use the OU-mixture generator, whose covariance is known, as the oracle. Report the size of the single-β FGTA test, SE calibration against the oracle, $\hat{\beta}$, and the same metrics for OU-GLS, Mann–Kendall, Seasonal Kendall and the broken fit.
    * (d) **Estimand language:** FGTA's β is the *effective* β over the informed band. When a break is detected, report β by band and treat the single-β trend inference as conditional on the stated model.
    * β varying in *time* (a covariance structural break) is out of scope for Stage 1 and is added to the Stage 3 robustness suite.
* **[A14] Practitioner Baselines Across the Full β Range.** Add (11) **OU/CAR(1)-GLS** (REML, exponential covariance plus nugget, plug-in t-test), the standard short-memory model for irregular data, and run (9)–(10) Mann–Kendall and Seasonal Kendall across **all** β cells, not only β < 1, because their size inflation under persistence is the motivating claim of §1. Implemented in `benchmarks/competitors.py`.
* **[A16] β < 1 on Grab Samples: Aliasing, the τ0 Bias, and What It Means for Trend Tests.**
  * **Two separate effects.** (i) *Aliasing:* if $1/f^\beta$ variability continues below the sampling interval, power above the sampling Nyquist frequency folds back as near-white noise (Kirchner 2005). For monthly sampling of a spectrum that continues to 1 h, the aliased share of variance is about 98/79/50/21/2% at β = 0.4/0.8/1.0/1.2/1.6. No estimator can recover β from that share; it shows up as a large nugget fraction and a wide β interval. (ii) *τ0 bias:* a model limitation (§2.1 [A16]). When the series is strongly correlated between samples, β is biased by an amount that depends on the arbitrary τ0, and the bias does not shrink with record length.
  * **Evidence so far** (Appendix C): oracle exact ML on 150 monthly values has SD(β̂) 0.07–0.13, so record length alone is not the bottleneck. FGTA with τ0 = 1 d is unbiased (≤ 0.1) for β ≥ 1.2. For β < 1 without aliasing, its bias is about +0.3 at τ0 = 1 d and −0.24 to −0.40 at τ0 = 30 d, at both N = 150 and 360. With aliasing the bias is near zero, but the SD is 0.3–0.85 and does not improve from N = 150 to 360.
  * **Trend tests.** "β < 1, so Mann–Kendall is fine" is **false**. What inflates a trend test's size is low-frequency power at the scale of the record relative to the noise, not the lag-1 correlation and not β < 1 as such. In the size study (Appendix C), MK was valid only at β = 0.4 with aliasing (6%). At β = 0.8 with aliasing, the lag-1 autocorrelation was just 0.08, yet MK rejected 29%. A short-lag diagnostic cannot clear MK. Because β is weakly identified exactly in this regime, trend inference must not rest on a plug-in β. The plug-in t-test at the M1 estimate rejected 15–17% for aliased β ≥ 0.8 and for β = 1.2, because the fitted ramp absorbs low-frequency noise and β̂ falls (A12). Mode A marginalises over β; Mode B uses the bootstrap. Report `trend_se_across_beta` (trend SE at every β in the 95% profile interval). The least favourable SE across the interval held size at 0–5% in every cell except aliased β = 0.8 (10%).
  * **The hard regime.** Aliased $1/f$ noise with β ≈ 0.8–1.0 in monthly data is where every method in the study struggled. β is not identified (interval width 1.8–2.45), the monthly series looks nearly white at short lags, and there is still enough low-frequency power to produce false trends. The remedies are information, not estimators: a burst of denser sampling (the burst mask, A15), a β prior pooled across solutes or sites (e.g. Kirchner & Neal's 1.05 ± 0.15) in Mode A, or the conservative worst case over the β interval.
  * **Actions.** (a) Notebook 01 §5–6: τ0 × sampling × N study with oracle, and false-positive rates of MK, SK, OU-GLS and FGTA (plug-in and worst case over the β interval) at β ∈ {0.4, 0.8, 1.0, 1.2}, with and without aliasing. (b) Model fix candidates were tested on 2026-12-05 (Appendix C), and **neither removes the bias**. *Free τ0* (`fit_scaling(tau0="free")`, ML within (0.01 d, median sampling interval)) flipped the β < 1 bias to −0.21 to −0.35 at N = 150 and 360, with 2–4× the spread. It also degraded β ≥ 1.2 (bias −0.05 to −0.15, spread +40–80%), and τ̂0 sat on its upper bound in 23–73% of runs. On one series, the log-likelihood varied by only about 1.7 nats over β ∈ [0.02, 0.8] × τ0 ∈ [0.01, 30] d. The *OU-mixture single-slope fit* (A13) had bias +0.40 / +0.45 at β = 0.4 / 0.8, because its fastest rate is also fixed. **Conclusion:** from grab samples alone, β < 1 is not separately identifiable from the correlation amplitude between samples. A fixed timescale buys precision by convention, and freeing it removes most of the information. The oracle's precision (SD 0.06–0.13) comes from knowing fGn's rigid link between amplitude and exponent, so it is not an achievable floor for natural series. **Decision:** keep τ0 = 1 d as the default (best overall, unbiased for β ≥ 1.2); keep `tau0="free"` as an opt-in sensitivity check only. Identifying β < 1 needs data at lags below the grab interval (burst sampling, A15; or sensor records). (c) FGTA does not report a site-level β < 1 from grab samples alone. Pooling simultaneously sampled solutes does not change this: with τ0 fixed it makes β < 1 confidently wrong, and with τ0 free it gives only a coarse band (Appendix C). Never pool β < 1 across series with τ0 fixed. β < 1 is reported as "below 1 or not identified", with the interval, the nugget fraction and the aliasing caveat. (d) For the literature reproduction (A12, notebook 04), estimate β from the densest available record (weekly or sub-daily), not from monthly subsamples.
* **Monte Carlo Budget:** $N_{\text{MC}} = 3{,}000$ realizations per cell ($\text{SE} \approx 0.40\%$ at $\alpha = 0.05$). Use the **warp-speed bootstrap** (Giacomini, Politis & White 2013) inside large Mode B MC sweeps, with full $N_{\text{boot}} \ge 1{,}000$ rescanning on targeted confirmation cells and real data.
* **[A15] Compute Plan and Pilot-Before-Grid.**
  1. **Threads:** set BLAS to one thread for $N \lesssim 500$ and parallelize over replicates. At $N = 150$ the audit measured 11.6 ms per likelihood evaluation with multithreaded BLAS against 1.1 ms single-threaded, and an ML fit of β fell from 14 s to 1 s.
  2. **Householder projection:** at $N = 1{,}403$ the dense $\mathbf{Q}^T\mathbf{\Gamma}\mathbf{Q}$ product is about 70% of the per-node cost (0.15 of 0.22 s). Applying the $p$ reflectors of the existing pivoted QR gives the identical basis at $O(N^2 p)$, an expected speedup of about 3×.
  3. **$\alpha_f$ collapse:** on grab-sample masks, where the minimum lag is much larger than $\tau_0$, $\alpha_f$ is nearly unidentified (audit, monthly $N = 150$: log-likelihood range 0.2–1.2 nats across $\alpha_f$, less than the 1–2 nat spread between replicates). There, use 3 inner nodes or integrate analytically to the prior; keep 7/13 nodes for burst masks, where the range is about 14 nats.
  4. **Pilot first:** run 6–12 cells at $N_{\text{MC}} \approx 200$–300 (notebook 03) to catch gross miscalibration before committing compute to the full grid.
  5. **Burst cells:** use the daily-burst mask ($N \approx 504$) for Mode B Monte Carlo. Keep the 7-hourly mask ($N \approx 1{,}400$) for targeted confirmation cells and for Mode A at reduced $N_{\text{MC}}$, stating the standard error.
  6. **Warp-speed coverage for Case B:** pool roots with sign alignment, $\operatorname{sign}(\hat{\theta})(\theta^* - \hat{\theta})$, because the selection bias follows the sign of $\hat{\theta}$. Confirm with full per-replicate bootstraps on a few cells.
  7. **Actual code layout** (supersedes the §3.1 blueprint): `src/fgta_stage1/{variograms, reml, matched_filter, covariates, scaling}.py`, `benchmarks/{generators, beta_estimators, competitors, experiments}.py`, `notebooks/00`–`04`.

### 3.4 Harmonized Stage 1 Exit Gates (Explicit Calibration Set)
Applied to the **96-cell Core Calibration Grid** (with $\pm 3.8\,\text{SE}$ per-cell bounds providing family-wise pass probability $\approx 95\%$ even if extended up to 384 cells):
1. **Frequentist Size (Mode B, Null $\theta = 0$, Case A & Case B):** (**[A4]** Case A via the bootstrap-calibrated common-$\mathbf{z}_0$ profile LR of §2.3.)
   * ~~Pooled MAD from $5.0\% \le 0.40\text{ pp}$;~~ **[A5]** Pooled MAD from $5.0\% \le 0.60\text{ pp}$ **and** mean signed deviation $|\overline{\text{err}}| \le 0.35\text{ pp}$ (an exact test already has expected pooled MAD $0.32\text{ pp}$ at $N_{\text{MC}} = 3000$, and two of the three calibration DGPs lie outside the FGTA family); every calibration cell within $[3.5\%, 6.5\%]$.
2. **Bayesian Coverage (Mode A, Case A Ramps & Known-Date Steps, at Both $\theta = 0$ and $\theta \neq 0$):**
   * ~~Harmonized pooled MAD from $95.0\% \le 0.40\text{ pp}$;~~ **[A5]** Pooled MAD from $95.0\% \le 0.60\text{ pp}$ **and** mean signed deviation $|\overline{\text{err}}| \le 0.35\text{ pp}$; every calibration cell within $[93.5\%, 96.5\%]$.
3. **Unknown-Date Step Calibration (Mode A, Case B):**
   * Since $\theta = 0$ has no true date, gate Case B on null $\text{BF}_{10}$ / $P(M_1 \mid \mathbf{z}_0)$ empirical false-alarm calibration, alternative-model ($\theta \neq 0$) date localization accuracy, and conditional-on-$M_1$ coverage when the true step is localized.
   * **[A11]** Frequentist Case B: sup-LR bootstrap size within the gate 1 bounds, and post-selection interval coverage within $[93.5\%, 96.5\%]$ at $\theta = 0$ and at two non-zero step sizes.
4. **Efficiency & Value Over Baselines:**
   * Quantify SE calibration ratio, 95% interval-width inflation, and misspecified RMSE relative to Oracle GLS.
   * Demonstrate competitive or superior stability/power relative to the Regularized Switching Baseline near $\beta = 1$, unbiased $\hat{\beta}$ on burst masks with mismatched roughness, and clear power gains on burst-sampled steps over rank/DFA2 baselines without compromising size.

---

## 4. Stage 2: Hydrologic Interferometer Redesign Blueprint (**HOLD** Until Stage 1 Clears)

Before any Stage 2 code is written, produce a standalone **Stage 2 Design Note** closing all four redesign requirements:

1. **Bounded Causal Deterministic Transfer Operator & Space-Consistent Model 1B:**
   * Replace v3's diluted statistical smoother $\mathbf{A}\tilde{\mathbf{s}}_R$ and unbounded fractional integration ($\propto t^{\Delta d}$ on a step) with a **bounded causal transit-time / tempered fractional / gamma convolution operator** $\mathcal{H}_\psi$ consistent with catchment travel-time distributions.
   * Apply $\mathcal{H}_\psi$ to the continuous forcing $s_R(\cdot)$, evaluate at target timestamps $\mathbf{t}_Y$, and project cleanly into target contrast space:
     * **Model 1A (Unforced-Reference Attribution, user-asserted $\theta_R \equiv 0$):**
       $$\mathbf{z}_{0,R} = \tilde{\mathbf{e}}_R, \qquad \mathbf{z}_{0,Y} = \theta_Y \tilde{\mathbf{s}}_{0,Y} + \tilde{\mathbf{e}}_Y$$
     * **Model 1B (Joint Forced / Differential Attribution):**
       $$\mathbf{z}_{0,R} = \theta_R \tilde{\mathbf{s}}_{0,R} + \tilde{\mathbf{e}}_R, \qquad \mathbf{z}_{0,Y} = \theta_{\text{extra}} \tilde{\mathbf{s}}_{0,Y} + \theta_R\,\mathbf{Q}_{0,Y}^T\left[\mathcal{H}_\psi s_R\right](\mathbf{t}_Y) + \tilde{\mathbf{e}}_Y$$
   * State explicitly whether stochastic cross-covariance $\mathbf{\Omega}_{YR}(\psi)$ is generated by the same physical kernel $\mathcal{H}_\psi$ or parameterized separately.
2. **Full Joint Information Matrix & Attribution Reporting:**
   * Because $\psi$ enters the mean vector, mean–covariance orthogonality does not hold. Compute the **full joint Fisher information** over $(\theta_R, \theta_{\text{extra}}, \psi)$ and test identifiability ridges among $(\psi, \beta_V, \tau)$ via profile likelihoods.
   * Separate statistical identifiability from causal attribution in reporting: output `DIFFERENTIAL_DETECTED` / `DIFFERENTIAL_NOT_DETECTED` alongside `COMMON_MODE_PRESENT_CAUSE_UNATTRIBUTED` whenever $\theta_R$ is non-null.
   * Replace untestable "zero bias" language with explicit quantitative gates (e.g., common-mode dilution bias $|\text{bias}(\hat{\theta}_{\text{extra}})| \lt 0.1\,\text{SE}$).
3. **Covariance Unification or $\beta$-Adaptive Matérn-3/2 Calibration:**
   * Prefer building the bivariate cross-variogram directly within Stage 1's decoupled intrinsic family (consistent $\tau_0$ and $\alpha_f$).
   * If a Matérn-3/2 spectral mixture is used for lags and Kalman scaling, treat it as a separate stationary model with its own full null calibration, unified $\tau_0$ convention, and **$\beta$-adaptive rate margins** keeping omitted spectral tail masses below $1\%$ across the target band (verified directly on covariance, cross-covariance, and $\hat{\theta}$/SE accuracy).
4. **Step-Safe Calibration & Real-World Empirical Order:**
   * Protect transfer estimation from unknown-date steps via **joint-likelihood profiled step scanning** or **time-ordered sequential/Kalman prediction innovations** (never raw irregular increments or $\mathbf{Q}_0$-scrambled residuals), tested against explicit transfer-bias and step-attenuation tolerances.
   * Test sequentially: (a) synthetic latent processes, (b) **paired control catchments** (same analyte across undisturbed vs. disturbed basins, including New Zealand surface-water and groundwater networks), and (c) intra-site conservative vs. reactive tracers on Plynlimon (**20-year weekly** and **22-month 7-hourly** archives analyzed strictly separately with non-overlapping validation windows and seasonally modulated diurnal cycles) and Kervidy-Naizin. Treat empirical failure of high-to-low frequency transfer on reactive solutes as a publishable scientific result.

### 4.0 [A7] Stage 2 Entry Go/No-Go: Band-by-Band Coherence Pilot (Run Before the Design Note)

Before any Stage 2 modelling, quantify whether a reference variable can cancel fractal noise **at trend-relevant timescales**:
* **Pairs:** flow-adjusted concentration residuals versus (a) the log-discharge history, and (b) candidate conservative tracers at the same site (Cl vs NO₃, SO₄, DOC), on the Plynlimon 7-hourly and weekly archives (analysed separately) and at least one New Zealand site.
* **Method:** cross-spectral (or wavelet) coherence $r^2(\omega)$ by band, from hours to multi-year, using methods valid for irregular sampling, with significance assessed by phase-randomized surrogates. Similar spectral slopes do **not** imply coherence; coherence must be measured directly.
* **Why bands matter:** under Model 1A the trend variance falls by $(1 - r^2)$ at the frequencies that carry the trend, and detection time scales as $\text{variance}^{1/(3-\beta)}$. For example $r = 0.7$ gives about −29% detection time at $\beta = 1$; $r = 0.3$ gives about −5%. Some solutes lose 1/f scaling below 1/year (Kervidy-Naizin SO₄, NO₃, DOC), so low-frequency coherence is solute-specific.
* **Reference-trend check:** test each candidate reference for its own trend (road salt, fertilizer KCl, deposition change) before any $\theta_R \equiv 0$ assumption.
* **Decision rule:** proceed to the Stage 2 Design Note only for pairs with $r \gtrsim 0.7$ at annual-and-longer bands **and** (for Model 1A) no detectable reference trend. Otherwise record the coherence map as a result (where cross-scale transfer fails is publishable) and keep Stage 1 with flow adjustment (A6) as the operational method.

### 4.5 [A8] Flow as a Jointly Modelled Fractal Reference (Models 1A-F / 1B-F)

If A7 shows coherence between the flow history and flow-adjusted residuals beyond what the contemporaneous covariate (A6) captures, extend the interferometer with discharge as the reference series $R$:
* **Advantages over chemical tracers:** (1) discharge is observed (near-)continuously, so the grids are asynchronous and the SUR zero-gain result (identical timestamps and regressors) does not apply; the model can use antecedent and lagged flow, not only same-time values; (2) a climate-driven flow trend $\theta_R$ is well estimated from the dense record (Model 1B-F), so the risky $\theta_R \equiv 0$ assumption is not needed for the flow's own trend; (3) nutrient-management interventions rarely act on discharge, so the assumption that **the intervention** does not force the reference is far more defensible than for chloride (irrigation and major land-use change excepted and to be checked).
* **Physics:** link $Q$ and $C$ through the bounded transit-time operator $\mathcal{H}_\psi$ of §4 item 1, consistent with transit-time explanations of 1/f stream chemistry.
* **Requirements:** state-space/Kalman implementation (daily to 15-min flow gives $N_Q \sim 10^4$–$10^5$; exact GLS is infeasible); a multi-component or broken-power-law covariance for log-discharge (flow spectra show scaling breaks at days-to-weeks); work on log scales, with explicit tests for hysteresis and seasonal concentration–discharge behaviour (the linear Gaussian cross-covariance is an approximation).
* **Gates:** the same quantitative gates as §4 item 2 (common-mode dilution |bias| < 0.1 SE), plus demonstrated variance reduction relative to Stage 1 with A6 on withheld periods.

---

## 5. Stage 3 & Stage 4 Blueprints (**HOLD**)

### 5.1 Stage 3 — Censoring, Environmental Realism & Large-$N$ Surrogate
* **Exact Diffuse-Prior Interval Censoring:** Given full-rank observed design $\mathbf{X}_{\mathcal{O}}$ and ignorable censoring, use $\mathbf{P} = \mathbf{Q}(\mathbf{Q}^T \mathbf{V} \mathbf{Q})^{-1}\mathbf{Q}^T$ to obtain $\mathbf{y}_{\mathcal{C}} \mid \mathbf{y}_{\mathcal{O}} \sim \mathcal{T}\mathcal{N}(-\mathbf{P}_{\mathcal{C}\mathcal{C}}^{-1}\mathbf{P}_{\mathcal{C}\mathcal{O}}\mathbf{y}_{\mathcal{O}},\, \mathbf{P}_{\mathcal{C}\mathcal{C}}^{-1})$ truncated to $\prod_{i \in \mathcal{C}} [L_i, U_i]$.
  * **Mode B:** Tobit Gibbs MCEM with explicit ESS, split-$\hat{R}$, and Monte Carlo SE stopping rules, stress-tested up to $35\%\text{ to }50\%$ censoring with shifting detection limits.
  * **Mode A:** Dedicated censored marginal likelihood via multivariate-normal orthant probabilities (GHK simulator) at quadrature nodes, or full Bayesian data augmentation sampling $(\mathbf{y}_{\mathcal{C}}, \boldsymbol{\phi}, \sigma^2, \boldsymbol{\psi})$ jointly.
* **Robustness Stress Suite:** Modulated seasonal amplitude/phase drift, heteroscedasticity, heavy-tailed/skewed innovations ($t_4$, log-normal), and structural breaks.
* **Large-$N$ Surrogate ($N \gt 2{,}500$):** $\mathcal{O}(N M^2)$ state-space Kalman surrogate whose mixture weights are fitted directly to the **FGTA roughness-generalized spectrum** (preserving $\tau_0$ and $\alpha_f$), or separately null-calibrated and documented as an approximation to the continuous variogram.

### 5.2 Stage 4 — Supplementary Predictive Evidence & Dual-Mode Prospective $T_{\text{detect}}$
* **Leakage-Free Out-of-Sample CRPS:** Expanding-origin validation over the final $30\%$ of the record, refitting all scaling, seasonal, transfer, and trend parameters independently inside every fold. Reported strictly as supplementary predictive evidence, never a veto against a real historical intervention.
* **Prospective Time-to-Emergence ($T_{\text{detect}}$):** Never rely solely on the noise-only Schur complement $\mathbf{V}_{f|h}$. Compute prospective detection using the **full stacked joint GLS/Bayesian model** over $\mathbf{t}_{\text{all}} = [\mathbf{t}_h; \mathbf{t}_f]$ validated by conditional prospective Monte Carlo simulation, keeping two questions strictly separate:
  1. **Fixed-Target Policy Design:** *"How long until a specified target effect $\theta^*$ reaches $80\%$ power?"* (fixes $\theta = \theta^*$, integrates historical posterior uncertainty in $(\boldsymbol{\gamma}, \boldsymbol{\psi}, \sigma^2)$).
  2. **Current-Trend Emergence Forecast:** *"When will the currently estimated historical trend become clearly detectable?"* (draws $(\theta, \boldsymbol{\gamma}, \boldsymbol{\psi}, \sigma^2)$ jointly from the historical posterior).

---

## 6. Execution Roadmap

| Stage | Status | Core Deliverables | Mandatory Exit Gate |
| :--- | :--- | :--- | :--- |
| **Stage 0: Numerical Proof Closure** | **GO** | `test_stage0_proofs.py` checking strict CND & conditioning across $\mathcal{D}_{\text{CND}}$, condition-scaled identities, common-$\mathbf{z}_0$ LR null mean, composite quadrature convergence, and time-span burst trimming. | Condition numbers $\le 10^{10}$ on realistic $(\beta, \alpha_f)$ pairs; identities within $10^2 \kappa \epsilon_{\text{mach}}$; quadrature error $\le 1\%$ SD / $10^{-3}$ prob. |
| **Stage 1: Univariate Fractional Core** | **GO** | **[A10–A15]** calibration pilot, β-recovery and scaling-break studies first, then the `fgta_stage1` package + $N_{\text{MC}} = 3{,}000$ warp-speed benchmark across 96-cell neutral calibration grid, $\tau_0$/roughness ablations, and domain-split competitors. | Harmonized $\pm 3.8\,\text{SE}$ Type I & CrI coverage gates pass; Case B BF/localization calibrated; quantified efficiency vs. Oracle & Regularized Switching. |
| **Stage 2: Interferometer Design & Feasibility** | **HOLD** | Stage 2 Design Note (bounded causal $\mathcal{H}_\psi$, full joint information, covariance unification, step-safe innovations) $\to$ synthetic, paired-catchment, and Plynlimon/Kervidy-Naizin studies. | Common-mode dilution $|\text{bias}| \lt 0.1\,\text{SE}$; quantified covariance & $\hat{\theta}$ accuracy; empirical map of transfer validity vs. breakdown. |
| **Stage 3: Censoring & Realism** | **HOLD** | Tobit MCEM (Mode B) + GHK/DA (Mode A), heavy-tail/modulated-season stress suite, FGTA-matched Kalman surrogate. | Calibrated Type I & coverage up to $35\%\text{ to }50\%$ censoring with shifting limits. |
| **Stage 4 & 5: Prospective Design & Release** | **HOLD** | Leakage-free CRPS evidence, dual-mode prospective $T_{\text{detect}}$, PyPI release, Paper 1 (Univariate Core + Censoring) & Paper 2 (Interferometer Feasibility). | Prospective simulation confirms analytical $T_{\text{detect}}$; reproducible open-source release. |

---

## 7. Verified References

* Andrews, D. W. K. (1993). Tests for parameter instability and structural change with unknown change point. *Econometrica*, 61(4), 821–856.
* Berg, C., Christensen, J. P. R., & Ressel, P. (1984). *Harmonic Analysis on Semigroups: Theory of Positive Definite and Related Functions*. Springer.
* Betken, A. (2016). Testing for change-points in long-range dependent time series by means of a self-normalized Wilcoxon test. *Journal of Time Series Analysis*, 37(6), 785–809.
* Chang, S. Y., Perron, P., & Xu, J. (2022). Robust testing of time trend and mean with unknown integration order errors. *Journal of Statistical Computation and Simulation*, 92(17), 3561–3582.
* Craigmile, P. F., Guttorp, P., & Percival, D. B. (2004). Trend assessment in a long memory dependence model using the discrete wavelet transform. *Environmetrics*, 15(4), 313–335.
* Eckner, A. (2018). *A Note on Trend and Seasonality Estimation for Unevenly Spaced Time Series*. Working Paper, June 2018.
* Foreman-Mackey, D., Agol, E., Ambikasaran, S., & Angus, R. (2017). Fast and scalable Gaussian process modeling with applications to astronomical time series. *The Astronomical Journal*, 154(6), 220.
* Giacomini, R., Politis, D. N., & White, H. (2013). A warp-speed method for conducting Monte Carlo experiments involving bootstrap estimators. *Econometric Theory*, 29(3), 567–589.
* Gneiting, T., & Schlather, M. (2004). Stochastic models that separate fractal dimension and the Hurst effect. *SIAM Review*, 46(2), 269–282.
* Hamed, K. H. (2008). Trend detection in hydrologic data: The Mann–Kendall trend test under the scaling hypothesis. *Journal of Hydrology*, 349(3–4), 350–363.
* Hamed, K. H., & Rao, A. R. (1998). A modified Mann–Kendall trend test for autocorrelated data. *Journal of Hydrology*, 204(1–4), 182–196.
* Hartl, T. (2026). Robust trend estimation for strongly persistent data with unobserved memory. *Journal of Business & Economic Statistics*, 44(1), 242–254. (Published online August 2025).
* Kelly, B. C., Becker, A. C., Sobolewska, M., Siemiginowska, A., & Uttley, P. (2014). Flexible and scalable methods for quantifying stochastic variability in the era of massive time-domain astronomical data sets. *The Astrophysical Journal*, 788(1), 33.
* Kirchner, J. W., & Neal, C. (2013). Universal fractal scaling in stream chemistry and its implications for solute transport and water quality trend detection. *Proceedings of the National Academy of Sciences*, 110(30), 12213–12218.
* Kitanidis, P. K. (1983). Statistical estimation of polynomial generalized covariance functions and hydrologic applications. *Water Resources Research*, 19(4), 909–921.
* Kitanidis, P. K. (1985). Minimum-variance unbiased quadratic estimation of covariances of regionalized variables. *Mathematical Geology*, 17(2), 195–208.
* Lennartz, S., & Bunde, A. (2011). Distribution of natural trends in long-term correlated records: A scaling approach. *Physical Review E*, 84(2), 021129.
* Matheron, G. (1973). The intrinsic random functions and their applications. *Advances in Applied Probability*, 5(3), 439–468.
* Stein, M. L. (1999). *Interpolation of Spatial Data: Some Theory for Kriging*. Springer.
* Tsai, H., & Chan, K. S. (2005). Maximum likelihood estimation of linear continuous-time long-memory processes with discrete-time data. *Journal of the Royal Statistical Society: Series B*, 67(5), 703–716.

**[A9–A16] References added in v5.3.** Entries marked † were confirmed online during the 2026-12-05 audit. The others must be checked before publication.
* Cohn, T. A., & Lins, H. F. (2005). Nature's style: Naturally trendy. *Geophysical Research Letters*, 32, L23402.
* Davies, R. B., & Harte, D. S. (1987). Tests for Hurst effect. *Biometrika*, 74(1), 95–101.
* Hirsch, R. M., Slack, J. R., & Smith, R. A. (1982). Techniques of trend analysis for monthly water quality data. *Water Resources Research*, 18(1), 107–121.
* Kirchner, J. W. (2005). Aliasing in $1/f^\alpha$ noise spectra: Origins, consequences, and remedies. *Physical Review E*, 71, 066110.
* Koutsoyiannis, D., & Montanari, A. (2007). Statistical analysis of hydroclimatic time series: Uncertainty and insights. *Water Resources Research*, 43, W05429.
* Lovejoy, S., & Schertzer, D. (2012). Haar wavelets, fluctuations and structure functions: Convenient choices for geophysics. *Nonlinear Processes in Geophysics*, 19, 513–527.
* † Neal, C., Kirchner, J. W., & Reynolds, B. (2013). Plynlimon research catchment high-frequency hydrochemistry data. NERC Environmental Information Data Centre. doi:10.5285/551a10ae-b8ed-4ebd-ab38-033dd597a374 (data paper: *Hydrological Processes*, 27(17), 2531–2539).
* † Schlather, M. (2014). A parametric variogram model bridging between stationary and intrinsically stationary processes. arXiv:1412.1914.
* Kirchner, J. W., Feng, X., & Neal, C. (2000). Fractal stream chemistry and its implications for contaminant transport in catchments. *Nature*, 403, 524–527. [A16]
* Welham, S. J., & Thompson, R. (1997). Likelihood ratio tests for fixed model terms using residual maximum likelihood. *Journal of the Royal Statistical Society: Series B*, 59(3), 701–714.
* Yajima, Y. (1988). On estimation of a regression model with long-memory stationary errors. *Annals of Statistics*, 16(2), 791–807. [A16]
* († Confirmed: Hartl 2026, JBES 44(1), 242–254, online August 2025; Chang, Perron & Xu 2022, JSCS 92(17), 3561–3582; Kirchner & Neal 2013, PNAS 110(30), 12213–12218, whose 45 Plynlimon solutes give spectral slope $1.05 \pm 0.15$.)

**[L] References from the 2026-12-06 literature check.** ‡ = arXiv listing (title, authors, abstract) confirmed on 2026-12-06; journal details still to be checked before publication.
* ‡ Beaulieu, C., Gallagher, C., Killick, R., Lund, R., & Shi, X. (2024). Is a recent surge in global warming detectable? arXiv:2403.03388.
* ‡ Betken, A., & Wendler, M. (2015). Subsampling for general statistics under long range dependence with application to change point analysis. arXiv:1509.05720.
* ‡ Chan, K. S., & Tsai, H. (2012). Inference of seasonal long-memory aggregate time series. arXiv:1211.5513.
* ‡ Dehling, H., Rooch, A., & Taqqu, M. S. (2013). Power of change-point tests for long-range dependent data. arXiv:1303.4917.
* ‡ Gerstenberger, C. (2018). Robust discrimination between long-range dependence and a change in mean. arXiv:1804.01268.
* Gloter, A., & Hoffmann, M. (2007). Estimation of the Hurst parameter from discrete noisy data. *Annals of Statistics*, 35(5), 1947–1974.
* ‡ La Spada, G., & Lillo, F. (2011). The effect of round-off error on long memory processes. arXiv:1107.4476.
* ‡ Li, Quiroz & Wang (2026). Probabilistic forecasting with exogenous predictors and tempered fractional dynamics. arXiv:2612.00749.
* ‡ Likens, A. D., Mangalam, M., Wong, A. Y., Charles, A. C., & Mills, C. (2023). Better than DFA? A Bayesian method for estimating the Hurst exponent in behavioral sciences. arXiv:2301.11262.
* ‡ Philippe, A., & Viano, M.-C. (2008). Random sampling of long-memory stationary processes. arXiv:0810.1718.
* ‡ Reisen, V. A., Palma, W., Arteche, J., & Zamprogno, B. (2010). Seasonal fractional long-memory processes: A semiparametric estimation approach. arXiv:1011.5631.
* ‡ Sørbye, S. H., & Rue, H. (2018). Fractional Gaussian noise: Prior specification and model comparison. arXiv:1611.06399.
* ‡ Sørbye, S. H., Myrvoll-Nilsen, E., & Rue, H. (2019). An approximate fractional Gaussian noise model with $\mathcal{O}(n)$ computational cost. arXiv:1709.06115.
* ‡ Szymanski, G. (2022). Optimal estimation of the rough Hurst parameter in additive noise. arXiv:2205.13035.
* ‡ Tamazian, A., Ludescher, J., & Bunde, A. (2014). The significance of trends in long-term correlated records. arXiv:1411.3903.
* ‡ Tewes, J. (2015). Change-point tests under local alternatives for long-range dependent processes. arXiv:1506.07296.
* ‡ Witt, C., & Pol, N. (2026). Lost in the signal model: Confusion between deterministic and stochastic gravitational wave signals in pulsar timing array data. arXiv:2611.26681.

---

## Appendix A — Recorded Limitations (Not Blockers)

* **L1 — Partial decoupling at high β (§2.1).** $\mathcal{D}_{\text{CND}}$ forces $\alpha_f \ge \beta - 0.95$, so roughness must be at least 1.45 for $\beta \gt 2.4$. A series that is rough at short scales with $\beta \approx 2.4$ lies outside the proven family, and burst bias may return there. Expect the Stage 0 limit $\kappa \le 10^{10}$ to fail without a nugget at $\beta \gtrsim 2.5$ on burst masks (measured $\approx 9 \times 10^{12}$ at $(2.9, 1.95)$). **[A9]** Likely removable: see the §2.1 domain extension (Schlather 2014).
* **L2 — Quadrature details (§2.2.4).** Panel break at $\beta = 1.20$ (corner of $\alpha_{\text{lo}}(\beta)$); centre the inner $\alpha_f$ nodes on the mode when the $\alpha_f$ posterior is narrow (large $N$ with bursts).
* **L3 — Layer 1 normalization (§3.2).** Dividing by $\sqrt{v_{\text{corr}}/v_{\text{unif}}}$ equalizes the correlated component but makes the nugget component depend on sampling geometry; acceptable as a diagnostic.
* **L4 — Compute budget (§3.3).** Mode A needs $\approx 3{,}700$ (coarse) to $\approx 26{,}000$ (nested check) factorizations per analysis; $\approx 10^9$ across 96 cells × 3,000 runs. Measured $\approx 75$ min per Case A analysis at $N \approx 1{,}400$. Plan for a cluster or a cheaper Monte Carlo path. **[A15]** See the §3.3 compute plan (threads, Householder projection, $\alpha_f$ collapse, daily-burst mask).
* **L5 — β < 1 from grab samples (§2.1, §3.3) [A16].** With τ0 fixed, β < 1 is biased when samples are strongly correlated, and aliasing removes most information about β < 1 when variability continues below the sampling interval. Neither model fix tested (free τ0, OU-mixture) removes this (§3.3 [A16](b)): β < 1 is not identifiable from grab samples alone, and site-level β < 1 from monthly data is not reported unless denser data (burst or sensor) are available.

## Appendix B — Implementation Requirements Adopted from Code Reviews (Non-Amending)

These record implementation decisions; they do not change any v5 requirement.

* **CR1** Conditioning audited with LAPACK `dpocon` on the Cholesky factor (`uplo="L"`); the diag-ratio estimate is not used (it underestimates by 30–400×).
* **CR2** Fallback jitter scaled to $\min(\rho, \min\operatorname{diag}\tilde{\mathbf{V}})$, never to the trace; every jittered node is counted and reported.
* **CR3** $\alpha_f$ integrated by inner Gauss–Legendre (7 vs 13 nodes) in Mode A; never profiled under $M_0$ and reused for $M_{t_0}$.
* **CR4** Mode B optimizers run jointly over $(\beta, \zeta, \eta)$ with $\alpha_f = \alpha_{\text{lo}}(\beta) + (2 - \alpha_{\text{lo}}(\beta))\,\operatorname{expit}(\eta)$; Case B sup-LR scans all candidates at fixed $\hat{\boldsymbol\psi}_0$ and re-optimizes the top-$k$; a negative nested LR is reported, never clipped.
* **CR5** Case B Mode A evaluates all candidates per grid node with one batched triangular solve; mixture components below $e^{-40}$ of the running maximum are pruned for the amplitude summary only (per-candidate evidence accumulated exactly).
* **CR6** Quadrature convergence (Case A and B) checks θ median **and** 95% CrI bounds ($\le 1\%$ posterior SD) and probabilities ($P_{\text{tail}}$, $P(M_1 \mid \mathbf{z}_0)$; $\le 10^{-3}$ absolute), per §2.2.4.
* **CR7** Lower Cholesky factors are always extracted with `np.tril` before use as $\mathbf{L}$.
* **CR8** The mode-centred split Gauss–Legendre rule for $\alpha_f$ clips its window into $[\alpha_{\text{lo}}(\beta), 2]$ (falling back to the plain rule if the window is empty), so no node is ever placed outside $\mathcal{D}_{\text{CND}}$.
* **CR9** (A6) Covariates enter through `build_nuisance_design(..., covariates=...)` and the `covariates=` argument of every Case A/Case B routine, including all bootstrap refits; `flow_covariates()` builds standardized log-discharge (optionally season-interacted) columns.

## Appendix C — Independent Audit (2026-12-05) [A9–A16]

**Verified as correct.**
* The Bernstein-function CND proof.
* The determinant identity $\log|\tilde{\mathbf{V}}_1| = \log|\tilde{\mathbf{V}}_0| + \log D - \log\|\tilde{\mathbf{s}}_0\|^2$.
* The Case A flat-prior Student-t posterior.
* The Zellner $g$-prior Bayes factor $(1+g)^{-1/2}(1 - \tfrac{g}{1+g}R^2)^{-m_0/2}$ and its shrunken $t_{m_0}$ posterior.
* The logit-Beta Jacobian.
* The time-uniform date prior.
* The plan's Monte Carlo arithmetic: SE 0.40 pp; expected pooled MAD 0.32 pp; ±3.8 SE keeps family-wise pass probability ≈ 94% at 384 cells; $r = 0.7$ gives −29% detection time at $\beta = 1$.
* Fast test suite: 16/16 passing.

**Probe results** (small Monte Carlo runs; read for gross failures only):

| Probe | Setting | Result |
| :--- | :--- | :--- |
| Case A coverage, model correct | monthly $N=120$, $\beta=1.2$, ramp, $\theta=0$, 60 reps | Mode A 95% CrI coverage 96.7% (SE 2.8 pp); $P_{\text{tail}}<0.05$ in 3.3%; LR vs $\chi^2_1$ rejects 5.0% (mean LR 0.99); quadrature converged 60/60 |
| β estimate in the same runs | true $\beta = 1.2$ | posterior mean 1.45, ML estimate 1.29 (upward pull of the prior; A12) |
| Case B winner's curse | monthly $N=120$, $\beta=1.2$, $\theta=0$, 40 reps | mean $|\hat\theta(\hat t_0)| = 2.3$ (≈ 1 noise SD); mean sup-LR 7.1 (a χ²₁ reference would be badly anti-conservative; the bootstrap is required) |
| $\alpha_f$ identifiability | monthly $N=150$ vs 2-day-burst $N=322$ | log-likelihood range across $\alpha_f$: 0.2–1.2 nats (replicate SD 1–2) vs ≈ 14 nats |
| CND outside $\mathcal{D}_{\text{CND}}$ | 1,800 random irregular designs, $\kappa$ up to 7.6 | every contrast covariance positive definite (supports A9) |
| Cost per node | $N = 1{,}403$, one thread | variogram 0.03 s, $\mathbf{Q}^T\mathbf{\Gamma}\mathbf{Q}$ 0.15 s, Cholesky 0.04 s |
| Threading | $N = 150$ | 11.6 ms per evaluation multithreaded vs 1.1 ms single-threaded |
| Generators (v5.3 `benchmarks/`) | regular grid, 20 reps | periodogram slopes within 0.03 of nominal for β ≤ 1.9 (spectral, fGn/fBm), OU within 0.07; fGn variance and lag-1 correlation match theory |

**Dry-run indications from the v5.3 tooling** (12–80 replicates per cell; these motivate the notebook studies and are not results):
* **Case A size** (monthly, spectral synthesis, θ = 0, 40 reps): Mann–Kendall rejected 5/52/90/85% at β = 0.5/1.0/1.5/2.0; Seasonal Kendall 0/52/90/82%; OU-GLS 2.5/27/32/35%; FGTA warp-speed 0/15/2.5/12.5% (too few reps to judge).
* **Plug-in SE versus empirical spread** (80 reps, no break): SD(θ̂)/SE = 0.99–1.16, and the χ² LR rejected 6–7%, consistent with using the bootstrap.
* **Trend–persistence confounding:** in 15% of null replicates (monthly, β = 1), β under M1 fell more than 0.5 below β under M0, as the fitted ramp absorbed low-frequency noise. Report β under both models (A12).
* **β recovery** (12 reps): FGTA bias was within about 0.1 for β ≥ 1.5, but its SD at β ≤ 1 was 0.5–0.9 at N = 150. Lomb–Scargle was biased low by 0.3–0.8 and Haar by up to 0.5.
* **Scaling breaks** (12 reps, monthly): a break flattening at 1 yr (1.5 → 0.5) gave an FGTA SE of about 1.5× the oracle's (conservative). Steepening at 1 yr (0.5 → 1.5) gave about 0.75× (anti-conservative). Both directions match the A13 prediction.
* **Case B intervals** (30 reps, fGn β = 1.2): at θ = 0, warp-speed coverage was 100% for the percentile interval and 0% for the basic interval. At θ = 1.5 it was 87% and 77%. The bootstrap root distribution is skewed (draws are mostly slightly larger than |θ̂|, with occasional sign flips from date switching), which supports A11.

**A16 follow-up experiments** (exact fGn/fBm on a regular monthly grid; "aliased" = $1/f^\beta$ continues to 1 h, "no aliasing" = no variability faster than one month):

*β recovery* (60 replicates at N = 150; 30 at N = 360):

| True β | Sampling | Oracle exact ML, N = 150 (bias / SD) | FGTA τ0 = 1 d, N = 150 | FGTA τ0 = 1 d, N = 360 | FGTA τ0 = 30 d, N = 360 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0.4 | no aliasing | −0.07 / 0.13 | +0.32 / 0.30 | +0.31 / 0.11 | −0.24 / 0.23 |
| 0.4 | aliased | — | −0.02 / 0.69 | −0.06 / 0.65 | +0.04 / 0.80 |
| 0.8 | no aliasing | −0.08 / 0.10 | +0.35 / 0.20 | +0.34 / 0.08 | −0.40 / 0.25 |
| 0.8 | aliased | — | +0.18 / 0.85 | 0.00 to +0.07 / 0.31–0.59 | −0.15 / 0.41 |
| 1.2 | either | −0.03 / 0.07 | 0.0 / 0.30–0.34 | −0.02 / 0.20–0.21 | — |
| 1.6 | either | −0.01 / 0.10 | +0.07 to +0.09 / 0.18–0.20 | +0.02 to +0.06 / 0.11–0.13 | −0.05 to −0.07 / 0.20 |

Measurement noise of 0.5 SD at N = 150 raised the SD at β = 1.6 from 0.18 to 0.34. Choosing τ0 ∈ {1, 30, 365} d by likelihood did not remove the bias.

*False-positive rates with no trend* (N = 150, 150 replicates, nominal 5%, MC SE 1.8 pp):

| True β | Sampling | Median lag-1 acf | Median β interval width | MK | SK | OU-GLS | FGTA plug-in (M1 β̂) | FGTA worst case over β interval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.4 | aliased | 0.00 | 2.45 | 6.0 | 4.7 | 5.3 | 5.3 | 2.7 |
| 0.4 | no aliasing | 0.26 | 1.41 | 33.3 | 31.3 | 11.3 | 6.0 | 0.7 |
| 0.8 | aliased | 0.08 | 2.45 | 28.7 | 25.3 | 16.0 | 16.0 | 10.0 |
| 0.8 | no aliasing | 0.58 | 0.68 | 64.7 | 62.0 | 22.7 | 2.0 | 0.0 |
| 1.0 | aliased | 0.27 | 1.80 | 57.3 | 51.3 | 23.3 | 16.7 | 5.3 |
| 1.0 | no aliasing | 0.63 | 0.72 | 64.0 | 60.0 | 27.3 | 2.7 | 0.7 |
| 1.2 | aliased | 0.48 | 1.27 | 68.7 | 66.7 | 29.3 | 15.3 | 2.0 |
| 1.2 | no aliasing | 0.50 | 1.26 | 71.3 | 69.3 | 30.0 | 17.3 | 1.3 |

The FGTA plug-in column is *not* FGTA's inference procedure (Mode B uses the bootstrap; Mode A marginalises). It is shown to quantify the cost of fixing β at its M1 estimate. FGTA's actual tests are calibrated in notebook 03.

**Colab notebook 01, QUICK run (2026-12-05; 20–40 replicates per cell, zero failed fits).** This independent run reproduced the local results above within Monte Carlo error.
* *β recovery* (three generators × monthly and jittered-gap masks): FGTA |bias| ≤ 0.10 and RMSE 0.11–0.27 for β ≥ 1.5. For β ≤ 1, |bias| ≤ 0.26 but RMSE 0.40–1.02. Lomb–Scargle was biased low at every β (−0.18 to −0.86); Haar was biased low by −0.07 to −0.55. At β ≤ 0.6 their RMSE was smaller than FGTA's only because their estimates cluster near zero.
* *Profile-interval coverage* (monthly, 40 reps): 92–100% at every β. The interval is honest but uninformative at β = 0.6 (mean width 2.8; it reached a bound in 98–100% of runs), wide at β = 1.0 (1.74) and useful at β ≥ 1.5 (0.58–0.94).
* *Trend and β:* a real trend of 2 noise SDs left out of the model (M0) inflated β, from 1.0 to a median of 1.57, and at β = 0.6 to the upper bound 2.9 in 70% of runs. With the ramp fitted (M1), β stayed near the truth for β ≥ 1. Under the null, β_M1 fell more than 0.5 below β_M0 in 0–7% of runs (the earlier 15% came from 12 replicates).
* *τ0 and aliasing:* bias at τ0 = 1 d was +0.39 / +0.33 (β = 0.4 / 0.8, no aliasing) and flipped to −0.14 / −0.43 at τ0 = 30 d. The oracle's bias was −0.06 / −0.08 (SD 0.11–0.13). With aliasing, FGTA's SD was 0.61–0.68.
* *False positives* (40 reps, MC SE 3.5 pp): MK 0% (β = 0.4, aliased), 22.5% (0.4, no aliasing), 35% (0.8, aliased) and 52–72% elsewhere. FGTA worst case over the β interval: 0–2.5% except aliased β = 0.8 (12.5%).

**A16 model-fix test** (30 replicates per cell, exact fGn/fBm on a regular monthly grid; bias / SD of β̂):

| True β | N | Sampling | τ0 = 1 d (default) | τ0 free (≤ 30.4 d) | Oracle | τ̂0 median (share at upper bound) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.4 | 150 | no aliasing | +0.43 / 0.53 | 0.00 / 0.69 | −0.07 / 0.11 | 13.4 d (40%) |
| 0.4 | 360 | no aliasing | +0.30 / 0.11 | −0.21 / 0.20 | −0.03 / 0.07 | 9.6 d (23%) |
| 0.4 | 150 | aliased | −0.06 / 0.59 | −0.04 / 0.68 | — | 0.06 d (63% at lower) |
| 0.8 | 150 | no aliasing | +0.36 / 0.09 | −0.35 / 0.33 | −0.05 / 0.08 | 21.0 d (30%) |
| 0.8 | 360 | no aliasing | +0.35 / 0.06 | −0.21 / 0.26 | −0.03 / 0.06 | 14.4 d (23%) |
| 0.8 | 150 | aliased | −0.05 / 0.61 | −0.25 / 0.70 | — | 6.4 d (30%) |
| 1.2 | 150 | either | +0.06 to +0.07 / 0.37–0.38 | −0.11 to −0.14 / 0.54–0.56 | −0.04 / 0.06 | 30.4 d (70–73%) |
| 1.6 | 150 | either | +0.04 to +0.07 / 0.17–0.20 | −0.05 to −0.15 / 0.27–0.30 | −0.02 / 0.10 | 28.6–30.4 d (57–67%) |
| 1.6 | 360 | no aliasing | +0.03 / 0.10 | −0.05 / 0.14 | −0.01 / 0.04 | 24.6 d (53%) |

OU-mixture single-slope fit, β = 0.4 / 0.8, no aliasing, N = 150, 8 series each: mean β̂ 0.80 / 1.25 (SD 0.19 / 0.13).

*Pooling simultaneously sampled solutes* (5 series sharing β, each with its own amplitude, nugget and shape; regular monthly N = 150, no aliasing; cross-correlation between solutes 0 or 0.7; 20 replicates; β profiled on a 0.1 grid; bias / SD, then 95% profile coverage / width):

| β | Corr. | τ0 = 1 d, one series | τ0 = 1 d, pooled | τ0 free, one series | τ0 free, pooled |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0.4 | 0 | +0.41 / 0.26; 55% / 1.09 | +0.41 / 0.09; **0%** / 0.38 | −0.05 / 0.40; 100% / 1.36 | −0.20 / 0.20; 100% / 0.67 |
| 0.4 | 0.7 | +0.36 / 0.23; 65% / 1.10 | +0.36 / 0.12; **15%** / 0.38 | −0.18 / 0.34; 100% / 1.24 | −0.21 / 0.22; 90% / 0.63 |
| 0.8 | 0 | +0.38 / 0.13; 25% / 0.58 | +0.40 / 0.07; **0%** / 0.21 | −0.28 / 0.41; 90% / 1.17 | −0.25 / 0.29; 85% / 0.66 |
| 0.8 | 0.7 | +0.33 / 0.13; 50% / 0.60 | +0.35 / 0.10; **5%** / 0.20 | −0.41 / 0.38; 95% / 1.15 | −0.43 / 0.27; 70% / 0.66 |

With τ0 fixed, pooling shrinks the interval around the biased value, so coverage collapses to 0–15%: pooled β < 1 estimates with a fixed τ0 are confidently wrong. With τ0 free, pooling halves the interval width (≈ 1.2–1.4 → ≈ 0.65) at 70–100% coverage, but a bias of −0.2 to −0.4 remains, and correlated solutes gain less. Simultaneous solutes therefore give at best a coarse β < 1 band, not an estimate. Flow (continuously gauged; plan A8) and high-frequency sensors (specific conductance, turbidity, nitrate) are the routes that add sub-monthly information.

**Colab notebooks 02 and 03, QUICK runs (2026-12-05; monthly N = 150, zero failed fits).**

*Case A size* (200 replicates per cell, MC SE 1.5 pp; warp-speed bootstrap): FGTA rejected 1.5–5.5% in 10 of 12 null cells, including the step signal at 8.0% and fBm β = 2.0 at **10.0%**. Both are inside the ±3.8 SE gate band (0–10.9%) but above 5%, and are flagged for re-runs with more replicates. At β = 0.5 FGTA was conservative (1.5–2.5%) because aliasing drives β̂ to the lower bound (median β̂_M0 = 0.02, A16). Competitors at β ≥ 1: Mann–Kendall 47–89%, Seasonal Kendall 45–87%, OU-GLS 15–33%. At β = 0.5 all were 2.5–6.5%.

*Case A power* (spectral β = 1, ramp, θ = total change in noise SDs): FGTA as run rejected 17/18/31% at θ = 1/2/3. Its bootstrap critical value rose with θ (3.6 → 5.3 → 6.8) because the null is simulated from the M0 fit, and M0 absorbs the trend as persistence (median β̂_M0 1.16 → 1.56 → 1.81). Size-adjusted power (critical values from the θ = 0 cell, available only in simulation): FGTA LR 10/32/62%, OU-GLS 14/38/67%, MK 18/52/89%. So FGTA's advantage is **calibration, not power**. Under long memory GLS gains little efficiency for a linear trend over OLS-type statistics (Yajima 1988), and estimating the covariance costs some. The M0-based bootstrap roughly halves power at θ ≥ 2; simulating the null from M1 nuisance estimates is the obvious candidate fix (tested below, adopted as A17).

**[A17] Bootstrap null from M1 (local study, 2026-12-05; 200 replicates per cell, monthly N = 150, warp speed; MC SE 1.5 pp).** Each replicate drew one null sample from the M0 fit and one from the M1 fit.

| Cell | θ | crit M0 | crit M1 | Reject, M0 null | Reject, M1 null | χ² ref. | median β̂ M0 / M1 | OU-GLS | MK |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| spectral β = 0.5 | 0 | 3.12 | 2.64 | 2.0% | 4.0% | 0.5% | 0.02 / 0.02 | 3.5% | 5.5% |
| spectral β = 1.0 | 0 | 3.97 | 3.40 | 5.0% | 6.0% | 5.0% | 0.94 / 0.75 | 22% | 54% |
| spectral β = 1.0, step | 0 | 4.48 | 4.17 | 4.5% | 5.0% | 6.5% | 0.89 / 0.82 | 20% | 52% |
| spectral β = 1.5 | 0 | 4.26 | 3.15 | 1.5% | 6.5% | 2.5% | 1.50 / 1.43 | 34% | 82% |
| spectral β = 2.0 | 0 | 3.31 | 3.91 | 4.5% | 2.0% | 2.0% | 2.04 / 1.99 | 28% | 85% |
| fBm β = 2.0 | 0 | 4.55 | 3.43 | 4.0% | **8.5%** | 8.0% | 2.04 / 1.98 | 33% | 88% |
| OU, β = 1 equivalent | 0 | 4.75 | 3.75 | 2.5% | 5.5% | 5.0% | 0.95 / 0.75 | 23% | 54% |
| spectral β = 1.0 | 1 | 4.15 | 3.41 | 12.5% | **20.5%** | 13.5% | 1.09 / 0.77 | 39% | 74% |
| spectral β = 1.0 | 2 | 6.37 | 4.45 | 9.5% | **31.0%** | 40.5% | 1.52 / 0.78 | 72% | 96% |
| spectral β = 1.0 | 3 | 7.21 | 3.44 | 25.5% | **77.5%** | 73.5% | 1.89 / 0.75 | 98% | 100% |

Averaged over the seven null cells, size was 3.4% (M0) and 5.4% (M1). Under M1 the critical value does not grow with θ, because β̂_M1 is estimated after removing the trend (≈ 0.75–0.78 at every θ; low, as A16 predicts for β ≈ 1 on monthly grabs). Power at θ = 1/2/3 rises from 13/10/26% to 21/31/78%. The M0 power is not even monotone in θ. **Decision (A17, provisional until notebook 05):** `fit_case_a_frequentist` now simulates the null from M1 by default (`null_params="m1"`); "m0" and "both" remain for calibration. The one cell above the 5% target is fBm β = 2.0 (8.5%, 2.3 MC SE; the naive χ² reference gives 8.0%, and the earlier pilot gave 10% under M0). Notebook 05 part A2 (500 replicates) settles it. The bootstrap CI always drew under M1, so coverage is unaffected. The scaling-break study keeps the M0 null so that notebook 02 stays reproducible. **Contrary evidence:** the parallel v5.5 plan line (branch `stage2-interferometer`, its A19) kept the M0 ("null-MLE") bootstrap because a $\hat{\boldsymbol{\psi}}_1$ bootstrap "inflates low-β size (8.0%)". Its DGP, mask and replicate count are not recorded. Both nulls are scored in every notebook 05 Case A cell (500 replicates in the size cells), and the default is confirmed or reverted on that evidence.

**[A17] Notebook 05, parts A1 and A2 (Colab, 2026-12-06; 500 replicates per cell, MC SE 1.0 pp; monthly N = 150 unless stated).** These are the Case A false-positive rates for both bootstrap nulls in the same replicates. The step cell had 64 duplicate replicates from a resumed session; they are identical, and the rate below uses the 500 unique ones.

| Cell | M0 null | M1 null | χ² ref. | median β̂ M0 / M1 | OU-GLS | MK | SK |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| spectral β = 0.5 | 0.6% | 2.4% | 0.2% | 0.02 / 0.02 | 3.4% | 4.8% | 5.4% |
| spectral β = 1.0 | 4.6% | 6.6% | 5.8% | 0.94 / 0.76 | 21% | 54% | 49% |
| spectral β = 1.0, step | 3.8% | 5.0% | 5.8% | 0.90 / 0.81 | 20% | 53% | 50% |
| spectral β = 1.0, gappy mask | 5.4% | **8.8%** | 7.2% | 0.94 / 0.78 | 18% | 50% | 45% |
| spectral β = 1.5 | 5.2% | **7.8%** | 6.8% | 1.51 / 1.44 | 32% | 79% | 78% |
| spectral β = 2.0 | 5.4% | 4.4% | 5.6% | 2.04 / 1.98 | 30% | 88% | 87% |
| fGn/fBm β = 0.5 | 3.4% | 5.6% | 0.8% | 0.02 / 0.02 | 4.2% | 6.4% | 6.8% |
| fGn/fBm β = 1.5 | 3.8% | 1.4% | 3.0% | 1.52 / 1.45 | 30% | 81% | 79% |
| fGn/fBm β = 2.0 | 3.2% | 5.6% | 5.6% | 2.04 / 1.98 | 29% | 88% | 88% |
| OU, β = 0.5 equivalent | 1.0% | 2.6% | 0.6% | 0.02 / 0.02 | 4.6% | 7.4% | 6.8% |
| OU, β = 1.0 equivalent | 3.8% | 5.6% | 4.6% | 0.91 / 0.75 | 18% | 52% | 50% |
| OU, β = 1.5 equivalent | 4.2% | 5.6% | 5.6% | 1.49 / 1.42 | 33% | 81% | 80% |
| **Mean over 12 cells** | **3.7%** | **5.1%** | 4.3% | | | | |

The fBm β = 2.0 cell flagged in the local A17 study (8.5% with 200 replicates) is 5.6% here.

* **The M0 null is never above nominal (max 5.4%) but is conservative:** mean −1.3 pp, and 0.6–3.4% at β = 0.5.
* **The M1 null is right on average (5.1%) but spreads more than Monte Carlo error allows.** Two cells are hot: the gappy mask (8.8%, 3.8 SE) and spectral β = 1.5 (7.8%, 2.8 SE). Two are cold: fGn β = 1.5 (1.4%) and β = 0.5 (2.4–2.6%).
* **Cause:** β̂ under M1 is low (0.75–0.81 at β = 1, against 0.91–0.94 under M0) because the trend fit absorbs low-frequency power. The M1 null is therefore not persistent enough, and the gappy mask makes this worse.
* **Gate 1 (§3.4)** requires every cell within [3.5%, 6.5%] at 3,000 replicates. At 500 replicates neither null can be certified. On these numbers M0 would fail low (β = 0.5) and M1 would fail high (gappy mask; probably β = 1.5).
* **Decision deferred to parts B1/B2 (power).** If M1 keeps its threefold power gain, the candidate fix is a hybrid null: M1 nuisance parameters with β̂ = max(β̂_M0, β̂_M1). It would need its own size run on the two hot cells. If the power gain does not hold, revert the default to M0.

**[A17] Follow-up: a third null, REML on the M1 contrasts (local, 2026-12-06; `null_params="m1r"`, `benchmarks/exploratory/null_m1r_probe.py`; 400 replicates per cell, the three nulls paired in the same replicates, MC SE 1.1 pp).** The covariance parameters are fitted by REML with the signal integrated out (objective `reml_m1`). Like M1, this does not absorb the trend; the intent was to remove M1's low β bias.

| Cell | θ | M0 | M1 | M1-REML | χ² ref. | median β̂ M0 / M1 / M1-REML | 95% crit. M0 / M1 / M1-REML |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| spectral β = 1.0, gappy mask | 0 | 4.5% | 6.5% | 3.3% | 5.0% | 0.88 / 0.76 / 0.90 | 4.04 / 3.57 / 4.48 |
| spectral β = 0.5 | 0 | 3.5% | 6.3% | 0.3% | 0.3% | 0.02 / 0.02 / 0.02 | 2.95 / 2.53 / 4.00 |
| spectral β = 1.0 | 0 | 5.0% | 5.8% | 2.5% | 5.5% | 0.94 / 0.79 / 0.94 | 4.04 / 3.82 / 4.89 |
| spectral β = 1.5 | 0 | 4.5% | 5.3% | 5.8% | 5.3% | 1.50 / 1.43 / 1.51 | 4.33 / 3.90 / 3.74 |
| spectral β = 1.0 | 2 | 15.0% | **40.5%** | 22.0% | 41.8% | 1.53 / 0.77 / 0.97 | 5.68 / 3.89 / 5.07 |
| spectral β = 1.0 | 3 | 37.3% | **82.5%** | 59.3% | 71.8% | 1.88 / 0.77 / 0.95 | 5.88 / 3.20 / 4.60 |

* **M1-REML removes the β bias (β̂ 0.90–0.97 at β = 1 under every θ) but is too conservative:** 0.3% at β = 0.5 and 2.5% at β = 1.
  * The REML fits often move to a heavier nugget and a rougher variogram (lower α_f), which raises the null critical value even where β̂ agrees with M0.
  * The likelihood surface is weakly identified at N = 150: in single replicates, M0 and REML fits sit on the β or nugget bounds.
  * Its power falls between the other two: 22/59% at θ = 2/3, against 15/37% for M0 and 41/83% for M1.
* **M1, combining this probe with notebook 05 (900 replicates, MC SE 0.7 pp):** gappy mask 7.8%, β = 1.5 6.7%, β = 1.0 6.2%, β = 0.5 4.1%. It is mildly hot at β ≥ 1, not broken. It keeps by far the most power.
* **Gate 1 (every cell within [3.5%, 6.5%]):** none of the three nulls would pass. M0 and M1-REML fail low, at β = 0.5 and in the M1-REML β = 1 cells. M1 fails high on the gappy mask.
* **Options for the default** (settled after B1/B2, below: (a), with (c) as the next fix to try):
  * (a) M1, with the documented excess (about 1–3 pp at β ≥ 1);
  * (b) M0 for strict size control at a large power cost;
  * (c) M1 tested at a reduced nominal level calibrated on the grid. Whether a level of about 4% brings the hot cells near 5% is untested and needs its own run.

**[A17] Notebook 05, parts B1 and B2: Case A power and interval coverage (Colab, 2026-12-06; spectral generator, monthly N = 150; 300 replicates per cell, MC SE ≤ 2.9 pp for power and 1.3 pp for 95% coverage).** θ is the total change over the record in noise SDs. "Adj." is size-adjusted power: the critical value is the 95% point of the same statistic in the matching θ = 0 cell of parts A1/A2. It is an oracle benchmark, not a usable test.

| Cell | θ | M0 null | M1 null | χ² ref. | Adj. FGTA | Adj. OU-GLS | Adj. MK | FGTA CI coverage: percentile / basic / studentized / Wald | OU-GLS CI | median β̂ M0 / M1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| β = 0.5, ramp | 1 | 1.0% | **78.7%** | 37.0% | 83.0% | 82.0% | 92.0% | 97.0 / 96.7 / 94.0 / 93.3 | 94.3 | 2.90 / 0.02 |
| | 2 | 4.0% | **98.7%** | 93.7% | 99.0% | 99.3% | 100% | 96.3 / 97.3 / 96.3 / 96.3 | 97.0 | 2.90 / 0.02 |
| | 3 | 6.7% | **99.7%** | 97.0% | 100% | 100% | 100% | 97.0 / 97.0 / 97.0 / 95.0 | 95.3 | 2.90 / 0.02 |
| | 4 | 13.7% | **99.3%** | 98.0% | 100% | 100% | 100% | 96.7 / 96.0 / 96.3 / 95.0 | 96.3 | 2.90 / 0.02 |
| β = 1.0, ramp | 1 | 11.0% | 19.3% | 13.3% | 13.0% | 13.3% | 19.7% | 97.7 / 97.7 / 82.7 / 86.0 | 82.3 | 1.07 / 0.78 |
| | 2 | 13.7% | **41.0%** | 42.0% | 37.3% | 38.7% | 56.0% | 90.0 / 93.0 / 85.3 / 85.3 | 78.3 | 1.52 / 0.78 |
| | 3 | 24.0% | **80.0%** | 75.7% | 72.7% | 71.0% | 91.7% | 94.7 / 93.7 / 79.0 / 81.3 | 74.7 | 1.89 / 0.75 |
| | 4 | 53.7% | **89.7%** | 87.7% | 83.0% | 85.7% | 100% | 95.3 / 96.3 / 86.3 / 86.7 | 79.7 | 2.12 / 0.76 |
| β = 1.0, step | 1 | 55.3% | 55.7% | 56.3% | 53.0% | 38.3% | 33.7% | 93.7 / 94.3 / 88.7 / 88.3 | 82.7 | 1.34 / 0.80 |
| | 2 | 95.3% | 96.3% | 97.0% | 96.3% | 93.7% | 89.0% | 91.3 / 90.7 / 84.0 / 84.7 | 79.3 | 1.66 / 0.82 |
| | 3 | 100% | 100% | 100% | 100% | 100% | 99.3% | 94.0 / 94.7 / 89.0 / 86.7 | 77.7 | 1.76 / 0.83 |
| β = 1.5, ramp | 1 | 3.3% | 5.7% | 5.0% | 4.0% | 4.3% | 6.7% | 100 / 99.7 / 91.0 / 89.7 | 68.7 | 1.53 / 1.44 |
| | 2 | 7.7% | 18.3% | 12.3% | 10.7% | 11.0% | 16.7% | 99.7 / 99.0 / 87.7 / 86.7 | 65.0 | 1.56 / 1.46 |
| | 3 | 21.0% | 15.0% | 21.3% | 19.0% | 16.3% | 23.0% | 99.7 / 99.3 / 90.3 / 90.3 | 71.7 | 1.64 / 1.45 |
| | 4 | 30.7% | 29.0% | 30.3% | 25.3% | 25.0% | 33.7% | 100 / 99.7 / 89.3 / 90.7 | 66.0 | 1.71 / 1.45 |

Raw (not size-adjusted) rejection rates of the competitors at these cells: OU-GLS 33–100%, MK and SK 71–100%. Their false-positive rates at the same β are 18–33% (OU-GLS) and 45–88% (MK/SK) (parts A1/A2), so these are not detections.

* **The M0 null fails at β = 0.5.** Under any trend, β̂_M0 runs to the upper bound (2.90): the trend is read as extreme persistence. Power then stays at 1–14% for trends of 1–4 noise SDs, while every other method detects 79–100%. At β = 1 the M0 null keeps about half of M1's power (θ = 2: 14% against 41%; θ = 3: 24% against 80%).
* **The M1 null attains the size-adjusted (oracle) power of FGTA's LR** at β ≤ 1, within MC error or above it. Its excess at θ = 2–3 matches its 1–2 pp size excess at β = 1.
* **At β = 1.5 the ramp is barely detectable by any valid test** (θ = 4: about 30%), as the record-length study predicted. M0 and M1 coincide there because β̂ is the same under both fits.
* **Mann–Kendall's rank statistic is a stronger ramp detector than the LR once its critical value is corrected** (oracle size-adjusted power at β = 1: 56% against 37% at θ = 2; 92% against 73% at θ = 3). No feasible test has that correction: the raw MK runs at about 50% false positives at β = 1. This points to the LR's power deficit coming from estimating ψ at N = 150, and leaves a correctly calibrated rank test as an open direction. For the step signal the LR is far stronger than MK (θ = 1: 53% against 34%).
* **Interval coverage (FGTA, under M1-fitted bootstrap):**
  * Percentile and basic intervals cover 90.0–97.7% at β ≤ 1, ramp and step. The low cells are θ = 2 (90.0% percentile, β = 1 ramp) and the step at θ = 2 (90.7–91.3%).
  * At β = 1.5 they over-cover (99–100%).
  * The studentized and Wald intervals under-cover at β ≥ 1 (79–91%), and the OU-GLS interval does too (65–83%).
  * The basic interval is the most even: 90.7–97.7% where β ≤ 1.
* **Decision (A17, final): the M1 null stays the default** (`null_params="m1"`).
  * M0 cannot be the default: it destroys power at β < 1, the regime where the test is otherwise strongest.
  * The cost of M1 is a documented size excess: about 6–8% at β 1–1.5 on monthly and gappy masks (900 replicates), against a 3.5–6.5% gate. Gate 1 therefore remains **open** for Case A.
  * The candidate fix to try first is a reduced nominal level calibrated on the grid (option (c) above). M1-REML is not that fix: it is too conservative.
* **Interval to report for Case A: basic bootstrap under M1.** Percentile is the alternative. Coverage is 91–98% for β ≤ 1 and conservative at β = 1.5. Gate 2's [93.5%, 96.5%] band, which is defined for Mode A credible intervals but is the natural target here too, is missed in 6 of 11 cells at β ≤ 1 and in all four cells at β = 1.5. Most misses are over-coverage (96.7–97.7%, within about 2 MC SE). The under-coverage is at θ = 2: 93.0% for the ramp and 90.7% for the step. Studentized and Wald intervals are not reported.

**Notebook 05, part C: Case B, unknown-date step (Colab, 2026-12-07; monthly N = 150, true date mid-record, warp-speed bootstrap with the M0 null; 400 replicates per cell, MC SE 1.1 pp at 95%).** θ is the step in noise SDs. "Given detection" means among replicates with bootstrap p < 0.05, which is when an interval would be reported.

| Cell | θ | Reject | Date within ±183 d | Percentile CI coverage | Basic CI coverage | Detected (n) | Percentile, given detection | Basic, given detection |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| fGn β = 1.2 | 0 | 4.5% | — | (100%) | (12%) | 18 | — | — |
| | 1.5 | 21.8% | 65.0% | 98.0% | 90.8% | 87 | 98.9% | 87.4% |
| | 3 | 93.2% | 98.5% | 93.2% | 94.2% | 373 | 94.9% | 95.2% |
| spectral β = 0.8 | 0 | 3.2% | — | (99.8%) | (69%) | 13 | — | — |
| | 1.5 | 55.8% | 88.5% | 94.8% | 96.0% | 223 | 96.4% | 95.5% |
| | 3 | 98.2% | 100% | 94.8% | 94.8% | 393 | 95.4% | 95.4% |

* **Size: 4.5% and 3.2%.** Both are at or below nominal, so gate 1 holds for Case B in these two cells. The spectral cell is slightly under the 3.5% floor.
* **Interval:** the percentile interval covers 94.9–98.9% given detection, in all four cells. The basic interval drops to 87.4% for small, weakly detected steps (fGn θ = 1.5). At θ = 0 neither interval means anything (no true date).
* These coverages come from the pooled warp-speed bootstrap. Part E checked a per-replicate bootstrap (conflict 3 in `docs/plan_reconciliation_notes.md`); see below.

**Notebook 05, part E: per-replicate bootstrap for Case B (fGn β = 1.2, θ = 3, date mid-record, monthly N = 150, 49 bootstrap draws per replicate; 240 replicates: 40 from Colab 2026-12-07 plus 200 more of the same stream run locally 2026-12-13; MC SE 1.4 pp).**
* Mean θ̂ is 3.01, so the estimator is unbiased. (The first 40 replicates alone averaged 2.72, by chance.)
* The step is detected (p ≤ 0.05) in 88.3% of replicates. Warp speed detected it in 93.2% (part C).
* Percentile coverage is 87.9% (88.7% given detection) and basic coverage is 88.8% (89.2%).
* In the same cell, the warp-speed intervals covered 93.2–95.2% (part C, 400 replicates). Both numbers are coverage against the true θ, so in this cell the warp-speed interval is the better calibrated one. A per-replicate bootstrap with 49 draws under-covers by about 6–7 points; part of that is Monte Carlo noise in the endpoints with so few draws.
* **Decision:** keep the warp-speed percentile interval for Case B, reported only when a step is detected. The per-replicate bootstrap with B = 49 is not an improvement. β = 2.0, where the Stage 2 line reported a 6.0 pp error, is still untested.

**Notebook 05, part D: Case A Bayesian (Mode A) credible intervals (Colab, 2026-12-07; spectral, ramp, monthly N = 150; 100 replicates per cell, MC SE 2.2 pp; GL nodes 5/9, quadrature converged in all 400).**

| Cell | θ | 95% CrI coverage | Median CrI width | CrI excludes 0 | median posterior β (true) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| β = 0.8 | 0 | 95% | 2.14 | 5% | 0.60 (0.8) |
| β = 0.8 | 2 | 97% | 2.14 | **90%** | 0.57 (0.8) |
| β = 1.5 | 0 | 97% | 12.99 | 3% | 1.69 (1.5) |
| β = 1.5 | 2 | 100% | 12.83 | 7% | 1.69 (1.5) |

* **Mode A is calibrated at β = 0.8 (95–97%).** As a test it is also strong there: the CrI excludes 0 in 5% of null replicates and 90% at θ = 2. That is more than the frequentist M1 test gets at β = 1 (41%), and between it and β = 0.5 (99%).
* **At β = 1.5 the posterior integrates over persistence levels where a ramp is unidentifiable.** The CrIs are six times wider, coverage is conservative (97–100%), and the ramp is essentially undetectable, consistent with the frequentist and record-length results.
* The posterior β is low at 0.8 (0.57–0.60; the A16 grab-sample effect) and high at 1.5 (1.69).
* Gate 2 needs every cell within [93.5%, 96.5%] at 3,000 replicates. These 100-replicate cells are consistent with that at β = 0.8 and conservative at β = 1.5.
* Runtime: 39 s per replicate on Colab after the zeta-grid eigendecomposition speed-up (about 4.5 min before).
* The frequentist columns of part D use the M0 null (the part predates `null_both`), so they repeat the M0 power loss (10% at β = 0.8, θ = 2) and are not new evidence.

*Case B* (200 replicates, warp speed): size 4.5% (fGn β = 1.2) and 2.5% (spectral β = 0.8). Interval coverage at θ ∈ {1.5, 3}: percentile 90.5–95%, basic 91.5–95%. **Conditional on detection** (the case where an interval would be reported): percentile 94–97%, basic 90–95%. At θ = 0 the interval is meaningless (percentile 100%, basic 0–9%), and the root distribution is strongly skewed at small θ (2.5/97.5% roots −2.9/+1.0). Date within ±183 d of the truth: 64% / 98% at θ = 1.5 / 3 (fGn); 89% / 100% (spectral β = 0.8).

*Scaling breaks* (100 replicates per scenario, MC SE 2.2 pp):

| β above → below the break | τ_c | FGTA size (warp) | FGTA SD(θ̂)/SE | FGTA SE / oracle SE | Oracle size | OU-GLS | MK | Mean break LR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1.0 → 1.0 (control) | — | 8% | 1.16 | 0.84 | 4% | 20% | 48% | 0.9 |
| 0.5 → 1.5 (steepening) | 1 yr | **10%** | **1.50** | 0.72 | 8% | 22% | 45% | 0.4 |
| 0.5 → 1.5 | 30 d | 4% | 1.10 | 0.82 | 3% | 26% | 69% | 0.7 |
| 1.5 → 0.5 (flattening) | 1 yr | 5% | 0.83 | 1.34 | 7% | 18% | 50% | 2.2 |
| 1.5 → 0.5 | 30 d | 2% | 0.97 | 1.01 | 3% | 10% | 24% | 0.7 |

These match the A13 prediction (steepening below 1/yr is anti-conservative, flattening is conservative). Breaks are **not detectable** at monthly N = 150 (mean LR 0.4–2.2), and the broken fit's own SE was worse calibrated (SD/SE 1.08–1.64). Detecting breaks needs denser data (the burst mask, A15).

**[L] Literature check (2026-12-06).** Two machine-compiled reviews (117 arXiv papers) were checked: every arXiv ID resolves to the stated title and authors (two titles slightly misquoted), and the abstracts of the 11 papers that bear on Stage 1 were read. Several of the reviews' "connections to FGTA" overstate what the papers show, and both were written against the parallel v5.5 plan line. What matters for Stage 1:
* **No new evidence against the A16 conclusion.** Rate theory for Hurst estimation under additive noise (Gloter & Hoffmann 2007; Szymanski 2022: minimax rate $(n/\tau_n^2)^{-1/(4H+2)}$) concerns fBm ($1 < \beta < 3$) under infill asymptotics on a fixed interval. It explains slow β rates with a large nugget, but not the aliasing and τ0 coupling that make β < 1 unidentifiable from monthly grab samples.
* **Rounding biases persistence estimates downward** in finite samples (La Spada & Lillo 2011), and underestimated persistence makes trend tests anti-conservative. *Action:* add a laboratory-rounding cell (two significant figures) to the Stage 3 stress suite; Stage 3 interval censoring is the principled fix.
* **Random sampling with heavy-tailed gaps can erase long memory** for estimators that treat samples as a regular sequence (Philippe & Viano 2008). FGTA uses the true sample times, and the `jittered_gaps` mask tests this case.
* **Temporal averaging is an anti-aliasing filter** (Chan & Tsai 2012 for aggregates of SARFIMA processes). Composite or flow-averaged samples are less aliased than grab samples (relevant to A16), but they need the window-averaged variogram rather than the point variogram. The same applies to daily-mean discharge in A8. *Action:* note as a model requirement for A8; not implemented.
* **Low-frequency tempering** (finite storage; tempered fractional models, e.g. Li, Quiroz & Wang 2026) is a flattening break below 1/yr. A13 found flattening conservative (size 2–5%), so tempering is expected to cost power, not validity.
* **Stochastic seasonality** (year-to-year phase or amplitude jitter; seasonal long memory, Reisen et al. 2010) leaves broadened spectral peaks that fixed harmonics do not remove. It is in the Stage 3 stress suite (modulated seasonal drift) but untested in Stage 1 calibration. *Action:* add one jittered-seasonality null cell to the next calibration round.
* **Priors for β.** The penalised-complexity prior of Sørbye & Rue (2018) shrinks toward white noise. Its abstract notes that trend inference depends heavily on the noise model, and shrinking toward white noise narrows trend intervals exactly where A16 shows β is not identified. *Action:* not adopted for Mode A without a size check.
* **Prior art to cite.** Joint fitting of a deterministic signal and power-law noise, where omitting the signal biases the spectral index: Witt & Pol (2026), pulsar timing; an outside analogue of A17. Change-point tests under long memory (Case B context): Dehling, Rooch & Taqqu 2013; Tewes 2015; Betken & Wendler 2015; Gerstenberger 2018. Bayesian exact-likelihood Hurst estimation on short series (Likens et al. 2023, building on Tyralis & Koutsoyiannis). Detectability of trend changes under correlated noise (Stage 4): Beaulieu et al. 2024.

**[P1] Proposal (exploratory, 2026-12-06): regional low-frequency calibration of trend tests.**

*Diagnosis.* For a single record, the critical value a trend test needs depends steeply on persistence at the record scale. A test built only from the 8 slowest cosine patterns (immune to aliasing, nugget and τ0) needs a 95% critical value of 2.4–2.5 for β ≤ 0.6, 2.7 at 0.7, 3.2 at 0.8, 4.2 at 1.0, 5.3 at 1.2, 6.2 at 1.5 and 11 at β = 2 (monthly, N = 150; 600 replicates per β up to 1.2, 300 above). With the right critical value this crude statistic is as powerful as any tested (β = 1: 23/60/85% at θ = 1/2/3, against size-adjusted FGTA LR 10/32/62% and Mann–Kendall 18/52/89%). The trend and the evidence about record-scale persistence occupy the same few frequencies of one record ("naturally trendy", Cohn & Lins 2005). The β < 1 identification problem (A16) is separate: it is a high-frequency problem, and it matters for trend testing only through the white share at low frequencies.

*Method.* Per site: trend contrast $a^\top y$ (OLS ramp) and $q_L = 24$ "placebo" projections $W^\top y$ (frequency-ordered cosines orthogonalized against the seasonal nuisance and the ramp, covering about 6 months to the record length). The statistic is $t = a^\top y / \sqrt{\overline{(W_{1:8}^\top y)^2}}$. The placebos carry information about the low-frequency spectrum but none about the trend. Their likelihood uses FGTA's Box-Cox variogram plus a white component (aliasing and laboratory noise), with σ² profiled. Across the K sites of a region, an empirical-Bayes prior over the white share (EM, nonparametric on a grid) and a regional posterior over β are estimated. Each site's 95% critical value is taken from the posterior-predictive mixture of the null laws of $t$. The model fits the generator's pooled placebo covariance well: β = 1.0 → 1.0 and 1.5 → 1.45, with model critical values equal to or slightly above the empirical ones.

*Simulation* (spectral generator to 1 h, monthly N = 150, per-site white share U(0, 0.4); 30 sites per region; 1,200 null sites per scenario, MC SE 0.6 pp; code `benchmarks/exploratory/regional_lf.py`):

| Scenario | Regional EB: size | Power θ = 1/2/3 | Site alone (Bayes): size | Power | Oracle plug-in (true β): size | Mann–Kendall size |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| β = 1.0, common | 4.4% | 19/53/88% | 4.0% | 15/39/66% | 9.5% | 48% |
| β ~ N(1.0, 0.2²) across sites | 6.1% | 20/55/85% | 4.2% | 18/44/70% | 10.1% | 45% |
| β = 1.0 + shared regional hump (1 SD, orthogonal to the ramp) | 0.1% | 0/2/6% | 1.3% | 6/19/31% | 3.2% | 50% |
| β = 1.5, common | 4.8% | 7/15/23% | 5.9% | 6/11/18% | 7.8% | 80% |
| β = 0.5, common | 4.2% | 73/99/100% | 2.1% | 50/93/99% | 5.6% | 7.2% |
| β = 1.0, 10 sites per region | 5.3% | 17/48/79% | 5.4% | 15/39/64% | 10.7% | 50% |

*Findings.*
1. The empirical-Bayes treatment of the per-site white share is what controls size: plugging in each site's own estimate gives 8–11% even at the true β.
2. Pooling buys power: +14 and +22 points at θ = 2 and 3 for β = 1 over the same method without pooling, and more than FGTA's M1-null test in the A17 study (21/31/78% at 6.0% size; separate replicates, same generator, no added white noise). Ten sites per region are enough.
3. Sites more persistent than their region are under-protected: in the heterogeneous scenario, sites with true β > 1.2 rejected 10.2% (regional EB) or 8.6% (with β uncertainty). Per-site partial pooling (a joint EB prior over β and the white share; 50 regions) gave 4.5% overall and 7.5% for β > 1.2 (93 sites, ±2.3 pp), a modest improvement only.
4. A shared regional non-trend signal makes the method extremely conservative: it inflates the placebos, so power collapses. Size stays safe.
5. At β = 1.5 even the oracle has only 25% power at θ = 3: monthly records of 12.5 years cannot detect such trends by any calibrated method.

*Follow-up checks (2026-12-06; 1,200 null sites per scenario unless stated, MC SE 0.6 pp).*

| Scenario | Regional EB | EB + β uncertainty | Site alone (Bayes) | Cautious max rule | Mann–Kendall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Noise 30% shared across sites | 5.2% | 3.2% | 4.0% | 2.4% | 51% |
| Noise 60% shared across sites | 7.0% | 5.9% | 5.3% | 3.6% | 53% |
| Irregular, site-specific masks (480 null sites, ±1.0 pp) | 4.0% | 2.5% | 3.5% | 2.3% | 49% |
| β ~ N(1, 0.3²): all sites | 5.6% | 4.9% | 4.9% | 4.0% | 46% |
| β ~ N(1, 0.3²): sites with β > 1.2 (299) | 10.4% | 9.7% | 8.0% | 7.7% | — |
| Seasonal cycle varies year to year (amplitude ×(1 + 0.3 z), phase sd 0.5 rad) | 4.2% | 2.8% | 5.0% | 2.2% | 39% |
| Values rounded to 0.5 noise SD | 5.3% | 4.1% | 5.2% | 3.3% | 49% |
| Values rounded to 1.0 noise SD | 4.8% | 3.4% | 4.7% | 3.2% | 47% |

* Realism checks (2026-12-06), against the baseline (β = 1.0, common: power at θ = 2 of 53% regional EB, 45% EB + β uncertainty, 39% site alone):
  * Reporting resolution (rounding) changes nothing.
  * Year-to-year variation in the seasonal cycle is not absorbed by the fixed harmonics. It leaks into the placebos as apparent persistence: the regional β estimate is 1.42 instead of 1.0 and the oracle plug-in is 13% hot.
  * The regional and site-alone critical values stay at or below 5%. The cost is power: at θ = 2, 47% regional EB and 38% EB + β uncertainty.
* Correlated noise and irregular masks are handled. Strong correlation (60%) reduces the effective number of sites, and the regional versions run 1–2 pp hot.
* **Sites more persistent than their region remain under-protected, and none of the fixes tried removes this.** The fixes were a joint EB prior over (β, white share), a contaminated prior (25% flat), and the larger of the regional and site-alone critical values. The max rule helps only partly, at the power of the site-alone method. The site-alone Bayesian critical value is itself 6.5–8% for these sites. A posterior-predictive critical value is calibrated on average over the prior, not for each β, and a single record carries too little record-scale information to flag its own excess persistence. Routes not yet tried: priors informed by catchment or solute covariates (more homogeneous groups), and a site-level worst case over its own β interval, which recovers frequentist control at a large power cost.
* Shared regional non-trend signals (scenario C): not fixed. Whether a common slow signal should count as noise depends on the question. For an absolute site trend, common random variability *is* noise, and the method's conservatism is then the correct price. For a site trend relative to its region, the common mode should be removed from both the trend contrast and the placebos (a differential, BACI-like test; Stage 2 line).

*Record length (30-year monthly records, statistics for the first 12.5/20/25/30 years; 1,200 sites per β; per-site white share U(0, 0.4)).* Minimum trend detectable with 80% power, in standard deviations over a 10-year window **per decade**:

| β | Best possible (known noise level): 12.5 / 20 / 25 / 30 yr | Regional EB + β uncertainty: 12.5 / 20 / 25 / 30 yr | Site alone (Bayes): 12.5 / 20 / 25 / 30 yr |
| :--- | :--- | :--- | :--- |
| 0.5 | 0.70 / 0.36 / 0.25 / 0.19 | 0.87 / 0.47 / 0.34 / 0.26 | 1.18 / 0.62 / 0.46 / 0.35 |
| 0.8 | 1.07 / 0.60 / 0.46 / 0.37 | 1.55 / 0.85 / 0.70 / 0.54 | 1.72 / 0.99 / 0.78 / 0.64 |
| 1.0 | 1.74 / 1.09 / 0.89 / 0.73 | 2.35 / 1.41 / 1.11 / 0.94 | 3.12 / 1.87 / 1.50 / 1.24 |
| 1.2 | 2.70 / 1.71 / 1.38 / 1.16 | 3.54 / 2.26 / 1.82 / 1.56 | > 4 / 3.19 / 2.55 / 2.17 |
| 1.5 | 3.88 / 2.61 / 2.16 / 1.87 | > 4 / 3.58 / 2.95 / 2.48 | > 4 / > 4 / 3.97 / 3.39 |

False-positive rates of the regional method stayed within 2.4–5.9% at every β and length. **Mann–Kendall gets worse with longer records** at β ≥ 0.8 (β = 0.8: 22 → 33%; β = 1.0: 46 → 64%; β = 1.5: 75 → 86% from 12.5 to 30 years), because its variance assumption becomes more wrong as the record covers more low-frequency variability. Findings:
- Going from 12.5 to 20 years cuts the minimum detectable rate by about 40%, and to 30 years by about 60%, at every β.
- A trend of 1 SD per decade needs about 20 years at β ≤ 0.8, about 25–30 years at β = 1.0, and more than 30 years at β ≥ 1.2.
- The detectable *total* change is nearly constant in record length at β ≈ 1 (≈ 2.8 SD), and grows slowly at β > 1.
- The regional method is within 20–30% of the known-noise bound at 20–30 years. The site-alone method needs 30–60% larger trends.

*Sampling frequency vs record length (2026-12-06; `regional_lf.py freq`, `regional_lf_freq_summary.py`).* Setup:
- One weekly 30-year series per replicate, 1,000 replicates per β, white share U(0, 0.4).
- Quarterly, monthly and fortnightly designs are every 13th, 4th and 2nd weekly sample. Statistics are computed for the first 12.5/20/25/30 years.
- Calibration is site alone (Bayes), so the numbers isolate the design.

Minimum trend detectable with 80% power (10-year SDs per decade):

| β | Sampling | 12.5 / 20 / 25 / 30 yr, slow-pattern test (site alone) | Known-noise bound, same lengths |
| :--- | :--- | :--- | :--- |
| 0.5 | quarterly | 1.87 / 0.94 / 0.68 / 0.52 | 1.10 / 0.55 / 0.39 / 0.30 |
| 0.5 | monthly | 1.12 / 0.59 / 0.42 / 0.32 | 0.65 / 0.35 / 0.25 / 0.19 |
| 0.5 | weekly | 0.69 / 0.35 / 0.25 / 0.20 | 0.39 / 0.20 / 0.15 / 0.12 |
| 1.0 | quarterly | 3.08 / 1.86 / 1.49 / 1.26 | 1.94 / 1.17 / 0.91 / 0.73 |
| 1.0 | monthly | 2.99 / 1.86 / 1.54 / 1.28 | 1.77 / 1.11 / 0.87 / 0.72 |
| 1.0 | weekly | 3.11 / 1.95 / 1.54 / 1.28 | 1.73 / 1.08 / 0.86 / 0.72 |
| 1.5 | quarterly | > 6 / 4.55 / 3.81 / 3.32 | 3.83 / 2.58 / 2.20 / 1.91 |
| 1.5 | monthly | > 6 / 4.64 / 3.87 / 3.39 | 3.90 / 2.63 / 2.19 / 1.91 |
| 1.5 | weekly | > 6 / 4.70 / 3.94 / 3.42 | 3.91 / 2.61 / 2.19 / 1.91 |

Findings:
- **At β ≥ 1, sampling more often buys nothing; only years help.** Quarterly and weekly sampling give the same detectable trend, even under the known-noise bound. The uncertainty comes from slow variability, which extra samples within the same years do not average out.
  - Example at β = 1: 20 years of quarterly samples (81 values) detect 1.86. 12.5 years of weekly samples (653 values) detect 3.11.
- **At β = 0.5, frequency matters as much as length.** Each step from quarterly to monthly to weekly cuts the detectable trend by about 40%, because short-memory and white variability do average out.
- False-positive rates of the site-alone calibration:
  - β = 0.5: 1–3% (conservative);
  - β = 1.0: 3–6%;
  - β = 1.5: 4–6%, except quarterly at 6–8%.
- **Monitoring-design implication:** where β ≥ 1 (most of the USGS records above), a long quarterly record beats a short intensive one. Sampling-frequency upgrades pay off only for constituents dominated by short-memory or white variability.

*Real-data check (USGS, 2026-12-06; `benchmarks/exploratory/usgs_lf.py`).*

Data:
- Water Quality Portal discrete samples (NWIS stream sites). Specific conductance in 2004–2023 and 1991–2010, nitrate + nitrite in 2004–2023, chloride in 1991–2010.
- Sites qualified with at least 10 samples a year in 18 of the 20 years, and at least 200 months with a sample after thinning to one sample per month (the one nearest the 15th). Values were log10.
- A region is one constituent within one HUC-2 basin: 19 regions of 7–44 sites, 379 site records in all.

The placebo backtest uses two pseudo-statistics that contain no trend by construction: the ramp is replaced by the first or second slow placebo, and that placebo is dropped from the likelihood. Their rejection rate checks the calibration on real noise.

| Constituent group (sites) | Pseudo, site alone | Pseudo, regional EB + β unc. | Pseudo, hierarchical | Trend, site alone | Trend, regional EB + β unc. | Seasonal Kendall | Mann–Kendall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Specific conductance 2004–23 (101) | 3.5 | 2.5 | 3.0 | 3.0 | 3.0 | 57 | 47 |
| Specific conductance 1991–2010 (140) | 9.3 | 6.8 | 7.9 | 20.0 | 4.3 | 69 | 64 |
| Nitrate + nitrite 2004–23 (94) | 4.3 | 4.8 | 4.8 | 8.5 | 7.4 | 60 | 48 |
| Chloride 1991–2010 (44) | 2.3 | 2.3 | 2.3 | 13.6 | 9.1 | 80 | 73 |
| **All (379)** | **5.7** | **4.6** | **5.1** | **11.9** | **5.3** | **65** | **56** |

All values are % of sites; the pseudo columns average the two pseudo-statistics.

Findings:
- **Calibration on real noise is about right on average, but not uniform.**
  - Averaged over both pseudo-statistics, the false-positive rate is 4.6–5.7%.
  - Split by placebo, the first is hot (7–9%) and the second cold (2–3%). On real data the S-shaped pattern carries more energy than the U-shaped one; the stationary-increment power law predicts the reverse. That is a shape mismatch at the two lowest frequencies.
  - Failures cluster by region. Four of 19 regions reject the first pseudo-statistic at 24–42%: specific conductance 1991–2010 in HUC 10, 16 and 17, and nitrate + nitrite in HUC 02. All four show region-wide S-shaped slow changes. Without them the rates are 4.2% and 1.9%.
  - These failures are not a data-handling artefact. Re-running HUC 10 with field conductance only (no switch between field and laboratory parameter codes) left the first pseudo-statistic hot.
- **Detection on real data is low.** The slow-pattern test flags 5–12% of sites; seasonal Kendall flags 65%.
  - Every site the slow-pattern test flags is also flagged by seasonal Kendall; 200 sites are flagged only by seasonal Kendall.
  - The median critical value is about 4.7 and the median |t| is 1.4. The median |trend| is 6–14% per decade.
  - So most 20-year trends that seasonal Kendall reports are no larger than the series' own decade-scale variability. The data cannot settle whether that variability is persistent noise (then seasonal Kendall is badly oversized, as in the simulations) or non-linear signal (then the slow-pattern test discards real change). That is the single-record limit again, now seen on real records.
- **Pooling did not buy power on real data** (trend detection: 11.9% site alone vs about 5% for every regional variant), unlike the simulations.
  - Real regions are heterogeneous: within-region site β spans roughly 0.5 to the grid edge.
  - A few sites with strong, curved changes push the regional β up (to 2.6, the grid edge, in specific conductance 1991–2010 HUC 04 and 08). That raises every site's critical value. In specific conductance 1991–2010 HUC 04 (Great Lakes), site-alone calibration flags 82% of sites and regional calibration 14–21%.
  - The hierarchical prior did not prevent this.
  - Regions defined by HUC-2 basin are too coarse. Grouping by β class or catchment type, or a site-level mixture, would be needed before pooling helps.
- **Shared regional signals are real.** The mean correlation of placebo projections between sites in a region is 0.07–0.34. That reduces the effective number of sites, which supports the differential (common-mode-removed) test as the next step for regional networks.

*Pooling by β class instead of by basin (2026-12-06).* Each site's β is estimated (posterior mean, flat prior, from its own placebo likelihood) and sites are pooled within terciles of that estimate; classes with fewer than 8 sites are merged into a neighbour. Fixed cut points do not work because single-site posterior means are strongly shrunk: a true β of 0.47 gave 1.13.

Simulation, false-positive % (null sites) and power at θ = 2:

| Scenario | Site alone | Region-wide EB + β unc. | β-class EB + β unc. | β-class, size at true β 0.8–1.6 |
| :--- | :--- | :--- | :--- | :--- |
| N: β ~ U(0.4, 1.9), 90 sites, 80 regions (2,880 null sites) | 4.6 / 40% | 4.8 / 40% | **8.9** / 47% | 10–12% |
| O: 80% β = 0.7, 20% β = 1.6, 60 sites, 80 regions (1,920 null sites) | 2.7 / 72% | 4.2 / 76% | 5.2 / 71% | 6.3% (β = 1.6) |

USGS (379 sites; pseudo = mean of the two no-trend statistics):

| Grouping | Pseudo false-positive % | Trend flagged % |
| :--- | :--- | :--- |
| Site alone | 5.7 | 11.9 |
| HUC-2 basin | 4.6 | 5.3 |
| β terciles, all sites | 7.6 | 16.6 |
| β terciles within constituent | 7.5 | 15.8 |

* **Pooling by estimated β class is not valid.** Classes built from an estimate of the same placebos select on noise. A site whose placebos happen to look less persistent than its true β lands in a low class, and that class's narrow prior gives it too small a critical value. In the heterogeneous simulation (N) the method runs at 9–10% overall and 10–13% at true β 0.8–1.6. On real data the extra detections come with extra false positives (pseudo 7.6% against 4.6% for basin pooling).
* In the two-type mixture (O), β classes reduce the excess at the persistent sites (7.6% → 6.3%) but cost power. They are not a fix there either.
* Groups must come from information outside the series (constituent, catchment type or land use, data provider), or each site keeps its own calibration. The robust way to protect persistent sites remains the cautious max rule, at a power cost.

*Status and next steps.* Exploratory; not part of the locked specification. Before any adoption:
- (i) sites with correlated noise (real regions), which reduces the effective number of sites;
- (ii) irregular, site-specific masks;
- (iii) a treatment of shared regional signals (common-mode modelling, linking to the Stage 2 line);
- (iv) a literature check on panel and regional long-memory estimation, and on low-frequency inference (Müller & Watson);
- (v) a real-data test on a regional network: done above (USGS). It found calibration about right on average, failures clustered in regions with S-shaped slow change, and no power gain from HUC-2 pooling;
- (vi) a regional grouping on external covariates (catchment type, land use); grouping on estimated β was tried and fails size (above). Also a model for the two lowest frequencies (shape mismatch).

**Weaknesses recorded.**
* No calibration evidence exists yet (the README claim was withdrawn, A10).
* The tests check internal consistency only (A10).
* The Case B post-selection interval is meaningless when there is no step, and its calibration rests on warp-speed pooling (A11). In the pilot, the percentile interval conditional on detection covered 94–97%. Report it only when a step is detected, and confirm with per-replicate bootstraps.
* FGTA's Mode B test lost about half its power at θ ≥ 2 when the null was simulated from the M0 fit (trend absorbed as persistence). Fixed by A17 (M1 null, 3× power at θ = 2–3 in a local study). Size under M1 at β = 2 (fBm, 8.5%) awaits the notebook 05 run. Even before the fix, FGTA was better calibrated than its competitors but not more powerful after size adjustment; whether M1 changes the size-adjusted comparison is answered by notebook 05.
* $\alpha_f$ is identifiable only with burst sampling (A15).
* The Mode A burst-mask budget is infeasible as specified (A15).
* Per-cell Bayesian coverage gates on misspecified data generators are ambitious and should have pre-declared fallbacks.
* Censoring (Stage 3) limits real-data use to well-measured analytes.
* For β < 1, a fixed τ0 biases β, and aliasing limits what grab samples can identify (A16). Freeing τ0 or using the OU-mixture does not fix it: β < 1 is not identifiable from grab samples alone. Aliased β ≈ 0.8–1.0 in monthly data is a hard regime for every trend method tested.

**Novelty assessment.** The variogram family (Schlather 2014), intrinsic REML (Kitanidis), $g$-prior change points and bootstrap sup-LR are all individually established. The contribution is the integrated, calibrated inference package for irregular, persistent records. That contribution rests entirely on the §3.4 evidence, together with the A12–A14 studies.

