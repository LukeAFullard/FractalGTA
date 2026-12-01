# Fractal Gauge Trend Attribution (FGTA): Research & Implementation Plan (v5.4 — v5 Locked Specification + Amendments A1–A18)

**Programme Status:**
* **GO (Execute Immediately):** Stage 0 numerical proof verification (`test_stage0_proofs.py`) and Stage 1 standalone univariate fractional inference core (`fgta_stage1`).
* **HOLD (Gated Behind Stage 1):** Stage 2 Hydrologic Interferometer (dedicated Design Note required after the A7 coherence pilot; A7 pilot runnable in parallel), Stage 3 censoring and environmental realism (promotable ahead of Stage 2 if A7 fails), Stage 4 prospective monitoring design, and any universal claims of detection-time reduction.

> **v5.4 provenance.** This document is the v5 plan *verbatim* (source SHA-256 `6f23cf93fec00934456dd21f72dc50fc2d1c18adeb759fd01823a65ffaaeddc5`) with amendments applied as tracked edits: A1–A5 (pre-benchmark review), A6–A8 (flow and single-site multi-variable extensions, 2026-11-30), A9–A17 (statistical, mathematical, and computational feasibility audit + Colab GPU execution strategy, 2026-12-01), and A18 (A14 GPU pilot findings: geometry-aware $\tau_0$ default for high-frequency bursts and Case B conditional bootstrap decision, 2026-12-01). Deleted v5 text is shown as ~~strikethrough~~; inserted text is marked **[A1]**–**[A18]**. No other v5 text has been changed. Recorded limitations L1–L4 and code-review implementation requirements CR1–CR17 are appended as Appendices A and B.
>
> | ID | Section amended | Change |
> | :--- | :--- | :--- |
> | A1 | §2.3 Case B Mode A | Candidate-date prior uniform in **time**, not over candidates |
> | A2 | §1 novelty; §3.3 competitor (2) | Switching baseline defined as FGTA family + REML regime selection; contribution = inference package |
> | A3 | §3.3 calibration DGPs 1–2 | Explicit, reported high-frequency cutoff for β ≤ 1 generators |
> | A4 | §2.3 Case A; §3.4 gate 1 | Case A Mode B procedure: common-z₀ profile LR + parametric bootstrap |
> | A5 | §3.4 gates 1–2 | Pooled MAD ≤ 0.60 pp plus mean-signed-deviation check |
> | A6 | §2.3 model; §3.3 benchmark | Flow (log-discharge) as an optional known covariate in $\mathbf{X}_0$ (Stage 1, implemented) |
> | A7 | §4 (new 4.0) | Band-by-band coherence pilot (flow, paired catchments, and conservative tracers) as the Stage 2 entry go/no-go |
> | A8 | §4 (new 4.5) | Flow as a jointly modelled fractal reference (Model 1A-F / 1B-F), state-space, broken-power-law flow covariance |
> | A9 | §2.3 Case B & Case A-$g$; §2.4; §3.4 | Replace fixed $g = m_0$ with physically anchored scale-invariant prior $g_{\text{eff}}(t_0, \boldsymbol{\psi}) = c_\theta^2 s_{\text{ref}}^2(\boldsymbol{\psi}) D_{t_0}(\boldsymbol{\psi})$ (plus optional zero-Cholesky JZS/Cauchy mixture) |
> | A10 | §2.1; §2.2; L1–L2 | Raise $\alpha_{\min}$ from $0.25$ to $0.75$ (corner $\beta = 1.70$) to prevent multi-year crossover distortion; record general $\beta \gt 1$ monotonicity |
> | A11 | §2.3 Case A Mode B; §3.4 gate 1 | Calibrate Case A Mode B 95% CI via REML on $\mathbf{z}_1$ and profile-LR test inversion (eliminating profile-ML downward $\hat{\beta}_1$ bias) |
> | A12 | §2.3 Case B Mode B & Mode A; §2.4 | Remove invalid percentile `ci_95_post_selection`; report `ci_95_cond_t0_hat` + `ci_95_simultaneous_t0_hat`; burst-safe time-separated `top_k` and multi-peak Mode A grid |
> | A13 | §2.1; §2.2.4; §2.4; L4 | Exact $O(p_0 N^2)$ compact Householder WY contrast projection (~10×) + Hessian-aligned Student-$t$/Sobol importance integrator (`rotated_is`, PSIS-$\hat{k} \le 0.5$ gate, ~50–100×) with `simpson_gl` gold-standard reference/fallback |
> | A14 | §2.2.2; §3.3; §3.4 gate 2 | Default nugget prior $\operatorname{Beta}(0.5, 1.5)$; two-tier Gate 2 (2a SBC + 2b 72-cell interior $[93.5\%, 96.5\%]$ / 24-cell boundary guard $[91.5\%, 98.0\%]$); mandatory 100-rep pilot and Case B warp-speed vs. full-bootstrap verification pilot |
> | A15 | §3.3; §3.4 gate 4 | Mask-invariant physical-time high-frequency cutoff for DGPs 1–2 (including OU $\lambda_{\max}$); move Lennartz & Bunde (2011) DFA2 to Regular-Grid Sub-Benchmark |
> | A16 | §2.2; §2.3; §4.0; §4.5; §6 | Extend `flow_covariates()` with nonlinear and causal antecedent $\log Q$ filters (Stage 1 baseline for A8); define `seasonality="modulated"` explicitly; $\Delta_{\text{ref}} \lt 0.5\Delta_{\min}$ guard; paired-catchment priority & Stage 3 promotion path |
> | A17 | §3.3; L4; CR16 | Record ~400h Google Colab GPU budget (strictly `float64`, Drive-checkpointed `.ipynb` notebooks), shared-mask Cholesky amortization for Mode A MC sweeps, and batched FP64 GPU optimization/bootstrap for Mode B |
> | A18 | §2.1; §3.3; CR17 | Conditional log-uniform $\tau_0$ marginalization on high-frequency bursts ($\Delta_{q05} \lt 4\text{ d}$, $\tau_0 \in [\min(0.05, 0.25\Delta_{q05}), 2.0]\text{ d}$; fixed $1.0\text{ d}$ when $\Delta_{q05} \ge 4\text{ d}$), resolving both fixed-large and fixed-small $\tau_0$ burst bias seen in Pilot 1; lock GPU-amortized conditional parametric bootstrap for Case B Mode B after Pilot 2 ruled out pooled warp-speed at $\beta = 2.0$ (`6.0 pp` error) |

**Objective:** Build, mathematically verify, and benchmark an open-source continuous-time statistical framework for trend detection, step-change localization, and attribution in irregularly sampled, persistent ($1/f^\beta$) environmental time series.

---

## Executive Summary of Design Lock (v1 $\to$ v5.3)

Five rounds of adversarial mathematical, statistical, and computational review resolved every structural defect before benchmarking began:

| Design Area | Locked v5.3 Solution |
| :--- | :--- |
| **Architecture & Risk Isolation** | Stage 1 (univariate fractional inference core) is completely decoupled from Stage 2 (cross-tracer interferometer) and independently publishable; Stage 3 censoring can advance ahead of Stage 2 if A7 fails. |
| **Short-Scale Roughness & Long Memory** | **Decoupled roughness-generalized intrinsic variogram** with $\alpha_f$ free inside the provably CND interior $[\max(0.75,\, \beta - 1 + \varepsilon_\alpha),\, 2.0]$ (**[A10]** eliminating both v3 analyticity, v4 burst-mask bias, and low-$\alpha_f$ multi-year crossover distortion). |
| **Nugget Parameterization & Priors** | Scale-invariant nugget fraction $f = \rho / (\rho + \gamma(\Delta_{\text{ref}}))$ anchored at a **fixed physical lag** $\Delta_{\text{ref}} = 30\text{ d}$ (with $\Delta_{\text{ref}} \lt 0.5\Delta_{\min}$ warning), proper $\operatorname{Beta}(0.5, 1.5)$ default prior (**[A14]**), and exact logit Jacobian. |
| **Bayesian & Frequentist Unknown-Date Steps** | Both Mode A (**[A9]** physically anchored scale-invariant prior $g_{\text{eff}} = c_\theta^2 s_{\text{ref}}^2 D_{t_0}$ + optional JZS Cauchy mixture, time-uniform date prior) and Mode B (`sup-LR` with time-separated non-maximum suppression + conditional and simultaneous LR-inverted CIs, **[A12]**) operate on the **same nuisance-free contrast vector** $\mathbf{z}_0 = \mathbf{Q}_0^T \mathbf{y}$ with **time-span trimming** and strict Bayesian vs. frequentist terminology. |
| **Fast Exact Linear Algebra & 3D Integration** | **[A13]** Exact $O(p_0 N^2)$ compact Householder WY contrast projection + Hessian-aligned Student-$t$/Sobol 3D importance integration (`rotated_is`, audited by PSIS-$\hat{k} \le 0.5$ and $\text{ESS} \ge 200$) verified against non-overlapping composite Simpson + inner GL (`simpson_gl`) with scale-free tolerances. |
| **Benchmark Fairness & Exit Gates** | Neutral DGPs with mask-invariant physical cutoffs (**[A15]**), REML regime-selection baseline, domain-split competitors (DFA2/Chang/Hartl strictly on regular grids), Case A REML-calibrated LR-inverted CI (**[A11]**), mandatory Case B warp-speed pilot, Gate 1 ($\pm 3.8\,\text{SE}$), and two-tier Gate 2 (SBC + 72-cell interior / 24-cell boundary guard, **[A14]**). |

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

**[A2]** Because a $\tau_0$-regularized switching baseline built from the same $(1 + (\Delta/\tau_0)^{\alpha_f})$ regularization spans the same family as FGTA (in contrast space the regimes differ only by a constant and a scale absorbed by $\mathbf{Q}$ and $\sigma^2$), the variogram family itself is **not** claimed as the contribution. The contribution is the **inference package**: physically anchored nugget handling, decoupled roughness, full $(\beta, \alpha_f, f)$ uncertainty propagation (marginalization across $\beta = 1$ rather than regime selection), and burst-safe unknown-date step detection.

**Honest Physical Limit on Ramps Near $\beta \to 3$:** Under both stationary ($\beta \lt 1$) and intrinsic ($\beta \gt 1$) power-law noise, the variance of a linear ramp estimator scales as $\sim T^{\beta - 3}$ (standard error $\sim T^{(\beta - 3)/2}$), so **precision (inverse variance) improves only as $\sim T^{3 - \beta}$**. As $\beta \to 3$, deterministic linear ramps become nearly confounded with the stochastic low-frequency field (a random linear slope at $\beta = 3$). Wide credible and confidence intervals for ramps at $\beta \gt 2$ are honest uncertainty quantification, not method failure.

---

## 2. Stage 0: Verified Mathematical Specification (Univariate Core)

All Stage 1 equations below are locked for immediate verification in `test_stage0_proofs.py` and implementation in `fgta_stage1`.

### 2.1 Decoupled Roughness-Generalized Intrinsic Variogram
Let $\Delta = |t - t'| \ge 0$ be the lag between observations, $\tau_0 \gt 0$ be a short-scale crossover constant, $\beta \in (0, 3)$ be the long-memory spectral exponent, and $\alpha_f \in (0, 2]$ be an independent short-scale roughness index (inspired by Gneiting & Schlather 2004). Define the **Decoupled Roughness-Generalized Semi-Variogram**:
$$\gamma(\Delta; \beta, \alpha_f, \tau_0) = \begin{cases} \dfrac{\left(1 + (\Delta / \tau_0)^{\alpha_f}\right)^{(\beta - 1)/\alpha_f} - 1}{\beta - 1} & \beta \in (0, 3) \setminus \{1\} \\[8pt] \dfrac{1}{\alpha_f} \ln\!\left(1 + (\Delta / \tau_0)^{\alpha_f}\right) & \beta = 1 \end{cases}$$

Define the **provably valid feasible domain** (with boundary margin $\varepsilon_\alpha = 0.05$ and ~~$\alpha_{\min} = 0.25$~~ **[A10]** $\alpha_{\min} = 0.75$):
$$\mathcal{D}_{\text{CND}} = \left\{(\beta, \alpha_f) : \beta \in [0.02, 2.90], \;\; \alpha_f \in \left[\max\!\left(\alpha_{\min},\, \beta - 1 + \varepsilon_\alpha\right),\, 2.0\right]\right\}$$
**[A10] Rationale for $\alpha_{\min} = 0.75$ (and $\beta \gt 1$ Roughness Monotonicity):** Because the crossover residual scales as $(1 + (\Delta/\tau_0)^{\alpha_f})^{-1}$, allowing $\alpha_f$ down to $0.25$ at $\tau_0 = 1\text{ d}$ stretches the crossover across 5–8 decades ($1/(1 + 30^{0.25}) = 0.30$ at 30 days and $0.11$ at 10 years, reducing $\gamma(365) - \gamma(30)$ by $58\%$ at $\beta = 0.5$ and inflating $\gamma(30)$ by $+42\%$ at $\beta = 1.0$), turning $\alpha_f$ into a multi-year slope distortion confounded with $(\beta, f)$ on monthly records. Raising $\alpha_{\min} = 0.75$ (shifting the exact piecewise-linear corner of $\alpha_{\text{lo}}(\beta)$ from $\beta = 1.20$ to $\beta = 1.70$) keeps the residual crossover at $\Delta = 30\text{ d}$ to $\le 7\%$ ($<1\%$ at 1 year) while still spanning the full realistic hydrological short-scale roughness range ($H_{\text{short}} \in [0.375, 1.0]$, from rougher-than-OU through exponential $\alpha_f = 1$ to smooth $\alpha_f = 2$). Note also that for all $\beta \gt 1$, $\alpha_f \gt \beta - 1$ implies the continuous component's short-scale spectral slope $1 + \alpha_f \gt \beta$; any excess high-frequency roughness beyond $\beta$ is absorbed by the white-noise nugget $\rho$.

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
* **Exact numerical evaluation & $O(p_0 N^2)$ projection:** Let $u = \alpha_f^{-1}\ln(1 + (\Delta/\tau_0)^{\alpha_f})$ and $\delta = \beta - 1$. Compute $\gamma = \operatorname{expm1}(\delta u)/\delta$ for $\delta \neq 0$ and $\gamma = u$ for $\delta = 0$. **[A13]** Compute $\mathbf{Q}^T \mathbf{\Gamma} \mathbf{Q}$ via compact Householder QR reflectors (compact Householder WY BLAS-3, $8 p_0 N^2$ flops) rather than dense matrix multiplications ($4 N^3$ flops)—mathematically identical to machine precision with ~10× wall-clock speedup at $N \approx 1{,}400$.
* **Decoupled primary model vs. ablations:** Primary Stage 1 treats $\alpha_f$ as a free parameter on $\mathcal{D}_{\text{CND}}$ (integrated out in Mode A; maximized in Mode B). Stage 1 benchmarks compare it against two ablations: (a) fixed $\alpha_f \equiv 1$ (valid on $\beta \le 1.95$), and (b) coupled $\alpha_f(\beta) = (1+\beta)/2$, explicitly reporting the burst-mask $\hat{\beta}$ bias of the coupled variant. (Validity outside $\beta \le 1 + \alpha_f$ is an open mathematical question and is never assumed.)
* **Short-scale cutoff $\tau_0$:** Treated as a consequential modeling parameter (default $\tau_0 = 1\text{ day}$ for daily/monthly water quality), evaluated via a dedicated $\tau_0$ sensitivity sweep across grab, replicate, and burst masks.

---

### 2.2 Physically Anchored Nugget Fraction, Proper Priors, and Adaptive 3D Integration

1. **Physically Anchored Nugget Fraction ($f \in (0, 1)$):** Anchor the reference lag $\Delta_{\text{ref}}$ on **fixed physical grounds** (default $\Delta_{\text{ref}} = 30\text{ days}$, user-configurable and always reported)—never the median consecutive sampling interval, which collapses on burst-augmented records. **[A16]** Emit a `RuntimeWarning` whenever $\Delta_{\text{ref}} \lt 0.5\,\Delta_{\min}$ (e.g., annual data passed with default $\Delta_{\text{ref}} = 30\text{ d}$), recommending a physically supported reference lag. Define:
   $$f = \frac{\rho}{\rho + \gamma(\Delta_{\text{ref}}; \beta, \alpha_f, \tau_0)} \in (0, 1) \quad \Longleftrightarrow \quad \rho(\beta, \alpha_f, f) = \frac{f}{1 - f}\,\gamma(\Delta_{\text{ref}}; \beta, \alpha_f, \tau_0)$$

2. **Proper Priors with Integrable Tails:**
   * $\beta \sim \operatorname{Uniform}(0.02, 2.90)$.
   * $\alpha_f \mid \beta \sim \operatorname{Uniform}\!\left(\alpha_{\text{lo}}(\beta),\, 2.0\right)$, where $\alpha_{\text{lo}}(\beta) = \max(0.75,\, \beta - 1 + 0.05)$ (**[A10]**).
   * $f \sim \operatorname{Beta}(a_f, b_f)$ (~~default $\operatorname{Beta}(1, 1)$, with sensitivity check against $\operatorname{Beta}(0.5, 1.5)$~~ **[A14]** default $\operatorname{Beta}(0.5, 1.5)$, prior mean $0.25$, weakly favoring signal-dominated records and reducing upward nugget pull on zero-nugget low-$\beta$ series, with sensitivity check against $\operatorname{Beta}(1, 1)$). Transforming to $\zeta = \operatorname{logit}(f) = \ln(f/(1-f))$ with exact Jacobian $df/d\zeta = f(1 - f)$ gives:
     $$\pi_\zeta(\zeta) \propto f(\zeta)^{a_f}\left(1 - f(\zeta)\right)^{b_f}$$
     Because $\pi_\zeta(\zeta)$ decays exponentially as $\zeta \to \pm\infty$ while the contrast likelihood approaches finite constants, the joint posterior is strictly proper with zero arbitrary box-edge mass artifacts. Report **prior-to-posterior variance contraction** $1 - \operatorname{Var}_{\text{post}}(\beta)/\operatorname{Var}_{\text{prior}}(\beta)$ so users immediately see when noisy, nugget-dominated data leaves $\beta$ prior-driven.

3. **Coincident-Timestamp Replicate Policy:** When duplicate timestamps ($\Delta_{ij} = 0$, $i \neq j$) exist, enforce $f \ge 10^{-5}$ ($\zeta \ge -11.51$) and report within-timestamp empirical replicate variance alongside $\hat{\sigma}_0^2$.

4. **Adaptive 3D Integration (Mode A — Operational `rotated_is` + Reference `simpson_gl`):**
   * **Coarse global scan & MAP refinement:** Evaluate the log-posterior on a coarse global grid over $(\beta, \zeta)$ (integrating or profiling $\alpha_f \mid \beta$) to detect boundaries or secondary modes along the $(\beta, f)$ ridge, then refine all modes jointly in 3D $(\beta, \eta, \zeta)$ via bounded L-BFGS-B.
   * **[A13] Operational Integrator (`integrator="rotated_is"`, Default):** Fit a 3D finite-difference Hessian (rotated to align with the tilted $(\beta, \zeta)$ ridge) at each detected mode (for Case B, a defensive mixture covering the $M_0$ mode plus the top 3–5 time-separated $M_{t_0}$ modes, plus a flat/prior defensive component), and integrate via **Sobol quasi-Monte-Carlo self-normalized Student-$t$ ($\nu = 4$) importance sampling** in 3D $(\beta, \eta, \zeta)$ with exact logit/expit Jacobians ($256\text{--}512$ Cholesky factorizations instead of $\sim 26{,}000$, ~50–100× faster). Audit every fit using **Pareto-smoothed importance sampling** $\hat{k}$ (Vehtari et al. 2024), effective sample size $\text{ESS}$, and split-half Monte Carlo SE. Require $\hat{k} \le 0.5$, $\text{ESS} \ge 200$, and MC SE $\le 1\%$ posterior SD on $\theta$ median/95% CrI and $\le 10^{-3}$ on probabilities; automatically double the Sobol budget or fall back to `simpson_gl` if any diagnostic fails.
   * **Gold-Standard Reference Integrator (`integrator="simpson_gl"`):** Partition $[0.02, 2.90]$ (with forced corner break at $\beta = 1.70$) and $[-11.5, 11.5]$ into **strictly non-overlapping panels**—a dense interior panel spanning $\pm 5\,\text{SD}$ around the mode (or the union of modes if bimodal, using one-sided panels when a mode sits on a domain boundary) plus coarse outer panels covering the remainder—using odd-node composite Simpson's rule and inner 7- vs. 13-node Gauss–Legendre integration over $\alpha_f \in [\alpha_{\text{lo}}(\beta), 2.0]$. Used in Stage 0 to verify `rotated_is` agreement within the scale-free tolerances ($\le 1\%$ posterior SD on $\theta$ median and 95% CrI bounds, $\le 10^{-3}$ absolute on $P_{\text{tail}}$ and $P(M_1 \mid \mathbf{z}_0)$) and as an automatic fallback. Report both explicitly as **numerical integration**, never an exact integral.

---

### 2.3 Signal-Specific Inference & Strict Mode A / Mode B Separation

Model $\mathbf{y} = \mathbf{X}_0 \boldsymbol{\gamma} + \theta \mathbf{s} + \boldsymbol{\varepsilon}$, where $\mathbf{X}_0 \in \mathbb{R}^{N \times p_0}$ holds nuisance terms (intercept and stationary or modulated seasonal harmonics; **[A16]** `seasonality="modulated"` is explicitly defined as linearly drifting harmonic amplitudes/phases $[t_c \cos(2\pi k t/P),\, t_c \sin(2\pi k t/P)]$ with $t_c = (t - \bar{t})/T$, keeping contrast-space algebra exact, while stochastic seasonal covariance modulation is deferred to Stage 3) and $\mathbf{V}_*(\boldsymbol{\psi}) = -\mathbf{\Gamma}(\beta, \alpha_f, \tau_0) + \rho(\beta, \alpha_f, f)\mathbf{I}_N$ with $\boldsymbol{\psi} = (\beta, \alpha_f, \zeta)$. Let $\mathbf{Q}_0 \in \mathbb{R}^{N \times m_0}$ ($m_0 = N - \operatorname{rank}(\mathbf{X}_0)$) be an orthonormal basis for $\ker(\mathbf{X}_0^T)$, defining the **shared nuisance-free contrast vector** $\mathbf{z}_0 = \mathbf{Q}_0^T \mathbf{y}$, $\tilde{\mathbf{s}}_0 = \mathbf{Q}_0^T \mathbf{s}$, and $\tilde{\mathbf{V}}_0(\boldsymbol{\psi}) = \mathbf{Q}_0^T \mathbf{V}_*(\boldsymbol{\psi})\mathbf{Q}_0$.

**[A6] Flow Adjustment (Optional Known Covariate).** $\mathbf{X}_0$ may include known regressors evaluated at the sample times, principally standardized log-discharge $\ell q_i = (\log Q(t_i) - \overline{\log Q})/\operatorname{sd}(\log Q)$, optionally with seasonal interactions $\ell q_i \cos(2\pi k t_i/P)$, $\ell q_i \sin(2\pi k t_i/P)$ so the concentration–discharge slope can vary by season. **[A16]** To capture curved $C$–$Q$ behaviour and catchment wetness memory inside Stage 1 without state-space overhead, `flow_covariates()` also supports optional nonlinear terms (quadratic $(\ell q_i)^2$ or natural spline, 2–3 df) and **causal antecedent flow filters** (exponentially weighted moving averages of continuous $\log Q(t)$ at timescales $\tau \in \{7\text{ d}, 30\text{ d}, 90\text{ d}, 365\text{ d}\}$ plus rising/falling limb $d\log Q / dt$). Discharge is taken from the continuous gauge record at each chemistry sample time. All Case A/Case B formulas are unchanged; the covariate columns are simply projected out by $\mathbf{Q}_0$. Rationale and consequences:
* Flow-adjusted water-quality residuals still exhibit fractal scaling (e.g. analyses of WRTDS concentration residuals), so flow adjustment **complements** rather than replaces the intrinsic covariance model.
* Flow adjustment removes much of the short-timescale dilution/flushing variance; unknown-date steps (rich in high-frequency content) are expected to gain more than ramps.
* **Estimand change:** with a flow covariate, $\theta$ is a **flow-adjusted** trend or step. If discharge itself trends (e.g. climate), that part of the concentration change is attributed to flow. Every flow-adjusted result must state this, and both adjusted and unadjusted estimates are reported.
* **Identifiability guard:** the software warns when less than 5% of a fixed signal's centred variation survives projection onto the nuisance null space (e.g. a trending flow covariate nearly collinear with a ramp).
* A time-varying concentration–discharge slope (WRTDS-style) is out of scope for Stage 1; Stage 1 supports only fixed, nonlinear, antecedent-filtered, and seasonally varying slopes.

#### Case A: Fixed Forcing Signal $\mathbf{s}$ (Linear Ramp, Known-Date Step, Broken Stick)
Let $\mathbf{X}_1 = [\mathbf{X}_0, \mathbf{s}]$, $\mathbf{Q}_1 \in \mathbb{R}^{N \times m_1}$ ($m_1 = m_0 - 1$, $\mathbf{Q}_1^T \mathbf{X}_1 = \mathbf{0}$), $\mathbf{z}_1 = \mathbf{Q}_1^T \mathbf{y}$, and $\tilde{\mathbf{V}}_1(\boldsymbol{\psi}) = \mathbf{Q}_1^T \mathbf{V}_*(\boldsymbol{\psi})\mathbf{Q}_1$.

* **Case A (Flat-Prior Estimation Mode — No $\text{BF}_{10}$):** Under the intrinsic contrast likelihood on $\mathbf{z}_1$ (Kitanidis 1983) with reference prior $p(\boldsymbol{\gamma}, \theta, \sigma^2) \propto \sigma^{-2}$, the signal-consistent marginal likelihood is:
  $$p(\mathbf{z}_1 \mid \boldsymbol{\psi}, M_s) \propto \left|\tilde{\mathbf{V}}_1(\boldsymbol{\psi})\right|^{-1/2} \left(\operatorname{RSS}_1(\boldsymbol{\psi})\right)^{-m_1 / 2}$$
  where $\operatorname{RSS}_1 = \mathbf{z}_1^T \tilde{\mathbf{V}}_1^{-1} \mathbf{z}_1 \equiv (\mathbf{z}_0 - \hat{\theta}\tilde{\mathbf{s}}_0)^T \tilde{\mathbf{V}}_0^{-1} (\mathbf{z}_0 - \hat{\theta}\tilde{\mathbf{s}}_0)$, and:
  $$\theta \mid \mathbf{y}, \boldsymbol{\psi}, M_s \sim t_{m_1}\!\left(\hat{\theta}(\boldsymbol{\psi}), \; \operatorname{SE}(\hat{\theta} \mid \boldsymbol{\psi})\right)$$
  with $\hat{\theta} = (\tilde{\mathbf{s}}_0^T \tilde{\mathbf{V}}_0^{-1} \mathbf{z}_0) / (\tilde{\mathbf{s}}_0^T \tilde{\mathbf{V}}_0^{-1} \tilde{\mathbf{s}}_0)$ and $\operatorname{SE}^2 = \operatorname{RSS}_1 / (m_1 \tilde{\mathbf{s}}_0^T \tilde{\mathbf{V}}_0^{-1} \tilde{\mathbf{s}}_0)$. Integrating over the Mode A quadrature/importance weights $w(\boldsymbol{\psi}) \propto a(\boldsymbol{\psi})\,p(\mathbf{z}_1 \mid \boldsymbol{\psi}, M_s)\,\pi(\boldsymbol{\psi})$ yields the marginal posterior $p(\theta \mid \mathbf{y}, M_s)$. Because $\theta$ has an improper flat prior, $\text{BF}_{10}$ is undefined and never reported here.
* **Case A-$g$ (Fixed-Signal Hypothesis Testing):** Whenever $\text{BF}_{10}$ is requested for a fixed signal, use the exact common-$\mathbf{Q}_0$ proper physically anchored prior below with fixed $\mathbf{s}$, **[A9]** standardized by the signal's total excursion $\Delta_s = \max(\mathbf{s}) - \min(\mathbf{s})$ ($\Delta_s = 1$ for a unit step, $\Delta_s = T_{\text{yr}}$ for a ramp in years) so the prior acts on total change $\theta \Delta_s$ across the record and is strictly unit-invariant.
* **[A4/A11] Case A Mode B (Frequentist, Fixed Signal):** Test $\theta = 0$ with the common-$\mathbf{z}_0$ profile likelihood ratio $T_{\text{LR}} = 2[\sup_{\boldsymbol{\psi}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_s) - \sup_{\boldsymbol{\psi}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_0)]$ (same $\ell_{\mathbf{z}_0}$ definitions as Case B Mode B, with fixed $\mathbf{s}$), calibrated by **parametric bootstrap** from $\tilde{\mathbf{V}}_0(\hat{\boldsymbol{\psi}}_0)$ with $\boldsymbol{\psi}$ **refitted on every draw** ($N_{\text{boot}} \ge 1{,}000$ for real data; warp-speed inside Monte Carlo sweeps). A plug-in Wald test with estimated $\boldsymbol{\psi}$ is not used (Kackar–Harville size inflation at $N \approx 150$). ~~The 95% CI is obtained by parametric bootstrap under $\hat{M}_s$ (refitting $\boldsymbol{\psi}$ on every draw); the interval method (percentile, basic, or studentized) is reported with the result.~~ **[A11]** For the 95% CI, never use raw percentiles simulated from profile-ML $\hat{\boldsymbol{\psi}}_1$ (which has finite-sample downward bias in $\hat{\beta}_1$ when a ramp is profiled out). Instead, estimate $(\hat{\boldsymbol{\psi}}_{\text{REML}, 1}, \hat{\sigma}_{\text{REML}, 1})$ via **REML on $\mathbf{z}_1$** (divisor $m_1$, strictly invariant to $\theta_{\text{true}}$), obtain the null bootstrap critical value $c_{1-\alpha}^*$ of $T_{\text{LR}}$ under $\tilde{\mathbf{V}}_0(\hat{\boldsymbol{\psi}}_{\text{REML}, 1})$, and construct the **bootstrap-calibrated profile-LR CI** by 1D root-finding:
  $$\text{CI}_{1-\alpha} = \left\{\theta_0 \in \mathbb{R} : T_{\text{LR}}(\theta_0) \le c_{1-\alpha}^*\right\}, \qquad T_{\text{LR}}(\theta_0) = 2\!\left[\sup_{\boldsymbol{\psi}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_s) - \sup_{\boldsymbol{\psi}} \ell_{\mathbf{z}_0 - \theta_0 \tilde{\mathbf{s}}_0}(\boldsymbol{\psi} \mid M_0)\right]$$
  (Because $T_{\text{LR}}(\theta_{\text{true}})$ is strictly invariant to $\theta_{\text{true}}$ and $\sigma^2$, this accounts for nuisance re-estimation of $(\beta, \alpha_f, f)$ at the CI endpoints with higher-order accuracy and halves the bootstrap loop cost; studentized bootstrap under $\hat{\boldsymbol{\psi}}_{\text{REML}, 1}$ may be used as an optional cross-check.)

#### Case B: Unknown-Date Step Intervention $\mathbf{s}_{t_0}$
* **Time-Span Trimming (Burst-Safe):** Define the candidate date set $\mathcal{T}_{\text{trim}}$ by **elapsed time** rather than observation count:
  $$\mathcal{T}_{\text{trim}} = \left\{t_0 \in [t_{\min} + \delta_{\text{trim}} T,\, t_{\max} - \delta_{\text{trim}} T] : n_{\text{left}}(t_0) \ge n_{\min},\; n_{\text{right}}(t_0) \ge n_{\min}\right\}$$
  with default $\delta_{\text{trim}} = 0.12$ ($T = t_{\max} - t_{\min}$) and $n_{\min} = \max(10, p_0 + 2)$ (optional information-balance threshold). Always report $|\mathcal{T}_{\text{trim}}|$ and its covered time span.

* **Mode A (Bayesian — Common-$\mathbf{Q}_0$ ~~Proper $g$-Prior~~ **[A9]** Physically Anchored Scale-Invariant Prior):** For each $t_0 \in \mathcal{T}_{\text{trim}}$, let $D_{t_0} = \tilde{\mathbf{s}}_{t_0}^T \tilde{\mathbf{V}}_0^{-1} \tilde{\mathbf{s}}_{t_0}$, $\operatorname{RSS}_0 = \mathbf{z}_0^T \tilde{\mathbf{V}}_0^{-1} \mathbf{z}_0$. ~~and place the unit-information $g$-prior $\theta \mid \sigma^2, \boldsymbol{\psi}, t_0 \sim \mathcal{N}(0, g\,\sigma^2 / D_{t_0})$ (default $g = m_0$; hyper-$g$ sensitivity check).~~ **[A9]** Fixed $g = m_0$ fails under persistent noise ($\beta \ge 1$, where $D_{t_0} = O(1)$ while $m_0 \propto N$) and burst masks (adding a distant 7-hourly burst inflates $m_0$ by $\sim 10\times$, artificially inflating the step prior variance at all monthly dates and creating a burst-induced Lindley penalty, while imposing $50\times\text{--}500\times$ tighter physical priors inside the burst than outside it). Instead, anchor the step-size prior to the **physical 30-day semivariogram scale** $s_{\text{ref}}^2(\boldsymbol{\psi}) = \gamma(\Delta_{\text{ref}}; \beta, \alpha_f, \tau_0) + \rho(\beta, \alpha_f, f) = \gamma(\Delta_{\text{ref}})/(1 - f)$ (independent of $N$, $t_0$, and burst density):
  $$\theta \mid \sigma^2, \boldsymbol{\psi}, t_0 \sim \mathcal{N}\!\left(0,\; c_\theta^2\,\sigma^2 s_{\text{ref}}^2(\boldsymbol{\psi})\right) \quad \Longleftrightarrow \quad g_{\text{eff}}(t_0, \boldsymbol{\psi}) = c_\theta^2\, s_{\text{ref}}^2(\boldsymbol{\psi})\, D_{t_0}(\boldsymbol{\psi})$$
  with default $c_\theta = 2.0$ (sensitivity sweep $c_\theta \in \{1.0, 2.0, 4.0\}$, plus optional zero-Cholesky Cauchy/JZS scale mixture $c_\theta^2 = c_0^2 \tau^2$, $\tau^2 \sim \operatorname{InvGamma}(\frac{1}{2}, \frac{1}{2})$ eliminating the Liang et al. 2008 information paradox via 1D scalar quadrature over $\tau^2$). Note that $g_{\text{eff}}$ is strictly finite as $f \to 0$ or $f \to 1$, strictly invariant to arbitrary positive variogram rescaling and distant bursts, and **recovers classical unit-information $g = N$ exactly** for a balanced step in the i.i.d. white-noise limit ($f \to 1$, $c_\theta = 2.0$). Integrating $(\theta, \sigma^2)$ analytically on the shared vector $\mathbf{z}_0$ gives:
  $$p(\mathbf{z}_0 \mid t_0, \boldsymbol{\psi}, M_1) = p(\mathbf{z}_0 \mid \boldsymbol{\psi}, M_0) \cdot \left(1 + g_{\text{eff}}(t_0, \boldsymbol{\psi})\right)^{-1/2} \left(1 - \frac{g_{\text{eff}}(t_0, \boldsymbol{\psi})}{1 + g_{\text{eff}}(t_0, \boldsymbol{\psi})}\,R^2_{t_0}(\boldsymbol{\psi})\right)^{-m_0 / 2}$$
  where $p(\mathbf{z}_0 \mid \boldsymbol{\psi}, M_0) \propto |\tilde{\mathbf{V}}_0|^{-1/2} \operatorname{RSS}_0^{-m_0 / 2}$ and $R^2_{t_0}(\boldsymbol{\psi}) = (\tilde{\mathbf{s}}_{t_0}^T \tilde{\mathbf{V}}_0^{-1} \mathbf{z}_0)^2 / (D_{t_0} \operatorname{RSS}_0)$. Conditional on $(t_0, \boldsymbol{\psi}, M_1)$:
  $$\theta \mid \mathbf{z}_0, t_0, \boldsymbol{\psi}, M_1 \sim t_{m_0}\!\left(\frac{g_{\text{eff}}}{1+g_{\text{eff}}}\hat{\theta}_{\text{GLS}}(t_0), \; \sqrt{\frac{g_{\text{eff}}}{1+g_{\text{eff}}}\cdot\frac{\operatorname{RSS}_0\left(1 - \frac{g_{\text{eff}}}{1+g_{\text{eff}}}R^2_{t_0}\right)}{m_0\,D_{t_0}}}\right)$$
  **Case B Integration Grid / Proposal:** Because a real step shifts the $(\beta, f)$ mode upward under $M_0$, construct the mixture proposal (A13 `rotated_is`) or composite dense panel (`simpson_gl`) as the union covering the $M_0$ mode and **[A12]** the top 3–5 **time-separated** candidate $M_{t_0}$ modes (minimum separation $0.03\,T$, never only the single `argmax` at fixed $\hat{\boldsymbol{\psi}}_0$).
  **[A1] Time-Uniform Date Prior:** The candidate-date prior is uniform in **elapsed time**, not over candidates (a count-uniform prior places $\approx 92\%$ of prior mass on the $\approx 11\%$ of the window covered by a 7-hourly burst). Because the step regressor $\mathbf{1}\{t \ge t_{0,k}\}$ is identical for every true change date in $(t_{\text{prev}}(k), t_{0,k}]$, where $t_{\text{prev}}(k)$ is the last observation strictly before $t_{0,k}$, set $\pi(t_{0,k}) \propto t_{0,k} - \max(t_{\text{prev}}(k),\, t_{\min} + \delta_{\text{trim}} T)$, normalized over $\mathcal{T}_{\text{trim}}$. Applies to Mode A only (Mode B is calibrated by bootstrap).
  **Strict Reporting Separation:** Report $\text{BF}_{10}$, $P(M_1 \mid \mathbf{z}_0)$, the date distribution $p(t_0 \mid \mathbf{z}_0, M_1)$, and the **conditional-on-$M_1$** amplitude posterior $p(\theta \mid \mathbf{z}_0, M_1)$ (median, 95% CrI, $P_{\text{tail} \mid M_1}$) without mixing $M_0$'s point mass at zero into $P_{\text{tail}}$.

* **Mode B (Frequentist — Common-$\mathbf{z}_0$ Profiled `sup-LR` & Parametric Bootstrap):**
  Never compare REML likelihoods across different $M_{t_0}$ contrast spaces $\mathbf{Q}_1(t_0)$ (which adds a date-dependent design log-determinant tilt). Evaluate the profile likelihood strictly on the **common** $m_0$-dimensional contrast vector $\mathbf{z}_0 \sim \mathcal{N}(\theta \tilde{\mathbf{s}}_{t_0}, \sigma^2 \tilde{\mathbf{V}}_0(\boldsymbol{\psi}))$, profiling $\theta$ analytically by GLS and $\sigma^2$ by $\hat{\sigma}^2 = \operatorname{RSS}_1(t_0; \boldsymbol{\psi})/m_0$:
  $$\ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_{t_0}) = -\frac{1}{2}\ln\left|\tilde{\mathbf{V}}_0(\boldsymbol{\psi})\right| - \frac{m_0}{2}\ln\!\left(\frac{\operatorname{RSS}_1(t_0; \boldsymbol{\psi})}{m_0}\right)$$
  $$\ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_0) = -\frac{1}{2}\ln\left|\tilde{\mathbf{V}}_0(\boldsymbol{\psi})\right| - \frac{m_0}{2}\ln\!\left(\frac{\operatorname{RSS}_0(\boldsymbol{\psi})}{m_0}\right)$$
  $$T_{\text{sup-LR}} = 2 \max_{t_0 \in \mathcal{T}_{\text{trim}}} \left[\sup_{\boldsymbol{\psi} \in \mathcal{D}_{\text{CND}}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_{t_0}) - \sup_{\boldsymbol{\psi} \in \mathcal{D}_{\text{CND}}} \ell_{\mathbf{z}_0}(\boldsymbol{\psi} \mid M_0)\right]$$
  **[A12] Burst-Safe Peak Selection:** When accelerating the outer scan by screening all candidates at fixed $\hat{\boldsymbol{\psi}}_0$ and re-optimizing the top $k$, select the top $k$ via **non-maximum suppression** (time-separated local maxima separated by $\ge 0.03\,T$, plus immediate neighbors of the re-optimized winner) so adjacent 7-hourly burst timestamps cannot consume all $k$ slots.
  Calibrate $p$-values via mask-exact parametric bootstrap from $\tilde{\mathbf{V}}_0(\hat{\boldsymbol{\psi}}_0)$, repeating the full parameter fit and trimmed date scan on every draw ($N_{\text{boot}} \ge 1{,}000$ for real-data runs; see §3.3 A14 for the mandatory Case B warp-speed verification pilot before large MC sweeps).
  **Post-Selection Interval Policy:** ~~For an unknown-date step, either construct unconditional post-selection intervals by bootstrapping the full select-then-estimate pipeline, or explicitly label the profile interval as `ci_95_cond_t0_hat` (conditional on the selected date $\hat{t}_0$).~~ **[A12]** Never construct a post-selection CI from raw bootstrap percentiles of re-selected $\hat{\theta}^*(\hat{t}_0^*)$ simulated at $(\hat{t}_0, \hat{\theta}_{\text{cond}})$ (double winner's curse + Leeb–Pötscher 2005 discontinuity near $\theta = 0$). Instead, report:
  1. `ci_95_cond_t0_hat`: Case A REML-calibrated profile-LR CI **conditional on the selected date $\hat{t}_0$** (explicitly labeled conditional); and
  2. `ci_95_simultaneous_t0_hat`: **simultaneous post-selection CI** at $\hat{t}_0$ obtained by inverting $T_{\text{LR}}(\theta_0; \hat{t}_0) \le c_{1-\alpha}^{\text{sup-LR}}$ using the null bootstrap $(1-\alpha)$-quantile of $T_{\text{sup-LR}}$ (zero extra bootstrap draws; guarantees exact null coherence $0 \in \text{CI} \iff p_{\text{boot}} \gt \alpha$ and conservative post-selection coverage whenever the change date is localized).

#### Strict Terminology Rules
* **Mode A (Bayesian):** Posterior median, 95% credible interval (CrI), posterior tail probability $P_{\text{tail}}$ (or $P_{\text{tail} \mid M_1}$), Bayes factor $\text{BF}_{10}$ (Case B / Case A-$g$ only), $P(M_1 \mid \mathbf{z}_0)$. Never call $P_{\text{tail}}$ a $p$-value.
* **Mode B (Frequentist):** ML/REML/GLS estimate, 95% confidence interval (CI; labeled conditional or simultaneous post-selection), bootstrap-calibrated $p$-value. Never call a CI a credible interval or treat normalized profile likelihood as a posterior.

---

### 2.4 Stage 0 Numerical Verification Gate (`test_stage0_proofs.py`)
Before coding Stage 1 benchmarks, run `test_stage0_proofs.py` verifying:
1. **Strict CND & Conditioning:** Minimum eigenvalues and condition numbers $\kappa(\tilde{\mathbf{V}})$ across $\mathcal{D}_{\text{CND}}$ (**[A10]** $\alpha_{\min} = 0.75$, corner $\beta = 1.70$) on irregular and 7-hourly burst masks, confirming decoupled $\alpha_f$ achieves condition numbers $\le 10^{10}$ on realistic hydrological $(\beta, \alpha_f)$ pairs (with documented jitter fallback above $10^{10}$).
2. **Condition-Scaled Algebraic Identities & Exact Fast Linear Algebra:** Agreement between $\mathbf{Q}_1$ $\operatorname{RSS}_1$ and $\mathbf{Q}_0$ GLS residuals within relative tolerance $10^2 \cdot \kappa(\tilde{\mathbf{V}}) \cdot \epsilon_{\text{mach}}$; **[A13]** bit-level / $10^2 \kappa \epsilon_{\text{mach}}$ agreement between compact Householder WY projection and explicit dense $\mathbf{Q}^T \mathbf{\Gamma} \mathbf{Q}$; smooth continuity across $\beta = 1$; verification that common-$\mathbf{z}_0$ `LR` has null mean $\approx 1$ across all trimmed dates (unlike REML-difference tilt).
3. **Prior Integrability, Burst Invariance, Integrator Agreement & Mode B CI Coherence:** Stability of Mode A posterior as $|\zeta_{\max}|$ increases from $10$ to $16$; nested panel-halving convergence ($\le 1\%$ posterior SD on $\theta$/CrI, $\le 10^{-3}$ on probabilities) of the reference Simpson+GL integrator at both $N = 120$ and $N = 1{,}500$; **[A13]** agreement of the operational Hessian-aligned Student-$t$/Sobol importance integrator (`rotated_is`, PSIS-$\hat{k} \le 0.5$, $\text{ESS} \ge 200$) with the reference Simpson+GL integrator within the same tolerances on monthly, burst, and multimodal cases; **[A9]** invariance of Case B Mode A $\text{BF}_{10}$ at a monthly step when a distant 7-hourly burst is added; **[A11–A12]** exact $0 \in \text{CI} \iff p_{\text{boot}} \gt \alpha$ coherence for Case A LR-inverted CI and Case B `ci_95_simultaneous_t0_hat`, plus time-separated `top_k` peak recovery on a 7-hourly burst mask; and verification of time-span trimming on 7-hourly and daily burst masks.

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
│   ├── likelihood.py               # Householder Q_1 REML, common-Q_0 physical-prior & sup-LR
│   ├── quadrature.py               # Rotated-IS (default) + composite Simpson/GL (reference)
│   ├── matched_filter.py           # Case A, Case A-g, Case B (Mode A & Mode B bootstrap)
│   └── signals.py                  # LinearRamp, StepChange, BrokenStick, UnknownStep
├── tests/
│   ├── test_stage0_proofs.py       # Stage 0 numerical proof, conditioning & LR-tilt checks
│   └── test_stage1_core.py         # Replicates, burst trimming, tau_0 & Mode A/B contracts
└── benchmarks/
    ├── generators.py               # Neutral DGPs (10x-embedded FFT, fGn/fBm, OU/Matern beta=1)
    ├── competitors.py              # Oracle, REML Regime Selection, CARFIMA, Chang, Hartl, LB11, MK
    └── run_stage1_mc.py            # Pilot + MC harness (N_MC = 3,000)
```

```python
import fgta

# Mode A: Bayesian Adaptive Integration (Decoupled Roughness, Physical Step Prior)
res_a = fgta.analyze_univariate(
    t=dates,
    y=log_no3,
    signal=fgta.signals.UnknownStep(time_trim_frac=0.12),  # Time-span trimming
    seasonality="modulated",                               # "none", "stationary", "modulated"
    tau0_days=1.0,
    delta_ref_days=30.0,                                   # Fixed physical reference lag
    roughness="decoupled",                                 # Free alpha_f in D_CND (alpha_min=0.75)
    inference="bayesian_quadrature",
    integrator="rotated_is",                               # Default fast IS; "simpson_gl" reference
)
# Outputs (Case B): bf10, p_m1, posterior_date_probs, theta_median_m1, cri_95_m1,
#                   p_tail_m1, beta_median, beta_contraction, alpha_f_median,
#                   f_nugget_median, n_candidates, trim_span, psis_khat, ess, quad_rel_err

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
# Outputs: estimate, ci_95_cond_t0_hat, ci_95_simultaneous_t0_hat, p_value_boot,
#          t_stat_sup_lr, beta_mle, alpha_f_mle, f_nugget_mle
```

### 3.2 Layer 1 Geometry-Normalized Contrast Diagnostic
1. For log-spaced window widths $\tau$, form local nuisance basis $\mathbf{B}_k = [1, u, u^2]$ for $\tau \lt 1.0\text{ yr}$ and $[1, u, u^2, \cos(2\pi t), \sin(2\pi t)]$ only for $\tau \ge 1.0\text{ yr}$ (avoiding short-window harmonic collinearity), with null space $\mathbf{N}_k$.
2. Project a centered Mexican-hat template $\boldsymbol{\psi}_k$ onto $\mathbf{N}_k$: $\mathbf{w}_k = \mathbf{N}_k \mathbf{N}_k^T \boldsymbol{\psi}_k / \|\mathbf{N}_k^T \boldsymbol{\psi}_k\|_2$.
3. **Geometry Audit & Normalization:** Because $\|\mathbf{w}_k\|_2 = 1$ holds white-noise variance constant at $\sigma^2$ while correlated variance scales with local sampling density $\nu$ (yielding expected log-slope $\beta/2$ for correlated fluctuations and $0$ for white noise), compute the theoretical correlated contrast variance $v_{\text{corr}, k} = \mathbf{w}_k^T (-\mathbf{\Gamma}_{\beta_{\text{pilot}}}) \mathbf{w}_k$ relative to a uniform reference layout. Flag windows where $v_{\text{corr}, k}$ departs from uniform by $\gt 25\%$, and normalize contrasts by $\sqrt{v_{\text{corr}, k} / v_{\text{unif}}(\tau)}$ before computing centered MAD $\hat{S}(\tau) = 1.4826 \cdot \operatorname{median}_k(|c_k - \operatorname{median}(c)|)$. (Optionally offer $\Delta t$-quadrature-weighted templates where correlated variance is density-independent and white noise scales as $1/(\nu\tau)$, stating both theoretical slopes explicitly.)

### 3.3 Stage 1 Uncircular Benchmark Protocol
* **Calibration DGPs (Gated):**
  1. **Extended-Domain Spectral Synthesis:** Continuous $1/f^\beta$ synthesis on an extended span $\ge 10 \times T$ sliced to an interior window of length $T$ (eliminating circular FFT periodicity and low-frequency loss for $\beta \ge 1$), evaluated on target irregular masks. **[A3]** For $\beta \le 1$ a continuous $\omega^{-\beta}$ spectrum has infinite variance, so the synthesis sub-grid spacing (the high-frequency cutoff) is an explicit DGP parameter, recorded alongside $\beta$ in every benchmark cell. **[A15]** Fix the synthesis sub-grid cutoff in **physical time** (default $\delta_{\text{cut}} = 0.25\text{ d}$, shared across all 4 masks so all masks observe the same underlying continuous-time river), and verify/report the induced lag-30d autocorrelation at $\beta = 0.2$ so low-$\beta$ cells do not degenerate into unidentifiable white noise.
  2. **Exact fGn / fBm + Dense Multi-Decade OU/Matérn at $\beta = 1.0$:** Continuous-time fBm increments over a fixed short lag $\delta$ for $\beta \lt 1$ (**[A3]** $\delta$ acts as the high-frequency cutoff and is recorded alongside $\beta$ in every cell; **[A15]** fixed in physical time across all masks, default $\delta = 0.25\text{ d}$), exact fBm for $\beta \gt 1$, and a dense log-uniform multi-decade OU/Matérn superposition (~~rates spanning $\ge 3$ decades beyond both ends of the record~~ **[A15]** low-frequency rate $\lambda_{\min} \le 10^{-3}/T$ and physical high-frequency cutoff $\lambda_{\max} = 4\text{ d}^{-1}$ shared across all masks, rather than scaling $\lambda_{\max}$ with $1/\Delta_{\min}$) specifically providing a second neutral generator at $\beta = 1.0$ where standard fGn/fBm are degenerate.
  3. **Decoupled FGTA Variogram:** Correctly specified sanity cell (including mismatched-roughness burst tests, e.g., true $\beta = 1.9, \alpha_f = 1.0$).
* **Robustness & Boundary DGPs (Reported, Not Hard-Gated):**
  4. **Broken Power Law:** Finite low-frequency correlation rollover (outside the pure power-law family).
  5. **Boundary White Noise ($\beta = 0.0$):** Explicitly outside the open model domain $(0, 3)$.
* **Sampling Masks & Parameters:**
  * Core Calibration Grid = **96 cells**: 8 truth $\beta \in \{0.2, 0.5, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4\}$ $\times$ 4 masks (regular monthly $N = 150$, jittered monthly with multi-month gaps, quarterly $\to$ monthly cadence switch, monthly + 1-year 7-hourly/daily burst around intervention) $\times$ 3 calibration DGPs at $\tau_0 = 1\text{ d}$.
  * Dedicated **$\tau_0$ Sensitivity Grid** (24 cells across $\tau_0 \in \{1\text{ d},\, 0.25\times\text{median lag},\, 0.5\times\text{min lag}\}$), **Replicate-Noise Recovery Check**, and **Roughness Ablation** (decoupled $\alpha_f$ vs. fixed $\alpha_f = 1$ vs. coupled $\alpha_f(\beta)$).
* **Competitor Suite (Split Strictly by Valid Domain):**
  * **Full $\beta \in (0, 2.4]$ Irregular-Grid Comparison:** (1) **Oracle GLS** (known covariance), (2) ~~**Normalized $\tau_0$-Regularized REML Switching Baseline** (regularized generalized-Cauchy $\beta \lt 1$, regularized de Wijs $\beta = 1$, regularized power variogram $\beta \gt 1$, sharing FGTA's $\tau_0$ crossover so $\beta \approx 1$ comparison is completely fair),~~ **[A2] REML Regime-Selection Baseline:** the FGTA family with REML selection of the regime ($\beta \lt 1$ / $\beta = 1$ / $\beta \gt 1$) and inference **conditional on the selected regime**. Expected to give nearly identical point performance; it tests marginalization across $\beta = 1$ versus regime selection and is not the primary evidence of novelty, (3) **FGTA Stage 1 (Mode A & Mode B)**.
  * ~~**$\beta \in (0, 2.0)$ Extended Comparison:** (4) **Lennartz & Bunde (2011)** DFA2-calibrated surrogate test (valid across $\alpha \in (0.5, 1.5)$, i.e., $\beta \in (0, 2)$).~~
  * **Regular-Grid Sub-Benchmark:** **[A15]** (4) **Lennartz & Bunde (2011)** DFA2-calibrated surrogate test ($\beta \in (0, 2.0)$; moved here because DFA2 is ill-defined on 7-hourly bursts without binning/resampling), (5) **Chang, Perron & Xu (2022)** robust fractional trend test ($\beta \in (0, 2.4] \setminus \{1\}$), and (6) **Hartl (2026)** fractional unobserved-components model ($\beta \in (0, 2.4] \setminus \{1\}$).
  * **$\beta \lt 1$ Stationary Sub-Benchmark:** (7) **CARFIMA / stationary fGn-GLS** (Tsai & Chan 2005), (8) **Self-Normalized Wilcoxon** (Betken 2016; **[A15]** evaluated on regular non-seasonal/deseasonalized series), (9) **Hamed–Rao (1998) / Hamed (2008) MK4**, and (10) **Seasonal Mann–Kendall**.
* **[A6/A16] Flow-Adjustment Cells (Reported, Not Hard-Gated):** (i) DGPs with $\log C = b\,\ell q + \theta s + \varepsilon$ ($b \in \{0, 0.5, 1.5\}$, plus a nonlinear + antecedent-flow cell) on the monthly and burst masks, fitted with and without the flow covariates, reporting step/ramp RMSE, SE inflation versus the no-flow oracle, Type I error, and the change in $\hat\beta$; (ii) a trending-flow cell (flow ramp correlated with the trend signal) documenting estimand change and the identifiability warning. Real-data demonstration: flow-adjusted (linear vs. nonlinear + antecedent) versus unadjusted trends on Plynlimon and a New Zealand monitoring site.
* **Monte Carlo Budget & Pilot Verification:** $N_{\text{MC}} = 3{,}000$ realizations per cell ($\text{SE} \approx 0.40\%$ at $\alpha = 0.05$). **[A14]** Before launching the full 96-cell sweep, run (i) a **100-rep Stage 1 pilot** across $\beta \in \{0.2, 1.0, 2.4\}$ on monthly and burst masks verifying Mode A coverage, $\alpha_f$ identifiability, and wall-clock budget under A13; and (ii) a **Case B warp-speed vs. full-bootstrap ($N_{\text{boot}} = 1{,}000$) pilot** at $\beta \in \{0.5, 1.2, 2.0\}$ ($N_{\text{MC}} = 500$): because Case B `sup-LR` is not asymptotically pivotal with respect to $\beta$ and mask geometry (and $T_{\text{sup-LR}}$ correlates with $\hat{\beta}_0$ under $H_0$), use the **warp-speed bootstrap** (Giacomini, Politis & White 2013) for Case B only if the pilot agrees with full conditional bootstrap within $\le 0.5\text{ pp}$; otherwise use conditional bootstrap ($N_{\text{boot}} = 200\text{--}500$, feasible under A13) or $\hat{\beta}$-stratified warp-speed. For Case A (asymptotically pivotal $\chi^2_1$), use warp-speed inside MC sweeps and $N_{\text{boot}} \ge 1{,}000$ on targeted confirmation cells and real data.
* **[A17] Compute Resources & Google Colab GPU Execution (~400 GPU-Hours):** Heavy Monte Carlo sweeps, SBC, ablations, and full-bootstrap confirmation runs are executed on the project's **~400-hour Google Colab GPU budget** via self-contained, Drive-checkpointed `.ipynb` notebooks (`notebooks/`), keeping core `fgta_stage1` purely NumPy/SciPy (GPU backend as optional `[gpu]` extra using PyTorch/JAX):
  1. **Strict FP64 invariant:** All GPU covariance builds, projections, Cholesky factorizations, and triangular solves run **strictly in `float64`** (never `float32`, which loses accuracy when $\kappa(\tilde{\mathbf{V}}) \ge 10^6$). Prefer Colab A100/H100 (high native FP64 throughput); L4/T4 also run validly in batched `float64`. Verify CPU-vs-GPU agreement within $10^2 \kappa \epsilon_{\text{mach}}$ in Stage 0 before running any benchmark.
  2. **Shared-Mask Cholesky Amortization (Mode A MC):** Because all $N_{\text{MC}} = 3{,}000$ realizations (and all 3 calibration DGPs = 24 cells) on each of the 4 sampling masks share the exact same $\mathbf{t}$ and $\mathbf{Q}_0$, factorizing $\tilde{\mathbf{V}}_0(\boldsymbol{\psi})$ once per grid node and solving against the stacked $m_0 \times N_{\text{MC}}$ contrast matrix via batched BLAS-3 triangular solves + GEMM amortizes Cholesky cost by **~1,000×–10,000×** (audited against per-series `rotated_is` / `simpson_gl` in Stage 0).
  3. **Batched FP64 Mode B & Budget Allocation:** Batched GPU optimization with analytical/autodiff gradients accelerates Mode B fits and makes full conditional bootstrap ($N_{\text{boot}} = 1{,}000$) practical for Case B pilots and confirmation cells. Expected Stage 1 total is **~10–40 GPU-hours**, reserving >350 GPU-hours for Stage 3 (interval-censored Tobit MCEM / GHK) and Stage 2/4.

### 3.4 Harmonized Stage 1 Exit Gates (Explicit Calibration Set)
Applied to the **96-cell Core Calibration Grid** (with $\pm 3.8\,\text{SE}$ per-cell bounds providing family-wise pass probability $\approx 95\%$ even if extended up to 384 cells):
1. **Frequentist Size (Mode B, Null $\theta = 0$, Case A & Case B):** (**[A4/A11]** Case A via bootstrap-calibrated common-$\mathbf{z}_0$ profile LR and REML-calibrated LR-inverted 95% CI, also verifying Case A Mode B 95% CI coverage.)
   * ~~Pooled MAD from $5.0\% \le 0.40\text{ pp}$;~~ **[A5]** Pooled MAD from $5.0\% \le 0.60\text{ pp}$ **and** mean signed deviation $|\overline{\text{err}}| \le 0.35\text{ pp}$ (an exact test already has expected pooled MAD $0.32\text{ pp}$ at $N_{\text{MC}} = 3000$, and two of the three calibration DGPs lie outside the FGTA family); every calibration cell within $[3.5\%, 6.5\%]$.
2. **Bayesian Calibration & Frequentist Coverage (Mode A, Case A Ramps & Known-Date Steps~~, at Both $\theta = 0$ and $\theta \neq 0$~~):** **[A14]** (Under the Case A flat prior on $\theta$, coverage is strictly invariant to $\theta$ by location equivariance; testing $\theta = 0$ vs. $\theta \neq 0$ is reserved for proper-prior Case A-$g$ and Case B.)
   * **Gate 2a (Bayesian Calibration — Mandatory):** Simulation-Based Calibration (SBC, Talts et al. 2018) across the full prior $(\beta, \alpha_f, f)$ passes rank-uniformity tests on monthly and burst masks, proving zero implementation or integrator bias.
   * **Gate 2b (Frequentist Coverage of 95% CrI — Mandatory):** On the **72-cell interior calibration grid** ($\beta \in \{0.5, 0.8, 1.0, 1.2, 1.6, 2.0\} \times 4\text{ masks} \times 3\text{ DGPs}$): ~~Harmonized pooled MAD from $95.0\% \le 0.40\text{ pp}$;~~ **[A5/A14]** pooled MAD from $95.0\% \le 0.60\text{ pp}$ **and** mean signed deviation $|\overline{\text{err}}| \le 0.35\text{ pp}$; every interior cell within $[93.5\%, 96.5\%]$. On the **24 boundary cells** ($\beta \in \{0.2, 2.4\}$, where flat-prior domain truncation induces unavoidable boundary drift), report exact coverage transparently with a mandatory guard of $[91.5\%, 98.0\%]$.
3. **Unknown-Date Step Calibration (Mode A & Mode B, Case B):**
   * Since $\theta = 0$ has no true date, gate Case B on null $\text{BF}_{10}$ / $P(M_1 \mid \mathbf{z}_0)$ empirical false-alarm calibration, **[A9]** burst-vs.-monthly $\text{BF}_{10}$ invariance at identical monthly steps, alternative-model ($\theta \neq 0$) date localization accuracy, conditional-on-$M_1$ coverage when the true step is localized, and **[A12]** exact null coherence of Mode B `ci_95_simultaneous_t0_hat` with `p_value_boot`.
4. **Efficiency & Value Over Baselines:**
   * Quantify SE calibration ratio, 95% interval-width inflation, and misspecified RMSE relative to Oracle GLS.
   * Demonstrate competitive or superior stability/power relative to the REML Regime-Selection Baseline near $\beta = 1$, unbiased $\hat{\beta}$ on burst masks with mismatched roughness, and clear power gains on burst-sampled steps over irregular-grid rank/block-average baselines (~~rank/DFA2 baselines~~ **[A15]** with DFA2/Chang/Hartl compared strictly on the regular-grid sub-benchmark) without compromising size.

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
* **Pairs:** flow-adjusted concentration residuals (**[A16]** after controlling for Stage 1 nonlinear and multi-timescale antecedent $\log Q$ covariates) versus (a) the log-discharge history, (b) **paired control-catchment records** of the same solute (highest hydrological prior probability of multi-year coherence), and (c) candidate conservative tracers at the same site (Cl vs NO₃, SO₄, DOC), on the Plynlimon 7-hourly and weekly archives (analysed separately) and at least one New Zealand site.
* **Method:** cross-spectral (or wavelet) coherence $r^2(\omega)$ by band, from hours to multi-year, using methods valid for irregular sampling, with significance assessed by phase-randomized surrogates. Similar spectral slopes do **not** imply coherence; coherence must be measured directly.
* **Why bands matter:** under Model 1A the trend variance falls by $(1 - r^2)$ at the frequencies that carry the trend, and detection time scales as $\text{variance}^{1/(3-\beta)}$. For example $r = 0.7$ gives about −29% detection time at $\beta = 1$; $r = 0.3$ gives about −5%. Some solutes lose 1/f scaling below 1/year (Kervidy-Naizin SO₄, NO₃, DOC), so low-frequency coherence is solute-specific.
* **Reference-trend check:** test each candidate reference for its own trend (road salt, fertilizer KCl, deposition change) before any $\theta_R \equiv 0$ assumption.
* **Decision rule:** proceed to the Stage 2 Design Note only for pairs with $r \gtrsim 0.7$ at annual-and-longer bands **and** (for Model 1A) no detectable reference trend. Otherwise record the coherence map as a result (where cross-scale transfer fails is publishable) and keep Stage 1 with flow adjustment (A6/A16) as the operational method; **[A16]** prioritize paired control–impact catchments inside Stage 2 and allow Stage 3 (interval censoring & heavy-tail robustness, which depends only on Stage 1 and affects 20–60% of operational sites) to advance ahead of Stage 2.

### 4.5 [A8] Flow as a Jointly Modelled Fractal Reference (Models 1A-F / 1B-F)

If A7 shows coherence between the flow history and flow-adjusted residuals beyond what the contemporaneous **[A16]** and causal antecedent-filtered covariates (A6/A16) capture, extend the interferometer with discharge as the reference series $R$:
* **Advantages over chemical tracers:** (1) discharge is observed (near-)continuously, so the grids are asynchronous and the SUR zero-gain result (identical timestamps and regressors) does not apply; the model can use antecedent and lagged flow, not only same-time values; (2) a climate-driven flow trend $\theta_R$ is well estimated from the dense record (Model 1B-F), so the risky $\theta_R \equiv 0$ assumption is not needed for the flow's own trend; (3) nutrient-management interventions rarely act on discharge, so the assumption that **the intervention** does not force the reference is far more defensible than for chloride (irrigation and major land-use change excepted and to be checked).
* **Physics:** link $Q$ and $C$ through the bounded transit-time operator $\mathcal{H}_\psi$ of §4 item 1, consistent with transit-time explanations of 1/f stream chemistry.
* **Requirements:** state-space/Kalman implementation (daily to 15-min flow gives $N_Q \sim 10^4$–$10^5$; exact GLS is infeasible); a multi-component or broken-power-law covariance for log-discharge (flow spectra show scaling breaks at days-to-weeks); work on log scales, with explicit tests for hysteresis and seasonal concentration–discharge behaviour (the linear Gaussian cross-covariance is an approximation).
* **Gates:** the same quantitative gates as §4 item 2 (common-mode dilution |bias| < 0.1 SE), plus demonstrated variance reduction relative to Stage 1 with **[A16]** nonlinear + antecedent-filtered flow covariates (A6/A16) on withheld periods.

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
| **Stage 0: Numerical Proof Closure** | **GO** | `test_stage0_proofs.py` checking strict CND & conditioning across $\mathcal{D}_{\text{CND}}$, condition-scaled identities, **[A13]** compact Householder WY equivalence & rotated-IS vs. Simpson+GL agreement, common-$\mathbf{z}_0$ LR null mean, **[A9]** burst-invariant physical step prior, **[A11–A12]** LR-inverted / simultaneous CIs & time-separated peak selection, and time-span burst trimming. | Condition numbers $\le 10^{10}$ on realistic $(\beta, \alpha_f)$ pairs; identities within $10^2 \kappa \epsilon_{\text{mach}}$; integrator agreement & quadrature error $\le 1\%$ SD / $10^{-3}$ prob with PSIS-$\hat{k} \le 0.5$. |
| **Stage 1: Univariate Fractional Core** | **GO** | `fgta_stage1` package (with **[A13]** fast Householder + rotated-IS core and **[A16]** nonlinear/antecedent flow covariates) + **[A14]** 100-rep pilot & Case B warp-speed verification $\to$ $N_{\text{MC}} = 3{,}000$ benchmark across 96-cell neutral calibration grid, $\tau_0$/roughness ablations, and domain-split competitors. | **[A14]** Gate 1 ($\pm 3.8\,\text{SE}$ Type I), Gate 2a (SBC uniformity) + Gate 2b (72-cell interior $[93.5\%, 96.5\%]$ & boundary guard $[91.5\%, 98.0\%]$); Case B BF/localization calibrated; quantified efficiency vs. Oracle & REML Regime Selection. |
| **Stage 2: Interferometer Design & Feasibility** | **HOLD** *(A7 pilot runnable in parallel)* | **[A7]** Band-by-band coherence pilot (paired catchments + antecedent-adjusted flow + intra-site tracers) $\to$ Stage 2 Design Note (only for pairs passing $r \gtrsim 0.7$) $\to$ synthetic, paired-catchment, and Plynlimon/Kervidy-Naizin studies. | A7 coherence $r \gtrsim 0.7$ at annual+ bands; common-mode dilution $|\text{bias}| \lt 0.1\,\text{SE}$; variance reduction over Stage 1 A6/A16 baseline; empirical map of transfer validity vs. breakdown. |
| **Stage 3: Censoring & Realism** | **HOLD** *(promotable ahead of Stage 2 if A7 fails)* | Tobit MCEM (Mode B) + GHK/DA (Mode A), heavy-tail/modulated-season stress suite, FGTA-matched Kalman surrogate. | Calibrated Type I & coverage up to $35\%\text{ to }50\%$ censoring with shifting limits. |
| **Stage 4 & 5: Prospective Design & Release** | **HOLD** | Leakage-free CRPS evidence, dual-mode prospective $T_{\text{detect}}$, PyPI release, Paper 1 (Univariate Core + Censoring) & Paper 2 (Interferometer Feasibility). | Prospective simulation confirms analytical $T_{\text{detect}}$; reproducible open-source release. |

---

## 7. Verified References

* Andrews, D. W. K. (1993). Tests for parameter instability and structural change with unknown change point. *Econometrica*, 61(4), 821–856.
* Berg, C., Christensen, J. P. R., & Ressel, P. (1984). *Harmonic Analysis on Semigroups: Theory of Positive Definite and Related Functions*. Springer.
* **[A14]** Berger, J. O., De Oliveira, V., & Sansó, B. (2001). Objective Bayesian analysis of spatially correlated data. *Journal of the American Statistical Association*, 96(456), 1361–1374.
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
* **[A12]** Leeb, H., & Pötscher, B. M. (2005). Model selection and inference: Facts and fiction. *Econometric Theory*, 21(1), 21–59.
* Lennartz, S., & Bunde, A. (2011). Distribution of natural trends in long-term correlated records: A scaling approach. *Physical Review E*, 84(2), 021129.
* **[A9]** Liang, F., Paulo, R., Molina, G., Clyde, M. A., & Berger, J. O. (2008). Mixtures of $g$ priors for Bayesian variable selection. *Journal of the American Statistical Association*, 103(481), 410–423.
* Matheron, G. (1973). The intrinsic random functions and their applications. *Advances in Applied Probability*, 5(3), 439–468.
* Stein, M. L. (1999). *Interpolation of Spatial Data: Some Theory for Kriging*. Springer.
* **[A14]** Talts, S., Betancourt, M., Simpson, D., Vehtari, A., & Gelman, A. (2018). Validating Bayesian inference algorithms with simulation-based calibration. *arXiv:1804.06788*.
* Tsai, H., & Chan, K. S. (2005). Maximum likelihood estimation of linear continuous-time long-memory processes with discrete-time data. *Journal of the Royal Statistical Society: Series B*, 67(5), 703–716.
* **[A13]** Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto smoothed importance sampling. *Journal of Machine Learning Research*, 25(72), 1–58.

---

## Appendix A — Recorded Limitations (Not Blockers)

* **L1 — Partial decoupling and monotonicity at $\beta \gt 1$ (§2.1).** $\mathcal{D}_{\text{CND}}$ forces $\alpha_f \ge \beta - 0.95$ **[A10]** for all $\beta \gt 1$, so the continuous component's short-scale spectral slope $1 + \alpha_f$ is always steeper than its long-scale slope $\beta$ (e.g., $\alpha_f \ge 0.85$ at $\beta = 1.8$ and $\alpha_f \ge 1.45$ at $\beta = 2.4$). Excess high-frequency roughness beyond $\beta$ cannot be represented by the continuous variogram and must be absorbed by the white-noise nugget $\rho$. A series that is rough at short scales with high $\beta$ lies outside the proven continuous family, and burst bias may return at $\beta \gt 2.4$. Expect the Stage 0 limit $\kappa \le 10^{10}$ to fail without a nugget at $\beta \gtrsim 2.5$ on burst masks (measured $\approx 9 \times 10^{12}$ at $(2.9, 1.95)$).
* **L2 — Quadrature details (§2.2.4).** Panel break at ~~$\beta = 1.20$~~ **[A10]** $\beta = 1.70$ (corner of $\alpha_{\text{lo}}(\beta) = \max(0.75, \beta - 0.95)$) in the reference composite-Simpson + GL integrator; centre the inner $\alpha_f$ nodes on the mode when the $\alpha_f$ posterior is narrow (large $N$ with bursts).
* **L3 — Layer 1 normalization (§3.2).** Dividing by $\sqrt{v_{\text{corr}}/v_{\text{unif}}}$ equalizes the correlated component but makes the nugget component depend on sampling geometry; acceptable as a diagnostic.
* **L4 — Compute budget (§3.3).** ~~Mode A needs $\approx 3{,}700$ (coarse) to $\approx 26{,}000$ (nested check) factorizations per analysis; $\approx 10^9$ across 96 cells × 3,000 runs. Measured $\approx 75$ min per Case A analysis at $N \approx 1{,}400$. Plan for a cluster or a cheaper Monte Carlo path.~~ **[A13/A17]** Dense $\mathbf{Q}^T \mathbf{\Gamma} \mathbf{Q}$ ($4 N^3$ flops) + un-reused tensor Simpson+GL (~26,000 factorizations) required ~75 min per $N \approx 1{,}400$ Case A run (>100k CPU-hours for the 96-cell benchmark). Resolved by (1) exact compact Householder WY contrast projection ($O(p_0 N^2)$, ~10× speedup), (2) Hessian-aligned Student-$t$/Sobol importance integration (~256–512 factorizations, ~10–30 s per $N \approx 1{,}400$ CPU run), and (3) **~400 hours of Google Colab GPU access** (strictly `float64`) using shared-mask Cholesky amortization for Mode A MC sweeps and batched FP64 GPU optimization/bootstrapping for Mode B—bringing the entire Stage 1 benchmark to an estimated **~10–40 GPU-hours** (leaving >350 GPU-hours for Stage 2/3/4).

## Appendix B — Implementation Requirements Adopted from Code Reviews (Non-Amending)

These record implementation decisions; they do not change any v5 requirement.

* **CR1** Conditioning audited with LAPACK `dpocon` on the Cholesky factor (`uplo="L"`); the diag-ratio estimate is not used (it underestimates by 30–400×). **[A13]** Inside Monte Carlo benchmark sweeps, `dpocon` is audited on MAP and boundary nodes rather than every quadrature node once Stage 0 passes.
* **CR2** Fallback jitter scaled to $\min(\rho, \min\operatorname{diag}\tilde{\mathbf{V}})$, never to the trace; every jittered node is counted and reported.
* **CR3** $\alpha_f$ integrated by inner Gauss–Legendre (7 vs 13 nodes) in the reference Mode A integrator (or jointly in 3D $(\beta, \eta, \zeta)$ in the operational rotated-IS integrator **[A13]**); never profiled under $M_0$ and reused for $M_{t_0}$.
* **CR4** Mode B optimizers run jointly over $(\beta, \zeta, \eta)$ with $\alpha_f = \alpha_{\text{lo}}(\beta) + (2 - \alpha_{\text{lo}}(\beta))\,\operatorname{expit}(\eta)$; Case B sup-LR scans all candidates at fixed $\hat{\boldsymbol\psi}_0$ and re-optimizes the top-$k$ **[A12]** time-separated local maxima (non-maximum suppression, minimum separation $0.03\,T$, plus immediate neighbors of the re-optimized winner); a negative nested LR is reported, never clipped.
* **CR5** Case B Mode A evaluates all candidates per grid node with one batched triangular solve; mixture components below $e^{-40}$ of the running maximum are pruned for the amplitude summary only (per-candidate evidence accumulated exactly).
* **CR6** Quadrature convergence (Case A and B) checks θ median **and** 95% CrI bounds ($\le 1\%$ posterior SD) and probabilities ($P_{\text{tail}}$, $P(M_1 \mid \mathbf{z}_0)$; $\le 10^{-3}$ absolute), per §2.2.4.
* **CR7** Lower Cholesky factors are always extracted with `np.tril` before use as $\mathbf{L}$.
* **CR8** The mode-centred split Gauss–Legendre rule for $\alpha_f$ clips its window into $[\alpha_{\text{lo}}(\beta), 2]$ (falling back to the plain rule if the window is empty), so no node is ever placed outside $\mathcal{D}_{\text{CND}}$.
* **CR9** (A6/A16) Covariates enter through `build_nuisance_design(..., covariates=...)` and the `covariates=` argument of every Case A/Case B routine, including all bootstrap refits; `flow_covariates()` builds standardized log-discharge (optionally nonlinear, season-interacted, and causal antecedent-filtered) columns.
* **CR10** (A9) `fit_case_b_gprior_bayesian` (and Case A-$g$) use the physically anchored scale $g_{\text{eff}}(t_0, \boldsymbol{\psi}) = c_\theta^2 s_{\text{ref}}^2(\boldsymbol{\psi}) D_{t_0}(\boldsymbol{\psi})$ (default $c_\theta = 2.0$, optional zero-Cholesky Cauchy/JZS mixture via 1D quadrature over $\tau^2$), never hardcoded $g = m_0$.
* **CR11** (A10/A16) Default `DEFAULT_MIN_ALPHA = 0.75` (`ALPHA_F_CORNER_BETA = 1.70`); `factorize_intrinsic_cov` / high-level entrypoints emit a `RuntimeWarning` when $\Delta_{\text{ref}} < 0.5\,\Delta_{\min}$.
* **CR12** (A11) `fit_case_a_frequentist` estimates $(\hat{\boldsymbol{\psi}}_{\text{REML},1}, \hat{\sigma}_{\text{REML},1})$ under `objective="reml_m1"` (divisor $m_1$) for CI calibration and computes the 95% CI by inverting the bootstrap-calibrated profile-LR statistic $T_{\text{LR}}(\theta_0) \le c_{1-\alpha}^*$ (with optional studentized bootstrap cross-check), never raw percentiles from profile-ML $\hat{\boldsymbol{\psi}}_1$.
* **CR13** (A12) `fit_case_b_frequentist` never computes percentile bootstrap CIs from re-selected $\hat{\theta}^*(\hat{t}_0^*)$ simulated at $(\hat{t}_0, \hat{\theta}_{\text{cond}})$. It reports `ci_95_cond_t0_hat` (conditional on $\hat{t}_0$) and `ci_95_simultaneous_t0_hat` (profile-LR inversion at $\hat{t}_0$ using the null `sup-LR` critical value $c_{1-\alpha}^{\text{sup-LR}}$).
* **CR14** (A13) `ContrastSpace` stores the compact Householder QR representation of $\mathbf{X}_0$ and computes $\tilde{\mathbf{V}} = -\mathbf{Q}^T \mathbf{\Gamma} \mathbf{Q} + \rho \mathbf{I}$ via compact Householder WY BLAS-3 in $O(p_0 N^2)$ flops; operational Mode A defaults to Hessian-aligned Student-$t$/Sobol importance integration (`integrator="rotated_is"`) with automatic fallback to `integrator="simpson_gl"` whenever PSIS-$\hat{k} \gt 0.5$ or $\text{ESS} \lt 200$.
* **CR15** (A12) Case B Mode A constructs its union-of-modes proposal / dense panels from the $M_0$ mode plus the top 3–5 time-separated $M_{t_0}$ candidate modes (not only the single `argmax(r2_scan)` under $\hat{\boldsymbol{\psi}}_0$).
* **CR16** (A17) All GPU benchmark/acceleration kernels (PyTorch or JAX optional `[gpu]` extra; core `fgta_stage1` remains pure NumPy/SciPy) run **strictly in `float64`** (never `float32`), pass a Stage 0 CPU-vs-GPU numerical equivalence check within $10^2 \kappa \epsilon_{\text{mach}}$, and are delivered as self-contained, Google-Drive-checkpointed `.ipynb` notebooks under `notebooks/` for Google Colab execution (~400 GPU-hour budget).
* **CR17** (A18) When $\Delta_{q05} \ge 4\text{ d}$ (monthly/irregular/weekly records, immune to isolated grab-sample pairs), `default_tau0_grid(times)` returns the single fixed crossover `(1.0,)` day (zero overhead). When $\Delta_{q05} < 4\text{ d}$ (daily or sub-daily bursts where the burst resolves $\tau_0$ directly), `default_tau0_grid(times)` triggers log-uniform marginalization over $\tau_0 \in [\min(0.05, 0.25\,\Delta_{q05}),\, 2.0]\text{ d}$ (continuous 4th Sobol coordinate in `rotated_is`; 5-point log-uniform grid in GPU shared-mask amortization), eliminating both downward $\hat\beta$ bias (when fixed $\tau_0$ is too large) and upward $\hat\beta$ bias (when fixed $\tau_0$ is too small); explicit scalar or tuple `tau0` overrides remain supported. Because A14 Pilot 2 showed pooled warp-speed fails Case B `sup-LR` at $\beta = 2.0$ (`8.0%` full conditional vs `2.0%` warp-speed, `6.0 pp` error), Stage 1 Mode B Case B uses GPU-accelerated FP64 shared-mask-amortized conditional parametric bootstrap.
