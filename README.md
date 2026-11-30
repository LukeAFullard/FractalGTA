# FGTA Stage 1 Prototype (v5.2 — A1–A8; v5.1.1 corrections + flow covariate)

This archive contains the reconciled **v5.1 end-to-end research & implementation plan** (incorporating Pre-Benchmark Amendments **A1–A5** and Recorded Limitations **L1–L4**) and the patched **Stage 0 / Stage 1 Python core** addressing every item from the Stage 1 code review.

## Key Fixes in This Revision

- **Conditioning (`dpocon`) & Jitter:** Replaced lower-bound `cond_est` with exact LAPACK `dpocon` 1-norm condition estimation; scaled fallback jitter to $\min(\rho, \min_i V_{ii})$ rather than trace; counted and flagged every jittered or ill-conditioned ($\kappa > 10^{10}$) node; wrapped all Cholesky factor extractions in `np.tril(...)`.
- **Time-Uniform Candidate Date Prior (A1):** Case B Bayesian mode now weights candidate dates by clipped 1D Voronoi time intervals so high-frequency bursts carry prior mass proportional to elapsed time (~11%) rather than observation count (~92.5%).
- **Inner $\alpha_f$ Gauss–Legendre Integration (v5 §2.2.4 & L2):** Both Case A and Case B Mode A now integrate $\alpha_f \in [\alpha_{\text{lo}}(\beta), 2.0]$ via 7-node (nested 13-node check, plus optional mode-centered split GL) Gauss–Legendre quadrature instead of profiling $\alpha_f$. Set $\varepsilon_\alpha = 0.05$ with a forced Simpson panel break at the $\beta = 1.20$ corner.
- **Hardened Quadrature (Case A & B):** Aligned $\zeta \in [-11.5, 11.5]$; added coarse global multimodality scan, multi-start MAP, Hessian-sized $\pm 5\text{ SD}$ non-overlapping panels, smooth trapezoid marginal $\beta$ CDF quantiles, automatic one-step refinement + convergence warnings, and unified adaptive panels + nested convergence checks in Case B Mode A.
- **Fast & Safe Mode B Inference (A4):** Added `fit_case_a_frequentist` (common-$\mathbf{z}_0$ profile LR + parametric bootstrap + warp-speed helper) and restructured `fit_case_b_sup_lr_statistic` / `fit_case_b_frequentist` to use joint $(\beta, \zeta, \eta)$ optimization, single-Cholesky fixed-$\hat{\psi}_0$ scanning, top-$k$ refinement with stability tracking, and explicit nesting checks (no silent clipping of negative LR).

## v5.1.1 Corrections (applied on top of v5.1)

- **Blocking fix:** `reml.py` now calls `linalg.lapack.dpocon(L, anorm, uplo="L")`. SciPy's wrapper has no `lower` keyword, so v5.1 raised `TypeError` on every factorization.
- **Test tolerance:** the Beta–logit normalization test now uses 160 central Simpson subintervals (error 2.6e-7), so the `rtol=1e-6` assertion holds. At h = 0.125 the error was 1.3e-6.
- **A1 exact rule:** candidate $t_{0,k}$ is weighted by $t_{0,k} - \max(t_{\text{prev}}(k), t_{\text{lo}})$, the interval of true change dates it represents. This replaces the Voronoi approximation used in v5.1 (pass `times=`; Voronoi remains the fallback).
- **Case B Mode A speed:** all candidates are evaluated per grid node with one batched triangular solve. Per-candidate evidence is accumulated exactly. Negligible mixture components (below $e^{-40}$ of the running maximum) are pruned for the amplitude summary only. Results are numerically identical to the v5.1 loop.
- **Convergence criteria (v5 §2.2.4):** Case A and Case B now check the θ median **and** 95% CrI bounds (≤ 1% posterior SD) plus $P_{\text{tail}}$ / $P(M_1 \mid \mathbf{z}_0)$ (≤ 1e-3 absolute). The full set is returned as `quad_diffs` (Case B).
- **Plan:** `docs/fgta_end_to_end_plan_v5.md` is rebuilt as the v5 plan verbatim plus A1–A5 as tracked edits (strikethrough for deleted text; [A1]–[A5] markers for inserted text). L1–L4 and the code-review implementation requirements are in appendices.

## v5.2 Additions: Flow Adjustment (A6) and Stage 2 Extensions (A7–A8)

- **A6, implemented: flow as a known covariate.** `build_nuisance_design(..., covariates=...)` and a new `covariates=` argument on every Case A/B routine, including the bootstrap refits. New helper `flow_covariates(discharge, times=None, seasonal_interaction=False, ...)` returns standardized log-discharge, optionally interacted with season. θ then becomes a **flow-adjusted** effect; report adjusted and unadjusted results together. A `RuntimeWarning` fires when the covariates absorb more than 95% of a fixed signal's variation (for example, a trending flow covariate against a ramp).
- **A7, plan: Stage 2 entry go/no-go.** A band-by-band coherence pilot (flow history and conservative tracers against flow-adjusted residuals) must pass before any Stage 2 modelling.
- **A8, plan: flow as a jointly modelled fractal reference** (Models 1A-F / 1B-F, state-space implementation), only if A7 justifies it.
- **Bug fix (CR8):** the mode-centred split Gauss–Legendre α_f rule could place nodes below α_lo(β) on the auto-refine path, raising `ValueError: Outside provably CND domain`. The window is now clipped, and a regression test covers it.

```python
import fgta_stage1 as fg
cov = fg.flow_covariates(Q_at_sample_times, times=t, seasonal_interaction=True)
res = fg.fit_case_b_frequentist(t, log_no3, covariates=cov, n_boot=1000)
```

## Setup & Verification

```bash
pip install -e ".[dev]"
pytest -v -m "not slow"   # Fast Stage 0 suite
pytest -v -m slow         # Full N=1500 burst quadrature gate
```
