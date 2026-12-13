# Two parallel plan lines: inventory for reconciliation

*Prepared 2026-12-06. Inventory only: nothing has been merged or decided yet. The reconciliation itself waits for the notebook 05 results.*

Both lines start from `main` (plan v5.2, amendments A1–A8, 2026-11-30) and were then developed separately:

| Line | Branch | Plan | Amendments after A8 | Code |
| :--- | :--- | :--- | :--- | :--- |
| Audit line | `claude/zen-goldberg-kh28ci` | v5.3 | A9–A17 (2026-12-05) | `fgta_stage1` additions (scaling, β estimation, Case A null option), benchmarks, Colab notebooks 00–05 |
| Stage 2 line | `stage2-interferometer` (includes `v5.3-stage0-stage1`) | v5.5 | A9–A19 (2026-12-01 to 12-03) | large `fgta_stage1` changes (`matched_filter.py` ±1,900 lines, new `quadrature.py`, `diagnostics.py`), new `fgta_stage2`, GPU notebooks |

The same amendment numbers mean different things in the two lines, so one series must be renumbered.

## Amendment map

| No. | Audit line (v5.3) | Stage 2 line (v5.5) |
| :--- | :--- | :--- |
| A9 | Schlather (2014) prior art; α_f domain extended to [0.25, 2] | Physically anchored g-prior for Case B and Case A-g |
| A10 | Evidence policy; independent Mode A quadrature check | α_min raised from 0.25 to **0.75** |
| A11 | Case B post-selection interval: percentile/basic kept as provisional, coverage gated | Case A CI via REML on z₁ and profile-LR inversion |
| A12 | β as a reported estimand; β-recovery study | Case B: **remove** percentile `ci_95_post_selection`; conditional and simultaneous intervals instead |
| A13 | Scaling breaks; OU-mixture broken power law | Householder WY projection; rotated importance-sampling integrator |
| A14 | OU-GLS and Mann–Kendall/Seasonal Kendall competitors | Beta(0.5, 1.5) nugget prior; two-tier gate 2; pilots |
| A15 | Compute plan (single-thread BLAS, Householder, burst mask) | Mask-invariant high-frequency cutoff for DGPs; Lennartz & Bunde to regular-grid sub-benchmark |
| A16 | β < 1 on grab samples: aliasing, τ0 bias, Mann–Kendall | Flow covariate filters; modulated seasonality; Δ_ref guard |
| A17 | Case A bootstrap null from the M1 fit (confirmed by notebook 05; size gate still open) | Colab GPU budget; Mode A amortization |
| A18 | — | τ0 marginalized on bursts (fixed 1 d for monthly); Case B per-replicate conditional bootstrap (pooled warp speed off by 6.0 pp at β = 2.0) |
| A19 | — | 1.5 h DGP cutoff; τ0 grid [0.01, 2] d; keeps the M0 ("null-MLE") bootstrap because the ψ̂₁ bootstrap gave 8.0% size at low β |

## Conflicts that need evidence, not a choice

1. **Case A bootstrap null (audit A17 vs Stage 2 A19).** Audit line: an M1 null gives 3× power at θ = 2–3 with mean null size 5.4% (200 replicates; one cell at 8.5%). Stage 2 line: a ψ̂₁ null gave 8.0% size at low β, with DGP, mask and replicate count unrecorded. *Resolved by:* notebook 05 parts A1/A2/B1/B2, which score both nulls in every cell.
   * **Result (2026-12-06):**
     * The M1 null holds 2.4–5.6% at low β (β = 0.5 on three generators; 6.3% in a local 400-replicate probe); it is not clearly oversized there.
     * It runs 6–8% at β 1–1.5.
     * The M0 null holds size (≤ 5.4%) but loses almost all power at β = 0.5 (1–14% up to θ = 4 noise SDs; β̂_M0 hits the upper bound).
   * **Audit decision:** keep M1, document the excess, leave gate 1 open (plan A17). The Stage 2 line's A19 reason does not reproduce in these cells. Its own DGP/mask should be re-run to see whether the 8.0% comes from a cell not covered here.
2. **Case B interval (audit A11 vs Stage 2 A12).** Audit line: the percentile interval covered 94–97% *conditional on detection* in the pilot, so report it only when a step is detected. Stage 2 line: remove it as invalid. *Resolved by:* notebook 05 part C (coverage given detection, 400 replicates); then decide whether the Stage 2 conditional/simultaneous intervals replace it or are reported alongside.
3. **Pooled warp-speed bootstrap for Case B (audit pilot vs Stage 2 A18).** The Stage 2 line found a 6.0 pp error at β = 2.0; the audit pilot used warp speed at β = 1.2 and 0.8. Notebook 05 part E checks only β = 1.2 with 40 replicates, which is too few to detect a few-point error. *Needed:* a full-bootstrap check at β = 2.0 if Case B warp-speed numbers are to be reported.
   * **Result at β = 1.2 (2026-12-13, part E with 240 replicates):**
     * A per-replicate bootstrap with 49 draws covers 87.9% (percentile) and 88.8% (basic), and detects 88.3%.
     * In the same cell the warp-speed interval covered 93.2–95.2% (part C).
     * Warp speed is the better calibrated of the two here. The per-replicate bootstrap with B = 49 does not replace it.
     * β = 2.0 is still open.
4. **α_f domain (audit A9 vs Stage 2 A10).** [0.25, 2] vs α_min = 0.75. These are compatible only if the audit's extension is restricted to the verified region. *Needed:* check the Stage 2 reason (multi-year crossover distortion) against the audit's β-recovery results.
5. **Case A interval method (audit bootstrap percentile/basic/studentized vs Stage 2 A11 REML + LR inversion).** Both target the same coverage problem. Notebook 05 measures the bootstrap intervals; the Stage 2 interval would need its own coverage run on the same cells.

## Compatible or complementary

* τ0: the Stage 2 line keeps τ0 = 1 d fixed for monthly data (Δ_q05 ≥ 4 d) and marginalizes it only on bursts. That agrees with the audit's A16 finding that freeing τ0 does not rescue β < 1 from monthly grab samples.
* Flow covariates (Stage 2 A16) extend audit A6/A8; the audit's flow notes (literature check: daily means need a window-averaged variogram) add to them.
* Householder projection appears in both (audit A15, Stage 2 A13).
* DGP high-frequency cutoff: audit A3/A16 report the cutoff; the Stage 2 line fixes it at 1.5 h (A19). The audit's aliasing table assumes variability to 1 h, which is close.

## What a merge implies for the calibration numbers

The notebook 05 numbers measure **this branch's** `fgta_stage1` code. The Stage 2 line rewrote `matched_filter.py` (Case A and Case B Mode B), so any merged procedure that differs from what notebook 05 ran (interval method, null choice, g-prior, Case B bootstrap) needs its calibration cells re-run. The β-recovery (notebook 01), scaling-break (02) and A16 results depend on the variogram and REML core; they need re-running only if those change (the Stage 2 line changed `variograms.py` and `reml.py`).

## Proposed order once notebook 05 is back

1. Record the notebook 05 numbers on this branch.
2. Settle conflicts 1 and 2 on that evidence.
3. Renumber: keep the Stage 2 line's A9–A19 (they are older, from 2026-12-01 to 12-03) and renumber the audit amendments A20 onwards, with a cross-reference table.
4. Merge code: start from the Stage 2 line's `fgta_stage1` and port the audit additions (scaling module, β estimators, `null_params`, experiments, notebooks). List every procedure whose calibration then needs a re-run.
