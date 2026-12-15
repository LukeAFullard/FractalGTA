# Independent review: "Beyond WRTDS and Seasonal Mann–Kendall" (v5 methodology & preliminary results)

**Reviewed:** `fractal_water_quality_methodology_preliminary_results.md` (uploaded 2026-12-15)
**Method of review:** close reading plus seven independent Monte Carlo re-implementations, scripts `t1`–`t7` in this folder.
None of the v5 code (Alias-Exact REML, cosine GLS, storage filters, twins, regime-flip test) is in this repository, so
every mechanism was rebuilt from the text. The USGS/LAWA real-data results could not be re-run, because the document gives no site list, data pull or code.

---

## 1. Bottom line

**The plan is useful, but the preliminary results oversell it.** The core diagnosis is correct and it reproduces:
monthly grab samples of persistent ($1/f^\beta$) series are aliased, spectral and wavelet β estimators are biased low by about 0.5,
and a likelihood fitted on the exact continuous-time covariance largely removes that bias. The three
"breaking the 1D wall" mechanisms also do what they claim *qualitatively*.

The headline numbers do not hold up as stated:

| Claim in document | What I found | Verdict |
| :--- | :--- | :--- |
| Aliasing variance table (Sec. 1) | Reproduced to 0.1 pp, but **only for a 25-yr record**; for β ≥ 0.75 it depends on record length (β=1: 45% at 10 yr, 33% at 180 yr) | ✅ correct, needs the caveat |
| Spectral/Haar β bias ≈ −0.45 to −0.56 | −0.51 (LS), −0.53 (Haar) | ✅ confirmed |
| Alias-Exact REML (free nugget) persistent-zone RMSE 0.284, bias +0.04 | RMSE 0.307, bias +0.06 | ✅ confirmed |
| …but free-nugget REML at β ≤ 0.5 | RMSE 0.62 at β=0.5; 5–95% range spans the whole grid [0, 1.8] | ⚠️ β is **not identifiable** below ~0.75 without a nugget anchor |
| QA-anchored REML RMSE 0.094 at β=1 | 0.105 with an **oracle** anchor (= true nugget); 0.127 if duplicates capture only 40% of the nugget, with bias −0.14 in the persistent zone | ✅ helpful, but the published figure is a best case |
| Storage `90d+3yr` in joint cosine GLS: null FPR 6% | **6.8%** (CI 5.0–9.1) when storage is a minor driver; **10.7%** (CI 8.4–13.3) when storage dominates (like the v4 gate) | ❌ not calibrated at the claimed level |
| "99.93% of a 4-yr Gamma filter explained" | Per-realisation trend-band R² 0.93–0.99 | ⚠️ the leftover 1–7% is what inflates the FPR |
| Naive two-step pre-adjustment inflates FPR to 30% | In my implementation it is **conservative** (1–3%), and the trend is biased toward zero | ❓ not reproduced; the claimed failure mode needs a precise definition |
| Storage power 8% → 90% | Synthetic power gain is real. But the **real-data median SE change (−18.8%) implies ≈ 8% → 9.5% power** | ❌ the synthetic gate is far more favourable than the real rivers |
| Twins: FPR 2%, SE −55%, power 10 → 42% | FPR 5.4%, SE −50%, power 17 → 58% | ✅ confirmed when references share forcing |
| …twins on real LAWA data: SE −12.7% | Implies ≈ 10% → 11.6% power | ⚠️ small real gain |
| …twin leakage | If Native references carry a trend the target doesn't (e.g. a climate response), the twin reports a **false target trend 22.8%** of the time | ❌ unaddressed |
| STP flip joint 3-df test: null FPR 2.5% | **8.8%** at n=500 (step-only 1-df test is also 7.4%) | ❌ anti-conservative |
| STP flip power 17.5% → 95% | 28% → 84% *when a slope flip exists* | ✅ qualitatively |
| …"dramatically increasing power" | With a **pure step** (no flip) the joint test *loses* power: 30% → 22% | ⚠️ the gain is conditional on the flip being real |
| …"modulates the signal out of the 1/f band" | True for the fast term (flip on W_fast alone: 71% power). Weak for the slow term (flip on S_slow alone: 23% vs 8.8% null) | ⚠️ half true |
| …attribution to date t₀ | A **gradual** C–Q slope drift with *no event at t₀* is flagged as a t₀ "regime flip" **28%** of the time | ❌ attribution risk |
| Retaining ≤14 d storm pairs | Storm-*targeted* grabs, with no flow covariate, push β̂ to the 1.8 boundary and trend FPR to **18%** when storm-sampling intensity changes over time. With a correct same-day Q covariate it is fine (3%) | ⚠️ informative-sampling hazard |

**Is it a useful set of plans?** Yes, as a research programme. Not yet as an operational recommendation (Sec. 4 of the
document). The β-estimation component is solid. The trend-inference layer needs a proper calibration fix before any
p-values or LAWA-style confidence categories from it are reported. The real-data "breakthrough" claims are modest
once translated into power, and they cannot be independently checked from what is provided.

---

## 2. Tests run (all reproducible: `OMP_NUM_THREADS=1 python tN_*.py`)

Simulation common to all: daily-bandlimited $1/f^\beta$ series by spectral synthesis on the document's own
M = 65,536-day grid; monthly grabs with ±10 d jitter and 15% gaps (N ≈ 255 over 25 yr); Gaussian nugget. REML is
the document's profiled contrast likelihood (Sec. 2.1, eq. for $\ell_\text{REML}$) on the intrinsic generalized covariance
$-\gamma(\tau;\beta)$. Cosine GLS is q = 14 Müller–Watson cosines after partialling high-frequency nuisance terms, GLS with
Ω from the plug-in (β̂, η̂), t-test on q − 1 − k_Z df (Sec. 2.2/2.3A).

**Important limitation of my replication:** I used plug-in REML (β̂, η̂), **not** the 2-family (1/f^β + 2-OU) BMA.
BMA propagates β uncertainty and could recover some of the excess FPR I see. That is exactly the comparison the
authors should publish (Sec. 4). My DGPs are also model-consistent (same spectral family as the estimator), so
the β results are a best case.

### T1 Aliasing fractions (`t1_alias_fractions.py`)
```
beta  claimed   T=10yr  T=20yr  T=25yr  T=30yr  M=65536d
0.75    65.2    67.6    65.7    65.2    64.8    61.9
1.00    40.4    45.3    41.5    40.4    39.5    32.7
1.50     6.7    10.7     7.5     6.7     6.1     2.5
```
The numbers are right for a 25-yr low-frequency cutoff. For β ≥ 1 the "fraction of variance" has no
record-length-free meaning, because the process is non-stationary. State the cutoff explicitly.

### T2 Gate 1 β estimation, 100 trials × 7 β (`t2_beta_gate1.py`, output `t2_output.txt`)
```
estimator   meanRMSE  RMSE[.75-1.5]  bias[.75-1.5]  RMSE@1.0  RMSE@0.5
ls            0.463         0.548        -0.514     0.507     0.506
haar          0.461         0.554        -0.533     0.554     0.490
free          0.467         0.307        +0.062     0.254     0.620
oracle        0.199         0.147        -0.017     0.105     0.253   (QA anchor = true nugget)
real40        0.214         0.186        -0.135     0.127     0.248   (QA anchor = 40% of true nugget)
```
Even in this best case, a single site's β̂ carries roughly ±0.25 (1 SD) at β = 1 without anchoring. Site-level β
statements, such as "SRP barely whitened 0.96 → 0.94", are well inside that noise.

### T3 Joint storage covariates (`t3_storage.py`, n = 600 null / 300 alt per setting)
```
                      NULL FPR (95% CI)        median SE    power @1SD
doc-like   base       2.8% (1.7-4.4)           0.295        4.0%
           joint     10.7% (8.4-13.3)          0.111       18.7%
realistic  base       5.7% (4.0-7.7)           0.069       11.3%
           joint      6.8% (5.0-9.1)           0.049       14.0%
flowtrend  base      10.3%  <- correct: a real hydrological trend in C
           joint      9.3%  <- storage-normalised estimand still leaks
```
When storage drives most of the low-frequency variance, the 2-filter approximation's residual is itself
low-frequency, and β̂ runs to the 1.8 bound. The test then over-rejects. The document's v4 gate had 50 trials,
so a 6% FPR (3/50) has a 95% CI of 1.3–16.5% and cannot distinguish 5% from 10%.

### T4 STP regime-flip F-test (`t4_flip.py`, n = 500 per scenario)
```
scenario    step-only 1-df   joint 3-df
null             7.4%           8.8%
doc (step+flip) 28.2%          84.0%
pure step       30.0%          22.4%
drift (no t0)    6.8%          28.4%   <- false "regime flip at t0"
flip on S only  12.0%          23.2%
flip on W only   9.2%          70.8%
```

### T5 High-pass synthetic twins (`t5_twins.py`, n = 500)
```
scenario      raw rej   twin rej   SE change
null            5.2%      5.4%      -50%
power (1 SD)   17.0%     58.4%
regional trend  7.4%      5.4%      <- shared trend removed: estimand = "relative to Native"
refs-only trend 5.2%     22.8%      <- reference trend leaks into target
one ref disturbed 5.2%    7.6%      (mean weight on disturbed ref 0.16)
```

### T6 Translating real-data SE gains into power (`t6_power_translation.py`)
```
Gauged storage (USGS)  8.0% -> 9.5%  with real median SE -18.8%  (synthetic gate: 90% claimed with -79%)
Ungauged twins (LAWA) 10.0% -> 11.6% with real median SE -12.7%  (synthetic gate: 42% claimed with -55%)
To go from 8% to 80% power needs SE reduced by ~82%.
```

### T7 Storm-targeted sampling (`t7_storm_sampling.py`, n = 400)
```
            no flow covariate          with same-day logQ
monthly     beta 0.90  FPR  8.0%       beta 1.10  FPR 4.2%
random +    beta 0.70  FPR  9.8%       beta 1.10  FPR 2.8%
storm  +    beta 1.80  FPR 18.0%       beta 1.20  FPR 3.2%
```
Storm sampling is informative: sample times depend on the process. Trial A's jump in median β̂ from 0.47 to 0.86,
which used 182–413 retained storm pairs per series, may therefore be partly an informative-sampling effect and not
only an aliasing correction. The rank-Gaussian check does not address this.

---

## 3. Issues that could not be simulated but matter for review

1. **Real-data results are not verifiable.** No site IDs, parameter codes, date windows, censoring rules or code are
   given for Trial A (10 USGS rivers) or Trial B (28 LAWA sites). Arithmetic is internally consistent
   (131/252 = 52.0%, 160 = 20 × 8, etc.), but denominators drift (77 vs 78 series).
2. **"SMK 52% vs Alias-Exact 7.5%" is not evidence that SMK's hits are false.** 19/252 is barely above the 12.6
   expected under a global null, so it equally suggests the new test has almost no power on these records. NZ has
   documented widespread nutrient trends. Without ground truth, the comparison cannot tell an FPR problem from a
   power problem.
3. **Forking paths / post-hoc selection.** At least nine mechanisms were tried on the same real data (fixed sponge,
   adaptive Ortho-PC + Eckhardt, flux clock, adjoint gamma, Birch, Ortho 3yr, 50 km rain, 7d rain, twins). The best
   performers were then recommended, and indicator subsets were chosen afterwards ("restrict to TN/TON"). Labelling
   the gates "pre-registered" conflicts with the v4 → v5 iteration visible in the tables. An out-of-sample split
   (e.g. choose on half the sites, confirm on the rest) is needed.
4. **Multiplicity and dependence.** 10 rivers × 8 species are not 77 independent tests (TP/SRP/TURB/SSC share
   hydrology). "54/77 positive" carries no inferential weight on its own. 14/77 interaction hits at p < 0.05 come
   from a test my T4 shows runs at about 8–9% null FPR, so roughly 6–7 are expected by chance.
5. **Estimand drift.** Each mechanism changes the question. Same-day Q gives flow-adjusted change. Storage filters
   give storage-normalised change, which absorbs climate-driven flow trends (NZ: +29.9% SE from 2022–23 wet extremes).
   Twins give change relative to Native sites (T5). Regime-flip gives a change in C–Q slope, not necessarily at t₀
   (T4 drift). The document acknowledges part of this in Caveat 1. The operational stack in Sec. 4 should state the
   estimand per row.
6. **Prior art is under-cited, so the novelty is overstated.** Aliasing in sampled 1/f series and its remedies:
   Kirchner (2005, *Phys. Rev. E*). Catchment 1/f chemistry: Kirchner, Feng & Neal (2000, *Nature*). LTP-aware trend
   tests: Cohn & Lins (2005, *GRL*) and Hamed (2008, *J. Hydrol.*). Low-frequency cosine inference: Müller & Watson.
   WRTDS extensions that already handle serial correlation and non-stationary flow: WRTDS-K (Zhang & Hirsch 2019) and
   generalized flow normalization (Choquette et al. 2019). The fair baselines are LTP-aware MK and WRTDS-K/GFN, not
   plain SMK and same-day-Q WRTDS.
7. **BMA prior sensitivity.** Bayes factors between the 2-OU family (τ ranges [20, 90] d and [365, 5475] d) and the
   1/f^β family (β ∈ [0, 1.8]) depend on those prior ranges (Lindley/Bartlett). "Avoids arbitrary BIC penalties"
   trades them for arbitrary prior widths. A sensitivity table is needed.
8. **"Cramér–Rao power ceiling" is loose wording.** The real point is correct and important: under β ≈ 1, trend
   information scales with record length, not sample count.
9. **Naming.** "LIGO Orthogonal Manifold" and "Flux-Clock" will distract reviewers. The LIGO mechanism has synthetic
   results only (0% FPR / 98% power in a DGP built to match it) and should not appear in a results summary without
   real-data evidence.

---

## 4. Recommendations before this goes further

**Keep and develop:** Alias-Exact REML (Sec. 2.1), the QA-duplicate nugget anchor, high-pass twins, and the
fast-flow (W_fast) component of the regime-flip test.

**Fix before publishing any p-values or confidence categories:**
1. Re-run every Gate 2 null with **≥ 1,000 trials**, and report Monte Carlo CIs. Include misspecified DGPs: 2-OU noise
   under the 1/f model and vice versa, Gamma stores *not* spanned by 90 d + 3 yr, heavy tails, non-Gaussian censoring.
2. Calibrate the full-sample REML-GLS Wald/F tests. Options are a parametric bootstrap at (β̂, η̂), which the repo's
   `fgta_stage1` already does for Case A/B, or Kenward–Roger-type df. Plug-in Wald on n − p df over-rejects (T4: 7–9%).
3. Show whether BMA over (β, 2-OU) actually brings the storage-GLS FPR to 5%, on the doc-like DGP where plug-in gives 10.7%.
4. Add **drift-vs-step diagnostics** to the regime-flip test: a scan over t₀ and a model with a linear-in-time slope as
   the null. Report flip attribution only when a step change in slope beats a gradual drift.
5. For twins: test the Native references for their own trends, and report the twin weights. Run a leave-one-reference-out
   sensitivity check. State the estimand as "change relative to Native-reference behaviour".
6. Handle informative sampling: flag storm-targeted grabs, and fit β with and without them. Use a flow covariate
   whenever storm grabs are retained.
7. Release site lists, data pulls and code for Trials A and B. Pre-specify the mechanism and indicator choices, and
   confirm them on held-out sites.
8. Benchmark against LTP-aware MK (Hamed 2008) and WRTDS-K/GFN, not only SMK and same-day-Q WRTDS.

**Relationship to this repository:** the repo's `fgta_stage1` and `fgta_scaling` packages already contain a
REML-Bochner GP with an explicit aliasing tail, plus parametric-bootstrap calibration. They are a natural base for
items 1–3 above. The repo README still says the Stage 1 benchmark has not been run, which is consistent with the
document's own caveat that formal calibration is outstanding.
