# Sen slope option, revision 1: studentised replicates — protocol

Written after stage 1 of [SEN_SLOPE_PROTOCOL.md](SEN_SLOPE_PROTOCOL.md) failed its real-data criterion S3, and
before any code for this revision existed. The point estimate, the three models and the compatibility with MannKS
are unchanged. Only the way the replicates turn into an interval, a p-value and a confidence in direction changes.

## Why

**Stage 1 result.** On the LAWA placebo set (359 records with no non-detects, 86 gauges), the stage-1 test rejected
2.0–3.5% of true-zero placebo slopes at α = 0.05, outside the 2.5–7.5% window (validation/nz/lawa/
sen_placebo_output.txt). The GLS test on the same records rejected 5.1–5.4%. By the stage-1 protocol the option is
not offered in that form. Its simulation is completed and reported in full regardless.

**Diagnosis** ([sen_slope_diagnosis.py](sen_slope_diagnosis.py), 120 Gaussian 10-year null records per β from
the stage-1 simulation, where the model is exactly right):

| β | True SD of the seasonal Sen slope | Replicate SD, posterior draws (stage 1) | Replicate SD, fixed at the fit | False positives, posterior | False positives, fixed |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.5 | 0.0068 | 0.0079 | 0.0069 | 0.8% | 3.3% |
| 1.0 | 0.0159 | 0.0222 | 0.0168 | 7.5% | 10.0% |
| 1.5 | 0.0330 | 0.0366 | 0.0319 | 4.2% | 11.7% |

(Each rate rests on 120 records, about ±2 percentage points.)

**Why the stage-1 design fails.** The pivot Ŝ − s ~ S* is exact only when the noise parameters are known.
- **Plugged in** (fixed at the fit), the replicate spread is right on average but moves with the record's own
  estimate of β. Records whose β is underestimated get too narrow a null and reject too often. The statistic is
  not pivotal.
- **Drawn from the posterior** (stage 1), each replicate mixes over parameter uncertainty. The mixture is wider
  than the sampling distribution of Ŝ, by an amount that depends on β and the record length. The error does not
  vanish; it changes sign.

**The standard remedy** is to studentise: divide the statistic by a scale estimate, re-estimate that scale on every
replicate exactly as on the data, and bootstrap the studentised statistic (the bootstrap-t; Hall 1992, ch. 3;
Beran 1987, prepivoting). The studentised statistic is asymptotically pivotal, so the bootstrap's error is of
smaller order than for an unstudentised one. `signal_test` is built this way for the GLS slope (methods §4): every
replicate refits β, the nugget and σ². It passed the placebo tests on the USGS, New Zealand and LAWA records. This
revision applies the same construction to the Sen slope. It introduces no tuning constant.

## The revised test

Unchanged from stage 1:
- **Point estimate:** Ŝ is the Sen or seasonal Sen slope of the adjusted series r = A y. A is the identity in the
  measured model, and removes the flow (and storage) terms with GLS coefficients in the adjusted models.
- **The models and designs:** measured, flow-adjusted, storage-adjusted, each fitted with the trend in the design.

New:

1. **Noise parameters.** θ̂ = (β, η, σ²) is the REML maximum on the package's grid (what `FractalEngine.fit`
   reports as `bi`, `ei`, `sigma2`), from the fit with design [X0, x1]. A_θ is the GLS adjustment at θ. Stage 1
   fixed it at θ̂ of the data; here it is recomputed at each replicate's own θ̂*.
2. **Scale.** ŝ(θ) = sqrt(wᵀ A_θ Σ_θ A_θᵀ w), with Σ_θ = σ²(K_β / sc + η I), the model covariance on the sample
   days. w are the least-squares weights of the slope on x1:
   - non-seasonal estimator: regression on [1, x1];
   - seasonal estimator: regression on [calendar-month indicators, x1], the within-season slope.

   ŝ is the model's standard deviation of that least-squares slope. It is used only as a scale that tracks the
   noise level and β: its ratio to the Sen slope's true SD need not be constant, because the bootstrap calibrates
   whatever remains.
3. **Statistic.** T = Ŝ / ŝ(θ̂).
4. **Null replicates.** For b = 1..B (B = 499):
   - simulate y* = X0 b̂0 + e*, e* ~ N(0, Σ_θ̂). This is the fitted mean without x1 and the noise at the fit's θ̂,
     as `signal_test`'s default null "h1".
   - Refit θ̂* by REML on y*'s contrasts, with the same design and grid.
   - T* = S(A_θ̂* y*) / ŝ(θ̂*).
5. **p-value:** (1 + #{|T*| ≥ |T|}) / (B + 1). **P(decrease):** (1 + #{T* > T}) / (B + 2), and C as before.
6. **Interval:** the test inverted.
   - Adding c·x1 to y adds c to Ŝ (the Sen slope is regression equivariant) and changes neither θ̂ nor A nor ŝ,
     because x1 is in the design.
   - So testing slope = c uses (Ŝ − c) / ŝ against the same replicates.
   - The level-L interval is Ŝ ± q_L ŝ, with q_L the L-quantile of |T*|. It excludes 0 exactly when p ≤ 1 − L, as
     for `signal_test`.
7. **Raw-scale percent slope** (LAWA's percent annual change):
   - The point estimate is as in stage 1.
   - Its p-value and C are those of the log-scale test. 10^r is increasing in r, so every pairwise slope keeps its
     sign, and the raw Sen slope has the same sign as the log one. "No trend" and "which direction" are the same
     question on both scales.
   - No raw-scale interval is offered: stage 1's basic bootstrap has no exactness argument, and none is proposed
     here. The interval on the log scale, 100 × (10^S − 1) % per year at both ends, is the reported one.
8. **Scope:** the power-law noise family, point samples, no non-detects (as stage 1).

Cost: about as `signal_test`, plus one Sen slope per replicate.

## Test

### Simulation (fresh seeds)

- **Generator, families, models, cells and record numbers:** as stage 1 (20 cells, 9,000 records).
- **Seeds:** `zlib.crc32` of "sen2 " plus the record label, so no record is a stage-1 record.
- **On every record:** the revised test with Sen and seasonal Sen, and `signal_test` (B = 199) for a paired
  comparison of power and interval width. The MannKS comparisons are not repeated; they are reported from stage 1.

### Real data: placebo test

- **Placebos:** as stage 1 (12 synthetic 1/f^b series per record; b = 0.5, 1.0, 1.5; B = 199), same three models.
- **Fresh records,** with no non-detects, none used for any decision about the Sen option:
  - the USGS development records (`validation/usgs`, the 77-series placebo set);
  - the USGS holdout records (`validation/holdout`);
  - the records of the first New Zealand test (`validation/nz/inventory.csv`).
- **The LAWA set of stage 1,** rerun with the revised test. It has been seen, so it cannot be the only real-data
  evidence, but a revision that still failed there would not be adopted. Requiring it too makes the test stricter,
  not looser.

## Criteria

- **R1, calibration.** False positives at α = 0.05 within 2.5–7.5% in every null cell of families G and T, for
  both estimators and both models.
- **R2, coverage.** The 90% interval covers the true log10 slope in 85–95% of records, in every trend cell of G
  and T, for both estimators.
- **R3, real noise.** Placebo false positives within 2.5–7.5% for each model and estimator:
  - on the fresh records pooled, with a 95% interval from resampling gauges;
  - and on the LAWA set.

  Each fresh set is also reported on its own.
- **R4, compatibility.** The point estimates still equal MannKS 0.8.0's to a relative 1e-9 (the code is
  unchanged, so this is a regression check).

Family C is reported against the same thresholds and does not decide, as in stage 1. The β = 0.5 cells remain the
tightest: the GLS test over-rejects there in the stage-1 simulation (6.3–9.3% in its first cells).

## What follows

- **R1–R4 pass:**
  - the revised test replaces stage 1's in `sen_test` and `site_report(slope="sen" | "seasonal_sen")`;
  - "provisional" is removed from the documentation;
  - validation.md reports stage 1, its failure, this diagnosis and the revision, with the power and width
    comparison against the GLS slope.
- **R4 fails:** a coding error; fixed and rerun, disclosed.
- **R1–R3 fail:**
  - the Sen option is withdrawn from the package (the GLS slope remains the only option) and both stages are
    reported;
  - a coding error found in the attempt is fixed and the affected parts rerun, disclosed;
  - no setting is changed in response to the results, and there is no further revision without a new protocol.

## References

- Beran, R. (1987). Prepivoting to reduce level error of confidence sets. *Biometrika* 74, 457–468.
- Hall, P. (1992). *The Bootstrap and Edgeworth Expansion*. Springer, New York.
- Further references as in [SEN_SLOPE_PROTOCOL.md](SEN_SLOPE_PROTOCOL.md).
