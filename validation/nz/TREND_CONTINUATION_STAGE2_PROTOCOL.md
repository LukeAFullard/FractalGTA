# A probability that a trend continues: stage 2

Protocol written on 23 December 2026, after stage 1 ([TREND_CONTINUATION_PROTOCOL.md](TREND_CONTINUATION_PROTOCOL.md);
results in validation §20) and before any code for this stage was written. The confirmatory records below were not
used in stage 1, and no trend in them has been computed. The only look at them was a count.

## Why

Stage 1 found that the confidence in direction C of either method is a poor guide to whether a trend keeps its
direction in the next decade. "Very likely" trends continued about two times in three, against a stated
confidence near 0.97–0.98. As a probability of continuation, C scores worse than a coin flip: Brier 0.298 (Kendall
test) and 0.261 (`fgta_wq`), against 0.25 for a constant 0.5. This is a reading of the stage-1 output, not a
pre-specified measure.

C answers a different question, so this is not a fault of C. This stage asks whether a probability built for the
question does better. It must be computed from the first decade alone.

## The quantity

For a record observed in window 1, **P** is the probability that the Sen slope of window 2 (on its monthly sample
dates, with the LWP-TRENDS seasonality rule) has the same sign as the window-1 direction, under a stated model.

**P_F (`fgta_wq`'s model).** It has three parts, none tuned to window-2 data.

1. **The noise model.** Fit window 1 with `fgta_wq`'s REML noise model (1/f^β plus nugget, as measured: intercept,
   two harmonics, linear trend). Use the plug-in fit at the REML optimum, as `fgta_wq.predict` does.
2. **The trend carries on, but is shrunk.** The true slope is the same in window 2 as in window 1. It gets a
   normal prior N(0, τ²) in place of a flat prior. τ² is set per indicator from window 1 of all New Zealand records
   (stage-1 and confirmatory sets) by the method of moments: τ² = max(0, variance of the window-1 GLS slopes − mean
   of their GLS variances). This is empirical Bayes shrinkage (James–Stein). Its reason: a single record's slope
   estimate is noisy, and across records the true slopes are smaller than the estimates.
3. **The persistence carries on.** Window-2 values are drawn from the joint Gaussian predictive distribution given
   window 1: the same mean model with the trend continued, and the 1/f residual conditioned on window 1 by kriging.
   This is the universal-kriging predictive of `fgta_wq.predict`, with the trend coefficient's flat prior replaced
   by the N(0, τ²) prior.

Draw 400 window-2 series. Apply the outcome rule (LWP seasonality rule, then the Sen or seasonal Sen slope) to
each. P_F is the share with the window-1 sign.

**P_K (the independence model behind the Kendall test).** The same construction with the Kendall test's error
model: samples independent, so window 1 tells nothing about window-2 noise.

- The window-2 slope is normal, with mean w·s1 and variance w·v1 + v1. Here s1 is the window-1 Sen slope, v1 its
  variance from the Kendall confidence interval (MannKS's rank-based 95% interval of the Sen slope, divided by
  2 × 1.96), and w = τ_K²/(τ_K² + v1).
- τ_K² = max(0, variance of window-1 Sen slopes − mean v1), per indicator, from the same records.
- P_K is the probability that this slope has the sign of S.

**What P assumes.** Both assume the underlying trend holds. Real trends also change (a new treatment plant, a
change in land use), and a single record cannot see that coming. So P is the chance of continuation *if the trend
holds*; reality can only be lower on average. The comparison between P_F and P_K isolates the error model, because
everything else is built the same way.

## Records

- **Confirmatory set (fresh):** LAWA records of the nine indicators with no value reported as "<" or ">" in
  either window, at least 60 monthly values (half the months) in each window, and fewer than 96 in at least one. Stage 1 required 96
  in both, so none of these was in stage 1. Count before any trend was computed: 481 records at 186 sites. Windows
  and the monthly reduction are as in stage 1.
- **Development set:** the 991 stage-1 records. Results are reported, but the criteria are judged on the
  confirmatory set only.
- **United States:** the 79 stage-1 record-pairs, reported. No criteria; too few records.

## Measures

- **Brier score** of each probability as a forecast of continuation (1 if the window-2 Sen slope has the window-1
  sign, 0 otherwise). Computed over records with a window-1 direction (S ≠ 0) and a non-zero window-2 Sen slope,
  the same records for every forecast. Forecasts compared: P_F; P_K; `fgta_wq`'s C; the Kendall C; and the
  constant 0.5.
- **Reliability:** observed continuation in bins of each forecast (0.5–0.6, 0.6–0.7, 0.7–0.8, 0.8–0.9, 0.9–1.0),
  and the mean forecast against the observed rate.
- **Carry-over:** the slope of the window-2 Sen slopes on the window-1 Sen slopes, observed, against the slope of
  the predicted mean window-2 slope on the window-1 slope, under each model.
- **Persistence only (secondary):** P_F with τ² = 0. Window 2 then depends on window 1 only through the conditioned
  noise.

**Intervals.** 95% intervals by resampling regions (9 North Island regions, 2,000 resamples), paired between
forecasts. Site-resampled intervals are also reported.

## Criteria (confirmatory set)

- **H4 (better than a coin):** P_F has a lower Brier score than 0.5, with a region interval of the difference
  that excludes zero.
- **H5 (better than C):** P_F has a lower Brier score than `fgta_wq`'s C, with a region interval that excludes
  zero.
- **H6 (the error model matters):** P_F has a lower Brier score than P_K, with a region interval that excludes
  zero.

**Expectation, stated before any run:**
- P_F mostly between 0.5 and 0.8, with a mean near 0.6. Stage 1's 64% overall continuation is the reason to
  expect that P_F could beat a coin.
- H5 holds.
- H6 holds: under independence the window-1 slopes look more precise than they are, so P_K shrinks too little and
  is overconfident.
- H4 is uncertain. If the trend-holds assumption is far from the truth, P_F will be too high and may not beat a
  coin. That would be the finding: from one decade of data, no method tested here says more about the next decade's
  direction than a coin.

**Decision.** If H4 and H5 hold on the confirmatory set, P_F may be added to `fgta_wq` as an experimental output,
with this protocol as its evidence and its assumption (the trend holds) stated wherever it is reported. If either
fails, nothing is added and the result is reported.

## Limits, stated in advance

- **The same two decades as stage 1** (2005–2015 and 2015–2025), and the same regions. The confirmatory records are
  different records, not a different period.
- **Plug-in noise parameters.** The β and nugget of the fit are treated as known, as in `fgta_wq.predict`. The
  uncertainty of β is not carried into P_F.
- **τ² is shared by indicator across New Zealand.** A site's own record cannot estimate it.
- **Records without non-detects only.**
