# Protocol: `fgta_wq` against antecedent-flow WRTDS, QWTREND and other estimators of persistence

Written on 24 December 2026, before any code for this comparison and before any result. Changes after approval are
added at the end with their date and whether any result had been seen.

## Why

Two lines of earlier work overlap with `fgta_wq` and had not been compared with it
([literature review](../../docs/literature_review.md)).
- **Antecedent flow.** Vecchia's flow anomalies, Zhang and Ball (2017), and the USGS packages QWTREND and WRTDSplus
  all use past flow to explain concentration, as `fgta_wq`'s storage terms do. QWTREND also models serial
  correlation, with a short-memory periodic ARMA model.
- **Estimating β from irregular samples.** Zhang, Harman and Kirchner (2018) compared estimators and recommended the
  wavelet method of Kirchner and Neal (2013). CARFIMA (Tsai and Chan 2005) is a maximum likelihood alternative.

The question for each: does `fgta_wq` hold up, on simulated and real records, including unevenly sampled ones?

## Rules carried over from the head-to-head ([HEAD_TO_HEAD_PROTOCOL.md](../wrtds/HEAD_TO_HEAD_PROTOCOL.md))

- **Records:** the same 120 fresh templates, datasets, generators and arenas, so the results join the head-to-head
  directly. None of them was used to develop `fgta_wq`.
- **Paired failures:** a dataset where any method fails is dropped for all methods and listed.
- **Competitors as published:** each competitor runs in its authors' software with their documented settings. Where
  no public code exists, the implementation must first reproduce the authors' published results (gates below). A
  competitor that fails its gate is reported as "not reproduced" and is not compared.
- **No method changes:** nothing in `fgta_wq` changes because of these results. A change would need its own protocol
  and a test on fresh data.

## Study 1: estimating β from irregular samples

**Estimators.**

| | Estimator | Software |
| :--- | :--- | :--- |
| E1 | `fgta_wq` REML, 1/f^β + nugget, intercept-only mean | this package |
| E2 | Kirchner and Neal (2013): Foster's weighted wavelet spectrum with Kirchner's (2005) aliasing filter | written here, from the published descriptions; Foster's transform from the public `libwwz` |
| E3 | CARFIMA(0, H, 0) maximum likelihood, β = 2H − 1 | R package `carfima` |
| E4 | Lomb–Scargle periodogram slope (C1a of Zhang, Harman and Kirchner) | `astropy` or `scipy` |

- **E3's range:** CARFIMA's stationary range is 0.5 < H < 1, so it covers β between 0 and 1 only. It is scored on
  those cells only.
- **Gate for E2:** E2 must reproduce Zhang, Harman and Kirchner's published bias for their method C2, within 0.05
  in β, in at least 6 of their 8 gap scenarios at β = 1 (read from their Fig. 6). Otherwise it is "not reproduced".
  The gate is run before E2 sees any other data.

**S1, their design.** This reproduces the simulations of Zhang, Harman and Kirchner (2018):
- fractional noise by inverse Fourier filtering, with β from 0 to 2 in steps of 0.25;
- 9,125 daily values;
- gaps drawn from a negative binomial distribution, with mean μ of 1 or 14 and shape λ of 0.01, 0.1, 1 or 10;
- 100 replicates per cell.

This is their home ground, and E1 is scored there too.

**S2, the water-quality design.** This is closer to grab-sample records:
- the real sample dates of the 120 templates (median 175 samples over 20 years);
- noise of daily 1/f^β plus a nugget, with β from 0.25 to 1.5 in steps of 0.25 and the nugget at 0%, 25% or 50% of
  the sample variance;
- one draw per template and cell: 120 × 6 × 3 = 2,160 series.

**R, real records.** The USGS daily sensor nitrate records of arena C with at least 8 years (18 sites).
- **Reference β:** fitted to each complete daily record's residuals (after season and flow) by Whittle's method,
  over periods of 60 days and longer. This avoids the storm-scale part of the spectrum (validation §19).
- **Subsamples:**
  - weekly and monthly fixed designs, with 2 and 4 replicates as in arena C;
  - irregular designs with negative-binomial gaps (μ = 14, λ = 1, the Chesapeake pattern Zhang, Harman and Kirchner
    report).
- **Scored:**
  - each estimator's subsample β against the reference;
  - the agreement between replicates of the same design.

**Scoring.** For each cell: bias, standard deviation and RMSE of β.

**Verdict, fixed now.**
- **E1 holds up** if, in S2 with a nugget of 25% or 50% and β from 0.5 to 1.5, its median RMSE over those cells is no
  more than 10% (relative) above the best competitor's.
- **Otherwise** the README and methods say which estimator is better, and where.
- **S1 and R** are reported per cell, without a verdict. S1 is not the use `fgta_wq` is built for, and R has 18 sites
  and a reference that is itself an estimate.

## Study 2: antecedent-flow competitors

**Competitors.**

| | Model | Software and settings |
| :--- | :--- | :--- |
| C1 | WRTDSplus, four-dimensional, with Z = long-term flow anomaly | WRTDSplus 1.0.0 (USGS) on EGRET 3.0.12. Z from `waterData::compAnom`. `windowZ` = 3 SD of Z and `nVectorZ` = 15, as in the package's flow-anomaly vignette. National windows otherwise. Trend test `runPairsBoot4D` (100 replicates, 200-day blocks) |
| C1b | the same, with Z = mid-term flow anomaly | prediction and loads only |
| C2 | Zhang and Ball (2017) average discounted flow, as Z in WRTDSplus | only if the full text of the paper can be obtained, to take the variable's definition from it. Otherwise not tested, and stated |
| C3 | QWTREND | R–QWTREND 1.2 (USGS; its maximum likelihood fit is a Windows Fortran program), run under Wine. Default flow-anomaly terms and the PARMA model chosen by the package's rule; trend p-value from its likelihood-ratio test |

- **Gate for C3:** QWTREND under Wine must reproduce the trend results that the report prints for its practice
  dataset (RRFargoQWP), to the printed precision. Otherwise C3 is "not run", and the reason is stated. QWTREND is not
  rewritten here.
- **The comparison model:** `fgta_wq` `site_report` defaults, flow- and storage-adjusted, as in the head-to-head.
- **Secondary:** `fgta_wq` with the long-term flow anomaly in place of its storage terms. This shows whether the two
  kinds of antecedent-flow variable differ.

**Arenas,** as defined in the head-to-head:
- **A, no trend:** rejection at α = 0.05 under G1–G5, for C1 and C3.
- **B, known changes:** linear, step and late changes, both signs. Detection at the stated α and at equal false
  positives (G4); size error.
- **C, annual nitrate loads against sensor truth:** C1, C1b and C2. QWTREND does not estimate loads.
- **D, held-out prediction:** random and whole-year folds, for C1, C1b, C2 and C3.

**Scale.** The four-dimensional bootstrap is slower than WRTDS's. A timing pilot on 3 templates (timings only;
results deleted unread) sets the scale.
- If C1's bootstrap costs more than 4 times WRTDS's, arena A uses 1 draw per template and generator (600 datasets;
  95% interval about ±3.5 points at 5%), and arena B uses linear changes only.
- Otherwise the full head-to-head scale is used.
- The work is split across machines as in the head-to-head, with the same checksum rule.

**Verdicts, fixed now.**
- **Trend test:** the head-to-head criteria.
  - A competitor is calibrated if it rejects 3.5–6.5% under every generator.
  - `fgta_wq` is "at least as powerful" if its detection of linear changes at equal false positives is no more than 5
    points below the competitor's.
- **Prediction:** paired skill of `fgta_wq` (storage + kriged residual) against each competitor, with intervals that
  resample records. Reported as better, worse or not resolved.
- **Loads:** the head-to-head rule.
  - The 95% interval of the paired ratio of median absolute errors decides: within 0.9–1.1 is "as accurate"; wholly
    below or above is "more" or "less accurate".
- **Where a competitor wins, the README says so.**

## Limits, stated now

- **E2 is written here,** because no public code was found. The reproduction gate guards against an unfaithful
  version, but it cannot rule one out.
- **QWTREND under Wine** may not run. If it does not, the closest USGS relative stays untested, and this is said.
- **The reference β in study 1's real records is an estimate.**
- **Machine-learning predictors are not tested.** They give no trend test, and the 2026 WRTDS review finds their
  advantage mostly where many covariates are available.
