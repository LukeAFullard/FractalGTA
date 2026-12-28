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

## Amendments

**24 December 2026, after approval, before any code or result: definitions for C2.**
- **The full text of Zhang and Ball (2017) was still not obtained.** The link supplied
  (doi:10.1029/2019WR025338) is Zhang and Hirsch (2019), the WRTDS-K paper.
- **Source of the definitions:**
  - the R package `adc` 1.0.0 (Schramm; CRAN), whose description says its algorithms are "described and reviewed in
    Zhang and Ball (2017)";
  - notes from the user that agree with it.
- **Variables used:**
  - LTFA = mean of log10 Q over the trailing year − mean of log10 Q over the whole flow record;
  - MTFA = trailing 30 days − trailing year;
  - STFA = today − trailing 30 days;
  - ADF: exponential smoothing of daily flow, ADF(t) = 0.95 ADF(t−1) + 0.05 Q(t), started at the first day's flow
    (`adc::sdf`, δ = 0.95, from Kuhnert et al. 2012). Its natural log is used.
- **The model:** Zhang and Ball's modified WRTDS adds the variable as a sixth regression term, and keeps WRTDS's
  weights in time, flow and season. It is run in WRTDSplus's four-dimensional code with the window in Z set so wide
  (10^6) that every weight in Z is 1. That makes it the six-term regression with WRTDS's three weights.
- **What is still unknown:** δ = 0.95 and the log transform are taken from `adc` and the user's notes, not the
  paper. C2 is labelled "Zhang–Ball ADF (definition from `adc`)" in every result.
- **The flow anomalies for C1 and C1b** come from WRTDSplus's own route, `waterData::compAnom(which = 1)`. If
  `waterData` cannot be installed, they come from `adc::fa` with the definitions above, and this is stated.

**24 December 2026, before any result of study 1 or 2 (only timings seen).**
- **E2 comes from published code, not code written here.** Pyleoclim 1.3.1 (Khider et al., open source) contains a
  translation of Kirchner's C code for the weighted wavelet spectrum of Kirchner and Neal (2013), and the Kirchner
  (2005) aliasing filter. E2 is `pyleoclim.utils.spectral.wwz_psd(anti_alias=True, avgs=2)` with the package's
  defaults for spectral scaling (decay constant c = 0.001, log-spaced frequencies), then `beta_estimation` over all
  frequencies. The reproduction gate still applies.
- **The gate's targets,** read from Figs. 6 and 8 of Zhang, Harman and Kirchner (2018): C2's bias at β = 1.
  - μ = 1, at λ = 0.01, 0.1, 1 and 10: +0.37, +0.18, −0.07, −0.09;
  - μ = 14, at the same λ: +0.59, +0.41, −0.38, −0.37;
  - reading precision about ±0.02.
- **E3 is CARFIMA(1, H, 0).** The `carfima` package requires at least one autoregressive term (p = 1 or 2), so the
  CARFIMA(0, H, 0) of the protocol cannot be fitted. CARFIMA(1, H, 0) is the simplest model it fits, and β = 2H − 1
  is its low-frequency slope.
- **E3's scope:**
  - It does not estimate a nugget.
  - One fit takes about 2 minutes at 300 samples, and the time grows faster than the number of samples. So E3 runs
    on S2 (about 175 samples) in the cells with β < 1, and on R. It does not run on S1 (600–4,600 samples), where
    100 replicates per cell would take hundreds of CPU-hours.
- **QWTREND (C3) is not run.** Wine 9.0 (Ubuntu) aborts in its loader before running any Windows code in this
  container, even for `wine cmd /c echo`, with both 32-bit and 64-bit Wine. QWTREND's maximum likelihood program is
  a 32-bit Windows executable, so the gate could not be attempted. C3 stays untested until it can be run on Windows.

**25 December 2026, before the sensor records were read for study 1: details of design R.**
- **Sites:** the 18 arena C sites whose first and last complete water years span at least 8 years (`span_years`
  ≥ 8). The window runs from their first to their last complete water year.
- **Residuals:** log10 of daily mean nitrate, after an ordinary least squares fit over the window of intercept,
  annual and semi-annual harmonics, ln Q and (ln Q)².
- **Reference β:** gaps in the daily residuals of up to 30 days are filled by linear interpolation; longer gaps are
  cut, and the longest piece is kept. On that piece, Whittle's likelihood for a power law c f^−β is fitted to the
  periodogram at periods of 60 days and longer.
- **Subsamples:** the residuals on the days of each design, without interpolation:
  - weekly: Tuesdays and Thursdays, 2 replicates;
  - monthly: days 5, 12, 19 and 26, 4 replicates;
  - irregular: gaps 1 + NB(μ = 14, λ = 1), 4 replicates.
- **Estimators:** E1 (intercept-only mean), E2, E4 and E3.

**25 December 2026, after the E2 gate and before any other result of study 1 was looked at.**
- **The gate failed in the unexpected direction.** Pyleoclim's estimator was nearly unbiased at β = 1 in all 8 gap
  scenarios (bias −0.20 to −0.01). The published C2 had biases from −0.38 to +0.59. So Pyleoclim's version does not
  reproduce the published method, but on this evidence it is less biased, not a weakened copy
  (`gate_output.txt`). Some fits failed: 6, 9 and 3 of 100 in three of the mean-gap-15 scenarios.
- **E2 stays in, and counts in the verdict.** The protocol's rule would drop a competitor that fails its gate. That
  rule exists to stop a weakened copy being compared, and dropping a version that looks stronger would favour
  `fgta_wq`. So E2 is kept, labelled "Pyleoclim WWZ (did not reproduce the published C2)", and counted as a
  competitor in the study 1 verdict. That makes the verdict harder for `fgta_wq`, not easier.
- **A check of the S1 simulator:** E4 is the same method as the published C1a, so E4's bias in S1 is compared with
  their Figs. 6d and 8d. If E4 matches, the simulator is faithful and the E2 difference lies in the estimator's
  settings.
- **E1 on S1 is reduced because of its cost.**
  - One E1 fit takes over 15 minutes at about 4,600 samples (μ = 1) and about 2.5 minutes at about 640 samples
    (μ = 14).
  - So E1 runs on S1 only at μ = 14, with 10 replicates per cell (360 series). It does not run at μ = 1.
  - E2 and E4 run on all of S1 at 100 replicates. S1 still has no verdict.

**25 December 2026, before any study 2 result: scale.**
- **The pilot was stopped after one dataset.** A_G1_T000_0 took 5,073 s for C1, against 501 s for WRTDS on the same
  dataset: 10 times as long, over the 4× threshold. Each further pilot dataset would have taken about 1.5 hours,
  and the decision was already clear. The pilot's result was deleted unread.
- **Why it is slow:** every bootstrap replicate of `runPairsBoot4D` re-estimates two surfaces at 15 levels of Z. One
  four-dimensional model fit takes about 11 minutes.
- **The reduced scale applies:**
  - arena A: draw 0 of every template and generator (600 datasets);
  - arena B: linear changes of both signs (240), plus each record unchanged (120), which the size error needs.
  - That is 960 trend tests.
- **The user chose to run this whole reduced scale.** About 2,100 processor-hours across arenas A–D, split across
  helper machines.
- **Arena C on the helper machines:** the helper re-downloads the sensor records with the head-to-head's query, for
  the sites in `arena_c_sites.csv`. It runs the 108 runs in `arena_c_runs.csv` (the head-to-head runs that every
  method completed). Each run records its number of grab samples and their sum. A run whose fingerprint differs from
  `arena_c_runs.csv` (a revised USGS record) is listed, and scored against the head-to-head's truth all the same.

**25 December 2026, before any study 2 result: the secondary model, failures, and where each arena runs.**
- **The secondary model,** `fgta_wq` with the long-term flow anomaly in place of its storage terms, is run on arenas A
  and B (the reduced datasets).
  - It is site_report's flow- and storage-adjusted test with the two storage columns replaced by LTFA. Everything
    else is the same: the data, the limits, B = 499 and the seed.
  - Check: with the storage columns put back, the code reproduces the head-to-head's storage-adjusted result.
  - The secondary model is not run in arenas C and D.
- **Reproducibility across machines.**
  - On an uncensored dataset the check matched to the 16th digit.
  - On a dataset with non-detects (5 of 122), rerunning the head-to-head's own code today gives p = 0.518, against the
    stored 0.506. The censored-data bootstrap amplifies floating-point differences between machines.
  - The gap is within the bootstrap's Monte Carlo error (±0.022 at B = 499). It is reported, and the stored
    head-to-head results are used unchanged.
- **Failed fits.** As in the head-to-head, a template on which a method fails is dropped for every method, and the
  failures are listed.
  - In arena D a template's cross-validation fails if any fold fails. Each competitor's fit is tried twice.
  - WRTDSplus, like EGRET, stops when a fold leaves at most 100 training samples or at most 50 uncensored ones. So
    a template where any fold does that is not run: it would fail for certain. This rule picks 33 templates, all
    among the 36 that WRTDS failed on in the head-to-head.
  - In arenas A and B a test is tried three times.
- **Where each arena runs:**
  - arenas A and B: 10 helper machines;
  - arena D: 8 helper machines;
  - arena C and the secondary model: the coordinating machine;
  - study 1: the coordinating machine.
  - At most 8 helpers run at once (a session limit), so the work runs in two waves.
- **T020's arena A datasets are dropped for every method.**
  - The helpers' dataset checksums differed from the head-to-head's. Per-template hashes and numeric fingerprints
    traced every difference to one template, T020.
  - T020's raw inputs, its WRTDS truth fit and its arena B datasets match on every machine. But its 15 arena A
    datasets differ slightly between machines (sums about 0.01% apart), so their generation is not reproducible
    there.
  - C1's tests on them would run on different data from the head-to-head's `fgta_wq` and WRTDS tests, and the
    comparison would not be paired. The 5 T020 arena A tests in the reduced set are run and reported, but scored
    for no method.
  - Every other dataset is identical across machines.

**25 December 2026, before any study 1 result was read: scoring details.**
- **The verdict's "best competitor":** each competitor is compared with E1 on the verdict cells it is scored on.
  E3 covers only β = 0.5 and 0.75 of the verdict range.
  - E1 holds up if, for every competitor, E1's median RMSE over that competitor's cells is no more than 10% above
    the competitor's.
- **The simulator check reads C1a's published bias at β = 1 off Figs. 6d and 8d:**

  | μ | λ = 0.01 | λ = 0.1 | λ = 1 | λ = 10 |
  | :--- | :--- | :--- | :--- | :--- |
  | 1 | 0.00 | −0.15 | −0.55 | −0.70 |
  | 14 | +0.05 | −0.25 | −0.90 | −1.00 |

  These are read by eye, to about ±0.05.
- **R:** bias, SD and RMSE of the subsample β against the reference, per design. Replicate agreement is the median,
  over sites, of the SD of β across replicates of one design.

**25 December 2026, before any arena C result was read: runs where LTFA cannot be defined.**
- **What happened:** C1 failed on the weekly runs at three sites (03216070, 03275500 and 03353420): 6 of 108 runs.
- **Why:** LTFA (and MTFA, which is computed against the same one-year mean) uses a one-year moving window of daily
  flow. These gauges' flow records start less than a year before the design window, so the antecedent variable is
  missing for the first months. WRTDSplus stops when Z is missing.
- **Rule applied:** the protocol's paired-failure rule. These runs are dropped for every method and listed. Nothing
  is changed to make them run, because the variable is undefined there.

**25 December 2026, before any arena A or B result for C1 was read: scoring of the secondary model.** In arenas A and
B the secondary model gets the same rows as the other tests: rejection under G1–G5, its equal-false-positive α under
G4, and detection and size error on the linear changes. It is reported without a verdict. A dataset where it fails is
dropped for every method, as for any other method.

**26 December 2026, before any study 1 result was read: E3 is not reproducible run to run.**
- **What happened:** the S2 CARFIMA fits ran as several copies sharing one output (to use all cores). Where two copies
  reached the same series at once, it was fitted twice: 8 series. On those 8, the two β estimates differ by up to
  0.09.
- **Why:** `carfima`'s maximum-likelihood method searches with `DEoptim`, a randomized global optimizer, limited to
  15 iterations by the package's default, and our script sets no seed. Each fit is one draw of that search.
- **Rule applied:** the one the script stated before any value was seen: the first row of a series is scored.
  E3 is used as the package ships it; its optimizer noise is part of what a user would get.
- **Reported:** this note, and the verdict recomputed with the second fit for the 8 repeated series, as a check that
  the choice of row does not change the verdict.

**26 December 2026, after the first S2 scoring was read: the paired rule in study 1.**
- **What happened:** the study 1 scoring code scored each estimator on its own successful fits. The protocol's
  general rule ("a dataset where any method fails is dropped for all methods") was not applied. This was noticed
  after the first S2 output had been read. E2 failed on 756 of 2,160 S2 series, all on 42 of the 120 templates.
- **Correction:** the scoring now applies the protocol's rule. Both versions are reported in `study1_scores.txt`.
  The verdict is the same in both, with medians that differ by at most 0.02.
- **Why E2 fails:** Pyleoclim's anti-aliasing step (Kirchner 2005, part of the published method) returns NaN at
  nearly every frequency for records with dense, mixed gaps (on template T002, 1 of 53 frequencies is left), so
  `beta_estimation` has nothing to fit. Monthly records are unaffected. This is a property of the method as
  implemented, not of our wrapper: with `anti_alias=False` all frequencies are returned.
- **In R** the paired rule removes every monthly subsample, because E2 fails on all of them. The unpaired table is
  reported alongside it.

**26 December 2026, logistics:** with study 1 finished, trend shard 9 of 10 runs on the coordinating machine instead of
a helper (same code, datasets and seeds; this machine built the head-to-head datasets). Its helper session was never
started and is closed.

**26 December 2026, during study 2, from failure names only (no result read): the expected failures.**
- **Failures in arenas A and B so far are the head-to-head's known ones** ([HEAD_TO_HEAD_PROTOCOL.md](../wrtds/HEAD_TO_HEAD_PROTOCOL.md),
  Amendments), and are dropped for both methods as there:
  - T005: every arena A and B dataset (8 here), because the record has no sample in water year 2012 and
    `runPairsSetup` stops with "year2 is outside the Sample range". The same is expected for T028.
  - A_G4_T073_0, B_linear_m_T073 and B_linear_m_T070: fewer uncensored samples than the minimum of 50. The same is
    expected for B_linear_m_T059.
- **Any other failure** will be listed here by name before scoring.
- **Logistics:** the coordinating machine's worker process restarted once (14:06 UTC), stopping shard 9's four
  running tests. Nothing had been written for them; the shard resumed with the same code and seeds and re-ran them.
- **Transfer of arena D results (logistics, decided before any arena D result was read).** The full held-out
  prediction files from the helper machines are too large to relay. Each helper instead sends the per-template table
  that `antecedent.py cv_summary` makes: held-out uncensored sample count and RMSE in log10, per template, fold scheme
  and competitor. `antecedent.py score_cv_summary` then scores arena D exactly as `score_cv` does: fgta_wq's RMSE is
  computed here on the uncensored held-out samples, and a template is scored only if each competitor's sample count
  equals fgta_wq's in both fold schemes; otherwise it is listed and dropped. On made-up prediction files (not study
  data) the two scoring routes printed identical output.

**27 December 2026, during study 2, from counts, failure names and checksums only (no result read): arena D
completeness and a second restart.**
- **Logistics:** the coordinating machine's worker process restarted again (about 04:20 UTC), stopping trend shard 9
  at 66 of 96 datasets with four tests running. Nothing had been written for them; the shard resumed at 04:26 with the
  same code and seeds and re-ran them. Two helper machines restarted at about the same time (trend shard 8 and
  prediction shard 1) and resumed the same way from what they had written.
- **Arena D is complete.** Of the 120 templates:
  - 33 were never run, because the script's existing rule (written before the runs) finds that a fold leaves
    WRTDSplus at most 100 training samples or at most 50 uncensored ones, so it would stop for certain: T000, T007,
    T010, T012, T015, T020, T021, T023, T024, T029, T030, T033, T037, T039, T046, T048, T062, T063, T067, T076, T079,
    T086, T088, T089, T093, T097, T102, T106, T109, T111, T112, T116, T117. Recomputing the rule here from the
    templates gives exactly this list.
  - 3 were given up for all three competitors after each fit failed twice (the script's rule): T014, T072, T085.
  - 84 have all three competitor fits and go to scoring. Both groups above are dropped for both methods. Any
    template that `score_cv_summary` drops because a competitor's held-out count differs from fgta_wq's will be
    listed by name with the results.
- **Transfer checks:** several helper summaries arrived with copying errors. Only versions whose whole-file sha256
  matched the one the helper computed were used. The shard 1 summary matched after one stray character was removed
  from one base64 line (the only single-character deletion that decodes and matches).
- **Arenas A and B are complete** (960 of 960 datasets). The 20 failures are exactly those expected above:
  T005 and T028 (8 each, no sample in water year 2012) and A_G4_T073_0, B_linear_m_T073, B_linear_m_T070 and
  B_linear_m_T059 (fewer than 50 uncensored samples). There is no other failure. B_linear_m_T059 was given its second
  and third attempts in a separate run of the same command after shard 9 finished, as the run script does for every
  shard. Arena C (sensor loads) has every run present.

**27 December 2026, after study 2 was reported and before QWTREND was run anywhere: the C3 gate on Windows.**
- **Where it runs:** a GitHub Actions Windows runner (`windows-latest`, 64-bit R from CRAN), started by
  `.github/workflows/qwtrend.yml`. The QWTREND package is downloaded there from the USGS (OFR 2020-1014,
  `QWTREND2018V4.zip`, sha256 `4ed1ddd70905cfb4e1db9ad76031bad5cf1526d4667279cde5c043bb5af19488`) and not committed.
  The script is `qwtrend_gate.R`.
- **What is run:** Example 1 of the report, as `StartQWTrendV4.R` gives it: `prepQWdata` on the Fargo practice data
  for 1970–2017, then `runQWmodel` for npnN with no trend, with `monxx="1975x2015"` and with
  `monxx=c("1985x2000","2000x2015")`, all with `fullout=F`. The package's own note says that reproducing the printed
  values needs `prepQWdataV4old.txt` (the 2023 file changes some values slightly), so the gate uses it.
- **Targets** (report figure 11B):

  | Model | −2lnLik | Trend | CV(log) | SE(log) | Pvalue |
  | :--- | :---: | :--- | :---: | :---: | :---: |
  | no trend | −478.35 | | | | |
  | one trend | −480.5 | m1975x2015 | 0.1300 | 0.0845 | 0.15228 |
  | two trends | −483.33 | m1985x2000 | 0.1814 | 0.0782 | 0.03867 |
  | | | m2000x2015 | −0.0938 | 0.0855 | 0.29454 |

- **Pass:** all 15 values agree after rounding to the printed digits, with at most one unit of difference in the last
  printed digit (the same compiled program on another processor and R version can differ in the last bit). Both
  converge (ecode 1 or 2). Anything else fails, and C3 stays "not run", with the reason stated.
- **Also reported, without a criterion:** the same three models with the 2023 file `prepQWdataV4.txt`, which is the
  file the package says to use for new data and which any later QWTREND run here would use.
- **If the gate passes,** running C3 in arenas A, B and D needs its own amendment (data transfer to the runner,
  the PARMA model rule, run time) before any of those runs.

**27 December 2026, result of the C3 gate (recorded as soon as it was read).**
- **QWTREND runs on the Windows runner.** Its fitting program finished normally for all six fits. Two faults in
  `qwtrend_gate.R` were fixed before any value was read: it now records the program's output, and it reads −2lnLik
  and ecode from the package's output file, because the package deletes its temporary files after each fit.
- **With `prepQWdataV4old.txt` the gate fails by its rule, narrowly.** 13 of the 15 values agree within one unit of
  the last printed digit; 12 of them exactly. The three −2lnLik values, all three ecodes and every coefficient
  agree exactly. The differences are in the two-trend model:

  | Value | Printed | Windows runner | Units of the last digit |
  | :--- | :---: | :---: | :---: |
  | m1985x2000 SE(log) | 0.0782 | 0.0781 | 1 (allowed) |
  | m1985x2000 Pvalue | 0.03867 | 0.03865 | 2 |
  | m2000x2015 Pvalue | 0.29454 | 0.29444 | 10 |

  A p-value magnifies tiny differences in the SE: 0.29444 against 0.29454 corresponds to a difference in SE of
  about 0.00002, below the printed digits. So the two-trend fit's curvature differs in about the fifth significant
  digit, while its likelihood and coefficients agree to every printed digit. This explanation was worked out after
  the result. It does not change the verdict: by the rule fixed beforehand, the gate fails.
- **Reported only, with `prepQWdataV4.txt`:** −2lnLik −571.90, −577.75 and −581.94; m1975x2015 0.1947 (p 0.028);
  m1985x2000 0.2379 (p 0.006); m2000x2015 −0.0819 (p 0.334). As the package's note says, the 2023 file changes the
  data and the results.
- **C3's status is not changed here.** Whether a failure of this size should stop C3 is a judgement made after
  seeing the result, so it is left to the project owner and disclosed whichever way it goes.

**27 December 2026, after the gate result and before any QWTREND run on study data: C3 accepted, and how it runs.**
- **Decision, disclosed:** the project owner accepted the gate result as a reproduction within numerical noise, after
  seeing it. By the rule fixed beforehand the gate failed, and every report of C3 says so.
- **Software:** R–QWTREND 2018 V4 (`runQWmodelV4.txt`, and `prepQWdataV4.txt`, the 2023 file the package says to use
  for new data) with its Fortran program, on GitHub's `windows-latest` runners, R release and `truncnorm` from CRAN.
- **Inputs, rebuilt and checked before anything runs.** A GitHub `ubuntu-24.04` runner, in an `ubuntu:24.04`
  container with the same R (4.3.3, reference BLAS), EGRET 3.0.12 and Python packages (numpy 2.5.5, pandas 3.0.5,
  scipy 1.18.1) as the machine that made the datasets, rebuilds them from the public sources with
  `head_to_head.py fetch`, `rebuild`, `truth` and `make`, and `prediction_fresh.py prep`. `qwtrend_inputs.py` then
  writes QWTREND's input files. Each file's sha256 is compared with the manifest computed here before the run
  (`qwtrend_inputs_manifest.csv`; combined sha256 without T020's arena A datasets
  `85e63cc193e077c1febd58b34bcddc2fbf5b7befcc966b45881c6eb70572081d`). A template any of whose files differ is run
  but scored for no method in the C3 comparison, and is listed. If more than 12 templates differ, nothing is scored
  and the transfer is revisited.
- **Arenas A and B** (the reduced set of study 2: 960 datasets):
  - QWdata: the dataset's samples, remark `S<` if censored, else `S=`. DDdata: the head-to-head's NWIS daily
    discharge for calendar years 1991–2012. It ends on 30 September 2012; the package fills the last three months by
    its own rule, and no sample falls there. `prepQWdata(QWdata, DDdata, 1991, 2012)`; 1991 is the lead-in year for
    the flow anomalies that the package asks for.
  - Two fits with `fullout=F`: no trend, and one monotonic trend over the record's water years,
    `monxx="1992.75x2012.75"`.
  - PARMA model, the package's rule: `modnum` 3; if either fit returns ecode 3 or 4, both are refitted with 2, then 1.
    If none converges, or the package stops (for example, its minimum data requirements), the dataset fails.
  - **Test:** the package's generalised likelihood ratio test, p = 1 − F(χ²₁) of the difference in −2lnLik
    (report eq. 17). A negative difference gives p = 1 and is counted. The package's Wald p-value is recorded but not
    used.
  - **Size** (linear changes): the change between the mid-points of water years 1993 and 2012 implied by the fitted
    trend, (c_changed − c_unchanged) × ln 10 × [m(2012.25) − m(1993.25)], where c is the trend's CV(log) and m the
    package's monotonic trend function (the bracket is 0.99631). This matches what WRTDS's and `fgta_wq`'s size
    estimates measure.
  - Scoring: the head-to-head rules, on the datasets where QWTREND, WRTDS and both `fgta_wq` models ran. A QWTREND
    failure drops the dataset for every method in this comparison only.
- **Arena D** (all 120 templates, both fold schemes, 5 folds): each fold's training samples go through `prepQWdata`
  and the trend fit, with the same rule for `modnum`. The prediction for a held-out sample is the fitted mean of its
  five-day period, frv0 + seas + tnd from the program's output (log10). That is the mean model without the PARMA
  filter, as WRTDSplus was scored with its mean model. A template counts only if all 10 fits succeed. Skill against
  `fgta_wq` (storage and kriged residual) as in `score_cv`.
- **Check of the prediction formula before study data:** on the practice data (Fargo, npnN, no trend), observed minus
  fitted, over the observed samples, must average within ±0.05 log10. Otherwise the run stops for investigation.
- **Logistics:** `.github/workflows/qwtrend-arenas.yml`. The Windows jobs run in shards; a fit that crashes is retried
  once. The results (one row per test, and per held-out sample) are committed to this branch by the workflow as
  `qwtrend_trend_rows.csv` and `qwtrend_cv_rows.csv`, and scored here.
- **Limits, stated now:**
  - The report's analyst removes outliers by hand and chooses piecewise trends from plots. An automatic run can do
    neither, so C3 is QWTREND as it can be applied without judgement: one monotonic trend, no editing.
  - QWTREND keeps at most one sample in each five-day period (its design). The other methods see every sample.
- **Verdicts:** the rules above, unchanged. Where QWTREND wins, the README says so.

**27 December 2026, after study 1 was scored and reported, before any code for it: E5, the Haar structure function,
added to study 1.**
- **Why, disclosed:** the literature search missed Haar fluctuation analysis (Lovejoy and Schertzer 2012), a
  standard estimator of scaling from irregular series, including palaeoclimate records (Lovejoy 2015; Hébert,
  Rehfeld and Laepple 2021). The project owner asked for it after study 1 had been reported. Adding a competitor can
  only make E1's verdict harder.
- **E5, written here from the published definition:**
  - For a scale Δ (days), every sample time tᵢ with tᵢ + Δ inside the record starts a window. The Haar fluctuation
    is the mean of the samples in [tᵢ + Δ/2, tᵢ + Δ) minus the mean of those in [tᵢ, tᵢ + Δ/2). A window with no
    sample in either half is skipped.
  - S(Δ) is the root mean square of the fluctuations at that scale.
  - 20 scales, evenly spaced in log Δ, from twice the mean sampling interval to a third of the record's span. Scales
    with fewer than 10 fluctuations are dropped; fewer than 5 scales left is a failure.
  - H is the least-squares slope of log S(Δ) on log Δ, and β = 1 + 2H (second-order structure function, no
    intermittency correction). Haar fluctuations are defined for −1 < H < 1, so β from −1 to 3, which covers every
    cell of study 1.
- **Gate, run before E5 sees any other series:** on regularly sampled daily noise from the study's own generator
  (9,125 days, no gaps), with β = 0.5, 1, 1.5 and 2 and 100 replicates each, E5's mean bias must be within ±0.15 at
  every β. On regular series Haar fluctuations are known to recover the exponent (Lovejoy and Schertzer 2012), so
  this checks the implementation. If it fails, E5 is "not reproduced" and not compared.
- **Runs:** S1, S2 and R, on exactly the same series as E1–E4 (the same seeds and sample days, regenerated). E5's
  results go in separate files; the earlier ones are not touched.
- **Scoring:** as for study 1. The paired rule is extended to E5: if E5 fails on any series, that series is dropped for
  every estimator, the tables are reprinted on the reduced set, and both versions are reported. In S2, E5 is one more
  competitor in the verdict: E1 holds up against it if E1's median RMSE over the verdict cells is no more than 10%
  above E5's. If E1 does not hold up, the README and methods say so. S1 and R are reported per cell, without a verdict.

**27 December 2026, E5 results (recorded as soon as they were read; `study1_haar_scores.txt`, `study1_e5_rows.csv`).**
- **Gate passed:** mean bias −0.02 to −0.06 at β = 0.5–2 on regular daily noise.
- **S2 verdict: E1 holds up against E5.** Median RMSE over the verdict cells: E1 0.235, E5 0.527 (ratio 0.45;
  unpaired 0.233 against 0.513). E5 failed on no S2 or R series, so the earlier tables are unchanged.
- **S1:** E5 failed on 3 of 7,200 series (fewer than 5 usable scales), so the paired set drops 136 series instead of
  133; both versions are kept. Where E1 ran (mean gap 15 days), E1 is at least as accurate as E5 in every cell
  but one: white noise (β = 0) with λ = 10, where E5's RMSE is 0.09 against E1's 0.12.
- **R:** on weekly and irregular subsamples E5 is more accurate than E1 (RMSE 0.24 against 0.49, and 0.34 against
  0.47); on monthly subsamples E1 is (0.26 against 0.50). This is the same pattern as for E2–E4.

**27 December 2026, after the E5 results, before running the authors' code: E5-RS, Hébert's own implementation.**
- **Why, disclosed:** while checking references for the write-up I found that Hébert, Rehfeld and Laepple (2021)
  publish their code (RScaling v1.0.0, Zenodo, doi:10.5281/zenodo.5037581). The study's rule prefers authors' code
  where it exists. E5 was written from the published definition and differs from theirs in three choices:
  overlapping windows (theirs do not overlap), q = 2 (theirs q = 1, a calibrated mean absolute fluctuation) and an
  OLS fit (theirs a Gamma GLM with log link). The scale range is the same.
- **E5-RS:** RScaling's `Haar(z, scales = c(0.5, 1))` and `Fit(…, fit = "glm", scales = c(2 × mean sampling interval,
  span / 3))`, as in the paper's `demo/ComputeHResults.R`; β = 1 + 2H. The package code is not changed; it is sourced
  in R from the downloaded archive (md5 9167857a6e5fcc1d5fb1ec9b8472f4b2).
- **Runs and scoring:** the same gate (it must pass to be compared), then S2, R and S1 on the same series, scored as
  E5. Both E5 and E5-RS are reported. E1 holds up in S2 only if it holds up against each of them. If E5-RS fails on
  a series, that series is dropped for every estimator in its table.

**27 December 2026, E5-RS results for the gate, S2 and R (recorded as read; S1 still running).**
- **Gate passed:** mean bias +0.002 to −0.024 at β = 0.5–2.
- **S2 verdict: E1 holds up against E5-RS.** Median RMSE over the verdict cells: E1 0.235, E5-RS 0.543 (ratio
  0.43; unpaired 0.233 against 0.526). E5-RS failed on no S2 or R series. Its biases are within 0.04 of E5's in
  every S2 cell.
- **R:** E5-RS RMSE 0.24 weekly, 0.32 irregular and 0.47 monthly (E5: 0.24, 0.34, 0.50).
- The authors' code and the implementation written here agree, so the E5 results above stand.

**27 December 2026, after the first C3 arenas run, before any QWTREND fit on study data: two failures, and what is done
about them.**
- **The run:** the Linux rebuild completed (dataset checksum total fac776e0…, against 705e52ee… on the datasets
  machine). The comparison of QWTREND inputs failed: 146 of 1,201 files differ, in 74 templates. By the rule above,
  more than 12 differing templates means nothing is scored and the transfer is revisited. The Windows shards all
  stopped at the prediction-formula check, so no QWTREND fit was run on study data.
- **The prediction-formula check failed, and the fault is in the check:** −2lnLik −571.90 reproduced, but on the
  uncensored samples mean(observed − fitted) was +0.194 (rule: within ±0.05). The nitrite-plus-nitrate practice
  series has 149 of 482 samples below detection limits, about a fifth of the typical detected value. QWTREND fits
  censored values by maximum likelihood, so its fitted mean lies below the detected samples. The check, as specified,
  could not pass on censored data. The formula itself (frv0 + seas + tnd) is the one QWTREND's own plotting code uses
  for fitted log concentration (`plotQWtrendV4.txt`: `logchat <- tnd1+tnd2+seas`, with tnd1 = frv0).
  - **Revised check:** the same rule on the practice file's other series, total phosphorus, which has no censored
    values (501 samples): prepQWdata(…, 1970, 2017), model 3 with no trend, |mean(observed − fitted)| ≤ 0.05.
- **The input mismatch is diagnosed before anything else is decided.** Per file, the sha256 of the values rounded
  to 12, 9 and 6 significant digits and the sum of each numeric column are compared between the runner's inputs
  (kept from that run) and the datasets machine's (`qwtrend_inputs_fingerprint.csv`). Whether and how the transfer
  rule changes is decided by the project owner after seeing that comparison, and is recorded here.

**27 December 2026, diagnostic results (workflow `qwtrend-diag`, recorded as read; no QWTREND fit on study data yet).**
- **Revised prediction-formula check passed:** total phosphorus, −2lnLik −1102.49, ecode 2, 483 samples,
  mean(observed − fitted) +0.0034 (SD 0.20).
- **Where the inputs differ:** only arena A, generators G3 and G5 (74 of 120 templates each), plus T020 in G1, G2
  and G4. Every arena B file (240 linear, 120 orig), every arena D file and every flow file is identical.
- **By how much:** apart from T020, every file agrees to 9 significant digits; 16 files in 12 templates differ at
  the 12th. T020's arena A files differ at the 6th (column sums up to 2 × 10⁻⁴ apart); T020 arena A is already
  excluded for every method. G3 and G5 both depend on fitted models, so the cause is very likely floating-point
  differences between the two machines' processors.

**28 December 2026, the project owner's decision on the transfer rule (after the diagnostics, before any QWTREND fit
on study data).**
- **Decision, disclosed:** files that agree to 9 significant digits count as identical. The exact-hash rule is
  replaced by this one because the measured differences are floating-point differences between processors, far below
  any measurement precision. The change was made after the mismatch was seen and before QWTREND saw study data.
- **Rule now:** a template is scored only if every one of its input files agrees to 9 significant digits with the
  datasets machine's (`sha_sig9` in the fingerprints); T020 arena A stays excluded for every method. The run below uses
  the inputs of run 52173802081, the ones that were fingerprinted, so that the datasets are not rebuilt a third time.
  Under this rule no template is excluded beyond T020 arena A.

**28 December 2026, E5-RS results for S1 (recorded as read).** E5-RS failed on 1 of 7,200 series, which was already
dropped by the paired rule (136 series dropped, as with E5). Where E1 ran (mean gap 15 days), E1 is at least as
accurate as E5-RS in every cell but one: white noise with λ = 10 (RMSE 0.12 against 0.10), the same cell as for E5.
E5-RS RMSE there ranges 0.10–0.62; with gaps averaging 2 days and β ≥ 1.5 it is 0.07–0.11 (E5 0.08–0.15). E5-RS and
E5 biases differ by at most 0.13 in any S1 cell. Study 1 with E5 and E5-RS is complete.

**28 December 2026, C3 run completeness (run 52195222663; recorded before the results were read).**
- Transfer rule passed (no file outside T020 arena A differs at 9 significant digits); prediction check passed.
- **Arenas A and B:** 960 datasets, 947 fitted. 13 failed: 10 because the fitting program did not finish within the
  600 s timeout on either attempt (all 8 datasets of T031, plus A_G3_T108 and A_G5_T025; the harness then reported
  "arguments imply differing number of rows"), 1 rejected by prepQWdata's minimum-data rule and 2 without convergence
  under models 3, 2 or 1. Model 3 was used for 915 datasets, model 2 for 21 and model 1 for 11.
- **Arena D:** 120 templates, 115 complete: T031 (timeout), T058, T067 and T079 (no convergence in one fold) and
  T089 (prepQWdata's minimum-data rule) are not scored.
- As specified, a dataset or template failing in QWTREND is dropped for every method in the comparison.

**28 December 2026, C3 results (`qwtrend_scores.txt`), against the verdicts fixed beforehand.** 955 datasets after
excluding T020 arena A; 33 dropped for every method because one method failed (13 of them in QWTREND).
- **Calibration:** QWTREND rejects 9.5%, 15.5%, 34.8%, 16.5% and 40.9% of trend-free datasets under G1–G5 at
  α = 0.05: not calibrated. `fgta_wq` (flow and storage) rejects 0.9–5.2%; it is not calibrated by the 3.5–6.5% rule
  either, being conservative under G2 and G4. To reach 5% false positives under G4, QWTREND needs α = 0.013.
- **Power, where QWTREND wins:** at equal false positives QWTREND detects 71.9% of linear changes; `fgta_wq` 62.3%
  (flow and storage; difference −9.6 points, 95% interval −14.9 to −4.4) and 64.5% (flow-adjusted; −7.5, −13.1 to
  −2.2). Both are beyond the 5-point margin: `fgta_wq` is not "at least as powerful" as QWTREND.
- **Size of change:** RMSE of the estimated change 0.289 for QWTREND, 0.094 and 0.075 for `fgta_wq`.
- **Prediction:** `fgta_wq` is better for random folds (median skill +0.18, 95% interval +0.15 to +0.25; more
  accurate in 85% of templates) and whole-year folds (+0.09, +0.04 to +0.11; 70%), on 115 templates.

**28 December 2026, diagnosis of the detection gap (post hoc; `power_gap_diagnosis.py`, outputs
`power_gap_diagnosis.txt` and `power_gap_fp.txt`).** Written after the C3 results were read, at the owner's request.
It re-reads the stored arena rows and fits nothing new; it gives no verdict and changes no method.
- **The choice of G4 for "equal false positives" does not create the gap.** With α set from any one generator, or
  all five pooled, QWTREND detects more linear changes than `fgta_wq` (by 6–25 points; 13 pooled). WRTDS and
  WRTDSplus cannot be compared under G3 and G5: more than 5% of their trend-free p-values sit at the bootstrap's
  floor.
- **Free of α** (area under the ROC curve), `fgta_wq` flow and storage is within 0.02 of QWTREND under G3, G4 and
  G5, and behind under G1 and G2 (0.75–0.77 against 0.81). Under independent and AR(1) noise it reads persistence
  that is not there (median fitted β 0.24 and 0.48), so its null distribution is too wide.
- **The gap is in persistent records.** Where `fgta_wq`'s β on the original record exceeds 1.1 (86 of 228 changes),
  it detects 45–50% against QWTREND's 70%. Below 0.8 it detects 79–83% against 73–74%.
- **On those records, QWTREND's equal-false-positive α gives 39–46% false positives under the long-memory
  generators G3 and G5** (`fgta_wq` at its own, larger α: 9–23%). Its extra detections there cannot be told from
  its false alarms unless the persistence is known.
- **Size of change, corrected reading.** On uncensored records `fgta_wq` and WRTDSplus recover an added linear
  change exactly (both estimates are linear in the data), and QWTREND reports a median 85% of it, consistently:
  its monotonic trend function is curved, so a straight-line change read at the bracket years comes out smaller.
  That is a difference of definition, not of accuracy. On the 74 censored datasets, RMSE is 0.50 for QWTREND,
  0.13–0.17 for `fgta_wq`. The earlier summary ("a quarter to a third of QWTREND's error") is withdrawn.

**28 December 2026, exploratory: long-period β from weekly and fortnightly samples (post hoc;
`haar_weekly_explore.py`, output `haar_weekly_explore.txt`).** At the owner's request, after study 1 had been read:
does Haar, Haar on scales of 60 days and more, Haar with two slopes, or `fgta_wq`'s REML on calendar-month means read
the long-period β better than `fgta_wq`'s REML on the samples? Simulated noises with known long-period slope (single
slopes, and two slopes with breaks of 7–30 days; 10 years, 40 records each), and the 18 study 1 sensor sites.
- **Haar:** in simulation it reads the long-period slope low (bias −0.05 to −0.43) and beats E1 for one noise of
  seven. On the real records it beats E1 weekly (0.24 against 0.49) because its low bias offsets the steep
  short-period part. That is two biases cancelling, not a property to rely on. Fortnightly, it ties E1 (0.35).
- **Haar on long scales only:** no better. **Haar with two slopes:** much worse (RMSE 0.55–0.90); one record's Haar
  curve is too noisy to place a break.
- **REML on monthly means (E1M):** on the real records RMSE 0.24 weekly and 0.28 irregular (E1 0.49 and 0.47); in
  simulation, close to E1 weekly. It needs 3 or more samples in a month, so fortnightly records lose most months
  (RMSE 0.36). This motivates a protocol on fresh records; it is not evidence by itself.
