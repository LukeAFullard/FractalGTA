# Validation notebooks

Every validation study, rerun from notebooks that a reviewer can open in Google Colab, read and rerun. The rules
(fixed code, frozen inputs, unchanged pass criteria, a record of every run) are in [PROTOCOL.md](PROTOCOL.md).

## How to run one

1. Open the notebook in Colab: File > Open notebook > GitHub, `LukeAFullard/FractalGTA`.
2. Choose a CPU runtime and run all. The notebook installs the code at its `REF`, mounts Google Drive and writes to
   `MyDrive/FractalGTA_validation/`.
3. Run a study's data notebook (`01_data/`) before its method notebooks, and its comparison notebook
   (`90_compare/`) last.
4. If the runtime disconnects, run all again: finished chunks of records are kept and skipped.

Outside Colab, set `VNB_ROOT` to the folder for inputs and results, and run the notebooks from their own directory.
`VNB_SMOKE=1` runs a few records per scenario, under `smoke/`.

## How to run them all

[RUN_PLAN.csv](RUN_PLAN.csv) lists every notebook in the order it runs, where it runs, and its estimated cost in
CPU-hours (`python -m vnb.runplan` writes it from `vnb/runplan.py`).

Running everything takes four steps. Always use the same `REF` everywhere: a commit or a tag, not a branch name,
so that every machine runs the same code.

1. **The inputs run (GitHub Actions).** In the Actions tab, run
   [validation-long](../../.github/workflows/validation-long.yml) with `notebook = inputs`. This runs the data
   notebooks of W04, W04C and C02 once. Download its `inputs` artifact and put the zip file, as it is, in
   `MyDrive/FractalGTA_validation/incoming/`.
   - **Why once.** Two clean builds of the same commit on different machines agree to about 15 significant
     digits but not bit for bit, because floating-point library builds differ. The merge rule asks for identical
     inputs, so every machine uses these same files.
2. **The long notebooks (GitHub Actions).** Run the workflow once for each of the 7 method notebooks marked
   `actions`, with `data_run` set to the id of the inputs run. These are WRTDS's bootstrap test, WRTDSplus,
   S05's carx and C01's Pioran: about 2,500 CPU-hours together, too long for Colab.
   - **Shards.** Each run splits its notebook into jobs of about 3 hours (a job may run for 6). It checks that the
     parts belong to one run (one plan, no two different copies of a chunk), then uploads one
     `result-<study>-<method>` artifact. Download it into the same `incoming/` folder.
   - **Timeouts.** If jobs run out of time, run that notebook again with `resume_run` set to the run's id: its
     finished chunks are kept.
3. **The Colab queue: [00_queue/run_queue.ipynb](00_queue/run_queue.ipynb).** It runs the 219 notebooks marked
   `colab`, one after another: data notebooks first, then the method notebooks, then the comparisons.
   - **Each notebook** runs unchanged in its own kernel, with the queue's `REF`, `SMOKE` and `WORKERS`. Its
     executed copy, with every output, is saved next to its results, as when it is run by hand.
   - **Resuming.** When the runtime stops, open the queue again and run all. Finished notebooks are skipped, and
     an interrupted one resumes from its finished chunks, so a notebook longer than one runtime finishes over
     several.
   - **Waiting.** Notebooks that need the inputs of step 1 wait until they are imported. A comparison notebook
     waits until every method notebook of its study is done, wherever it ran.
   - **Records.** `queue/log.csv` in the shared folder records each run's time, status and code commit; those
     measured times replace the estimates.
   - **Cost.** The queue adds no cost of its own: it uses the runtime's compute units only while it runs, as the
     same notebooks would by hand.
   - **Rehearsal.** Run it once with `SMOKE = True` first, a cheap rehearsal that writes only under `smoke/`.
4. **Merging.** At each start, the queue checks and imports whatever waits in `incoming/`. An archive is merged
   only if every check passes; otherwise nothing is copied:
   - it was made by the commit the queue runs;
   - its inputs are the shared folder's, checksum for checksum;
   - its plan matches any rows already there;
   - no chunk differs from one already there (the run-time column aside).

   A complete archive marks its notebook done. Steps 2 and 3 can run at the same time.

**Fallback.** `ALSO_LONG = True` in the queue runs the Actions notebooks in Colab instead, the inputs included.

## What exists

| Study | Data | Methods | Comparison |
| :--- | :--- | :--- | :--- |
| S02: trend test on simulated records (docs/validation.md §2) | [01_data/S02_simulated_trend_records](01_data/S02_simulated_trend_records.ipynb) | [fgta_wq](10_fgta_wq/S02_fgta_wq_trend_test.ipynb); Mann–Kendall family: [Seasonal Kendall](20_mann_kendall/S02_seasonal_kendall.ipynb), [Hamed–Rao](20_mann_kendall/S02_hamed_rao.ipynb), [Hamed 2008](20_mann_kendall/S02_hamed_2008_ltp.ipynb); regression: [OLS](40_regression/S02_ols_t_test.ipynb), [OLS with block bootstrap](40_regression/S02_ols_block_bootstrap.ipynb), [GLS with CAR(1) errors](40_regression/S02_gls_car1.ipynb) | [90_compare/S02_compare](90_compare/S02_compare.ipynb) |
| W04: fgta_wq against WRTDS, the WRTDS bootstrap test and WRTDS-K on 120 fresh USGS records, arenas A, B, D (§15) | [01_data/W04_head_to_head_records](01_data/W04_head_to_head_records.ipynb) | USGS: [WRTDS bootstrap test](30_usgs/W04_wrtds_bootstrap_test.ipynb), [WRTDS prediction](30_usgs/W04_wrtds_prediction.ipynb), [WRTDS-K prediction](30_usgs/W04_wrtds_k_prediction.ipynb); [fgta_wq site_report](10_fgta_wq/W04_fgta_wq_site_report.ipynb), [fgta_wq prediction](10_fgta_wq/W04_fgta_wq_prediction.ipynb) | [90_compare/W04_compare](90_compare/W04_compare.ipynb) |
| C02: fgta_wq against WRTDS with antecedent flow (WRTDSplus), arenas A–D (§15) | [01_data/C02_antecedent_flow](01_data/C02_antecedent_flow.ipynb) (needs the W04 and W04C inputs) | USGS: [WRTDSplus LTFA trend test](30_usgs/C02_wrtdsplus_ltfa_test.ipynb); prediction with [LTFA](30_usgs/C02_wrtdsplus_ltfa_prediction.ipynb), [MTFA](30_usgs/C02_wrtdsplus_mtfa_prediction.ipynb), [Zhang–Ball ADF](30_usgs/C02_zhang_ball_adf_prediction.ipynb); loads with [LTFA](30_usgs/C02_wrtdsplus_ltfa_loads.ipynb), [MTFA](30_usgs/C02_wrtdsplus_mtfa_loads.ipynb), [Zhang–Ball ADF](30_usgs/C02_zhang_ball_adf_loads.ipynb); [fgta_wq with LTFA](10_fgta_wq/C02_fgta_wq_ltfa_test.ipynb) (secondary); fgta_wq, WRTDS and WRTDS-K results from W04 and W04C | [90_compare/C02_compare](90_compare/C02_compare.ipynb) |
| C03: fgta_wq against QWTREND, arenas A, B, D (§15) | [01_data/C03_qwtrend_inputs](01_data/C03_qwtrend_inputs.ipynb) (needs the W04 inputs) | USGS: [QWTREND](30_usgs/C03_qwtrend.ipynb) (Windows-only: results of the GitHub Windows runners, collected and checked); fgta_wq and WRTDS results from W04 | [90_compare/C03_compare](90_compare/C03_compare.ipynb) |
| W04C: annual nitrate loads at 32 sensor sites, arena C (§15) | [01_data/W04C_sensor_records](01_data/W04C_sensor_records.ipynb) | USGS: [WRTDS loads](30_usgs/W04C_wrtds_loads.ipynb), [WRTDS-K loads](30_usgs/W04C_wrtds_k_loads.ipynb); [fgta_wq loads](10_fgta_wq/W04C_fgta_wq_loads.ipynb) | [90_compare/W04C_compare](90_compare/W04C_compare.ipynb) |

### Studies that rerun an original script

The other studies rerun the repository's original validation scripts, unchanged, with the documented command lines
([vnb/script.py](vnb/script.py); the command lines of every study are in
[vnb/script_studies.py](vnb/script_studies.py) and printed at the top of each notebook). The notebook copies
`validation/` to the runtime, runs the commands in order (a command that finished is not run again after a
disconnect), and the comparison notebook compares every output file with the committed one, line by line: identical
lines, lines that differ only in their numbers (with the largest difference), and the diff. Where a script computes
several methods on the same records (for example `censoring.py`, `placebo_calibration.py`, `kendall_placebo.py`),
they share one notebook, because splitting them would mean changing the script.

**Inputs only you can supply.** Put these in the shared folder before running their data notebooks:
`sources/lawa_workbooks/` (the three "LAWA River Water Quality Monitoring Data_North Island" workbooks of
28 October 2026, lawa.org.nz), `sources/lawa_trends/` (LAWA's river state and trend results workbook of
27 October 2026) and `sources/mcdowell_2025/` (the two high-frequency workbooks published with McDowell et al. 2025).
Everything else is downloaded by the notebooks from its public source. If Tasman's council server is down, N04 can use
`sources/tasman_copy_2026-12-20.zip`, a copy of its answers saved on 20 December 2026 (checked by its SHA-256; not in
the repository, because the councils' terms apply). No Tasman record is used by any study.

**Order.** Data notebooks first (R01, R14, N01, N04; and W04's and W04C's for C01 and C04), then W01 before W02 and
W03, and C01 before C04.

<!-- script-studies: generated by build.py -->
| Study | Data | Method notebooks | Comparison |
| :--- | :--- | :--- | :--- |
| S01: β accuracy (§3) | simulated in the notebook | [fgta_wq: accuracy of β](10_fgta_wq/S01_beta_accuracy.ipynb) | [compare](90_compare/S01_compare.ipynb) |
| S03: Detectable trend and equivalence (§4) | simulated in the notebook | [fgta_wq: detectable trend and equivalence](10_fgta_wq/S03_detectable_trend.ipynb) | [compare](90_compare/S03_compare.ipynb) |
| S04: Monitoring design (§4) | simulated in the notebook | [fgta_wq: monitoring design](10_fgta_wq/S04_monitoring_design.ipynb) | [compare](90_compare/S04_compare.ipynb) |
| S05: Censored values (§5) | simulated in the notebook | [fgta_wq censored, half-limit and Tobit substitution](10_fgta_wq/S05_censoring.ipynb) | [compare](90_compare/S05_compare.ipynb) |
| S06: Known-date step power (§6) | simulated in the notebook | [fgta_wq: power for changes at a known date](10_fgta_wq/S06_known_date_power.ipynb) | [compare](90_compare/S06_compare.ipynb) |
| S07: C-Q slope changes (§6) | simulated in the notebook | [fgta_wq: tests of concentration-flow slope changes](10_fgta_wq/S07_change_tests.ipynb) | [compare](90_compare/S07_compare.ipynb) |
| S08: Unknown-date step scan (§7) | simulated in the notebook | [fgta_wq: unknown-date step scan](10_fgta_wq/S08_step_scan.ipynb) | [compare](90_compare/S08_compare.ipynb) |
| S09: Regional pooling (§8) | simulated in the notebook | [fgta_wq regional pooling, and the naive pooled test](10_fgta_wq/S09_regional_pooling.ipynb) | [compare](90_compare/S09_compare.ipynb) |
| S10: Aggregate direction (§8) | simulated in the notebook | [fgta_wq C_T and the Snelder normal approximations](10_fgta_wq/S10_aggregate_direction.ipynb) | [compare](90_compare/S10_compare.ipynb) |
| S11: Decomposition recovery (§9) | simulated in the notebook | [fgta_wq: decomposition recovery](10_fgta_wq/S11_decomposition_recovery.ipynb) | [compare](90_compare/S11_compare.ipynb) |
| S12: Component and load bands (§10) | simulated in the notebook | [fgta_wq: component and load bands](10_fgta_wq/S12_uncertainty_bands.ipynb) | [compare](90_compare/S12_compare.ipynb) |
| S13: Flow-normalised change (§10) | simulated in the notebook | [fgta_wq: flow-normalised change](10_fgta_wq/S13_flow_normalised_change.ipynb) | [compare](90_compare/S13_compare.ipynb) |
| S14: Moving flow window (§10) | simulated in the notebook | [fgta_wq: flow normalisation with a moving window](10_fgta_wq/S14_moving_flow_window.ipynb) | [compare](90_compare/S14_compare.ipynb) |
| S15: Catchment memory (§11) | simulated in the notebook | [fgta_wq: flow memory, washout and sources](10_fgta_wq/S15_catchment_memory.ipynb) | [compare](90_compare/S15_compare.ipynb) |
| S16: Robust noise (§12) | simulated in the notebook | [fgta_wq: default and robust noise](10_fgta_wq/S16_robust_noise.ipynb) | [compare](90_compare/S16_compare.ipynb) |
| S17: Steep long periods (§12) | simulated in the notebook | [fgta_wq: noise that steepens at long periods](10_fgta_wq/S17_steep_long_periods.ipynb) | [compare](90_compare/S17_compare.ipynb) |
| S18: Stress tests (§12) | simulated in the notebook | [fgta_wq: stress tests, default and robust](10_fgta_wq/S18_stress_tests.ipynb) | [compare](90_compare/S18_compare.ipynb) |
| S19: Sen slope test (withdrawn) (§2) | simulated in the notebook | [Sen test, stage 1: diagnosis](10_fgta_wq/S19_sen_slope_diagnosis.ipynb); [Sen test, revision: simulation](10_fgta_wq/S19_sen_slope_revision.ipynb) | [compare](90_compare/S19_compare.ipynb) |
| S20: GLS level study (§2) | simulated in the notebook | [fgta_wq: level of the GLS test over β and length](10_fgta_wq/S20_gls_calibration.ipynb) | [compare](90_compare/S20_compare.ipynb) |
| S21: Long records, monthly means (§19) | simulated in the notebook | [fgta_wq: trend on calendar-month means of long records](10_fgta_wq/S21_long_record.ipynb) | [compare](90_compare/S21_compare.ipynb) |
| S22: Long-period β from monthly means (§19) | simulated in the notebook | [fgta_wq: long-period β from calendar-month means](10_fgta_wq/S22_long_beta.ipynb) | [compare](90_compare/S22_compare.ipynb) |
| S23: Load bands in simulation (§19) | simulated in the notebook | [fgta_wq: load bands, flow-dependent variance (check I2)](10_fgta_wq/S23_load_bands_sim.ipynb) | [compare](90_compare/S23_compare.ipynb) |
| S24: Two-slope option (withdrawn) and its study (§19) | simulated in the notebook | [Two-slope noise option: calibration and study tables](10_fgta_wq/S24_twoslope.ipynb) | [compare](90_compare/S24_compare.ipynb) |
| S25: Run time and memory (user guide §14) | simulated in the notebook | [fgta_wq: run time and peak memory of one site report](10_fgta_wq/S25_run_time.ipynb) | [compare](90_compare/S25_compare.ipynb) |
| R01: Placebo calibration, 77 records (§13) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq, OLS, OLS block bootstrap and GLS CAR(1) on real-river placebos](10_fgta_wq/R01_placebo_calibration.ipynb) | [compare](90_compare/R01_compare.ipynb) |
| R02: Trend designs (placebo and detectable trend) (§13) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: trend tests under each flow design](10_fgta_wq/R02_trend_designs.ipynb) | [compare](90_compare/R02_compare.ipynb) |
| R03: Injected changes (§14) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq site report: known changes added to real records](10_fgta_wq/R03_injected_trends.ipynb) | [compare](90_compare/R03_compare.ipynb) |
| R04: C-Q drift (§6) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: drift of the concentration-flow slope](10_fgta_wq/R04_cq_drift.ipynb) | [compare](90_compare/R04_compare.ipynb) |
| R05: Regional pooling, Chesapeake (§8) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: regional pooling on the 9 Chesapeake rivers](10_fgta_wq/R05_regional.ipynb) | [compare](90_compare/R05_compare.ipynb) |
| R06: Site reports, 78 records (§16) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: site report on every record](10_fgta_wq/R06_site_reports.ipynb) | [compare](90_compare/R06_compare.ipynb) |
| R07: Specification range (§17) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: trend conclusions under alternative settings](10_fgta_wq/R07_specification_range.ipynb) | [compare](90_compare/R07_compare.ipynb) |
| R08: Monitoring design check (§4) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: the whole record's detectable trend predicted from its first half](10_fgta_wq/R08_monitoring_design_check.ipynb) | [compare](90_compare/R08_compare.ipynb) |
| R09: Seasonal noise variance (§12) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: seasonal noise variance in real records](10_fgta_wq/R09_seasonal_variance.ipynb) | [compare](90_compare/R09_compare.ipynb) |
| R13: Out-of-sample test, 25 sites (§18) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq on the 25 out-of-sample sites: placebo and injected changes](10_fgta_wq/R13_holdout.ipynb) | [compare](90_compare/R13_compare.ipynb) |
| R10: Long sensor records (§19) | simulated in the notebook | [fgta_wq: monthly-mean trend test on long USGS sensor records (stage 2)](10_fgta_wq/R10_sensor_longrecord.ipynb) | [compare](90_compare/R10_compare.ipynb) |
| R11: Load bands on USGS sensor records (§19) | simulated in the notebook | [fgta_wq: load bands against true loads from nitrate sensors](10_fgta_wq/R11_load_bands.ipynb) | [compare](90_compare/R11_compare.ipynb) |
| R12: Weekly grabs and the nitrate follow-up (§3) | simulated in the notebook | [fgta_wq and Haar: weekly and fortnightly grab records](10_fgta_wq/R12_weekly_grab.ipynb) | [compare](90_compare/R12_compare.ipynb) |
| R14: USGS published national trends (§15) | [R14](01_data/R14_national_trends_records.ipynb) | [fgta_wq against the USGS's published WRTDS trends (Oelsner et al. 2017)](10_fgta_wq/R14_national_trends.ipynb) | [compare](90_compare/R14_compare.ipynb) |
| R15: Dated wastewater changes (§21) | simulated in the notebook | [fgta_wq: step tests at dated wastewater upgrades (USGS records)](10_fgta_wq/R15_dated_changes.ipynb); [fgta_wq: step tests at dated wastewater upgrades (state-agency records, Water Quality Portal)](10_fgta_wq/R15_dated_changes_wqp.ipynb) | [compare](90_compare/R15_compare.ipynb) |
| R16: Sen placebo, revision (real records) (§2) | [R01](01_data/R01_usgs_records.ipynb), [N04](01_data/N04_nz_records.ipynb) | [Studentised Sen test: real-record placebos (revision)](10_fgta_wq/R16_sen_placebo_revision.ipynb) | [compare](90_compare/R16_compare.ipynb) |
| R17: Comparing two sites (§22) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: comparing two sites (persistence, flow, memory)](10_fgta_wq/R17_site_comparison.ipynb) | [compare](90_compare/R17_compare.ipynb) |
| N01: Loads against high-frequency sensors (§19) | [N01](01_data/N01_sensor_records.ipynb) | [fgta_wq: load bands against loads from 10-15-minute sensor records](10_fgta_wq/N01_high_frequency_loads.ipynb) | [compare](90_compare/N01_compare.ipynb) |
| N02: Trend tests on sensor records (§19) | [N01](01_data/N01_sensor_records.ipynb) | [fgta_wq: trend tests on daily sensor series](10_fgta_wq/N02_sensor_trends.ipynb) | [compare](90_compare/N02_compare.ipynb) |
| N03: Sensor spectra (two-slope check) (§19) | [N01](01_data/N01_sensor_records.ipynb) | [Exploratory two-slope spectrum check on sensor series](10_fgta_wq/N03_sensor_spectra.ipynb) | [compare](90_compare/N03_compare.ipynb) |
| N04: Council records: inventory, site reports, placebo (§20) | [N04](01_data/N04_nz_records.ipynb) | [fgta_wq on New Zealand council records](10_fgta_wq/N04_council_records.ipynb) | [compare](90_compare/N04_compare.ipynb) |
| N05: LAWA North Island: reports, regions, placebo, pooling (§20) | [N04](01_data/N04_nz_records.ipynb) | [fgta_wq on the LAWA North Island records](10_fgta_wq/N05_lawa.ipynb) | [compare](90_compare/N05_compare.ipynb) |
| N06: LAWA's published trends (§20) | [N04](01_data/N04_nz_records.ipynb) | [LWP-TRENDS (LAWA's published Kendall and Sen results) against fgta_wq](20_mann_kendall/N06_lwp_comparison.ipynb) | [compare](90_compare/N06_compare.ipynb) |
| N07: Kendall placebo and other competitors (§20) | [R01](01_data/R01_usgs_records.ipynb), [N04](01_data/N04_nz_records.ipynb) | [Kendall tests (LWP-TRENDS, MannKS block and cycle bootstrap), GAMs, a structural model and fgta_wq on real placebos](20_mann_kendall/N07_kendall_placebo.ipynb) | [compare](90_compare/N07_compare.ipynb) |
| N08: Censored placebo (§20) | [R01](01_data/R01_usgs_records.ipynb), [N04](01_data/N04_nz_records.ipynb) | [LWP-TRENDS censored Kendall and fgta_wq censored on real placebos with non-detects](20_mann_kendall/N08_censored_placebo.ipynb) | [compare](90_compare/N08_compare.ipynb) |
| N09: Sen placebo (§20) | [N04](01_data/N04_nz_records.ipynb) | [Sen test (stage 1) on real LAWA placebos](10_fgta_wq/N09_sen_placebo.ipynb) | [compare](90_compare/N09_compare.ipynb) |
| N10: Trend continuation, stages 1 and 2 (§20) | [R01](01_data/R01_usgs_records.ipynb), [N04](01_data/N04_nz_records.ipynb) | [LWP-TRENDS Kendall and fgta_wq: do trends found in one decade continue into the next?](20_mann_kendall/N10_trend_continuation.ipynb) | [compare](90_compare/N10_compare.ipynb) |
| N11: fixcheck (§20) | [N04](01_data/N04_nz_records.ipynb) | [fgta_wq, OLS and GLS AR(1): the fixcheck check](10_fgta_wq/N11_fixcheck.ipynb) | [compare](90_compare/N11_compare.ipynb) |
| N12: Can monitoring detect a 30% fall? (§20) | [N04](01_data/N04_nz_records.ipynb) | [power to detect a fall, as McDowell et al. (2024) calculated it and with persistence](10_fgta_wq/N12_monitoring_power.ipynb) | [compare](90_compare/N12_compare.ipynb) |
| W01: Prediction of held-out samples, development records (§15) | [R01](01_data/R01_usgs_records.ipynb) | [WRTDS, WRTDS-K and fgta_wq: cross-validated prediction on the development records](30_usgs/W01_compare_prediction.ipynb) | [compare](90_compare/W01_compare.ipynb) |
| W02: Loads and flow-normalised change; generalised flow normalisation (§15) | [R01](01_data/R01_usgs_records.ipynb) | [WRTDS, WRTDS-K, WRTDS GFN and fgta_wq: loads and flow-normalised change](30_usgs/W02_loads_and_flow_normalisation.ipynb) | [compare](90_compare/W02_compare.ipynb) |
| W03: Richer flow terms for prediction (§15) | [R01](01_data/R01_usgs_records.ipynb) | [fgta_wq: prediction with richer flow terms](10_fgta_wq/W03_prediction_flow_terms.ipynb) | [compare](90_compare/W03_compare.ipynb) |
| C01: Estimators of β (study 1) (§3) | simulated in the notebook | [β estimators E1-E5 and E5-RS: fgta_wq REML, Pyleoclim WWZ, CARFIMA, Lomb-Scargle, Haar (two implementations)](60_beta/C01_beta_estimators.ipynb) | [compare](90_compare/C01_compare.ipynb) |
| C04: Hector comparison (§15) | simulated in the notebook | [Hector (Bos et al. 2013) against fgta_wq: H1-H3](50_other_fields/C04_hector.ipynb) | [compare](90_compare/C04_compare.ipynb) |
<!-- end script-studies -->

**Coverage.** [INVENTORY.md](INVENTORY.md) lists every study and every method the notebooks must cover: the methods
already compared (including WRTDS, WRTDS-K, the WRTDS bootstrap test, WRTDSplus, QWTREND, GAMs, Hector and the β
estimators) and the new ones from the literature searches, with the status of each and the order of building.
Every study in it now has its notebooks. The new methods of [NEW_METHODS_PROTOCOL.md](NEW_METHODS_PROTOCOL.md) (approved 29 December 2026) have notebooks in S02 (including R-INLA, ESTREND and SEAWAVE-Q on the storage scenarios), R01, S05, S08, S09, R05, W04C and N01 (LOADEST, loadflex), N08 (censored methods on the LAWA placebos), S19 (MIDAS, the authors' code), C01 (Pioran, PSRESP) and S03W (the Weatherhead table); the methods written here have passed their gates (`40_regression/GATES_written_here.ipynb`). Methods that could not be applied are recorded with their reasons in the protocol's amendments. TFPWcu (Serinaldi and Kilsby 2016) passed its gate once the paper was in hand (protocol, amendment 18) and has notebooks in S02 and R01. Each study's `90_compare/<study>_new_methods_compare.ipynb` reads the new rows beside the documented ones.

## Changing a notebook

The notebooks are generated by [build.py](build.py) from one template; edit that file and run
`python validation/notebooks/build.py`. The study code is in [vnb/](vnb/): `core.py` (shared folder, checksums,
manifest, resumable runner) and one module per study.

**Run time.** The WRTDS bootstrap test is the longest run of all: 2,640 records at about 8 minutes each on one
CPU, about 350 CPU-hours. Open its notebook in several runtimes at once, each with its own `SHARD` (0, 1, …) and
the same `NSHARD`. The other W04 and W04C notebooks take hours, not days. In C02, WRTDSplus's four-dimensional
trend test takes about 75 CPU-minutes per dataset (960 datasets, about 1,200 CPU-hours) and its arena D
cross-validation is also long (the documented study 2 took about 2,100 CPU-hours over arenas A–D); shard both.
The C03 notebooks take a minute each: QWTREND itself is not fitted on Colab. Among the script studies, the
documented run times on 4 cores were about 2–3 hours for R03 (340 site reports), 2 hours for N05 and N03, and
40 minutes for N02; R14 (thousands of published trends), C01 (CARFIMA fits on 2,160 series) and C04 take longest.
The script studies use every CPU of one runtime; they do not shard.

## Checks

On a smoke run, the S02 notebooks reproduce `validation/simulation/trend_calibration.py` and
`standard_methods.py` bit for bit: every p-value of the comparison methods, and fgta_wq's verdict, interval
coverage, β and standard error, on 27 records.
