"""The registry of script studies (vnb/script.py): for each study, its method notebooks and their command lines.

Command lines are the documented ones: the script's docstring and defaults, validation/README.md, docs/validation.md
and the header of the committed output (which several scripts print, e.g. "# 300 records per scenario; B = 199").
Where a committed output holds several runs one after another, each with a header line written by hand (for example
"# python robust_noise.py oracle 200 199"), that line is an `echo` entry, so that the rerun output has the committed
layout and can be compared line by line.

Keys of a command: args (script path under validation/, then its arguments), stdout (file in the method's output
directory; several commands may append to one file), cache (True: CACHE points to the shared folder), env (extra
environment variables), smoke_args (smaller arguments for the smoke test), smoke ("import": no smaller setting
exists, so the smoke test only imports the script), echo (a header line copied from the committed output).
"""

SIM = "simulation/"


def _fg(path, title, about, commands, compare, files=(), pip=()):
    return dict(notebook=path, title=title, about=about, commands=commands, compare=compare, files=list(files),
                pip=list(pip))


STUDIES = {
    # ------------------------------------------------------------------ simulation (truth known)
    "S01": dict(title="β accuracy", section="§3", methods={
        "fgta_wq": _fg("10_fgta_wq/S01_beta_accuracy.ipynb", "fgta_wq: accuracy of β",
                       "`beta_accuracy.py`: MAP, posterior mean and posterior median of β against the truth, 60 "
                       "records per β (0 to 1.5), two outer scales; 25 years monthly, 25% nugget, season and trend "
                       "in the model.",
                       [dict(args=[SIM + "beta_accuracy.py", "60"], smoke_args=[SIM + "beta_accuracy.py", "2"],
                             stdout="beta_accuracy_output.txt")],
                       {"beta_accuracy_output.txt": SIM + "beta_accuracy_output.txt"})}),
    "S03": dict(title="Detectable trend and equivalence", section="§4", methods={
        "fgta_wq": _fg("10_fgta_wq/S03_detectable_trend.ipynb", "fgta_wq: detectable trend and equivalence",
                       "`detectable_trend.py`: each record's predicted detectable trend against the power actually "
                       "reached with the trend added; equivalence statements. 300 null records per scenario, B = 199.",
                       [dict(args=[SIM + "detectable_trend.py", "300", "199"], cache=True,
                             smoke_args=[SIM + "detectable_trend.py", "3", "19"], stdout="detectable_trend_output.txt")],
                       {"detectable_trend_output.txt": SIM + "detectable_trend_output.txt"})}),
    "S04": dict(title="Monitoring design", section="§4", methods={
        "fgta_wq": _fg("10_fgta_wq/S04_monitoring_design.ipynb", "fgta_wq: monitoring design",
                       "`monitoring_design.py`: is the detectable trend that `fgta_wq.plan.detectable_trend` predicts "
                       "for a planned schedule the trend the test detects with 80% power? 300 records, B = 199.",
                       [dict(args=[SIM + "monitoring_design.py", "300", "199"],
                             smoke_args=[SIM + "monitoring_design.py", "3", "19"], stdout="monitoring_design_output.txt")],
                       {"monitoring_design_output.txt": SIM + "monitoring_design_output.txt"})}),
    "S05": dict(title="Censored values", section="§5", methods={
        "fgta_wq": _fg("10_fgta_wq/S05_censoring.ipynb", "fgta_wq censored, half-limit and Tobit substitution",
                       "`censoring.py`: trend tests on left-censored records (30-50% below a reporting limit, constant "
                       "or falling limits). On the same records: the uncensored values (reference), half-limit "
                       "substitution and independent-errors Tobit imputation (`baselines.py`), kriging imputation, "
                       "and `fgta_wq.censored_signal_test`. 300 records per scenario, B = 199. The comparison methods "
                       "run inside the script, on the same records, so they share this notebook.",
                       [dict(args=[SIM + "censoring.py", "300", "199"], cache=True,
                             smoke_args=[SIM + "censoring.py", "3", "19"], stdout="censoring_output.txt")],
                       {"censoring_output.txt": SIM + "censoring_output.txt"})}),
    "S06": dict(title="Known-date step power", section="§6", methods={
        "fgta_wq": _fg("10_fgta_wq/S06_known_date_power.ipynb", "fgta_wq: power for changes at a known date",
                       "`known_date_power.py`: 150 records, 1/f^1 with a 25% nugget, B = 199; total change 1 SD.",
                       [dict(args=[SIM + "known_date_power.py", "150"], smoke_args=[SIM + "known_date_power.py", "2"],
                             stdout="known_date_power_output.txt")],
                       {"known_date_power_output.txt": SIM + "known_date_power_output.txt"})}),
    "S07": dict(title="C-Q slope changes", section="§6", methods={
        "fgta_wq": _fg("10_fgta_wq/S07_change_tests.ipynb", "fgta_wq: tests of concentration-flow slope changes",
                       "`change_tests.py`: drift and step tests of the C-Q slope, 300 records per row, B = 199.",
                       [dict(args=[SIM + "change_tests.py", "300"], smoke_args=[SIM + "change_tests.py", "2"],
                             stdout="change_tests_output.txt")],
                       {"change_tests_output.txt": SIM + "change_tests_output.txt"})}),
    "S08": dict(title="Unknown-date step scan", section="§7", methods={
        "fgta_wq": _fg("10_fgta_wq/S08_step_scan.ipynb", "fgta_wq: unknown-date step scan",
                       "`step_scan.py`: the sup-t scan with its date and size intervals, 300 records per scenario, "
                       "B = 199, trim 15%.",
                       [dict(args=[SIM + "step_scan.py", "300", "199"], cache=True,
                             smoke_args=[SIM + "step_scan.py", "3", "19"], stdout="step_scan_output.txt")],
                       {"step_scan_output.txt": SIM + "step_scan_output.txt"})}),
    "S09": dict(title="Regional pooling", section="§8", methods={
        "fgta_wq": _fg("10_fgta_wq/S09_regional_pooling.ipynb", "fgta_wq regional pooling, and the naive pooled test",
                       "`regional_pooling.py`: common and random-effects pooled trend tests against a naive pooled "
                       "test and single sites; 200 regions per row, 8 sites, B = 199.",
                       [dict(args=[SIM + "regional_pooling.py", "200", "199", "8"], cache=True,
                             smoke_args=[SIM + "regional_pooling.py", "2", "19", "3"],
                             stdout="regional_pooling_output.txt")],
                       {"regional_pooling_output.txt": SIM + "regional_pooling_output.txt"})}),
    "S10": dict(title="Aggregate direction", section="§8", methods={
        "fgta_wq": _fg("10_fgta_wq/S10_aggregate_direction.ipynb",
                       "fgta_wq C_T and the Snelder normal approximations",
                       "`aggregate_direction.py`: confidence in the regional majority direction (Snelder, Fraser and "
                       "Whitehead 2022), `fgta_wq`'s simulation against the normal approximations; 9 sites, 200 "
                       "regions per row, B = 199.",
                       [dict(args=[SIM + "aggregate_direction.py", "200", "199"], cache=True,
                             smoke_args=[SIM + "aggregate_direction.py", "2", "19"],
                             stdout="aggregate_direction_output.txt")],
                       {"aggregate_direction_output.txt": SIM + "aggregate_direction_output.txt"})}),
    "S11": dict(title="Decomposition recovery", section="§9", methods={
        "fgta_wq": _fg("10_fgta_wq/S11_decomposition_recovery.ipynb", "fgta_wq: decomposition recovery",
                       "`decomposition_recovery.py`: flow, storage, trend and slow fractal parts recovered from "
                       "records built from known parts (150 records).",
                       [dict(args=[SIM + "decomposition_recovery.py", "150"],
                             smoke_args=[SIM + "decomposition_recovery.py", "2"],
                             stdout="decomposition_recovery_output.txt")],
                       {"decomposition_recovery_output.txt": SIM + "decomposition_recovery_output.txt"})}),
    "S12": dict(title="Component and load bands", section="§10", methods={
        "fgta_wq": _fg("10_fgta_wq/S12_uncertainty_bands.ipynb", "fgta_wq: component and load bands",
                       "`uncertainty_bands.py`: coverage of the pointwise 90% bands of the components, daily "
                       "concentration and loads, 200 records per row, B = 200 draws; then the same with the true β "
                       "and nugget ratio supplied (ORACLE=1).",
                       [dict(args=[SIM + "uncertainty_bands.py", "200", "200"], cache=True,
                             smoke_args=[SIM + "uncertainty_bands.py", "2", "19"], stdout="uncertainty_bands_output.txt"),
                        dict(echo="\n# ORACLE=1 python uncertainty_bands.py 200 200   (true beta and nugget ratio "
                                  "supplied; sigma^2 still drawn)", stdout="uncertainty_bands_output.txt"),
                        dict(args=[SIM + "uncertainty_bands.py", "200", "200"], env={"ORACLE": "1"}, cache=True,
                             smoke_args=[SIM + "uncertainty_bands.py", "2", "19"], stdout="uncertainty_bands_output.txt")],
                       {"uncertainty_bands_output.txt": SIM + "uncertainty_bands_output.txt"})}),
    "S13": dict(title="Flow-normalised change", section="§10", methods={
        "fgta_wq": _fg("10_fgta_wq/S13_flow_normalised_change.ipynb", "fgta_wq: flow-normalised change",
                       "`flow_normalised_change.py`: flow-normalised flux and concentration change with 90% bands, "
                       "200 records per scenario, B = 200.",
                       [dict(args=[SIM + "flow_normalised_change.py", "200", "200"], cache=True,
                             smoke_args=[SIM + "flow_normalised_change.py", "2", "19"],
                             stdout="flow_normalised_change_output.txt")],
                       {"flow_normalised_change_output.txt": SIM + "flow_normalised_change_output.txt"})}),
    "S14": dict(title="Moving flow window", section="§10", methods={
        "fgta_wq": _fg("10_fgta_wq/S14_moving_flow_window.ipynb", "fgta_wq: flow normalisation with a moving window",
                       "`moving_flow_window.py`: generalised flow normalisation (15-water-year window), 200 records "
                       "per scenario, B = 200.",
                       [dict(args=[SIM + "moving_flow_window.py", "200", "200"], cache=True,
                             smoke_args=[SIM + "moving_flow_window.py", "2", "19"],
                             stdout="moving_flow_window_output.txt")],
                       {"moving_flow_window_output.txt": SIM + "moving_flow_window_output.txt"})}),
    "S15": dict(title="Catchment memory", section="§11", methods={
        "fgta_wq": _fg("10_fgta_wq/S15_catchment_memory.ipynb", "fgta_wq: flow memory, washout and sources",
                       "`catchment_memory.py flow`, `ttd` and `lam`: flow-memory stores, travel-time scale limits and "
                       "the flow-independent share; 200 records per scenario, B = 99.",
                       [dict(args=[SIM + "catchment_memory.py", "flow", "200"], cache=True,
                             smoke_args=[SIM + "catchment_memory.py", "flow", "2"],
                             stdout="catchment_memory_flow_output.txt"),
                        dict(args=[SIM + "catchment_memory.py", "ttd", "200"], cache=True,
                             smoke_args=[SIM + "catchment_memory.py", "ttd", "5"],
                             stdout="catchment_memory_ttd_output.txt"),
                        dict(args=[SIM + "catchment_memory.py", "lam", "200"], cache=True,
                             smoke_args=[SIM + "catchment_memory.py", "lam", "2"],
                             stdout="catchment_memory_sources_output.txt")],
                       {"catchment_memory_flow_output.txt": SIM + "catchment_memory_flow_output.txt",
                        "catchment_memory_ttd_output.txt": SIM + "catchment_memory_ttd_output.txt",
                        "catchment_memory_sources_output.txt": SIM + "catchment_memory_sources_output.txt"})}),
    "S16": dict(title="Robust noise", section="§12", methods={
        "fgta_wq": _fg("10_fgta_wq/S16_robust_noise.ipynb", "fgta_wq: default and robust noise",
                       "`robust_noise.py`: the robust noise option under noise shapes outside the model, 200 records "
                       "per row, B = 199; then the oracle check (the true shape on the menu).",
                       [dict(args=[SIM + "robust_noise.py", "200", "199"], cache=True,
                             smoke_args=[SIM + "robust_noise.py", "2", "19"], stdout="robust_noise_output.txt"),
                        dict(echo="\n# python robust_noise.py oracle 200 199", stdout="robust_noise_output.txt"),
                        dict(args=[SIM + "robust_noise.py", "oracle", "200", "199"],
                             smoke_args=[SIM + "robust_noise.py", "oracle", "2", "19"], stdout="robust_noise_output.txt")],
                       {"robust_noise_output.txt": SIM + "robust_noise_output.txt"})}),
    "S17": dict(title="Steep long periods", section="§12",
                notes="The third part (realplacebo) re-reads the committed placebo rows of the real-record studies "
                      "(R02, R13, N04, N05); it fits nothing.",
                methods={
        "fgta_wq": _fg("10_fgta_wq/S17_steep_long_periods.ipynb", "fgta_wq: noise that steepens at long periods",
                       "`steep_long_periods.py`: false positives by break period and the warning check (200 records "
                       "per row, B = 199); Q3, placebo visibility (300 records, B = 199); and the pooled real-river "
                       "placebo rates by placebo redness.",
                       [dict(echo="# python steep_long_periods.py 200 199", stdout="steep_long_periods_output.txt"),
                        dict(args=[SIM + "steep_long_periods.py", "200", "199"],
                             smoke_args=[SIM + "steep_long_periods.py", "2", "19"],
                             stdout="steep_long_periods_output.txt"),
                        dict(echo="\n# python steep_long_periods.py placebo 300 199",
                             stdout="steep_long_periods_output.txt"),
                        dict(args=[SIM + "steep_long_periods.py", "placebo", "300", "199"],
                             smoke_args=[SIM + "steep_long_periods.py", "placebo", "2", "19"],
                             stdout="steep_long_periods_output.txt"),
                        dict(echo="\n# python steep_long_periods.py realplacebo", stdout="steep_long_periods_output.txt"),
                        dict(args=[SIM + "steep_long_periods.py", "realplacebo"], stdout="steep_long_periods_output.txt")],
                       {"steep_long_periods_output.txt": SIM + "steep_long_periods_output.txt"})}),
    "S18": dict(title="Stress tests", section="§12", methods={
        "fgta_wq": _fg("10_fgta_wq/S18_stress_tests.ipynb", "fgta_wq: stress tests, default and robust",
                       "`stress_tests.py`: white-noise-dominated records, seasonal variance and one-sided dips; 300 "
                       "records per row, B = 199.",
                       [dict(args=[SIM + "stress_tests.py", "300", "199"],
                             smoke_args=[SIM + "stress_tests.py", "2", "19"], stdout="stress_tests_output.txt")],
                       {"stress_tests_output.txt": SIM + "stress_tests_output.txt"})}),
    "S19": dict(title="Sen slope test (withdrawn)", section="§2",
                notes="Stage 1's simulation (sen_slope.py) has no committed output: stage 1 was judged on the "
                      "real-record placebo (N09), so it is not rerun here. The test was withdrawn; these notebooks "
                      "reproduce the evidence for that.",
                methods={
        "sen_diagnosis": _fg("10_fgta_wq/S19_sen_slope_diagnosis.ipynb", "Sen test, stage 1: diagnosis",
                             "`sen_slope_diagnosis.py`: spread of the seasonal Sen slope over 120 Gaussian 10-year "
                             "null records against the spread of its replicates, posterior and fixed.",
                             [dict(args=[SIM + "sen_slope_diagnosis.py"], smoke="import",
                                   stdout="sen_slope_diagnosis_output.txt")],
                             {"sen_slope_diagnosis_output.txt": SIM + "sen_slope_diagnosis_output.txt"},
                             pip=["mannks==0.8.0"]),
        "sen_revision": _fg("10_fgta_wq/S19_sen_slope_revision.ipynb", "Sen test, revision: simulation",
                            "`sen_slope_revision.py`: the studentised Sen test on 9,000 fresh records (20 cells, "
                            "B = 499 refitted replicates) against the GLS test.",
                            [dict(args=[SIM + "sen_slope_revision.py", "run", "{out}/run", "{workers}"], smoke="import"),
                             dict(args=[SIM + "sen_slope_revision.py", "score", "{out}/run"], smoke="import",
                                  stdout="sen_slope_revision_output.txt")],
                            {"sen_slope_revision_output.txt": SIM + "sen_slope_revision_output.txt"},
                            files=[SIM + "sen_slope_revision_records.csv"], pip=["mannks==0.8.0"])}),
    "S20": dict(title="GLS level study", section="§2", methods={
        "fgta_wq": _fg("10_fgta_wq/S20_gls_calibration.ipynb", "fgta_wq: level of the GLS test over β and length",
                       "`gls_calibration.py` (D1 of GLS_CALIBRATION_PROTOCOL.md): 25 cells (β 0.5-1.75, 10-30 years), "
                       "400 records each.",
                       [dict(args=[SIM + "gls_calibration.py", "run", "{out}/run", "{workers}"], smoke="import"),
                        dict(args=[SIM + "gls_calibration.py", "score", "{out}/run"], smoke="import",
                             stdout="gls_calibration_output.txt")],
                       {"gls_calibration_output.txt": SIM + "gls_calibration_output.txt"},
                       files=[SIM + "gls_calibration_records.csv"])}),
    "S21": dict(title="Long records, monthly means", section="§19", methods={
        "fgta_wq": _fg("10_fgta_wq/S21_long_record.ipynb", "fgta_wq: trend on calendar-month means of long records",
                       "`long_record.py null` and `grid`, then `long_record_report.py` (stage 1 of "
                       "LONG_RECORD_PROTOCOL.md).",
                       [dict(args=[SIM + "long_record.py", "null", "{out}/long_record_records.csv"],
                             smoke_args=[SIM + "long_record.py", "null", "{out}/long_record_records.csv", "4"]),
                        dict(args=[SIM + "long_record.py", "grid", "{out}/long_record_grid.csv"],
                             smoke_args=[SIM + "long_record.py", "grid", "{out}/long_record_grid.csv", "4"]),
                        dict(args=[SIM + "long_record_report.py", "{out}/long_record_records.csv",
                                   "{out}/long_record_grid.csv"], stdout="long_record_output.txt")],
                       {"long_record_output.txt": SIM + "long_record_output.txt"})}),
    "S22": dict(title="Long-period β from monthly means", section="§19", methods={
        "fgta_wq": _fg("10_fgta_wq/S22_long_beta.ipynb", "fgta_wq: long-period β from calendar-month means",
                       "`long_beta.py` (LONG_BETA_PROTOCOL.md): coverage of the 95% interval of the long-period β, "
                       "400 records per row.",
                       [dict(args=[SIM + "long_beta.py", "run", "{out}/long_beta_records.csv"], smoke="import"),
                        dict(args=[SIM + "long_beta.py", "report", "{out}/long_beta_records.csv"], smoke="import",
                             stdout="long_beta_output.txt")],
                       {"long_beta_output.txt": SIM + "long_beta_output.txt"})}),
    "S23": dict(title="Load bands in simulation", section="§19", methods={
        "fgta_wq": _fg("10_fgta_wq/S23_load_bands_sim.ipynb", "fgta_wq: load bands, flow-dependent variance (check I2)",
                       "`load_bands_sim.py` (check I2 of LOAD_BANDS_PROTOCOL.md): load bands with variance that grows "
                       "with flow, 4- and 10-year records, 100 records per cell.",
                       [dict(args=[SIM + "load_bands_sim.py", "run", "{out}/run", "{workers}"], smoke="import"),
                        dict(args=[SIM + "load_bands_sim.py", "score", "{out}/run"], smoke="import",
                             stdout="load_bands_sim_output.txt")],
                       {"load_bands_sim_output.txt": SIM + "load_bands_sim_output.txt"},
                       files=[SIM + "load_bands_sim_records.csv"])}),
    "S24": dict(title="Two-slope option (withdrawn) and its study", section="§19",
                notes="The exploratory runs behind TWOSLOPE_STUDY.md (twoslope_diagnose, twoslope_aggregate, "
                      "twoslope_bergerboos) were cut short to fit the time available and their record counts were not "
                      "recorded as commands, so their committed records are re-tabulated here, not regenerated.",
                methods={
        "twoslope": _fg("10_fgta_wq/S24_twoslope.ipynb", "Two-slope noise option: calibration and study tables",
                        "`twoslope_calibration.py` (its pre-written check, which it failed: 3-year daily records, "
                        "B = 199, 150 records per null row, 100 per power row), `twoslope_pseudotrue.py`, and "
                        "`twoslope_study.py` on the committed exploratory records.",
                        [dict(args=[SIM + "twoslope_calibration.py", "150", "100", "199"],
                              smoke_args=[SIM + "twoslope_calibration.py", "2", "2", "19"],
                              stdout="twoslope_calibration_output.txt"),
                         dict(args=[SIM + "twoslope_pseudotrue.py"], smoke="import",
                              stdout="twoslope_pseudotrue_output.txt"),
                         dict(args=[SIM + "twoslope_study.py", "{V}/simulation/twoslope_diagnose_records.csv",
                                    "{V}/simulation/twoslope_aggregate_records.csv",
                                    "{V}/simulation/twoslope_bergerboos_records.csv"],
                              stdout="twoslope_study_output.txt")],
                        {"twoslope_calibration_output.txt": SIM + "twoslope_calibration_output.txt",
                         "twoslope_pseudotrue_output.txt": SIM + "twoslope_pseudotrue_output.txt",
                         "twoslope_study_output.txt": SIM + "twoslope_study_output.txt"})}),
    "S25": dict(title="Run time and memory", section="user guide §14",
                notes="Colab's processors and memory differ from the machine of the documented runs, so the times are "
                      "reported, not compared.",
                methods={
        "fgta_wq": _fg("10_fgta_wq/S25_run_time.ipynb", "fgta_wq: run time and peak memory of one site report",
                       "`run_time.py` at 1,000, 2,259 and 4,132 sample dates, B = 499 (the last with 4 threads).",
                       [dict(echo="# OMP_NUM_THREADS=1 python run_time.py 1000 499", stdout="run_time_output.txt"),
                        dict(args=[SIM + "run_time.py", "1000", "499"], smoke_args=[SIM + "run_time.py", "300", "19"],
                             stdout="run_time_output.txt"),
                        dict(echo="\n# OMP_NUM_THREADS=1 python run_time.py 2259 499", stdout="run_time_output.txt"),
                        dict(args=[SIM + "run_time.py", "2259", "499"], smoke_args=[SIM + "run_time.py", "300", "19"],
                             stdout="run_time_output.txt"),
                        dict(echo="\n# OMP_NUM_THREADS=4 python run_time.py 4132 499", stdout="run_time_output.txt"),
                        dict(args=[SIM + "run_time.py", "4132", "499"], env={"OMP_NUM_THREADS": "4"},
                             smoke_args=[SIM + "run_time.py", "300", "19"],
                             stdout="run_time_output.txt")],
                       {"run_time_output.txt": SIM + "run_time_output.txt"})}),
}

US = "usgs/"
SMOKE_SITES = {"FGTA_SITES_ONLY": "Choptank|Patuxent|Merrimack"}     # smoke tests only (usgs_data.py)


def _r(path, title, about, commands, compare, files=()):
    return _fg(path, title, about, commands, compare, files)


STUDIES.update({
    # ------------------------------------------------------------------ real USGS records
    "R01": dict(title="Placebo calibration, 77 records", section="§13", data="usgs", smoke_env=SMOKE_SITES,
                notes="The new Mann-Kendall-family and other tests of INVENTORY.md are added to R01 under "
                      "NEW_METHODS_PROTOCOL.md, on the same placebo series.",
                methods={
        "placebo": _r("10_fgta_wq/R01_placebo_calibration.ipynb",
                      "fgta_wq, OLS, OLS block bootstrap and GLS CAR(1) on real-river placebos",
                      "`placebo_calibration.py`: an independent synthetic 1/f^b series (b = 0.5, 1, 1.5) sampled on "
                      "the real grab dates is tested as a covariate of each of the 77 real records, so every "
                      "rejection is a false positive. Tests on identical (record, placebo) pairs: `fgta_wq."
                      "signal_test` (bootstrap, B = 199, and plug-in), OLS, OLS with a moving-block bootstrap, REML "
                      "GLS with CAR(1) errors and a nugget. The comparison tests run inside the script on the same "
                      "pairs, so they share this notebook.",
                      [dict(args=[US + "placebo_calibration.py", "{out}/placebo", "{data}/cache", "4", "199"],
                            smoke_args=[US + "placebo_calibration.py", "{out}/placebo", "{data}/cache", "1", "19"],
                            stdout="placebo_calibration_output.txt")],
                      {"placebo_calibration_output.txt": US + "placebo_calibration_output.txt",
                       "placebo/placebo_rows.csv": US + "placebo_rows.csv"})}),
    "R02": dict(title="Trend designs (placebo and detectable trend)", section="§13", data="usgs", smoke_env=SMOKE_SITES,
                methods={
        "fgta_wq": _r("10_fgta_wq/R02_trend_designs.ipynb", "fgta_wq: trend tests under each flow design",
                      "`trend_designs.py`: the trend test under seven flow designs (and none) on the 77 records "
                      "(B = 299), the real-river placebo of each design (B = 199), and their detectable trends.",
                      [dict(args=[US + "trend_designs.py", "trends", "{out}/td", "{data}/cache"],
                            smoke_args=[US + "trend_designs.py", "trends", "{out}/td", "{data}/cache", "19"]),
                       dict(args=[US + "trend_designs.py", "placebo", "{out}/td", "{data}/cache"],
                            smoke_args=[US + "trend_designs.py", "placebo", "{out}/td", "{data}/cache", "19"]),
                       dict(args=[US + "trend_designs.py", "score", "{out}/td"], stdout="trend_designs_output.txt")],
                      {"trend_designs_output.txt": US + "trend_designs_output.txt"},
                      files=[US + "trend_designs_rows.csv", US + "trend_designs_placebo_rows.csv"])}),
    "R03": dict(title="Injected changes", section="§14", data="usgs", smoke_env=SMOKE_SITES, methods={
        "fgta_wq": _r("10_fgta_wq/R03_injected_trends.ipynb", "fgta_wq site report: known changes added to real records",
                      "`injected_trends.py`: gradual, step and effluent-like changes added to the real records; "
                      "does `site_report` find, date and size them? 340 reports, B = 499.",
                      [dict(args=[US + "injected_trends.py", "run", "{out}/inj", "{data}/cache", "{workers}", "499"],
                            smoke_args=[US + "injected_trends.py", "run", "{out}/inj", "{data}/cache", "{workers}",
                                        "19"]),
                       dict(args=[US + "injected_trends.py", "score", "{out}/inj"], stdout="injected_trends_output.txt")],
                      {"injected_trends_output.txt": US + "injected_trends_output.txt"},
                      files=[US + "injected_trends_rows.csv"])}),
    "R04": dict(title="C-Q drift", section="§6", data="usgs", smoke_env=SMOKE_SITES, methods={
        "fgta_wq": _r("10_fgta_wq/R04_cq_drift.ipynb", "fgta_wq: drift of the concentration-flow slope",
                      "`cq_drift.py`: a gradual change in the C-Q slope, 1995-2025, on the 77 records (calibrated "
                      "bootstrap, B = 499), with the default and the robust mean model.",
                      [dict(args=[US + "cq_drift.py", "{out}/cq", "{data}/cache", "499"],
                            smoke_args=[US + "cq_drift.py", "{out}/cq", "{data}/cache", "19"],
                            stdout="cq_drift_output.txt"),
                       dict(args=[US + "cq_drift.py", "{out}/cq", "{data}/cache", "499", "--robust"],
                            smoke_args=[US + "cq_drift.py", "{out}/cq", "{data}/cache", "19", "--robust"],
                            stdout="cq_drift_robust_output.txt")],
                      {"cq_drift_output.txt": US + "cq_drift_output.txt",
                       "cq_drift_robust_output.txt": US + "cq_drift_robust_output.txt",
                       "cq/cq_drift_rows.csv": US + "cq_drift_rows.csv",
                       "cq/cq_drift_robust_rows.csv": US + "cq_drift_robust_rows.csv"})}),
    "R05": dict(title="Regional pooling, Chesapeake", section="§8", data="usgs", smoke_env=SMOKE_SITES,
                notes="Regional Kendall and the multisite Mann-Kendall test are added under NEW_METHODS_PROTOCOL.md.",
                methods={
        "fgta_wq": _r("10_fgta_wq/R05_regional.ipynb", "fgta_wq: regional pooling on the 9 Chesapeake rivers",
                      "`regional.py`: `fgta_wq.regional_test` per constituent over the 9 Chesapeake sites, B = 499 or "
                      "more, for a seed error of 0.05 standard errors.",
                      [dict(args=[US + "regional.py", "{data}/cache", "499", "0.05"],
                            smoke_args=[US + "regional.py", "{data}/cache", "19"], stdout="regional_output.txt")],
                      {"regional_output.txt": US + "regional_output.txt"},
                      files=[US + "regional_rows.csv", US + "regional_sites.csv"])}),
    "R06": dict(title="Site reports, 78 records", section="§16", data="usgs", smoke_env=SMOKE_SITES, methods={
        "fgta_wq": _r("10_fgta_wq/R06_site_reports.ipynb", "fgta_wq: site report on every record",
                      "`site_reports.py`: `fgta_wq.site_report` with the package defaults on the 78 records (at most "
                      "60% censored), B = 499: `results_table.md`, `results_rows.csv`, `site_reports.md`.",
                      [dict(args=[US + "site_reports.py", "{workers}", "499"],
                            smoke_args=[US + "site_reports.py", "{workers}", "19"],
                            env={"USGS_CACHE": "{data}/cache", "REPORT_OUT": "{out}/reports"},
                            stdout="site_reports_output.txt")],
                      {"site_reports_output.txt": US + "site_reports_output.txt",
                       "files/usgs/results_table.md": US + "results_table.md",
                       "files/usgs/results_rows.csv": US + "results_rows.csv"},
                      files=[US + "results_rows.csv", US + "results_table.md", US + "site_reports.md"])}),
    "R07": dict(title="Specification range", section="§17", data="usgs", smoke_env=SMOKE_SITES, methods={
        "fgta_wq": _r("10_fgta_wq/R07_specification_range.ipynb", "fgta_wq: trend conclusions under alternative settings",
                      "`specification_range.py`: the trend tests under alternative analysis settings (the multiverse), "
                      "77 records, B = 299.",
                      [dict(args=[US + "specification_range.py", "run", "{out}/spec", "{data}/cache"],
                            smoke_args=[US + "specification_range.py", "run", "{out}/spec", "{data}/cache", "19"]),
                       dict(args=[US + "specification_range.py", "score", "{out}/spec"],
                            stdout="specification_range_output.txt")],
                      {"specification_range_output.txt": US + "specification_range_output.txt"},
                      files=[US + "specification_range_rows.csv"])}),
    "R08": dict(title="Monitoring design check", section="§4", data="usgs", smoke_env=SMOKE_SITES, methods={
        "fgta_wq": _r("10_fgta_wq/R08_monitoring_design_check.ipynb",
                      "fgta_wq: the whole record's detectable trend predicted from its first half",
                      "`monitoring_design_check.py`: for every record spanning at least 20 years.",
                      [dict(args=[US + "monitoring_design_check.py", "{data}/cache", "{workers}"],
                            stdout="monitoring_design_check_output.txt")],
                      {"monitoring_design_check_output.txt": US + "monitoring_design_check_output.txt"},
                      files=[US + "monitoring_design_check_rows.csv"])}),
    "R09": dict(title="Seasonal noise variance", section="§12", data="usgs", smoke_env=SMOKE_SITES, methods={
        "fgta_wq": _r("10_fgta_wq/R09_seasonal_variance.ipynb", "fgta_wq: seasonal noise variance in real records",
                      "`seasonal_variance.py`: how much the noise variance changes with season, and the power that "
                      "modelling it could add.",
                      [dict(args=[US + "seasonal_variance.py", "{data}/cache", "{workers}"],
                            stdout="seasonal_variance_output.txt")],
                      {"seasonal_variance_output.txt": US + "seasonal_variance_output.txt"})}),
    "R13": dict(title="Out-of-sample test, 25 sites", section="§18", data="usgs", smoke_env=SMOKE_SITES,
                notes="Pre-registered in validation/holdout/PROTOCOL.md; RESULTS.md reports the outcome.",
                methods={
        "fgta_wq": _r("10_fgta_wq/R13_holdout.ipynb", "fgta_wq on the 25 out-of-sample sites: placebo and injected changes",
                      "With FGTA_SITES=holdout: `holdout/inventory.py`, then `trend_designs.py placebo` and `score` "
                      "(the placebo test of each flow design), then `injected_trends.py run` (2 workers, as "
                      "documented, B = 499) and `score`.",
                      [dict(args=["holdout/inventory.py", "{data}/cache"], env={"FGTA_SITES": "holdout"},
                            stdout="inventory_output.txt"),
                       dict(args=[US + "trend_designs.py", "placebo", "{out}/td", "{data}/cache"],
                            smoke_args=[US + "trend_designs.py", "placebo", "{out}/td", "{data}/cache", "19"],
                            env={"FGTA_SITES": "holdout"}),
                       dict(args=[US + "trend_designs.py", "score", "{out}/td"], env={"FGTA_SITES": "holdout"},
                            stdout="placebo_output.txt"),
                       dict(args=[US + "injected_trends.py", "run", "{out}/inj", "{data}/cache", "2", "499"],
                            smoke_args=[US + "injected_trends.py", "run", "{out}/inj", "{data}/cache", "2", "19"],
                            env={"FGTA_SITES": "holdout"}),
                       dict(args=[US + "injected_trends.py", "score", "{out}/inj"], env={"FGTA_SITES": "holdout"},
                            stdout="injected_output.txt")],
                      {"inventory_output.txt": "holdout/inventory_output.txt",
                       "placebo_output.txt": "holdout/placebo_output.txt",
                       "injected_output.txt": "holdout/injected_output.txt"},
                      files=["holdout/trend_designs_placebo_rows.csv", "holdout/injected_trends_rows.csv"])}),
})

FETCH_USGS = """
import os, re, sys
from pathlib import Path
V, cache, keep = sys.argv[1], Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
sys.path.insert(0, V + "/usgs")
import usgs_data as ud
n = 0
for wq, q, lab in ud.SITES:
    if keep and not re.fullmatch(keep, lab):
        continue
    ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    for sp, (pcode, _) in ud.SPECIES.items():
        n += len(ud.fetch_samples(wq, pcode, ud.WQ0, ud.WQ1, cache))
print(os.environ.get("FGTA_SITES") or "development", "sites: samples rows", n)
"""

DATA = {
    "usgs": dict(
        study="R01", notebook="01_data/R01_usgs_records.ipynb",
        title="R01 inputs: the USGS development and out-of-sample records",
        about=("Downloads, with the original functions of `validation/usgs/usgs_data.py`, the discrete samples (USGS "
               "Samples API, 1995-2025) of 8 constituents and the daily discharge (NWIS, 1985-2025) at the 10 "
               "development sites (9 Chesapeake Bay tributaries and the Kansas River) and the 25 out-of-sample sites "
               "of validation/holdout/PROTOCOL.md, and freezes the downloads. Studies R01-R09, R13, R16 and W01-W03 "
               "use them. The USGS revises records, so a later download can differ slightly from the one behind the "
               "committed results: the checksums say whether it does."),
        commands=[dict(code=FETCH_USGS, args=["{V}", "{data}/cache"], smoke_args=["{V}", "{data}/cache", "Choptank"]),
                  dict(code=FETCH_USGS, args=["{V}", "{data}/cache"], env={"FGTA_SITES": "holdout"},
                       smoke_args=["{V}", "{data}/cache", "Merrimack"])],
        freeze={"usgs_cache": ["cache/*.csv.gz"]}),
}


# ====================================================================== further data sources

FETCH_NATIONAL = """
import io, json, sys, urllib.request, zipfile
from pathlib import Path
import pandas as pd
V, d, smoke = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "1"
sys.path.insert(0, V + "/usgs")
import national_trends as nt
UA = {"User-Agent": "fgta-wq-research/0.1"}
ITEMS = {"582c7406e4b04d580bd377e2": ("INFO.zip", "Sample.zip"), "582c7affe4b04d580bd37805": ("bootOut.csv",)}
SIZES = {"Sample.zip": 188294590}
raw = d / "raw"
raw.mkdir(parents=True, exist_ok=True)
for item, names in ITEMS.items():
    meta = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"https://www.sciencebase.gov/catalog/item/{item}?format=json", headers=UA), timeout=120).read())
    for f in meta["files"]:
        if f["name"] in names and not (raw / f["name"]).exists():
            with urllib.request.urlopen(urllib.request.Request(f["url"], headers=UA), timeout=1800) as r, \\
                    open(raw / (f["name"] + ".part"), "wb") as fo:
                while chunk := r.read(1 << 20):
                    fo.write(chunk)
            (raw / (f["name"] + ".part")).rename(raw / f["name"])
for n, size in SIZES.items():
    assert (raw / n).stat().st_size == size, f"{n} is not the release file"
(d / "bootOut.csv").write_bytes((raw / "bootOut.csv").read_bytes())
R = nt.records(d / "bootOut.csv")
with zipfile.ZipFile(raw / "INFO.zip") as z:
    names = [n for n in z.namelist() if n.endswith("_INFO.csv")]
    z.extractall(d, names)
cols = ["Site_no", "paramShortName", "Gage_number", "qUnit", "drainSqKm", "bootBreak", "blockLength", "nBoot",
        "windowY", "windowQ", "windowS", "paStart", "paLong", "state_cd", "dec_lat_va", "dec_long_va"]
I = pd.concat([pd.read_csv(d / n, dtype=str) for n in sorted(names)], ignore_index=True)[cols]
I.to_csv(d / "info.csv", index=False)       # the 16 columns of every INFO file (the file national_trends.py reads)
want = {f"Sample/{p}_{s}_Sample.csv" for s, p in zip(R.Site_no, R.param_nm)}
with zipfile.ZipFile(raw / "Sample.zip") as z:
    z.extractall(d, sorted(want & set(z.namelist())))
I.head(3).to_csv(d / "info_smoke.csv", index=False)
print(f"{len(R)} accepted trends; {len(want)} sample files; {len(I)} INFO rows")
"""

FETCH_CAMELS = """
import io, sys, urllib.request, zipfile
from pathlib import Path
d = Path(sys.argv[1]) / "camels_nz"
d.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "fgta-wq-research/0.1"}
# CAMELS-NZ (Bushra et al. 2025, figshare article 28827644, CC BY 4.0): catchment information and daily streamflow
for url in ("https://ndownloader.figshare.com/files/56902355", "https://ndownloader.figshare.com/files/56902373"):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=1800) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for n in z.namelist():
        if n.endswith(".csv"):
            (d / Path(n).name).write_bytes(z.read(n))
print(len(list(d.glob("*.csv"))), "CAMELS-NZ files")
"""

PICK_ONE = """
import shutil, sys
from pathlib import Path
src, dest = Path(sys.argv[1]), Path(sys.argv[2])
fs = sorted(src.rglob("*.xlsx"))
assert len(fs) == 1, f"expected one workbook in {src}, found {[f.name for f in fs]}"
dest.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(fs[0], dest)
print("copied", fs[0].name, "to", dest)
"""

DATA.update({
    "national": dict(
        study="R14", notebook="01_data/R14_national_trends_records.ipynb",
        title="R14 inputs: the USGS national trend releases and their flows",
        about=("Downloads the two USGS data releases of De Cicco et al. (2017, ScienceBase 582c7406e4b04d580bd377e2, "
               "input: INFO.zip and Sample.zip; 582c7affe4b04d580bd37805, output: bootOut.csv), keeps the sample "
               "files of the accepted trends, writes `info.csv` (the 16 columns of every INFO file, the table "
               "`national_trends.py` reads), and downloads the NWIS daily discharge of every trend gauge with "
               "`national_trends.py flows`. W04 draws its templates from the same releases."),
        commands=[dict(code=FETCH_NATIONAL, args=["{V}", "{data}/national", "0"],
                       smoke_args=["{V}", "{data}/national", "1"]),
                  dict(args=[US + "national_trends.py", "flows", "{data}/national/info.csv", "{data}/national/flow"],
                       smoke_args=[US + "national_trends.py", "flows", "{data}/national/info_smoke.csv",
                                   "{data}/national/flow"])],
        freeze={"national": ["national/bootOut.csv", "national/info.csv", "national/INFO/*.csv",
                             "national/Sample/*.csv", "national/flow/*.csv.gz", "national/flow/*.csv"]}),
    "nz": dict(
        study="N04", notebook="01_data/N04_nz_records.ipynb",
        title="N04 inputs: New Zealand council and LAWA records, CAMELS-NZ flows",
        about=("CAMELS-NZ daily flow and catchment information (figshare 28827644, CC BY 4.0); the councils' samples "
               "from their Hilltop servers (`nz/inventory.py`, which also pairs sites with gauges); the LAWA North "
               "Island monitoring workbooks converted by `nz/lawa_data.py prep`; LAWA's published trend workbook; "
               "and the South Island samples of the `fixcheck` check (fetched by its first `south` run). "
               "Studies N04-N12 and R16 use them.\n\n"
               "**Before running:** put the three \"LAWA River Water Quality Monitoring Data_North Island\" "
               "workbooks (LAWA download files of 28 October 2026, lawa.org.nz) in "
               "`<shared folder>/sources/lawa_workbooks/`, and LAWA's river state and trend results workbook "
               "(published 27 October 2026, sheet \"Trend Results\") in `<shared folder>/sources/lawa_trends/`.\n\n"
               "**If Tasman's server is down** (envdata.tasman.govt.nz; the other five councils answer), put "
               "`tasman_copy_2026-12-20.zip` in `<shared folder>/sources/`. It holds the same requests' answers, saved on "
               "20 December 2026, and is used only if its checksum is the recorded one. No Tasman record passes the "
               "selection rules, so no study's numbers depend on it."),
        saved_copies=[dict(what="Tasman District Council's Hilltop answers", pattern="tasman_copy*.zip", dest="nz",
                           date="20 December 2026", note="nz/saved_copies.txt",
                           sha256="be7f3cad1c942944fee919e7319873cd810f3200dc9451a02e2c1d0566909b74")],
        from_drive={"lawa_workbooks": "sources/lawa_workbooks", "lawa_trends": "sources/lawa_trends"},
        from_drive_help=("put the LAWA workbooks in sources/lawa_workbooks/ and the LAWA trend results workbook in "
                         "sources/lawa_trends/ of the shared folder (see the notebook's introduction)"),
        commands=[dict(code=FETCH_CAMELS, args=["{data}/nz"]),
                  dict(args=["nz/inventory.py", "{data}/nz"], smoke="import"),
                  dict(args=["nz/lawa_data.py", "prep", "{data}/lawa_workbooks", "{data}/nz"]),
                  dict(code=PICK_ONE, args=["{data}/lawa_trends", "{data}/nz/lawa_trends.xlsx"]),
                  dict(args=["nz/fixcheck_check.py", "south", "{data}/nz", "{workers}"], smoke="import")],
        freeze={"nz": ["nz/camels_nz/*.csv", "nz/nz_sites/*", "nz/nz_mlists/*", "nz/nz_wq/*", "nz/lawa/*",
                       "nz/lawa_trends.xlsx", "nz/saved_copies.txt", "nz/fixcheck/*.csv", "nz/fixcheck/samples/*"]}),
    "mcdowell": dict(
        study="N01", notebook="01_data/N01_sensor_records.ipynb",
        title="N01 inputs: the McDowell et al. (2025) sensor records",
        about=("The 10-15-minute nitrate, turbidity, total phosphorus and discharge records published with McDowell "
               "et al. (2025), Communications Earth & Environment, doi:10.1038/s43247-025-02238-9 (data linked from "
               "its Data availability statement), prepared by `nz/high_frequency_loads.py prep`.\n\n"
               "**Before running:** put the two workbooks \"Nitrate, flow high freq data.xlsx\" and \"Turbidity flow "
               "and total P high freq data.xlsx\" in `<shared folder>/sources/mcdowell_2025/`."),
        from_drive={"mcdowell": "sources/mcdowell_2025"},
        from_drive_help="put the two McDowell et al. (2025) workbooks in sources/mcdowell_2025/ of the shared folder",
        commands=[dict(args=["nz/high_frequency_loads.py", "prep", "{data}/mcdowell", "{data}/hf"])],
        freeze={"hf": ["hf/*.csv.gz", "hf/*.csv"]}),
})

NZ = "nz/"
LAWA_X = "{data}/nz/lawa_trends.xlsx"
LAWA_CSV = "{data}/nz/lawa"
DMR_NOTE = ("The selection stage reads the EPA's bulk discharge-monitoring files for every state and fiscal year "
            "2009-2026 (tens of gigabytes) and an outfall layer cut by hand; it is not rerun. The committed "
            "selections (cases and controls) are the inputs, and every river record, test and score is rerun.")

STUDIES.update({
    "R10": dict(title="Long sensor records", section="§19", methods={
        "fgta_wq": _fg("10_fgta_wq/R10_sensor_longrecord.ipynb",
                       "fgta_wq: monthly-mean trend test on long USGS sensor records (stage 2)",
                       "`sensor_catalogue_lengths.py` (NWIS catalogue metadata only), then `sensor_longrecord.py` "
                       "stage 2 of LONG_RECORD_PROTOCOL.md: version L2 with L* = 5 years (stage 1's result), "
                       "selection from the NWIS catalogue, 12 placebos x 2 designs per record (B = 199).",
                       [dict(args=[US + "sensor_catalogue_lengths.py", "{out}/catalogue"], smoke="import",
                             stdout="sensor_catalogue_lengths_output.txt"),
                        dict(args=[US + "sensor_longrecord.py", "select", "{out}/w", "L2", "5"], smoke="import"),
                        dict(args=[US + "sensor_longrecord.py", "run", "{out}/w", "{workers}"], smoke="import"),
                        dict(args=[US + "sensor_longrecord.py", "score", "{out}/w"], smoke="import",
                             stdout="sensor_longrecord_output.txt")],
                       {"sensor_catalogue_lengths_output.txt": US + "sensor_catalogue_lengths_output.txt",
                        "sensor_longrecord_output.txt": US + "sensor_longrecord_output.txt"})}),
    "R11": dict(title="Load bands on USGS sensor records", section="§19", methods={
        "fgta_wq": _fg("10_fgta_wq/R11_load_bands.ipynb", "fgta_wq: load bands against true loads from nitrate sensors",
                       "`load_bands.py` (LOAD_BANDS_PROTOCOL.md): catalogue, downloads and selection, then the bands "
                       "against the loads computed from the 15-minute records.",
                       [dict(args=[US + "load_bands.py", "select", "{out}/w"], smoke="import"),
                        dict(args=[US + "load_bands.py", "run", "{out}/w", "{workers}"], smoke="import"),
                        dict(args=[US + "load_bands.py", "score", "{out}/w"], smoke="import",
                             stdout="load_bands_output.txt")],
                       {"load_bands_output.txt": US + "load_bands_output.txt"},
                       files=[US + "load_bands_rows.csv"])}),
    "R12": dict(title="Weekly grabs and the nitrate follow-up", section="§3", methods={
        "fgta_wq": _fg("10_fgta_wq/R12_weekly_grab.ipynb", "fgta_wq and Haar: weekly and fortnightly grab records",
                       "`weekly_grab.py` (WEEKLY_GRAB_PROTOCOL.md and WEEKLY_NITRATE_PROTOCOL.md): selection of sets "
                       "N, S and NS from the NWIS catalogue (windows ending 30 September 2025, as amended before any "
                       "value was looked at), the real-record runs, the simulations S1 and S2, and both scorings.",
                       [dict(args=[US + "weekly_grab.py", "select", "N", "{out}/w"], smoke="import"),
                        dict(args=[US + "weekly_grab.py", "select", "S", "{out}/w"], smoke="import"),
                        dict(args=[US + "weekly_grab.py", "select_ns", "{out}/w"], smoke="import"),
                        dict(args=[US + "weekly_grab.py", "run", "{out}/w", "{workers}"], smoke="import"),
                        dict(args=[US + "weekly_grab.py", "sim", "{out}/w", "{workers}"], smoke="import"),
                        dict(args=[US + "weekly_grab.py", "sim2", "{out}/w", "{workers}"], smoke="import"),
                        dict(args=[US + "weekly_grab.py", "score", "{out}/w"], smoke="import",
                             stdout="weekly_grab_scores.txt"),
                        dict(args=[US + "weekly_grab.py", "score_ns", "{out}/w"], smoke="import",
                             stdout="weekly_nitrate_scores.txt")],
                       {"weekly_grab_scores.txt": US + "weekly_grab_scores.txt",
                        "weekly_nitrate_scores.txt": US + "weekly_nitrate_scores.txt",
                        "w/selection_N.csv": US + "weekly_grab_selection_N.csv",
                        "w/selection_S.csv": US + "weekly_grab_selection_S.csv",
                        "w/selection_NS.csv": US + "weekly_nitrate_selection.csv"})}),
    "R14": dict(title="USGS published national trends", section="§15", data="national", methods={
        "fgta_wq": _fg("10_fgta_wq/R14_national_trends.ipynb",
                       "fgta_wq against the USGS's published WRTDS trends (Oelsner et al. 2017)",
                       "`national_trends.py` (NATIONAL_TRENDS_PROTOCOL.md): the data alignment check, then fgta_wq on "
                       "the samples of every accepted flow-normalised concentration trend (B = 199), scored against "
                       "the published likelihoods.",
                       [dict(args=[US + "national_trends.py", "check", "{data}/national/bootOut.csv",
                                   "{data}/national", "{data}/national/info.csv", "{data}/national/flow"],
                             smoke="import", stdout="national_trends_check.txt"),
                        dict(args=[US + "national_trends.py", "run", "{data}/national/bootOut.csv", "{data}/national",
                                   "{data}/national/info.csv", "{data}/national/flow", "{out}/runs", "{workers}"],
                             smoke="import"),
                        dict(args=[US + "national_trends.py", "score", "{data}/national/bootOut.csv", "{out}/runs"],
                             smoke="import", stdout="national_trends_output.txt")],
                       {"national_trends_output.txt": US + "national_trends_output.txt"})}),
    "R15": dict(title="Dated wastewater changes", section="§21", notes=DMR_NOTE, methods={
        "usgs_cases": _fg("10_fgta_wq/R15_dated_changes.ipynb",
                          "fgta_wq: step tests at dated wastewater upgrades (USGS records)",
                          "`dated_changes.py` (DATED_CHANGE_PROTOCOL.md with amendment A1): the step test on the "
                          "river record below each upgrade and at the control, the criteria K1 and K2, and the "
                          "analysis done after the result (labelled as such). " + DMR_NOTE,
                          [dict(code="import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)",
                                args=["{V}/usgs/dated_changes/selection_a1", "{out}/w"]),
                           dict(args=[US + "dated_changes.py", "run", "{out}/w", "{out}/cache", "{workers}"],
                                smoke="import"),
                           dict(args=[US + "dated_changes.py", "score", "{out}/w"], smoke="import",
                                stdout="score_output.txt"),
                           dict(args=[US + "dated_changes.py", "posthoc", "{out}/w", "{out}/cache"], smoke="import",
                                stdout="posthoc_output.txt")],
                          {"score_output.txt": US + "dated_changes/score_output.txt",
                           "posthoc_output.txt": US + "dated_changes/posthoc_output.txt"}),
        "wqp_cases": _fg("10_fgta_wq/R15_dated_changes_wqp.ipynb",
                         "fgta_wq: step tests at dated wastewater upgrades (state-agency records, Water Quality Portal)",
                         "`dated_changes_wqp.py` (DATED_CHANGE_WQP_PROTOCOL.md): the same test on state-agency "
                         "records from the Water Quality Portal. " + DMR_NOTE,
                         [dict(code="import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)",
                               args=["{V}/usgs/dated_changes_wqp/selection", "{out}/w"]),
                          dict(args=[US + "dated_changes_wqp.py", "run", "{out}/w", "{out}/cache", "{workers}"],
                               smoke="import"),
                          dict(args=[US + "dated_changes_wqp.py", "score", "{out}/w",
                                     "{V}/usgs/dated_changes/selection_a1/cases.csv"], smoke="import",
                               stdout="score_output.txt")],
                         {"score_output.txt": US + "dated_changes_wqp/score_output.txt"})}),
    "R16": dict(title="Sen placebo, revision (real records)", section="§2", data=["usgs", "nz"], methods={
        "sen_revision": _fg("10_fgta_wq/R16_sen_placebo_revision.ipynb",
                            "Studentised Sen test: real-record placebos (revision)",
                            "`sen_placebo_revision.py` on the placebo sets of the earlier tests: USGS development, "
                            "USGS out-of-sample, NZ councils and LAWA North Island (B = 199).",
                            [dict(args=[US + "sen_placebo_revision.py", "run", s, "{out}/" + s,
                                        "{data}/cache" if s in ("usgs", "holdout") else "{data}/nz", "{workers}"],
                                  smoke="import") for s in ("usgs", "holdout", "nz", "lawa")]
                            + [dict(args=[US + "sen_placebo_revision.py", "score", "usgs={out}/usgs",
                                          "holdout={out}/holdout", "nz={out}/nz", "lawa={out}/lawa"], smoke="import",
                                    stdout="sen_placebo_revision_output.txt")],
                            {"sen_placebo_revision_output.txt": US + "sen_placebo_revision_output.txt"},
                            pip=["mannks==0.8.0"])}),
    "R17": dict(title="Comparing two sites", section="§22", data="usgs", smoke_env=SMOKE_SITES, methods={
        "fgta_wq": _r("10_fgta_wq/R17_site_comparison.ipynb", "fgta_wq: comparing two sites (persistence, flow, memory)",
                      "`site_comparison.py`: the three two-site tests of `fgta_wq.compare_sites` (β, C-Q elasticity, "
                      "flow-memory timescale). Simulation cells for level, power and interval coverage, then the "
                      "level on the real designs of the 273 within-species pairs of the 9 Chesapeake rivers (10 null "
                      "datasets each) and the observed comparisons. B = 199. Protocol: "
                      "validation/simulation/SITE_COMPARISON_PROTOCOL.md.",
                      [dict(args=[SIM + "site_comparison.py", "sim", "{workers}"], cache=True,
                            smoke_args=[SIM + "site_comparison.py", "sim", "{workers}", "--smoke"]),
                       dict(args=[SIM + "site_comparison.py", "real", "{data}/cache", "{workers}"], cache=True,
                            smoke_args=[SIM + "site_comparison.py", "real", "{data}/cache", "{workers}", "--smoke"]),
                       dict(args=[SIM + "site_comparison.py", "report"],
                            smoke_args=[SIM + "site_comparison.py", "report", "--smoke"],
                            stdout="site_comparison_output.txt")],
                      {"site_comparison_output.txt": SIM + "site_comparison_output.txt"},
                      files=[SIM + "site_comparison_rows.csv", SIM + "site_comparison_real_rows.csv",
                             SIM + "site_comparison_rows_smoke.csv", SIM + "site_comparison_real_rows_smoke.csv"])}),
})

COPY = "import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)"
LW = NZ + "lawa/"


def _lawa(study, title, notebook, mtitle, about, commands, compare, files=(), data=("usgs", "nz"), pip=("mannks==0.8.0",),
          r=(), notes=None):
    m = _fg(notebook, mtitle, about, commands, compare, files, pip)
    if r:
        m["r"] = list(r)
    return {study: dict(title=title, section="§20", data=list(data), notes=notes, methods={"main": m})}


STUDIES.update({
    "N01": dict(title="Loads against high-frequency sensors", section="§19", data="mcdowell", methods={
        "fgta_wq": _fg("10_fgta_wq/N01_high_frequency_loads.ipynb",
                       "fgta_wq: load bands against loads from 10-15-minute sensor records",
                       "`high_frequency_loads.py run` and `score` on the McDowell et al. (2025) records (grab-like "
                       "samples drawn from the sensor records, the bands compared with the sensor loads).",
                       [dict(code=COPY, args=["{data}/hf", "{out}/w"]),
                        dict(args=[NZ + "high_frequency_loads.py", "run", "{out}/w", "{workers}"], smoke="import"),
                        dict(args=[NZ + "high_frequency_loads.py", "score", "{out}/w"], smoke="import",
                             stdout="high_frequency_loads_output.txt")],
                       {"high_frequency_loads_output.txt": NZ + "high_frequency_loads_output.txt"},
                       files=[NZ + "high_frequency_loads_rows.csv"])}),
    "N02": dict(title="Trend tests on sensor records", section="§19", data="mcdowell", methods={
        "fgta_wq": _fg("10_fgta_wq/N02_sensor_trends.ipynb", "fgta_wq: trend tests on daily sensor series",
                       "`sensor_trends.py` (SENSOR_PROTOCOL.md) on the same records as daily series, 2 workers of 2 "
                       "threads as documented.",
                       [dict(code=COPY, args=["{data}/hf", "{out}/w"]),
                        dict(args=[NZ + "sensor_trends.py", "run", "{out}/w", "2"], smoke="import"),
                        dict(args=[NZ + "sensor_trends.py", "score", "{out}/w"], smoke="import",
                             stdout="sensor_trends_output.txt")],
                       {"sensor_trends_output.txt": NZ + "sensor_trends_output.txt"})}),
    "N03": dict(title="Sensor spectra (two-slope check)", section="§19", data="mcdowell",
                notes="sensor_spectra.py needs the daily series that sensor_trends.py writes, so N03 runs it first.",
                methods={
        "fgta_wq": _fg("10_fgta_wq/N03_sensor_spectra.ipynb", "Exploratory two-slope spectrum check on sensor series",
                       "`sensor_trends.py run`, then `sensor_spectra.py run` and `score`.",
                       [dict(code=COPY, args=["{data}/hf", "{out}/w"]),
                        dict(args=[NZ + "sensor_trends.py", "run", "{out}/w", "2"], smoke="import"),
                        dict(args=[NZ + "sensor_spectra.py", "run", "{out}/w", "{workers}"], smoke="import"),
                        dict(args=[NZ + "sensor_spectra.py", "score", "{out}/w"], smoke="import",
                             stdout="sensor_spectra_output.txt")],
                       {"sensor_spectra_output.txt": NZ + "sensor_spectra_output.txt"})}),
    "N04": dict(title="Council records: inventory, site reports, placebo", section="§20", data="nz", methods={
        "fgta_wq": _fg("10_fgta_wq/N04_council_records.ipynb", "fgta_wq on New Zealand council records",
                       "`nz/inventory.py`, `nz_reports.py run` (B = 499) and `compare`, and the placebo test of "
                       "each flow design (`trend_designs.py` with FGTA_SITES=nz, B = 199).",
                       [dict(args=[NZ + "inventory.py", "{data}/nz"], smoke="import", stdout="inventory_output.txt"),
                        dict(args=[NZ + "nz_reports.py", "run", "{data}/nz", "{workers}", "499"],
                             env={"REPORT_OUT": "{out}/reports"}, smoke="import"),
                        dict(args=[NZ + "nz_reports.py", "compare"], env={"REPORT_OUT": "{out}/reports"},
                             smoke="import", stdout="compare_output.txt"),
                        dict(args=[US + "trend_designs.py", "placebo", "{out}/td", "{data}/nz", "199"],
                             env={"FGTA_SITES": "nz"}, smoke="import"),
                        dict(args=[US + "trend_designs.py", "score", "{out}/td"], env={"FGTA_SITES": "nz"},
                             smoke="import", stdout="placebo_output.txt")],
                       {"inventory_output.txt": NZ + "inventory_output.txt",
                        "compare_output.txt": NZ + "compare_output.txt",
                        "placebo_output.txt": NZ + "placebo_output.txt"},
                       files=[NZ + "inventory.csv", NZ + "results_rows.csv", NZ + "trend_designs_placebo_rows.csv"])}),
    "N05": dict(title="LAWA North Island: reports, regions, placebo, pooling", section="§20", data="nz", methods={
        "fgta_wq": _fg("10_fgta_wq/N05_lawa.ipynb", "fgta_wq on the LAWA North Island records",
                       "LAWA_PROTOCOL.md: `lawa_data.py inventory`, `nz_reports.py run` with FGTA_SITES=lawa "
                       "(B = 499), `lawa_regions.py describe`, `test`, `constituents` (exploratory) and `pool` "
                       "(B = 499 or more, for a seed error of 0.05 standard errors), and the placebo test of each flow design (B = 199).",
                       [dict(args=[NZ + "lawa_data.py", "inventory", "{data}/nz"], stdout="inventory_output.txt"),
                        dict(args=[NZ + "nz_reports.py", "run", "{data}/nz", "{workers}", "499"],
                             env={"FGTA_SITES": "lawa", "REPORT_OUT": "{out}/reports"}, smoke="import"),
                        dict(args=[NZ + "lawa_regions.py", "describe", "{data}/nz"], smoke="import",
                             stdout="describe_output.txt"),
                        dict(args=[NZ + "lawa_regions.py", "test"], smoke="import", stdout="test_output.txt"),
                        dict(args=[NZ + "lawa_regions.py", "constituents"], smoke="import",
                             stdout="constituents_output.txt"),
                        dict(args=[US + "trend_designs.py", "placebo", "{out}/td", "{data}/nz", "199"],
                             env={"FGTA_SITES": "lawa"}, smoke="import"),
                        dict(args=[US + "trend_designs.py", "score", "{out}/td"], env={"FGTA_SITES": "lawa"},
                             smoke="import", stdout="placebo_output.txt"),
                        dict(args=[NZ + "lawa_regions.py", "pool", "{data}/nz", "499", "{workers}", "0.05"], smoke="import",
                             stdout="regional_output.txt")],
                       {k: LW + k for k in ("inventory_output.txt", "describe_output.txt", "test_output.txt",
                                            "constituents_output.txt", "placebo_output.txt", "regional_output.txt")},
                       files=[LW + "inventory.csv", LW + "results_rows.csv", LW + "trend_designs_placebo_rows.csv",
                              LW + "regional_rows.csv"])}),
})
STUDIES.update(_lawa(
    "N06", "LAWA's published trends", "20_mann_kendall/N06_lwp_comparison.ipynb",
    "LWP-TRENDS (LAWA's published Kendall and Sen results) against fgta_wq",
    "`lawa_trend_comparison.py` (LWP_COMPARISON_PROTOCOL.md): fgta_wq on the monthly values behind each of LAWA's "
    "published river trends, compared with the published Kendall confidence and Sen slope.",
    [dict(args=[NZ + "lawa_trend_comparison.py", "run", LAWA_X, LAWA_CSV, "{out}/runs", "{workers}"], smoke="import"),
     dict(args=[NZ + "lawa_trend_comparison.py", "score", LAWA_X, "{out}/runs"], smoke="import",
          stdout="lwp_comparison_output.txt")],
    {"lwp_comparison_output.txt": LW + "lwp_comparison_output.txt"}, files=[LW + "lwp_comparison_rows.csv"],
    data=("nz",), pip=()))
STUDIES.update(_lawa(
    "N07", "Kendall placebo and other competitors", "20_mann_kendall/N07_kendall_placebo.ipynb",
    "Kendall tests (LWP-TRENDS, MannKS block and cycle bootstrap), GAMs, a structural model and fgta_wq on real placebos",
    "`kendall_placebo.py` (KENDALL_PLACEBO_PROTOCOL.md with amendment B): the agreement checks with MannKS, the "
    "placebo runs of the Kendall tests and of fgta_wq, then `competitors.py` (COMPETITORS_PROTOCOL.md): GAM with "
    "and without AR(1) errors (mgcv, `competitors_gam.R`), the basic structural model, on the same placebo draws. "
    "The comparison methods share the placebo draws, so they share this notebook.",
    [dict(args=[NZ + "kendall_placebo.py", "check", LAWA_X, LAWA_CSV], smoke="import", stdout="check_output.txt"),
     dict(args=[NZ + "kendall_placebo.py", "run", LAWA_X, LAWA_CSV, "{data}/cache", "{out}/runs", "{workers}"],
          smoke="import"),
     dict(args=[NZ + "kendall_placebo.py", "checkbb", LAWA_X, LAWA_CSV], smoke="import", stdout="checkbb_output.txt"),
     dict(args=[NZ + "kendall_placebo.py", "runbb", LAWA_X, LAWA_CSV, "{data}/cache", "{out}/runs", "{out}/runsbb",
                "{workers}"], smoke="import"),
     dict(args=[NZ + "kendall_placebo.py", "score", "{out}/runs", "{out}/runsbb"], smoke="import",
          stdout="kendall_placebo_output.txt"),
     dict(args=[NZ + "competitors.py", "prepare", LAWA_X, LAWA_CSV, "{data}/cache", "{out}/runs", "{out}/comp"],
          smoke="import"),
     dict(args=[NZ + "competitors.py", "gams", "{out}/comp", "{workers}"], smoke="import"),
     dict(args=[NZ + "competitors.py", "py", "{out}/comp", "{out}/runs", "{workers}"], smoke="import"),
     dict(args=[NZ + "competitors.py", "score", "{out}/comp", "{out}/runs"], smoke="import",
          stdout="competitors_output.txt")],
    {"kendall_placebo_output.txt": LW + "kendall_placebo_output.txt",
     "competitors_output.txt": LW + "competitors_output.txt"},
    files=[LW + "kendall_placebo_rows.csv", LW + "competitors_rows.csv"], r=("mgcv", "nlme")))
STUDIES.update(_lawa(
    "N08", "Censored placebo", "20_mann_kendall/N08_censored_placebo.ipynb",
    "LWP-TRENDS censored Kendall and fgta_wq censored on real placebos with non-detects",
    "`censored_placebo.py` (CENSORED_PLACEBO_PROTOCOL.md): the agreement check with MannKS, then the placebo runs.",
    [dict(args=[NZ + "censored_placebo.py", "check", LAWA_X, LAWA_CSV], smoke="import", stdout="check_output.txt"),
     dict(args=[NZ + "censored_placebo.py", "run", LAWA_X, LAWA_CSV, "{data}/cache", "{out}/runs", "{workers}"],
          smoke="import"),
     dict(args=[NZ + "censored_placebo.py", "score", "{out}/runs"], smoke="import",
          stdout="censored_placebo_output.txt")],
    {"censored_placebo_output.txt": LW + "censored_placebo_output.txt"}, files=[LW + "censored_placebo_rows.csv"]))
STUDIES.update(_lawa(
    "N09", "Sen placebo", "10_fgta_wq/N09_sen_placebo.ipynb", "Sen test (stage 1) on real LAWA placebos",
    "`sen_placebo.py` (checks S3 and S4 of SEN_SLOPE_PROTOCOL.md) on the LAWA records.",
    [dict(args=[NZ + "sen_placebo.py", "run", "{out}/runs", "{data}/nz", "{workers}"], env={"FGTA_SITES": "lawa"},
          smoke="import"),
     dict(args=[NZ + "sen_placebo.py", "score", "{out}/runs"], env={"FGTA_SITES": "lawa"}, smoke="import",
          stdout="sen_placebo_output.txt")],
    {"sen_placebo_output.txt": LW + "sen_placebo_output.txt"}, files=[LW + "sen_placebo_rows.csv"], data=("nz",)))
STUDIES.update(_lawa(
    "N10", "Trend continuation, stages 1 and 2", "20_mann_kendall/N10_trend_continuation.ipynb",
    "LWP-TRENDS Kendall and fgta_wq: do trends found in one decade continue into the next?",
    "`trend_continuation.py` (TREND_CONTINUATION_PROTOCOL.md) on the LAWA and USGS records, then "
    "`trend_continuation_stage2.py` (TREND_CONTINUATION_STAGE2_PROTOCOL.md).",
    [dict(args=[NZ + "trend_continuation.py", "nz", LAWA_CSV, "{out}/tc", "{workers}"], smoke="import"),
     dict(args=[NZ + "trend_continuation.py", "usgs", "{data}/cache", "{out}/tc", "{workers}"], smoke="import"),
     dict(args=[NZ + "trend_continuation.py", "score", "{out}/tc", LAWA_CSV + "/sites.csv"], smoke="import",
          stdout="trend_continuation_output.txt"),
     dict(args=[NZ + "trend_continuation_stage2.py", "prep", LAWA_CSV, "{data}/cache", "{out}/s2", "{workers}"],
          smoke="import"),
     dict(args=[NZ + "trend_continuation_stage2.py", "predict", "{out}/s2", "{workers}"], smoke="import"),
     dict(args=[NZ + "trend_continuation_stage2.py", "score", "{out}/s2", LAWA_CSV + "/sites.csv"], smoke="import",
          stdout="trend_continuation_stage2_output.txt")],
    {"trend_continuation_output.txt": LW + "trend_continuation_output.txt",
     "trend_continuation_stage2_output.txt": LW + "trend_continuation_stage2_output.txt"},
    files=[LW + "trend_continuation_rows.csv", LW + "trend_continuation_stage2_rows.csv",
           US + "trend_continuation_rows.csv"]))
STUDIES.update(_lawa(
    "N11", "fixcheck", "10_fgta_wq/N11_fixcheck.ipynb", "fgta_wq, OLS and GLS AR(1): the fixcheck check",
    "`fixcheck_check.py north`, `south` and `persistence` (FIXCHECK_PROTOCOL.md). The South Island pairs are the "
    "committed `fixcheck/south_pairs.csv`; `sites` (several thousand requests to the councils' servers) is not rerun, "
    "as documented.",
    [dict(args=[NZ + "fixcheck_check.py", "north", "{data}/nz", "{workers}"], smoke="import",
          stdout="north_output.txt"),
     dict(args=[NZ + "fixcheck_check.py", "south", "{data}/nz", "{workers}"], smoke="import",
          stdout="south_output.txt"),
     dict(args=[NZ + "fixcheck_check.py", "persistence", "{data}/nz", "{workers}"], smoke="import",
          stdout="persistence_output.txt")],
    {k: NZ + "fixcheck/" + k for k in ("north_output.txt", "south_output.txt", "persistence_output.txt")},
    files=[NZ + "fixcheck/north_rows.csv", NZ + "fixcheck/south_rows.csv"], data=("nz",), pip=()))
MP = NZ + "monitoring_power.py"
STUDIES.update(_lawa(
    "N12", "Can monitoring detect a 30% fall?", "10_fgta_wq/N12_monitoring_power.ipynb",
    "power to detect a fall, as McDowell et al. (2024) calculated it and with persistence",
    "`monitoring_power.py` (MONITORING_POWER_PROTOCOL.md): how often New Zealand's monitoring would detect a 30% fall "
    "in 5 or 20 years if every sample were independent, as McDowell et al. (2024) assumed, and with the persistence "
    "measured in the records. Results: `validation/nz/MONITORING_POWER_RESULTS.md`.\n\n"
    "**The first two sections need no data files** and take seconds. Change the settings and run the cell again. "
    "The last section reruns the whole study on the New Zealand records (run the N04 data notebook first; a few hours).",
    [dict(args=[MP, "gate", "{out}/w", "{workers}"], smoke="import"),
     dict(args=[MP, "fit", "{data}/nz", "{out}/w", "{workers}"], env={"FGTA_SITES": "lawa"}, smoke="import"),
     dict(args=[MP, "power", "{out}/w", "{workers}"], smoke="import"),
     dict(args=[MP, "check", "{out}/w", "{workers}"], smoke="import"),
     dict(args=[MP, "decades", LAWA_CSV, "{out}/w", "{workers}"], smoke="import"),
     dict(args=[MP, "package", "{out}/w", "{workers}"], smoke="import"),
     dict(args=[MP, "score", "{out}/w", LAWA_CSV + "/sites.csv"], smoke="import",
          stdout="monitoring_power_output.txt")],
    {"monitoring_power_output.txt": LW + "monitoring_power_output.txt"}, data=("nz",),
    pip=("komanawa-gw-detect-power==2.0.2",)))
STUDIES["N12"]["methods"]["main"]["intro"] = [
    ("md", "## 1. The published table, recomputed\n\nSamples a year needed to detect a 30% fall with 80% power: the "
           "medians published by McDowell et al. (2024, Table 2), and the textbook formula at their published median "
           "standard deviations (Table S5). Both treat every sample as independent."),
    ("code", 'sys.path.insert(0, REPO + "/validation/nz")\n'
             'from monitoring_power_explore import plot, published_table, what_if\n'
             'published_table()'),
    ("md", "## 2. Try your own plan\n\n"
           "- `sd`: standard deviation of the noise in natural-log units. Table S5 medians: NO3-N 0.87, NH4-N and TN "
           "0.50, DRP 0.47, TP 0.63, clarity 0.82, turbidity 1.0, *E. coli* 1.35.\n"
           "- `beta`: persistence. 0 is none; the median New Zealand record has about 0.8.\n"
           "- `white_share`: the part of the noise within a year that is independent from sample to sample (0 to 1).\n"
           "- `fall`: the total fall over the period, as a fraction.\n\n"
           "**How to read the figure.** Blue is the usual calculation. Green is the most any test could achieve when "
           "the noise wanders. Orange is how often an ordinary regression would report a fall, and the dotted line how "
           "often it would report one **when nothing has changed**."),
    ("code", 'settings = dict(sd=0.5, beta=0.8, white_share=0.2, fall=0.30, years=20)\n'
             'table = what_if(**settings)\n'
             'plot(table, title=", ".join(f"{k} {v}" for k, v in settings.items()))\n'
             'table.round(2)')]

WR = "wrtds/"
EGRET = ["EGRET"]
EGRET_NOTE = ("`egret_flux.R` calls WRTDSKalman with EGRET's default seed = NA, as the documented run did, so the "
              "WRTDS-K loads are one Monte Carlo draw and differ from the committed ones (and between reruns) by "
              "Monte Carlo noise. The script is run unchanged; W04C, which has a seed argument, is seeded.")
W01_WORK = "{results}/W01/wrtds_fgta/w"

STUDIES.update({
    "W01": dict(title="Prediction of held-out samples, development records", section="§15", data="usgs",
                smoke_env=SMOKE_SITES, methods={
        "wrtds_fgta": dict(**_fg("30_usgs/W01_compare_prediction.ipynb",
                                 "WRTDS, WRTDS-K and fgta_wq: cross-validated prediction on the development records",
                                 "`compare_prediction.py`: per-record inputs and folds, `wrtds.R` (WRTDS and WRTDS-K, "
                                 "EGRET) on every fold, fgta_wq's cross-validated predictions, and the scores. The "
                                 "methods share the folds, so they share this notebook; W02 and W03 reuse its work "
                                 "folder.",
                                 [dict(args=[WR + "compare_prediction.py", "prep", "{out}/w", "{data}/cache"]),
                                  dict(args=[WR + "compare_prediction.py", "wrtds", "{out}/w", "Rscript", "{workers}"],
                                       smoke="import"),
                                  dict(args=[WR + "compare_prediction.py", "fgta", "{out}/w", "{data}/cache",
                                             "{workers}"], smoke="import"),
                                  dict(args=[WR + "compare_prediction.py", "score", "{out}/w"], smoke="import",
                                       stdout="prediction_output.txt")],
                                 {"prediction_output.txt": WR + "prediction_output.txt"},
                                 files=[WR + "prediction_rows.csv", WR + "trend_rows.csv"]), r=EGRET)}),
    "W02": dict(title="Loads and flow-normalised change; generalised flow normalisation", section="§15",
                data="usgs", notes=EGRET_NOTE, methods={
        "wrtds_fgta": dict(**_fg("30_usgs/W02_loads_and_flow_normalisation.ipynb",
                                 "WRTDS, WRTDS-K, WRTDS GFN and fgta_wq: loads and flow-normalised change",
                                 "`loads_and_flow_normalisation.py` on W01's work folder (run W01 first): EGRET annual "
                                 "fluxes, fgta_wq load bands (rich and plain flow terms), flow-normalised change, and "
                                 "generalised flow normalisation (15-year moving flow window). " + EGRET_NOTE,
                                 [dict(code=COPY, args=[W01_WORK, "{out}/w"], smoke="skip_if_missing"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "egret", "{out}/w", "Rscript",
                                             "{workers}"], smoke="import"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "fgta", "{out}/w", "{data}/cache",
                                             "{workers}"], smoke="import"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "fgta_plain", "{out}/w",
                                             "{data}/cache", "{workers}"], smoke="import"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "score", "{out}/w"],
                                       smoke="import", stdout="loads_output.txt"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "score_fn", "{out}/w"],
                                       smoke="import", stdout="flow_normalised_output.txt"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "egret_gfn", "{out}/w", "Rscript",
                                             "{workers}"], smoke="import"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "fgta_gfn", "{out}/w",
                                             "{data}/cache", "{workers}"], smoke="import"),
                                  dict(args=[WR + "loads_and_flow_normalisation.py", "score_gfn", "{out}/w"],
                                       smoke="import", stdout="moving_window_output.txt")],
                                 {k: WR + k for k in ("loads_output.txt", "flow_normalised_output.txt",
                                                      "moving_window_output.txt")},
                                 files=[WR + "loads_rows.csv", WR + "flow_normalised_rows.csv",
                                        WR + "moving_window_rows.csv"]), r=EGRET)}),
    "W03": dict(title="Richer flow terms for prediction", section="§15", data="usgs", methods={
        "fgta_wq": _fg("10_fgta_wq/W03_prediction_flow_terms.ipynb",
                       "fgta_wq: prediction with richer flow terms",
                       "`prediction_flow_terms.py run`, `ablate` and `score` on W01's work folder (run W01 first; "
                       "the scores compare with W01's WRTDS and fgta_wq predictions).",
                       [dict(code=COPY, args=[W01_WORK, "{out}/w"], smoke="skip_if_missing"),
                        dict(args=[WR + "prediction_flow_terms.py", "run", "{out}/w", "{data}/cache", "{workers}"],
                             smoke="import"),
                        dict(args=[WR + "prediction_flow_terms.py", "ablate", "{out}/w", "{data}/cache", "{workers}"],
                             smoke="import"),
                        dict(args=[WR + "prediction_flow_terms.py", "score", "{out}/w"], smoke="import",
                             stdout="prediction_flow_terms_output.txt")],
                       {"prediction_flow_terms_output.txt": WR + "prediction_flow_terms_output.txt"},
                       files=[WR + "prediction_flow_terms_rows.csv"])}),
})

# ====================================================================== competitors: study 1 (β estimators), Hector

CP = "competitors/"
FETCH_RSCALING = """
import hashlib, io, sys, urllib.request, zipfile
from pathlib import Path
dest = Path(sys.argv[1])
url = "https://zenodo.org/api/records/5037581/files/RphlHbrt-rscaling-3c91aa69c10c-light.zip/content"
raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fgta-wq-research/0.1"}),
                             timeout=600).read()
assert hashlib.md5(raw).hexdigest() == "9167857a6e5fcc1d5fb1ec9b8472f4b2", "not the RScaling v1.0.0 archive"
z = zipfile.ZipFile(io.BytesIO(raw))
dest.mkdir(parents=True, exist_ok=True)
for n in z.namelist():
    if "/R/" in n and n.endswith(".R"):
        (dest / Path(n).name).write_bytes(z.read(n))
print("RScaling v1.0.0 (Zenodo 5037581, md5 9167857a...) R files in", dest)
"""
B = CP + "beta_estimators.py"
E3_ORDERS = ([], ["rev"], ["shuffle"], ["shuffle2"])
C01_NOTE = ("Two kinds of difference from the committed tables are expected. (1) E3 (CARFIMA, R package carfima) "
            "searches with a randomized optimizer and no seed, so its estimates differ run to run (disclosed in "
            "COMPETITORS_PROTOCOL.md, 26 December 2026); four copies share one output, as in the documented run, "
            "and the first row of a series is scored. (2) A few sections of the committed tables were tabulated "
            "outside the script and are not regenerated: 'S2 verdict with the second CARFIMA fit for repeated "
            "series' (it depends on which series the copies happened to fit twice) and 'R, each estimator on its own "
            "fits'. Section headers that described results are written here without the result.")
SC1 = "study1_scores.txt"
SCH = "study1_haar_scores.txt"

STUDIES.update({
    "C01": dict(title="Estimators of β (study 1)", section="§3", notes=C01_NOTE, methods={
        "main": dict(**_fg(
            "60_beta/C01_beta_estimators.ipynb",
            "β estimators E1-E5 and E5-RS: fgta_wq REML, Pyleoclim WWZ, CARFIMA, Lomb-Scargle, Haar (two implementations)",
            "`beta_estimators.py` (COMPETITORS_PROTOCOL.md, study 1): the E2 reproduction gate; designs S1 "
            "(simulated irregular sampling), S2 (the 120 head-to-head templates' sample dates; W04's inputs) and R "
            "(subsamples of the 32 USGS sensor records; W04C's inputs); E3 with `carfima_fit.R`; E5 (Haar, written "
            "here) and E5-RS (the authors' RScaling v1.0.0 code, sourced unchanged from Zenodo) with their gates. "
            "All estimators are scored on the same series, so they share this notebook. Run W04's and W04C's data "
            "notebooks first. " + C01_NOTE,
            [dict(inputs="W04", names=["w_records"], dest="{out}/h2h"),
             dict(inputs="W04C", names=["sites", "raw"], dest="{out}/sensor"),
             dict(args=[B, "gate", "{out}/gate", "{workers}"], smoke="import"),
             dict(args=[B, "score_gate", "{out}/gate"], smoke="import", stdout="gate_output.txt"),
             dict(args=[B, "s1", "{out}/s1", "{workers}"], smoke="import"),
             dict(args=[B, "s2", "{out}/s2", "{out}/h2h", "{workers}"], smoke="import"),
             dict(args=[B, "real_prep", "{out}/sensor", "{out}/real"], smoke="import"),
             dict(args=[B, "real", "{out}/real", "{workers}"], smoke="import"),
             dict(rscript=True, smoke="import",
                  parallel=[[CP + "carfima_fit.R", "{out}/s2/e3_input.csv", "{out}/s2/e3.csv", *o] for o in E3_ORDERS]),
             dict(rscript=True, smoke="import",
                  parallel=[[CP + "carfima_fit.R", "{out}/real/series.csv", "{out}/real/e3.csv", *o]
                            for o in E3_ORDERS]),
             dict(echo="# Study 1 scores (beta_estimators.py score_s1 / score_s2 / score_real), 26 December 2026",
                  stdout=SC1),
             dict(echo="\n## S2, paired (protocol rule)", stdout=SC1),
             dict(args=[B, "score_s2", "{out}/s2", "{out}/s2/e3.csv"], smoke="import", stdout=SC1),
             dict(echo="\n## S2, unpaired", stdout=SC1),
             dict(args=[B, "score_s2", "{out}/s2", "{out}/s2/e3.csv", "unpaired"], smoke="import", stdout=SC1),
             dict(echo="\n## S1", stdout=SC1),
             dict(args=[B, "score_s1", "{out}/s1"], smoke="import", stdout=SC1),
             dict(echo="\n## R", stdout=SC1),
             dict(args=[B, "score_real", "{out}/real"], smoke="import", stdout=SC1),
             # E5 (Haar) and E5-RS (RScaling)
             dict(args=[B, "haar_gate", "{out}/haar/gate", "{workers}"], smoke="import"),
             dict(args=[B, "haar", "s1", "{out}/haar/s1", "{workers}"], smoke="import"),
             dict(args=[B, "haar", "s2", "{out}/haar/s2", "{out}/h2h", "{workers}"], smoke="import"),
             dict(args=[B, "haar", "real", "{out}/haar/real", "{out}/real", "{workers}"], smoke="import"),
             dict(code=FETCH_RSCALING, args=["{out}/rscaling"]),
             dict(code="import os, sys; os.makedirs(sys.argv[1], exist_ok=True)", args=["{out}/haar/rs"]),
             dict(args=[B, "dump", "haar_gate", "{out}/haar/rs/haar_gate.csv"], smoke="import"),
             dict(args=[B, "dump", "s1", "{out}/haar/rs/s1.csv"], smoke="import"),
             dict(args=[B, "dump", "s2", "{out}/haar/rs/s2.csv", "{out}/h2h"], smoke="import"),
             dict(rscript=True, smoke="import",
                  args=[CP + "haar_rscaling.R", "{out}/rscaling", "{out}/haar/rs/haar_gate.csv",
                        "{out}/haar/rs/haar_gate_out.csv", "{workers}"]),
             dict(rscript=True, smoke="import",
                  args=[CP + "haar_rscaling.R", "{out}/rscaling", "{out}/haar/rs/s2.csv", "{out}/haar/rs/s2_out.csv",
                        "{workers}"]),
             dict(rscript=True, smoke="import",
                  args=[CP + "haar_rscaling.R", "{out}/rscaling", "{out}/real/series.csv",
                        "{out}/haar/rs/real_out.csv", "{workers}"]),
             dict(rscript=True, smoke="import",
                  args=[CP + "haar_rscaling.R", "{out}/rscaling", "{out}/haar/rs/s1.csv", "{out}/haar/rs/s1_out.csv",
                        "{workers}"]),
             dict(echo="# Study 1, E5 (Haar structure function), added by the protocol amendment of 27 December 2026"
                       "\n# beta_estimators.py score_haar_gate / score_s2 / score_s1 / score_real with --e5", stdout=SCH),
             dict(echo="\n## Gate", stdout=SCH),
             dict(args=[B, "score_haar_gate", "{out}/haar/gate"], smoke="import", stdout=SCH),
             dict(echo="\n## S2, paired", stdout=SCH),
             dict(args=[B, "score_s2", "{out}/s2", "{out}/s2/e3.csv", "--e5", "{out}/haar/s2"], smoke="import",
                  stdout=SCH),
             dict(echo="\n## S2, unpaired", stdout=SCH),
             dict(args=[B, "score_s2", "{out}/s2", "{out}/s2/e3.csv", "unpaired", "--e5", "{out}/haar/s2"],
                  smoke="import", stdout=SCH),
             dict(echo="\n## S1 (paired)", stdout=SCH),
             dict(args=[B, "score_s1", "{out}/s1", "--e5", "{out}/haar/s1"], smoke="import", stdout=SCH),
             dict(echo="\n## R, paired", stdout=SCH),
             dict(args=[B, "score_real", "{out}/real", "--e5", "{out}/haar/real"], smoke="import", stdout=SCH),
             dict(echo="\n# E5-RS (the authors' RScaling code; protocol amendment of 27 December 2026), with E5 "
                       "alongside\n\n## E5-RS gate", stdout=SCH),
             dict(args=[B, "score_haar_gate_rs", "{out}/haar/rs/haar_gate_out.csv"], smoke="import", stdout=SCH),
             dict(echo="\n## S2 with E5 and E5-RS, paired", stdout=SCH),
             dict(args=[B, "score_s2", "{out}/s2", "{out}/s2/e3.csv", "--e5", "{out}/haar/s2", "--e5rs",
                        "{out}/haar/rs/s2_out.csv"], smoke="import", stdout=SCH),
             dict(echo="\n## S2 with E5 and E5-RS, unpaired", stdout=SCH),
             dict(args=[B, "score_s2", "{out}/s2", "{out}/s2/e3.csv", "unpaired", "--e5", "{out}/haar/s2", "--e5rs",
                        "{out}/haar/rs/s2_out.csv"], smoke="import", stdout=SCH),
             dict(echo="\n## R with E5 and E5-RS, paired", stdout=SCH),
             dict(args=[B, "score_real", "{out}/real", "--e5", "{out}/haar/real", "--e5rs",
                        "{out}/haar/rs/real_out.csv"], smoke="import", stdout=SCH),
             dict(echo="\n## S1 with E5 and E5-RS, paired", stdout=SCH),
             dict(args=[B, "score_s1", "{out}/s1", "--e5", "{out}/haar/s1", "--e5rs", "{out}/haar/rs/s1_out.csv"],
                  smoke="import", stdout=SCH)],
            {"gate_output.txt": CP + "gate_output.txt", SC1: CP + SC1, SCH: CP + SCH},
            pip=["pyleoclim==1.3.1"]), r=["carfima", "zoo"])}),
    "C04": dict(title="Hector comparison", section="§15",
                notes=("Hector (hector-ts 3.2.3) is free for non-commercial use: it is installed from PyPI at run time "
                       "for this validation only, never vendored and never a dependency of fgta_wq."), methods={
        "main": _fg("50_other_fields/C04_hector.ipynb", "Hector (Bos et al. 2013) against fgta_wq: H1-H3",
                    "`hector_compare.py` (HECTOR_PROTOCOL.md): the gate, H1 (simulation, nulls and power), H2 "
                    "(real-residual nulls on the 120 head-to-head templates; W04's inputs) and H3 (Hector's β as E6 "
                    "on study 1's S2 and real subsamples; run C01 first), then the scores. Hector and fgta_wq run on "
                    "the same records, so they share this notebook.",
                    [dict(inputs="W04", names=["w_records"], dest="{out}/h2h"),
                     dict(args=[CP + "hector_compare.py", "gate", "{out}/w"], smoke="import",
                          stdout="hector_gate_output.txt"),
                     dict(args=[CP + "hector_compare.py", "sim", "{out}/w", "{workers}"], smoke="import"),
                     dict(args=[CP + "hector_compare.py", "real", "{out}/w", "{out}/h2h/rec", "{workers}"],
                          smoke="import"),
                     dict(args=[CP + "hector_compare.py", "beta", "{out}/w", "s2", "{out}/h2h", "{workers}"],
                          smoke="import"),
                     dict(args=[CP + "hector_compare.py", "beta", "{out}/w", "real", "{results}/C01/main/real",
                                "{workers}"], smoke="import"),
                     dict(args=[CP + "hector_compare.py", "score", "{out}/w"], smoke="import",
                          stdout="hector_scores.txt")],
                    {"hector_scores.txt": CP + "hector_scores.txt"}, pip=["hector-ts==3.2.3"])}),
})
