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
                             smoke_args=[SIM + "catchment_memory.py", "ttd", "2"],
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
                        dict(args=[SIM + "run_time.py", "2259", "499"], smoke="import", stdout="run_time_output.txt"),
                        dict(echo="\n# OMP_NUM_THREADS=4 python run_time.py 4132 499", stdout="run_time_output.txt"),
                        dict(args=[SIM + "run_time.py", "4132", "499"], env={"OMP_NUM_THREADS": "4"}, smoke="import",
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
                      [dict(args=[US + "placebo_calibration.py", "{out}/placebo", "{data}/cache"],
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
                      "`regional.py`: `fgta_wq.regional_test` per constituent over the 9 Chesapeake sites, B = 499.",
                      [dict(args=[US + "regional.py", "{data}/cache", "499"],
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
