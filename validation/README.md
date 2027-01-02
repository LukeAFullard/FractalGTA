# Validation

The evidence behind every claim in [docs/validation.md](../docs/validation.md). Each script writes, or prints, the
`*_output.txt` file next to it; the numbers in the documentation are copied from those files.

```
baselines.py      standard trend tests used for comparison (OLS, Seasonal Kendall, Hamed-Rao and long-memory Mann-Kendall,
                  block bootstrap, GLS with AR(1) errors) and simple censoring baselines
simulation/       simulated rivers with known truth: calibration, power, coverage
usgs/             78 real USGS records: placebo calibration, trend designs, standard site reports
holdout/          the out-of-sample test on 25 further USGS sites: protocol, inventory, results
nz/               New Zealand: loads against high-frequency sensor records; council records described and placebo-tested
wrtds/            the same records against WRTDS and WRTDS-K (EGRET, the USGS reference method)
competitors/      other estimators of β, and WRTDS with antecedent flow (WRTDSplus), under COMPETITORS_PROTOCOL.md
figures/          example figures used in the documentation
```

**Notebooks.** Every study is being moved to Colab notebooks, one per method, with frozen inputs and a record of
each run: [notebooks/](notebooks/README.md) and its [protocol](notebooks/PROTOCOL.md).

## Setup

```bash
pip install -e ".[dev,validation]"
```

Every script uses one core per process and runs its trials in parallel where it can. Set these before a run so
that NumPy does not oversubscribe the cores:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Simulation runs take from minutes to several hours on 4 cores, depending on the number of records and bootstrap
replicates. Most accept `CACHE=DIR`, which stores each finished record so an interrupted run resumes where it
stopped.

## Simulation studies (`simulation/`)

| Script | What it checks | docs/validation.md |
| :--- | :--- | :--- |
| `trend_calibration.py` | false-positive rate, power and interval coverage of the trend test | §2 |
| `standard_methods.py` | OLS, Seasonal Kendall, Hamed-Rao, long-memory Mann-Kendall (Hamed 2008), block bootstrap and AR(1) on the same records | §2 |
| `beta_accuracy.py` | bias and spread of the persistence estimate β | §3 |
| `detectable_trend.py` | the detectable trend each record reports against the true power; equivalence | §4 |
| `monitoring_design.py` | the detectable trend predicted for a planned schedule against the test's real power | §4 |
| `censoring.py` | tests with 30–50% non-detects and changing reporting limits | §5 |
| `known_date_power.py` | power for a step at a known date against a linear trend | §6 |
| `change_tests.py` | concentration–flow slope changes: drift and dated step | §6 |
| `step_scan.py` | unknown-date step scan: false positives, power, date and size intervals | §7 |
| `regional_pooling.py` | pooled regional tests under correlated noise | §8 |
| `pooling_weights.py` | how much the pooled estimate depends on the random draws, and two other ways to set the weights ([protocol](simulation/POOLING_WEIGHTS_PROTOCOL.md), [results](simulation/POOLING_WEIGHTS_RESULTS.md)) | §8 |
| `aggregate_direction.py` | confidence that most sites change in one direction (Snelder et al. C_T) | §8 |
| `decomposition_recovery.py` | recovery of the flow, storage, trend and slow components | §9 |
| `uncertainty_bands.py` | coverage of the daily component and load bands | §10 |
| `flow_normalised_change.py` | flow-normalised flux and concentration change | §10 |
| `moving_flow_window.py` | flow normalisation with a moving flow window | §10 |
| `catchment_memory.py` | flow memory, travel-time washout limits, flow-independent share | §11 |
| `robust_noise.py` | the robust noise option under noise shapes outside the model | §12 |
| `run_time.py` | run time and peak memory of one site report by record length | user guide §14 |
| `steep_long_periods.py` | noise that steepens beyond a few years: false positives by break period, warning check, placebo visibility | §12 |
| `stress_tests.py` | white-noise-dominated records, seasonal variance and one-sided dips, default and robust | §12 |
| `twoslope_calibration.py` | the two-slope noise option for dense records: its pre-written check, which it failed | §19 |
| `twoslope_*.py` (others) | exploratory study of that failure, selection rules and alternatives: [TWOSLOPE_STUDY.md](simulation/TWOSLOPE_STUDY.md) | §19 |
| `twoslope_engine.py` | the engine with the failed two-slope option, kept only so the scripts above run; not part of the package | §19 |
| `long_record.py`, `long_record_report.py` | long sensor records: trend on calendar-month means, stage 1 (simulation and accuracy grid) of the [protocol](simulation/LONG_RECORD_PROTOCOL.md) | §19 |
| `comparison_rivers.py` | a change at a known date judged against comparison rivers: simulation ([protocol and result](simulation/COMPARISON_RIVERS_PROTOCOL.md)) | §6 |
| `long_beta.py` | long sensor records: coverage of the 95% interval of the long-period β from monthly means ([protocol](simulation/LONG_BETA_PROTOCOL.md)) | §19 |

Run with the defaults used in the documentation, for example:

```bash
python validation/simulation/trend_calibration.py > validation/simulation/trend_calibration_output.txt
```

```bash
python validation/simulation/pooling_weights.py gates WORK 4      # then seeds and seeds20 (about 6 hours in all), each resumable
```

```bash
python validation/simulation/pooling_weights.py score validation/simulation/pooling_weights > validation/simulation/pooling_weights/output.txt
```

```bash
python validation/usgs/regional.py CACHE 499 0.05 second            # second seed, as a check; also lawa_regions.py pool CACHE 499 4 0.05 second
```

```bash
python validation/simulation/pooling_rerun.py > validation/simulation/pooling_weights/rerun_output.txt      # old, new and second-seed values
```

```bash
python validation/simulation/catchment_memory.py flow > validation/simulation/catchment_memory_flow_output.txt
```

Each script's docstring gives its arguments (number of records, bootstrap replicates) and settings.

## Real rivers (`usgs/`)

The data are 10 USGS sites (9 Chesapeake Bay tributaries and the Kansas River) and 8 constituents (NO3, NH4,
TP, SRP, SSC, turbidity, dissolved oxygen, DOC), 1995–2025, with daily discharge from 1985. `usgs_data.py`
downloads samples from the USGS Samples API and daily flow from NWIS on first use and caches them as compressed
CSV in the directory you give (a few MB).

| Script | What it checks | docs/validation.md |
| :--- | :--- | :--- |
| `placebo_calibration.py` | false-positive rate on real rivers, with a random signal that cannot be related to them | §13 |
| `trend_designs.py` | the same for each `site_report` flow design (and with no flow terms), and their detectable trends | §13 |
| `injected_trends.py` | known changes (gradual, step, effluent-like) added to the real records: found, dated and sized? | §14 |
| `cq_drift.py` | drift of the concentration–flow slope on real rivers | §6 |
| `regional.py` | regional pooling on the 9 Chesapeake rivers, with as many draws as the seed error asks for (499 0.05; about 4 hours) | §8 |
| `site_reports.py` | `site_report` on all 78 records: `results_table.md`, `site_reports.md` | §16 |
| `specification_range.py` | the trend tests under alternative analysis settings | §17 |
| `monitoring_design_check.py` | the whole record's detectable trend predicted from its first half | §4 |
| `seasonal_variance.py` | how much the noise variance changes with season, and what modelling it could gain | §12 |
| `sensor_twoslope.py` | fresh-data test of the two-slope option on 21 USGS sensor sites ([protocol](usgs/SENSOR_TWOSLOPE_PROTOCOL.md)); sites chosen, not run, since the option failed in simulation | §19 |
| `comparison_rivers_real.py` | the same on the LAWA records at random dates (rows and output in `simulation/`) | §6 |
| `sensor_longrecord.py` | long sensor records, stage 2: placebo test of the monthly-mean trend test on 17 USGS sensor sites ([protocol](simulation/LONG_RECORD_PROTOCOL.md)) | §19 |
| `sensor_catalogue_lengths.py` | how long USGS sensor records are (catalogue metadata only) | §19 |

```bash
python validation/usgs/placebo_calibration.py WORK_DIR CACHE_DIR 4 199 > validation/usgs/placebo_calibration_output.txt
```

```bash
USGS_CACHE=CACHE_DIR python validation/usgs/site_reports.py 4 > validation/usgs/site_reports_output.txt
```

```bash
python validation/usgs/injected_trends.py run WORK_DIR CACHE_DIR 4 499
```

```bash
python validation/usgs/injected_trends.py score WORK_DIR > validation/usgs/injected_trends_output.txt
```

The injected-change study runs 340 reports (2–3 hours on 4 cores); both long runs resume where they stopped.

## Out-of-sample test (`holdout/`)

[PROTOCOL.md](holdout/PROTOCOL.md) fixes 25 further USGS sites, the tests and the pass criteria, written before
any of their data were downloaded; [RESULTS.md](holdout/RESULTS.md) reports the outcome (docs/validation.md §18).
The same scripts run on these sites when `FGTA_SITES=holdout` is set; their tables are then written to `holdout/`.

```bash
python validation/holdout/inventory.py CACHE_DIR > validation/holdout/inventory_output.txt
```

```bash
FGTA_SITES=holdout python validation/usgs/trend_designs.py placebo WORK_DIR CACHE_DIR
```

```bash
FGTA_SITES=holdout python validation/usgs/trend_designs.py score WORK_DIR > validation/holdout/placebo_output.txt
```

```bash
FGTA_SITES=holdout python validation/usgs/injected_trends.py run WORK_DIR CACHE_DIR 2 499
```

```bash
FGTA_SITES=holdout python validation/usgs/injected_trends.py score WORK_DIR > validation/holdout/injected_output.txt
```

Records of more than about 1,500 sample dates need several GB per process: run them with fewer workers (`NWORK`
for `trend_designs.py`, the worker count for `injected_trends.py`).

## Loads against sensor records (`nz/`)

`high_frequency_loads.py` uses the 10–15-minute nitrate, turbidity and discharge records published with McDowell et
al. (2025), "High flows contributed a large part of annual contaminant yields in New Zealand's rivers",
Communications Earth & Environment (doi:10.1038/s43247-025-02238-9; data linked from its Data availability
statement). Download the two workbooks "Nitrate, flow high freq data.xlsx" and "Turbidity flow and total P high freq
data.xlsx" into one directory, then (docs/validation.md §19; about 10 minutes on 4 cores):

```bash
python validation/nz/high_frequency_loads.py prep XLSX_DIR WORK_DIR
```

```bash
python validation/nz/high_frequency_loads.py run WORK_DIR 4
```

```bash
python validation/nz/high_frequency_loads.py score WORK_DIR > validation/nz/high_frequency_loads_output.txt
```

Trend tests on the same records, as daily series (protocol `nz/SENSOR_PROTOCOL.md`, results `nz/SENSOR_RESULTS.md`;
about 40 minutes with 2 workers of 2 threads), from the same WORK_DIR:

```bash
python validation/nz/sensor_trends.py run WORK_DIR 2
```

```bash
python validation/nz/sensor_trends.py score WORK_DIR > validation/nz/sensor_trends_output.txt
```

Exploratory two-slope spectrum check on the same daily series (about 2 hours on 4 cores; needs the sensor_trends.py
run first):

```bash
python validation/nz/sensor_spectra.py run WORK_DIR 4
```

```bash
python validation/nz/sensor_spectra.py score WORK_DIR > validation/nz/sensor_spectra_output.txt
```

## New Zealand council records (`nz/`)

Protocol: `nz/PROTOCOL.md`; results: `nz/RESULTS.md` (docs/validation.md §20). Download the CAMELS-NZ daily
streamflow and catchment-attribute archives (figshare article 28827644, CC BY 4.0) and unpack
`1.CAMELS_NZ_Catchment_information.csv` and the `daily_flow_station_id_<id>.csv` files into `CACHE/camels_nz/`.
The water-quality samples are read from the councils' Hilltop servers and cached in `CACHE`. Then (about 20
minutes on 4 cores):

```bash
python validation/nz/inventory.py CACHE > validation/nz/inventory_output.txt
```

```bash
python validation/nz/nz_reports.py run CACHE 4 499
```

```bash
python validation/nz/nz_reports.py compare > validation/nz/compare_output.txt
```

```bash
cd validation/usgs && FGTA_SITES=nz NWORK=4 python trend_designs.py placebo WORK CACHE 199
```

```bash
cd validation/usgs && FGTA_SITES=nz python trend_designs.py score WORK > ../nz/placebo_output.txt
```

### LAWA North Island records (`nz/`, `FGTA_SITES=lawa`)

Protocol: `nz/LAWA_PROTOCOL.md`; results: `nz/LAWA_RESULTS.md` (docs/validation.md §20). Put the three
"LAWA River Water Quality Monitoring Data_North Island" workbooks (LAWA download files, 28 October 2026) in
XLSX_DIR, and CAMELS-NZ in `CACHE/camels_nz/` as above. Then (about 2 hours on 4 cores):

```bash
python validation/nz/lawa_data.py prep XLSX_DIR CACHE
```

```bash
python validation/nz/lawa_data.py inventory CACHE > validation/nz/lawa/inventory_output.txt
```

```bash
FGTA_SITES=lawa python validation/nz/nz_reports.py run CACHE 4 499
```

```bash
python validation/nz/lawa_regions.py describe CACHE > validation/nz/lawa/describe_output.txt
```

```bash
python validation/nz/lawa_regions.py test > validation/nz/lawa/test_output.txt
```

```bash
python validation/nz/lawa_regions.py constituents > validation/nz/lawa/constituents_output.txt
```

```bash
cd validation/usgs && FGTA_SITES=lawa NWORK=4 python trend_designs.py placebo WORK CACHE 199
```

```bash
cd validation/usgs && FGTA_SITES=lawa python trend_designs.py score WORK > ../nz/lawa/placebo_output.txt
```

```bash
python validation/nz/lawa_regions.py pool CACHE 499 4 0.05 > validation/nz/lawa/regional_output.txt
```

### Can monitoring detect a 30% fall? (`nz/monitoring_power.py`)

Protocol: `nz/MONITORING_POWER_PROTOCOL.md`; results: `nz/MONITORING_POWER_RESULTS.md` (docs/validation.md §20); notebook
N12. CACHE as above. `gate` needs `pip install komanawa-gw-detect-power==2.0.2`, best in an environment of its own. About
90 minutes on 4 cores, most of it `package`. The row tables are in `nz/lawa/`, so scoring and the figure need only the last
two commands.

```bash
python validation/nz/monitoring_power.py gate OUT 4
```

```bash
FGTA_SITES=lawa python validation/nz/monitoring_power.py fit CACHE OUT 4
```

```bash
for s in power check package; do python validation/nz/monitoring_power.py $s OUT 4; done
```

```bash
python validation/nz/monitoring_power.py decades CACHE/lawa OUT 4
```

```bash
FGTA_SITES=lawa python validation/nz/monitoring_power_posthoc.py CACHE CACHE/lawa OUT 4
```

```bash
python validation/nz/monitoring_power.py score validation/nz/lawa CACHE/lawa/sites.csv > validation/nz/lawa/monitoring_power_output.txt
```

```bash
python validation/nz/monitoring_power_figure.py
```

### How often should a right model miss the next decade? (`nz/decade_misses.py`)

CSVDIR holds the prepared LAWA records, CACHE the New Zealand records with flow, and NATIONAL the US national data. About 50
minutes on 4 cores.

```bash
python validation/nz/decade_misses.py prep-nz CSVDIR OUT
```

```bash
FGTA_SITES=lawa python validation/nz/decade_misses.py prep-nzf CACHE OUT
```

```bash
python validation/nz/decade_misses.py prep-us NATIONAL OUT 4
```

```bash
for st in nzf nz us; do for s in fit same spread; do python validation/nz/decade_misses.py $s OUT $st 4; done; done
```

```bash
python validation/nz/decade_misses_score.py validation/nz/decade_misses
```

```bash
for st in us nz; do python validation/nz/decade_misses_posthoc.py OUT validation/nz/decade_misses $st 4; done
```

### Why do flow-adjusted trends change more between decades? (`nz/flow_misses.py`)

RAW is a folder for the downloads (about 30 minutes, from public services), OUT one for the pairs. RAW needs `seen_sites.json`, the list
of US sites in `decade_misses.py`'s pairs. The computation takes about 15 minutes on 4 cores.

```bash
for s in sites-us us england; do python validation/nz/flow_misses_data.py $s RAW; done
```

```bash
python validation/nz/flow_misses_data.py pairs RAW OUT 2 0
```

```bash
for s in noise same spread gate; do python validation/nz/flow_misses.py $s OUT 4; done
```

```bash
python validation/nz/flow_misses_score.py gate OUT
```

```bash
python validation/nz/flow_misses.py real OUT 4
```

```bash
python validation/nz/flow_misses_score.py real OUT
```

```bash
for s in run trends; do python validation/nz/flow_misses_posthoc.py $s OUT OUT 4; done
```

### River phosphate and sewage works (`nz/effluent_misses.py`)

Protocol: `nz/EFFLUENT_PROTOCOL.md`; results: `nz/EFFLUENT_RESULTS.md` (docs/validation.md §20). RAW as in the last section, with all
downloads made; OUT is a new folder. RAW/effluent needs two files made by hand, named in `nz/effluent_data.py`, and the
`register` step needs mdbtools. Downloads take about 20 minutes and the rest about 15 on 4 cores.

```bash
python validation/nz/flow_misses_data.py pairs RAW OUT 2 0.05
```

```bash
for s in works effluent register predict; do python validation/nz/effluent_data.py $s RAW OUT; done
```

```bash
for s in noise same spread; do python validation/nz/flow_misses.py $s OUT 4; done
```

```bash
python validation/nz/effluent_misses.py sim RAW OUT 4
```

```bash
for s in gate real; do python validation/nz/effluent_misses.py $s OUT 4; done
```

```bash
python validation/nz/effluent_misses.py score OUT
```

```bash
python validation/nz/effluent_posthoc.py OUT
```

The checks with other choices need, before `score`, for example
`python validation/nz/effluent_data.py predict RAW OUT _share_1 share=1`.

### A climate index in the trend model (`nz/climate_index.py`)

Protocol: `nz/CLIMATE_INDEX_PROTOCOL.md`; results: `nz/CLIMATE_INDEX_RESULTS.md` (docs/validation.md §20). CACHE as above.
INDEX holds `soi_3dp.dat` (Climatic Research Unit; the code checks that it is the file used) and
`tpi.timeseries.ersstv5.data` (NOAA PSL). About 80 minutes on 4 cores. The row tables are in `nz/lawa/`, so scoring
needs only the last two commands.

```bash
for s in link placebo precise; do for r in lawa nz; do FGTA_SITES=$r python validation/nz/climate_index.py $s CACHE INDEX OUT 4; done; done
```

```bash
FGTA_SITES=lawa python validation/nz/climate_index.py sim CACHE INDEX OUT 4
```

```bash
for s in decades recent; do python validation/nz/climate_index.py $s CACHE/lawa INDEX OUT 4; done
```

```bash
python validation/nz/climate_index_score.py validation/nz/lawa CACHE/lawa/sites.csv > validation/nz/lawa/climate_index_output.txt
```

```bash
python validation/nz/climate_index_posthoc.py validation/nz/lawa CACHE/lawa INDEX 4 > validation/nz/lawa/climate_index_posthoc_output.txt
```

### `fixcheck` (`nz/fixcheck_check.py`)

Protocol and results: `nz/FIXCHECK_PROTOCOL.md` (docs/validation.md §20). CACHE holds the LAWA files from `lawa_data.py prep` (above)
and the South Island samples, which `south` fetches from the councils' public servers on its first run. About 6 minutes on
4 cores:

```bash
python validation/nz/fixcheck_check.py north CACHE 4 > validation/nz/fixcheck/north_output.txt
```

```bash
python validation/nz/fixcheck_check.py south CACHE 4 > validation/nz/fixcheck/south_output.txt
```

```bash
python validation/nz/fixcheck_check.py persistence CACHE 4 > validation/nz/fixcheck/persistence_output.txt
```

`python validation/nz/fixcheck_check.py sites CACHE` chooses the South Island pairs again, from sampling dates alone. It
makes several thousand small requests to the councils' servers, and is not needed: the pairs are in
`nz/fixcheck/south_pairs.csv`.

## Comparison with WRTDS (`wrtds/`)

Needs R with the EGRET package (version 3.0.12 was used):

```bash
Rscript -e 'install.packages("EGRET")'
```

The steps share one work directory, which holds per-record inputs and results:

```bash
python validation/wrtds/compare_prediction.py prep  WORK CACHE_DIR
```

```bash
python validation/wrtds/compare_prediction.py wrtds WORK Rscript 4
```

```bash
python validation/wrtds/compare_prediction.py fgta  WORK CACHE_DIR 4
```

```bash
python validation/wrtds/compare_prediction.py score WORK > validation/wrtds/prediction_output.txt
```

Then `loads_and_flow_normalisation.py` (stages `egret`, `fgta`, `score`, `score_fn`, `egret_gfn`, `fgta_gfn`,
`score_gfn`) for loads and flow-normalised change, `prediction_flow_terms.py` for the richer flow terms, and
`plot_loads.py` for the load figures. The prediction comparison takes several hours; the WRTDS-K runs dominate.

**Head-to-head on 120 fresh records** ([HEAD_TO_HEAD_PROTOCOL.md](wrtds/HEAD_TO_HEAD_PROTOCOL.md)). Also needs the
EGRETci package. `W` is a work directory outside the repository. From the committed template list:

```bash
python -I validation/wrtds/head_to_head.py fetch validation/wrtds/head_to_head_templates.csv DATADIR FLOWCACHE
```

```bash
python -I validation/wrtds/head_to_head.py rebuild validation/wrtds/head_to_head_templates.csv DATADIR FLOWCACHE W
```

```bash
python -I validation/wrtds/head_to_head.py truth W 4
```

```bash
python -I validation/wrtds/head_to_head.py make W FLOWCACHE
```

```bash
python -I validation/wrtds/head_to_head.py run W FLOWCACHE 4
```

```bash
python -I validation/wrtds/head_to_head.py score W > validation/wrtds/head_to_head_output.txt
```

The WRTDS bootstrap tests take about 350 processor-hours. `run W FLOWCACHE 4 k 8` runs shard `k` of 8, so the
work can be split across machines. Each machine checks its datasets with `checksum W` before running.

Arena C (`sensor_loads.py select`, `run`, `score`) and arena D (`prediction_fresh.py prep`, `run`, `score`) follow
the usage lines at the top of each script.

## Other competitors (`competitors/`)

The protocol, fixed before any result, is [COMPETITORS_PROTOCOL.md](competitors/COMPETITORS_PROTOCOL.md); its
amendments record every change and failure.

**Study 1, estimators of β** (`beta_estimators.py`; scores in `study1_scores.txt`, rows in `study1_*.csv`). It needs
Pyleoclim 1.3.1, `astropy` and the R package `carfima` (`carfima_fit.R`). The designs are `gate`, `s1`, `s2` (on the
head-to-head templates) and `real` (on the arena C sensor records), each scored with its `score_*` command. The usage
lines are at the end of the script. The Haar structure function was added later: `haar_gate` and `haar` run E5 on the
same series (scores in `study1_haar_scores.txt`, rows in `study1_e5_rows.csv`), and `haar_rscaling.R` runs the
authors' RScaling code on the series written by `dump` (rows in `study1_e5rs_rows.csv`); add `--e5 DIR` and
`--e5rs CSV` to a `score_*` command to include them.

**Study 2, WRTDS with antecedent flow** (`antecedent.py` and `antecedent.R`; scores in `study2_scores.txt`, rows in
`study2_trend_rows.csv`, `study2_cv_rows.csv` and `arena_c_competitor_rows.csv`). It needs WRTDSplus 1.0.0 and EGRET
3.0.12 in R, and reuses the head-to-head's work directories:

```bash
python -I validation/competitors/antecedent.py zprep W FLOWCACHE
python -I validation/competitors/antecedent.py run W ltfa 4
python -I validation/competitors/antecedent.py fgta_ltfa W FLOWCACHE 4
python -I validation/competitors/antecedent.py loads W_SENSOR ltfa 4     # and mtfa, adf
python -I validation/competitors/antecedent.py cv WD W ltfa,mtfa,adf 4
python -I validation/competitors/antecedent.py score_trend W ltfa
python -I validation/competitors/antecedent.py score_loads W_SENSOR
python -I validation/competitors/antecedent.py score_cv WD
```

The trend tests take about 1,200 processor-hours. `run` and `cv` take a shard number and a shard count, as the
head-to-head does. Arena D results from other machines are combined with `cv_summary` and `score_cv_summary`, which
score exactly as `score_cv` does.

**QWTREND** (`qwtrend_run.R`, `qwtrend_inputs.py`, `qwtrend_gather.py`, `qwtrend_score.py`; scores in
`qwtrend_scores.txt`). Its fitting program is a 32-bit Windows executable, so it runs on GitHub's Windows runners:
`.github/workflows/qwtrend.yml` is the reproduction gate on the report's practice data, `qwtrend-diag.yml` the
prediction-formula check and the input fingerprints, and `qwtrend-arenas.yml` the arenas. The inputs are rebuilt
from public sources on a Linux runner (`head_to_head.py fetch`, `rebuild`, `truth`, `make`, then
`qwtrend_inputs.py`) and checked against this machine's fingerprints (`qwtrend_inputs_fingerprint.csv`); the result
tables are committed by the workflow. Score them with

```bash
python -I validation/competitors/qwtrend_score.py W WD
```

## Reproducibility

Every script uses fixed random seeds, so a rerun gives the same numbers.
USGS data are revised from time to time, so a fresh download can change the real-river results slightly.

### A trend with a bend (`nz/bend.py`, `nz/bend_rivers.py`)

Protocol: `nz/BEND_PROTOCOL.md`; results: `nz/BEND_RESULTS.md` (docs/validation.md §20). RAW and PREV are RAW and OUT of the last section; OUT is a new
folder. Downloads take about an hour. The simulation of stage 1 takes about 75 minutes on 4 cores, the simulated rivers 10 and the rest 5.

```bash
for s in sites river; do python validation/nz/bend_rivers.py $s RAW PREV OUT; done
```

```bash
for s in effluent register; do python validation/nz/effluent_data.py $s RAW OUT; done
```

```bash
python validation/nz/bend_rivers.py predict RAW PREV OUT
```

```bash
python validation/nz/bend.py sim OUT 4
```

The placebo tests need the caches of the USGS and LAWA studies:

```bash
python validation/nz/bend.py placebo us OUT USGS_CACHE 4
```

```bash
python validation/nz/bend.py placebo lawa OUT LAWA_CACHE 4
```

```bash
python validation/nz/bend.py score OUT
```

```bash
python validation/nz/bend_rivers.py sim PREV OUT 4
```

```bash
for s in gate real; do python validation/nz/bend_rivers.py $s OUT 4; done
```

```bash
python validation/nz/bend_rivers.py score OUT
```

Reports that decide nothing: `bend.py late W FLOW OUT` (W and FLOW from `wrtds/head_to_head.py`), `bend_rivers.py also PREV OUT`, `bend_posthoc.py OUT` and
`bend_figure.py OUT`. Another choice for the prediction needs, before `score`, for example
`python validation/nz/bend_rivers.py predict RAW PREV OUT _background_06 background=0.06`.
