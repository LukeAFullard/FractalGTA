# fgta_wq studies: evidence behind the `fgta_wq` module

This folder holds everything that backs the claims in [`docs/fgta_wq_guide.md`](../../docs/fgta_wq_guide.md):
the simulation studies, the real-data run on 10 USGS rivers, and the figures. The code under test is the package
[`src/fgta_wq`](../../src/fgta_wq). Unit tests are in `tests/test_fgta_wq.py`.

```
studies/fgta_wq/
├── validation/          simulation studies; each script writes <name>_output.txt next to it
│   ├── beta_vs_notebook.py        β: notebook estimators vs fgta_wq on the notebook's own design
│   ├── beta_variants.py           β: grid / nugget-cap / point-estimate tuning
│   ├── beta_point_estimates.py    β: MAP vs posterior mean vs median, CI coverage
│   ├── trend_calibration.py       trend test: false-positive rate, power, CI coverage across 7 DGPs
│   ├── trend_options.py, trend_options2.py   design choices for the bootstrap null (how option I was chosen)
│   ├── decomposition_recovery.py  decomposition: R² of each recovered component against the truth
│   ├── benchmark_vs_standard.py   trend test vs OLS, WRTDS-style block bootstrap, Seasonal Kendall,
│   │                              Hamed–Rao MK, CAR(1) GLS and fgta_stage1; β vs fgta_stage1 and fgta_scaling
│   ├── step_vs_trend_power.py     power of a known-date step test vs a linear-trend test
│   ├── a3_beta_prior.py           roadmap A3: nugget-prior choice for β; fgta_scaling GP comparison
│   │                              (pass 1 → a3_beta_prior_output.txt, --priors2 → a3_beta_prior2_output.txt)
│   ├── b1_change_tests.py         roadmap B1: calibration/power of C–Q drift and dated C–Q step tests
│   ├── b2_regional_pooling.py     roadmap B2: calibration/power of regional pooling with correlated sites
│   │                              (set B2_CACHE=DIR to make a run resumable)
│   ├── b3_step_scan.py            roadmap B3: calibration/power/date and size recovery of step_scan (B3_CACHE=DIR)
│   ├── b3_step_scan_output.txt    (b3_step_scan_h1null_output.txt: first run with the superseded H1 null)
│   ├── b3_null_variants.py        B3: false-positive rate of four null choices (B3N_CACHE=DIR)
│   ├── b3_null_variants_output.txt
│   ├── c1_bands.py                roadmap C1: coverage of decompose_bands (components, daily conc, loads)
│   ├── c1_bands_output.txt        (set C1_CACHE=DIR to resume; C1_ORACLE=1 for the true-θ diagnostic)
│   ├── c1_flux_trend.py           flux trends: coverage of the flow-normalised flux / conc change (C1F_CACHE=DIR)
│   ├── c1_flux_trend_output.txt
│   ├── c1_gfn.py                  moving flow window: coverage of the total / C-Q / flow-regime parts (C1G_CACHE=DIR)
│   ├── c1_gfn_output.txt
│   ├── c2_censoring.py            roadmap C2: trend test and β at 30-50% censoring, constant and falling limits (C2_CACHE=DIR)
│   ├── c2_censoring_output.txt
│   ├── c3_mdt.py                  roadmap C3: is each record's own MDT / power / equivalence statement right? (C3_CACHE=DIR)
│   ├── c3_mdt_output.txt
│   ├── d1_memory.py               memory tools: flow-memory detection / tau coverage, gamma tau0 coverage (single and
│   │                              pooled), load-apportionment share bias and interval coverage (D1_CACHE=DIR)
│   ├── d1_memory_flow_output.txt, d1_memory_ttd_output.txt, d1_memory_lam_output.txt
│   ├── a2_robust_noise.py         roadmap A2: robust noise family + posterior null; off-family DGPs; oracle check
│   └── a2_robust_noise_output.txt (set A2_CACHE=DIR to make a run resumable)
├── usgs/
│   ├── usgs_data.py               USGS Samples API + NWIS daily-Q fetch and tidy (storm flags, QA replicates)
│   ├── run_usgs_fgta_wq.py        β / trend / decomposition for 10 sites × 8 species (resumable)
│   ├── plot_usgs_fgta_wq.py       β summary and per-series decomposition figures
│   ├── usgs_fgta_wq_results.csv   one row per series (77 rows)
│   ├── placebo_calibration.py     roadmap A1: real-data false-positive rate via independent placebo covariates
│   ├── placebo_calibration_output.txt
│   ├── placebo_rows.csv           one row per placebo test (924 rows)
│   ├── cq_change_usgs.py          roadmap B1: has the C–Q slope drifted since 1995? (--robust adds cubic Q,
│   │                              seasonal C–Q and a storm flag)
│   ├── cq_change_usgs_output.txt, cq_change_usgs_robust_output.txt
│   ├── cq_change_rows.csv, cq_change_rows_robust.csv   one row per series
│   ├── regional_usgs.py           roadmap B2: Chesapeake pooled trends, C–Q drift and β per species
│   ├── regional_usgs_output.txt, regional_usgs_rows.csv, regional_usgs_sites.csv
│   ├── step_scan_usgs.py          roadmap B3: unknown-date step scan of the 77 series, with and without trend in X0,
│   │                              and a reporting-limit-change check (resumable: OUTDIR CACHE B)
│   ├── step_scan_usgs_output.txt, step_scan_rows.csv
│   ├── censored_usgs.py           roadmap C2: the censored series with kriging imputation and the censoring-aware test
│   ├── censored_usgs_output.txt, censored_usgs_rows.csv
│   ├── mdt_usgs.py                roadmap C3: minimum detectable trend and equivalence category per series (resumable)
│   ├── mdt_usgs_output.txt, mdt_usgs_rows.csv
│   ├── memory_usgs.py             catchment memory: flow-memory half-lives, gamma tau0 (site and pooled by species),
│   │                              flow-independent share of nutrients, zero-input washout envelopes (resumable)
│   ├── memory_usgs_output.txt, memory_usgs_rows.csv
│   ├── memory_example.py          worked example for one series: plain-words report + figures/memory_example_*.png
│   ├── final_usgs.py              final results table: fgta_wq.site_report on all 78 series (summary, figure, row,
│   │                              travel-time profiles, pickled report; resumable; `redraw` redraws the figures)
│   ├── final_usgs_output.txt, final_usgs_table.md (one line per series), final_usgs_rows.csv,
│   │   final_usgs_reports.md (78 plain-words reports)
│   ├── flow_terms_power.py        why the rich flow terms cost the flow-adjusted trend power (four designs, 20 series)
│   ├── flow_terms_power_output.txt, flow_terms_power_rows.csv
│   ├── drift_design_usgs.py       plain flow terms + C-Q drift for trend tests: six designs on 77 series and the A1
│   │                              placebo test for three (trends / placebo / score; resumable)
│   ├── drift_design_output.txt, drift_design_rows.csv, drift_design_placebo_rows.csv
│   ├── rich_design_usgs.py        richer flow terms for trends: 77-series trend comparison + A1 placebo rerun
│   └── rich_design_output.txt, rich_design_rows.csv, rich_design_placebo_rows.csv
├── a4_wrtds/            roadmap A4: head-to-head with WRTDS / WRTDS-K (EGRET)
│   ├── a4_wrtds.R                 EGRET side: WRTDS fits, flow-normalised trend, CV predictions (WRTDS, WRTDS-K)
│   ├── a4_compare.py              prep / wrtds / fgta / score stages; held-out skill and trend agreement
│   ├── a4_output.txt, a4_rows.csv, a4_trend_rows.csv
│   ├── a4_hybrid.py               WRTDS replica + 1/f, rich fgta mean, ablations (run / ablate / score stages)
│   ├── a4_hybrid_output.txt, a4_hybrid_rows.csv
│   ├── c1_egret_flux.R            roadmap C1: EGRET WRTDS / WRTDS-K water-year fluxes
│   ├── c1_egret_gfn.R             EGRET runSeries: stationary and moving-window (windowSide 7) FN
│   ├── c1_loads_usgs.py           roadmap C1: fgta loads with bands vs EGRET (egret / fgta / fgta_plain / score),
│   │                              flow-normalised change vs WRTDS FNFlux / FNConc (score_fn), and
│   │                              moving-window FN vs EGRET GFN (egret_gfn / fgta_gfn / score_gfn)
│   ├── c1_plot.py                 figures/c1_loads_*.png
│   ├── c1_loads_output.txt, c1_loads_rows.csv
│   ├── c1_fn_output.txt, c1_fn_rows.csv
│   └── c1_gfn_output.txt, c1_gfn_rows.csv
└── figures/                       PNGs used in the guide
```

Reproduce (from the repository root, after `pip install -e ".[dev]"`):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd studies/fgta_wq/validation && python trend_calibration.py 300 199
python studies/fgta_wq/usgs/run_usgs_fgta_wq.py OUTDIR 299 CACHE_DIR
python studies/fgta_wq/usgs/plot_usgs_fgta_wq.py OUTDIR studies/fgta_wq/figures Choptank:NO3 Potomac:DOC
```

A4 needs R with EGRET. In this study R 4 came from conda-forge (`r-base`, plus `r-sf`, `r-dataretrieval`,
`r-survival`, `r-fields`, `r-truncnorm`, `r-foreach`, `r-lubridate`), and EGRET 3.0.12 from CRAN:

```bash
python studies/fgta_wq/a4_wrtds/a4_compare.py prep WORK CACHE_DIR
python studies/fgta_wq/a4_wrtds/a4_compare.py wrtds WORK $(which Rscript) 4
python studies/fgta_wq/a4_wrtds/a4_compare.py fgta WORK CACHE_DIR 2
python studies/fgta_wq/a4_wrtds/a4_compare.py score WORK > studies/fgta_wq/a4_wrtds/a4_output.txt
python studies/fgta_wq/a4_wrtds/a4_hybrid.py run WORK CACHE_DIR 4
python studies/fgta_wq/a4_wrtds/a4_hybrid.py ablate WORK CACHE_DIR 4
python studies/fgta_wq/a4_wrtds/a4_hybrid.py score WORK > studies/fgta_wq/a4_wrtds/a4_hybrid_output.txt
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py egret WORK $(which Rscript) 4
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py fgta WORK CACHE_DIR 4
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py fgta_plain WORK CACHE_DIR 4
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py score WORK > studies/fgta_wq/a4_wrtds/c1_loads_output.txt
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py score_fn WORK > studies/fgta_wq/a4_wrtds/c1_fn_output.txt
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py egret_gfn WORK $(which Rscript) 4
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py fgta_gfn WORK CACHE_DIR 4
python studies/fgta_wq/a4_wrtds/c1_loads_usgs.py score_gfn WORK > studies/fgta_wq/a4_wrtds/c1_gfn_output.txt
python studies/fgta_wq/a4_wrtds/c1_plot.py WORK Potomac_TP Choptank_NO3 Kansas_NO3
python studies/fgta_wq/usgs/rich_design_usgs.py trends RICH CACHE_DIR
python studies/fgta_wq/usgs/rich_design_usgs.py placebo RICH CACHE_DIR
python studies/fgta_wq/usgs/rich_design_usgs.py score RICH > studies/fgta_wq/usgs/rich_design_output.txt
```

Set `OMP_NUM_THREADS=1`: the studies run in parallel processes, and threaded BLAS oversubscribes the cores.
Output files headed "generated at commit 0f24c80" predate the final nugget cap. The current defaults (A3 nugget prior Beta(1.2, 3))
are used by `trend_calibration_output.txt`, `beta_point_estimates_output.txt`, `step_vs_trend_power_output.txt`,
`b1_change_tests_output.txt`, the placebo files and the USGS results. `decomposition_recovery_output.txt` and the
benchmark predate A3; the prior change moves β, not the decomposition fit, so they were not rerun.
