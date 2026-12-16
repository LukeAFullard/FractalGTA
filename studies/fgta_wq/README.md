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
│   └── step_vs_trend_power.py     power of a known-date step test vs a linear-trend test
├── usgs/
│   ├── usgs_data.py               USGS Samples API + NWIS daily-Q fetch and tidy (storm flags, QA replicates)
│   ├── run_usgs_fgta_wq.py        β / trend / decomposition for 10 sites × 8 species (resumable)
│   ├── plot_usgs_fgta_wq.py       β summary and per-series decomposition figures
│   ├── usgs_fgta_wq_results.csv   one row per series (77 rows)
│   ├── placebo_calibration.py     roadmap A1: real-data false-positive rate via independent placebo covariates
│   ├── placebo_calibration_output.txt
│   └── placebo_rows.csv           one row per placebo test (924 rows)
└── figures/                       PNGs used in the guide
```

Reproduce (from the repository root, after `pip install -e ".[dev]"`):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd studies/fgta_wq/validation && python trend_calibration.py 300 199
python studies/fgta_wq/usgs/run_usgs_fgta_wq.py OUTDIR 299 CACHE_DIR
python studies/fgta_wq/usgs/plot_usgs_fgta_wq.py OUTDIR studies/fgta_wq/figures Choptank:NO3 Potomac:DOC
```

Set `OMP_NUM_THREADS=1`: the studies run in parallel processes, and threaded BLAS oversubscribes the cores.
Output files headed "generated at commit 0f24c80" predate the final nugget cap. The final settings are the ones
used by `trend_calibration_output.txt`, `beta_point_estimates_output.txt` and `decomposition_recovery_output.txt`.
