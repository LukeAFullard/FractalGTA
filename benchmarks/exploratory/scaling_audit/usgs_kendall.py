"""Per-record false-trend rates of Mann-Kendall and Seasonal Kendall on real USGS nitrate records.

The 12 records of usgs_controls.py (same loader and the same 20-yr monthly windows: one sample per
calendar month, log10 nitrate). For each: the classical MK and SK p-values, the false-trend rates
kendall_false_trend_rate predicts for trend-free series like the record (at beta-hat and across
the 95% beta interval), the calibrated MK/SK p-values, and trend_test's decision p-value and
smallest detectable trend for comparison (in SD of the log10 series per decade, and as % per
decade).

Usage:
  python -I usgs_kendall.py OUT.csv DATA_DIR
(DATA_DIR as for usgs_controls.py.)
"""
import os, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import glob

import numpy as np
import pandas as pd

import usgs_controls as U  # also puts the package source on sys.path
from fgta_scaling import kendall_false_trend_rate, trend_test

if __name__ == "__main__":
    outp, ddir = sys.argv[1], sys.argv[2]
    paths = sorted(p for p in glob.glob(os.path.join(ddir, "USGS-*.csv")) if not p.endswith(".si_q.csv"))
    rows = []
    for i, p in enumerate(paths):
        site, w = U.load_site(p, 20)
        if w is None:
            continue
        t, y = w.t.values, np.log10(w["no3"].values.astype(float))
        k = kendall_false_trend_rate(t, y, n_sim=2000, random_state=4000 + i)
        r = trend_test(t, y, n_boot=499, random_state=5000 + i)
        j = int(np.argmin(np.abs(k.betas - k.beta_mle)))
        rows.append(dict(site=site, n=t.size, start=str(w.date.iloc[0])[:7], beta_hat=k.beta_mle,
                         beta_lo=k.beta_ci95[0], beta_hi=k.beta_ci95[1], f_hat=k.nugget_fraction[j],
                         p_mk=k.p_mk, p_sk=k.p_sk,
                         mk_rate=k.mk_false_rate[j], mk_rate_lo=k.mk_false_rate.min(), mk_rate_hi=k.mk_false_rate.max(),
                         sk_rate=k.sk_false_rate[j], sk_rate_lo=k.sk_false_rate.min(), sk_rate_hi=k.sk_false_rate.max(),
                         mk_cal=k.mk_p_calibrated[j], mk_cal_max=k.mk_p_calibrated.max(),
                         sk_cal=k.sk_p_calibrated[j], sk_cal_max=k.sk_p_calibrated.max(),
                         sd_log10=float(np.std(y)), slope_sd_per_decade=10 * r.slope_per_yr / np.std(y),
                         p_decision=r.p_decision, mdt_known_sd_per_decade=10 * r.mdt_known_beta / np.std(y),
                         mdt_test_sd_per_decade=10 * r.mdt_test / np.std(y),
                         mdt_test_pct_per_decade=100 * (10 ** (10 * r.mdt_test) - 1)))
        print(k.summary().splitlines()[0].replace("Record", site), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(outp, index=False)
    pd.set_option("display.width", 250)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
