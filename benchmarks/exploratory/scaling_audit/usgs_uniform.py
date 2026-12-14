"""uniform_trend_test on the 12 USGS nitrate records, without and with flow adjustment.

The records of usgs_controls.py / usgs_kendall.py (20-yr windows, one sample per calendar month,
log10 nitrate). Flow is the instantaneous discharge measured with the sample (00061), log10; it is
missing on some sample days, so the flow comparison uses the months that have it, and the test
without flow is repeated on exactly those months. For each, without and with outlier removal
(robust): uniform_trend_test (cap 2, tipping curve, misfit flags), and trend_test's decision
p-value for comparison. robust True is uniform_trend_test's calibrated clipping and "reject" its
leave-one-out rejection; trend_test gets its own rejection whenever robust is not False. Slopes and detectable trends are in SD of
the log10 series per decade.

Usage:
  python -I usgs_uniform.py OUT.csv DATA_DIR [MODES]
      MODES: comma-separated robust settings out of False,True,reject (default all three)
"""
import os, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import glob

import numpy as np
import pandas as pd

import usgs_controls as U  # also puts the package source on sys.path
from fgta_scaling import trend_test, uniform_trend_test


def run(site, label, t, y, cov, seed, robust):
    sd = float(np.std(y))
    u = uniform_trend_test(t, y, covariates=cov, robust=robust, random_state=seed)
    r = trend_test(t, y, covariates=cov, n_boot=499, robust=robust is not False, random_state=seed + 1)
    return dict(site=site, subset=label, flow=cov is not None, robust=robust, n=t.size,
                n_used=u.n_obs, n_clipped=len(u.diagnostics["clipped_index"]), sd_log10=sd, cap_consistent=u.diagnostics["cap_curve_consistent"],
                ci_empty=u.diagnostics["ci_empty"],
                beta_hat=u.beta_mle, f_hat=u.nugget_fraction, p_uniform=u.p_value,
                beta_tipping=u.beta_tipping, **{f"p_cap{c}": p for c, p in u.p_by_cap.items()},
                slope_sd_dec=10 * u.slope_per_yr / sd, ci_lo_sd_dec=10 * u.slope_ci[0] / sd,
                ci_hi_sd_dec=10 * u.slope_ci[1] / sd, mdt_sd_dec=10 * u.mdt / sd,
                p_decision=r.p_decision, trend_test_beta=r.beta_mle, mdt_test_sd_dec=10 * r.mdt_test / sd,
                runtime=u.runtime_sec)


if __name__ == "__main__":
    outp, ddir = sys.argv[1], sys.argv[2]
    paths = sorted(p for p in glob.glob(os.path.join(ddir, "USGS-*.csv")) if not p.endswith(".si_q.csv"))
    names = {"False": False, "True": True, "reject": "reject"}
    modes = [names[m] for m in (sys.argv[3] if len(sys.argv) > 3 else "False,True,reject").split(",")]
    rows = []
    for i, p in enumerate(paths):
        site, w = U.load_site(p, 20)
        if w is None:
            continue
        t, y = w.t.values, np.log10(w["no3"].values.astype(float))
        q = w["q"].values.astype(float)
        ok = np.isfinite(q) & (q > 0)
        for rob in modes:
            rows.append(run(site, "all", t, y, None, 7000 + i, rob))
            if ok.sum() >= 0.6 * t.size:
                lq = np.log10(q[ok])
                rows.append(run(site, "with_q", t[ok], y[ok], None, 7100 + i, rob))
                rows.append(run(site, "with_q", t[ok], y[ok], lq[:, None], 7200 + i, rob))
        print(site, len(rows), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(outp, index=False)
    pd.set_option("display.width", 250)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
