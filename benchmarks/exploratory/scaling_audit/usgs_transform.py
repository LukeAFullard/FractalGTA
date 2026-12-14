"""Transform and seasonal variance on the 12 USGS nitrate records (docs/fgta_trend_inference.md, study 12).

Modes
  python -I usgs_transform.py diag DATA_DIR OUT.csv
      Skewness and excess kurtosis of the fitted model's residuals (as usgs_nongaussian.py) on the
      log10, square-root and raw scales, and the log ratio of the largest to the smallest
      quarterly residual variance (log10 scale) with its p-value from 300 series simulated from
      the fitted Gaussian model.
  python -I usgs_transform.py sqrt DATA_DIR OUT.csv
      uniform_trend_test (cap 2, plain and robust=True) on square-root nitrate.
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from usgs_nongaussian import fit, resid, _build_workspace, UC
from fgta_scaling import uniform_trend_test


def season_ratio(r, t):
    q = (np.floor(((t / 365.25) % 1.0) * 4)).astype(int)
    v = np.array([np.mean(r[q == k] ** 2) for k in range(4)])
    return float(np.log(v.max() / v.min())), int(np.argmax(v))


def diag(ddir, outp):
    rows = []
    for i, p in enumerate(sorted(p for p in glob.glob(os.path.join(ddir, "USGS-*.csv")) if not p.endswith(".si_q.csv"))):
        site, w = UC.load_site(p, 20)
        if w is None: continue
        t = w.t.values; raw = w["no3"].values.astype(float)
        row = dict(site=site, n=t.size, zero_frac=float(np.mean(raw <= 0)))
        for name, y in [("log", np.log10(raw)), ("sqrt", np.sqrt(raw)), ("raw", raw)]:
            if not np.all(np.isfinite(y)): continue
            ws = _build_workspace(t, y, harmonics=2, period=365.25, include_trend=False, covariates=None, f_cut_day=0.5,
                                  max_resolved_modes=int(np.clip(2.6 * t.size + 150, 520, 1400)))
            x = ws.Q.T @ (t - t.mean()); z = ws.Q.T @ y
            _, b, f, bh, e = fit(ws, x, z)
            c = (1 - f) * e["tail"]
            r, V = resid(ws, e, f, c, z - bh * x)
            s = (r - r.mean()) / r.std()
            row[name + "_skew"] = float(stats.skew(s)); row[name + "_kurt"] = float(stats.kurtosis(s))
            if name == "log":
                obs, hi = season_ratio(s, t)
                Lc = np.linalg.cholesky(V); g = np.random.default_rng(i); sims = []
                for _ in range(300):
                    zs = Lc @ g.standard_normal(ws.m); Vi_x = np.linalg.solve(V, x)
                    rs, _ = resid(ws, e, f, c, zs - (Vi_x @ zs) / (Vi_x @ x) * x)
                    rs = (rs - rs.mean()) / rs.std(); sims.append(season_ratio(rs, t)[0])
                row.update(season_logratio=obs, season_p=float(np.mean(np.array(sims) >= obs)), loud_quarter=hi,
                           beta=b, f=f)
        rows.append(row); print(row, flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False)


def one(task):
    i, p, tr, rob = task
    site, w = UC.load_site(p, 20)
    if w is None: return None
    t, c = w.t.values, w["no3"].values.astype(float)
    y = np.sqrt(c) if tr == "sqrt" else np.log10(c)
    u = uniform_trend_test(t, y, robust=rob, random_state=7000 + i)
    sd = float(np.std(y))
    return dict(site=site, transform=tr, robust=rob, p=u.p_value, beta_tipping=u.beta_tipping, beta=u.beta_mle, f=u.nugget_fraction,
                n_clipped=len(u.diagnostics["clipped_index"]), cap_ok=u.diagnostics["cap_curve_consistent"], ci_empty=u.diagnostics["ci_empty"],
                slope_sd_dec=10 * u.slope_per_yr / sd, ci_lo=10 * u.slope_ci[0] / sd, ci_hi=10 * u.slope_ci[1] / sd, mdt_sd_dec=10 * u.mdt / sd)


def sqrt_run(ddir, outp):
    paths = sorted(p for p in glob.glob(os.path.join(ddir, "USGS-*.csv")) if not p.endswith(".si_q.csv"))
    tasks = [(i, p, "sqrt", rob) for i, p in enumerate(paths) for rob in (False, True)]
    with Pool(4) as pool:
        rows = [r for r in pool.map(one, tasks, chunksize=1) if r]
    pd.DataFrame(rows).to_csv(outp, index=False)


if __name__ == "__main__":
    {"diag": diag, "sqrt": sqrt_run}[sys.argv[1]](sys.argv[2], sys.argv[3])
