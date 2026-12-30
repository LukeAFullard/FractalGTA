"""The new methods of NEW_METHODS_PROTOCOL.md (approved 29 December 2026), as record-level functions shared by the
studies they join (S02 now; R01 and the others follow the same rules).

Each method gets the data as the protocol fixes it:
  - tests without covariates: the residuals of the study's mean model without the trend, samples in time order;
  - pyMannKendall's seasonal test and the ARMA regression: a monthly grid (the sample nearest the 15th; months
    without a sample are missing);
  - rkt: the sample's year and calendar month (the season definition of the existing Seasonal Kendall row);
  - partial Mann-Kendall: the record itself, with same-day flow as the covariate.
R packages run through vnb/r/new_tests.R, one record per call, unchanged, with their documented defaults.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import core

R_SCRIPT = Path(__file__).resolve().parent / "r" / "new_tests.R"
R_METHODS = {"hirsch_slack_sk", "yue_wang", "prewhitening_pw", "prewhitening_bcpw", "tfpw_yue",
             "block_bootstrap_mk", "sieve_t", "sieve_mk", "partial_mk", "pettitt", "buishand_range", "buishand_u",
             "envcpt", "regional_kendall", "multisite_mk"}
R_PACKAGES = {"hirsch_slack_sk": ["rkt"], "yue_wang": ["modifiedmk"], "prewhitening_pw": ["modifiedmk"],
              "prewhitening_bcpw": ["modifiedmk"], "tfpw_yue": ["modifiedmk"], "block_bootstrap_mk": ["modifiedmk"],
              "sieve_t": ["funtimes"], "sieve_mk": ["funtimes"], "partial_mk": ["trend"], "pettitt": ["trend"],
              "buishand_range": ["trend"], "buishand_u": ["trend"], "envcpt": ["EnvCpt"],
              "regional_kendall": ["rkt"], "multisite_mk": ["trend"]}
PIP = {"tfpw_ws": "mannkendall==1.1.1", "vctfpw": "mannkendall==1.1.1", "three_pw": "mannkendall==1.1.1",
       "correlated_sk_hm": "pymannkendall==1.4.3", "arma_errors": "statsmodels==0.15.0"}
DECISION_ONLY = {"block_bootstrap_mk", "envcpt"}     # the software gives a decision, not a p-value: extra["reject"] is counted
YEAR = 365.25
MONTH = YEAR / 12


def setup(method):
    """Install what one method needs: pinned PyPI packages, or R packages from the dated CRAN snapshot."""
    if method in PIP:
        import importlib.metadata as md
        name, ver = PIP[method].split("==")
        try:
            ok = md.version(name) == ver
        except md.PackageNotFoundError:
            ok = False
        if not ok:
            import sys
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", PIP[method]], check=True)
    if method in R_PACKAGES:
        core.ensure_r(R_PACKAGES[method] + (["trend"] if method == "hirsch_slack_sk" else []),
                      sources=R_SOURCES.get(method, ()),
                      extra_repos={"INLA": INLA_REPO} if method == "inla_fgn" else None)
    if method == "hirsch_slack_sk":
        check_hirsch_slack()


def check_hirsch_slack():
    """The protocol's check of rkt's Hirsch-Slack correction against trend::csmk.test (complete records). S and
    the corrected variance must agree (to 1e-10); the p-values differ only by rkt's continuity correction."""
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = os.path.join(tmp, "in.csv"), os.path.join(tmp, "out.csv")
        pd.DataFrame(dict(r=[0.0], y=[0.0], flow=[0.0], year=[0], month=[1])).to_csv(fin, index=False)
        q = subprocess.run(["Rscript", str(R_SCRIPT), "check_hirsch_slack", fin, fout, "1"], capture_output=True,
                           text=True)
        if q.returncode != 0:
            raise RuntimeError(q.stderr.strip()[-500:])
        o = dict(zip(*pd.read_csv(fout).T.values))
    print("Hirsch-Slack check, rkt against trend::csmk.test on 20 complete records:", o)
    if o["max_abs_S_diff"] != 0 or o["max_abs_var_rel_diff"] > 1e-10:
        raise RuntimeError("rkt and trend::csmk.test disagree on the Hirsch-Slack correction: not run")


def calendar(t):
    """Year and calendar month (1-12) of sample days t, as baselines.seasonal_kendall defines the seasons."""
    return np.floor(t / YEAR).astype(int), np.floor((t % YEAR) / YEAR * 12).astype(int) + 1


def r_method(method, t, r, y=None, flow=None, seed=0):
    year, month = calendar(t)
    d = pd.DataFrame(dict(r=r, y=y if y is not None else r, flow=flow if flow is not None else 0.0,
                          year=year, month=month))
    return r_frame(method, d, seed)


def r_frame(method, d, seed=0):
    """Run one method of vnb/r/new_tests.R on the table d (its columns are the script's input)."""
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = os.path.join(tmp, "in.csv"), os.path.join(tmp, "out.csv")
        d.to_csv(fin, index=False, float_format="%.17g")
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        q = subprocess.run(["Rscript", str(R_SCRIPT), method, fin, fout, str(int(seed) % 2147483647)],
                           capture_output=True, text=True, env=env)
        if q.returncode != 0:
            raise RuntimeError(q.stderr.strip()[-500:])
        o = pd.read_csv(fout)
    vals = dict(zip(o.name, o.value.astype(float)))
    if method in DECISION_ONLY:
        return dict(p=np.nan, extra=vals)
    p = vals.pop("p")
    if not np.isfinite(p):              # e.g. rkt prints "Analysis not performed" and returns NA: a failure
        raise RuntimeError(f"{method}: the software returned no p-value")
    return dict(p=p, extra=vals)


def monthly_grid(t, *cols):
    """One value per calendar month: the sample nearest the 15th; months without a sample are NaN. Returns the
    grid's month index (from a January) and each column on the grid, plus the index of the kept samples."""
    m = np.floor(t / MONTH).astype(int)
    mid = (m + 0.5) * MONTH
    order = np.lexsort((np.abs(t - mid), m))
    first = np.r_[True, m[order][1:] != m[order][:-1]]
    keep = np.sort(order[first])
    m0 = (m.min() // 12) * 12
    n = m.max() - m0 + 1
    out = []
    for c in cols:
        g = np.full(n, np.nan)
        g[m[keep] - m0] = c[keep]
        out.append(g)
    return np.arange(m0, m0 + n), out, keep


def mannkendall_test(method, t, r):
    """The 3PW authors' package (Collaud Coen et al. 2020): one series (one 'season'), its defaults. Its
    'resolution' is the measurement resolution used to count ties, not a time step, and the package counts ties by
    binning the values at that resolution (range / resolution bins). The values here are continuous residuals, so it
    is set to 10^-5 of the record's range: 100,000 bins, which bounds the memory, and only values closer than that
    count as tied, which changes Var(S) negligibly."""
    import datetime as dt
    import mannkendall as mk
    base = dt.datetime(2000, 1, 1)
    dts = np.array([base + dt.timedelta(days=float(x)) for x in t])
    r = np.asarray(r, float)
    res = mk.mk_temp_aggr([dts], [r], 1e-5 * float(np.ptp(r)),
                          pw_method={"tfpw_ws": "tfpw_ws", "vctfpw": "vctfpw", "three_pw": "3pw"}[method])
    k = list(res.keys())[-1]
    o = res[k]
    return dict(p=float(o["p"]), extra=dict(ss=float(o["ss"]), slope_per_year=float(o["slope"])))


def correlated_sk_hm(t, r):
    """pyMannKendall's correlated seasonal test (Hipel and McLeod 1994) on the monthly grid. The package drops every
    year with a missing month (listwise deletion), as a user would meet it; the years used are recorded."""
    import pymannkendall as pm
    _, (g,), _ = monthly_grid(t, r)
    k = pm.correlated_seasonal_test(g, period=12)
    years = int((~np.isnan(np.pad(g, (0, (-len(g)) % 12), constant_values=np.nan).reshape(-1, 12)).any(1)).sum())
    return dict(p=float(k.p), extra=dict(complete_years=years, total_years=int(np.ceil(len(g) / 12))))


def arma_errors(t, y, X, j):
    """Regression with ARMA(p, q) errors (Abaurrea et al. 2011): statsmodels SARIMAX on the monthly grid, the design
    as exogenous columns, p and q from 0 to 2 by AIC, the z-test of column j from the ML standard error. Months
    without a sample are missing in y; their exogenous values are not used by the likelihood (set to 0)."""
    import warnings
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    _, grids, keep = monthly_grid(t, y, *X.T)
    yg = grids[0]
    Xg = np.column_stack([np.nan_to_num(g) for g in grids[1:]])
    const = [c for c in range(X.shape[1]) if np.allclose(X[:, c], X[0, c])]
    best = None
    for p in range(3):
        for q in range(3):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    f = SARIMAX(yg, exog=Xg, order=(p, 0, q), trend="n").fit(disp=False, maxiter=200)
                except Exception:        # noqa: BLE001  (a non-converging order is skipped, as AIC selection does)
                    continue
            if np.isfinite(f.aic) and (best is None or f.aic < best[0]):
                best = (f.aic, p, q, f)
    if best is None:
        raise RuntimeError("no ARMA order could be fitted")
    _, p, q, f = best
    est, se = float(f.params[j]), float(f.bse[j])
    from scipy import stats
    return dict(p=float(2 * stats.norm.sf(abs(est / se))), estimate=est, se=se,
                lo95=est - 1.959963984540054 * se, hi95=est + 1.959963984540054 * se,
                extra=dict(order_p=p, order_q=q, aic=float(best[0]), n_used=int(len(keep)),
                           constant_columns=len(const)))


# ---------------------------------------------------- methods written here (vnb/gated.py; gates in 40_regression)
GATED = {"fixed_b", "hlt", "tfpwcu"}


def fixed_b_test(X, y, j, seed):
    from . import gated
    o = gated.fixed_b(X, y, j, seed=seed)
    return dict(p=o["p"], estimate=o["estimate"], se=o["se"], lo90=o["lo90"], hi90=o["hi90"], lo95=o["lo95"],
                hi95=o["hi95"], extra=dict(t=o["t"], cv95=o["cv95"]))


def hlt_test(t, r):
    from . import gated
    o = gated.hlt(r, t)
    return dict(p=o["p"], extra={k: o[k] for k in ("z", "z0", "z1", "lam", "dfgls", "kpss", "lags", "estimate")})


def tfpwcu_test(t, r):
    from . import gated
    o = gated.tfpwcu(r, t)
    return dict(p=o["p"], estimate=o.get("estimate_per_unit_t", o["estimate"]),
                extra={k: o[k] for k in ("z", "S", "rho", "estimate", "n")})


# ---------------------------------------------------------------------------- regional tests (S09, R05)
def regional_inputs(sites):
    """sites: {name: (t, r)} with r each site's residuals of its mean model without the trend.
    Regional Kendall: one row per sample, block = site x calendar month (rkt's documented code for sites and
    seasons), date = year. Multisite Mann-Kendall: the monthly grid of every site (sample nearest the 15th), keeping
    only the months in which every site has a value, because trend::mult.mk.test refuses missing values."""
    long, grids = [], {}
    for i, (name, (t, r)) in enumerate(sites.items()):
        year, month = calendar(np.asarray(t, float))
        long.append(pd.DataFrame(dict(r=r, year=year, month=month, block=i * 12 + month)))
        t = np.asarray(t, float)
        mm = np.floor(t / MONTH).astype(int)          # the monthly grid's rule (monthly_grid)
        mid = (mm + 0.5) * MONTH
        order = np.lexsort((np.abs(t - mid), mm))
        first = np.r_[True, mm[order][1:] != mm[order][:-1]]
        keep = order[first]
        grids[name] = pd.Series(np.asarray(r, float)[keep], index=mm[keep])
    wide = pd.DataFrame(grids).sort_index()
    complete = wide.dropna()
    return pd.concat(long, ignore_index=True), complete, len(wide)


def regional_test(method, sites, seed=0):
    long, complete, months = regional_inputs(sites)
    if method == "regional_kendall":
        out = r_frame(method, long, seed)
    else:
        if len(complete) < 3:
            raise RuntimeError(f"only {len(complete)} months with every site sampled")
        d = complete.copy()
        d.columns = [f"s{i}" for i in range(d.shape[1])]
        out = r_frame(method, d, seed)
        out["extra"].update(complete_months=len(complete), months=months)
    return out


# ---------------------------------------------------------------------------- censored values (S05, N08)
_GH = "https://github.com/USGS-R/"
_SMWR_DEPS = ["lubridate", "digest", "memoise", "KernSmooth", "akima", "dataRetrieval", "car", "leaps", "randtests",
              "boot", "coin", "mvtnorm", "survival", "XML", "zCompositions", "g.data"]
USGS_R = [dict(package=n, kind="git", url=_GH + n, commit=c, deps=_SMWR_DEPS) for n, c in [
    ("smwrBase", "be5eda6545e532cef06ad836456f92a3ee927918"),
    ("smwrGraphs", "ef457c36c39fc527e3da15d73fb5ff1b7e183bb7"),
    ("smwrStats", "dbd276f02579ed0c3bd9717c8784f2cf8b4bc5b2"),
    ("smwrQW", "7f9d3f24c9ec072da5dba9f3f3ad19b0c394854d"),
    ("restrend", "1c0ff8af38fa3bb5300270b1b95ef297fa446f93")]]
CARX = dict(package="carx", kind="tarball", url="https://cran.r-project.org/src/contrib/Archive/carx/carx_0.7.1.tar.gz",
            sha256="70bf82a7e35980faa232cb756d286584c21ad9dbdf1c60a4f2f87f778dd4d8e3",
            deps=["tmvtnorm", "xts", "zoo", "Formula"])
# LOADEST and loadflex (W04C, N01): the smwr packages above, rloadest, smwrData and unitted, at pinned commits
_LOAD_DEPS = _SMWR_DEPS + ["segmented", "dplyr", "ggplot2", "EGRET", "MASS", "lazyeval", "tibble", "tidyselect",
                           "rlang", "Matrix"]
LOADS_R = [dict(s, deps=_LOAD_DEPS) for s in USGS_R[:4]] + [
    dict(package=n, kind="git", url=u, commit=c, deps=_LOAD_DEPS) for n, u, c in [
        ("rloadest", _GH + "rloadest", "8a8119f0b34264fab3b4d32af1f497b4f7d521d2"),
        ("smwrData", _GH + "smwrData", "dd3af58d47e8550cef021edb06198fe3db7aa27d"),
        ("unitted", "https://github.com/appling/unitted", "0585684dad309ee3ce4239b38366cba5631be18c"),
        ("loadflex", _GH + "loadflex", "1cb86c889e695002282540eac4f4192d4515b483")]]
# R-INLA is not on CRAN: its own repository (stable build). Its version is recorded with every row.
INLA_REPO = "https://inla.r-inla-download.org/R/stable"


def inla_fgn(t, y, X, j, seed):
    """Bayesian regression with fractional Gaussian noise (R-INLA) on the monthly grid: the design X with the
    trend in column j. Returns the posterior mean, sd and equal-tailed intervals of the trend coefficient, and its
    two-sided posterior tail probability as p (p < 0.05 iff the 95% credible interval excludes zero)."""
    _, cols, _ = monthly_grid(t, y, *X.T)
    i = np.arange(len(cols[0])) + 1
    d = pd.DataFrame({"y": cols[0], "i": i, "trend": cols[1 + j]})
    k = 0
    for c in range(X.shape[1]):
        if c != j:
            k += 1
            d[f"x{k}"] = cols[1 + c]
    ok = np.isfinite(d.trend)                       # design columns are known only in sampled months
    d.loc[~ok, [c for c in d.columns if c not in ("y", "i")]] = 0.0     # rows with y = NA carry no information
    out = r_frame("inla_fgn", d, seed)
    e = out["extra"]
    return dict(p=out["p"], estimate=e.pop("estimate"), se=e.pop("se"), lo90=e.pop("lo90"), hi90=e.pop("hi90"),
                lo95=e.pop("lo95"), hi95=e.pop("hi95"), extra=dict(e, months=int(ok.sum()), grid=int(len(d))))


# SEAWAVE-Q and the USGS anomaly function it is documented with (both archived on CRAN), by checksum
SEAWAVEQ_R = [
    dict(package="waterData", kind="tarball",
         url="https://cran.r-project.org/src/contrib/Archive/waterData/waterData_1.0.8.tar.gz",
         sha256="26fb803b45960c8e8ba0229fcfece651f443945aae1cb6281e8e9b83e0530421",
         deps=["lattice", "latticeExtra", "xml2", "lubridate", "dataRetrieval"]),
    dict(package="seawaveQ", kind="tarball",
         url="https://cran.r-project.org/src/contrib/Archive/seawaveQ/seawaveQ_2.0.2.tar.gz",
         sha256="5cc3dc1c403d3d8fbca3f3408268c74a55d129cc3a72dbd3e23450a5b5da9bf4",
         deps=["survival", "rms", "lubridate", "reshape2", "plyr"])]
R_SOURCES = {m: USGS_R for m in ("estrend_censseaken", "estrend_tobit", "usgs_kendall_ats", "estrend_sk")}
R_SOURCES["carx"] = [CARX]
R_SOURCES["seawave_q"] = SEAWAVEQ_R
R_METHODS |= {"estrend_censseaken", "estrend_tobit", "usgs_kendall_ats", "nada2_cenken", "nada2_censeaken", "carx",
              "estrend_sk", "inla_fgn", "seawave_q"}
R_PACKAGES["inla_fgn"] = ["INLA"]
R_PACKAGES["seawave_q"] = []
R_PACKAGES.update({m: [] for m in ("estrend_censseaken", "estrend_tobit", "usgs_kendall_ats", "carx", "estrend_sk")})
R_PACKAGES.update({"nada2_cenken": ["NADA2"], "nada2_censeaken": ["NADA2"]})
