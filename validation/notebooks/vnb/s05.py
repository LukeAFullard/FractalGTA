"""Study S05, new methods (NEW_METHODS_PROTOCOL.md): censored-data trend tests on the left-censored records of the
censoring study (docs/validation.md §5).

The records are those of validation/simulation/censoring.py, rebuilt with its own generator, seeds (10007 i + 13),
reporting limits and trend: 300 records per scenario, 30-50% censored, with constant or falling limits. fgta_wq's
censored test (kriging imputation + censoring-mirrored bootstrap) and the script's other methods are the S05
script notebook's rows; they are not run again. The censored methods get the record as a user would hold it: the
values, censored ones at their reporting limit, with the censoring flag. They take no covariates (the storage
scenario's flow enters only ESTREND's Tobit regression, which takes flow, and carx's design):

  estrend_censseaken   restrend::censSeaken, censored Seasonal Kendall, on the monthly grid
  estrend_tobit        restrend::tobitTrends (ESTREND Tobit regression: first-order Fourier season, flow where it
                       exists, linear time), in a restrend project
  usgs_kendall_ats     smwrQW::kendallATS.test, Kendall test with the Akritas-Theil-Sen slope, all samples
  nada2_cenken         NADA2::cenken, the same test in NADA2
  nada2_censeaken      NADA2::censeaken, seasonal (calendar months), permutation p-value (R = 4,999)
  carx                 carx 0.7.1: censored regression with AR(1) errors, the script's design plus the trend, on the
                       monthly grid; the trend coefficient's test from carx's bootstrap standard errors
"""
import numpy as np
import pandas as pd

from . import core

STUDY = "S05"
N_RECORDS, N_SMOKE = 300, 3
METHODS = ["estrend_censseaken", "estrend_tobit", "usgs_kendall_ats", "nada2_cenken", "nada2_censeaken", "carx"]
FLOW_COLUMN = 5                      # same-day flow in storage_mod's design (as in S02)
ORIGIN = np.datetime64("2000-01-01")


def _key(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def record(name, seed):
    """One record exactly as censoring.trial builds it."""
    from censoring import SCEN
    from fgta_wq.design import trend_column
    from trend_calibration import gen
    dgp, (q1, q2), tr = SCEN[name]
    t, y0, X0, _ = gen(dgp, seed, 0.0)
    sd = y0.std()
    L = (t.max() - t.min()) / 365.25
    x1 = trend_column(t)
    slope = tr * sd / L
    y = y0 + slope * (x1 - x1.mean())
    mid = t.min() + 0.5 * (t.max() - t.min())
    dl = np.where(t < mid, np.quantile(y0, q1), np.quantile(y0, q2))
    cens = y < dl
    yc = np.where(cens, dl, y)
    return dict(t=t, yc=yc, cens=cens, dl=dl, X0=X0, x1=x1, slope=slope, storage=dgp == "storage_mod")


def load_items(smoke=False):
    from censoring import SCEN
    n = N_SMOKE if smoke else N_RECORDS
    items = []
    for name, (dgp, _, tr) in SCEN.items():
        for i in range(n):
            items.append((f"{_key(name)}_{i:03d}", dict(scenario=name, trend_true=float(tr)),
                          dict(name=name, seed=10007 * i + 13)))
    return items


def m_new(p):
    from . import newm
    r = record(p["name"], p["seed"])
    t, yc, cens, dl = r["t"], r["yc"], r["cens"].astype(int), r["dl"]
    year, month = newm.calendar(t)
    dec = t / newm.YEAR
    method = p["method"]
    if method in ("usgs_kendall_ats", "nada2_cenken", "nada2_censeaken"):
        d = pd.DataFrame(dict(dec=dec, value=yc, cens=cens, month=month))
    elif method == "estrend_tobit":
        d = pd.DataFrame(dict(date=(ORIGIN + np.round(t).astype("timedelta64[D]")).astype(str), value=yc, cens=cens))
        if r["storage"]:
            d["flow"] = r["X0"][:, FLOW_COLUMN]
    elif method == "estrend_censseaken":
        _, (v, c), _ = newm.monthly_grid(t, yc, cens.astype(float))
        pad = (-len(v)) % 12          # whole years, ending in a December: censSeaken pads a shorter series itself
        v, c = np.r_[v, np.full(pad, np.nan)], np.r_[c, np.full(pad, np.nan)]   # but then fails (amendment 10)
        d = pd.DataFrame(dict(value=v, cens=c))
    elif method == "carx":
        X = np.column_stack([r["X0"], r["x1"]])
        _, cols, _ = newm.monthly_grid(t, yc, cens.astype(float), dl, *X.T)
        v, c, lim, Xg = cols[0], cols[1], cols[2], np.column_stack(cols[3:])
        d = pd.DataFrame(dict(value=v, cens=c, dl=lim))
        for k in range(Xg.shape[1]):
            d[f"x{k + 1}"] = np.nan_to_num(Xg[:, k])
    else:
        raise KeyError(method)
    out = newm.r_frame(method, d, seed=p["seed"])
    if method == "carx":
        e = out["extra"]
        out = dict(p=out["p"], estimate=e.pop("estimate"), se=e.pop("se"), lo95=e.pop("lo95"), hi95=e.pop("hi95"),
                   extra=e)
    out.setdefault("extra", {})["censored"] = float(r["cens"].mean())
    return out


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    from . import newm
    newm.setup(method)
    items = [(rid, meta, dict(pl, method=method)) for rid, meta, pl in load_items(smoke)]
    return core.run_records(STUDY, method, items, m_new, chunk=5, workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def first_look(rows):
    ok = rows[rows.error.fillna("") == ""]
    return ok.assign(reject=ok.p <= 0.05).groupby("scenario", sort=False).agg(
        records=("reject", "size"), reject_at_5pct=("reject", "mean"), median_seconds=("seconds", "median"))


def documented():
    """Rejection rates of the S05 script's methods (censoring_output.txt): the uncensored reference, half-limit,
    Tobit imputation, kriging, and fgta_wq's censored test (kriging+cb)."""
    rows = []
    names = ["true", "half", "tobit", "kriging", "fgta_wq_censored"]
    from censoring import SCEN
    for line in (core.REPO / "validation" / "simulation" / "censoring_output.txt").read_text().splitlines():
        for sc in SCEN:
            if line.startswith(sc + " "):
                f = line[len(sc):].split()
                vals = f[1:]
                rows.append(dict(scenario=sc, **{f"doc_{n}": float(vals[4 * k]) for k, n in enumerate(names)}))
    return pd.DataFrame(rows)


def compare(smoke=False):
    """Rejection rate at 5% per scenario: the false-positive rate on the no-trend scenarios (calibrated if
    2.5-7.5%), power on the trend scenarios, beside the documented S05 methods."""
    out = []
    for m in METHODS:
        d = core.collect(STUDY, m, smoke)
        if d.empty:
            continue
        ok = d[d.error.fillna("") == ""]
        for sc, g in ok.groupby("scenario", sort=False):
            r, lo, hi, n = core.rate_ci(g.p <= 0.05)
            out.append(dict(scenario=sc, method=m, reject=r, n=n, failed=int((d.scenario == sc).sum()) - n))
    tab = pd.DataFrame(out)
    if tab.empty:
        return tab
    w = tab.pivot_table(index="scenario", columns="method", values="reject", sort=False).reset_index()
    return w.merge(documented(), on="scenario", how="left")
