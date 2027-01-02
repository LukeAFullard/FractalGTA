"""Study R01, new methods (NEW_METHODS_PROTOCOL.md): the real-river placebo test of docs/validation.md §13.

The records and placebos are those of validation/usgs/placebo_calibration.py, rebuilt from R01's frozen download
(run the R01 data notebook first): each of the 77 real USGS records with each of 12 synthetic 1/f^b placebo series
(b = 0.5, 1, 1.5; 4 draws), drawn from the script's own seed before anything else, so the pairs are identical to
the documented 924. A placebo has no relation to the river, so every rejection is a false positive. fgta_wq, OLS,
the block bootstrap and GLS CAR(1) are the R01 script notebook's rows; they are not run again here.

How each new method meets the placebo (the protocol, and its amendment of 29 December 2026):
  - regression methods (ARMA errors) add the placebo as a column to the script's design (level, 2 harmonics,
    flow, storage, linear trend) and test it, as the script's own comparison tests do;
  - Kendall-type tests without seasons take the residuals of that design, ordered by the placebo, so each method
    sees the placebo as its time axis and estimates its serial-dependence correction along that axis. Their rates
    are reported as lower bounds on their over-reporting against time, outside the verdicts;
  - partial Mann-Kendall takes the record and its same-day flow, ordered by the placebo;
  - the seasonal tests (Hirsch-Slack, correlated Seasonal Kendall) pair seasons by year, which a placebo axis does
    not have: not applicable here (S02 and N07 carry them).
"""
import sys
import zlib

import numpy as np
import pandas as pd

from . import core

STUDY = "R01"
for _p in (core.REPO / "validation", core.REPO / "validation" / "usgs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
PLACEBO_BETAS = (0.5, 1.0, 1.5)
K = 4                                   # draws per placebo beta, as in the documented run (924 pairs)
KENDALL_TYPE = ["yue_wang", "prewhitening_pw", "prewhitening_bcpw", "tfpw_yue", "tfpw_ws", "vctfpw", "three_pw",
                "block_bootstrap_mk", "sieve_t", "sieve_mk", "partial_mk", "hlt", "tfpwcu"]
REGRESSION = ["arma_errors", "fixed_b"]
METHODS = KENDALL_TYPE + REGRESSION
NOT_APPLICABLE = {"hirsch_slack_sk": "pairs seasons by year, which a placebo axis does not have",
                  "correlated_sk_hm": "pairs seasons by year, which a placebo axis does not have",
                  "estrend_sk": "ESTREND's Seasonal Kendall pairs seasons by year, which a placebo axis does not have"}


def _cache(smoke):
    from . import script
    work = core.work_dir(STUDY, "new_methods_data", smoke)
    dest = work / "data"
    if not (dest / "cache").exists():
        script._unpack_data(STUDY, smoke, dest)
    return dest / "cache"


def load_items(smoke=False):
    """Every (record, placebo) pair of placebo_calibration.py, rebuilt with its own code and seeds."""
    import os
    if smoke:
        os.environ.setdefault("FGTA_SITES_ONLY", "Choptank|Patuxent|Merrimack")
    import importlib
    import placebo_calibration as pc     # validation/usgs, on sys.path from the notebook's setup
    import usgs_data as ud
    importlib.reload(ud)                 # FGTA_SITES_ONLY is read at import
    import fgta_wq as fw  # noqa: F401
    from fgta_wq.design import harmonics, trend_column
    cache = _cache(smoke)
    items = []
    for wq, q, label in ud.SITES:
        for sp in ud.SPECIES:
            data = ud.load_series(wq, q, sp, cache)
            if data is None:
                continue
            g, t, y, feats, _, _ = data
            X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"], feats["sponge"], trend_column(t)])
            rng = np.random.default_rng(zlib.crc32(f"placebo{label}{sp}".encode()))
            for b in PLACEBO_BETAS:
                for k in range(K):
                    x1 = pc.placebo(b, t, rng)
                    rid = f"{label}|{sp}|b{b:g}|k{k}"
                    items.append((rid, dict(scenario=f"placebo_b{b:g}", trend_true=0.0),
                                  dict(t=t, y=y, X0=X0, x1=x1, flow=feats["flow"][:, 0],
                                       seed=zlib.crc32(rid.encode()), site=label, species=sp)))
    return items


def m_new(p):
    from . import newm
    method = p["method"]
    t, y, X0, x1 = p["t"], p["y"], p["X0"], p["x1"]
    if method in REGRESSION:
        X = np.column_stack([X0, x1])
        if method == "fixed_b":                      # scores in time order, like the script's own regressions
            return newm.fixed_b_test(X, y, X.shape[1] - 1, p["seed"])
        return newm.arma_errors(t, y, X, X.shape[1] - 1)
    coef, *_ = np.linalg.lstsq(X0, y, rcond=None)
    r = y - X0 @ coef
    o = np.argsort(x1, kind="stable")               # the placebo as the method's time axis
    axis = np.arange(t.size, dtype=float)           # evenly spaced positions along that axis
    if method in newm.R_METHODS:
        return newm.r_method(method, axis * newm.MONTH, r[o], y=y[o], flow=p["flow"][o], seed=p["seed"])
    if method in ("tfpw_ws", "vctfpw", "three_pw"):
        return newm.mannkendall_test(method, axis * newm.MONTH, r[o])
    if method == "hlt":
        return newm.hlt_test(axis * newm.MONTH, r[o])
    if method == "tfpwcu":
        return newm.tfpwcu_test(axis * newm.MONTH, r[o])
    raise KeyError(method)


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    from . import newm
    if method in NOT_APPLICABLE:
        print(f"{method}: not applicable to the placebo test ({NOT_APPLICABLE[method]}); see S02 and N07.")
        return pd.DataFrame(columns=core.COLUMNS)
    newm.setup(method)
    items = [(rid, meta, dict(pl, method=method)) for rid, meta, pl in load_items(smoke)]
    return core.run_records(STUDY, method, items, m_new, chunk=6, workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def first_look(rows):
    from . import s02
    ok = rows[rows.error.fillna("") == ""].copy()
    ok["reject"] = s02._decisions(ok, str(ok.method.iloc[0]) if len(ok) else "").astype(float) if len(ok) else []
    return ok.groupby("scenario", sort=False).agg(records=("reject", "size"), reject_at_5pct=("reject", "mean"),
                                                 median_seconds=("seconds", "median"))


def documented():
    """The R01 script's documented rates (validation/usgs/placebo_calibration_output.txt)."""
    rows = []
    for line in (core.REPO / "validation" / "usgs" / "placebo_calibration_output.txt").read_text().splitlines()[2:7]:
        f = line.split()
        rows.append(dict(method=f[0], all=float(f[1].rstrip("%")) / 100,
                         **{f"b={b:g}": float(v.rstrip("%")) / 100 for b, v in zip(PLACEBO_BETAS, f[-3:])}))
    return pd.DataFrame(rows)


def compare(smoke=False):
    """Rejection rate at 5% per method, overall (95% interval resampling whole records, as the script does) and by
    placebo beta, beside the documented rows of the script's methods. Kendall-type rows are lower bounds."""
    import placebo_calibration as pc
    from . import s02
    out = []
    for m in core.methods_with_results(STUDY, smoke):
        d = core.collect(STUDY, m, smoke)
        if d.empty:
            continue
        ok = d[d.error.fillna("") == ""].copy()
        ok["site"] = ok.record_id.str.split("|").str[0]
        ok["species"] = ok.record_id.str.split("|").str[1]
        ok["beta"] = ok.record_id.str.split("|").str[2].str[1:].astype(float)
        ok["rej"] = s02._decisions(ok, m).astype(float)
        lo, hi = pc.cluster_ci(ok, "rej") if len(ok) else (np.nan, np.nan)
        row = dict(method=m, kind="lower bound (placebo as time axis)" if m in KENDALL_TYPE else "direct",
                   n=len(ok), failed=len(d) - len(ok), all=ok.rej.mean(), lo=lo, hi=hi,
                   calibrated=bool(0.025 <= ok.rej.mean() <= 0.075))
        for b in PLACEBO_BETAS:
            row[f"b={b:g}"] = ok[ok.beta == b].rej.mean()
        out.append(row)
    new = pd.DataFrame(out)
    doc = documented().assign(kind="documented (R01 script)")
    return pd.concat([doc, new], ignore_index=True)
