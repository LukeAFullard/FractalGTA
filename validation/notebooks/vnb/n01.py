"""Study N01, new methods (NEW_METHODS_PROTOCOL.md): LOADEST and the loadflex composite method on the McDowell et al.
(2025) sensor records, beside fgta_wq's load bands (the N01 script notebook, docs/validation.md §19).

Each run is one of high_frequency_loads.py's: a record (nitrate-N, or total P from turbidity) with at least 3 years
of data, a grab design (monthly on day 5, 12, 19 or 26; weekly on Tuesday or Thursday; 12:00, nearest reading with
both values within 2 hours) and the same truth (the sensor's daily load on complete days, summed over each July-June
water year with at least 300 complete days, and over the whole record). The grabs, the truth and the scored days are
taken from the script's own functions (grabs, daily_truth, water_year), unchanged. As in that script, grabs with a
concentration of zero or below are dropped and one grab is kept per day.

LOADEST and loadflex are calibrated on the grabs' concentrations with the day's mean discharge (m3/s), as LOADEST
is used with daily flow, and predict every day of the record (discharge interpolated across gaps, as the script
does for fgta_wq); the loads are summed over the same complete days as the truth.
"""
import sys

import numpy as np
import pandas as pd

from . import core

for _p in (core.REPO / "validation", core.REPO / "validation" / "nz", core.REPO / "validation" / "wrtds"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STUDY = "N01"
METHODS = ["loadest_loads", "loadflex_loads"]
R_METHOD = {"loadest_loads": "loadest", "loadflex_loads": "loadflex_composite"}
SMOKE_RECORDS = 2


def _work(method, smoke, shard):
    W = core.work_dir(STUDY, f"{method}_shard{shard}", smoke)
    core.unpack_files(core.read_input(STUDY, "hf", smoke, dtype=str), W)
    hits = sorted(W.rglob("records.csv"))
    if not hits:
        raise FileNotFoundError(f"records.csv not found in N01's inputs under {W}")
    return hits[0].parent


def load_items(method, smoke=False, shard=0):
    import high_frequency_loads as hf
    work = _work(method, smoke, shard)
    S = pd.read_csv(work / "records.csv")
    recs = S[S.years >= hf.MIN_YEARS].record.tolist()
    if smoke:
        recs = recs[:SMOKE_RECORDS]
    return [(f"{r}_{sc}_{k}", dict(scenario=f"{r.split('_')[0]} {sc}", trend_true=np.nan),
             dict(work=str(work), record=r, scheme=sc, k=k, method=method))
            for r in recs for sc, ks in hf.SCHEMES.items() for k in ks]


def m_loads(p):
    from pathlib import Path
    import high_frequency_loads as hf
    from .w04c import run_loads_r
    work = Path(p["work"])
    name, scheme, k = p["record"], p["scheme"], p["k"]
    d = pd.read_csv(work / f"{name}.csv.gz", parse_dates=["time"])
    D = hf.daily_truth(d)
    full = np.arange(D.index.min(), D.index.max() + 1)
    qd = D.q.reindex(full).interpolate(limit_direction="both").to_numpy()
    g = hf.grabs(d, scheme, k)
    if len(g) < 24:
        raise ValueError(f"{len(g)} grabs: fewer than 24 (the script's rule)")
    t = ((g.time.dt.normalize() - hf.EPOCH).dt.days).to_numpy().astype(int)
    keep = g.c.to_numpy() > 0
    t, c = t[keep], g.c.to_numpy()[keep]
    t, first = np.unique(t, return_index=True)
    c = c[first]
    comp = D.index[D.complete].intersection(pd.Index(full))
    wy = hf.water_year(np.asarray(comp))
    grp = pd.Series("", index=full)
    for yv in np.unique(wy):
        dd = comp[wy == yv]
        if len(dd) >= 300:
            grp.loc[dd] = f"wy{yv}"
    scored = pd.Series(0, index=full)
    scored.loc[comp] = 1
    dates = (hf.EPOCH + pd.to_timedelta(full, unit="D")).strftime("%Y-%m-%d")
    daily = pd.DataFrame({"date": dates, "q": qd, "grp": grp.to_numpy(), "scored": scored.to_numpy()})
    sample = pd.DataFrame({"date": (hf.EPOCH + pd.to_timedelta(t, unit="D")).strftime("%Y-%m-%d"), "value": c,
                           "q": np.interp(t, full, qd)})
    A, model = run_loads_r(work / "tmp" / f"{name}_{scheme}_{k}_{p['method']}", R_METHOD[p["method"]], "cms",
                           daily, sample)
    rows = []
    for lab in A.index:
        dd = comp if lab == "record" else comp[wy == int(lab[2:])]
        a = A.loc[lab]
        row = dict(record_suffix=f"_{lab}", truth=float(D.load.loc[dd].sum()), estimate=float(a.load),
                   extra=dict(n=int(len(t)), days=int(len(dd)), model=model, unit=lab))
        if "lo95" in A:
            row.update(lo95=float(a.lo95), hi95=float(a.hi95))
        rows.append(row)
    return dict(rows=rows)


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    assert method in METHODS, method
    from . import newm
    core.ensure_r([], sources=newm.LOADS_R)
    return core.run_records(STUDY, method, load_items(method, smoke, shard), m_loads, chunk=2, workers=workers,
                            smoke=smoke, shard=shard, nshard=nshard)


def first_look(rows):
    ok = rows[rows.error.fillna("") == ""]
    e = 100 * (ok.estimate / ok.truth - 1)
    kind = np.where(ok.record_id.str.endswith("_record"), "whole record", "water year")
    return ok.assign(abs_err=e.abs(), kind=kind).groupby(["scenario", "kind"], sort=False).agg(
        cases=("abs_err", "size"), median_abs_error_pct=("abs_err", "median"), median_seconds=("seconds", "median"))


def documented():
    """fgta_wq's rows of the documented run (high_frequency_loads_rows.csv), in this module's record ids. Its band
    is the 90% band (5-95%); the protocol's 95% coverage needs the N01 fgta_wq notebook's draws, which the script
    does not keep, so its 90% coverage is shown and marked."""
    f = core.REPO / "validation" / "nz" / "high_frequency_loads_rows.csv"
    D = pd.read_csv(f)
    return pd.DataFrame(dict(record_id=D.record + "_" + D.scheme + "_" + D.rep.astype(str) + "_" + D.unit,
                             scenario=D.species + " " + D.scheme, truth=D.truth, estimate=D.med, lo90=D.lo, hi90=D.hi))


def compare(smoke=False):
    """NEW_METHODS_PROTOCOL.md's load scores per constituent, design and unit (water year, whole record): median
    error and median absolute error of each method's load against the sensor's, on the cases every method has, and
    the coverage of LOADEST's 95% interval beside fgta_wq's 90% band (the documented run's)."""
    got = {"fgta_wq (documented)": documented()}
    for m in METHODS:
        d = core.collect(STUDY, m, smoke)
        if not d.empty:
            got[m] = d[d.error.fillna("") == ""]
    got = {m: d.set_index("record_id") for m, d in got.items()}
    if len(got) < 2:
        return pd.DataFrame()
    common = sorted(set.intersection(*(set(d.index) for d in got.values())))
    out = []
    for m, d in got.items():
        x = d.loc[common].copy()
        x["kind"] = np.where(x.index.str.endswith("_record"), "whole record", "water year")
        x["err"] = 100 * (x.estimate / x.truth - 1)
        for (sc, kd), g in x.groupby(["scenario", "kind"]):
            cov95 = ((g.truth >= g.lo95) & (g.truth <= g.hi95)).mean() if "lo95" in g and g.lo95.notna().all() \
                else np.nan
            cov90 = ((g.truth >= g.lo90) & (g.truth <= g.hi90)).mean() if "lo90" in g and g.lo90.notna().all() \
                else np.nan
            out.append(dict(design=sc, unit=kd, method=m, cases=len(g), median_error_pct=g.err.median(),
                            median_abs_error_pct=g.err.abs().median(), coverage95=cov95, coverage90=cov90))
    return pd.DataFrame(out)
