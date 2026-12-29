"""Study W04C: arena C of the WRTDS head-to-head (validation/wrtds/HEAD_TO_HEAD_PROTOCOL.md; docs/validation.md §15):
annual nitrate loads against USGS sensor records, from grab samples taken out of the sensor record.

The notebooks run the functions of validation/wrtds/sensor_loads.py and head_to_head.R, unchanged.

Inputs (data notebook): the 32 sites of the documented run (validation/wrtds/sensor_loads_rows.csv), downloaded
again with the original query (approved daily nitrate + nitrite and discharge from NWIS, to 30 September 2025), and
their scored water years from the original rule (`span`). The site list is taken from the documented run, not
chosen again from today's NWIS catalogue, which has changed since. The data notebook reports any site whose scored
water years differ from the documented ones (for example after a revision of the approved data).

Methods (one notebook each):
  wrtds_loads      WRTDS surfaces (EGRET; windowY 7, windowQ 2, windowS 0.5)
  wrtds_k_loads    WRTDS-K (EGRET WRTDSKalman defaults), from the same kind of fit
  fgta_wq_loads    fgta_wq decompose_bands (B = 200, flow and storage terms), with its 90% band
One row per run (site, grab design, replicate) and water year: the estimate and, in `truth`, the measured load.

WRTDS-K's seed. EGRET's WRTDSKalman defaults to seed = NA, and the documented run used that default, so its WRTDS-K
loads were one unseeded Monte Carlo draw (200 iterations) and cannot be reproduced exactly; reruns differ from it by
about 0.1% of a year's load or less. The notebooks pass a fixed seed per run (sensor_loads.wrtds_part), so the rerun
itself is reproducible. The method is unchanged.
"""
import json
import sys

import numpy as np
import pandas as pd

from . import core
from .w04 import _agree, _extra, _score

STUDY = "W04C"
V = core.REPO / "validation"
for _p in (V, V / "wrtds"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R_PACKAGES = ["EGRET", "EGRETci", "jsonlite"]
SMOKE_SITES = 2


def documented_sites():
    return sorted(pd.read_csv(V / "wrtds" / "sensor_loads_rows.csv", dtype={"site": str}).site.unique())


def build_inputs(smoke=False):
    import sensor_loads as sl
    work = core.work_dir(STUDY, "data", smoke, fresh=False)
    (work / "raw").mkdir(exist_ok=True)
    sites = documented_sites()
    doc = pd.read_csv(V / "wrtds" / "sensor_loads_rows.csv", dtype={"site": str})
    if smoke:     # the two sites with the fewest weekly site-years
        sites = list(doc[doc.scheme == "weekly"].groupby("site").size().sort_values(kind="stable").index[:SMOKE_SITES])
    keep, report = [], []
    for s in sites:
        f = sl.download(work, s)
        info = None
        if f is not None:
            info = sl.span(pd.read_csv(f, parse_dates=["date"]).set_index("date"))
        if info is not None:
            keep.append(dict(site=s, **info))
        documented = sorted(doc[doc.site == s].wy.unique())
        now = sorted(int(y) for y in info["complete_wy"].split()) if info else []
        report.append(dict(site=s, downloaded=f is not None, kept=info is not None,
                           documented_scored_years=len(documented),
                           same_years_as_documented=bool(set(documented) <= set(now)),
                           years_now=" ".join(map(str, now))))
    R = pd.DataFrame(report)
    print(f"sites: {len(sites)}; downloaded {int(R.downloaded.sum())}; kept {int(R.kept.sum())}; "
          f"every documented scored year still scored: {int(R.same_years_as_documented.sum())} of {len(R)}")
    if (~R.same_years_as_documented).any():
        print(R[~R.same_years_as_documented].to_string(index=False))
    d = core.data_dir(STUDY, smoke)
    d.mkdir(parents=True, exist_ok=True)
    R.to_csv(d / "check_against_original.csv", index=False)
    K = pd.DataFrame(keep)
    K.to_csv(work / "sites.csv", index=False)
    files = [work / "raw" / f"{s}.csv.gz" for s in K.site]
    return {"sites": core.pack_files(work, [work / "sites.csv"]), "raw": core.pack_files(work, files)}


def _items(method, smoke, shard):
    import sensor_loads as sl
    W = core.work_dir(STUDY, f"{method}_shard{shard}", smoke)
    for name in ("sites", "raw"):
        core.unpack_files(core.read_input(STUDY, name, smoke, dtype=str), W)
    S = pd.read_csv(W / "sites.csv", dtype={"site": str})
    return [(f"{s['site']}_{scheme}_{k}", dict(scenario=scheme, trend_true=np.nan),
             dict(W=str(W), s=s, scheme=scheme, k=k)) for s, scheme, k in sl.jobs(S)]


def _rows(p, which):
    from pathlib import Path
    import sensor_loads as sl
    P = sl.prepare(Path(p["W"]), p["s"], p["scheme"], p["k"])
    n = len(P["g"])
    sl.check_grabs(P)
    if which == "fgta":
        L, beta = sl.fgta_part(P)
        U = sl.units(P, L=L)
        extra = dict(n=n, beta=beta)
    else:
        try:
            fx = sl.wrtds_part(Path(p["W"]), P)
        except RuntimeError as e:
            log = Path(p["W"]) / "tmp" / P["name"] / "r.log"
            core.check_environment_fault(log.read_text() if log.exists() else str(e))
            raise
        U = sl.units(P, fx=fx)
        extra = dict(n=n)
    rows = []
    for u in U:
        r = dict(record_suffix=f"_wy{u['wy']}", truth=u["truth"], extra=dict(extra, days=u["days"]))
        if which == "fgta":
            r.update(estimate=u["fgta"], lo90=u["lo"], hi90=u["hi"])
            m = (P["wy"] == u["wy"]) & P["obs"]       # the 95% band too, for NEW_METHODS_PROTOCOL.md's coverage
            r["lo95"], r["hi95"] = (float(v) for v in np.quantile(L[m].sum(axis=0).to_numpy(), [0.025, 0.975]))
        else:
            r.update(estimate=u[which])
        rows.append(r)
    return dict(rows=rows)


def m_wrtds_loads(p):
    return _rows(p, "wrtds")


def m_wrtds_k_loads(p):
    return _rows(p, "wrtdsk")


def m_fgta_wq_loads(p):
    return _rows(p, "fgta")


def run_loads_r(rd, method, flow_units, daily, sample):
    """vnb/r/loads.R on one run (daily: date, q, grp, scored; sample: date, value, q). Returns the per-period
    table indexed by grp ("record" for every scored day) and the LOADEST model number chosen."""
    import subprocess
    from pathlib import Path
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    daily.to_csv(rd / "daily.csv", index=False)
    sample.to_csv(rd / "sample.csv", index=False)
    r = subprocess.run(["Rscript", str(Path(__file__).resolve().parent / "r" / "loads.R"), method, flow_units,
                        str(rd / "daily.csv"), str(rd / "sample.csv"), str(rd / "loads.csv")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        core.check_environment_fault(r.stdout + r.stderr)
        raise RuntimeError((r.stdout + r.stderr)[-400:])
    model = int(r.stdout.split("MODEL")[1].split()[0])
    return pd.read_csv(rd / "loads.csv", dtype={"grp": str}).set_index("grp"), model


def _rows_new(p, method):
    """LOADEST or the loadflex composite method (NEW_METHODS_PROTOCOL.md) on one run: the grabs with their daily
    discharge, and every day of the run's window. Water-year loads are summed over the same days as the truth (days
    with both measured values); LOADEST's with its 95% interval, loadflex's without (loadflex 1.9.5 gives none)."""
    from pathlib import Path
    import sensor_loads as sl
    P = sl.prepare(Path(p["W"]), p["s"], p["scheme"], p["k"])
    sl.check_grabs(P)
    scored = np.isin(P["wy"], P["comp"]) & P["obs"]
    daily = pd.DataFrame({"date": P["win"].strftime("%Y-%m-%d"), "q": P["q"].reindex(P["win"]).to_numpy(),
                          "grp": np.where(scored, P["wy"].astype(str), ""), "scored": scored.astype(int)})
    g = P["g"]
    sample = pd.DataFrame({"date": g.date.dt.strftime("%Y-%m-%d"), "value": g.value,
                           "q": P["q"].reindex(g.date).to_numpy()})
    A, model = run_loads_r(Path(p["W"]) / "tmp" / f"{P['name']}_{method}", method, "cfs", daily, sample)
    rows = []
    for yv in P["comp"]:
        m = (P["wy"] == yv) & P["obs"]
        a = A.loc[str(yv)]
        row = dict(record_suffix=f"_wy{yv}", truth=float(P["truth"][m].sum()), estimate=float(a.load),
                   extra=dict(n=len(g), days=int(m.sum()), model=model, days_predicted=int(a.days)))
        if "lo95" in A:
            row.update(lo95=float(a.lo95), hi95=float(a.hi95))
        rows.append(row)
    return dict(rows=rows)


def m_loadest_loads(p):
    return _rows_new(p, "loadest")


def m_loadflex_loads(p):
    return _rows_new(p, "loadflex_composite")


NEW = {"loadest_loads": m_loadest_loads, "loadflex_loads": m_loadflex_loads}

METHODS = {"wrtds_loads": dict(fn=m_wrtds_loads, r=True), "wrtds_k_loads": dict(fn=m_wrtds_k_loads, r=True),
           "fgta_wq_loads": dict(fn=m_fgta_wq_loads, r=False)}


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    if method in NEW:
        from . import newm
        core.ensure_r([], sources=newm.LOADS_R)
        return core.run_records(STUDY, method, _items(method, smoke, shard), NEW[method], chunk=2, workers=workers,
                                smoke=smoke, shard=shard, nshard=nshard)
    spec = METHODS[method]
    if spec["r"]:
        core.ensure_r(R_PACKAGES)
    items = _items(method, smoke, shard)
    return core.run_records(STUDY, method, items, spec["fn"], chunk=2, workers=workers, smoke=smoke, shard=shard,
                            nshard=nshard)


def first_look(rows):
    ok = rows[rows.error.fillna("") == ""]
    e = 100 * (ok.estimate / ok.truth - 1)
    return ok.assign(abs_err=e.abs()).groupby(["method", "scenario"], sort=False).agg(
        site_years=("abs_err", "size"), median_abs_error_pct=("abs_err", "median"),
        median_seconds=("seconds", "median"))


def report(smoke=False):
    """Rebuild the original per-run files from the three methods' rows and score them with sensor_loads.score."""
    import sensor_loads as sl
    out = core.tree(smoke) / "compare" / STUDY
    out.mkdir(parents=True, exist_ok=True)
    W = core.work_dir(STUDY, "compare", smoke)
    written, incomplete = write_runs(W, smoke)
    print(f"runs with results from all three methods: {written}; not yet complete: {incomplete}")
    print("WRTDS-K: the documented loads came from an unseeded run (EGRET's default), so they differ from this "
          "seeded rerun by Monte Carlo noise of about 0.1% or less.")
    print("The sensitivity check without the sites used in earlier trend tests is not rerun: that site list "
          "(used_before.txt) is not in the repository.")
    if not written:
        return
    new = _score(sl.score, (W,), V / "wrtds" / "sensor_loads_rows.csv", V / "wrtds" / "sensor_loads_output.txt",
                 out, "sensor_loads_output.txt")
    if new is not None:
        doc = pd.read_csv(V / "wrtds" / "sensor_loads_rows.csv", dtype={"site": str}, float_precision="round_trip")
        a = _agree(new, doc, ["site", "scheme", "rep", "wy"], ["days", "truth", "wrtds", "wrtdsk", "fgta", "lo", "hi"])
        a.to_csv(out / "sensor_loads_rows_vs_documented.csv", index=False)
        print("\nPer site-year, rerun against the committed sensor_loads_rows.csv:")
        print(a.to_string(index=False))


def write_runs(W, smoke):
    """sites.csv and the original runs/*.json files of sensor_loads.py, rebuilt from the three methods' rows.
    Returns (runs written, runs not yet complete)."""
    import sensor_loads as sl
    core.unpack_files(core.read_input(STUDY, "sites", smoke, dtype=str), W)
    (W / "runs").mkdir(exist_ok=True)
    got = {m: core.collect(STUDY, m, smoke) for m in METHODS}
    S = pd.read_csv(W / "sites.csv", dtype={"site": str})
    written = incomplete = 0
    for s, scheme, k in sl.jobs(S):
        name = f"{s['site']}_{scheme}_{k}"
        res = dict(site=s["site"], scheme=scheme, rep=k)
        parts = {m: g[g.record_id.str.startswith(name + "_")] for m, g in got.items()}
        if any(p.empty for p in parts.values()):
            incomplete += 1
            continue
        errs = [str(e) for p in parts.values() for e in p.error.dropna() if str(e)]
        if errs:
            res["error"] = errs[0][:300]
        else:
            by = {m: p.assign(wy=p.record_id.str.rsplit("_wy", n=1).str[1].astype(int)).set_index("wy")
                  for m, p in parts.items()}
            units = []
            for wy, r in by["fgta_wq_loads"].iterrows():
                units.append(dict(wy=int(wy), days=_extra(r).get("days"), truth=float(r.truth),
                                  wrtds=float(by["wrtds_loads"].estimate[wy]),
                                  wrtdsk=float(by["wrtds_k_loads"].estimate[wy]),
                                  fgta=float(r.estimate), lo=float(r.lo90), hi=float(r.hi90)))
            res["units"] = units
            res["n"] = _extra(by["fgta_wq_loads"].iloc[0]).get("n")
        (W / "runs" / f"{name}.json").write_text(json.dumps(res))
        written += 1
    return written, incomplete



def compare(smoke=False):
    """NEW_METHODS_PROTOCOL.md's load scores, per grab design: each method's median error and median absolute error
    of the scored water-year loads against the sensor's measured load, and the coverage of its 95% interval, on
    the site-years every method has. A new method counts against fgta_wq if its median absolute error is more than
    10% (relative) below fgta_wq's and its 95% interval covers the measured load at least as often."""
    got = {m: core.collect(STUDY, m, smoke) for m in list(METHODS) + list(NEW)}
    got = {m: d[d.error.fillna("") == ""].set_index("record_id") for m, d in got.items() if not d.empty}
    if not got:
        return pd.DataFrame()
    common = sorted(set.intersection(*(set(d.index) for d in got.values())))
    out = []
    for m, d in got.items():
        x = d.loc[common]
        e = 100 * (x.estimate / x.truth - 1)
        for scheme, ee in e.groupby(x.scenario):
            xx = x[x.scenario == scheme]
            cov = ((xx.truth >= xx.lo95) & (xx.truth <= xx.hi95)).mean() if xx.lo95.notna().all() else np.nan
            out.append(dict(design=scheme, method=m, site_years=len(ee), median_error_pct=ee.median(),
                            median_abs_error_pct=ee.abs().median(), coverage95=cov))
    tab = pd.DataFrame(out)
    if tab.empty or "fgta_wq_loads" not in set(tab.method):
        return tab
    ref = tab[tab.method == "fgta_wq_loads"].set_index("design")
    tab["mae_vs_fgta_wq"] = tab.median_abs_error_pct / tab.design.map(ref.median_abs_error_pct)
    tab["counts_against_fgta_wq"] = [
        (r.method in NEW) and (r.mae_vs_fgta_wq < 0.9) and (r.coverage95 >= ref.coverage95.get(r.design, np.inf))
        for r in tab.itertuples()]
    return tab
