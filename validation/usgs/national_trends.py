"""The USGS's published national river trends, re-tested (validation/usgs/NATIONAL_TRENDS_PROTOCOL.md).

Oelsner et al. (2017, SIR 2017-5006) report flow-normalised concentration trends from WRTDS for US rivers in four
periods ending in 2012, with a likelihood from the WRTDS bootstrap test (De Cicco et al. 2017, ScienceBase
582c7406e4b04d580bd377e2 (input) and 582c7affe4b04d580bd37805 (output)). This re-tests the same samples with fgta_wq.

Usage
    python -I national_trends.py flows INFO.csv FLOWCACHE                    daily discharge for every flow gauge
    python -I national_trends.py check BOOTOUT.csv DATADIR INFO.csv FLOWCACHE   data alignment (Q on sample days)
    python -I national_trends.py run BOOTOUT.csv DATADIR INFO.csv FLOWCACHE OUT [workers]
    python -I national_trends.py score BOOTOUT.csv OUT > national_trends_output.txt
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FLOW_START, FLOW_END = "1960-10-01", "2012-09-30"
CFS_TO_CMS = 0.028316846592


def gauge_id(g: str) -> str:
    g = str(g).strip()
    return g.zfill(8) if len(g) == 7 else g


def flows(info: Path, cache: Path, shard: int = 0, nshard: int = 1):
    import usgs_data as ud
    I = pd.read_csv(info, dtype=str)
    gauges = sorted({gauge_id(g) for g in I.Gage_number.dropna()})[shard::nshard]
    print(f"{len(gauges)} gauges", flush=True)
    bad = []
    for k, g in enumerate(gauges):
        for attempt in range(3):
            try:
                ud.fetch_daily_q(g, FLOW_START, FLOW_END, cache)
                break
            except Exception as e:                                    # noqa: BLE001
                if attempt == 2:
                    bad.append((g, repr(e)[:120]))
                time.sleep(2 * (attempt + 1))
        if k % 100 == 0:
            print(k, g, flush=True)
    pd.DataFrame(bad, columns=["gauge", "error"]).to_csv(cache / f"flow_failures_{shard}_{nshard}.csv", index=False)
    print(f"done; failures: {len(bad)}", flush=True)


# ============================================================================ records
EPOCH = pd.Timestamp("1970-01-01")
B = 199


def records(bootout: Path) -> pd.DataFrame:
    """Accepted WRTDS flow-normalised concentration trends (rejected_model False)."""
    b = pd.read_csv(bootout, dtype={"Site_no": str})
    b = b[~b.rejected_model.astype(bool)].reset_index(drop=True)
    b["rid"] = b.index
    return b


def load_samples(datadir: Path, site: str, param: str, y0: int, y1: int) -> pd.DataFrame | None:
    """Samples of water years y0..y1: one value per day; a censored value enters at its upper limit."""
    f = datadir / "Sample" / f"{param}_{site}_Sample.csv"
    d = pd.read_csv(f)
    d = d[(d.waterYear >= y0) & (d.waterYear <= y1)].copy()
    d["cens"] = d.Uncen == 0
    d["val"] = np.where(d.cens, d.ConcHigh, d.ConcAve)
    d["interval"] = d.cens & (d.ConcLow.fillna(0) > 0)
    d = d[d.val > 0]
    if d.empty:
        return None
    d["day"] = ((pd.to_datetime(d.Date) - EPOCH).dt.days).astype(int)
    d["ly"] = np.log10(d.val)
    out = []
    for day, g in d.groupby("day"):                       # same-day samples: mean of the detected values, else the
        u = g[~g.cens]                                   # highest limit
        if len(u):
            out.append((day, float(u.ly.mean()), False, False, float(u.Q.mean())))
        else:
            out.append((day, float(g.ly.max()), True, bool(g.interval.any()), float(g.Q.mean())))
    return pd.DataFrame(out, columns=["day", "y", "cens", "interval", "Q"])


def info_for(datadir: Path, site: str, param: str) -> dict:
    return pd.read_csv(datadir / "INFO" / f"{param}_{site}_INFO.csv", dtype=str).iloc[0].to_dict()


def daily_flow(cache: Path, gauge: str) -> pd.DataFrame | None:
    f = cache / f"dv_{gauge}_{FLOW_START}_{FLOW_END}.csv.gz"
    if not f.exists():
        return None
    q = pd.read_csv(f)
    if q.empty:
        return None
    q["day"] = ((pd.to_datetime(q.date) - EPOCH).dt.days).astype(int)
    return q[["day", "q"]]


def one(args):
    r, datadir, cache, out = args
    fo = out / f"{r['rid']:05d}.json"
    if fo.exists():
        return
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    site, param = r["Site_no"], r["param_nm"]
    res = dict(rid=r["rid"], site=site, param=param, y0=int(r["yearStart"]), y1=int(r["yearEnd"]))
    try:
        info = info_for(datadir, site, param)
        gauge = gauge_id(info["Gage_number"])
        res["gauge"] = gauge
        d = load_samples(datadir, site, param, res["y0"], res["y1"])
        q = daily_flow(cache, gauge)
        if d is None or len(d) < 20:
            res["skip"] = "fewer than 20 samples"
        elif len(d) > 2300:
            res["skip"] = "more than 2,300 sample days"
        elif q is None:
            res["skip"] = "no daily flow"
        else:
            qs = q.set_index("day").q
            on = qs.reindex(d.day)
            ok = on.notna().to_numpy() & (d.Q.to_numpy() > 0)
            res.update(n=int(len(d)), cens_frac=float(d.cens.mean()), n_interval=int(d.interval.sum()),
                       flow_ratio=float(np.median(on.to_numpy()[ok] * CFS_TO_CMS / d.Q.to_numpy()[ok])) if ok.any()
                       else float("nan"), flow_lead_years=float((d.day.min() - q.day.min()) / 365.25))
            span = (q.day >= d.day.min() - int(10 * 365.25)) & (q.day <= d.day.max())
            qq = q[span]
            if not np.isin(d.day.to_numpy(), qq.day.to_numpy()).all():
                res["skip"] = "daily flow missing on sample days"
            else:
                seed = zlib.crc32(f"national {site} {param} {res['y0']} {res['y1']}".encode())
                rep = fw.site_report(d.day.to_numpy(), d.y.to_numpy(), qq.day.to_numpy(), qq.q.to_numpy(),
                                     censored=d.cens.to_numpy() if d.cens.any() else None, B=B, steps=False,
                                     flow_normalised=False, memory=False, washout=False, rng=seed)
                res["beta"] = float(rep.beta.beta)
                res["nugget"] = float(rep.beta.nugget_fraction)
                res["errors"] = rep.errors
                for k, t in rep.trends.items():
                    res[k] = dict(est=float(t.estimate), p=float(t.p_boot), p_increase=float(t.p_increase),
                                  C=float(t.p_direction), lo=float(t.ci95[0]), hi=float(t.ci95[1]))
    except Exception as e:                                                # noqa: BLE001
        res["error"] = repr(e)[:300]
    fo.write_text(json.dumps(res))


def run(bootout: Path, datadir: Path, info: Path, cache: Path, out: Path, workers: int = 4, final: bool = True):
    """final=False: only records whose gauge's flow has been fetched (the rest wait for a later pass)."""
    out.mkdir(parents=True, exist_ok=True)
    R = records(bootout)
    I = pd.read_csv(info, dtype=str)
    gmap = {(a, b): gauge_id(g) for a, b, g in zip(I.Site_no, I.paramShortName, I.Gage_number)}
    R["gauge"] = [gmap.get((s_, p_)) for s_, p_ in zip(R.Site_no, R.param_nm)]
    done = {int(f.stem) for f in out.glob("*.json")}
    R = R[~R.rid.isin(done)]
    if not final:
        R = R[[(cache / f"dv_{g}_{FLOW_START}_{FLOW_END}.csv.gz").exists() for g in R.gauge]]
    # largest records first, so that the slowest ones do not finish last
    R = R.assign(order=R.yearStart).sort_values("order")
    jobs = [(r, datadir, cache, out) for r in R.drop(columns=["gauge", "order"]).to_dict("records")]
    print(f"records this pass: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if n % 200 == 0:
                print(n, flush=True)


# ============================================================================ scoring
CATS = ["highly likely", "very likely", "likely", "as likely as not"]
MODELS = {"flow": "flow-adjusted (comparison model)", "sponge": "flow- and storage-adjusted", "raw": "as measured"}


def cat(C):
    C = np.asarray(C, float)
    return np.select([C > 0.95, C > 0.90, C > 0.67], CATS[:3], CATS[3])


def score(bootout: Path, out: Path):
    print(__doc__.split("Usage")[0].strip())
    Rb = records(bootout)
    J = {int(f.stem): json.loads(f.read_text()) for f in out.glob("*.json")}
    assert len(J) == len(Rb), f"run incomplete: {len(J)} of {len(Rb)}"
    rows = []
    for r in Rb.itertuples():
        j = J[r.rid]
        row = dict(rid=r.rid, site=r.Site_no, param=r.param_nm, y0=r.yearStart, y1=r.yearEnd,
                   period={1972: "1972-2012", 1973: "1972-2012", 1982: "1982-2012", 1983: "1982-2012",
                           1992: "1992-2012", 1993: "1992-2012", 2002: "2002-2012", 2003: "2002-2012"}[r.yearStart],
                   U_up=r.likeCUp, U_C=max(r.likeCUp, r.likeCDown), U_p=r.pValC, U_est=r.estC,
                   skip=j.get("skip", "error" if "error" in j else ""), error=j.get("error", ""))
        for k in ("n", "cens_frac", "n_interval", "flow_ratio", "flow_lead_years", "beta", "nugget"):
            row[k] = j.get(k, np.nan)
        for m in MODELS:
            t = j.get(m) or {}
            row[f"{m}_C"] = t.get("C", np.nan)
            row[f"{m}_up"] = t.get("p_increase", np.nan)
            row[f"{m}_p"] = t.get("p", np.nan)
            row[f"{m}_est"] = t.get("est", np.nan)
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(HERE / "national_trends_rows.csv", index=False)
    print(f"\nRecords: {len(D)} accepted published trends at {D.site.nunique()} sites")
    print("Left out: " + (", ".join(f"{k} {v}" for k, v in D[D.skip != ""].skip.value_counts().items()) or "none"))
    E = D[D.error != ""]
    if len(E):
        print("  errors, first: " + E.error.iloc[0][:200])
    A = D[(D.skip == "") & D.flow_C.notna()].copy()
    print(f"Analysed: {len(A)} trends at {A.site.nunique()} sites; samples per trend median {A.n.median():.0f} "
          f"(range {A.n.min():.0f}-{A.n.max():.0f}); with non-detects {100 * (A.cens_frac > 0).mean():.0f}%; "
          f"interval-censored values in {int((A.n_interval > 0).sum())} trends")
    fr = A.flow_ratio
    print(f"Flow alignment (NWIS / release, median on sample days): within 0.95-1.05 in {int(fr.between(0.95, 1.05).sum())}"
          f" trends; outside in {int((~fr.between(0.95, 1.05)).sum())}; lead-in before the first sample median "
          f"{A.flow_lead_years.median():.1f} years")
    A["U_cat"] = cat(A.U_C)
    for m in MODELS:
        A[f"{m}_cat"] = cat(A[f"{m}_C"])

    def shares(d, col):
        return "  ".join(f"{c} {100 * np.mean(d[col] == c):4.1f}%" for c in CATS)

    def block(d, lab):
        print(f"\n=== {lab}: {len(d)} trends")
        print(f"  {'published (WRTDS bootstrap)':38s} " + shares(d, "U_cat"))
        for m, nm in MODELS.items():
            print(f"  {'fgta_wq, ' + nm:38s} " + shares(d, f"{m}_cat"))
        print(f"  significant at alpha = 0.1: published {100 * np.mean(d.U_p < 0.1):.1f}%, "
              + ", ".join(f"fgta_wq {nm.split(' (')[0]} {100 * np.mean(d[m + '_p'] < 0.1):.1f}%" for m, nm in MODELS.items()))

    block(A, "ALL")
    for per in ["1972-2012", "1982-2012", "1992-2012", "2002-2012"]:
        block(A[A.period == per], per)
    print("\nCross-table, published category (rows) against fgta_wq flow-adjusted (columns), counts")
    print(pd.crosstab(pd.Categorical(A.U_cat, CATS), pd.Categorical(A.flow_cat, CATS)).to_string())
    hl = A[A.U_cat == "highly likely"]
    print(f"\nOf the {len(hl)} published 'highly likely' trends, fgta_wq flow-adjusted: " + shares(hl, "flow_cat"))
    for thr, lab in ((0.67, "likely or more"), (0.90, "very likely or more")):
        both = A[(A.U_C > thr) & (A.flow_C > thr)]
        dis = np.sign(both.U_up - 0.5) != np.sign(both.flow_up - 0.5)
        print(f"Direction disagreements where both are {lab}: {int(dis.sum())} of {len(both)} "
              f"({100 * dis.mean():.1f}%)")
    from scipy.stats import spearmanr
    pct = 100 * (10 ** (A.flow_est * (A.y1 - A.y0)) - 1)
    rho = spearmanr(A.U_est, pct).correlation
    same = np.mean(np.sign(A.U_est) == np.sign(pct))
    print(f"Size: rank correlation of the published change with fgta_wq's flow-adjusted change over the same years "
          f"{rho:.2f}; same sign {100 * same:.0f}%")
    print("\nBy constituent: share 'highly likely' (published | fgta_wq flow-adjusted), median beta")
    g = A.groupby("param").agg(n=("U_C", "size"), pub=("U_cat", lambda s: 100 * np.mean(s == "highly likely")),
                               fgta=("flow_cat", lambda s: 100 * np.mean(s == "highly likely")),
                               beta=("beta", "median")).sort_values("beta")
    print(g.round(2).to_string())
    print(f"  rank correlation across constituents of median beta with the drop in 'highly likely' share: "
          f"{spearmanr(g.beta, g.pub - g.fgta).correlation:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "flows":
        flows(Path(sys.argv[2]), Path(sys.argv[3]), *(int(a) for a in sys.argv[4:6]))
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]),
            int(sys.argv[7]) if len(sys.argv) > 7 else 4, final=(len(sys.argv) <= 8 or sys.argv[8] != "partial"))
    elif cmd == "score":
        score(Path(sys.argv[2]), Path(sys.argv[3]))
