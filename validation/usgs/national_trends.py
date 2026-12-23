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


def run(bootout: Path, datadir: Path, info: Path, cache: Path, out: Path, workers: int = 4, only=None):
    out.mkdir(parents=True, exist_ok=True)
    R = records(bootout)
    if only is not None:
        R = R[R.rid.isin(only)]
    jobs = [(r, datadir, cache, out) for r in R.to_dict("records")]
    print(f"records: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if n % 200 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "flows":
        flows(Path(sys.argv[2]), Path(sys.argv[3]), *(int(a) for a in sys.argv[4:6]))
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]),
            int(sys.argv[7]) if len(sys.argv) > 7 else 4)
