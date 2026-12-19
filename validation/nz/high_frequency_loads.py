"""Load bands against true loads from high-frequency sensor records (New Zealand, McDowell et al. 2025).

Data: the 15-minute (some 10-minute) nitrate-N and discharge records of 9 sites, and turbidity and discharge records
of 15 sites with total P computed from turbidity by the paper's site-wide relation TP = exp(0.51328 ln(turbidity) -
4.0867) mg/L (0.0005 where turbidity <= 0), from the data of McDowell et al. (2025), "High flows contributed a large
part of annual contaminant yields in New Zealand's rivers", Communications Earth & Environment,
doi:10.1038/s43247-025-02238-9 (data: the workbooks "Nitrate, flow high freq data.xlsx" and "Turbidity flow and total
P high freq data.xlsx").

Design, fixed before the first run:
  records    every site with at least 3 years of high-frequency data;
  truth      daily load = mean over the day of C x Q (kg/day), on days where both are present for at least 90% of the
             day's readings ("complete days"); annual load = sum over the complete days of a July-June water year
             with at least 300 complete days; record load = sum over all complete days;
  grabs      monthly: one grab per month on day D of the month at 12:00 (nearest reading with both C and Q within
             2 hours), D = 5, 12, 19, 26 (4 replicates); weekly: one grab per week on weekday W at 12:00, W = Tuesday,
             Thursday (2 replicates);
  estimate   decompose_bands with its defaults (B = 200, trend, 2 harmonics), blocks: flow = log Q and (log Q)^2,
             sponge = storage terms with time constants 90 and 1095 days, from the record's daily mean discharge;
             log10 concentration; the estimated daily load is summed over the same complete days as the truth;
  scores     coverage of the 90% band (5-95%) of annual and record loads; error of the median estimate,
             100 x (estimate / truth - 1).
Usage: python high_frequency_loads.py prep XLSX_DIR WORK
       python high_frequency_loads.py run WORK [workers]
       python high_frequency_loads.py score WORK
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1970-01-01")
MIN_YEARS = 3.0
SCHEMES = {"monthly": [5, 12, 19, 26], "weekly": [1, 3]}      # day of month / weekday (Mon = 0)
NO3_FILE = "Nitrate, flow high freq data.xlsx"
TP_FILE = "Turbidity flow and total P high freq data.xlsx"


# ---------------------------------------------------------------- prep: workbooks -> one compact table per record
def prep(xdir, work):
    import openpyxl
    work.mkdir(parents=True, exist_ok=True)
    out = []
    wb = openpyxl.load_workbook(xdir / NO3_FILE, read_only=True)
    for sh in wb.sheetnames:
        if sh in ("Summary", "High Freq Data combined"):
            continue
        rows = []
        for r in wb[sh].iter_rows(min_row=2, values_only=True):
            if r and hasattr(r[0], "year"):
                rows.append((r[0], r[1], r[2]))
        out.append(("NO3", sh, pd.DataFrame(rows, columns=["time", "c", "q"])))
    wb = openpyxl.load_workbook(xdir / TP_FILE, read_only=True)
    for sh in wb.sheetnames:
        if sh == "Sheet1":
            continue
        rows = []
        for r in wb[sh].iter_rows(min_row=4, values_only=True):
            if r and hasattr(r[0], "year"):
                rows.append((r[0], r[1], r[2]))
        d = pd.DataFrame(rows, columns=["time", "turb", "q"])
        turb = pd.to_numeric(d.turb, errors="coerce")
        tp = np.where(turb > 0, np.exp(np.log(turb.where(turb > 0)) * 0.51328 - 4.0867), 0.0005)
        d["c"] = np.where(turb.notna(), tp, np.nan)
        out.append(("TP", sh, d[["time", "c", "q"]]))
    summary = []
    for sp, sh, d in out:
        d["c"] = pd.to_numeric(d.c, errors="coerce")
        d["q"] = pd.to_numeric(d.q, errors="coerce")
        d = d.dropna(subset=["time"]).sort_values("time").drop_duplicates("time")
        name = f"{sp}_{sh.replace(' ', '_')}"
        d.to_csv(work / f"{name}.csv.gz", index=False)
        yrs = (d.time.max() - d.time.min()).days / 365.25
        summary.append(dict(record=name, species=sp, rows=len(d), first=d.time.min(), last=d.time.max(),
                            years=round(yrs, 2), c_present=round(d.c.notna().mean(), 3),
                            q_present=round(d.q.notna().mean(), 3)))
    S = pd.DataFrame(summary)
    S.to_csv(work / "records.csv", index=False)
    print(S.to_string(index=False))


# ---------------------------------------------------------------- run
def daily_truth(d):
    """Daily table: mean Q (m3/s), true load (kg/day) and whether the day is complete."""
    d = d.copy()
    step = d.time.diff().dt.total_seconds().median()
    per_day = 86400.0 / step
    d["day"] = ((d.time.dt.normalize() - EPOCH).dt.days).astype(int)
    d["cq"] = d.c * d.q                                 # mg/L x m3/s = g/s
    both = d.c.notna() & d.q.notna()
    g = d.groupby("day")
    D = pd.DataFrame({"q": g.q.mean(), "n_both": both.groupby(d.day).sum(), "cq": d.cq.where(both).groupby(d.day).mean()})
    D["complete"] = D.n_both >= 0.9 * per_day
    D["load"] = D.cq * 86.4                             # g/s -> kg/day
    return D


def grabs(d, scheme, k):
    """Grab times of one replicate: day k of each month (monthly) or weekday k of each week (weekly), at 12:00."""
    days = pd.date_range(d.time.min().normalize(), d.time.max().normalize(), freq="D")
    sel = days[days.day == k] if scheme == "monthly" else days[days.weekday == k]
    want = sel + pd.Timedelta(hours=12)
    ok = d.dropna(subset=["c", "q"])
    idx = np.searchsorted(ok.time.values, want.values)
    rows = []
    for w, i in zip(want, idx):
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(ok):
                dt = abs((ok.time.iloc[j] - w).total_seconds())
                if dt <= 7200 and (best is None or dt < best[0]):
                    best = (dt, j)
        if best is not None:
            rows.append(ok.iloc[best[1]])
    return pd.DataFrame(rows)


def water_year(day):
    dt = EPOCH + pd.to_timedelta(day, unit="D")
    return np.where(dt.month >= 7, dt.year + 1, dt.year)


def run_one(args):
    work, name, scheme, k = args
    f = work / "runs" / f"{name}_{scheme}_{k}.json"
    if f.exists():
        return name
    import fgta_wq as fw
    d = pd.read_csv(work / f"{name}.csv.gz", parse_dates=["time"])
    D = daily_truth(d)
    full = np.arange(D.index.min(), D.index.max() + 1)
    qd = D.q.reindex(full).interpolate(limit_direction="both").to_numpy()
    g = grabs(d, scheme, k)
    res = dict(record=name, scheme=scheme, rep=k, n=len(g))
    if len(g) < 24:
        res["error"] = "fewer than 24 grabs"
        f.write_text(json.dumps(res))
        return name
    t = ((g.time.dt.normalize() - EPOCH).dt.days).to_numpy().astype(int)
    keep = g.c.to_numpy() > 0
    t, y = t[keep], np.log10(g.c.to_numpy()[keep])
    t, first = np.unique(t, return_index=True)
    y = y[first]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(full, qd, t, taus=(90.0, 1095.0))
    s = (F["day"] >= full[0]) & (F["day"] <= full[-1])
    daily = {"day": F["day"][s], "flow": F["flow_daily"][s], "sponge": F["sponge_daily"][s]}
    qgrid = np.interp(daily["day"], full, qd)
    try:
        r = fw.decompose_bands(t.astype(float), y, {"flow": F["flow"], "sponge": F["sponge"]}, daily, B=200,
                               rng=zlib.crc32(f"{name}_{scheme}_{k}".encode()), q=qgrid, log_base=10.0, load_factor=86.4,
                               keep_draws=True)
    except Exception as e:                                         # noqa: BLE001
        res["error"] = repr(e)[:200]
        f.write_text(json.dumps(res))
        return name
    L = pd.DataFrame(np.asarray(r.draws["load"], dtype=np.float64), index=daily["day"])
    comp = D.index[D.complete].intersection(L.index)
    wy = water_year(np.asarray(comp))
    units = [("record", comp)]
    for yv in np.unique(wy):
        dd = comp[wy == yv]
        if len(dd) >= 300:
            units.append((f"wy{yv}", dd))
    out = []
    for lab, dd in units:
        truth = float(D.load.loc[dd].sum())
        draws = L.loc[dd].sum(axis=0).to_numpy()
        lo, med, hi = np.quantile(draws, [0.05, 0.5, 0.95])
        out.append(dict(unit=lab, days=len(dd), truth=truth, lo=lo, med=med, hi=hi))
    res.update(units=out, beta=float(r.fit.beta), nugget_frac=float(r.fit.nugget_fraction))
    f.write_text(json.dumps(res))
    return name


def run(work, workers):
    (work / "runs").mkdir(exist_ok=True)
    S = pd.read_csv(work / "records.csv")
    recs = S[S.years >= MIN_YEARS].record.tolist()
    jobs = [(work, r, sc, k) for r in recs for sc, ks in SCHEMES.items() for k in ks]
    with ProcessPoolExecutor(workers) as ex:
        for nm in ex.map(run_one, jobs):
            print("done", nm, flush=True)


# ---------------------------------------------------------------- score
def score(work):
    print(__doc__.split("Usage:")[0].rstrip())
    S = pd.read_csv(work / "records.csv")
    print(f"\nRecords: {len(S)}; with at least {MIN_YEARS:g} years: {(S.years >= MIN_YEARS).sum()}")
    rows, errs = [], []
    for f in sorted((work / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        if "error" in r:
            errs.append((r["record"], r["scheme"], r["rep"], r["error"]))
            continue
        for u in r["units"]:
            rows.append(dict(record=r["record"], species=r["record"].split("_")[0], scheme=r["scheme"], rep=r["rep"],
                             n=r["n"], beta=r["beta"], **u))
    D = pd.DataFrame(rows)
    D.to_csv(Path(__file__).with_name("high_frequency_loads_rows.csv"), index=False)
    D["cover"] = (D.lo <= D.truth) & (D.truth <= D.hi)
    D["err"] = 100 * (D.med / D.truth - 1)
    D["kind"] = np.where(D.unit == "record", "whole record", "water year")
    print(f"Runs failed: {len(errs)}" + "".join(f"\n  {e}" for e in errs))
    print("\nCoverage of the 90% band and error of the median estimate (% of the true load)")
    print(f"{'constituent':11s} {'scheme':8s} {'unit':13s} {'records':>7s} {'cases':>6s} {'coverage':>9s} "
          f"{'by record':>14s} {'median error':>13s} {'median |error|':>15s} {'mean |error|':>13s} {'band width':>11s}")
    for (sp, sc, kd), g in D.groupby(["species", "scheme", "kind"]):
        byrec = g.groupby("record").cover.mean()
        width = 100 * (g.hi - g.lo) / g.truth
        print(f"{sp:11s} {sc:8s} {kd:13s} {g.record.nunique():7d} {len(g):6d} {100 * g.cover.mean():8.0f}% "
              f"{100 * byrec.min():5.0f}-{100 * byrec.max():3.0f}% {g.err.median():+12.0f}% "
              f"{g.err.abs().median():14.0f}% {g.err.abs().mean():12.0f}% {width.median():10.0f}%")
    print("\nMissed cases, water years: share with the truth above the band (load underestimated) / below it")
    for (sp, sc), g in D[D.kind == "water year"].groupby(["species", "scheme"]):
        print(f"  {sp} {sc}: above {100 * (g.truth > g.hi).mean():.0f}%, below {100 * (g.truth < g.lo).mean():.0f}%")
    print("\nWithin-day part of the load, which no daily model can see: true load / (daily mean C x daily mean Q),"
          " complete days of each water year")
    sub = []
    for rec in sorted(D.record.unique()):
        d = pd.read_csv(work / f"{rec}.csv.gz", parse_dates=["time"])
        T = daily_truth(d)
        both = d.c.notna() & d.q.notna()
        day = ((d.time.dt.normalize() - EPOCH).dt.days).astype(int)
        T["daily_res"] = d.c.where(both).groupby(day).mean() * d.q.where(both).groupby(day).mean() * 86.4
        c = T[T.complete]
        wy = water_year(np.asarray(c.index))
        for yv in np.unique(wy):
            cc = c[wy == yv]
            if len(cc) >= 300:
                sub.append(dict(record=rec, ratio=cc.load.sum() / cc.daily_res.sum()))
    Sb = pd.DataFrame(sub)
    for sp, g in Sb.groupby(Sb.record.str.split("_").str[0]):
        print(f"  {sp}: median {g.ratio.median():.3f}, 10-90% {g.ratio.quantile(.1):.3f}-{g.ratio.quantile(.9):.3f}")
    big = Sb.groupby("record").ratio.median()
    big = big[big > 1.05]
    print("  records above 1.05: " + ", ".join(f"{k} {v:.2f}" for k, v in big.items()))
    rest = D[~D.record.isin(big.index) & (D.kind == "water year")]
    for (sp, sc), g in rest.groupby(["species", "scheme"]):
        print(f"  without them, {sp} {sc}, water years: coverage {100 * g.cover.mean():.0f}%, "
              f"median |error| {g.err.abs().median():.0f}%")
    print("\nPer record, monthly grabs, water years: coverage and median error")
    m = D[(D.scheme == "monthly") & (D.kind == "water year")]
    for rec, g in m.groupby("record"):
        print(f"  {rec:40s} years {g.unit.nunique():2d}  coverage {100 * g.cover.mean():4.0f}%  "
              f"median error {g.err.median():+5.0f}%  beta {g.beta.median():.2f}")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "prep":
        prep(Path(sys.argv[2]), Path(sys.argv[3]))
    elif stage == "run":
        run(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(Path(sys.argv[2]))
