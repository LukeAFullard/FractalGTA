"""Long dense records, stage 2: real USGS sensor records (validation/simulation/LONG_RECORD_PROTOCOL.md).

select WORK VERSION YEARS   NWIS site catalogue (50 states, DC, PR) -> stream sites with daily-mean series of 99133 and
                            00060 spanning the YEARS water years ending 30 September 2025; sorted by site number, put
                            in random order by default_rng(20261222); download each; keep it if at least 80% of the
                            window's months are usable under VERSION's rule (L1: a sampled day; L2: >= 15 days), a day
                            counting only with approved nitrate and discharge values > 0, and no run of more than 12
                            unusable months. Stop at 30, at most 6 per state. Only presence is looked at.
run WORK [workers]          per kept site: 12 placebos x 2 designs at monthly resolution (B = 199); the record's own
                            trend; the 180-day block estimate of the short-term slope and break.
score WORK                  criterion P1 per design; descriptive table.
Data are kept in WORK (outside the repository). Run with python -I.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import urllib.parse
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from sensor_twoslope import DV_URL, SITE_URL, STATES, best_series, get, placebo, rdb  # noqa: E402

END = "2025-09-30"
N_KEEP, PER_STATE, MIN_MONTHS, MAX_RUN, SEED = 30, 6, 0.80, 12, 20261222
B = 199
PLACEBO_BETAS, K = (0.5, 1.0, 1.5), 4


def window(years):
    start = pd.Timestamp(f"{2025 - years}-10-01")
    return start, pd.Timestamp(END)


def candidates(work, start):
    f = work / "candidates.csv"
    if f.exists():
        return pd.read_csv(f, dtype=str)
    s0, s1 = start.strftime("%Y-%m-%d"), END
    rows = []
    for st in STATES:
        q = dict(format="rdb", stateCd=st, parameterCd="99133", hasDataTypeCd="dv", outputDataTypeCd="dv",
                 seriesCatalogOutput="true", siteStatus="all")
        c = rdb(get(SITE_URL + "?" + urllib.parse.urlencode(q)))
        if c.empty:
            continue
        c = c[(c.data_type_cd == "dv") & (c.stat_cd == "00003") & c.site_tp_cd.str.startswith("ST")
              & c.parm_cd.isin(["99133", "00060"]) & (c.begin_date <= s0) & (c.end_date >= s1)]
        for site, g in c.groupby("site_no"):
            if {"99133", "00060"} <= set(g.parm_cd):
                rows.append(dict(site=site, state=st, name=g.station_nm.iloc[0]))
        print(st, len(rows), flush=True)
    C = pd.DataFrame(rows).drop_duplicates("site").sort_values("site").reset_index(drop=True)
    C.to_csv(f, index=False)
    return C


def month_index(dates):
    d = pd.DatetimeIndex(dates)
    return d.year * 12 + d.month - 1


def usable_months(days_ok, start, version):
    """Per calendar month of the window: usable under the version's rule. days_ok: DatetimeIndex of complete days."""
    months = pd.period_range(start, END, freq="M")
    dom = pd.Series(days_ok.day, index=month_index(days_ok))
    use = []
    for p in months:
        m = p.year * 12 + p.month - 1
        dd = dom[dom.index == m].to_numpy()
        use.append(dd.size >= 15 if version == "L2" else bool(np.any(np.abs(dd - 15) <= 7)))
    return np.array(use)


def longest_run(bad):
    best = cur = 0
    for b in bad:
        cur = cur + 1 if b else 0
        best = max(best, cur)
    return best


def select(work, version, years):
    work.mkdir(parents=True, exist_ok=True)
    start, end = window(years)
    (work / "config.json").write_text(json.dumps(dict(version=version, years=years, start=str(start.date()))))
    C = candidates(work, start)
    order = np.random.default_rng(SEED).permutation(len(C))
    kept, per_state, log = [], {}, []
    for i in order:
        site, st = C.site[i], C.state[i]
        if len(kept) >= N_KEEP:
            break
        if per_state.get(st, 0) >= PER_STATE:
            log.append(dict(site=site, state=st, share=np.nan, run=np.nan, kept=False, note="state full"))
            continue
        q = dict(format="rdb", sites=site, parameterCd="99133,00060", statCd="00003",
                 startDT=str(start.date()), endDT=END)
        raw = rdb(get(DV_URL + "?" + urllib.parse.urlencode(q)))
        if raw.empty:
            log.append(dict(site=site, state=st, share=0.0, run=np.nan, kept=False, note="no data"))
            continue
        c, qq = best_series(raw, "99133"), best_series(raw, "00060")
        both = c.index.intersection(qq.index)
        use = usable_months(both, start, version)
        share, run = float(use.mean()), longest_run(~use)
        ok = share >= MIN_MONTHS and run <= MAX_RUN
        log.append(dict(site=site, state=st, share=round(share, 3), run=run, kept=ok, note=""))
        print(site, st, f"{share:.2f}", run, "kept" if ok else "", flush=True)
        if ok:
            kept.append(site)
            per_state[st] = per_state.get(st, 0) + 1
            pd.DataFrame({"c": c, "q": qq}).rename_axis("date").to_csv(work / f"{site}.csv.gz")
    pd.DataFrame(log).to_csv(work / "selection_log.csv", index=False)
    C[C.site.isin(kept)].to_csv(work / "kept.csv", index=False)
    print(f"kept {len(kept)} of {len(log)} looked at ({len(C)} candidates)")


def monthly(version, t, start):
    """Indices into the complete days t (day numbers from the window start): one array per kept month."""
    dates = start + pd.to_timedelta(t, unit="D")
    mon = month_index(dates)
    dom = dates.day.to_numpy()
    out = []
    for m in np.unique(mon):
        idx = np.flatnonzero(mon == m)
        if version == "L2":
            if idx.size >= 15:
                out.append(idx)
        else:
            dist = np.abs(dom[idx] - 15)
            ok = dist <= 7
            if ok.any():
                cand, dd = idx[ok], dist[ok]
                out.append(np.array([cand[dd == dd.min()].min()]))
    return out


def run_one(args):
    work, site = args
    f = work / "out" / f"{site}.json"
    if f.exists():
        return site
    import fgta_wq as fw
    from long_record import block_fit
    cfg = json.loads((work / "config.json").read_text())
    version, start = cfg["version"], pd.Timestamp(cfg["start"])
    d = pd.read_csv(work / f"{site}.csv.gz", parse_dates=["date"])
    day = (d.date - start).dt.days.to_numpy()
    qok = d.q.notna().to_numpy() & (d.q > 0).to_numpy()
    comp = qok & d.c.notna().to_numpy() & (d.c > 0).to_numpy()
    t = day[comp].astype(np.int64)
    y = np.log10(d.c.to_numpy()[comp])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(day[qok], d.q.to_numpy()[qok], t, taus=(90.0, 1095.0), cq_drift=True)["flow"]
    H = fw.harmonics(t.astype(float), 2)
    Xd = {"raw": np.column_stack([np.ones(t.size), H]), "flow": np.column_stack([np.ones(t.size), H, F])}
    trd = fw.trend_column(t.astype(float))
    groups = monthly(version, t, start)
    sup = [t[g] for g in groups]
    tm = np.array([s.mean() for s in sup])

    def red(v):                                  # daily values -> the version's monthly values
        v = np.asarray(v, float)
        return np.array([v[g].mean(axis=0) for g in groups])

    seed = zlib.crc32(f"longrec|{site}".encode())
    rng = np.random.default_rng(seed)
    pls = [(b, k, placebo(b, t.astype(float), rng)) for b in PLACEBO_BETAS for k in range(K)]
    ym = red(y)
    res = dict(site=site, version=version, n_daily=int(t.size), n_months=len(groups), placebo=[], trend={})
    for des, X in Xd.items():
        Xm = red(X)
        used = np.sort(np.concatenate(groups))                # the days of the kept months (support_X0 rows)
        kw = dict(support=sup, support_X0=X[used]) if version == "L2" else {}
        eng = fw.FractalEngine(tm, ym, Xm, red(trd)[:, None], **kw)
        for b, k, x in pls:
            xm = red(x)
            r = fw.signal_test(tm, ym, Xm, xm, B=B, rng=[seed, int(10 * b), k], engine=eng.with_signal(xm))
            res["placebo"].append(dict(design=des, placebo_beta=b, draw=k, p=float(r.p_boot)))
        r = fw.signal_test(tm, ym, Xm, red(trd), B=B, rng=[seed, 99], engine=eng)
        res["trend"][des] = dict(beta=float(r.fit_h1.beta), est=float(r.estimate), width=float(r.ci95[1] - r.ci95[0]),
                                 p=float(r.p_boot))
        del eng
    res["block"] = block_fit(t.astype(float), y, 180)
    f.write_text(json.dumps(res))
    return site


def run(work, workers):
    (work / "out").mkdir(exist_ok=True)
    K_ = pd.read_csv(work / "kept.csv", dtype=str)
    with ProcessPoolExecutor(workers) as ex:
        for s in ex.map(run_one, [(work, s) for s in K_.site]):
            print("done", s, flush=True)


def score(work):
    print(__doc__.split("Data are kept")[0].rstrip())
    cfg = json.loads((work / "config.json").read_text())
    print(f"\nVersion {cfg['version']}, {cfg['years']} water years from {cfg['start']} to {END}")
    log = pd.read_csv(work / "selection_log.csv", dtype={"site": str})
    K_ = pd.read_csv(work / "kept.csv", dtype=str).set_index("site")
    print(f"Selection: {len(log)} candidates looked at, {int(log.kept.sum())} kept")
    R = [json.loads(p.read_text()) for p in sorted((work / "out").glob("*.json"))]
    print(f"Records: {len(R)}; states: " + ", ".join(f"{s} {n}" for s, n in K_.state.value_counts().items()))
    if len(R) < 8:
        print("Fewer than 8 sites: P1 cannot be judged; the design is reported as passing in simulation only, "
              "experimental, not recommended.")
    P = pd.DataFrame([dict(site=r["site"], **p) for r in R for p in r["placebo"]])
    print("\nPlacebo test: false-positive rate at 5% (95% interval, 2,000 record resamples)")
    for des in ("raw", "flow"):
        rng = np.random.default_rng(0)
        Q = P[P.design == des].assign(rej=lambda x: x.p < 0.05)
        g = Q.groupby("site").rej.agg(["sum", "count"])
        sm, ct = g["sum"].to_numpy(), g["count"].to_numpy()
        bs = [sm[i].sum() / ct[i].sum() for i in (rng.integers(0, sm.size, sm.size) for _ in range(2000))]
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rate = sm.sum() / ct.sum()
        ok = rate <= 0.075 and lo <= 0.05
        byb = " ".join(f"b {b}: {Q[Q.placebo_beta == b].rej.mean():.1%}" for b in PLACEBO_BETAS)
        verdict = "not judged" if len(R) < 8 else ("PASS" if ok else "FAIL")
        print(f"  {des:5s} {rate:5.1%} ({lo:.1%}-{hi:.1%}), {ct.sum()} tests; {byb}; P1 {verdict}")
    T = pd.DataFrame([dict(site=r["site"], state=K_.state.get(r["site"], ""), days=r["n_daily"],
                           months=r["n_months"], beta_flow=r["trend"]["flow"]["beta"],
                           width_raw=r["trend"]["raw"]["width"], width_flow=r["trend"]["flow"]["width"],
                           p_flow=r["trend"]["flow"]["p"], blk_b_hi=r["block"]["b_hi"],
                           blk_b_beyond=r["block"]["b_be"], blk_break=r["block"]["brk"], blocks=r["block"]["nblk"])
                      for r in R])
    print("\nPer record (no criterion): trend interval width (log10 units per year), flow-design beta and p; 180-day"
          " block estimate of the short-period slope, the slope beyond the break, and the break (days)")
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    cmd, work = sys.argv[1], Path(sys.argv[2])
    if cmd == "select":
        select(work, sys.argv[3], int(sys.argv[4]))
    elif cmd == "run":
        run(work, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(work)
