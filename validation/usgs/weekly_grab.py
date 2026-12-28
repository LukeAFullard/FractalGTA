"""Weekly and fortnightly grab records: long-period beta and trend tests on monthly means (WEEKLY_GRAB_PROTOCOL.md).

select SET WORK         SET N (nitrate, 99133) or S (specific conductance, 00095). NWIS catalogue (50 states, DC,
                        PR; cached in WORK/catalogue_SET.csv) -> stream sites with daily means of the parameter and
                        of discharge covering >= 5 complete water years, minus every site used in this repository's
                        sensor work; window = the latest complete water years covered by both (at most 8); download
                        the window; keep a site if >= 80% of its Tuesdays are usable and no run of > 12 months lacks
                        a usable Tuesday. N: every candidate in site order. S: random order default_rng(20261229),
                        30 sites, at most 6 per state. Only presence is looked at.
run WORK [workers]      per kept site of both sets: placebos (24 x D/M x weekly/fortnightly x 2 designs), the
                        record's own trend (D, M, G), beta (D, M, G, Haar) and the daily reference beta.
sim WORK [workers]      simulation: 9 noises x 5 and 8 years x weekly/fortnightly x 400 trend-free records, D and M.
score WORK              criteria P1, S1, B1, W1 and the descriptive tables.
select_ns WORK          WEEKLY_NITRATE_PROTOCOL.md: set NS (nitrate, months with >= 3 usable Tuesdays).
sim2 WORK [workers]     its simulation S2: weekly sampling with December-March removed, D and M.
score_ns WORK           its criteria and what follows. (run WORK covers set NS too, weekly only.)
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

HERE = Path(__file__).resolve().parent
VAL = HERE.parent
sys.path[:0] = [str(HERE), str(VAL / "simulation"), str(VAL / "competitors"), str(VAL.parent / "src")]
from sensor_twoslope import DV_URL, SITE_URL, STATES, best_series, get, rdb  # noqa: E402

SETS = {"N": "99133", "S": "00095"}
SEED_S, N_S, PER_STATE = 20261229, 30, 6
MIN_TUE, MAX_RUN, MIN_WY, MAX_WY = 0.80, 12, 5, 8
WY_CAP = 2025                 # windows end by 30 September 2025 (amendment of 28 December 2026)
B = 199
PLACEBO_BETAS, K = (0.5, 1.0, 1.5), 8
MIN_DAYS = {"weekly": 3, "fortnightly": 2}
SIM_NOISES = ("pl10", "pl15", "ts_typical", "ts_flat", "ts_offgrid", "ts_steep", "steep0", "smooth", "ts_long")
SIM_LENGTHS, SIM_N = (5, 8), 400
NS_MONTH_SHARE, NS_MONTHS_WY = 0.50, 4    # WEEKLY_NITRATE_PROTOCOL.md: usable month = >= 3 usable Tuesdays


# ============================================================================ selection
def excluded() -> set:
    s = set(pd.read_csv(VAL / "competitors" / "arena_c_sites.csv", dtype=str).site)
    for f in ("sensor_longrecord_sites.csv", "sensor_twoslope_sites.csv"):
        d = pd.read_csv(HERE / f, dtype=str)
        s |= set(d[d.kept == "True"].site)
    s |= set(pd.read_csv(HERE / "load_bands_rows.csv", dtype=str).site)
    return s


def catalogue(work: Path, st: str) -> pd.DataFrame:
    f = work / f"catalogue_{st}.csv"
    if f.exists():
        return pd.read_csv(f, dtype=str)
    rows = []
    for s in STATES:
        q = dict(format="rdb", stateCd=s, parameterCd=SETS[st], hasDataTypeCd="dv", outputDataTypeCd="dv",
                 seriesCatalogOutput="true", siteStatus="all")
        c = rdb(get(SITE_URL + "?" + urllib.parse.urlencode(q)))
        if c.empty:
            continue
        c = c[(c.data_type_cd == "dv") & (c.stat_cd == "00003") & c.site_tp_cd.str.startswith("ST")
              & c.parm_cd.isin([SETS[st], "00060"])].copy()
        c["state"] = s
        rows.append(c[["site_no", "state", "parm_cd", "begin_date", "end_date"]])
        print(s, len(c), flush=True)
    C = pd.concat(rows)
    C.to_csv(f, index=False)
    return C


def windows(C: pd.DataFrame, pc: str) -> pd.DataFrame:
    """Per site, the latest complete water years covered by both series (at most MAX_WY, at least MIN_WY)."""
    out = []
    for site, g in C.groupby("site_no"):
        if not {pc, "00060"} <= set(g.parm_cd):
            continue
        b = max(pd.Timestamp(g[g.parm_cd == p].begin_date.min()) for p in (pc, "00060"))
        e = min(pd.Timestamp(g[g.parm_cd == p].end_date.max()) for p in (pc, "00060"))
        wy0 = b.year + 1 if b > pd.Timestamp(f"{b.year}-10-01") else b.year       # first WY starting on/after b
        wy1 = e.year if e >= pd.Timestamp(f"{e.year}-09-30") else e.year - 1       # last WY ending on/before e
        wy1 = min(wy1, WY_CAP)            # amendment: WY2026 values are mostly provisional, not yet approved
        n = min(MAX_WY, wy1 - wy0)
        if n >= MIN_WY:
            out.append(dict(site=site, state=g.state.iloc[0], wy_end=wy1, n_wy=n,
                            start=f"{wy1 - n}-10-01", end=f"{wy1}-09-30"))
    return pd.DataFrame(out).sort_values("site").reset_index(drop=True)


def presence(d: pd.DataFrame, start: str, end: str):
    days = pd.date_range(start, end, freq="D")
    ok = pd.Series(False, index=days)
    ok[d.index.intersection(days)] = True
    tue = ok[days.weekday == 1]
    share = float(tue.mean())
    mon = tue.groupby([tue.index.year, tue.index.month]).any().to_numpy()
    run, best = 0, 0
    for m in mon:
        run = 0 if m else run + 1
        best = max(best, run)
    return share, best


def select(st: str, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    pc = SETS[st]
    W = windows(catalogue(work, st), pc)
    ex = excluded()
    W = W[~W.site.isin(ex)].reset_index(drop=True)
    print(f"set {st}: {len(W)} candidates after exclusions", flush=True)
    order = range(len(W)) if st == "N" else np.random.default_rng(SEED_S).permutation(len(W))
    kept, per_state, log = [], {}, []
    for i in order:
        r = W.iloc[i]
        if st == "S" and len(kept) >= N_S:
            break
        if st == "S" and per_state.get(r.state, 0) >= PER_STATE:
            log.append(dict(r, share=np.nan, run=np.nan, kept=False, note="state full"))
            continue
        q = dict(format="rdb", sites=r.site, parameterCd=f"{pc},00060", statCd="00003", startDT=r.start, endDT=r.end)
        raw = rdb(get(DV_URL + "?" + urllib.parse.urlencode(q)))
        if raw.empty:
            log.append(dict(r, share=0.0, run=np.nan, kept=False, note="no data"))
            continue
        c, qq = best_series(raw, pc), best_series(raw, "00060")
        d = pd.DataFrame({"c": c, "q": qq}).dropna()
        share, run = presence(d, r.start, r.end)
        ok = share >= MIN_TUE and run <= MAX_RUN
        log.append(dict(r, share=round(share, 3), run=run, kept=ok, note=""))
        print(st, r.site, r.state, r.n_wy, f"{share:.2f}", run, "kept" if ok else "", flush=True)
        if ok:
            kept.append(r.site)
            per_state[r.state] = per_state.get(r.state, 0) + 1
            d.rename_axis("date").to_csv(work / f"{st}_{r.site}.csv.gz")
    L = pd.DataFrame(log)
    L.to_csv(work / f"selection_{st}.csv", index=False)
    print(f"set {st}: kept {len(kept)}", flush=True)


def select_ns(work: Path):
    """Set NS (WEEKLY_NITRATE_PROTOCOL.md): the set N candidates, kept if >= 50% of months have >= 3 usable Tuesdays
    and every water year has >= 4 such months. Every candidate, in site order; only presence is looked at."""
    W = windows(catalogue(work, "N"), "99133")
    W = W[~W.site.isin(excluded())].reset_index(drop=True)
    print(f"set NS: {len(W)} candidates after exclusions", flush=True)
    log = []
    for r in W.itertuples(index=False):
        q = dict(format="rdb", sites=r.site, parameterCd="99133,00060", statCd="00003", startDT=r.start, endDT=r.end)
        raw = rdb(get(DV_URL + "?" + urllib.parse.urlencode(q)))
        rr = r._asdict()
        if raw.empty:
            log.append(dict(rr, month_share=0.0, min_months_wy=0, kept=False, note="no data"))
            continue
        d = pd.DataFrame({"c": best_series(raw, "99133"), "q": best_series(raw, "00060")}).dropna()
        days = pd.date_range(r.start, r.end, freq="D")
        ok = pd.Series(False, index=days)
        ok[d.index.intersection(days)] = True
        tue = ok[days.weekday == 1]
        mon = tue.groupby([tue.index.year, tue.index.month]).sum() >= 3
        share = float(mon.mean())
        wy = [(y + 1 if m >= 10 else y) for y, m in mon.index]
        per_wy = mon.groupby(wy).sum()
        keep = share >= NS_MONTH_SHARE and int(per_wy.min()) >= NS_MONTHS_WY
        log.append(dict(rr, month_share=round(share, 3), min_months_wy=int(per_wy.min()), kept=keep, note=""))
        print("NS", r.site, r.state, r.n_wy, f"{share:.2f}", int(per_wy.min()), "kept" if keep else "", flush=True)
        if keep:
            d.rename_axis("date").to_csv(work / f"NS_{r.site}.csv.gz")
    pd.DataFrame(log).to_csv(work / "selection_NS.csv", index=False)
    print(f"set NS: kept {sum(x['kept'] for x in log)}", flush=True)


# ============================================================================ per record
def harm(t):
    w = 2 * np.pi * t / 365.25
    return np.column_stack([np.ones_like(t), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])


def designs(t, lq, tmid):
    X = harm(t)
    yr = (t - tmid) / 365.25
    return {"measured": X, "flow": np.column_stack([X, lq, lq ** 2, lq * yr])}


def sample_days(days: pd.DatetimeIndex, usable: np.ndarray):
    """Indices (into the window's days) of each scheme's samples."""
    u = usable
    tue = np.flatnonzero((days.weekday == 1))
    S = {"weekly": tue[u[tue]], "weekly_thu": (lambda x: x[u[x]])(np.flatnonzero(days.weekday == 3))}
    for ph in (0, 1):
        f = tue[ph::2]
        S[f"fortnightly_{ph}"] = f[u[f]]
    g = []
    for (yy, mm), idx in pd.Series(np.arange(len(days)), index=days).groupby([days.year, days.month]):
        dd = days[idx.to_numpy()].day.to_numpy()
        cand = [(abs(int(x) - 15), int(x), i) for x, i in zip(dd, idx.to_numpy()) if u[i] and abs(int(x) - 15) <= 7]
        if cand:
            g.append(min(cand)[2])
    S["monthly"] = np.array(g, int)
    return S


def width(r):
    return float(r.ci95[1] - r.ci95[0])


def run_one(args):
    work, st, site = args
    fo = work / "out" / f"{st}_{site}.json"
    if fo.exists():
        return
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    from beta_estimators import e5, whittle_beta
    sel = pd.read_csv(work / f"selection_{st}.csv", dtype=str).set_index("site").loc[site]
    d = pd.read_csv(work / f"{st}_{site}.csv.gz", parse_dates=["date"]).set_index("date")
    days = pd.date_range(sel.start, sel.end, freq="D")
    d = d.reindex(days)
    usable = (d.c > 0).to_numpy() & (d.q > 0).to_numpy()
    tall = np.arange(len(days), dtype=float)
    tmid = tall.mean()
    y_all = np.log10(d.c.where(usable, 1.0).to_numpy())
    lq_all = np.log(d.q.where(usable, 1.0).to_numpy())
    res = dict(set=st, site=site, n_wy=int(sel.n_wy), n_usable=int(usable.sum()))
    # reference beta: OLS residuals of the daily values on the flow-adjusted design; gaps <= 30 days interpolated
    Xd = designs(tall, lq_all, tmid)["flow"]
    coef = np.linalg.lstsq(Xd[usable], y_all[usable], rcond=None)[0]
    r = pd.Series(np.where(usable, y_all - Xd @ coef, np.nan), index=days)
    gap = r.isna()
    run = (gap != gap.shift()).cumsum()
    size = gap.groupby(run).transform("sum")
    ri = r.interpolate(limit_area="inside").where(~gap | (size <= 30))
    piece = ri.notna()
    pid = (piece != piece.shift()).cumsum()[piece]
    seg = ri[pid[pid == pid.value_counts().idxmax()].index]
    res["ref_days"] = int(seg.size)
    res["beta_ref"] = whittle_beta(seg.to_numpy()) if seg.size >= 1096 else None
    S = sample_days(days, usable)
    if st == "NS":                       # weekly only (WEEKLY_NITRATE_PROTOCOL.md)
        S = {k: S[k] for k in ("weekly", "weekly_thu", "monthly")}
    res["n_samples"] = {k: int(v.size) for k, v in S.items()}
    origin = str(days[0].date())

    def test(version, idx, design, x1_all, seed, scheme):
        t = tall[idx]
        X0 = designs(t, lq_all[idx], tmid)[design]
        rng = np.random.default_rng(seed)
        if version == "M":
            return fw.monthly_signal_test(t.astype(np.int64), y_all[idx], X0, x1_all[idx], origin=origin,
                                          min_days=MIN_DAYS[scheme], B=B, rng=rng)
        return fw.signal_test(t, y_all[idx], X0, x1_all[idx], B=B, rng=rng)

    yr_all = (tall - tmid) / 365.25
    # the record's own trend, and beta
    own, beta = [], []
    for sk, idx in S.items():
        scheme = sk.split("_")[0]
        vers = ["G"] if sk == "monthly" else ["D", "M"]
        for v in vers:
            for des in ("measured", "flow"):
                try:
                    o = test("D" if v == "G" else v, idx, des, yr_all, zlib.crc32(f"own|{site}|{sk}|{v}|{des}".encode()),
                             scheme)
                    row = dict(sample=sk, version=v, design=des, est=o.estimate, width=width(o), p=o.p_boot,
                               beta=float(o.fit_h1.beta))
                    if v == "M":
                        mon = pd.Series(days[idx]).dt.to_period("M")
                        row["months_kept"] = float((mon.value_counts() >= MIN_DAYS[scheme]).mean())
                except Exception as ex:         # noqa: BLE001
                    row = dict(sample=sk, version=v, design=des, error=repr(ex)[:200])
                own.append(row)
        # Haar on OLS residuals at the samples (flow-adjusted design)
        X = designs(tall[idx], lq_all[idx], tmid)["flow"]
        cf = np.linalg.lstsq(X, y_all[idx], rcond=None)[0]
        try:
            beta.append(dict(sample=sk, haar=e5(tall[idx], y_all[idx] - X @ cf)))
        except Exception as ex:                 # noqa: BLE001
            beta.append(dict(sample=sk, haar=None, error=repr(ex)[:200]))
    res["own"], res["haar"] = own, beta
    # placebos
    pl = []
    for b in PLACEBO_BETAS:
        for k in range(K):
            sd = zlib.crc32(f"weeklygrab|{site}|{b}|{k}".encode())
            x = fw.simulate_daily(b, len(days), np.random.default_rng(sd))
            x = (x - x.mean()) / x.std()
            for sk in (("weekly",) if st == "NS" else ("weekly", "fortnightly_0")):
                scheme = sk.split("_")[0]
                for v in ("D", "M"):
                    for des in ("measured", "flow"):
                        try:
                            o = test(v, S[sk], des, x, sd + 7919 * (v == "M") + 104729 * (des == "flow")
                                     + 1299709 * (scheme == "fortnightly"), scheme)
                            pl.append(dict(b=b, k=k, scheme=scheme, version=v, design=des, p=o.p_boot))
                        except Exception as ex:  # noqa: BLE001
                            pl.append(dict(b=b, k=k, scheme=scheme, version=v, design=des, p=None,
                                           error=repr(ex)[:200]))
    res["placebo"] = pl
    fo.parent.mkdir(exist_ok=True)
    fo.write_text(json.dumps(res))


def run(work: Path, workers: int):
    jobs = []
    for st in ("N", "S", "NS"):
        f = work / f"selection_{st}.csv"
        if f.exists():
            L = pd.read_csv(f, dtype=str)
            jobs += [(work, st, s) for s in L[L.kept == "True"].site]
    jobs = [j for j in jobs if not (work / "out" / f"{j[1]}_{j[2]}.json").exists()]
    print(f"records to do: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=2) as ex:
        for _ in ex.map(run_one, jobs, chunksize=1):
            pass
    print("done", flush=True)


# ============================================================================ simulation
def sim_chunk(args):
    work, noise, years, scheme, c0, c1 = args
    fo = work / "sim" / f"{noise}_{years}_{scheme}_{c0}.csv"
    if fo.exists():
        return
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    import long_record as lr
    kind, par, white = lr.NOISES[noise]
    step = 7 if scheme == "weekly" else 14
    rows = []
    for i in range(c0, c1):
        sd = zlib.crc32(f"weeklygrabsim|{noise}|{years}|{i}".encode())
        t, y, _ = lr.gen(kind, par, white, sd, years, 0.0)
        idx = (t - sd % step) % step == 0
        t, y = t[idx].astype(float), y[idx]
        X0 = harm(t)
        x1 = (t - t.mean()) / 365.25
        row = dict(noise=noise, years=years, scheme=scheme, i=i, n=int(t.size), truth=par[0])
        for v in ("D", "M"):
            rng = np.random.default_rng(sd + (v == "M"))
            try:
                if v == "M":
                    o = fw.monthly_signal_test(t.astype(np.int64), y, X0, x1, origin=str(lr.ORIGIN.date()),
                                               min_days=MIN_DAYS[scheme], B=B, rng=rng)
                else:
                    o = fw.signal_test(t, y, X0, x1, B=B, rng=rng)
                row[f"p_{v}"], row[f"beta_{v}"] = o.p_boot, float(o.fit_h1.beta)
            except Exception as ex:             # noqa: BLE001
                row[f"p_{v}"], row[f"err_{v}"] = None, repr(ex)[:150]
        rows.append(row)
    fo.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(fo, index=False)


def sim2_chunk(args):
    """S2 of WEEKLY_NITRATE_PROTOCOL.md: weekly sampling with December-March removed every year."""
    work, noise, years, c0, c1 = args
    fo = work / "sim2" / f"{noise}_{years}_{c0}.csv"
    if fo.exists():
        return
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    import long_record as lr
    kind, par, white = lr.NOISES[noise]
    rows = []
    for i in range(c0, c1):
        sd = zlib.crc32(f"weeklynitratesim|{noise}|{years}|{i}".encode())
        t, y, _ = lr.gen(kind, par, white, sd, years, 0.0)
        mon = (lr.ORIGIN + pd.to_timedelta(t, unit="D")).month
        idx = ((t - sd % 7) % 7 == 0) & ~np.isin(mon, (12, 1, 2, 3))
        t, y = t[idx].astype(float), y[idx]
        X0 = harm(t)
        x1 = (t - t.mean()) / 365.25
        row = dict(noise=noise, years=years, i=i, n=int(t.size), truth=par[0])
        for v in ("D", "M"):
            rng = np.random.default_rng(sd + (v == "M"))
            try:
                if v == "M":
                    o = fw.monthly_signal_test(t.astype(np.int64), y, X0, x1, origin=str(lr.ORIGIN.date()),
                                               min_days=3, B=B, rng=rng)
                else:
                    o = fw.signal_test(t, y, X0, x1, B=B, rng=rng)
                row[f"p_{v}"], row[f"beta_{v}"] = o.p_boot, float(o.fit_h1.beta)
            except Exception as ex:             # noqa: BLE001
                row[f"p_{v}"], row[f"err_{v}"] = None, repr(ex)[:150]
        rows.append(row)
    fo.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(fo, index=False)


def sim2(work: Path, workers: int):
    jobs = [(work, nz, yy, c, c + 25) for nz in SIM_NOISES for yy in SIM_LENGTHS for c in range(0, SIM_N, 25)]
    jobs = [j for j in jobs if not (work / "sim2" / f"{j[1]}_{j[2]}_{j[3]}.csv").exists()]
    print(f"sim2 chunks to do: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=4) as ex:
        for _ in ex.map(sim2_chunk, jobs, chunksize=1):
            pass
    print("done", flush=True)


def sim(work: Path, workers: int):
    jobs = [(work, nz, yy, sc, c, c + 25) for nz in SIM_NOISES for yy in SIM_LENGTHS for sc in ("weekly", "fortnightly")
            for c in range(0, SIM_N, 25)]
    jobs = [j for j in jobs if not (work / "sim" / f"{j[1]}_{j[2]}_{j[3]}_{j[4]}.csv").exists()]
    print(f"sim chunks to do: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=4) as ex:
        for _ in ex.map(sim_chunk, jobs, chunksize=1):
            pass
    print("done", flush=True)


# ============================================================================ scoring
def boot_ci(groups, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    u = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in u}
    vals = [stat(np.concatenate([idx[g] for g in rng.choice(u, u.size)])) for _ in range(n)]
    return np.nanpercentile(vals, [2.5, 97.5])


def load(work: Path):
    R = [json.loads(f.read_text()) for f in sorted((work / "out").glob("*.json"))]
    P = pd.DataFrame([dict(set=r["set"], site=r["site"], **p) for r in R for p in r["placebo"]])
    O = pd.DataFrame([dict(set=r["set"], site=r["site"], beta_ref=r["beta_ref"], **o) for r in R for o in r["own"]])
    H = pd.DataFrame([dict(set=r["set"], site=r["site"], beta_ref=r["beta_ref"], **h) for r in R for h in r["haar"]])
    return R, P, O, H


def score(work: Path):
    R, P, O, H = load(work)
    R = [r for r in R if r["set"] in SETS]                 # the first protocol's sets only
    P, O, H = (X[X.set.isin(list(SETS))] for X in (P, O, H))
    print("Weekly and fortnightly grab records (WEEKLY_GRAB_PROTOCOL.md)\n")
    for st in SETS:
        rr = [r for r in R if r["set"] == st]
        if rr:
            print(f"set {st}: {len(rr)} records, {sum(r['n_wy'] for r in rr)} water years; "
                  f"reference beta for {sum(r['beta_ref'] is not None for r in rr)}")
    n_err = int(P.p.isna().sum()) if "p" in P else 0
    print(f"placebo tests {len(P)}, failed {n_err}; own-trend fits failed {int(O.get('error', pd.Series()).notna().sum())}")

    print("\n=== P1: placebo false positives at 5% (95% interval, resampling sites); pass: rate <= 7.5% and lower end <= 5%")
    verdict = {}
    for (st, sc, v, des), g in P.dropna(subset=["p"]).groupby(["set", "scheme", "version", "design"]):
        n_sites = g.site.nunique()
        rej = (g.p <= 0.05).to_numpy().astype(float)
        rate = rej.mean()
        lo, hi = boot_ci(g.site.to_numpy(), lambda i: rej[i].mean())
        ok = rate <= 0.075 and lo <= 0.05
        judged = n_sites >= 12
        verdict[(st, sc, v, des)] = ok if judged else None
        by_b = " / ".join(f"{100 * (g[g.b == b].p <= 0.05).mean():.1f}" for b in PLACEBO_BETAS)
        print(f"  {st} {sc:11s} {v} {des:8s} sites {n_sites:2d} tests {len(g):4d}  {100 * rate:5.1f}% "
              f"({100 * lo:4.1f}-{100 * hi:4.1f})  b=0.5/1/1.5: {by_b}  "
              f"{'pass' if ok else 'FAIL'}{'' if judged else ' (no verdict: fewer than 12 sites)'}")

    simdir = work / "sim"
    S1 = {}
    if simdir.exists() and any(simdir.glob("*.csv")):
        Sm = pd.concat([pd.read_csv(f) for f in sorted(simdir.glob("*.csv"))])
        print("\n=== S1: simulation, false positives of 400 at 5% (M: criterion at most 30 except ts_long); D reported")
        for (sc, nz, yy), g in Sm.groupby(["scheme", "noise", "years"], sort=False):
            fm, fd = int((g.p_M <= 0.05).sum()), int((g.p_D <= 0.05).sum())
            crit = nz != "ts_long"
            S1[(sc, nz, yy)] = (fm <= 30) if crit else None
            print(f"  {sc:11s} {nz:10s} {yy}y n {len(g):3d}  M {fm:3d}  D {fd:3d}  failed M {int(g.p_M.isna().sum())} "
                  f"D {int(g.p_D.isna().sum())}  beta bias M {np.nanmean(g.beta_M - g.truth):+.2f} "
                  f"D {np.nanmean(g.beta_D - g.truth):+.2f}  "
                  f"{'' if not crit else ('pass' if fm <= 30 else 'FAIL')}")
        for sc in ("weekly", "fortnightly"):
            v = [x for k, x in S1.items() if k[0] == sc and x is not None]
            print(f"  S1 {sc}: {'pass' if v and all(v) else 'FAIL'} ({sum(v)} of {len(v)} cells)")

    print("\n=== B1: beta against the daily reference (flow-adjusted fits; both replicates or phases)")
    Ob = O[(O.design == "flow") & O.beta_ref.notna() & O.get("error", pd.Series(index=O.index)).isna()].copy()
    Ob["scheme"] = Ob["sample"].str.split("_").str[0]
    Ob.loc[Ob["sample"] == "weekly_thu", "scheme"] = "weekly"
    B1 = {}
    for st in SETS:
        for sc in ("weekly", "fortnightly"):
            g = Ob[(Ob.set == st) & (Ob.scheme == sc)]
            if g.empty:
                continue
            w = g.pivot_table(index=["site", "sample"], columns="version", values="beta").dropna()
            ref = g.groupby("site").beta_ref.first()
            sites = w.index.get_level_values(0).to_numpy()
            eM = (w.M.to_numpy() - ref.reindex(sites).to_numpy())
            eD = (w.D.to_numpy() - ref.reindex(sites).to_numpy())
            ratio = np.sqrt(np.mean(eM ** 2)) / np.sqrt(np.mean(eD ** 2))
            lo, hi = boot_ci(sites, lambda i: np.sqrt(np.mean(eM[i] ** 2)) / np.sqrt(np.mean(eD[i] ** 2)))
            res = "M closer" if hi < 1 else ("D closer" if lo > 1 else "not resolved")
            B1[(st, sc)] = res
            print(f"  {st} {sc:11s} sites {np.unique(sites).size:2d}  RMSE M {np.sqrt(np.mean(eM ** 2)):.2f} "
                  f"(bias {eM.mean():+.2f})  D {np.sqrt(np.mean(eD ** 2)):.2f} (bias {eD.mean():+.2f})  ratio "
                  f"{ratio:.2f} ({lo:.2f}-{hi:.2f}) -> {res}")
    print("  reported: monthly grabs (G) and Haar (E5) against the same reference")
    for st in sorted(O.set.unique()):
        g = O[(O.set == st) & (O["sample"] == "monthly") & (O.design == "flow") & O.beta_ref.notna()]
        h = H[(H.set == st) & H.beta_ref.notna()]
        line = f"  {st}: G RMSE {np.sqrt(np.nanmean((g.beta - g.beta_ref) ** 2)):.2f} (bias {np.nanmean(g.beta - g.beta_ref):+.2f})"
        for sk in ("weekly", "weekly_thu", "fortnightly_0", "fortnightly_1", "monthly"):
            hh = h[h["sample"] == sk]
            line += f"; Haar {sk} {np.sqrt(np.nanmean((hh.haar.astype(float) - hh.beta_ref) ** 2)):.2f}"
        print(line)

    print("\n=== W1: interval width of the record's own trend, M / D (flow-adjusted); no material loss if upper end <= 1.10")
    W1 = {}
    Ow = O[(O.design == "flow") & O.width.notna()] if "width" in O else O.iloc[0:0]
    for st in list(SETS) + ["both"]:
        for sk, sc in (("weekly", "weekly"), ("fortnightly_0", "fortnightly")):
            g = Ow[(Ow["sample"] == sk) & ((Ow.set == st) if st != "both" else True)]
            w = g.pivot_table(index="site", columns="version", values="width").dropna()
            if w.empty:
                continue
            rat = (w.M / w.D).to_numpy()
            lo, hi = boot_ci(w.index.to_numpy(), lambda i: np.median(rat[i]))
            if st != "both":
                W1[(st, sc)] = hi <= 1.10
            gm = Ow[(Ow["sample"] == "monthly") & ((Ow.set == st) if st != "both" else True)].set_index("site").width
            print(f"  {st:4s} {sc:11s} sites {len(w):2d}  median M/D {np.median(rat):.2f} ({lo:.2f}-{hi:.2f}) "
                  f"{'no material loss' if hi <= 1.10 else 'LOSS'}; against monthly grabs: D/G "
                  f"{np.median(w.D / gm.reindex(w.index)):.2f}, M/G {np.median(w.M / gm.reindex(w.index)):.2f}")
    if "months_kept" in O:
        mk = O[O.version == "M"].groupby(O["sample"].str.split("_").str[0]).months_kept.median()
        print(f"  months kept by M (median share): {mk.round(3).to_dict()}")

    print("\n=== What follows (fixed in the protocol)")
    for sc in ("weekly", "fortnightly"):
        d_fail = [k for k, v in verdict.items() if k[1] == sc and k[2] == "D" and v is False]
        m_p1 = [verdict.get((st, sc, "M", des)) for st in SETS for des in ("measured", "flow")]
        m_s1 = [x for k, x in S1.items() if k[0] == sc and x is not None]
        b1 = [B1.get((st, sc)) for st in SETS]
        w1 = [W1.get((st, sc)) for st in SETS]
        print(f"  {sc}: D fails P1 in {len(d_fail)} cells {d_fail}")
        rec = all(x is True for x in m_p1) and m_s1 and all(m_s1) and all(x == "M closer" for x in b1) \
            and all(x is True for x in w1)
        m_p1 = [None if x is None else bool(x) for x in m_p1]
        w1 = [None if x is None else bool(x) for x in w1]
        print(f"  {sc}: sets N, S. M P1 (measured, flow per set) {m_p1}; S1 {'pass' if m_s1 and all(m_s1) else 'FAIL or missing'}; B1 {b1}; W1 {w1} "
              f"-> {'RECOMMENDED' if rec else 'not recommended'}")


def score_ns(work: Path):
    """WEEKLY_NITRATE_PROTOCOL.md: P1, S2, W1 and B1 for set NS, and what follows."""
    R, P, O, H = load(work)
    R = [r for r in R if r["set"] == "NS"]
    P, O, H = (X[X.set == "NS"] for X in (P, O, H))
    sel = pd.read_csv(work / "selection_NS.csv", dtype=str)
    print("Weekly nitrate grab records with seasonal gaps (WEEKLY_NITRATE_PROTOCOL.md)\n")
    print(f"candidates {len(sel)}, kept {int((sel.kept == 'True').sum())}; records run {len(R)}, "
          f"{sum(r['n_wy'] for r in R)} water years; reference beta for {sum(r['beta_ref'] is not None for r in R)}")
    print(f"placebo tests {len(P)}, failed {int(P.p.isna().sum()) if len(P) else 0}; own-trend fits failed "
          f"{int(O['error'].notna().sum()) if 'error' in O else 0}")
    judged = len(R) >= 12
    p1 = {}
    print("\n=== P1 (weekly): placebo false positives at 5%; pass: rate <= 7.5% and lower end <= 5%")
    for (v, des), g in P.dropna(subset=["p"]).groupby(["version", "design"]):
        rej = (g.p <= 0.05).to_numpy().astype(float)
        lo, hi = boot_ci(g.site.to_numpy(), lambda i: rej[i].mean())
        ok = rej.mean() <= 0.075 and lo <= 0.05
        p1[(v, des)] = ok
        by_b = " / ".join(f"{100 * (g[g.b == b].p <= 0.05).mean():.1f}" for b in PLACEBO_BETAS)
        print(f"  {v} {des:8s} sites {g.site.nunique():2d} tests {len(g):4d}  {100 * rej.mean():5.1f}% "
              f"({100 * lo:4.1f}-{100 * hi:4.1f})  b=0.5/1/1.5: {by_b}  {'pass' if ok else 'FAIL'}")
    s2 = []
    if (work / "sim2").exists():
        Sm = pd.concat([pd.read_csv(f) for f in sorted((work / "sim2").glob("*.csv"))])
        print("\n=== S2: simulation with December-March removed, false positives of 400 (M: at most 30 except ts_long)")
        for (nz, yy), g in Sm.groupby(["noise", "years"], sort=False):
            fm, fd = int((g.p_M <= 0.05).sum()), int((g.p_D <= 0.05).sum())
            if nz != "ts_long":
                s2.append(fm <= 30)
            print(f"  {nz:10s} {yy}y n {len(g):3d}  M {fm:3d}  D {fd:3d}  failed M {int(g.p_M.isna().sum())} "
                  f"D {int(g.p_D.isna().sum())}  beta bias M {np.nanmean(g.beta_M - g.truth):+.2f} "
                  f"D {np.nanmean(g.beta_D - g.truth):+.2f}  {'' if nz == 'ts_long' else ('pass' if fm <= 30 else 'FAIL')}")
        print(f"  S2: {'pass' if s2 and all(s2) else 'FAIL'} ({sum(s2)} of {len(s2)} cells; complete: {len(Sm)} records)")
    print("\n=== W1: interval width of the record's own trend, M / D (flow-adjusted, weekly)")
    w = O[(O.design == "flow") & (O["sample"] == "weekly")].pivot_table(index="site", columns="version",
                                                                         values="width").dropna()
    w1 = None
    if len(w):
        rat = (w.M / w.D).to_numpy()
        lo, hi = boot_ci(w.index.to_numpy(), lambda i: np.median(rat[i]))
        w1 = hi <= 1.10
        gm = O[(O["sample"] == "monthly") & (O.design == "flow")].set_index("site").width
        print(f"  sites {len(w)}  median M/D {np.median(rat):.2f} ({lo:.2f}-{hi:.2f}) "
              f"{'no material loss' if w1 else 'LOSS'}; against monthly grabs: D/G {np.median(w.D / gm.reindex(w.index)):.2f}, "
              f"M/G {np.median(w.M / gm.reindex(w.index)):.2f}")
        mk = O[(O.version == "M") & (O["sample"] == "weekly")].months_kept.median()
        print(f"  months kept by M (median share of the window's months with a sample): {mk:.3f}")
    print("\n=== B1: beta against the daily reference (judged if >= 8 sites have one)")
    Ob = O[(O.design == "flow") & O.beta_ref.notna() & O["sample"].isin(["weekly", "weekly_thu"])]
    b1 = None
    nref = Ob.site.nunique()
    if nref:
        wv = Ob.pivot_table(index=["site", "sample"], columns="version", values="beta").dropna()
        ref = Ob.groupby("site").beta_ref.first()
        sites = wv.index.get_level_values(0).to_numpy()
        eM, eD = wv.M.to_numpy() - ref.reindex(sites).to_numpy(), wv.D.to_numpy() - ref.reindex(sites).to_numpy()
        lo, hi = boot_ci(sites, lambda i: np.sqrt(np.mean(eM[i] ** 2)) / np.sqrt(np.mean(eD[i] ** 2)))
        res = "M closer" if hi < 1 else ("D closer" if lo > 1 else "not resolved")
        b1 = res if nref >= 8 else None
        print(f"  sites {nref}  RMSE M {np.sqrt(np.mean(eM ** 2)):.2f} (bias {eM.mean():+.2f})  D "
              f"{np.sqrt(np.mean(eD ** 2)):.2f} (bias {eD.mean():+.2f})  ratio "
              f"{np.sqrt(np.mean(eM ** 2)) / np.sqrt(np.mean(eD ** 2)):.2f} ({lo:.2f}-{hi:.2f}) -> "
              f"{res if nref >= 8 else 'not judged (fewer than 8 sites)'}")
    else:
        print("  no site has a reference piece of 3 years: not judged")
    print("\n=== What follows (fixed in the protocol)")
    if not judged:
        print("  fewer than 12 sites: no verdict; the recommendation stays withheld")
        return
    d_fail = [k for k, v in p1.items() if k[0] == "D" and not v]
    print(f"  D fails P1 in: {d_fail or 'none'}")
    trend = all(p1.get(("M", d)) for d in ("measured", "flow")) and s2 and all(s2) and w1
    print(f"  trend test: M P1 {[bool(p1.get(('M', d))) for d in ('measured', 'flow')]}, S2 "
          f"{'pass' if s2 and all(s2) else 'FAIL'}, W1 {w1} -> {'RECOMMENDED' if trend else 'not recommended'}")
    print(f"  beta: B1 {b1 or 'not judged'} -> "
          + ("recommended" if b1 == "M closer" else "described as tested on specific conductance only"
             if b1 is None else "not recommended"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "select":
        select(a[1], Path(a[2]))
    elif a[0] == "run":
        run(Path(a[1]), int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "sim":
        sim(Path(a[1]), int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "score":
        score(Path(a[1]))
    elif a[0] == "select_ns":
        select_ns(Path(a[1]))
    elif a[0] == "sim2":
        sim2(Path(a[1]), int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "score_ns":
        score_ns(Path(a[1]))
