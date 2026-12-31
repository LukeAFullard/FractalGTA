"""Load bands against true loads from USGS continuous nitrate sensors (validation/usgs/LOAD_BANDS_PROTOCOL.md).

Records: NWIS instantaneous values (15-minute) of nitrate plus nitrite (99133) and discharge (00060), water years
2022-2025. Candidates are the stream sites whose catalogue spans of both series cover the window; they are sorted by
site number, put in the order numpy.random.default_rng(20261223).permutation, and walked until 30 sites (at most 6
per state) have at least 3 of the 4 water years with at least 300 complete days. A complete day has at least 90% of
its expected readings with approved ("A") values of both, above 0; the expected readings are those at the interval
of the less frequent of the two series. Where a site has more than one series of a parameter, the one with the most
approved readings above 0 in the window is used (rule fixed before any download). The service refuses requests over
some days (for several sites, the spring daylight-saving day); each series is fetched by quarter, a refused interval
is halved down to single days, and a day still refused is left out (listed in WORK/data/SITE_refused_days.txt).

Test, as validation/nz/high_frequency_loads.py:
  truth      daily load = mean over the day of C x Q on complete days; water-year load (October-September) = sum over
             the complete days of a water year with at least 300 of them;
  grabs      monthly: day D of every month at 12:00 local time, the nearest reading with both values (approved,
             above 0) within 2 hours, D = 5, 12, 19, 26; weekly: Tuesday or Thursday of every week at 12:00;
  estimate   decompose_bands (B = 200, trend, 2 harmonics) on log10 concentration, blocks flow (log Q, (log Q)^2) and
             sponge (90 and 1095 days) from the record's daily mean discharge; the estimated daily load is summed
             over the same complete days as the truth;
  methods    default: the current default (nugget left out of the load, constant variance);
             change: flow_variance=True, nugget_in_load=True (the changed model);
             fv_only: flow_variance=True, nugget left out; nug_only: nugget_in_load=True, constant variance.
Criteria (water-year loads, monthly and weekly grabs separately):
  LB1  coverage of the change's 90% band within 80-97%;
  LB2  median |error| of the change's median <= 1.1 x the default's, error = 100 x (estimate / truth - 1).
Rates carry 95% intervals from 2,000 resamples of whole sites.

Usage: python -I load_bands.py select WORK        (catalogue, downloads, selection; data stay in WORK)
       python -I load_bands.py run WORK [workers]
       python -I load_bands.py score WORK > load_bands_output.txt
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import io
import json
import time
import urllib.error
import http.client
import urllib.parse
import urllib.request
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

UA = {"User-Agent": "fgta-wq-research/0.1"}
SITE_URL = "https://waterservices.usgs.gov/nwis/site/"
IV_URL = "https://nwis.waterservices.usgs.gov/nwis/iv/"
STATES = ("al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd "
          "oh ok or pa pr ri sc sd tn tx ut vt va wa wv wi wy").split()
START, END = "2021-10-01", "2025-09-30"
WYS = (2022, 2023, 2024, 2025)
SEED, N_KEEP, PER_STATE, MIN_DAYS, MIN_WY = 20261223, 30, 6, 300, 3
SCHEMES = {"monthly": [5, 12, 19, 26], "weekly": [1, 3]}       # day of month / weekday (Mon = 0)
METHODS = {"default": {}, "change": dict(flow_variance=True, nugget_in_load=True),
           "fv_only": dict(flow_variance=True), "nug_only": dict(nugget_in_load=True)}
EPOCH = pd.Timestamp("1970-01-01")
LOAD_FACTOR = 86.4 * 0.0283168                                 # mg/L x ft3/s -> kg/day


def get(url, tries=6, net_tries=6):
    """`tries` bounds refusals (HTTP errors); dropped connections and timeouts get their own `net_tries`."""
    k = n = 0
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return ""
            k += 1
            if k >= tries or e.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(5 * 2 ** (k - 1))
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead):
            n += 1
            if n >= net_tries:
                raise
            time.sleep(5 * 2 ** (n - 1))


def rdb(txt):
    if not txt.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(txt), sep="\t", comment="#", dtype=str).iloc[1:]


# ---------------------------------------------------------------- selection
def catalogue(work):
    f = work / "iv_catalogue.csv"
    if f.exists():
        return pd.read_csv(f, dtype=str)
    rows = []
    for st in STATES:
        q = dict(format="rdb", stateCd=st, parameterCd="99133", hasDataTypeCd="iv", outputDataTypeCd="iv",
                 seriesCatalogOutput="true", siteStatus="all")
        c = rdb(get(SITE_URL + "?" + urllib.parse.urlencode(q)))
        if c.empty:
            continue
        c = c[(c.data_type_cd == "uv") & c.site_tp_cd.str.startswith("ST") & c.parm_cd.isin(["99133", "00060"])]
        for site, g in c.groupby("site_no"):
            n, qq = g[g.parm_cd == "99133"], g[g.parm_cd == "00060"]
            if n.empty or qq.empty:
                continue
            rows.append(dict(site=site, state=st, n_begin=n.begin_date.min(), n_end=n.end_date.max(),
                             q_begin=qq.begin_date.min(), q_end=qq.end_date.max()))
    C = pd.DataFrame(rows)
    C.to_csv(f, index=False)
    return C.astype(str)


def candidates(work):
    C = catalogue(work)
    ok = (C.n_begin <= START) & (C.n_end >= END) & (C.q_begin <= START) & (C.q_end >= END)
    C = C[ok].sort_values("site").reset_index(drop=True)
    return C.iloc[np.random.default_rng(SEED).permutation(len(C))].reset_index(drop=True)


def chunks(start, end, freq):
    """Consecutive (start, end) dates covering start..end, split at the given pandas frequency."""
    edges = list(pd.date_range(start, end, freq=freq)) or [pd.Timestamp(start)]
    if edges[0] > pd.Timestamp(start):
        edges.insert(0, pd.Timestamp(start))
    ends = [e - pd.Timedelta(days=1) for e in edges[1:]] + [pd.Timestamp(end)]
    return [(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")) for a, b in zip(edges, ends)]


def fetch(site, parm, a, b, lost):
    """IV of one parameter for days a..b. The service refuses some intervals (503; for some sites any interval holding
    certain days), so a refused interval is halved down to single days, and a day still refused is left out (it
    cannot be a complete day) and listed in `lost`."""
    q = dict(format="rdb", sites=site, parameterCd=parm, startDT=a, endDT=b, siteStatus="all")
    try:
        txt = get(IV_URL + "?" + urllib.parse.urlencode(q), tries=2)
        print(f"  {site} {parm} {a}..{b} ok", flush=True)
        return rdb(txt)
    except urllib.error.HTTPError as e:
        print(f"  {site} {parm} {a}..{b} refused ({e.code})", flush=True)
        if e.code != 503:
            raise
        if a == b:
            lost.append(f"{parm} {a}")
            return pd.DataFrame()
        days = pd.date_range(a, b, freq="D")
        h = len(days) // 2
        return pd.concat([fetch(site, parm, a, days[h - 1].strftime("%Y-%m-%d"), lost),
                          fetch(site, parm, days[h].strftime("%Y-%m-%d"), b, lost)], ignore_index=True)


def best_series(df, parm):
    """Value and code columns of the parameter's series with the most approved readings above 0."""
    best, nbest = None, -1
    for c in [c for c in df.columns if c.endswith("_" + parm)]:
        v = pd.to_numeric(df[c], errors="coerce")
        a = df.get(c + "_cd", pd.Series("", index=df.index)).fillna("").str.split().str[0] == "A"
        k = int(((v > 0) & a).sum())
        if k > nbest:
            best, nbest = c, k
    return best


def tidy(df):
    """IV rdb table -> time (local, naive), c (mg/L), q (ft3/s), ok (both approved and above 0)."""
    if df.empty:
        return None
    cn, cq = best_series(df, "99133"), best_series(df, "00060")
    if cn is None or cq is None:
        return None
    appr = lambda c: df[c + "_cd"].fillna("").str.split().str[0] == "A"
    d = pd.DataFrame({"time": pd.to_datetime(df.datetime), "c": pd.to_numeric(df[cn], errors="coerce"),
                      "q": pd.to_numeric(df[cq], errors="coerce")})
    d["ok"] = (d.c > 0) & (d.q > 0) & appr(cn).to_numpy() & appr(cq).to_numpy()
    return d[d.time.notna()].reset_index(drop=True)


def read(f):
    d = pd.read_csv(f, parse_dates=["time"])
    return d[d.time.notna()].reset_index(drop=True)


def daily_truth(d):
    """Daily table: mean Q over approved readings above 0, true load (kg/day) and whether the day is complete."""
    # joint readings expected in a day: at the interval of the less frequent series (e.g. hourly nitrate with
    # 5-minute discharge gives 24)
    step = max(d.time[d.c.notna()].diff().dt.total_seconds().median(),
               d.time[d.q.notna()].diff().dt.total_seconds().median())
    per_day = 86400.0 / step
    day = ((d.time.dt.normalize() - EPOCH).dt.days).astype(int)
    okq = (d.q > 0) & d.q.notna()
    D = pd.DataFrame({"q": d.q.where(okq).groupby(day).mean(), "n_both": d.ok.groupby(day).sum(),
                      "cq": (d.c * d.q).where(d.ok).groupby(day).mean()})
    D["complete"] = D.n_both >= 0.9 * per_day
    D["load"] = D.cq * LOAD_FACTOR
    return D


def water_year(day):
    dt = EPOCH + pd.to_timedelta(np.asarray(day), unit="D")
    return np.where(dt.month >= 10, dt.year + 1, dt.year)


def download(work, site):
    """Both series of one site for the window -> WORK/data/SITE.csv.gz (None if a series is missing)."""
    f = work / "data" / f"{site}.csv.gz"
    if f.exists() or (work / "data" / f"{site}.none").exists():
        return
    lost, tabs = [], []
    for parm in ("99133", "00060"):
        t_ = pd.concat([fetch(site, parm, a, b, lost) for a, b in chunks(START, END, "QS-OCT")], ignore_index=True)
        tabs.append(t_.drop(columns=["agency_cd", "site_no"], errors="ignore"))
    if lost:
        (work / "data" / f"{site}_refused_days.txt").write_text("\n".join(lost))
    d = None
    if not any(t_.empty for t_ in tabs):
        d = tidy(tabs[0].merge(tabs[1], on=["datetime", "tz_cd"], how="outer", sort=False)
                 .assign(_t=lambda x: pd.to_datetime(x.datetime)).sort_values("_t", kind="stable")
                 .drop(columns="_t").reset_index(drop=True))
    if d is None:
        (work / "data" / f"{site}.none").write_text("")
    else:
        d.to_csv(f, index=False)


def select(work, ahead=4):
    """Walk the candidates in order; downloads run up to `ahead` sites in advance (same decisions as one at a time)."""
    from concurrent.futures import ThreadPoolExecutor
    work.mkdir(parents=True, exist_ok=True)
    (work / "data").mkdir(exist_ok=True)
    C = candidates(work)
    print(f"candidates: {len(C)} sites in {C.state.nunique()} states", flush=True)
    log, kept, per_state = [], [], {}
    with ThreadPoolExecutor(ahead) as ex:
        fut = {}
        for i, r in C.iterrows():
            for j in range(i, min(i + ahead, len(C))):          # keep the next sites downloading
                s_ = C.site[j]
                if s_ not in fut and per_state.get(C.state[j], 0) < PER_STATE:
                    fut[s_] = ex.submit(download, work, s_)
            if len(kept) >= N_KEEP:
                break
            if per_state.get(r.state, 0) >= PER_STATE:
                log.append(dict(site=r.site, state=r.state, status="state full"))
                continue
            fut[r.site].result()
            f = work / "data" / f"{r.site}.csv.gz"
            if not f.exists():
                log.append(dict(site=r.site, state=r.state, status="no data"))
                print(r.site, r.state, "no data", flush=True)
                continue
            d = read(f)
            D = daily_truth(d)
            cd = D.index[D.complete]
            wy = water_year(cd)
            n_wy = {y: int((wy == y).sum()) for y in WYS}
            good = sum(v >= MIN_DAYS for v in n_wy.values())
            st = "kept" if good >= MIN_WY else "too few complete water years"
            log.append(dict(site=r.site, state=r.state, status=st, **{f"wy{y}": v for y, v in n_wy.items()}))
            print(r.site, r.state, st, n_wy, flush=True)
            if st == "kept":
                kept.append(r.site)
                per_state[r.state] = per_state.get(r.state, 0) + 1
        for f_ in fut.values():
            f_.cancel()
    L = pd.DataFrame(log)
    L.to_csv(work / "selection_log.csv", index=False)
    L[L.status == "kept"].to_csv(work / "kept.csv", index=False)
    print(f"kept {len(kept)} sites", flush=True)


# ---------------------------------------------------------------- run
def grabs(d, scheme, k):
    days = pd.date_range(d.time.min().normalize(), d.time.max().normalize(), freq="D")
    sel = days[days.day == k] if scheme == "monthly" else days[days.weekday == k]
    want = (sel + pd.Timedelta(hours=12)).values
    ok = d[d.ok].sort_values("time", kind="stable").reset_index(drop=True)
    tv = ok.time.values
    idx = np.searchsorted(tv, want)
    rows = []
    for w, i in zip(want, idx):
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(ok):
                dt = abs((tv[j] - w) / np.timedelta64(1, "s"))
                if dt <= 7200 and (best is None or dt < best[0]):
                    best = (dt, j)
        if best is not None:
            rows.append(best[1])
    return ok.iloc[rows]


def run_one(args):
    work, site, scheme, k = args
    f = work / "runs" / f"{site}_{scheme}_{k}.json"
    if f.exists():
        return f.name
    import fgta_wq as fw
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
    import bands_flow_variance as bfv       # the tested bands, frozen (the option was not adopted)
    d = read(work / "data" / f"{site}.csv.gz")
    D = daily_truth(d)
    full = np.arange(int((pd.Timestamp(START) - EPOCH).days), int((pd.Timestamp(END) - EPOCH).days) + 1)
    qd = D.q.reindex(full).interpolate(limit_direction="both").to_numpy()
    g = grabs(d, scheme, k)
    res = dict(site=site, scheme=scheme, rep=k, n=len(g))
    t = ((g.time.dt.normalize() - EPOCH).dt.days).to_numpy().astype(int)
    y = np.log10(g.c.to_numpy())
    t, first = np.unique(t, return_index=True)
    y = y[first]
    if t.size < 24:
        res["error"] = "fewer than 24 grabs"
        f.write_text(json.dumps(res))
        return f.name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(full, qd, t, taus=(90.0, 1095.0))
    daily = {"day": F["day"], "flow": F["flow_daily"], "sponge": F["sponge_daily"]}
    assert np.array_equal(daily["day"], full)
    comp = D.index[D.complete].intersection(pd.Index(full))
    wy = water_year(comp)
    units = [(int(yv), comp[wy == yv]) for yv in np.unique(wy) if (wy == yv).sum() >= MIN_DAYS]
    res["units"] = {}
    for meth, kw in METHODS.items():
        try:
            r = bfv.decompose_bands(t.astype(float), y, {"flow": F["flow"], "sponge": F["sponge"]}, daily, B=200,
                                   rng=zlib.crc32(f"{site}_{scheme}_{k}_{meth}".encode()), q=qd, log_base=10.0,
                                   load_factor=LOAD_FACTOR, keep_draws=True, **kw)
        except Exception as e:                                         # noqa: BLE001
            res.setdefault("method_error", {})[meth] = repr(e)[:200]
            continue
        L = pd.DataFrame(np.asarray(r.draws["load"], np.float64), index=full)
        out = []
        for yv, dd in units:
            draws = L.loc[dd].sum(axis=0).to_numpy()
            lo, med, hi = np.quantile(draws, [0.05, 0.5, 0.95])
            out.append(dict(wy=yv, days=len(dd), truth=float(D.load.loc[dd].sum()), q_mean=float(D.q.loc[dd].mean()),
                            lo=lo, med=med, hi=hi))
        res["units"][meth] = out
        res[f"beta_{meth}"] = float(r.fit.beta)
        res[f"nugget_{meth}"] = float(r.fit.nugget_fraction)
        if r.theta_draws.shape[1] == 4:
            res[f"gamma_{meth}"] = float(np.median(r.theta_draws[:, 3]))
    f.write_text(json.dumps(res))
    return f.name


def run(work, workers):
    (work / "runs").mkdir(exist_ok=True)
    sites = pd.read_csv(work / "kept.csv", dtype=str).site.tolist()
    jobs = [(work, s, sc, k) for s in sites for sc, ks in SCHEMES.items() for k in ks]
    with ProcessPoolExecutor(workers) as ex:
        for i, nm in enumerate(ex.map(run_one, jobs)):
            print(i, nm, flush=True)


# ---------------------------------------------------------------- score
def boot(D, fn, n=2000, seed=1):
    """Point value and 95% interval of fn over resamples of whole sites."""
    sites = D.site.unique()
    groups = {s: g for s, g in D.groupby("site")}
    rng = np.random.default_rng(seed)
    vals = [fn(pd.concat([groups[s] for s in rng.choice(sites, sites.size)])) for _ in range(n)]
    return fn(D), np.quantile(vals, 0.025), np.quantile(vals, 0.975)


def score(work):
    print(__doc__.split("Usage:")[0].rstrip())
    L = pd.read_csv(work / "selection_log.csv", dtype=str)
    K = pd.read_csv(work / "kept.csv", dtype=str)
    print(f"\nSelection: {len(L)} candidates walked, {len(K)} kept in {K.state.nunique()} states "
          f"({', '.join(f'{s} {n}' for s, n in K.state.value_counts().sort_index().items())}); "
          + ", ".join(f"{s}: {n}" for s, n in L.status.value_counts().items()))
    rows, errs, gam = [], [], []
    for f in sorted((work / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        if "error" in r:
            errs.append((r["site"], r["scheme"], r["rep"], r["error"]))
            continue
        for meth, me in r.get("method_error", {}).items():
            errs.append((r["site"], r["scheme"], r["rep"], f"{meth}: {me}"))
        for meth, us in r["units"].items():
            for u in us:
                rows.append(dict(site=r["site"], scheme=r["scheme"], rep=r["rep"], n=r["n"], method=meth, **u))
        gam.append(dict(site=r["site"], scheme=r["scheme"], rep=r["rep"], gamma=r.get("gamma_change", np.nan),
                        beta=r.get("beta_change", np.nan), nugget_default=r.get("nugget_default", np.nan),
                        nugget_change=r.get("nugget_change", np.nan)))
    D = pd.DataFrame(rows)
    D["state"] = D.site.map(dict(zip(K.site, K.state)))
    D["cover"] = (D.lo <= D.truth) & (D.truth <= D.hi)
    D["err"] = 100 * (D.med / D.truth - 1)
    D["abserr"] = D.err.abs()
    D.to_csv(Path(__file__).with_name("load_bands_rows.csv"), index=False)
    G = pd.DataFrame(gam)
    print(f"Runs failed: {len(errs)}" + "".join(f"\n  {e}" for e in errs))

    print("\nWater-year loads: coverage of the 90% band and error of the median (% of the true load), with 95% "
          "intervals from resampling sites")
    print(f"{'scheme':8s} {'method':9s} {'sites':>5s} {'cases':>5s} {'coverage':>22s} {'above':>6s} {'below':>6s} "
          f"{'median err':>10s} {'median |err|':>24s} {'band width':>10s}")
    verdict = {}
    for sc in SCHEMES:
        for meth in METHODS:
            h = D[(D.scheme == sc) & (D.method == meth)]
            if h.empty:
                continue
            c = boot(h, lambda x: 100 * x.cover.mean())
            a = boot(h, lambda x: x.abserr.median())
            w = (100 * (h.hi - h.lo) / h.truth).median()
            print(f"{sc:8s} {meth:9s} {h.site.nunique():5d} {len(h):5d} {c[0]:7.1f}% [{c[1]:5.1f}, {c[2]:5.1f}] "
                  f"{100 * (h.truth > h.hi).mean():5.1f}% {100 * (h.truth < h.lo).mean():5.1f}% {h.err.median():+9.1f}% "
                  f"{a[0]:9.1f}% [{a[1]:5.1f}, {a[2]:5.1f}] {w:9.0f}%")
        hc, hd = D[(D.scheme == sc) & (D.method == "change")], D[(D.scheme == sc) & (D.method == "default")]
        keys = ["site", "rep", "wy"]
        m = hc.merge(hd, on=keys, suffixes=("_c", "_d"))
        ratio = boot(m, lambda x: x.abserr_c.median() / x.abserr_d.median())
        cov = 100 * hc.cover.mean()
        lb1, lb2 = 80 <= cov <= 97, ratio[0] <= 1.1
        verdict[sc] = lb1 and lb2
        print(f"  {sc}: LB1 coverage {cov:.1f}% -> {'pass' if lb1 else 'FAIL'};  LB2 median |error| ratio change / "
              f"default {ratio[0]:.2f} [{ratio[1]:.2f}, {ratio[2]:.2f}] -> {'pass' if lb2 else 'FAIL'}")
    allpass = all(verdict.values())
    print(f"\nDecision: {'ADOPT (LB1 and LB2 pass for both grab schemes)' if allpass else 'NOT ADOPTED'}")

    print("\nBy flow class of the water year (thirds of annual mean flow within each site): coverage / median error")
    D["fclass"] = D.groupby(["site", "scheme", "rep", "method"]).q_mean.rank(pct=True).pipe(
        lambda r: np.where(r <= 1 / 3, "dry", np.where(r <= 2 / 3, "middle", "wet")))
    for sc in SCHEMES:
        for meth in METHODS:
            h = D[(D.scheme == sc) & (D.method == meth)]
            s = "  ".join(f"{fc} {100 * g.cover.mean():4.0f}% {g.err.median():+5.0f}%"
                          for fc, g in h.groupby("fclass"))
            print(f"  {sc:8s} {meth:9s} {s}")

    print("\nBy site, monthly grabs: coverage and median error, default vs change; gamma (median over replicates)")
    mo = D[D.scheme == "monthly"]
    for site, g in mo.groupby("site"):
        d0, d1 = g[g.method == "default"], g[g.method == "change"]
        gg = G[(G.site == site) & (G.scheme == "monthly")]
        print(f"  {site:16s} {g.state.iloc[0]}  years {g.wy.nunique()}  default {100 * d0.cover.mean():4.0f}% "
              f"{d0.err.median():+5.0f}%   change {100 * d1.cover.mean():4.0f}% {d1.err.median():+5.0f}%   "
              f"gamma {gg.gamma.median():+.2f}  nugget fraction {gg.nugget_default.median():.2f}")
    print("\nPosterior median of gamma over records: "
          + "; ".join(f"{sc} quartiles {G[G.scheme == sc].gamma.quantile(.25):+.2f} "
                      f"{G[G.scheme == sc].gamma.median():+.2f} {G[G.scheme == sc].gamma.quantile(.75):+.2f}"
                      for sc in SCHEMES))


if __name__ == "__main__":
    cmd, work = sys.argv[1], Path(sys.argv[2])
    {"select": lambda: select(work), "run": lambda: run(work, int(sys.argv[3]) if len(sys.argv) > 3 else 4),
     "score": lambda: score(work)}[cmd]()
