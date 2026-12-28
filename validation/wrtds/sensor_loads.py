"""Arena C of the head-to-head (HEAD_TO_HEAD_PROTOCOL.md): annual nitrate loads against US sensor records.

Truth: USGS daily mean nitrate + nitrite (99133, mg/L as N, approved) x daily mean discharge (00060, approved),
summed by October-September water year over the days with both values, in water years with at least 300 such days
(the rule of validation section 19). Estimates are summed over the same days. Discharge gaps of up to 30 days are
filled by log-linear interpolation, because WRTDS and fgta_wq need daily flow on every day.
Grab samples are taken from the sensor record: weekly (Tuesday and Thursday, 2 replicates; sites with at least 3
complete water years) and monthly (days 5, 12, 19, 26 of the month, 4 replicates; sites with at least 9 years
between the first and last complete water year). A grab is that day's mean sensor concentration.
Methods: WRTDS and WRTDS-K (EGRET; windowY 7, windowQ 2, windowS 0.5; WRTDSKalman defaults) and fgta_wq
decompose_bands (defaults as in validation section 19: B = 200, flow and storage terms, log10 concentration).

Usage (W outside the repository; downloaded data read with python -I):
  python -I sensor_loads.py select W EXCLUDE_LIST      catalogue, download, keep sites with complete water years
  python -I sensor_loads.py run W [jobs]               all estimates
  python -I sensor_loads.py score W                    summary -> sensor_loads_output.txt
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import io  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.error  # noqa: E402
import urllib.parse  # noqa: E402
import urllib.request  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EPOCH = pd.Timestamp("1970-01-01")
END = "2025-09-30"
CFS_TO_CMS = 0.028316846592
SCHEMES = {"weekly": [1, 3], "monthly": [5, 12, 19, 26]}       # weekday (Mon = 0) / day of month
MIN_WY = {"weekly": 3, "monthly": 9}
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")
UA = {"User-Agent": "fgta-wq-research/0.1"}


def get(url: str, tries: int = 6) -> str:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code == 404:                                      # NWIS: no data for this query
                return ""
            if k == tries - 1:
                raise
        except Exception:                                          # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(5 * 2 ** k)


def rdb(txt: str) -> pd.DataFrame:
    lines = [ln for ln in txt.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 2:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)


def series(raw: pd.DataFrame, pcode: str) -> pd.Series:
    """Daily mean series of a parameter (the column with the most approved values), approved values only."""
    cols = [c for c in raw.columns if c.endswith(f"_{pcode}_00003")]
    best, nb = None, -1
    for c in cols:
        q = raw.get(c + "_cd", pd.Series("", index=raw.index)).fillna("")
        v = pd.to_numeric(raw[c], errors="coerce").where(q.str.startswith("A"))
        if v.notna().sum() > nb:
            best, nb = v, int(v.notna().sum())
    if best is None:
        return pd.Series(dtype=float)
    return pd.Series(best.to_numpy(), index=pd.to_datetime(raw.datetime))


def water_year(dates) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    return np.where(d.month >= 10, d.year + 1, d.year)


# ============================================================================ select
def select(W: Path, exclude: Path):
    W.mkdir(parents=True, exist_ok=True)
    excl = set(exclude.read_text().split())
    cat = []
    for h in range(1, 22):
        q = dict(format="rdb", huc=f"{h:02d}", parameterCd="99133", hasDataTypeCd="dv", siteType="ST",
                 siteStatus="all", outputDataTypeCd="dv")
        c = rdb(get("https://waterservices.usgs.gov/nwis/site/?" + urllib.parse.urlencode(q)))
        if len(c):
            cat.append(c[(c.parm_cd == "99133") & (c.stat_cd == "00003")])
    C = pd.concat(cat).drop_duplicates("site_no")
    C["count_nu"] = pd.to_numeric(C.count_nu, errors="coerce")
    C = C[(C.count_nu >= 3 * 365) & ~C.site_no.isin(excl)].sort_values("site_no")
    print(f"catalogue: {len(C)} stream sites with at least 3 years of daily nitrate, after excluding "
          f"{len(excl)} sites used earlier")
    (W / "raw").mkdir(exist_ok=True)
    keep = []
    for s in C.site_no:
        f = download(W, s)
        if f is None:
            continue
        d = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        info = span(d)
        if info is not None:
            keep.append(dict(site=s, **info))
    K = pd.DataFrame(keep)
    K.to_csv(W / "sites.csv", index=False)
    print(f"sites kept: {len(K)}; with the monthly design (>= 9 years): {int((K.span_years >= 9).sum())}")


def download(W: Path, s: str) -> Path | None:
    """Approved daily nitrate and discharge of one site, to water year 2025, as raw/{site}.csv.gz (kept if there)."""
    f = W / "raw" / f"{s}.csv.gz"
    if not f.exists():
        q = dict(format="rdb", sites=s, parameterCd="99133,00060", statCd="00003", startDT="1970-01-01",
                 endDT=END, siteStatus="all")
        try:
            raw = rdb(get("https://waterservices.usgs.gov/nwis/dv/?" + urllib.parse.urlencode(q)))
        except Exception as e:                                     # noqa: BLE001
            print(f"  {s}: download failed {e!r:.80}")
            return None
        if raw.empty:
            return None
        n, qq = series(raw, "99133"), series(raw, "00060")
        if n.empty or qq.empty:
            return None
        pd.DataFrame({"date": n.index.strftime("%Y-%m-%d"), "no3": n.to_numpy()}).merge(
            pd.DataFrame({"date": qq.index.strftime("%Y-%m-%d"), "q_cfs": qq.to_numpy()}), on="date",
            how="outer").sort_values("date").to_csv(f, index=False)
    return f


MIN_DAYS = 300            # days with both values for a water year to be scored (validation section 19)
MAX_FILL = 30             # longest discharge gap filled (log-linear interpolation), days


def filled_q(q: pd.Series) -> pd.Series:
    """Daily discharge with gaps of up to MAX_FILL days filled by log-linear interpolation (longer gaps stay)."""
    lq = np.log(q.where(q > 0))
    gap = lq.isna()
    run = (gap != gap.shift()).cumsum()
    size = gap.groupby(run).transform("sum")
    f = lq.interpolate(limit_area="inside")
    return np.exp(f.where(~gap | (size <= MAX_FILL)))


def span(d: pd.DataFrame) -> dict | None:
    """Scored water years (at least MIN_DAYS days with nitrate > 0 and discharge > 0), and the longest stretch of
    daily discharge (gaps of up to MAX_FILL days filled) that holds at least 3 of them."""
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    d = d.reindex(full)
    okc = (d.q_cfs > 0) & (d.no3 > 0)
    wy = water_year(d.index)
    comp = [int(y) for y, n in okc.groupby(wy).sum().items() if n >= MIN_DAYS]
    if len(comp) < 3:
        return None
    okq = filled_q(d.q_cfs).notna()
    run_id = (~okq).cumsum()
    best = None
    for rid, g in okq[okq].groupby(run_id[okq]):
        s0, s1 = g.index.min(), g.index.max()
        cy = [y for y in comp if pd.Timestamp(f"{y - 1}-10-01") >= s0 and pd.Timestamp(f"{y}-09-30") <= s1]
        if len(cy) >= 3 and (best is None or len(cy) > len(best[2])):
            best = (s0, s1, cy)
    if best is None:
        return None
    s0, s1, cy = best
    a, b = pd.Timestamp(f"{cy[0] - 1}-10-01"), pd.Timestamp(f"{cy[-1]}-09-30")
    return dict(flow_start=s0.strftime("%Y-%m-%d"), start=a.strftime("%Y-%m-%d"), end=b.strftime("%Y-%m-%d"),
                complete_wy=" ".join(map(str, cy)), n_complete=len(cy), span_years=cy[-1] - cy[0] + 1)


# ============================================================================ run
def load_site(W: Path, s: dict):
    d = pd.read_csv(W / "raw" / f"{s['site']}.csv.gz", parse_dates=["date"]).set_index("date")
    a, b = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
    f0 = max(pd.Timestamp(s["flow_start"]), a - pd.DateOffset(years=10))
    q = filled_q(d.q_cfs.reindex(pd.date_range(f0, b, freq="D")))
    return d, a, b, q


def grabs(d: pd.DataFrame, a, b, scheme: str, k: int) -> pd.DataFrame:
    days = pd.date_range(a, b, freq="D")
    sel = days[days.day == k] if scheme == "monthly" else days[days.weekday == k]
    g = d.reindex(sel)
    g = g[(g.no3 > 0) & (g.q_cfs > 0)]
    return pd.DataFrame({"date": g.index, "value": g.no3.to_numpy()})


def prepare(W: Path, s: dict, scheme: str, k: int) -> dict:
    """The grabs of one run, the measured daily load and the scored days (shared by every method)."""
    d, a, b, q = load_site(W, s)
    g = grabs(d, a, b, scheme, k)
    comp = [int(y) for y in s["complete_wy"].split()]
    win = pd.date_range(a, b, freq="D")
    dw = d.reindex(win)
    truth = (dw.no3 * dw.q_cfs * CFS_TO_CMS * 86.4)                   # kg/day
    obs = ((dw.no3 > 0) & (dw.q_cfs > 0)).to_numpy()                  # days with both measured values
    return dict(name=f"{s['site']}_{scheme}_{k}", q=q, g=g, comp=comp, win=win, truth=truth, obs=obs,
                wy=water_year(win))


def check_grabs(P: dict):
    if len(P["g"]) <= 100:
        raise ValueError(f"{len(P['g'])} grabs: WRTDS needs more than 100")


def wrtds_part(W: Path, P: dict) -> pd.DataFrame:
    """Daily flux from WRTDS and WRTDS-K (one EGRET fit, head_to_head.R loads) on the run's days."""
    name, g, q, win = P["name"], P["g"], P["q"], P["win"]
    rd = W / "tmp" / name
    rd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": win.strftime("%Y-%m-%d"), "q_cfs": q.reindex(win).to_numpy()}).to_csv(
        rd / "daily.csv", index=False)
    pd.DataFrame({"date": g.date.dt.strftime("%Y-%m-%d"), "value": g.value, "censored": 0}).to_csv(
        rd / "sample.csv", index=False)
    with open(rd / "r.log", "w") as fl:
        # WRTDS-K's Monte Carlo seed: fixed per run (the documented run left it unseeded, EGRET's default)
        kseed = str(zlib.crc32(f"wrtdsk {name}".encode()) % 100000)
        code = subprocess.run([RSCRIPT, str(HERE / "head_to_head.R"), "loads", str(rd / "daily.csv"),
                               str(rd / "sample.csv"), "2", str(rd / "flux.csv"), kseed], stdout=fl,
                              stderr=subprocess.STDOUT).returncode
    if code != 0:
        raise RuntimeError(f"R exit {code}: " + (rd / "r.log").read_text()[-200:])
    return pd.read_csv(rd / "flux.csv", parse_dates=["date"]).set_index("date").reindex(win)


def fgta_part(P: dict):
    """Daily load draws from fgta_wq decompose_bands on the run's days, and the fitted beta."""
    import fgta_wq as fw
    name, g, q, win = P["name"], P["g"], P["q"], P["win"]
    qq = q.to_numpy(float)
    full = ((q.index - EPOCH).days).to_numpy()
    t = ((g.date - EPOCH).dt.days).to_numpy()
    y = np.log10(g.value.to_numpy(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(full, qq * CFS_TO_CMS, t, taus=(90.0, 1095.0))
        sel = (F["day"] >= full[0]) & (F["day"] <= full[-1])
        daily = {"day": F["day"][sel], "flow": F["flow_daily"][sel], "sponge": F["sponge_daily"][sel]}
        qgrid = np.interp(daily["day"], full, qq * CFS_TO_CMS)
        r = fw.decompose_bands(t.astype(float), y, {"flow": F["flow"], "sponge": F["sponge"]}, daily, B=200,
                               rng=zlib.crc32(f"sensor {name}".encode()), q=qgrid, log_base=10.0,
                               load_factor=86.4, keep_draws=True)
    L = pd.DataFrame(np.asarray(r.draws["load"], float), index=EPOCH + pd.to_timedelta(daily["day"], unit="D"))
    return L.reindex(win), float(r.fit.beta)


def units(P: dict, fx: pd.DataFrame | None = None, L: pd.DataFrame | None = None) -> list[dict]:
    """Water-year sums over the days with both measured values: the truth and each method given."""
    out = []
    for yv in P["comp"]:
        m = (P["wy"] == yv) & P["obs"]
        u = dict(wy=yv, days=int(m.sum()), truth=float(P["truth"][m].sum()))
        if fx is not None:
            u.update(wrtds=float(fx.flux_wrtds[m].sum()), wrtdsk=float(fx.flux_k[m].sum()))
        if L is not None:
            lo, med, hi = np.quantile(L[m].sum(axis=0).to_numpy(), [0.05, 0.5, 0.95])
            u.update(fgta=float(med), lo=float(lo), hi=float(hi))
        out.append(u)
    return out


def run_one(args):
    W, s, scheme, k = args
    name = f"{s['site']}_{scheme}_{k}"
    fo = W / "runs" / f"{name}.json"
    if fo.exists():
        return
    res = dict(site=s["site"], scheme=scheme, rep=k)
    try:
        P = prepare(W, s, scheme, k)
        res["n"] = len(P["g"])
        check_grabs(P)
        fx = wrtds_part(W, P)
        L, beta = fgta_part(P)
        res["units"] = units(P, fx, L)
        res["beta"] = beta
    except Exception as e:                                         # noqa: BLE001
        res["error"] = repr(e)[:300]
    fo.write_text(json.dumps(res))


def jobs(S: pd.DataFrame) -> list:
    """(site row, scheme, replicate) of every run."""
    job = []
    for s in S.to_dict("records"):
        for scheme, reps in SCHEMES.items():
            if s["span_years"] < MIN_WY[scheme] or (scheme == "weekly" and s["n_complete"] < MIN_WY["weekly"]):
                continue
            job += [(s, scheme, k) for k in reps]
    return job


def run(W: Path, jobs: int = 4):
    S = pd.read_csv(W / "sites.csv", dtype={"site": str})
    (W / "runs").mkdir(exist_ok=True)
    job = [(W, s, scheme, k) for s, scheme, k in jobs(S)]
    print(f"runs: {len(job)}", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(run_one, job, chunksize=1))


# ============================================================================ score
def score(W: Path):
    print(__doc__.split("Usage")[0].strip())
    S = pd.read_csv(W / "sites.csv", dtype={"site": str})
    rows, errs = [], []
    for f in sorted((W / "runs").glob("*.json")):
        j = json.loads(f.read_text())
        if "error" in j:
            errs.append(j)
            continue
        for u in j["units"]:
            rows.append(dict(site=j["site"], scheme=j["scheme"], rep=j["rep"], **u))
    X = pd.DataFrame(rows)
    X.to_csv(HERE / "sensor_loads_rows.csv", index=False)
    print(f"\nSites: {len(S)} (monthly design: {int((S.span_years >= 9).sum())}); complete water years per site median "
          f"{S.n_complete.median():.0f}")
    print(f"Runs failed in any method (dropped for all): {len(errs)}"
          + (": " + "; ".join(sorted({e['error'][:60] for e in errs})[:4]) if errs else ""))
    for m in ("wrtds", "wrtdsk", "fgta"):
        X[f"e_{m}"] = 100 * (X[m] / X.truth - 1)
    used = W / "used_before.txt"
    sets = [("all sites (primary)", X)]
    if used.exists():
        ub = set(used.read_text().split())
        sets.append((f"without the {len(ub & set(X.site))} sites used in earlier trend tests (sensitivity)",
                     X[~X.site.isin(ub)]))
    for lab_set, XX in sets:
        print(f"\n##### {lab_set}")
        _score_set(XX)


def _score_set(X: pd.DataFrame):
    rng = np.random.default_rng(1)
    for scheme in SCHEMES:
        x = X[X.scheme == scheme]
        if x.empty:
            continue
        print(f"\n=== {scheme} grabs: {x.site.nunique()} sites, {len(x)} site-years x replicates")
        print(f"  {'method':10s} {'median error':>13s} {'median |error|':>15s} {'mean |error|':>13s}")
        for m, lab in (("wrtds", "WRTDS"), ("wrtdsk", "WRTDS-K"), ("fgta", "fgta_wq")):
            e = x[f"e_{m}"]
            print(f"  {lab:10s} {e.median():+12.1f}% {e.abs().median():14.1f}% {e.abs().mean():12.1f}%")
        cov = ((x.truth >= x.lo) & (x.truth <= x.hi)).mean()
        print(f"  fgta_wq 90% band covers the true annual load: {100 * cov:.0f}% (above the band "
              f"{100 * (x.truth > x.hi).mean():.0f}%, below {100 * (x.truth < x.lo).mean():.0f}%)")
        sites = x.site.unique()
        for ref, lab in (("wrtdsk", "WRTDS-K"), ("wrtds", "WRTDS")):
            ratio = x.e_fgta.abs().median() / x[f"e_{ref}"].abs().median()
            bs = []
            for _ in range(2000):
                take = pd.concat([x[x.site == s_] for s_ in rng.choice(sites, len(sites))])
                bs.append(take.e_fgta.abs().median() / take[f"e_{ref}"].abs().median())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            verdict = ("as accurate" if lo >= 0.9 and hi <= 1.1 else "more accurate" if hi < 0.9
                       else "less accurate" if lo > 1.1 else "not resolved")
            print(f"  median |error| ratio fgta_wq / {lab}: {ratio:.2f} (95% interval resampling sites "
                  f"{lo:.2f}-{hi:.2f}): {verdict}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "run":
        run(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "score":
        score(Path(sys.argv[2]))
