"""fgta_wq against WRTDS and the WRTDS bootstrap test: arenas A and B (HEAD_TO_HEAD_PROTOCOL.md).

Arena A: 120 fresh templates x 5 noise generators x 3 draws of records with no trend.
Arena B: the 120 real records with known changes added (3 shapes x 2 signs), plus the originals.
Each dataset is tested by WRTDS (EGRET runPairs + EGRETci runPairsBoot, head_to_head.R) and by fgta_wq
(site_report: flow-adjusted and flow- and storage-adjusted trend tests).

Usage (W = a work directory outside the repository; downloaded data are read with python -I):
  python -I head_to_head.py templates INFO.csv DATADIR FLOWCACHE DEVLIST W BOOTOUT  draw the 120 templates
  python -I head_to_head.py truth W [jobs]                                    WRTDS fit of each real record
  python -I head_to_head.py make W FLOWCACHE                                  write the arena A and B datasets
  python -I head_to_head.py run W FLOWCACHE [jobs [shard nshard [wrtds-only]]]  fgta_wq, then WRTDS (one shard)
On another machine, from the committed template list (head_to_head_templates.csv):
  python -I head_to_head.py fetch head_to_head_templates.csv DATADIR FLOWCACHE  release samples + NWIS discharge
  python -I head_to_head.py rebuild head_to_head_templates.csv DATADIR FLOWCACHE W, then truth and make
  python -I head_to_head.py checksum W                                        must match the first machine
  python -I head_to_head.py score W                                           summary -> head_to_head_output.txt
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "usgs"))

EPOCH = pd.Timestamp("1970-01-01")
WIN0, WIN1 = pd.Timestamp("1992-10-01"), pd.Timestamp("2012-09-30")
LEAD0 = pd.Timestamp("1982-10-01")
FLOW_FILE = "dv_{g}_1960-10-01_2012-09-30.csv.gz"
CFS_TO_CMS = 0.028316846592
LN10 = np.log(10.0)
N_TEMPLATES = 120
SEED = 20261224
GENS = ["G1", "G2", "G3", "G4", "G5"]
DRAWS = 3
SHAPES = ["linear", "step", "late"]
TARGET = np.log(1.4)                       # target change (natural log), both signs
RHO_AR1 = 0.9
B_FGTA = 499
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")


def crc(s: str) -> int:
    return zlib.crc32(s.encode()) & 0x7FFFFFFF


def day(ts):
    """Days since 1970-01-01: a Series for a collection of dates, an int for one date."""
    if isinstance(ts, (pd.Series, pd.Index, np.ndarray, list)):
        return (pd.to_datetime(pd.Series(ts)) - EPOCH).dt.days
    return (pd.Timestamp(ts) - EPOCH).days


def daily_flow(cache: Path, gauge: str) -> pd.DataFrame | None:
    f = cache / FLOW_FILE.format(g=gauge)
    if not f.exists():
        return None
    q = pd.read_csv(f)
    if q.empty:
        return None
    q["date"] = pd.to_datetime(q.date)
    return q


# ============================================================================ templates
def templates(info: Path, datadir: Path, cache: Path, devlist: Path, W: Path, bootout: Path):
    import national_trends as nt
    W.mkdir(parents=True, exist_ok=True)
    dev = set(devlist.read_text().split())
    I = pd.read_csv(info, dtype=str)
    # records the USGS accepted for its 1992-2012 period (its coverage screening: quarterly samples in the first and
    # last 2 years and in 70% of years)
    b = nt.records(bootout)
    b = b[b.yearStart.isin([1992, 1993]) & b.yearEnd.isin([2011, 2012])]
    ok = set(zip(b.Site_no, b.param_nm))
    rows = []
    for r in I.itertuples():
        gauge = nt.gauge_id(r.Gage_number)
        if gauge in dev or r.Site_no.split("_")[0] in dev or (r.Site_no, r.paramShortName) not in ok:
            continue
        d = nt.load_samples(datadir, r.Site_no, r.paramShortName, 1993, 2012)
        if d is None:
            continue
        n, nc = len(d), int(d.cens.sum())
        if n <= 100 or n - nc < 50 or nc / n > 0.40 or n > 2300:
            continue
        q = daily_flow(cache, gauge)
        if q is None:
            continue
        span = q[(q.date >= LEAD0) & (q.date <= WIN1)]
        if len(span) != (WIN1 - LEAD0).days + 1 or not (span.q > 0).all():
            continue
        dates = EPOCH + pd.to_timedelta(d.day, unit="D")
        if not dates.isin(span.date).all():
            continue
        rows.append(dict(site=r.Site_no, param=r.paramShortName, gauge=gauge, windowQ=r.windowQ, n=n,
                         cens_frac=nc / n))
    E = pd.DataFrame(rows)
    print(f"eligible records: {len(E)} at {E.gauge.nunique()} gauges")
    cnt = E.groupby("param").gauge.nunique()
    alloc = np.maximum(2, np.round(N_TEMPLATES * cnt / cnt.sum())).astype(int)
    while alloc.sum() > N_TEMPLATES:
        alloc[alloc.idxmax()] -= 1
    while alloc.sum() < N_TEMPLATES:
        alloc[(cnt - alloc).idxmax()] += 1
    rng = np.random.default_rng(SEED)
    used, pick = set(), []
    for param in cnt.sort_values(kind="stable").index:          # rarest constituents choose first
        cand = E[E.param == param].reset_index(drop=True)
        k = 0
        for i in rng.permutation(len(cand)):
            if k == alloc[param]:
                break
            if cand.gauge[i] in used:
                continue
            used.add(cand.gauge[i])
            pick.append(cand.iloc[i])
            k += 1
        if k < alloc[param]:
            print(f"  {param}: only {k} of {alloc[param]}")
    T = pd.DataFrame(pick).reset_index(drop=True)
    T.insert(0, "tid", [f"T{k:03d}" for k in range(len(T))])
    T.to_csv(W / "templates.csv", index=False)
    print(f"templates: {len(T)}")
    print(T.groupby("param").size().to_string())
    write_rec(W, T, datadir, cache)


def write_rec(W: Path, T: pd.DataFrame, datadir: Path, cache: Path):
    """rec/{tid}/real.csv (the samples of water years 1993-2012) and rec/{tid}/daily.csv (daily discharge)."""
    import national_trends as nt
    for t in T.itertuples():
        rd = W / "rec" / t.tid
        rd.mkdir(parents=True, exist_ok=True)
        d = nt.load_samples(datadir, t.site, t.param, 1993, 2012)
        pd.DataFrame(dict(date=(EPOCH + pd.to_timedelta(d.day, unit="D")).dt.strftime("%Y-%m-%d"),
                          value=10 ** d.y, censored=d.cens.astype(int))).to_csv(rd / "real.csv", index=False)
        q = daily_flow(cache, t.gauge)
        q = q[(q.date >= WIN0) & (q.date <= WIN1)]
        pd.DataFrame(dict(date=q.date.dt.strftime("%Y-%m-%d"), q_cfs=q.q)).to_csv(rd / "daily.csv", index=False)


SB_INPUT = "https://www.sciencebase.gov/catalog/item/582c7406e4b04d580bd377e2?format=json"   # De Cicco et al. 2017
SAMPLE_ZIP_BYTES = 188294590


def fetch(templates_csv: Path, datadir: Path, cache: Path):
    """Rebuild the inputs on another machine: the release's Sample files for the template records (De Cicco et al.
    2017, ScienceBase) and NWIS daily discharge for the template gauges."""
    import urllib.request
    import zipfile
    import usgs_data as ud
    T = pd.read_csv(templates_csv, dtype=str)
    datadir.mkdir(parents=True, exist_ok=True)
    z = datadir / "Sample.zip"
    if not z.exists() or z.stat().st_size != SAMPLE_ZIP_BYTES:
        item = json.loads(ud._get(SB_INPUT))                  # retries with backoff
        url = [f["url"] for f in item["files"] if f["name"] == "Sample.zip"][0]
        for k in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "fgta-wq-research/0.1"})
                with urllib.request.urlopen(req, timeout=600) as r, open(z, "wb") as fo:
                    while chunk := r.read(1 << 20):
                        fo.write(chunk)
                break
            except OSError as e:
                print(f"Sample.zip download attempt {k + 1} failed: {e!r}", flush=True)
                if k == 3:
                    raise
                import time
                time.sleep(30 * 2 ** k)
    assert z.stat().st_size == SAMPLE_ZIP_BYTES, "Sample.zip is not the release file"
    want = {f"Sample/{t.param}_{t.site}_Sample.csv" for t in T.itertuples()}
    with zipfile.ZipFile(z) as zf:
        for n in sorted(want):
            (datadir / n).parent.mkdir(parents=True, exist_ok=True)
            (datadir / n).write_bytes(zf.read(n))
    import national_trends as nt
    for g in sorted(set(T.gauge)):
        ud.fetch_daily_q(g, nt.FLOW_START, nt.FLOW_END, cache)
    print(f"fetched: {len(want)} sample files, {T.gauge.nunique()} gauges")


def rebuild(templates_csv: Path, datadir: Path, cache: Path, W: Path):
    """The template records from the committed template list (templates as drawn by `templates`)."""
    W.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(templates_csv, dtype=str)
    T.to_csv(W / "templates.csv", index=False)
    write_rec(W, T, datadir, cache)
    print(f"records written: {len(T)}")


def checksum(W: Path):
    """SHA-256 of each template's WRTDS fit and datasets, and of all of them: two machines that print the same
    totals hold the same datasets."""
    import hashlib
    T = pd.read_csv(W / "templates.csv", dtype=str)
    D = pd.read_csv(W / "datasets.csv", dtype={"tid": str})
    tot = hashlib.sha256()
    for t in T.tid:
        h = hashlib.sha256()
        for f in [W / "truth" / f"{t}.csv"] + [W / "ds" / f"{n}.csv" for n in sorted(D.name[D.tid == t])]:
            h.update(f.read_bytes())
        tot.update(h.digest())
        print(t, h.hexdigest()[:12])
    print("total", tot.hexdigest())


def _r(args):
    cmd, log = args
    with open(log, "w") as fo:
        return subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT).returncode


def truth(W: Path, jobs: int = 4):
    T = pd.read_csv(W / "templates.csv", dtype=str)
    (W / "truth").mkdir(exist_ok=True)
    todo = []
    for t in T.itertuples():
        if (W / "truth" / f"{t.tid}.json").exists():
            continue
        rd = W / "rec" / t.tid
        todo.append(([RSCRIPT, str(HERE / "head_to_head.R"), "truth", str(rd / "daily.csv"), str(rd / "real.csv"),
                      t.windowQ, str(W / "truth" / f"{t.tid}.csv"), str(W / "truth" / f"{t.tid}.json")],
                     str(W / "truth" / f"{t.tid}.log")))
    with ProcessPoolExecutor(jobs) as ex:
        codes = list(ex.map(_r, todo))
    print(f"truth fits: {len(todo)}, failed: {sum(c != 0 for c in codes)}")


# ============================================================================ datasets
def record(W: Path, tid: str):
    r = pd.read_csv(W / "rec" / tid / "real.csv")
    r["date"] = pd.to_datetime(r.date)
    t = day(r.date).to_numpy()
    y = np.log10(r.value.to_numpy(float))
    c = r.censored.to_numpy(bool)
    return r, t, y, c


def flow_design(t, cache, gauge):
    """log10 Q on the sample days and the plain flow-adjusted design (level, annual harmonic, log Q, log Q^2)."""
    q = daily_flow(cache, gauge)
    qd = dict(zip(day(q.date).to_numpy(), q.q.to_numpy(float)))
    lq = np.log10([qd[k] for k in t])
    lq = lq - lq.mean()
    w = 2 * np.pi * t / 365.25
    return np.column_stack([np.ones_like(lq), np.sin(w), np.cos(w), lq, lq ** 2])


def g3_cov(t, y, X0):
    import fgta_wq as fw
    from fgta_wq.covariance import cov_matrix, lag_matrix
    nm = fw.NoiseModel.from_record(t, y, X0)
    a, nug = nm.scales()
    C = a * cov_matrix(nm.beta, lag_matrix(t.astype(float))) + nug * np.eye(len(t))
    return C * LN10 ** 2, dict(beta=nm.beta, white_share=nm.white_share, sd_year=nm.sd_year)


def chol(C):
    return np.linalg.cholesky(C + 1e-12 * np.eye(len(C)) * np.trace(C) / len(C))


def g4_noise(dates: pd.Series, resid: np.ndarray, rng) -> np.ndarray:
    """The record's own WRTDS residuals, resampled in 4 blocks of 5 water years (with replacement)."""
    wy = dates.dt.year + (dates.dt.month >= 10)
    blk = ((wy - 1993) // 5).clip(0, 3).to_numpy()
    tt = day(dates).to_numpy()
    out = np.empty(len(tt))
    for k in range(4):
        j = int(rng.integers(0, 4))
        m_out, m_src = blk == k, blk == j
        if not m_out.any():
            continue
        if not m_src.any():
            j, m_src = k, blk == k
        shifted = (dates[m_out] + pd.DateOffset(years=5 * (j - k)))
        ts = day(shifted).to_numpy()
        src_t, src_r = tt[m_src], resid[m_src]
        out[m_out] = src_r[np.abs(ts[:, None] - src_t[None, :]).argmin(axis=1)]
    return out


def shape_fn(shape: str, sign: int, days_all: np.ndarray) -> np.ndarray:
    """Injected change (natural log) on the given days, scaled so the water-year mean changes by sign*TARGET
    from water year 1993 to 2012."""
    t0, t1 = day(WIN0), day(WIN1)
    grid = np.arange(t0, t1 + 1)
    u = (grid - t0) / (t1 - t0)
    if shape == "linear":
        g = u
    elif shape == "step":
        g = (grid >= day(pd.Timestamp("2002-10-01"))).astype(float)
    else:
        g = np.clip((u - 2 / 3) * 3, 0, 1)
    first = grid < day(pd.Timestamp("1993-10-01"))
    last = grid >= day(pd.Timestamp("2011-10-01"))
    D = g[last].mean() - g[first].mean()
    g = g * sign * TARGET / D
    return np.interp(days_all, grid, g)


def make(W: Path, cache: Path):
    import fgta_wq as fw
    T = pd.read_csv(W / "templates.csv", dtype=str)
    (W / "ds").mkdir(exist_ok=True)
    tr = {t: json.loads((W / "truth" / f"{t}.json").read_text()) for t in T.tid
          if (W / "truth" / f"{t}.json").exists()}
    missing = [t for t in T.tid if t not in tr]
    if missing:
        print(f"WRTDS truth fit failed for {len(missing)} templates: {missing}; they are left out of both methods")
    dslope = np.median([abs(v["slope_last"] - v["slope_first"]) for v in tr.values()])
    print(f"G5 rotation: median |change in C-Q slope| 1993->2012 = {dslope:.3f} (ln C per ln Q)")
    man, noise_info = [], {}
    for t in T.itertuples():
        if t.tid not in tr:
            continue
        r, td, y, c = record(W, t.tid)
        S = pd.read_csv(W / "truth" / f"{t.tid}.csv")
        S["date"] = pd.to_datetime(S.date)
        assert (S.date.to_numpy() == r.date.to_numpy()).all(), t.tid
        ymid, resid, logq = S.yhat_mid.to_numpy(), S.resid.to_numpy(), S.logq.to_numpy()
        sd = float(np.std(resid, ddof=1))
        dl = fw.default_limits(td, y, c)                         # log10; -inf when the record has no censoring
        X0 = flow_design(td, cache, t.gauge)
        C3, info3 = g3_cov(td, y, X0)
        L3 = chol(C3)
        lag = np.abs(td[:, None] - td[None, :])
        L2 = chol(sd ** 2 * RHO_AR1 ** lag)
        noise_info[t.tid] = dict(sd_resid=sd, **info3)
        dq = pd.read_csv(W / "rec" / t.tid / "daily.csv")
        dq["date"] = pd.to_datetime(dq.date)
        dq["doy"] = dq.date.dt.dayofyear.clip(upper=365)
        mdoy = np.log(dq.q_cfs * CFS_TO_CMS).groupby(dq.doy).mean()
        m_s = mdoy.reindex(r.date.dt.dayofyear.clip(upper=365)).to_numpy()
        u = (td - day(WIN0)) / (day(WIN1) - day(WIN0))
        rot = dslope * (u - 0.5) * (logq - m_s)
        for gen in GENS:
            for k in range(DRAWS):
                name = f"A_{gen}_{t.tid}_{k}"
                seed = crc(f"h2h A {gen} {t.tid} {k}")
                rng = np.random.default_rng(seed)
                z = rng.standard_normal(len(td))
                if gen == "G1":
                    e, mu = sd * z, ymid
                elif gen == "G2":
                    e, mu = L2 @ z, ymid
                elif gen == "G3":
                    e, mu = L3 @ z, ymid
                elif gen == "G4":
                    e, mu = g4_noise(r.date, resid, rng), ymid
                else:
                    e, mu = L3 @ z, ymid + rot
                y10 = (mu + e) / LN10
                cc = y10 < dl
                y10 = np.where(cc, dl, y10)
                pd.DataFrame(dict(date=r.date.dt.strftime("%Y-%m-%d"), value=10 ** y10, censored=cc.astype(int))
                             ).to_csv(W / "ds" / f"{name}.csv", index=False)
                man.append(dict(name=name, tid=t.tid, arena="A", kind=gen, sign=0, draw=k, seed=seed, target=0.0))
        name = f"B_orig_{t.tid}"
        r[["value", "censored"]].assign(date=r.date.dt.strftime("%Y-%m-%d"))[["date", "value", "censored"]].to_csv(
            W / "ds" / f"{name}.csv", index=False)
        man.append(dict(name=name, tid=t.tid, arena="B", kind="orig", sign=0, draw=0,
                        seed=crc(f"h2h B {t.tid}"), target=0.0))
        for shape in SHAPES:
            for sign in (1, -1):
                f = shape_fn(shape, sign, td) / LN10
                y2 = np.where(c, y, y + f)                       # "< limit" stays "< limit" (section 14)
                c2 = c | (y2 < dl)
                y2 = np.where(c2, np.maximum(dl, np.where(c, y, -np.inf)), y2)
                name = f"B_{shape}_{'p' if sign > 0 else 'm'}_{t.tid}"
                pd.DataFrame(dict(date=r.date.dt.strftime("%Y-%m-%d"), value=10 ** y2, censored=c2.astype(int))
                             ).to_csv(W / "ds" / f"{name}.csv", index=False)
                # same seed as the original record, so that the difference of the two runs is the change's effect
                man.append(dict(name=name, tid=t.tid, arena="B", kind=shape, sign=sign, draw=0,
                                seed=crc(f"h2h B {t.tid}"), target=sign * TARGET))
    pd.DataFrame(man).to_csv(W / "datasets.csv", index=False)
    (W / "noise_info.json").write_text(json.dumps(dict(g5_rotation=dslope, templates=noise_info)))
    print(f"datasets: {len(man)}")


# ============================================================================ running
def fgta_one(args):
    name, tid, gauge, seed, W, cache = args
    fo = W / "out_fgta" / f"{name}.json"
    if fo.exists():
        return
    import warnings
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    res = dict(name=name)
    try:
        d = pd.read_csv(W / "ds" / f"{name}.csv")
        t = day(pd.to_datetime(d.date)).to_numpy()
        y = np.log10(d.value.to_numpy(float))
        c = d.censored.to_numpy(bool)
        _, _, y0, c0 = record(W, tid)
        dl = fw.default_limits(t, y0, c0)                        # the real record's limits
        q = daily_flow(cache, gauge)
        q = q[(q.date >= LEAD0) & (q.date <= WIN1)]
        rep = fw.site_report(t, y, day(q.date).to_numpy(), q.q.to_numpy(float),
                             censored=c if c.any() else None, dl=dl if c.any() else None, B=B_FGTA, steps=False,
                             flow_normalised=False, memory=False, washout=False, rng=seed)
        res["beta"] = float(rep.beta.beta)
        res["errors"] = rep.errors
        res["aware"] = bool(rep.censoring_aware)
        for k, tt in rep.trends.items():
            res[k] = dict(est=float(tt.estimate), p=float(tt.p_boot), p_increase=float(tt.p_increase),
                          C=float(tt.p_direction))
    except Exception as e:                                       # noqa: BLE001
        res["error"] = repr(e)[:300]
    fo.write_text(json.dumps(res))


def wrtds_one(args):
    name, tid, wq, seed, W = args
    fo = W / "out_wrtds" / f"{name}.json"
    if fo.exists():
        return
    rd = W / "rec" / tid
    nboot = [os.environ["H2H_NBOOT"]] if os.environ.get("H2H_NBOOT") else []      # smoke tests only; default 100
    code = _r(([RSCRIPT, str(HERE / "head_to_head.R"), "test", str(rd / "daily.csv"), str(W / "ds" / f"{name}.csv"),
                str(wq), str(seed % 100000), str(fo)] + nboot, str(W / "logs" / f"{name}.log")))
    if code != 0 and not fo.exists():
        # a failure is recorded as a result only on the third attempt, so that an environment failure (a restarted
        # container) does not count as a WRTDS failure
        fe = W / "logs" / f"{name}.fails"
        k = int(fe.read_text()) + 1 if fe.exists() else 1
        fe.write_text(str(k))
        if k >= 3:
            fo.write_text(json.dumps(dict(name=name, error=f"R exit {code} three times; see logs/{name}.log")))


def _order(D: pd.DataFrame) -> pd.DataFrame:
    """Round robin: first draw of arena A, then arena B, then the other draws, so that a partial run is balanced."""
    pri = np.where(D.arena == "B", 1, np.where(D.draw == 0, 0, 1 + D.draw))
    return D.assign(_p=pri).sort_values(["_p", "tid", "name"], kind="stable")


def run(W: Path, cache: Path, jobs: int = 4, shard: int = 0, nshard: int = 1, wrtds_only: bool = False):
    """fgta_wq on every dataset, then WRTDS on the datasets of this shard: the templates whose number is shard
    modulo nshard. The WRTDS bootstrap is slow, so the shards run on separate machines."""
    T = pd.read_csv(W / "templates.csv", dtype=str).set_index("tid")
    D = _order(pd.read_csv(W / "datasets.csv", dtype={"tid": str}))
    if wrtds_only:
        D = D.iloc[:0]
    for sub in ("out_fgta", "out_wrtds", "logs"):
        (W / sub).mkdir(exist_ok=True)
    fj = [(n, t, T.gauge[t], int(s), W, cache) for n, t, s in zip(D.name, D.tid, D.seed)
          if not (W / "out_fgta" / f"{n}.json").exists()]
    print(f"fgta_wq runs to do: {len(fj)}", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(fgta_one, fj, chunksize=1)):
            if i % 200 == 0:
                print("fgta", i, flush=True)
    D = _order(pd.read_csv(W / "datasets.csv", dtype={"tid": str}))
    D = D[D.tid.str[1:].astype(int) % nshard == shard]
    wj = [(n, t, T.windowQ[t], int(s), W) for n, t, s in zip(D.name, D.tid, D.seed)
          if not (W / "out_wrtds" / f"{n}.json").exists()]
    print(f"WRTDS runs to do: {len(wj)}", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(wrtds_one, wj, chunksize=1)):
            if i % 50 == 0:
                print("wrtds", i, flush=True)
    print("run complete", flush=True)


# ============================================================================ scoring
CATS = ["highly likely", "very likely", "likely", "as likely as not"]


def boot_ci(x: np.ndarray, groups: np.ndarray, stat, B: int = 2000, seed: int = 1):
    """95% interval resampling templates (groups)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(B):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(stat(take))
    return np.percentile(vals, [2.5, 97.5])


def load(W: Path) -> pd.DataFrame:
    D = pd.read_csv(W / "datasets.csv", dtype={"tid": str})
    rows = []
    for r in D.itertuples():
        f = json.loads((W / "out_fgta" / f"{r.name}.json").read_text())
        w = json.loads((W / "out_wrtds" / f"{r.name}.json").read_text())
        row = r._asdict()
        row.pop("Index")
        row["fgta_error"] = f.get("error", "")
        row["wrtds_error"] = w.get("error", "")
        for m in ("flow", "sponge"):
            t = f.get(m) or {}
            for k in ("est", "p", "p_increase", "C"):
                row[f"{m}_{k}"] = t.get(k, np.nan)
        row["beta"] = f.get("beta", np.nan)
        row["w_p"] = w.get("pValC", np.nan)
        row["w_logchange"] = w.get("logchange", np.nan)
        row["w_up"] = w.get("likeCUp", np.nan)
        row["w_C"] = max(w.get("likeCUp", np.nan), w.get("likeCDown", np.nan)) if "likeCUp" in w else np.nan
        row["w_seconds"] = w.get("seconds", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def score(W: Path):
    print(__doc__.split("Usage")[0].strip())
    X = load(W)
    X.to_csv(HERE / "head_to_head_rows.csv", index=False)
    T = pd.read_csv(W / "templates.csv", dtype=str)
    ni = json.loads((W / "noise_info.json").read_text())
    print(f"\nTemplates: {len(T)} ({T.param.nunique()} constituents, {T.gauge.nunique()} gauges); "
          f"samples per record median {pd.to_numeric(T.n).median():.0f}; with non-detects "
          f"{100 * (pd.to_numeric(T.cens_frac) > 0).mean():.0f}%")
    print(f"G5 rotation (median change in C-Q slope, 1993 to 2012): {ni['g5_rotation']:.3f}")
    bad = X[(X.fgta_error != "") | (X.wrtds_error != "") | X.flow_p.isna() | X.w_p.isna()]
    print(f"Datasets: {len(X)}; failed in either method (dropped for both): {len(bad)}"
          + (f" (fgta_wq {int((X.fgta_error != '').sum())}, WRTDS {int((X.wrtds_error != '').sum())})"
             if len(bad) else ""))
    X = X.drop(bad.index)
    # ---------------------------------------------------------------- arena A
    A = X[X.arena == "A"]
    print("\n=== Arena A: no trend. Rejection rate (95% interval resampling templates); calibrated = 3.5-6.5% at 0.05")
    tests = [("WRTDS bootstrap", "w_p", "w_C"), ("fgta_wq flow-adjusted", "flow_p", "flow_C"),
             ("fgta_wq flow and storage", "sponge_p", "sponge_C")]
    hdr = f"{'':5s} {'test':26s} {'n':>4s} {'alpha 0.05':>20s} {'alpha 0.10':>20s} {'highly likely':>14s}  p quantiles 5/10/50%"
    print(hdr)
    for g in GENS:
        a = A[A.kind == g]
        for lab, pc, cc in tests:
            p = a[pc].to_numpy()
            grp = a.tid.to_numpy()
            r05 = np.mean(p < 0.05)
            ci05 = boot_ci(p, grp, lambda i: np.mean(p[i] < 0.05))
            r10 = np.mean(p < 0.10)
            ci10 = boot_ci(p, grp, lambda i: np.mean(p[i] < 0.10))
            hl = np.mean(a[cc].to_numpy() > 0.95)
            q = np.quantile(p, [0.05, 0.10, 0.5])
            print(f"{g:5s} {lab:26s} {len(a):4d} {100 * r05:5.1f}% ({100 * ci05[0]:4.1f}-{100 * ci05[1]:4.1f}) "
                  f"{100 * r10:5.1f}% ({100 * ci10[0]:4.1f}-{100 * ci10[1]:4.1f}) {100 * hl:12.1f}%  "
                  f"{q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}")
    cal = {lab: all(3.5 <= 100 * np.mean(A[A.kind == g][pc] < 0.05) <= 6.5 for g in GENS) for lab, pc, _ in tests}
    print("Calibrated under every generator: " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in cal.items()))
    # equal-false-positive alpha from G4
    a4 = A[A.kind == "G4"]
    alpha_eq = {pc: float(np.quantile(a4[pc], 0.05)) for _, pc, _ in tests}
    print("Alpha giving 5% false positives under G4: " + ", ".join(f"{lab} {alpha_eq[pc]:.3f}" for lab, pc, _ in tests))
    # ---------------------------------------------------------------- arena B
    B = X[X.arena == "B"]
    O = B[B.kind == "orig"].set_index("tid")
    C = B[B.kind != "orig"].copy()
    C = C[C.tid.isin(O.index)]
    C["w_hat"] = C.w_logchange.to_numpy() - O.w_logchange.reindex(C.tid).to_numpy()
    for m in ("flow", "sponge"):
        C[f"{m}_hat"] = (C[f"{m}_est"].to_numpy() - O[f"{m}_est"].reindex(C.tid).to_numpy()) * 19 * LN10
    print(f"\n=== Arena B: known changes added to {C.tid.nunique()} real records (target ±ln 1.4 = ±{TARGET:.3f} "
          "in water-year means, 1993 to 2012)")
    print("Size recovery (estimate on changed record minus estimate on original), natural-log units:")
    print(f"  {'shape':7s} {'method':26s} {'bias':>8s} {'median abs err':>15s} {'RMSE':>7s}")
    est = [("WRTDS", "w_hat"), ("fgta_wq flow-adjusted", "flow_hat"), ("fgta_wq flow and storage", "sponge_hat")]
    for sh in SHAPES:
        c = C[C.kind == sh]
        for lab, col in est:
            err = c[col] - c.target
            print(f"  {sh:7s} {lab:26s} {err.mean():+8.3f} {err.abs().median():15.3f} {np.sqrt((err ** 2).mean()):7.3f}")
    print("Detection: significant in the injected direction, averaged over both signs (95% interval resampling templates)")
    print(f"  {'shape':7s} {'method':26s} {'stated alpha 0.05':>22s} {'equal false positives (G4)':>30s}")
    det = {}
    for sh in SHAPES:
        c = C[C.kind == sh]
        for (lab, pc, _), (_, ec) in zip(tests, [("", "w_logchange"), ("", "flow_est"), ("", "sponge_est")]):
            right = np.sign(c[ec].to_numpy()) == np.sign(c.target.to_numpy())
            p = c[pc].to_numpy()
            grp = c.tid.to_numpy()
            d1 = right & (p < 0.05)
            d2 = right & (p < alpha_eq[pc])
            ci1 = boot_ci(d1, grp, lambda i: d1[i].mean())
            ci2 = boot_ci(d2, grp, lambda i: d2[i].mean())
            det[(sh, pc)] = d2
            print(f"  {sh:7s} {lab:26s} {100 * d1.mean():6.1f}% ({100 * ci1[0]:4.1f}-{100 * ci1[1]:4.1f}) "
                  f"{100 * d2.mean():14.1f}% ({100 * ci2[0]:4.1f}-{100 * ci2[1]:4.1f})")
    c = C[C.kind == "linear"]
    grp = c.tid.to_numpy()
    for pc, lab in (("flow_p", "flow-adjusted"), ("sponge_p", "flow and storage")):
        diff = det[("linear", pc)].astype(float) - det[("linear", "w_p")].astype(float)
        ci = boot_ci(diff, grp, lambda i: diff[i].mean())
        print(f"  linear ramps, fgta_wq {lab} minus WRTDS at equal false positives: {100 * diff.mean():+.1f} points "
              f"({100 * ci[0]:+.1f} to {100 * ci[1]:+.1f})")
        ew = (c.w_hat - c.target).abs().median()
        ef = (c[pc.replace('_p', '_hat')] - c.target).abs().median()
        print(f"  linear ramps, median absolute size error, fgta_wq {lab} / WRTDS: {ef / ew:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "templates":
        templates(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]),
                  Path(sys.argv[7]))
    elif cmd == "truth":
        truth(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "make":
        make(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "run":
        a = sys.argv[2:]
        run(Path(a[0]), Path(a[1]), int(a[2]) if len(a) > 2 else 4, int(a[3]) if len(a) > 3 else 0,
            int(a[4]) if len(a) > 4 else 1, len(a) > 5 and a[5] == "wrtds-only")
    elif cmd == "fetch":
        fetch(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "rebuild":
        rebuild(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
    elif cmd == "checksum":
        checksum(Path(sys.argv[2]))
    elif cmd == "score":
        score(Path(sys.argv[2]))
