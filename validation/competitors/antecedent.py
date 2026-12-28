"""Study 2 of COMPETITORS_PROTOCOL.md: antecedent-flow WRTDS (WRTDSplus) on the head-to-head's 120 fresh templates.

The datasets, seeds and scoring of the head-to-head (validation/wrtds/head_to_head.py) are reused unchanged; only the
competitor differs. C1 (Z = ltfa, the trend test), C1b (Z = mtfa) and C2 (Zhang-Ball ln ADF) run in antecedent.R.

Usage (W = the head-to-head work directory, FLOWCACHE = its NWIS discharge cache):
  python -I antecedent.py zprep  W FLOWCACHE                        z/{tid}.csv: flow anomalies and ln ADF
  python -I antecedent.py pilot  W                                  timing pilot (3 templates); prints timings only
  python -I antecedent.py run    W KIND [jobs [shard nshard]]       arena A/B trend tests for KIND (ltfa or adf)
  python -I antecedent.py loads  W_SENSOR KIND [jobs]               arena C (sensor_loads.py work directory)
  python -I antecedent.py cv     WD W KIND [jobs [shard nshard]]    arena D (prediction_fresh.py work directory)
  python -I antecedent.py cv_summary WD                             arena D per-template RMSE (for transfer)
  python -I antecedent.py score_cv_summary WD SUMDIR               arena D scored from helpers' cv_summary tables
  python -I antecedent.py runlist W_SENSOR / fetch_sensor W_SENSOR  arena C run list / sensor downloads
  python -I antecedent.py fgta_ltfa W FLOWCACHE [jobs]              secondary: fgta_wq with ltfa for storage (A, B)
  python -I antecedent.py score_trend W [KIND] / score_loads W_SENSOR / score_cv WD
  python -I antecedent.py score  W KIND                             arena A/B against the head-to-head's fgta_wq
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "wrtds"), str(HERE.parent)]
from head_to_head import WIN1, _order, daily_flow  # noqa: E402

RSCRIPT = os.environ.get("RSCRIPT", "Rscript")
R = str(HERE / "antecedent.R")


def _r(cmd, log):
    with open(log, "w") as fo:
        return subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT).returncode


def zprep(W: Path, cache: Path):
    """The gap-free run of daily flow that ends on 30 September 2012, from the start of the NWIS record (1960 at the
    earliest); the anomalies need a year before the first sample, the long-term mean uses the whole run."""
    T = pd.read_csv(W / "templates.csv", dtype=str)
    zd = W / "z"
    zd.mkdir(exist_ok=True)
    for t in T.itertuples():
        if (zd / f"{t.tid}.csv").exists():
            continue
        q = daily_flow(cache, t.gauge)
        q = q[(q.date <= WIN1) & q.q.notna()].sort_values("date")
        gap = q.date.diff().dt.days.fillna(1).to_numpy() != 1
        q = q.iloc[np.flatnonzero(gap)[-1]:] if gap.any() else q
        f = zd / f"{t.tid}_flow.csv"
        pd.DataFrame(dict(date=q.date.dt.strftime("%Y-%m-%d"), q_cfs=q.q)).to_csv(f, index=False)
        code = _r([RSCRIPT, R, "z", str(f), str(zd / f"{t.tid}.csv")], zd / f"{t.tid}.log")
        f.unlink()
        print(t.tid, q.date.iloc[0].date(), "rc", code, flush=True)


def test_one(args):
    name, tid, wq, seed, W, kind, outdir = args
    fo = outdir / f"{name}.json"
    if fo.exists():
        return
    rd = W / "rec" / tid
    nboot = [os.environ["C02_NBOOT"]] if os.environ.get("C02_NBOOT") else []    # smoke tests only; default 100
    code = _r([RSCRIPT, R, "test", str(rd / "daily.csv"), str(W / "ds" / f"{name}.csv"), str(wq),
               str(W / "z" / f"{tid}.csv"), kind, str(seed % 100000), str(fo)] + nboot, outdir / f"{name}.log")
    if code != 0 and not fo.exists():
        fe = outdir / f"{name}.fails"
        k = int(fe.read_text()) + 1 if fe.exists() else 1
        fe.write_text(str(k))
        if k >= 3:
            fo.write_text(json.dumps(dict(name=name, error=f"R exit {code} three times; see {name}.log")))


def pilot(W: Path):
    """Timing only: one G1 dataset of 3 templates, C1 and C2; the results are deleted unread."""
    T = pd.read_csv(W / "templates.csv", dtype=str).set_index("tid")
    D = pd.read_csv(W / "datasets.csv", dtype={"tid": str})
    pick = D[(D.kind == "G1") & (D.draw == 0)].iloc[[0, 40, 80]]
    out = W / "pilot"
    out.mkdir(exist_ok=True)
    jobs = [(n, t, T.windowQ[t], int(s), W, k, out) for k in ("ltfa", "adf") for n, t, s in
            zip(pick.name, pick.tid, pick.seed)]
    for j in jobs:
        t0 = time.time()
        test_one(j)
        fo = out / f"{j[0]}.json"
        sec = time.time() - t0
        ok = fo.exists() and "error" not in json.loads(fo.read_text())
        print(f"{j[5]:5s} {j[0]}: {sec:7.0f} s  {'ok' if ok else 'failed'}", flush=True)
        if fo.exists():
            fo.unlink()
        fo.with_suffix(".json").with_name(f"{j[0]}_{j[5]}.done").write_text(f"{sec:.0f}")


def reduced(D: pd.DataFrame) -> pd.DataFrame:
    """The protocol's reduced scale (C1 costs more than 4 times WRTDS): arena A, one draw per template and generator;
    arena B, linear changes of both signs plus each record unchanged (needed for the size error)."""
    return D[((D.arena == "A") & (D.draw == 0)) | ((D.arena == "B") & D.kind.isin(["linear", "orig"]))]


def run(W: Path, kind: str, jobs: int = 4, shard: int = 0, nshard: int = 1):
    T = pd.read_csv(W / "templates.csv", dtype=str).set_index("tid")
    D = reduced(_order(pd.read_csv(W / "datasets.csv", dtype={"tid": str})))
    D = D[D.tid.str[1:].astype(int) % nshard == shard]
    outdir = W / f"out_{kind}"
    outdir.mkdir(exist_ok=True)
    wj = [(n, t, T.windowQ[t], int(s), W, kind, outdir) for n, t, s in zip(D.name, D.tid, D.seed)
          if not (outdir / f"{n}.json").exists()]
    print(f"{kind} runs to do: {len(wj)}", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(test_one, wj, chunksize=1)):
            if i % 50 == 0:
                print(kind, i, flush=True)
    print("run complete", flush=True)


# ============================================================================ arena C: sensor loads
def _z_from_q(q: pd.Series, f: Path, out: Path, log: Path) -> int:
    """Flow anomalies and ln ADF from the gap-free run of daily flow that ends on the last day of q."""
    q = q.dropna()
    gap = np.diff(q.index.values).astype("timedelta64[D]").astype(int) != 1
    if gap.any():
        q = q.iloc[np.flatnonzero(gap)[-1] + 1:]
    pd.DataFrame({"date": q.index.strftime("%Y-%m-%d"), "q_cfs": q.to_numpy()}).to_csv(f, index=False)
    return _r([RSCRIPT, R, "z", str(f), str(out)], log)


def runlist(WS: Path):
    """c_runs.csv: the arena C runs of the head-to-head that every method completed, with the water years scored and a
    fingerprint of the grab samples (count and sum), so that a machine that downloads the records again can check
    them."""
    sys.path.insert(0, str(HERE.parent / "wrtds"))
    import sensor_loads as sl
    S = pd.read_csv(WS / "sites.csv", dtype={"site": str}).set_index("site")
    rows = []
    for f in sorted((WS / "runs").glob("*.json")):
        j = json.loads(f.read_text())
        if "error" in j:
            continue
        s = S.loc[j["site"]].to_dict()
        s["site"] = j["site"]
        d, a, b, q = sl.load_site(WS, s)
        g = sl.grabs(d, a, b, j["scheme"], j["rep"])
        rows.append(dict(name=f.stem, site=j["site"], scheme=j["scheme"], rep=j["rep"],
                         wys=" ".join(str(u["wy"]) for u in j["units"]), n_grabs=len(g),
                         grab_sum=round(float(g.value.sum()), 4)))
    pd.DataFrame(rows).to_csv(WS / "c_runs.csv", index=False)
    print(len(rows), "runs")


def fetch_sensor(WS: Path):
    """Download the daily nitrate and discharge records of the sites in WS/sites.csv (the head-to-head's query)."""
    sys.path.insert(0, str(HERE.parent / "wrtds"))
    import urllib.parse
    import sensor_loads as sl
    (WS / "raw").mkdir(parents=True, exist_ok=True)
    for s in pd.read_csv(WS / "sites.csv", dtype={"site": str}).site:
        f = WS / "raw" / f"{s}.csv.gz"
        if f.exists():
            continue
        q = dict(format="rdb", sites=s, parameterCd="99133,00060", statCd="00003", startDT="1970-01-01",
                 endDT=sl.END, siteStatus="all")
        raw = sl.rdb(sl.get("https://waterservices.usgs.gov/nwis/dv/?" + urllib.parse.urlencode(q)))
        n, qq = sl.series(raw, "99133"), sl.series(raw, "00060")
        pd.DataFrame({"date": n.index.strftime("%Y-%m-%d"), "no3": n.to_numpy()}).merge(
            pd.DataFrame({"date": qq.index.strftime("%Y-%m-%d"), "q_cfs": qq.to_numpy()}), on="date",
            how="outer").sort_values("date").to_csv(f, index=False)
        print(s, flush=True)


def loads_one(args):
    WS, r, kind = args
    import sensor_loads as sl
    fo = WS / f"runs_{kind}" / f"{r['name']}.json"
    if fo.exists():
        return
    S = pd.read_csv(WS / "sites.csv", dtype={"site": str}).set_index("site")
    s = S.loc[r["site"]].to_dict()
    s["site"] = r["site"]
    res = dict(site=r["site"], scheme=r["scheme"], rep=int(r["rep"]), kind=kind)
    try:
        d, a, b, q = sl.load_site(WS, s)
        g = sl.grabs(d, a, b, r["scheme"], int(r["rep"]))
        res["n_grabs"], res["grab_sum"] = len(g), round(float(g.value.sum()), 4)
        win = pd.date_range(a, b, freq="D")
        dw = d.reindex(win)
        obs = ((dw.no3 > 0) & (dw.q_cfs > 0)).to_numpy()
        wy = sl.water_year(win)
        rd = WS / f"tmp_{kind}" / r["name"]
        rd.mkdir(parents=True, exist_ok=True)
        if _z_from_q(q, rd / "flow.csv", rd / "z.csv", rd / "z.log") != 0:
            raise RuntimeError("z: " + (rd / "z.log").read_text()[-200:])
        pd.DataFrame({"date": win.strftime("%Y-%m-%d"), "q_cfs": q.reindex(win).to_numpy()}).to_csv(
            rd / "daily.csv", index=False)
        pd.DataFrame({"date": g.date.dt.strftime("%Y-%m-%d"), "value": g.value, "censored": 0}).to_csv(
            rd / "sample.csv", index=False)
        code = _r([RSCRIPT, R, "loads", str(rd / "daily.csv"), str(rd / "sample.csv"), "2", str(rd / "z.csv"), kind,
                   str(rd / "flux.csv")], rd / "r.log")
        if code != 0:
            raise RuntimeError(f"R exit {code}: " + (rd / "r.log").read_text()[-200:])
        fx = pd.read_csv(rd / "flux.csv", parse_dates=["date"]).set_index("date").reindex(win)
        res["units"] = [dict(wy=int(y), est=float(fx.flux[(wy == int(y)) & obs].sum())) for y in str(r["wys"]).split()]
    except Exception as e:                                         # noqa: BLE001
        res["error"] = repr(e)[:300]
    fo.write_text(json.dumps(res))


def loads(WS: Path, kind: str, jobs: int = 4):
    sys.path.insert(0, str(HERE.parent / "wrtds"))
    (WS / f"runs_{kind}").mkdir(exist_ok=True)
    runs = pd.read_csv(WS / "c_runs.csv", dtype={"site": str}).to_dict("records")
    todo = [(WS, r, kind) for r in runs if not (WS / f"runs_{kind}" / f"{r['name']}.json").exists()]
    print(f"arena C {kind}: {len(todo)} runs to do", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(loads_one, todo, chunksize=1))
    print("run complete", flush=True)


def score_loads(WS: Path, kinds=("ltfa", "mtfa", "adf")):
    """Head-to-head rule: 95% interval (resampling sites, 2,000 draws) of the ratio of median |error| of fgta_wq to the
    competitor; within 0.9-1.1 'as accurate'; wholly below 0.9 / above 1.1 'more' / 'less accurate'."""
    rows, errs = [], []
    for f in sorted((WS / "runs").glob("*.json")):
        j = json.loads(f.read_text())
        if "error" in j:
            continue
        r = {u["wy"]: u for u in j["units"]}
        ok = True
        ests = {}
        for k in kinds:
            g = WS / f"runs_{k}" / f.name
            jk = json.loads(g.read_text()) if g.exists() else {"error": "missing"}
            if "error" in jk:
                errs.append((f.stem, k, jk["error"][:80]))
                ok = False
                continue
            ests[k] = {u["wy"]: u["est"] for u in jk["units"]}
        if not ok:
            continue                                   # paired: a run where any method failed is dropped for all
        for wy, u in r.items():
            rows.append(dict(site=j["site"], scheme=j["scheme"], rep=j["rep"], wy=wy, truth=u["truth"],
                             wrtdsk=u["wrtdsk"], fgta=u["fgta"], **{k: ests[k][wy] for k in kinds}))
    X = pd.DataFrame(rows)
    print(f"Arena C (annual nitrate loads against sensor truth). Runs dropped because a method failed: "
          f"{len({e[0] for e in errs})}" + (f": {sorted(set(errs))[:6]}" if errs else ""))
    labels = {"ltfa": "WRTDSplus ltfa (C1)", "mtfa": "WRTDSplus mtfa (C1b)",
              "adf": "Zhang-Ball ADF (C2, definition from adc)", "wrtdsk": "WRTDS-K", "fgta": "fgta_wq"}
    for m in ("wrtdsk", "fgta") + tuple(kinds):
        X[f"e_{m}"] = 100 * (X[m] / X.truth - 1)
    rng = np.random.default_rng(1)
    for scheme in ("weekly", "monthly"):
        x = X[X.scheme == scheme]
        if x.empty:
            continue
        print(f"\n=== {scheme} grabs: {x.site.nunique()} sites, {len(x)} site-years x replicates")
        for m in ("fgta", "wrtdsk") + tuple(kinds):
            e = x[f"e_{m}"]
            print(f"  {labels[m]:42s} median error {e.median():+6.1f}%  median |error| {e.abs().median():5.1f}%")
        sites = x.site.unique()
        for k in kinds:
            ratio = x.e_fgta.abs().median() / x[f"e_{k}"].abs().median()
            bs = []
            for _ in range(2000):
                take = pd.concat([x[x.site == s_] for s_ in rng.choice(sites, len(sites))])
                bs.append(take.e_fgta.abs().median() / take[f"e_{k}"].abs().median())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            verdict = ("as accurate" if lo >= 0.9 and hi <= 1.1 else "more accurate" if hi < 0.9
                       else "less accurate" if lo > 1.1 else "not resolved")
            print(f"  ratio fgta_wq / {labels[k]}: {ratio:.2f} ({lo:.2f}-{hi:.2f}): fgta_wq {verdict}")
    return X


# ============================================================================ arena D: held-out prediction
def cv_one(args):
    WD, W, tid, kind = args
    sd = WD / tid
    if (sd / f"cv_{kind}.csv").exists():
        return
    code = _r([RSCRIPT, R, "cv", str(sd), str(W / "z" / f"{tid}.csv"), kind], sd / f"cv_{kind}.log")
    if code != 0 and not (sd / f"cv_{kind}.csv").exists():
        fe = sd / f"cv_{kind}.fails"
        k = int(fe.read_text()) + 1 if fe.exists() else 1
        fe.write_text(str(k))


def too_few(WD: Path, t: str) -> bool:
    """WRTDSplus (like EGRET) stops when a fold leaves at most 100 training samples or at most 50 uncensored
    ones (minNumObs, minNumUncen); such a template fails for certain, so it is not run (and is dropped)."""
    sm = pd.read_csv(WD / t / "sample.csv")
    sm = sm[sm.value > 0]
    unc = sm.remark.fillna("") != "<"
    return any(((sm[sc] != k).sum() <= 100) or (((sm[sc] != k) & unc).sum() <= 50)
               for sc in ("fold_random", "fold_year") for k in sm[sc].unique())


def cv(WD: Path, W: Path, kind: str, jobs: int = 4, shard: int = 0, nshard: int = 1):
    """KIND may list several competitors separated by commas; they share one pool."""
    tids = sorted(p.name for p in WD.iterdir() if p.is_dir() and int(p.name[1:]) % nshard == shard)
    skip = [t for t in tids if too_few(WD, t)]
    for t in skip:
        (WD / t / "cv_skipped.txt").write_text("a fold leaves too few training samples for WRTDSplus\n")
    tids = [t for t in tids if t not in skip]
    print(f"arena D: {len(skip)} templates skipped (too few training samples in a fold): {' '.join(skip)}")

    def fails(t, k):
        f = WD / t / f"cv_{k}.fails"
        return int(f.read_text()) if f.exists() else 0
    todo = [(WD, W, t, k) for k in kind.split(",") for t in tids
            if not (WD / t / f"cv_{k}.csv").exists() and fails(t, k) < 2]     # a fit that fails twice is given up
    print(f"arena D {kind}: {len(todo)} template fits to do", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(cv_one, todo, chunksize=1))
    print("run complete", flush=True)


def score_cv(WD: Path, kinds=("ltfa", "mtfa", "adf")):
    """Paired skill of fgta_wq (storage + kriged residual) against each competitor, in log10, per template:
    skill = 1 - RMSE_fgta^2 / RMSE_comp^2; median over templates with a 95% interval resampling templates."""
    LN10 = np.log(10.0)
    rows, failed = [], []
    for sd in sorted(p for p in WD.iterdir() if p.is_dir()):
        fa = sd / "fgta_cv.csv"
        cs = {k: sd / f"cv_{k}.csv" for k in kinds}
        if not fa.exists() or not all(c.exists() for c in cs.values()):
            failed.append(sd.name)
            continue
        m = pd.read_csv(sd / "sample.csv")[["date", "value", "remark"]].merge(pd.read_csv(fa), on="date")
        for k, c in cs.items():
            ck = pd.read_csv(c).rename(columns={"yhat": f"y_{k}", "se": f"se_{k}"})
            m = m.merge(ck[["scheme", "fold", "date", f"y_{k}"]], on=["scheme", "fold", "date"])
        m = m[m.remark.fillna("") != "<"]
        y = np.log10(m.value)
        for scheme in ("fold_random", "fold_year"):
            s = (m.scheme == scheme).to_numpy()
            r = dict(tid=sd.name, scheme=scheme, n=int(s.sum()),
                     fgta=float(np.sqrt(np.mean((y - m.sponge_krig).to_numpy()[s] ** 2))))
            for k in kinds:
                r[k] = float(np.sqrt(np.mean((y - m[f"y_{k}"] / LN10).to_numpy()[s] ** 2)))
            rows.append(r)
    return _cv_verdict(pd.DataFrame(rows), failed, kinds)


def score_cv_summary(WD: Path, SUM: Path, kinds=("ltfa", "mtfa", "adf")):
    """score_cv when the competitors ran on helper machines and only their cv_summary tables (SUM/*.csv) came back.
    fgta_wq's RMSE is computed here exactly as in score_cv, on the uncensored held-out samples. A template is scored
    only if, in both fold schemes, every competitor's count of held-out uncensored samples equals fgta_wq's, so both
    sides are scored on the same samples; otherwise it is listed and dropped."""
    C = pd.concat([pd.read_csv(f, dtype={"tid": str, "scheme": str}) for f in sorted(SUM.glob("*.csv"))])
    C = C[C.sha256 != "missing"]
    dup = C[C.duplicated(["tid", "kind", "scheme"], keep=False)]
    if len(dup):
        raise SystemExit(f"a template appears in more than one summary: {sorted(set(dup.tid))}")
    rows, failed, mismatch = [], [], []
    for sd in sorted(p for p in WD.iterdir() if p.is_dir()):
        fa = sd / "fgta_cv.csv"
        c = C[C.tid == sd.name]
        if not fa.exists() or set(c.kind) != set(kinds):
            failed.append(sd.name)
            continue
        m = pd.read_csv(sd / "sample.csv")[["date", "value", "remark"]].merge(pd.read_csv(fa), on="date")
        m = m[m.remark.fillna("") != "<"]
        y = np.log10(m.value)
        new, ok = [], True
        for scheme in ("fold_random", "fold_year"):
            s = (m.scheme == scheme).to_numpy()
            r = dict(tid=sd.name, scheme=scheme, n=int(s.sum()),
                     fgta=float(np.sqrt(np.mean((y - m.sponge_krig).to_numpy()[s] ** 2))))
            for k in kinds:
                ck = c[(c.kind == k) & (c.scheme == scheme)]
                if len(ck) != 1 or int(ck.n.iloc[0]) != r["n"]:
                    ok = False
                    break
                r[k] = float(ck.rmse.iloc[0])
            new.append(r)
        if ok:
            rows += new
        else:
            mismatch.append(sd.name)
    if mismatch:
        print(f"Dropped because the held-out sample counts differ: {len(mismatch)} {mismatch}")
    return _cv_verdict(pd.DataFrame(rows), failed + mismatch, kinds)


def _cv_verdict(R_: pd.DataFrame, failed: list, kinds):
    print(f"Arena D (held-out prediction). Templates scored: {R_.tid.nunique()}; dropped (a method failed): "
          f"{len(failed)} {failed[:10]}")
    rng = np.random.default_rng(1)
    for scheme in ("fold_random", "fold_year"):
        S = R_[R_.scheme == scheme].reset_index(drop=True)
        print(f"\n## {scheme}")
        for k in kinds:
            sk = 1 - S.fgta ** 2 / S[k] ** 2
            bs = [np.median(sk.to_numpy()[rng.integers(0, len(sk), len(sk))]) for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            verdict = "better" if lo > 0 else "worse" if hi < 0 else "not resolved"
            print(f"  fgta_wq vs {k}: median skill {sk.median():+.3f} (95% {lo:+.3f} to {hi:+.3f}); fgta_wq more "
                  f"accurate in {np.mean(S.fgta < S[k]):.0%} of templates -> {verdict}")
    return R_


# ============================================================================ arenas A and B: scoring
def score_trend(W: Path, kind: str = "ltfa"):
    """Head-to-head rules, on the reduced datasets, for C1 against the head-to-head's fgta_wq and WRTDS results."""
    import head_to_head as hh
    D = reduced(pd.read_csv(W / "datasets.csv", dtype={"tid": str}))
    X = hh.load(W)
    X = X[X.name.isin(D.name)].copy()
    c1 = []
    for n in X.name:
        f = W / f"out_{kind}" / f"{n}.json"
        j = json.loads(f.read_text()) if f.exists() else {"error": "missing"}
        c1.append(dict(c_error=j.get("error", ""), c_p=j.get("pValC", np.nan), c_logchange=j.get("logchange", np.nan),
                       c_C=max(j.get("likeCUp", np.nan), j.get("likeCDown", np.nan)) if "likeCUp" in j else np.nan,
                       c_seconds=j.get("seconds", np.nan)))
    X = pd.concat([X.reset_index(drop=True), pd.DataFrame(c1)], axis=1)
    sec = []                                             # secondary: fgta_wq with LTFA in place of the storage terms
    for n in X.name:
        f = W / "out_fgta_ltfa" / f"{n}.json"
        j = json.loads(f.read_text()) if f.exists() else {"error": "missing"}
        r = j.get("ltfa", {})
        sec.append(dict(l_error=j.get("error", ""), l_p=r.get("p", np.nan), l_est=r.get("est", np.nan),
                        l_C=r.get("C", np.nan)))
    X = pd.concat([X, pd.DataFrame(sec)], axis=1)
    t020 = (X.tid == "T020") & (X.arena == "A")          # not reproducible across machines (protocol amendment)
    print(f"T020 arena A datasets excluded for every method: {int(t020.sum())}")
    X = X[~t020]
    bad = X[(X.fgta_error != "") | (X.wrtds_error != "") | (X.c_error != "") | X.flow_p.isna() | X.w_p.isna()
            | X.c_p.isna() | (X.l_error != "") | X.l_p.isna()]
    print(f"Arenas A and B, reduced scale: {len(X)} datasets; failed in any method (dropped for all): {len(bad)}"
          + (f": {sorted(bad.name)[:12]}" if len(bad) else ""))
    print(f"Median seconds per test: WRTDSplus {X.c_seconds.median():.0f}, WRTDS {X.w_seconds.median():.0f}")
    X = X.drop(bad.index)
    tests = [("WRTDSplus ltfa (C1)", "c_p", "c_C", "c_logchange"), ("WRTDS bootstrap", "w_p", "w_C", "w_logchange"),
             ("fgta_wq flow-adjusted", "flow_p", "flow_C", "flow_est"),
             ("fgta_wq flow and storage", "sponge_p", "sponge_C", "sponge_est"),
             ("fgta_wq flow and LTFA (2nd)", "l_p", "l_C", "l_est")]
    A = X[X.arena == "A"]
    print("\n=== Arena A: no trend, one draw per template. Rejection at 0.05 (95% interval resampling templates)")
    for g in hh.GENS:
        a = A[A.kind == g]
        for lab, pc, cc, _ in tests:
            p = a[pc].to_numpy()
            ci = hh.boot_ci(p, a.tid.to_numpy(), lambda i: np.mean(p[i] < 0.05))
            print(f"{g:4s} {lab:26s} n {len(a):4d}  {100 * np.mean(p < 0.05):5.1f}% ({100 * ci[0]:4.1f}-"
                  f"{100 * ci[1]:4.1f})  highly likely {100 * np.mean(a[cc] > 0.95):5.1f}%")
    cal = {lab: all(3.5 <= 100 * np.mean(A[A.kind == g][pc] < 0.05) <= 6.5 for g in hh.GENS) for lab, pc, _, _ in tests}
    print("Calibrated (3.5-6.5%) under every generator: " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in cal.items()))
    a4 = A[A.kind == "G4"]
    aeq = {pc: float(np.quantile(a4[pc], 0.05)) for _, pc, _, _ in tests}
    print("Alpha giving 5% false positives under G4: " + ", ".join(f"{lab} {aeq[pc]:.3f}" for lab, pc, _, _ in tests))
    B = X[X.arena == "B"]
    O = B[B.kind == "orig"].set_index("tid")
    C = B[(B.kind == "linear") & B.tid.isin(O.index)].copy()
    C["c_hat"] = C.c_logchange.to_numpy() - O.c_logchange.reindex(C.tid).to_numpy()
    C["w_hat"] = C.w_logchange.to_numpy() - O.w_logchange.reindex(C.tid).to_numpy()
    for m in ("flow", "sponge", "l"):
        C[f"{m}_hat"] = (C[f"{m}_est"].to_numpy() - O[f"{m}_est"].reindex(C.tid).to_numpy()) * 19 * hh.LN10
    print(f"\n=== Arena B: linear changes on {C.tid.nunique()} real records (target ±{hh.TARGET:.3f})")
    det = {}
    for lab, pc, _, ec in tests:
        right = np.sign(C[ec].to_numpy()) == np.sign(C.target.to_numpy())
        p = C[pc].to_numpy()
        d1, d2 = right & (p < 0.05), right & (p < aeq[pc])
        det[pc] = d2
        err = C[{"c_p": "c_hat", "w_p": "w_hat", "flow_p": "flow_hat", "sponge_p": "sponge_hat", "l_p": "l_hat"}[pc]] - C.target
        print(f"  {lab:26s} detection {100 * d1.mean():5.1f}% at 0.05, {100 * d2.mean():5.1f}% at equal false "
              f"positives; size bias {err.mean():+.3f}, median abs err {err.abs().median():.3f}, RMSE "
              f"{np.sqrt((err ** 2).mean()):.3f}")
    grp = C.tid.to_numpy()
    for pc, lab in (("flow_p", "flow-adjusted"), ("sponge_p", "flow and storage")):
        diff = det[pc].astype(float) - det["c_p"].astype(float)
        ci = hh.boot_ci(diff, grp, lambda i: diff[i].mean())
        verdict = "at least as powerful" if 100 * diff.mean() >= -5 else "less powerful"
        print(f"  fgta_wq {lab} minus WRTDSplus at equal false positives: {100 * diff.mean():+.1f} points "
              f"({100 * ci[0]:+.1f} to {100 * ci[1]:+.1f}) -> {verdict} (criterion: no more than 5 points below)")
    return X


def cv_summary(WD: Path, kinds=("ltfa", "mtfa", "adf")):
    """Per template, fold scheme and competitor: held-out uncensored samples and RMSE in log10, with the sha256 of the
    cross-validation file (for the transfer from a helper machine)."""
    import hashlib
    LN10 = np.log(10.0)
    rows = []
    for sd in sorted(p for p in WD.iterdir() if p.is_dir()):
        smp = pd.read_csv(sd / "sample.csv")
        for k in kinds:
            c = sd / f"cv_{k}.csv"
            if not c.exists():
                rows.append(dict(tid=sd.name, kind=k, scheme="", n=0, rmse=np.nan, sha256="missing"))
                continue
            m = pd.read_csv(c).merge(smp[["date", "value", "remark"]], on="date")
            m = m[m.remark.fillna("") != "<"]
            h = hashlib.sha256(c.read_bytes()).hexdigest()[:16]
            for scheme, g in m.groupby("scheme"):
                e = np.log10(g.value) - g.yhat / LN10
                rows.append(dict(tid=sd.name, kind=k, scheme=scheme, n=len(g), rmse=float(np.sqrt(np.mean(e ** 2))),
                                 sha256=h))
    R_ = pd.DataFrame(rows)
    R_.to_csv(sys.stdout, index=False, float_format="%.6f")


# ============================================================================ secondary: fgta_wq with LTFA for storage
def fgta_ltfa_one(args):
    """The flow- and storage-adjusted test of site_report with its two storage columns replaced by the long-term flow
    anomaly (the head-to-head's data, limits, B and seed); arenas A and B, reduced datasets."""
    name, tid, gauge, seed, W, cache = args
    fo = W / "out_fgta_ltfa" / f"{name}.json"
    if fo.exists():
        return
    import warnings
    import zlib
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    from fgta_wq.censor import censored_signal_test, impute_censored
    from fgta_wq.design import flow_features, harmonics, trend_column
    from fgta_wq.trend import signal_test
    import head_to_head as hh
    res = dict(name=name)
    try:
        d = pd.read_csv(W / "ds" / f"{name}.csv")
        t = hh.day(pd.to_datetime(d.date)).to_numpy()
        y = np.log10(d.value.to_numpy(float))
        c = d.censored.to_numpy(bool)
        _, _, y0, c0 = hh.record(W, tid)
        dl = fw.default_limits(t, y0, c0)
        q = daily_flow(cache, gauge)
        q = q[(q.date >= hh.LEAD0) & (q.date <= WIN1)]
        z = pd.read_csv(W / "z" / f"{tid}.csv").set_index("date").ltfa
        zl = z.reindex(pd.to_datetime(d.date).dt.strftime("%Y-%m-%d")).to_numpy(float)
        if np.isnan(zl).any():
            raise ValueError("ltfa missing on some sample days")
        tt = t.astype(float)
        n = tt.size
        one, H, tr = np.ones((n, 1)), harmonics(tt, 2), trend_column(tt)
        ft = flow_features(hh.day(q.date).to_numpy(), q.q.to_numpy(float), t.astype(int), taus=(90.0, 1095.0),
                           cq_drift=True)
        X0 = np.column_stack([one, H, ft["flow"], zl])
        seed0 = int(np.random.default_rng(seed).integers(2 ** 63))
        rng = np.random.default_rng([seed0, zlib.crc32(b"trend ltfa")])
        if c.any():
            tst = censored_signal_test(tt, y, c, dl, X0, tr, B=hh.B_FGTA, rng=rng)
        else:
            tst = signal_test(tt, y, X0, tr, B=hh.B_FGTA, rng=rng)
        res["ltfa"] = dict(est=float(tst.estimate), p=float(tst.p_boot), p_increase=float(tst.p_increase),
                           C=float(tst.p_direction))
    except Exception as e:                                       # noqa: BLE001
        res["error"] = repr(e)[:300]
    fo.write_text(json.dumps(res))


def run_fgta_ltfa(W: Path, cache: Path, jobs: int = 4):
    T = pd.read_csv(W / "templates.csv", dtype=str).set_index("tid")
    D = reduced(_order(pd.read_csv(W / "datasets.csv", dtype={"tid": str})))
    (W / "out_fgta_ltfa").mkdir(exist_ok=True)
    jl = [(n, t, T.gauge[t], int(s), W, cache) for n, t, s in zip(D.name, D.tid, D.seed)
          if not (W / "out_fgta_ltfa" / f"{n}.json").exists()]
    print(f"fgta_wq with ltfa: {len(jl)} datasets to do", flush=True)
    with ProcessPoolExecutor(jobs, max_tasks_per_child=20) as ex:
        list(ex.map(fgta_ltfa_one, jl, chunksize=1))
    print("run complete", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "zprep":
        zprep(Path(a[1]), Path(a[2]))
    elif a[0] == "pilot":
        pilot(Path(a[1]))
    elif a[0] == "run":
        run(Path(a[1]), a[2], *(int(x) for x in a[3:6]))
    elif a[0] == "fgta_ltfa":
        run_fgta_ltfa(Path(a[1]), Path(a[2]), int(a[3]) if len(a) > 3 else 4)
    elif a[0] == "runlist":
        runlist(Path(a[1]))
    elif a[0] == "fetch_sensor":
        fetch_sensor(Path(a[1]))
    elif a[0] == "loads":
        loads(Path(a[1]), a[2], int(a[3]) if len(a) > 3 else 4)
    elif a[0] == "cv":
        cv(Path(a[1]), Path(a[2]), a[3], *(int(x) for x in a[4:7]))
    elif a[0] == "cv_summary":
        cv_summary(Path(a[1]))
    elif a[0] == "score_trend":
        score_trend(Path(a[1]), a[2] if len(a) > 2 else "ltfa")
    elif a[0] == "count":
        D = reduced(pd.read_csv(Path(a[1]) / "datasets.csv", dtype={"tid": str}))
        print(len(D), D.groupby(["arena", "kind"]).size().to_dict())
    elif a[0] == "score_loads":
        score_loads(Path(a[1]))
    elif a[0] == "score_cv":
        score_cv(Path(a[1]))
    elif a[0] == "score_cv_summary":
        score_cv_summary(Path(a[1]), Path(a[2]))
    else:
        raise SystemExit(__doc__)
