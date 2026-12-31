"""Two-slope noise option on new USGS sensor records (SENSOR_TWOSLOPE_PROTOCOL.md).

select WORK          NWIS site catalogue (50 states, DC, PR) -> candidates; seeded random order; download daily
                     nitrate (99133) and discharge (00060) for water years 2022-2024; keep sites with >= 85% of days
                     holding both approved values > 0; stop at 30, at most 6 per state. Only presence is looked at.
                     Where a site has several daily series of one parameter, the one with most approved values > 0.
run WORK [workers]   per kept site: 12 placebos x 2 designs, signal_test default and noise="twoslope" (B = 199);
                     the record's own trend (flow design) with both.
score WORK           criterion P1 per design and test; descriptive table.
Data are kept in WORK (outside the repository). Run with python -I.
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
DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
START, END = "2021-10-01", "2024-09-30"
NDAYS = 1096
STATES = ("al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd "
          "oh ok or pa pr ri sc sd tn tx ut vt va wa wv wi wy").split()
N_KEEP, PER_STATE, MIN_SHARE, SEED = 30, 6, 0.85, 20261220
B = 199
PLACEBO_BETAS, K = (0.5, 1.0, 1.5), 4


def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return ""
            if k == tries - 1 or e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead):
            if k == tries - 1:
                raise
        time.sleep(5 * 2 ** k)


def rdb(txt):
    if not txt.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(txt), sep="\t", comment="#", dtype=str).iloc[1:]


def candidates(work):
    f = work / "candidates.csv"
    if f.exists():
        return pd.read_csv(f, dtype=str)
    rows = []
    for st in STATES:
        q = dict(format="rdb", stateCd=st, parameterCd="99133", hasDataTypeCd="dv", outputDataTypeCd="dv",
                 seriesCatalogOutput="true", siteStatus="all")
        c = rdb(get(SITE_URL + "?" + urllib.parse.urlencode(q)))
        if c.empty:
            continue
        c = c[(c.data_type_cd == "dv") & (c.stat_cd == "00003") & c.site_tp_cd.str.startswith("ST")
              & c.parm_cd.isin(["99133", "00060"]) & (c.begin_date <= START) & (c.end_date >= END)]
        for site, g in c.groupby("site_no"):
            if {"99133", "00060"} <= set(g.parm_cd):
                rows.append(dict(site=site, state=st, name=g.station_nm.iloc[0]))
        print(st, len(rows), flush=True)
    C = pd.DataFrame(rows).drop_duplicates("site").sort_values("site").reset_index(drop=True)
    C.to_csv(f, index=False)
    return C


def best_series(raw, pcode):
    """Approved values > 0 of the daily-mean series of pcode with most of them (Series indexed by date)."""
    best = pd.Series(dtype=float)
    for col in [c for c in raw.columns if c.endswith(f"_{pcode}_00003")]:
        v = pd.to_numeric(raw[col], errors="coerce")
        ok = raw[col + "_cd"].fillna("").str.contains("A") & (v > 0)
        s = pd.Series(v[ok].to_numpy(), index=pd.to_datetime(raw.loc[ok, "datetime"]))
        if s.size > best.size:
            best = s
    return best


def select(work):
    work.mkdir(parents=True, exist_ok=True)
    C = candidates(work)
    order = np.random.default_rng(SEED).permutation(len(C))
    kept, per_state, log = [], {}, []
    for i in order:
        site, st = C.site[i], C.state[i]
        if len(kept) >= N_KEEP:
            break
        if per_state.get(st, 0) >= PER_STATE:
            log.append(dict(site=site, state=st, share=np.nan, kept=False, note="state full"))
            continue
        q = dict(format="rdb", sites=site, parameterCd="99133,00060", statCd="00003", startDT=START, endDT=END)
        raw = rdb(get(DV_URL + "?" + urllib.parse.urlencode(q)))
        if raw.empty:
            log.append(dict(site=site, state=st, share=0.0, kept=False, note="no data"))
            continue
        c, qq = best_series(raw, "99133"), best_series(raw, "00060")
        both = c.index.intersection(qq.index)
        share = both.size / NDAYS
        ok = share >= MIN_SHARE
        log.append(dict(site=site, state=st, share=round(share, 3), kept=ok, note=""))
        print(site, st, f"{share:.2f}", "kept" if ok else "", flush=True)
        if ok:
            kept.append(site)
            per_state[st] = per_state.get(st, 0) + 1
            pd.DataFrame({"c": c, "q": qq}).rename_axis("date").to_csv(work / f"{site}.csv.gz")
    pd.DataFrame(log).to_csv(work / "selection_log.csv", index=False)
    C[C.site.isin(kept)].to_csv(work / "kept.csv", index=False)
    print(f"kept {len(kept)} of {len(log)} looked at ({len(C)} candidates)")


def placebo(beta, t, rng):                     # as validation/usgs/placebo_calibration.py
    import fgta_wq as fw
    d = (t - t.min()).astype(int)
    x = fw.simulate_daily(beta, int(d.max()) + 1, rng)[d]
    return (x - x.mean()) / x.std()


def run_one(args):
    work, site = args
    f = work / "out" / f"{site}.json"
    if f.exists():
        return site
    import fgta_wq as fw
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
    import twoslope_engine as te
    d = pd.read_csv(work / f"{site}.csv.gz", parse_dates=["date"])
    day = (d.date - pd.Timestamp(START)).dt.days.to_numpy()
    qok = d.q.notna().to_numpy() & (d.q > 0).to_numpy()
    comp = qok & d.c.notna().to_numpy() & (d.c > 0).to_numpy()
    t = day[comp].astype(float)
    y = np.log10(d.c.to_numpy()[comp])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(day[qok], d.q.to_numpy()[qok], t.astype(int), taus=(90.0, 1095.0), cq_drift=True)
    one, H = np.ones((t.size, 1)), fw.harmonics(t, 2)
    X = {"raw": np.column_stack([one, H]), "flow": np.column_stack([one, H, F["flow"]])}
    tr = fw.trend_column(t)
    seed = zlib.crc32(site.encode())
    rng = np.random.default_rng(seed)
    pls = [(b, k, placebo(b, t, rng)) for b in PLACEBO_BETAS for k in range(K)]
    res = dict(site=site, n_daily=int(t.size), placebo=[])
    for des, X0 in X.items():
        eng = fw.FractalEngine(t, y, X0, pls[0][2][:, None])
        for b, k, x in pls:
            r0 = fw.signal_test(t, y, X0, x, B=B, rng=[seed, int(10 * b), k], engine=eng.with_signal(x))
            r2 = te.signal_test(t, y, X0, x, B=B, rng=[seed, int(10 * b), k], noise="twoslope")
            res["placebo"].append(dict(design=des, placebo_beta=b, draw=k, p_default=float(r0.p_boot),
                                       p_twoslope=float(r2.p_boot)))
        if des == "flow":
            r0 = fw.signal_test(t, y, X0, tr, B=B, rng=[seed, 99], engine=eng.with_signal(tr))
            e2 = te.FractalEngine(t, y, X0, tr[:, None], noise="twoslope")
            r2 = te.signal_test(t, y, X0, tr, B=B, rng=[seed, 99], engine=e2)
            res["trend"] = dict(beta=float(r0.fit_h1.beta), width_default=float(r0.ci95[1] - r0.ci95[0]),
                                width_twoslope=float(r2.ci95[1] - r2.ci95[0]), p_default=float(r0.p_boot),
                                p_twoslope=float(r2.p_boot), shape=r2.fit_h1.noise_shape,
                                kept=len(e2.extra_shapes), kept_weight=float(e2.extra_kept_mass))
            del e2
        del eng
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
    K_ = pd.read_csv(work / "kept.csv", dtype=str).set_index("site")
    R = [json.loads(p.read_text()) for p in sorted((work / "out").glob("*.json"))]
    print(f"\nRecords: {len(R)}; states: " + ", ".join(f"{s} {n}" for s, n in K_.state.value_counts().items()))
    P = pd.DataFrame([dict(site=r["site"], **p) for r in R for p in r["placebo"]])
    print("\nPlacebo test: false-positive rate at 5% (95% interval, 2,000 record resamples)")
    for des in ("raw", "flow"):
        for test in ("default", "twoslope"):
            rng = np.random.default_rng(0)
            Q = P[P.design == des].assign(rej=lambda x: x[f"p_{test}"] < 0.05)
            g = Q.groupby("site").rej.agg(["sum", "count"])
            sm, ct = g["sum"].to_numpy(), g["count"].to_numpy()
            bs = [sm[i].sum() / ct[i].sum() for i in (rng.integers(0, sm.size, sm.size) for _ in range(2000))]
            lo, hi = np.quantile(bs, [0.025, 0.975])
            rate = sm.sum() / ct.sum()
            ok = rate <= 0.075 and lo <= 0.05 <= hi
            byb = " ".join(f"b {b}: {Q[Q.placebo_beta == b].rej.mean():.1%}" for b in PLACEBO_BETAS)
            print(f"  {des:5s} {test:9s} {rate:5.1%} ({lo:.1%}-{hi:.1%}), {ct.sum()} tests; {byb}; "
                  f"P1 {'PASS' if ok else 'FAIL'}")
    T = pd.DataFrame([dict(site=r["site"], state=K_.state.get(r["site"], ""), n=r["n_daily"], **r["trend"])
                      for r in R])
    T["width_ratio"] = T.width_twoslope / T.width_default
    print("\nThe record's own trend, flow design (two-slope / default interval width)")
    print(T[["site", "state", "n", "beta", "width_ratio", "p_default", "p_twoslope", "shape", "kept",
             "kept_weight"]].round(3).to_string(index=False))
    print(f"  median width ratio {T.width_ratio.median():.2f} (quartiles {T.width_ratio.quantile(0.25):.2f}-"
          f"{T.width_ratio.quantile(0.75):.2f}); median kept weight {T.kept_weight.median():.3f}")


if __name__ == "__main__":
    cmd, work = sys.argv[1], Path(sys.argv[2])
    if cmd == "select":
        select(work)
    elif cmd == "run":
        run(work, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(work)
