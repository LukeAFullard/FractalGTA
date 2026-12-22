"""Check I2 of validation/usgs/LOAD_BANDS_PROTOCOL.md: load bands with variance that grows with flow, the model true.

Daily records of 4 and 10 water years are drawn from the changed model and sampled by monthly grabs; 100 records per
cell, gamma = 0, 0.5, 1.

  flow       synthetic daily discharge: a seasonal, slowly wandering base flow plus storms (Poisson, 0.08 a day,
             lognormal peaks, 3-day recessions), with 4 years of flow before the record for the storage terms;
  conc       log10 C(d) = 0.3 + 0.1 cos + 0.08 sin (annual) + 0.2 x(d) + s(d) (f(d) + e), s(d) = exp(gamma xc(d) / 2),
             x = log Q standardised over the grab days and xc = x clamped to its range over the grab days (the
             changed model as the protocol defines it), f a 1/f^beta series (beta = 1) with SD 0.15 within the
             record, e the grab-scale nugget with SD 0.075 (nugget fraction 0.2), independent within the day;
  truth      daily load = Q(d) x 10^(log10 C without e) x the lognormal mean of 10^(s(d) e) (the nugget is real
             within-day variation); water-year load = sum over the water year (October-September);
  grabs      day 15 of every month: y = log10 C(d) with its own draw of e;
  estimate   decompose_bands (B = 200, trend, 2 harmonics, blocks flow = log Q, (log Q)^2 and sponge = storage terms
             of 90 and 1095 days), flow_variance=True and nugget_in_load=True (the changed model); the current
             default is run on the same grabs for comparison.
Reported without a criterion: coverage against a truth whose variance is not clamped (s(d) = exp(gamma x(d) / 2) on
every day; same grabs, so the same fits). It shows what extrapolating the variance past the grabbed flows can cost.
Pass (protocol): the 90% band of the water-year load covers the truth in 85-95% of water years in every cell; the
median over records of the posterior median of gamma is within 0.3 of the truth in every cell.

Usage: python load_bands_sim.py run OUT_DIR [workers]
       python load_bands_sim.py score OUT_DIR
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

YEARS = (4, 10)
GAMMAS = (0.0, 0.5, 1.0)
N_REC = 100
BETA, SD_F, SD_E = 1.0, 0.15, 0.075
ORIGIN = np.datetime64("1970-01-01")
START = int((np.datetime64("2010-10-01") - ORIGIN).astype(int))
BURN = 4 * 365 + 1
LN10 = np.log(10.0)


def flow(nd, rng):
    d = np.arange(nd)
    ar = np.zeros(nd)
    e = rng.standard_normal(nd) * 0.05
    for i in range(1, nd):
        ar[i] = 0.99 * ar[i - 1] + e[i]
    base = np.exp(1.0 + 0.5 * np.cos(2 * np.pi * (d - 30) / 365.25) + ar)
    imp = (rng.random(nd) < 0.08) * np.exp(rng.normal(np.log(1.5), 1.0, nd)) * base
    storm = np.convolve(imp, np.exp(-np.arange(60) / 3.0))[:nd]
    return base + storm


def window_var(beta, n):
    from fgta_wq.covariance import acf_row
    r = acf_row(beta, 65536)[:n]
    k = np.arange(1, n)
    return r[0] - (n * r[0] + 2 * np.sum((n - k) * r[1:])) / n ** 2


def water_year(day):
    dt = ORIGIN + np.asarray(day).astype("timedelta64[D]")
    y = dt.astype("datetime64[Y]").astype(int) + 1970
    return y + (dt.astype("datetime64[M]").astype(int) % 12 + 1 >= 10)


def one(args):
    out, years, gamma, i = args
    f = out / f"y{years}_g{gamma:.1f}_{i:03d}.json"
    if f.exists():
        return f.name
    import fgta_wq as fw
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bands_flow_variance as bfv       # the tested bands, frozen (the option was not adopted)
    from fgta_wq.covariance import simulate_daily
    rng = np.random.default_rng(zlib.crc32(f"lbsim_{years}_{gamma}_{i}".encode()))
    nd = int((np.datetime64(f"{2010 + years}-10-01") - np.datetime64("2010-10-01")).astype(int))
    qall = flow(BURN + nd, rng)
    full = np.arange(START - BURN, START + nd)
    dd = full[BURN:]
    q = qall[BURN:]
    dts = ORIGIN + dd.astype("timedelta64[D]")
    dom = (dts - dts.astype("datetime64[M]").astype("datetime64[D]")).astype(int) + 1
    pos = np.flatnonzero(dom == 15)
    t = dd[pos]
    lq = np.log(q)
    x = (lq - lq[pos].mean()) / lq[pos].std()
    s = np.exp(gamma * np.clip(x, x[pos].min(), x[pos].max()) / 2)
    s_un = np.exp(gamma * x / 2)
    fr = simulate_daily(BETA, nd, rng)
    fr = (fr - fr.mean()) / np.sqrt(window_var(BETA, nd)) * SD_F
    ang = 2 * np.pi * dd / 365.25
    mean = 0.3 + 0.1 * np.cos(ang) + 0.08 * np.sin(ang) + 0.2 * x
    c_lat = mean + s * fr
    load = q * 10 ** c_lat * np.exp(0.5 * LN10 ** 2 * (s * SD_E) ** 2)
    load_un = q * 10 ** (mean + s_un * fr) * np.exp(0.5 * LN10 ** 2 * (s_un * SD_E) ** 2)
    y = c_lat[pos] + s[pos] * SD_E * rng.standard_normal(pos.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(full, qall, t, taus=(90.0, 1095.0))
    sel = (F["day"] >= dd[0]) & (F["day"] <= dd[-1])
    daily = {"day": F["day"][sel], "flow": F["flow_daily"][sel], "sponge": F["sponge_daily"][sel]}
    assert np.array_equal(daily["day"], dd)
    blocks = {"flow": F["flow"], "sponge": F["sponge"]}
    wy = water_year(dd)
    res = dict(years=years, gamma=gamma, rec=i, n=int(t.size))
    for meth, kw in (("change", dict(flow_variance=True, nugget_in_load=True)), ("default", {})):
        r = bfv.decompose_bands(t.astype(float), y, blocks, daily, B=200, q=q, log_base=10.0, keep_draws=True,
                               rng=zlib.crc32(f"lbsim_{years}_{gamma}_{i}_{meth}".encode()), **kw)
        L = np.asarray(r.draws["load"], np.float64)
        units = []
        for yv in np.unique(wy):
            m = wy == yv
            dr = L[m].sum(axis=0)
            lo, med, hi = np.quantile(dr, [0.05, 0.5, 0.95])
            units.append(dict(wy=int(yv), truth=float(load[m].sum()), truth_unclamped=float(load_un[m].sum()),
                              lo=lo, med=med, hi=hi))
        res[meth] = dict(units=units, beta=float(r.fit.beta), nugget_frac=float(r.fit.nugget_fraction))
        if meth == "change":
            res[meth]["gamma_med"] = float(np.median(r.theta_draws[:, 3]))
    f.write_text(json.dumps(res))
    return f.name


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(out, yr, g, i) for yr in YEARS for g in GAMMAS for i in range(N_REC)]
    with ProcessPoolExecutor(workers) as ex:
        for k, nm in enumerate(ex.map(one, jobs, chunksize=2)):
            if k % 20 == 0:
                print(k, nm, flush=True)


def score(out):
    import pandas as pd
    print(__doc__.split("Usage:")[0].rstrip())
    rows, gam = [], []
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        gam.append(dict(years=r["years"], gamma=r["gamma"], gamma_med=r["change"]["gamma_med"]))
        for meth in ("change", "default"):
            for u in r[meth]["units"]:
                rows.append(dict(years=r["years"], gamma=r["gamma"], rec=r["rec"], method=meth, **u))
    D = pd.DataFrame(rows)
    G = pd.DataFrame(gam)
    D["cover"] = (D.lo <= D.truth) & (D.truth <= D.hi)
    D["err"] = 100 * (D.med / D.truth - 1)
    D["above"] = D.truth > D.hi
    D.to_csv(Path(__file__).with_name("load_bands_sim_records.csv"), index=False)
    print(f"\nRecords: {G.shape[0]}")
    print(f"\n{'years':>5s} {'gamma':>5s} {'method':8s} {'water yrs':>9s} {'coverage':>9s} {'above':>6s} {'below':>6s} "
          f"{'median err':>10s} {'med |err|':>9s} {'gamma median':>12s} {'pass':>5s}")
    ok_all = True
    for (yr, g), gg in D.groupby(["years", "gamma"]):
        gm = G[(G.years == yr) & (G.gamma == g)].gamma_med
        for meth in ("change", "default"):
            h = gg[gg.method == meth]
            cov = 100 * h.cover.mean()
            extra = ""
            if meth == "change":
                ok = 85 <= cov <= 95 and abs(gm.median() - g) <= 0.3
                ok_all &= ok
                extra = f"{gm.median():12.2f} {'yes' if ok else 'NO':>5s}"
            print(f"{yr:5d} {g:5.1f} {meth:8s} {len(h):9d} {cov:8.1f}% {100 * h.above.mean():5.1f}% "
                  f"{100 * ((h.truth < h.lo).mean()):5.1f}% {h.err.median():+9.1f}% {h.err.abs().median():8.1f}% {extra}")
    print(f"\nI2: {'PASS' if ok_all else 'FAIL'}")
    print("\nAgainst the unclamped truth (no criterion): coverage, share above the band, median error")
    for (yr, g, meth), h in D.groupby(["years", "gamma", "method"]):
        cu = (h.lo <= h.truth_unclamped) & (h.truth_unclamped <= h.hi)
        print(f"  {yr:2d} years, gamma {g:.1f}, {meth:8s}: {100 * cu.mean():5.1f}%  above "
              f"{100 * (h.truth_unclamped > h.hi).mean():5.1f}%  {100 * np.median(h.med / h.truth_unclamped - 1):+6.1f}%")
    print("\nPosterior median of gamma, quartiles over records:")
    for (yr, g), h in G.groupby(["years", "gamma"]):
        print(f"  {yr:2d} years, gamma {g:.1f}: {h.gamma_med.quantile(.25):+.2f} {h.gamma_med.median():+.2f} "
              f"{h.gamma_med.quantile(.75):+.2f}")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(out, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(out)
