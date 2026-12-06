"""Real-data check of the regional low-frequency trend test (plan Appendix C [P1]) on USGS grab samples.

Usage:
  python -I benchmarks/exploratory/usgs_lf.py OUT.csv NAME=FILE.csv[:PCODES:Y0] ...

Each FILE.csv is a Water Quality Portal Result download (dataProfile=narrowResult) for one
constituent; PCODES lists USGS parameter codes in order of preference ('+'-separated) and Y0 the
first year of the 20-year window. Sites in one file form one region. GROUPINGS (comma-separated:
region, beta, beta_const) sets the pooling groups: the region, classes of the site's posterior-mean
beta (terciles; small classes merged), or beta terciles within each constituent.

Per site: log10 values, at most one sample per calendar month (the one nearest the 15th), at least
200 months in the window. Three statistics share the calibration machinery of regional_lf.py:
  trend    ramp target, placebos W1..W8 in the denominator, W1..W24 in the likelihood
  pseudo1  target W1 (a slow cosine orthogonal to the ramp), denominator W2..W9, likelihood W2..W25
  pseudo2  target W2, denominator W3..W10, likelihood W3..W26
The pseudo-statistics carry no trend by construction, so their rejection rate is a direct check of
the calibration on real data: about 5% expected if the variogram + white model holds at the lowest
frequencies.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from benchmarks import competitors as CP
from fgta_stage1 import build_nuisance_design
from fgta_stage1.variograms import boxcox_variogram, pairwise_lags
from regional_lf import Q, QL, BGRID, RGRID, CGRID, EPS

NSIM = 10000
NW = QL + 2
STATS = {"trend": (0, list(range(1, Q + 1)), list(range(1, QL + 1))),
         "pseudo1": (1, list(range(2, Q + 2)), list(range(2, QL + 2))),
         "pseudo2": (2, list(range(3, Q + 3)), list(range(3, QL + 3)))}


def load_series(path, pcodes, y0, min_months=200):
    d = pd.read_csv(path, low_memory=False)
    d = d[d.USGSPCode.isin(pcodes)].copy()
    d["v"] = pd.to_numeric(d.ResultMeasureValue, errors="coerce")
    d["nd"] = d.ResultDetectionConditionText.fillna("").str.contains("Not Detected")
    d["date"] = pd.to_datetime(d.ActivityStartDate, errors="coerce")
    d = d[d.date.notna() & (d.date.dt.year >= y0) & (d.date.dt.year < y0 + 20)]
    d["rank"] = d.USGSPCode.map({p: i for i, p in enumerate(pcodes)})
    out = {}
    for site, g in d.groupby("MonitoringLocationIdentifier"):
        pos = g.v[(g.v > 0) & ~g.nd]
        if pos.empty:
            continue
        g = g.assign(v=np.where(g.nd, 0.5 * pos.min(), g.v))          # non-detects: half the site minimum
        g = g[g.v > 0]
        g = g[g["rank"] == g.groupby("date")["rank"].transform("min")]   # preferred parameter code per day
        day = g.groupby("date").v.median()
        frame = pd.DataFrame({"v": day.values, "date": day.index})
        frame["ym"] = frame.date.dt.year * 12 + frame.date.dt.month
        frame["off"] = (frame.date.dt.day - 15).abs()
        m = frame.sort_values("off").groupby("ym").first().sort_values("date")
        if len(m) < min_months:
            continue
        t = (m.date - pd.Timestamp(year=y0, month=1, day=1)).dt.days.values.astype(float)
        out[site] = (t, np.log10(m.v.values))
    return out


def site_pass1(args):
    site, t, y = args
    X0 = build_nuisance_design(t, harmonics=2)
    s = t - t.mean(); s = s / (s.max() - s.min())
    X = np.column_stack([X0, s])
    a = np.linalg.pinv(X)[-1]
    u = (t - t.min()) / (t.max() - t.min())
    Cc = np.column_stack([np.cos(np.pi * j * u) for j in range(1, NW + 6)])
    Cr = Cc - X @ np.linalg.lstsq(X, Cc, rcond=None)[0]
    W = np.linalg.qr(Cr)[0][:, :NW] * np.linalg.norm(a)
    C = np.column_stack([a, W])
    lag = pairwise_lags(t)
    S = {}
    for b in BGRID:
        Gm = boxcox_variogram(lag, beta=float(b), alpha_f=2.0, tau0=1.0)
        S9 = -(C.T @ Gm @ C); S9 = 0.5 * (S9 + S9.T)
        S[b] = S9 / np.mean(np.diag(S9)[1:Q + 1])
    z = C.T @ y
    res = {"site": site, "n": t.size, "years": (t.max() - t.min()) / 365.25, "z": z, "S": S}
    for name, (i, D, Lc) in STATS.items():
        p = z[Lc]
        ll = np.empty((len(BGRID), len(RGRID)))
        for ib, b in enumerate(BGRID):
            M0 = S[b][np.ix_(Lc, Lc)]
            for ir, r in enumerate(RGRID):
                M = M0 + (r + 1e-10) * np.eye(len(Lc))
                ll[ib, ir] = -0.5 * (len(Lc) * np.log(p @ np.linalg.solve(M, p) / len(Lc)) + np.linalg.slogdet(M)[1])
        res[f"ll_{name}"] = ll
        res[f"t_{name}"] = z[i] / np.sqrt(np.mean(z[D] ** 2))
    res["mk_p"] = CP.mann_kendall(t, y)["p_value"]
    res["sk_p"] = CP.seasonal_kendall(t, y)["p_value"]
    res["th"] = z[0]
    return res


def weights(lls):
    """Regional EB weights over the (beta, r) grid for each site; mirrors regional_lf.calibrate."""
    lls = np.array(lls)
    L = np.exp(lls - lls.max(axis=(1, 2), keepdims=True))
    pi = np.full(L.shape[1:], 1.0 / len(RGRID))
    for _ in range(200):
        post = L * pi[None]; post /= post.sum(axis=2, keepdims=True); pi = post.mean(axis=0)
    marg = np.log((L * pi[None]).sum(axis=2)).sum(axis=0)
    pb = np.exp(marg - marg.max()); pb /= pb.sum()
    pj = np.full(L.shape[1:], 1.0 / L[0].size)
    for _ in range(300):
        post = L * pj[None]; post /= post.sum(axis=(1, 2), keepdims=True); pj = post.mean(axis=0)
    flat = np.full_like(pj, 1.0 / pj.size)
    out = []
    for k in range(len(L)):
        wr = L[k] * pi; wr_b = wr / wr.sum(axis=1, keepdims=True)
        Wh = L[k] * pj; Wh /= Wh.sum()
        Wr = L[k] * ((1 - EPS) * pj + EPS * flat); Wr /= Wr.sum()
        out.append({"single_bayes": L[k] / L[k].sum(), "eb_b": wr_b * pb[:, None], "hier": Wh, "rob": Wr,
                    "b_single": BGRID[np.unravel_index(np.argmax(lls[k]), lls[k].shape)[0]],
                    "b_eb": BGRID[int(np.argmax(marg))], "b_hier": float((Wh.sum(axis=1) * BGRID).sum())})
    return out


def site_pass2(args):
    S, wts = args
    rng = np.random.default_rng(12345)
    out = {}
    for name, (i, D, _) in STATS.items():
        idx = [i] + D
        Z = rng.standard_normal((NSIM, len(idx)))
        tp = {m: np.zeros_like(CGRID) for m in ("single_bayes", "eb_b", "hier", "rob")}
        for ib, b in enumerate(BGRID):
            Sb = S[b][np.ix_(idx, idx)]
            for ir, r in enumerate(RGRID):
                ws = {m: wts[name][m][ib, ir] for m in tp}
                if max(ws.values()) < 1e-7:
                    continue
                x = Z @ np.linalg.cholesky(Sb + (r + 1e-10) * np.eye(len(idx))).T
                tt = np.sort(np.abs(x[:, 0] / np.sqrt(np.mean(x[:, 1:] ** 2, axis=1))))
                p = 1.0 - np.searchsorted(tt, CGRID, side="right") / NSIM
                for m, w in ws.items():
                    tp[m] += w * p
        for m, v in tp.items():
            out[f"c_{m}_{name}"] = float(CGRID[min(int(np.searchsorted(-v, -0.05)), CGRID.size - 1)])
        out[f"c_max_{name}"] = max(out[f"c_eb_b_{name}"], out[f"c_single_bayes_{name}"])
    return out


CLASS_Q = (1 / 3, 2 / 3)           # beta classes (GROUPINGS=beta / beta_const): terciles within the group
MIN_GROUP = 8


def beta_classes(lls, prefix):
    """Class of each site's posterior-mean beta (flat prior), small classes merged into a neighbour."""
    bm = np.array([(np.exp(ll - ll.max()).sum(axis=1) / np.exp(ll - ll.max()).sum() * BGRID).sum() for ll in lls])
    prefix = np.array(prefix)
    cls = np.zeros(len(bm), dtype=int)
    for p in set(prefix):
        m = prefix == p
        cls[m] = np.digitize(bm[m], np.quantile(bm[m], CLASS_Q))
    lab = np.array([f"{p}|b{c}" for p, c in zip(prefix, cls)])
    for p in sorted(set(prefix)):
        while True:
            m = prefix == p
            names, counts = np.unique(lab[m], return_counts=True)
            if len(names) < 2 or counts.min() >= MIN_GROUP:
                break
            small = names[np.argmin(counts)]
            cnt = {int(n.split("|b")[1]): c for n, c in zip(names, counts)}
            ks = sorted(cnt); j = ks.index(int(small.split("|b")[1]))
            nbrs = [ks[i] for i in (j - 1, j + 1) if 0 <= i < len(ks)]
            nb = min(nbrs, key=lambda x: cnt[x])                          # neighbour with fewer sites
            lab[lab == small] = f"{p}|b{nb}"
    return lab, bm


if __name__ == "__main__":
    outpath = sys.argv[1]
    groupings = os.environ.get("GROUPINGS", "region").split(",")
    sites = []
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1)
        path, pc, y0 = rest.split(":")
        series = load_series(path, [int(p) for p in pc.split("+")], int(y0))
        print(f"{name}: {len(series)} sites with >= 200 months in {y0}-{int(y0) + 19}", flush=True)
        if len(series) < 5:
            print("  skipped: fewer than 5 sites", flush=True)
            continue
        sites += [(name, s, t, y) for s, (t, y) in series.items()]
    region = np.array([r for r, *_ in sites])
    const = np.array([r.split("_")[0] for r in region])
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as ex:
        p1 = list(ex.map(site_pass1, [(s, t, y) for _, s, t, y in sites]))
        rows = [{"region": region[k], "const": const[k], "site": r["site"], "n": r["n"], "years": r["years"],
                 "th": r["th"], "mk_p": r["mk_p"], "sk_p": r["sk_p"], **{f"t_{st}": r[f"t_{st}"] for st in STATS}}
                for k, r in enumerate(p1)]
        for gname in groupings:
            labels = {}
            for st in STATS:
                lls = [r[f"ll_{st}"] for r in p1]
                if gname == "region":
                    labels[st] = region
                else:
                    labels[st], bm = beta_classes(lls, ["all"] * len(lls) if gname == "beta" else list(const))
                    for k in range(len(rows)):
                        rows[k][f"bpost_{st}"] = bm[k]
            W = {st: [None] * len(p1) for st in STATS}
            for st in STATS:
                for g in np.unique(labels[st]):
                    idx = np.where(labels[st] == g)[0]
                    for k, w in zip(idx, weights([p1[k][f"ll_{st}"] for k in idx])):
                        W[st][k] = w
            p2 = list(ex.map(site_pass2, [(r["S"], {st: W[st][k] for st in STATS}) for k, r in enumerate(p1)]))
            for k in range(len(rows)):
                for st in STATS:
                    rows[k][f"group_{st}_{gname}"] = labels[st][k]
                    rows[k][f"b_eb_{st}_{gname}"] = W[st][k]["b_eb"]
                rows[k].update({f"{key}_{gname}": v for key, v in p2[k].items()})
            print(f"grouping {gname}: groups per statistic", {st: len(np.unique(labels[st])) for st in STATS}, flush=True)
            pd.DataFrame(rows).to_csv(outpath, index=False)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    g0 = groupings[0]
    print("\nRejection rate % (pseudo = no trend by construction; 5% expected). 'single' needs no grouping.")
    tab = []
    for c, h in list(d.groupby("const")) + [("ALL", d)]:
        r = {"const": c, "sites": len(h)}
        for st in STATS:
            r[f"{st}:single"] = 100 * np.mean(np.abs(h[f"t_{st}"]) > h[f"c_single_bayes_{st}_{g0}"])
            for gname in groupings:
                for m in ("eb_b", "hier", "max"):
                    r[f"{st}:{m}[{gname}]"] = 100 * np.mean(np.abs(h[f"t_{st}"]) > h[f"c_{m}_{st}_{gname}"])
        r["trend:SK"] = 100 * np.mean(h.sk_p < 0.05)
        tab.append(r)
    print(pd.DataFrame(tab).set_index("const").round(1).T.to_string())
