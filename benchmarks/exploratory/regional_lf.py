"""Regional low-frequency calibration of trend tests (exploratory prototype; plan Appendix C [P1]).

Usage:
  python benchmarks/exploratory/regional_lf.py regions N_REGIONS [SCENARIO_LETTERS]   (writes $OUT)
  python benchmarks/exploratory/regional_lf.py lengths N_REGIONS [BETAS]              (writes $OUT)
  python benchmarks/exploratory/regional_lf.py freq N_REPS [BETAS]                   (writes $OUT)
  python benchmarks/exploratory/regional_lf_summary.py FILE.csv

Per site: OLS trend estimate th = a'y and QL placebo projections p = W'y (frequency-ordered slow
cosines orthogonal to the seasonal nuisance and the ramp, scaled to |a|). Statistic
t = th / sqrt(mean(p[:Q]^2)). Its null law depends on the record-scale spectrum, modelled as FGTA's
Box-Cox variogram plus a white component (aliasing + laboratory noise). Critical values come from
posterior-predictive mixtures of the null laws over a (beta, white share) grid:
  c_single_bayes  site alone, flat prior
  c_eb            regional empirical-Bayes prior over the white share, beta at the regional mode
  c_eb_b          as c_eb, beta integrated over the regional posterior
  c_hier          joint regional EB prior over (beta, white share); each site keeps its own beta
  c_rob           c_hier with a contaminated prior (1 - EPS) * regional + EPS * flat
  c_max           max(c_eb_b, c_single_bayes)
  c_oracle        plug-in at the true beta and the site's own white-share estimate (reference)
"""
import os, sys, time, zlib
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from benchmarks import generators as G
from benchmarks import competitors as CP
from fgta_stage1 import build_nuisance_design
from fgta_stage1.variograms import boxcox_variogram, pairwise_lags

Q = 8          # placebos in the test statistic
QL = 24        # placebos in the calibration likelihood
BGRID = np.round(np.arange(0.05, 2.61, 0.05), 2)
RGRID = np.concatenate([[0.0], np.logspace(-3, 2, 21)])
CGRID = np.exp(np.linspace(np.log(1.5), np.log(60.0), 400))
EPS = 0.25


def design(t):
    # one harmonic for quarterly sampling: the 2/yr sine is (nearly) degenerate there
    X0 = build_nuisance_design(t, harmonics=1 if np.median(np.diff(t)) > 60 else 2)
    s = t - t.mean(); s = s / (s.max() - s.min())       # unit total change over the record
    X = np.column_stack([X0, s])
    a = np.linalg.pinv(X)[-1]
    u = (t - t.min()) / (t.max() - t.min())
    Cc = np.column_stack([np.cos(np.pi * j * u) for j in range(1, QL + 4)])
    Cr = Cc - X @ np.linalg.lstsq(X, Cc, rcond=None)[0]
    W = np.linalg.qr(Cr)[0][:, :QL] * np.linalg.norm(a)
    C = np.column_stack([a, W])
    lag = pairwise_lags(t)
    S = {}
    for b in BGRID:
        Gm = boxcox_variogram(lag, beta=float(b), alpha_f=2.0, tau0=1.0)
        S9 = -(C.T @ Gm @ C); S9 = 0.5 * (S9 + S9.T)
        S[b] = S9 / np.mean(np.diag(S9)[1:Q + 1])
    return {"t": t, "s": s, "a": a, "W": W, "S": S}


def crit_table(S, nsim=20000, seed=12345):
    """Null law of t on the (beta, r) grid: 95% points and tail probabilities on CGRID."""
    Z = np.random.default_rng(seed).standard_normal((nsim, Q + 1))
    tab = np.empty((len(BGRID), len(RGRID)))
    TP = np.empty((len(BGRID), len(RGRID), CGRID.size))
    for i, b in enumerate(BGRID):
        for j, r in enumerate(RGRID):
            L = np.linalg.cholesky(S[b][:Q + 1, :Q + 1] + (r + 1e-10) * np.eye(Q + 1))
            x = Z @ L.T
            tt = np.sort(np.abs(x[:, 0] / np.sqrt(np.mean(x[:, 1:] ** 2, axis=1))))
            tab[i, j] = np.quantile(tt, 0.95)
            TP[i, j] = 1.0 - np.searchsorted(tt, CGRID, side="right") / nsim
    return tab, TP


def mixture_crit(W, TP):
    tp = np.tensordot(W, TP, axes=([0, 1], [0, 1]))
    k = int(np.searchsorted(-tp, -0.05))
    return float(CGRID[min(k, CGRID.size - 1)])


def site_loglik(p, S):
    ll = np.empty((len(BGRID), len(RGRID)))
    for i, b in enumerate(BGRID):
        M0 = S[b][1:, 1:]
        for j, r in enumerate(RGRID):
            M = M0 + (r + 1e-10) * np.eye(QL)
            ll[i, j] = -0.5 * (QL * np.log(p @ np.linalg.solve(M, p) / QL) + np.linalg.slogdet(M)[1])
    return ll


_CACHE = {}


def objects(key, t, nsim=20000):
    if key not in _CACHE:
        D = design(t)
        D["tab"], D["TP"] = crit_table(D["S"], nsim)
        _CACHE[key] = D
    return _CACHE[key]


def calibrate(lls, TPs, tabs, true_betas):
    """All critical-value variants for the K sites of one region (same (beta, r) grid)."""
    lls = np.array(lls)
    L = np.exp(lls - lls.max(axis=(1, 2), keepdims=True))
    K = len(L)
    pi = np.full((len(BGRID), len(RGRID)), 1.0 / len(RGRID))
    for _ in range(200):
        post = L * pi[None]; post /= post.sum(axis=2, keepdims=True); pi = post.mean(axis=0)
    marg = np.log((L * pi[None]).sum(axis=2)).sum(axis=0)
    pb = np.exp(marg - marg.max()); pb /= pb.sum()
    ib_eb = int(np.argmax(marg))
    pj = np.full(L.shape[1:], 1.0 / L[0].size)
    for _ in range(300):
        post = L * pj[None]; post /= post.sum(axis=(1, 2), keepdims=True); pj = post.mean(axis=0)
    flat = np.full_like(pj, 1.0 / pj.size)
    out = []
    for k in range(K):
        wr = L[k] * pi; wr_b = wr / wr.sum(axis=1, keepdims=True)
        W1 = np.zeros_like(wr); W1[ib_eb] = wr_b[ib_eb]
        W2 = wr_b * pb[:, None]
        Ws = L[k] / L[k].sum()
        Wh = L[k] * pj; Wh /= Wh.sum()
        Wr = L[k] * ((1 - EPS) * pj + EPS * flat); Wr /= Wr.sum()
        bi = int(np.argmin(np.abs(BGRID - true_betas[k])))
        c = dict(c_single_bayes=mixture_crit(Ws, TPs[k]), c_eb=mixture_crit(W1, TPs[k]),
                 c_eb_b=mixture_crit(W2, TPs[k]), c_hier=mixture_crit(Wh, TPs[k]),
                 c_rob=mixture_crit(Wr, TPs[k]), c_oracle=tabs[k][bi, int(np.argmax(lls[k][bi]))],
                 b_eb=BGRID[ib_eb], b_hier=float((Wh.sum(axis=1) * BGRID).sum()))
        c["c_max"] = max(c["c_eb_b"], c["c_single_bayes"])
        out.append(c)
    return out


def region(args):
    scen, reg = args
    rng = np.random.default_rng(7919 * reg + zlib.crc32(scen["name"].encode()) % 100003)
    K = scen.get("K", 30)
    per_site_mask = scen.get("mask", "monthly") != "monthly"
    t0 = G.make_mask("monthly", rng=rng)
    thetas = np.array(([0.0] * 2 + [1.0, 2.0, 3.0]) * (K // 5) + [0.0] * (K % 5))[:K]
    if "beta_unif" in scen:                               # heterogeneous regions (scenarios N, O)
        betas = rng.uniform(*scen["beta_unif"], K)
    elif "beta_mix" in scen:
        vals, wts = zip(*scen["beta_mix"])
        betas = rng.choice(vals, size=K, p=wts)
    elif scen.get("beta_sd", 0) > 0:
        betas = np.clip(rng.normal(scen["beta"], scen["beta_sd"], K), 0.3, 1.9)
    else:
        betas = np.full(K, scen["beta"])
    rho = scen.get("corr", 0.0)
    common = G.generate("spectral", t0, scen["beta"], rng=rng) if rho > 0 else 0.0
    rows, lls, TPs, tabs = [], [], [], []
    for k in range(K):
        if per_site_mask:
            t = G.make_mask(scen["mask"], rng=rng)
            D = objects(("site", reg, k, scen["name"]), t, nsim=scen.get("nsim", 6000))
            _CACHE.clear()
        else:
            t = t0; D = objects(("monthly", t.size), t)
        e = G.generate("spectral", t, float(betas[k]), rng=rng)
        if rho > 0:
            e = np.sqrt(rho) * common + np.sqrt(1 - rho) * e
        f = rng.uniform(0.0, 0.4)
        noise = np.sqrt(1 - f) * e + np.sqrt(f) * rng.standard_normal(t.size)
        u = (t - t.min()) / (t.max() - t.min())
        y = thetas[k] * D["s"] + noise + scen.get("hump", 0.0) * np.sin(np.pi * u)
        if scen.get("season_jitter", 0.0) > 0:          # seasonal cycle whose amplitude and phase vary by year
            yr = np.floor(t / 365.25).astype(int); ny = yr.max() + 1
            amp = scen["season_jitter"] * (1 + 0.3 * rng.standard_normal(ny))
            ph = 0.5 * rng.standard_normal(ny)
            y = y + amp[yr] * np.cos(2 * np.pi * t / 365.25 - ph[yr])
        if scen.get("round_step", 0.0) > 0:             # laboratory reporting resolution
            y = np.round(y / scen["round_step"]) * scen["round_step"]
        p = D["W"].T @ y
        lls.append(site_loglik(p, D["S"])); TPs.append(D["TP"]); tabs.append(D["tab"])
        rows.append(dict(scen=scen["name"], reg=reg, k=k, beta=betas[k], theta=thetas[k],
                         t=(D["a"] @ y) / np.sqrt(np.mean(p[:Q] ** 2)), mk_p=CP.mann_kendall(t, y)["p_value"]))
    for row, c in zip(rows, calibrate(lls, TPs, tabs, betas)):
        row.update(c)
    if scen.get("classes"):                               # pool within classes of the site's posterior-mean beta
        bm = np.array([(np.exp(ll - ll.max()).sum(axis=1) / np.exp(ll - ll.max()).sum() * BGRID).sum() for ll in lls])
        cls = merge_small(np.digitize(bm, np.quantile(bm, CLASS_Q)), MIN_GROUP)
        for c in np.unique(cls):
            idx = np.where(cls == c)[0]
            out = calibrate([lls[i] for i in idx], [TPs[i] for i in idx], [tabs[i] for i in idx], betas[idx])
            for i, cc in zip(idx, out):
                rows[i].update({f"{key}_cls": v for key, v in cc.items() if key.startswith(("c_eb", "c_hier", "c_rob", "c_max", "b_eb"))},
                               bpost=bm[i], cls=int(c))
    return rows


CLASS_Q = (1 / 3, 2 / 3)          # beta classes: terciles of the sites' posterior-mean beta
MIN_GROUP = 8


def merge_small(cls, m):
    """Merge classes with fewer than m sites into the smaller adjacent class until none remain."""
    cls = cls.copy()
    while True:
        ks, cnt = np.unique(cls, return_counts=True)
        if len(ks) < 2 or cnt.min() >= m:
            return cls
        j = int(np.argmin(cnt))
        nbrs = [i for i in (j - 1, j + 1) if 0 <= i < len(ks)]
        cls[cls == ks[j]] = ks[min(nbrs, key=lambda i: cnt[i])]


LENGTHS = (150, 240, 300, 360)
DELTAS = (0.25, 0.5, 1.0)        # Mann-Kendall evaluated at these changes per decade (generator units)


def region_lengths(args):
    """Record-length study: 30-year records, statistics for the first 12.5/20/25/30 years."""
    beta, reg, K = args
    rng = np.random.default_rng(104729 * reg + int(round(100 * beta)))
    tfull = G.mask_regular_monthly(n=max(LENGTHS))
    Ds = {n: objects(("monthly", n), tfull[:n]) for n in LENGTHS}
    per_n = {n: ([], [], []) for n in LENGTHS}
    rows = []
    for k in range(K):
        e = G.generate("spectral", tfull, beta, rng=rng)
        f = rng.uniform(0.0, 0.4)
        noise = np.sqrt(1 - f) * e + np.sqrt(f) * rng.standard_normal(tfull.size)
        sd10 = float(np.std(noise[:120]))
        for n in LENGTHS:
            D = Ds[n]; x = noise[:n]; t = tfull[:n]
            p = D["W"].T @ x
            per_n[n][0].append(site_loglik(p, D["S"])); per_n[n][1].append(D["TP"]); per_n[n][2].append(D["tab"])
            T_yr = (t.max() - t.min()) / 365.25
            row = dict(beta=beta, reg=reg, k=k, n=n, years=round(n / 12, 1), sd10=sd10,
                       num=float(D["a"] @ x), den=float(np.sqrt(np.mean(p[:Q] ** 2))), T_yr=T_yr)
            for dlt in DELTAS:
                row[f"mk_p_{dlt}"] = CP.mann_kendall(t, x + dlt * T_yr / 10 * D["s"])["p_value"]
            row["mk_p_0"] = CP.mann_kendall(t, x)["p_value"]
            rows.append(row)
    for n in LENGTHS:
        cs = calibrate(*per_n[n], np.full(K, beta))
        for row, c in zip([r for r in rows if r["n"] == n], cs):
            row.update(c)
    return rows


FREQS = {"quarterly": 13, "monthly": 4, "fortnightly": 2, "weekly": 1}   # every k-th weekly sample
FREQ_YEARS = (12.5, 20.0, 25.0, 30.0)


def site_freq(args):
    """Sampling frequency vs record length: one site, all designs from one weekly 30-year series."""
    beta, rep = args
    rng = np.random.default_rng(15485863 * rep + int(round(100 * beta)))
    tw = np.arange(0.0, 30 * 365.25, 7.0)
    e = G.generate("spectral", tw, beta, rng=rng)
    f = rng.uniform(0.0, 0.4)
    x = np.sqrt(1 - f) * e + np.sqrt(f) * rng.standard_normal(tw.size)
    sd10 = float(np.std(x[tw < 3652.5]))
    rows = []
    for fname, kk in FREQS.items():
        for yrs in FREQ_YEARS:
            idx = np.arange(0, tw.size, kk); idx = idx[tw[idx] < yrs * 365.25]
            t = tw[idx]; D = objects(("freq", fname, yrs), t)
            p = D["W"].T @ x[idx]
            ll = site_loglik(p, D["S"]); Ws = np.exp(ll - ll.max()); Ws /= Ws.sum()
            rows.append(dict(beta=beta, rep=rep, freq=fname, years=yrs, n=t.size,
                             T_yr=(t.max() - t.min()) / 365.25, sd10=sd10, num=float(D["a"] @ x[idx]),
                             den=float(np.sqrt(np.mean(p[:Q] ** 2))), c_single_bayes=mixture_crit(Ws, D["TP"])))
    return rows


SCEN = [
    dict(name="A_beta1.0", beta=1.0),
    dict(name="B_beta1.0_sd0.2", beta=1.0, beta_sd=0.2),
    dict(name="C_beta1.0_hump", beta=1.0, hump=1.0),
    dict(name="D_beta1.5", beta=1.5),
    dict(name="E_beta0.5", beta=0.5),
    dict(name="F_beta1.0_K10", beta=1.0, K=10),
    dict(name="G_beta1.0_corr0.3", beta=1.0, corr=0.3),
    dict(name="H_beta1.0_corr0.6", beta=1.0, corr=0.6),
    dict(name="I_beta1.0_jittered_masks", beta=1.0, mask="jittered_gaps", nsim=6000),
    dict(name="J_beta1.0_sd0.3", beta=1.0, beta_sd=0.3),
    dict(name="K_beta1.0_season_jitter", beta=1.0, season_jitter=1.0),
    dict(name="L_beta1.0_round0.5", beta=1.0, round_step=0.5),
    dict(name="M_beta1.0_round1.0", beta=1.0, round_step=1.0),
    dict(name="N_beta_unif0.4-1.9_classes", beta=1.0, beta_unif=(0.4, 1.9), K=90, classes=True),
    dict(name="O_beta_mix0.7-1.6_classes", beta=1.0, beta_mix=((0.7, 0.8), (1.6, 0.2)), K=60, classes=True),
]

if __name__ == "__main__":
    import pandas as pd
    mode = sys.argv[1]
    nreg = int(sys.argv[2])
    out = os.environ.get("OUT", f"regional_lf_{mode}.csv")
    if mode == "regions":
        only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
        sc = [s for s in SCEN if only is None or s["name"][0] in only]
        jobs = [(s, r) for s in sc for r in range(3 * nreg if s.get("K", 30) == 10 else nreg)]
        fn = region
    elif mode == "lengths":
        betas = [float(b) for b in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.5, 0.8, 1.0, 1.2, 1.5]
        jobs = [(b, r, 30) for b in betas for r in range(nreg)]
        fn = region_lengths
    else:                                   # freq: nreg = replicates per beta
        betas = [float(b) for b in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.5, 1.0, 1.5]
        jobs = [(b, r) for b in betas for r in range(nreg)]
        fn = site_freq
    t0 = time.time(); allrows = []
    with ProcessPoolExecutor(4) as ex:
        for i, rows in enumerate(ex.map(fn, jobs, chunksize=1)):
            allrows += rows
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                el = time.time() - t0
                print(f"  {i+1}/{len(jobs)} regions  {el/60:.1f} min  eta {el/(i+1)*(len(jobs)-i-1)/60:.1f} min", flush=True)
                pd.DataFrame(allrows).to_csv(out, index=False)
    print("done", len(allrows), "rows")
