"""Regional low-frequency calibration of trend tests (exploratory prototype; plan Appendix C [P1]).

Usage: python benchmarks/exploratory/regional_lf.py N_REGIONS [SCENARIO_LETTERS]   (writes $OUT)
Then:  python benchmarks/exploratory/regional_lf_summary.py regional_lf.csv


Per site: OLS trend estimate th = a'y and q placebo projections p = W'y (slow cosines orthogonal to
the seasonal nuisance and the ramp, scaled to |a|). Statistic t = th / sqrt(mean(p^2)).
Its null law depends on the record-scale spectral slope. The slope is estimated from the placebos,
with FGTA's Box-Cox variogram plus a white component (aliasing + lab noise) as the model:
  - single:   each site alone
  - regional: placebo likelihood pooled over the K sites of a region (common beta, per-site
              white share and scale)
Critical values come from the model at the estimated beta (plug-in) or at the upper end of the
regional 90% profile interval (conservative). Oracle: the model at the true beta.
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
QL = 24        # placebos in the calibration likelihood (about 6 months to 12 years)
BGRID = np.round(np.arange(0.05, 2.61, 0.05), 2)
RGRID = np.concatenate([[0.0], np.logspace(-3, 2, 21)])
NSIM = 20000


def design(t):
    X0 = build_nuisance_design(t, harmonics=2)
    s = t - t.mean(); s = s / (s.max() - s.min())
    X = np.column_stack([X0, s])
    a = np.linalg.pinv(X)[-1]
    u = (t - t.min()) / (t.max() - t.min())
    Cc = np.column_stack([np.cos(np.pi * j * u) for j in range(1, QL + 4)])
    Cr = Cc - X @ np.linalg.lstsq(X, Cc, rcond=None)[0]
    U = np.linalg.qr(Cr)[0][:, :QL]                 # frequency-ordered orthonormal placebos
    W = U * np.linalg.norm(a)                       # all QL; the test uses the first Q
    C = np.column_stack([a, W])
    lag = pairwise_lags(t)
    S = {}
    for b in BGRID:
        Gm = boxcox_variogram(lag, beta=float(b), alpha_f=2.0, tau0=1.0)
        S9 = -(C.T @ Gm @ C); S9 = 0.5 * (S9 + S9.T)
        m = np.mean(np.diag(S9)[1:Q + 1])
        S[b] = S9 / m                                  # placebo block normalised to mean variance 1
    return s, a, W, S


def crit_table(S, rng):
    """95% two-sided critical value of t under N(0, S9(beta) + r I) for every (beta, r) on the grid."""
    Z = rng.standard_normal((NSIM, Q + 1))
    tab = np.empty((len(BGRID), len(RGRID)))
    for i, b in enumerate(BGRID):
        for j, r in enumerate(RGRID):
            L = np.linalg.cholesky(S[b][:Q + 1, :Q + 1] + (r + 1e-10) * np.eye(Q + 1))
            x = Z @ L.T
            tt = x[:, 0] / np.sqrt(np.mean(x[:, 1:] ** 2, axis=1))
            tab[i, j] = np.quantile(np.abs(tt), 0.95)
            TAIL[(i, j)] = np.sort(np.abs(tt))
    return tab


TAIL = {}
CGRID = np.exp(np.linspace(np.log(1.5), np.log(60.0), 400))


def tailprob(i, j):
    """P(|t| > c) on CGRID under grid point (beta_i, r_j)."""
    srt = TAIL[(i, j)]
    return 1.0 - np.searchsorted(srt, CGRID, side="right") / srt.size


def mixture_crit(W):
    """95% critical value of the mixture sum_{i,j} W[i,j] * law(i,j) (W sums to 1)."""
    tp = np.zeros_like(CGRID)
    for (i, j), w in zip(zip(*np.nonzero(W > 1e-6)), W[W > 1e-6]):
        tp += w * TP[(i, j)]
    k = int(np.searchsorted(-tp, -0.05))
    return float(CGRID[min(k, CGRID.size - 1)])


def site_loglik(p, S):
    """Profile log-likelihood of the placebos over (beta, r), sigma^2 profiled: array [beta, r]."""
    ll = np.empty((len(BGRID), len(RGRID)))
    for i, b in enumerate(BGRID):
        M0 = S[b][1:, 1:]
        for j, r in enumerate(RGRID):
            M = M0 + (r + 1e-10) * np.eye(QL)
            sgn, logdet = np.linalg.slogdet(M)
            quad = p @ np.linalg.solve(M, p)
            ll[i, j] = -0.5 * (QL * np.log(quad / QL) + logdet)
    return ll


_CACHE = {}
TP = {}


def mask_objects(t_key, t):
    if t_key not in _CACHE:
        s, a, W, S = design(t)
        tab = crit_table(S, np.random.default_rng(12345))
        for key in TAIL: TP[key] = tailprob(*key)
        _CACHE[t_key] = (s, a, W, S, tab)
    return _CACHE[t_key]


def region(args):
    scen, reg = args
    rng = np.random.default_rng(7919 * reg + zlib.crc32(scen["name"].encode()) % 100003)
    K = scen.get("K", 30)
    t = G.make_mask("monthly", rng=rng)
    s, a, W, S, tab = mask_objects("monthly", t)
    thetas = np.array(([0.0] * 2 + [1.0, 2.0, 3.0]) * (K // 5) + [0.0] * (K % 5))[:K]
    if scen.get("beta_sd", 0) > 0:
        betas = np.clip(rng.normal(scen["beta"], scen["beta_sd"], K), 0.3, 1.9)
    else:
        betas = np.full(K, scen["beta"])
    u = (t - t.min()) / (t.max() - t.min())
    hump = scen.get("hump", 0.0) * np.sin(np.pi * u)
    rows, lls = [], []
    for k in range(K):
        e = G.generate("spectral", t, float(betas[k]), rng=rng)
        f = rng.uniform(0.0, 0.4)
        noise = np.sqrt(1 - f) * e + np.sqrt(f) * rng.standard_normal(t.size)
        y = thetas[k] * s + noise + hump
        th = a @ y; p = W.T @ y
        tstat = th / np.sqrt(np.mean(p[:Q] ** 2))
        ll = site_loglik(p, S)
        lls.append(ll)
        ib, ir = np.unravel_index(np.argmax(ll), ll.shape)
        bi_true = int(np.argmin(np.abs(BGRID - betas[k])))
        ir_true = int(np.argmax(ll[bi_true]))
        mk = CP.mann_kendall(t, y)["p_value"]
        rows.append(dict(scen=scen["name"], reg=reg, k=k, beta=betas[k], theta=thetas[k], t=tstat,
                         c_single=tab[ib, ir], b_single=BGRID[ib], c_oracle=tab[bi_true, ir_true], mk_p=mk))
    prof = np.array([ll.max(axis=1) for ll in lls]).sum(axis=0)       # regional profile over beta
    ib = int(np.argmax(prof))
    ok = 2 * (prof[ib] - prof) <= 2.706                                 # 90% two-sided interval
    ib_hi = int(np.max(np.where(ok)[0]))
    # empirical Bayes: regional prior pi over r (EM, NPMLE on the grid) and regional posterior over beta
    L = np.exp(np.array(lls) - np.array(lls).max(axis=(1, 2), keepdims=True))   # [k, beta, r], per-site scaled
    pi = np.full((len(BGRID), len(RGRID)), 1.0 / len(RGRID))                    # prior over r, per beta
    for _ in range(200):
        post = L * pi[None]; post /= post.sum(axis=2, keepdims=True)
        pi = post.mean(axis=0)
    marg = np.log((L * pi[None]).sum(axis=2)).sum(axis=0)                        # regional log marginal over beta
    pb = np.exp(marg - marg.max()); pb /= pb.sum()
    ib_eb = int(np.argmax(marg))
    for k, row in enumerate(rows):
        ll = lls[k]
        row.update(b_reg=BGRID[ib], b_reg_hi=BGRID[ib_hi],
                   c_reg=tab[ib, int(np.argmax(ll[ib]))], c_reg_hi=tab[ib_hi, int(np.argmax(ll[ib_hi]))])
        wr = L[k] * pi; wr_b = wr / wr.sum(axis=1, keepdims=True)                  # site posterior over r given beta
        W1 = np.zeros_like(wr); W1[ib_eb] = wr_b[ib_eb]                             # beta at regional EB estimate
        W2 = wr_b * pb[:, None]                                                     # beta integrated over regional posterior
        Ws = L[k] / L[k].sum()                                                      # single site, flat prior, no pooling
        row.update(b_eb=BGRID[ib_eb], c_eb=mixture_crit(W1), c_eb_b=mixture_crit(W2), c_single_bayes=mixture_crit(Ws))
    # hierarchical: joint regional prior over (beta, r) by EM (NPMLE on the grid); each site keeps its own beta
    pj = np.full(L.shape[1:], 1.0 / L[0].size)
    for _ in range(300):
        post = L * pj[None]; post /= post.sum(axis=(1, 2), keepdims=True)
        pj = post.mean(axis=0)
    for k, row in enumerate(rows):
        Wk = L[k] * pj; Wk /= Wk.sum()
        row.update(c_hier=mixture_crit(Wk), b_hier=float((Wk.sum(axis=1) * BGRID).sum()))
    return rows


SCEN = [
    dict(name="A_beta1.0", beta=1.0),
    dict(name="B_beta1.0_sd0.2", beta=1.0, beta_sd=0.2),
    dict(name="C_beta1.0_hump", beta=1.0, hump=1.0),
    dict(name="D_beta1.5", beta=1.5),
    dict(name="E_beta0.5", beta=0.5),
    dict(name="F_beta1.0_K10", beta=1.0, K=10),
]

if __name__ == "__main__":
    import pandas as pd
    nreg = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    out = os.environ.get("OUT", "regional_lf.csv")
    jobs = [(sc, r) for sc in SCEN if (only is None or sc["name"][0] in only)
            for r in range(nreg if sc.get("K", 30) == 30 else 3 * nreg)]
    t0 = time.time(); allrows = []
    with ProcessPoolExecutor(4) as ex:
        for i, rows in enumerate(ex.map(region, jobs, chunksize=1)):
            allrows += rows
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {i+1}/{len(jobs)} regions  {el/60:.1f} min  eta {el/(i+1)*(len(jobs)-i-1)/60:.1f} min", flush=True)
                pd.DataFrame(allrows).to_csv(out, index=False)
    d = pd.DataFrame(allrows); d.to_csv(out, index=False)
    print("done", len(d), "site-records")
