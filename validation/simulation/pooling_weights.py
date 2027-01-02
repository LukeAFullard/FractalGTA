"""Pooled regional trends with weights computed exactly from the noise model, instead of from the bootstrap draws.

Protocol: validation/simulation/POOLING_WEIGHTS_PROTOCOL.md. Three sets of weights are applied to the SAME draws:
  draws  the present ones: the correlation of the sites' trend errors is estimated from the B bootstrap draws
  exact  E: the same correlation, computed from the fitted noise model
  iv     W: the correlation ignored (inverse-variance weights); for comparison only

Usage
    python pooling_weights.py gates OUT [workers]     G1, G2
    python pooling_weights.py sim   OUT [workers]     false positives, coverage, power, accuracy (resumable)
    python pooling_weights.py seeds OUT [workers]     the same region with other seeds (resumable)
    python pooling_weights.py seeds20 OUT [workers]   the fallback F for 20 rivers (resumable)
    python pooling_weights.py score OUT               the tables and the criteria
"""
import copy
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regional_pooling as rp  # noqa: E402

import fgta_wq as fw  # noqa: E402
from fgta_wq.covariance import acf_row  # noqa: E402
from fgta_wq.regional import _regional_draws, _regional_pool  # noqa: E402

ALPHA, LEVEL = 0.05, 0.95                    # test level; level of the intervals
B, PILOT = 199, 200                          # draws (as in docs/validation.md section 8); pilot draws (package default)
NULLS = {8: ("indep", "coh05", "coh08", "twoscale", "storage"), 20: ("coh05", "twoscale", "storage")}
N_NULL, N_TREND, TREND = 500, 300, 1.0
SEED0 = 50_000_000                           # new regions: section 8 used seeds below 2 million
N_SEED_REGIONS, N_SEEDS = 20, 10
GATE = dict(regions=10, K=8, B1=5000, B2=2000, pairs=0.93, z=2.0, zmax=5.0, bias=0.03, est=0.1, share=0.9)
S1 = {"common": 0.05, "random": 0.10}        # largest accepted SD over seeds, in standard errors
X_FALLBACK, FALLBACK_K = 0.05, (8,)         # F: accepted SD of the estimate (sets its draws); sizes it is run for
JITTER = 1e-10                               # relative; keeps the Cholesky factors of near-singular covariances real
RATIO = (0.8, 1.25)                          # accepted observed / predicted SD (amendment 10)
S1_SHARE, S2_MARGIN, S3_RATIO = 0.90, 0.01, 1.02
ARMS = ("draws", "exact", "iv")
DEFAULTS = dict(rho="exchangeable", bias_correct=True, pilot=PILOT, propagate_rho=True, rho_resid="h1",
                null_beta="pooled", min_per_year=4, min_years=8, engines=None, M=fw.covariance.M_DEFAULT)


def gls_weights(st):
    """Per site: the weights a of the GLS estimate a'y of the signal, and its SD, at the null's noise parameters."""
    A, sd = [], []
    for i, e in enumerate(st.engs):
        t = np.rint(st.T[i]).astype(np.int64)
        C = (st.scale[i] ** 2 * acf_row(st.betas_fit[i], st.M)[np.abs(t[:, None] - t[None, :])]
             + st.sdn[i] ** 2 * np.eye(t.size))
        X = np.column_stack([st.X0s[i], st.X1s[i]])
        CiX = np.linalg.solve(C, X)
        V = np.linalg.inv(X.T @ CiX)
        A.append(CiX @ V[:, -1])
        sd.append(float(np.sqrt(V[-1, -1])))
    return A, np.array(sd)


def exact_corr(st, R=None):
    """Correlation of the sites' GLS estimates when the fractal parts of sites i and j have coherence R_ij: their
    cross-spectrum is R_ij sqrt(S_i S_j), so the cross-covariance is a power law with the mean of the two betas."""
    R = st.R if R is None else R
    A, sd = gls_weights(st)
    Rt = np.eye(st.K)
    tt = [np.rint(t).astype(np.int64) for t in st.T]
    for i in range(st.K):
        for j in range(i + 1, st.K):
            k = acf_row(0.5 * (st.betas_fit[i] + st.betas_fit[j]), st.M)[np.abs(tt[i][:, None] - tt[j][None, :])]
            Rt[i, j] = Rt[j, i] = (R[i, j] * st.scale[i] * st.scale[j] * (A[i] @ k @ A[j])) / (sd[i] * sd[j])
    return Rt


def pool_arms(st, arms=ARMS):
    """Each set of weights on the same draws (and the same random between-site effects)."""
    rng, out = st.rng, {}
    for a in arms:
        st.rng = copy.deepcopy(rng)
        out[a] = _regional_pool(st, {"draws": None, "exact": exact_corr(st) if a == "exact" else None,
                                     "iv": np.eye(st.K)}[a])
    return out


def rows_of(res, **key):
    return [dict(key, arm=a, model=m, est=e.estimate, se=e.se, p=e.p, lo=e.ci(LEVEL)[0], hi=e.ci(LEVEL)[1],
                 tau=e.tau, rho=r.rho_exchangeable, wmin=min(s.weight_common for s in r.sites))
            for a, r in res.items() for m, e in (("common", r.common), ("random", r.random))]


def region_seed(dgp, trend, K, i):
    return SEED0 + 7919 * i + zlib.crc32(f"weights{dgp}{trend}{K}".encode()) % 1_000_000


# ------------------------------------------------------------------------------------------------ jobs
def gate_region(a):
    dgp, i = a
    s = region_seed(dgp, 0, GATE["K"], 90_000 + i)
    sites, _, _ = rp.gen(dgp, 0, s, GATE["K"])
    st = _regional_draws(sites, B=GATE["B2"], rng=[s, 1], **{**DEFAULTS, "propagate_rho": False})
    Rx = exact_corr(st)
    A, _ = gls_weights(st)
    E = fw.simulate_joint_noise(st.T, st.betas_fit, st.scale, st.sdn, st.R, GATE["B1"], np.random.default_rng([s, 2]), st.M)
    Rs = np.corrcoef(np.array([w @ e for w, e in zip(A, E)]))
    Rr = np.corrcoef(st.star[..., 2].T)
    r = pool_arms(st, ("draws", "exact"))
    d = (r["draws"].common.estimate - r["exact"].common.estimate) / r["exact"].common.se
    iu = np.triu_indices(st.K, 1)
    return [dict(dgp=dgp, region=i, i=x, j=y, exact=Rx[x, y], simulated=Rs[x, y], refitted=Rr[x, y], d_common=d)
            for x, y in zip(*iu)]


def sim_region(a):
    dgp, trend, K, i = a
    s = region_seed(dgp, trend, K, i)
    sites, slopes, _ = rp.gen(dgp, trend, s, K)
    return rows_of(pool_arms(_regional_draws(sites, B=B, rng=[s, 1], **DEFAULTS)), dgp=dgp, trend=trend, K=K, i=i,
                   true=float(slopes.mean()))


def pool_separate(st, n):
    """F: the first n draws form the null, the others give the correlation for the weights."""
    st = copy.copy(st)
    extra, st.star, st.B = st.star[n:], st.star[:n], n
    return _regional_pool(st, np.corrcoef(extra[..., 2].T))


def fast_draws(st, n, rng, chunk=500):
    """t statistics of n further null draws, from the same distribution as _regional_draws but drawn at the sample
    dates only, with the covariance that gate G1 checks. One coherence rho a draw: shared part sqrt(rho), own part
    sqrt(1 - rho); draws with rho < 0 use the package's sampler. Returns (n, K)."""
    tt = [np.rint(t).astype(np.int64) for t in st.T]
    at = np.concatenate([[0], np.cumsum([t.size for t in tt])])
    C = np.empty((at[-1], at[-1]))
    own = []
    for i in range(st.K):
        for j in range(i, st.K):
            k = acf_row(0.5 * (st.betas_fit[i] + st.betas_fit[j]), st.M)[np.abs(tt[i][:, None] - tt[j][None, :])]
            C[at[i]:at[i + 1], at[j]:at[j + 1]] = st.scale[i] * st.scale[j] * k
            C[at[j]:at[j + 1], at[i]:at[i + 1]] = C[at[i]:at[i + 1], at[j]:at[j + 1]].T
        D = C[at[i]:at[i + 1], at[i]:at[i + 1]]
        own.append(np.linalg.cholesky(D + JITTER * np.trace(D) / len(D) * np.eye(len(D))))
    L = np.linalg.cholesky(C + JITTER * np.trace(C) / len(C) * np.eye(len(C)))
    rho = rng.choice(st.rho_spread, n)
    out, neg = [], rho[rho < 0]
    if neg.size:                                             # no shared part exists: the package's own sampler
        R = np.repeat(neg[:, None, None], st.K, 1).repeat(st.K, 2)
        R[:, np.arange(st.K), np.arange(st.K)] = 1.0
        E = fw.simulate_joint_noise(st.T, st.betas_fit, st.scale, st.sdn, R, neg.size, rng, st.M)
        out.append(np.column_stack([e.refit_tstats(e.U0.T @ x)[:, 2] for e, x in zip(st.engs, E)]))
        rho = rho[rho >= 0]
    for c0 in range(0, rho.size, chunk):
        r = rho[c0:c0 + chunk]
        g = L @ rng.standard_normal((len(C), r.size))
        out.append(np.column_stack([e.refit_tstats(e.U0.T @ (
            np.sqrt(r) * g[at[i]:at[i + 1]] + np.sqrt(1 - r) * (own[i] @ rng.standard_normal((len(own[i]), r.size)))
            + st.sdn[i] * rng.standard_normal((len(own[i]), r.size))))[:, 2] for i, e in enumerate(st.engs)]))
    return np.vstack(out)


def fallback_region(a):
    """S1 for F with more sites: B draws for the null, fast_draws for the weights."""
    K, i, k = a
    s = region_seed("coh05", 0, K, 80_000 + i)
    sites, _, _ = rp.gen("coh05", 0, s, K)
    st = _regional_draws(sites, B=B, rng=[s, 10 + k], **DEFAULTS)
    n = int(np.ceil((K - 1) / X_FALLBACK ** 2))
    r = _regional_pool(st, np.corrcoef(fast_draws(st, n, np.random.default_rng([s, 1000 + k])).T))
    return [dict(d, arm="separate", sd_theory=predicted_sd(r, d["model"], n)) for d in rows_of({"separate": r}, K=K, i=i, seed=k)]


def predicted_sd(r, model, n):
    """Theory: SD of the pooled estimate from n draws, sqrt(Q / n) standard errors."""
    e = getattr(r, model)
    V = r.sigma_theta + (e.tau ** 2 * np.eye(len(r.sites)) if model == "random" else 0.0)
    d = np.array([s.estimate for s in r.sites]) - e.estimate
    return e.se * np.sqrt(d @ np.linalg.solve(V, d) / n)


def seed_region(a):
    """Present weights for every K; F (separate draws for the weights) where FALLBACK_K says so."""
    K, i = a
    extra = int(np.ceil((K - 1) / X_FALLBACK ** 2)) if K in FALLBACK_K else 0
    s = region_seed("coh05", 0, K, 80_000 + i)
    sites, _, _ = rp.gen("coh05", 0, s, K)
    engs, out = None, []
    for k in range(N_SEEDS):
        st = _regional_draws(sites, B=B + extra, rng=[s, 10 + k], **{**DEFAULTS, "engines": engs})
        engs = dict(zip(st.names, st.engs))
        now = copy.copy(st)
        now.star, now.B = st.star[:B], B
        res = {"draws": _regional_pool(now)}
        if extra:
            res["separate"] = pool_separate(st, B)
        for a_, r in res.items():
            out += [dict(d, sd_theory=predicted_sd(r, d["model"], B if a_ == "draws" else extra))
                    for d in rows_of({a_: r}, K=K, i=i, seed=k)]
    return out


def execute(fn, jobs, keys, f, workers):
    """Run the jobs not in f yet (matched on keys, if any); append each job's rows when it is done."""
    if keys and f.exists():
        d = pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"])
        done = set(map(tuple, d[keys].astype(str).drop_duplicates().to_numpy()))
        jobs = [j for j in jobs if tuple(map(str, j)) not in done]
    print(f"{f.name}: {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, u in enumerate(as_completed([ex.submit(fn, j) for j in jobs]), 1):
            pd.DataFrame(u.result()).to_csv(f, mode="a", header=not f.exists(), index=False)
            if n % 100 == 0:
                print(n, flush=True)


def sim_jobs():
    J = [(d, 0.0, K, i) for K, ds in NULLS.items() for d in ds for i in range(N_NULL)]
    J += [("coh05", TREND, K, i) for K in NULLS for i in range(N_TREND)]
    return sorted(J, key=lambda j: j[3])                      # every cell grows together


# ------------------------------------------------------------------------------------------------ scoring
def paired_diff(x, y):
    """Mean of x - y over regions with its interval (normal; x, y are 0/1 or errors of the same regions)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    h = norm.ppf(0.5 + LEVEL / 2) * d.std(ddof=1) / np.sqrt(d.size)
    return d.mean(), d.mean() - h, d.mean() + h


def score_gates(out):
    G = pd.read_csv(out / "pool_gate_rows.csv")
    z = (G.simulated - G.exact) / ((1 - G.exact ** 2) / np.sqrt(GATE["B1"]))
    g1 = (z.abs() <= GATE["z"]).mean() >= GATE["pairs"] and z.abs().max() <= GATE["zmax"]
    print(f"G1  formula against simulation, {len(G)} pairs: within {GATE['z']:g} Monte Carlo SE {(z.abs() <= GATE['z']).mean():.1%}, "
          f"largest {z.abs().max():.1f} SE, mean {z.mean():+.2f} SE: {'PASS' if g1 else 'FAIL'}")
    b = (G.exact - G.refitted).mean()
    d = G.drop_duplicates(["dgp", "region"]).d_common.abs()
    g2 = abs(b) <= GATE["bias"] and (d <= GATE["est"]).mean() >= GATE["share"]
    print(f"G2  formula against refitted draws: mean difference {b:+.3f} (by noise: "
          + ", ".join(f"{k} {v:+.3f}" for k, v in (G.exact - G.refitted).groupby(G.dgp).mean().items())
          + f"); common estimates within {GATE['est']:g} SE in {(d <= GATE['est']).mean():.0%} of {len(d)} regions, "
          f"largest {d.max():.2f}: {'PASS' if g2 else 'FAIL'}")
    return g1, g2


def score_seeds(out):
    Q = pd.concat([pd.read_csv(f) for f in sorted(out.glob("pool_seed*_rows.csv"))], ignore_index=True)
    full = Q.groupby(["K", "arm", "i"]).seed.transform("nunique") == N_SEEDS
    Q = Q[full]
    g = Q.groupby(["model", "K", "arm", "i"]).agg(sd=("est", "std"), se=("se", "mean"), th=("sd_theory", lambda v: np.sqrt(np.mean(v ** 2))))
    g["r"] = g.sd / g.se
    print(f"\nS1  SD of the estimate over {N_SEEDS} seeds, in standard errors")
    for (m, K, a), h in g.groupby(level=[0, 1, 2]):
        print(f"    {m:6s} K {K:2d} {a:8s} median {h.r.median():.3f}, largest {h.r.max():.3f}; at or below {S1[m]:g} in {(h.r <= S1[m]).mean():.0%} of {len(h)} regions"
              + ("" if a == "draws" else f": {'PASS' if (h.r <= S1[m]).mean() >= S1_SHARE else 'FAIL'}"))
    print("\nError formula: root mean square over regions of the SD over seeds, in standard errors, observed and sqrt(Q / B)")
    for (m, K, a), h in g.groupby(level=[0, 1, 2]):
        ob, th = np.sqrt(np.mean(h.r ** 2)), np.sqrt(np.mean((h.th / h.se) ** 2))
        ok = RATIO[0] <= ob / th <= RATIO[1]
        print(f"    {m:6s} K {K:2d} {a:8s} observed {ob:.3f}, formula {th:.3f}, ratio {ob / th:.2f}" + (f": {'PASS' if ok else 'FAIL'}" if a == "draws" else ""))


def score(out):
    print(__doc__.split("Usage")[0].rstrip() + "\n")
    score_gates(out)
    score_seeds(out)
    if not (out / "pool_sim_rows.csv").exists():
        print("\nS2, S3 not run (amendment 9)")
        return
    D = pd.read_csv(out / "pool_sim_rows.csv")
    D["rej"] = (D.p <= ALPHA).astype(float)
    D["cov"] = ((D.lo <= D.true) & (D.true <= D.hi)).astype(float)
    D["err"] = D.est - D.true
    print(f"\nRejections at {ALPHA:g} and coverage of the {LEVEL:.0%} interval")
    for m in S1:
        W = D[D.model == m].groupby(["K", "trend", "dgp", "arm"]).agg(n=("rej", "size"), rej=("rej", "mean"), cov=("cov", "mean"))
        for (K, tr, dg), g in W.groupby(level=[0, 1, 2]):
            g = g.droplevel([0, 1, 2])
            print(f"    {m:6s} K {K:2d} trend {tr:g} {dg:9s} n {int(g.n.iloc[0])}  " + "  ".join(
                f"{a} {g.rej[a]:6.1%} / {g['cov'][a]:6.1%}" for a in ARMS))
    print("\nS2  false positives, exact - draws, pooled over noises")
    for m in S1:
        for K in NULLS:
            P = D[(D.model == m) & (D.K == K) & (D.trend == 0)].pivot(index=["dgp", "i"], columns="arm", values="rej")
            d, lo, hi = paired_diff(P.exact, P.draws)
            print(f"    {m:6s} K {K:2d}  draws {P.draws.mean():.1%}, exact {P.exact.mean():.1%}, iv {P.iv.mean():.1%}; difference "
                  f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] points: {'PASS' if hi <= S2_MARGIN else 'FAIL'}   [{len(P)} regions]")
    print("\nS3  RMSE of the estimate, ratio to the present weights, all regions")
    for m in S1:
        P = D[D.model == m].pivot(index=["K", "trend", "dgp", "i"], columns="arm", values="err") ** 2
        r = {a: float(np.sqrt(P[a].mean() / P.draws.mean())) for a in ("exact", "iv")}
        byK = "; ".join(f"K {K}: exact {np.sqrt(P.loc[K].exact.mean() / P.loc[K].draws.mean()):.3f}, "
                        f"iv {np.sqrt(P.loc[K].iv.mean() / P.loc[K].draws.mean()):.3f}" for K in NULLS)
        print(f"    {m:6s} exact {r['exact']:.3f}, iv {r['iv']:.3f} ({byK}): {'PASS' if r['exact'] <= S3_RATIO else 'FAIL'}")
    c = D[D.model == "common"]
    print("\nRegions with a negative common weight: " + ", ".join(f"{a} {(c[c.arm == a].wmin < 0).mean():.0%}" for a in ARMS))


if __name__ == "__main__":
    stage, out = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    out.mkdir(parents=True, exist_ok=True)
    if stage == "gates":
        execute(gate_region, [(d, i) for i in range(GATE["regions"]) for d in ("coh05", "storage")], ["dgp", "region"],
                out / "pool_gate_rows.csv", workers)
        score_gates(out)
    elif stage == "sim":
        execute(sim_region, sim_jobs(), ["dgp", "trend", "K", "i"], out / "pool_sim_rows.csv", workers)
    elif stage == "seeds":
        execute(seed_region, [(K, i) for i in range(N_SEED_REGIONS) for K in NULLS], ["K", "i"],
                out / "pool_seed_rows.csv", workers)
    elif stage == "seeds20":
        execute(fallback_region, [(20, i, k) for i in range(N_SEED_REGIONS) for k in range(N_SEEDS)], ["K", "i", "seed"],
                out / "pool_seed20_rows.csv", workers)
    elif stage == "score":
        score(out)
