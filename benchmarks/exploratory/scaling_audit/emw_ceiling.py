"""Power ceiling for ANY valid trend test when beta and the nugget are unknown.

Elliott, Mueller & Watson (2015, Econometrica 83, 771-811), Lemma 1: for any distribution Lambda
on the null set, the Neyman-Pearson test of the Lambda-mixture of null densities against the
alternative F, at level alpha, has power at least that of every test whose size is <= alpha at
every null point. Choosing Lambda close to least favourable (the EMW iteration below) makes this
upper bound nearly tight. The same Lambda, with the critical value raised until the size is
<= alpha at every grid point, is an actual test; its power shows how much of the ceiling can be
reached.

Model world (trend_test's own model): contrasts z = Q'y ~ N(s x, sigma^2 V), x = Q'(t - tbar),
V = (1 - f)(A_beta / s_ref + tau / s_ref x x') + f I. Only tests that do not depend on the units
of y are considered (trend_test is one), so the data enter through u = z / |z|, whose density
under the null at (beta, f) is |V|^-1/2 (u'V^-1 u)^(-m/2) up to a constant.

Null set: slope 0, beta in [0, 2] (trend_test's default cap), f in [F_MIN, F_MAX], any sigma;
grid NULL_BETAS x NULL_FS. Alternative F: slope +s or -s (probability 1/2 each) at the world's
(beta0, f0); its density ratio to the null at (beta0, f0) is
exp(-s^2 c/2) [J(k) + J(-k)] / (2 J(0)), J(k) = int_0^inf r^(m-1) exp(-r^2/2 + k r) dr,
k = s x'V^-1 u / sqrt(u'V^-1 u), c = x'V^-1 x. The oracle (beta0 and f0 known) is the two-sided
t-test, with power from the noncentral t distribution.

Worlds are matched to record_length.py's cells: beta0 0.5 / 1.0 / 1.6, trend 0.5 or 1.0 SD per
decade, 10 / 20 / 40 yr of jittered monthly data with gaps. f0 and sigma0 are the medians of the
REML fit at the true beta (slope free) over N_CALIB trend-free series of the cell; the slope in
model units is (rate / 10 per yr) / sigma0. One sampling design per length (the first trend-free
beta-1 record, truncated).

Modes:
  python emw_ceiling.py calib OUT_PREFIX WORKERS      -> OUT_PREFIX_worlds.csv
  python emw_ceiling.py ceiling OUT_PREFIX WORKERS    -> OUT_PREFIX_ceiling.csv (needs worlds)
  python emw_ceiling.py ours NREP OUT_PREFIX WORKERS  -> OUT_PREFIX_ours.csv: trend_test
      (n_boot=199, default grid) on series drawn from the model worlds themselves (rate 0
      included) and, if OUT_PREFIX_ceiling.csv exists, trend-free series at the support points
      (weight >= 0.15) of the least favourable distributions for cap 2
  python emw_ceiling.py summary OUT_PREFIX            -> OUT_PREFIX_summary.txt (needs ceiling and ours)
"""
import os as _os, sys as _sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import linalg, special, stats

from fgta_scaling.beta_inference import F_MAX, F_MIN
from fgta_scaling.reml_bochner_gp import _build_workspace
from fgta_scaling.trend_inference import TREND_BETA_MAX, _A_unnormalised, trend_test
from record_length import _series, cells
from validate_estimate_beta import YR

ALPHA = 0.05
BETA0S = (0.5, 1.0, 1.6)
RATES = (0.5, 1.0)
LENGTHS = (10, 20, 40)
NULL_BETAS = np.round(np.arange(0.0, TREND_BETA_MAX + 1e-4, 0.1), 4)
NULL_FS = special.expit(np.linspace(special.logit(F_MIN), special.logit(F_MAX), 16))
N_CALIB = 40
CAPS = (2.0, 1.5)  # null sets: beta in [0, cap]
N_PER = 200        # null draws per grid point (importance-sampling proposal = uniform mixture)
N_ALT = 12000      # alternative draws per world
N_CHECK = 200      # draws per off-grid point when checking the size of the EMW test


def cell_seed(beta0, rate, k):
    names = [c["name"] for c in cells()]
    return 31_000_000 + 1000 * names.index(f"len_b{beta0}_r{rate}") + k


def cell_spec(beta0, rate):
    return next(c for c in cells() if c["name"] == f"len_b{beta0}_r{rate}")


def record(beta0, rate, k, L):
    t, y = _series(cell_spec(beta0, rate), np.random.default_rng(cell_seed(beta0, rate, k)))
    keep = t <= t[0] + L * YR
    return t[keep], y[keep]


def design(L):
    return record(1.0, 0.0, 0, L)[0]


def workspace(t, y=None):
    mrm = int(np.clip(2.6 * t.size + 150, 520, 1400))
    ws = _build_workspace(t, np.zeros(t.size) if y is None else y, harmonics=2, period=YR, include_trend=False,
                          covariates=None, f_cut_day=0.5, max_resolved_modes=mrm)
    return ws, ws.Q.T @ (t - t.mean())


def eig_entry(ws, x, beta):
    A, tau = _A_unnormalised(ws, float(beta))
    s = np.trace(A) / ws.m
    mu, E = linalg.eigh(A / s)
    return dict(E=E, mu=np.maximum(mu, 0.0), tauS=tau / s, ux=E.T @ x)


def logg(W, ent, f, m):
    """Log density of u = z/|z| at (beta of `ent`, each f), up to a constant shared by all V,
    for samples W = E'z (m x N). Returns lg (nf x N), q = z'V^-1 z, b = x'V^-1 z, c = x'V^-1 x."""
    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    lam = (1.0 - f)[:, None] * ent["mu"][None, :] + f[:, None]
    il = 1.0 / lam
    cc = (1.0 - f) * ent["tauS"]
    a = il @ ent["ux"] ** 2
    d = 1.0 + cc * a
    logdet = np.log(lam).sum(1) + np.log(d)
    Q1 = il @ (W * W)
    B1 = il @ (ent["ux"][:, None] * W)
    q = Q1 - (cc / d)[:, None] * B1 ** 2
    return -0.5 * logdet[:, None] - 0.5 * m * np.log(q), q, B1 / d[:, None], a / d


_GRID = np.linspace(-14.0, 14.0, 561)


def logJ(kap, m):
    """log int_0^inf r^(m-1) exp(-r^2/2 + kap r) dr (trapezoid around the mode, in log space)."""
    kap = np.asarray(kap, dtype=np.float64)
    rs = 0.5 * (kap + np.sqrt(kap * kap + 4.0 * (m - 1)))
    w = 1.0 / np.sqrt(1.0 + (m - 1) / rs ** 2)
    rho = rs[..., None] + w[..., None] * _GRID
    pos = rho > 0
    ll = np.where(pos, (m - 1) * np.log(np.where(pos, rho, 1.0)) - 0.5 * rho * rho + kap[..., None] * rho, -np.inf)
    return special.logsumexp(ll, axis=-1) + np.log(w * (_GRID[1] - _GRID[0]))


def log_lr(q, b, c, s, m, chunk=20000):
    """log [density of u under F] - log [density of u under the null at the same (beta0, f0)]."""
    out = np.empty(q.size)
    lj0 = logJ(np.zeros(1), m)[0]
    for i in range(0, q.size, chunk):
        kap = s * b[i:i + chunk] / np.sqrt(q[i:i + chunk])
        out[i:i + chunk] = np.logaddexp(logJ(kap, m), logJ(-kap, m)) - np.log(2.0) - lj0
    return -0.5 * s * s * c + out


def draw(ent, f, x, n, rng):
    lam = (1.0 - f) * ent["mu"] + f
    c = (1.0 - f) * ent["tauS"]
    return (ent["E"] @ (np.sqrt(lam)[:, None] * rng.standard_normal((lam.size, n)))
            + np.sqrt(c) * x[:, None] * rng.standard_normal(n)[None, :])


# ---------------------------------------------------------------------------------------------
# calibration of the worlds

def fit_at_beta(t, y, beta):
    """REML fit at fixed beta with the slope free: (f_hat, sigma_hat), on trend_test's nugget grid."""
    ws, x = workspace(t, y)
    ent = eig_entry(ws, x, beta)
    fn = special.expit(np.linspace(special.logit(F_MIN), special.logit(F_MAX), 241))
    w = ent["E"].T @ ws.z
    lam = (1.0 - fn)[:, None] * ent["mu"][None, :] + fn[:, None]
    il = 1.0 / lam
    a = il @ ent["ux"] ** 2
    bz = il @ (ent["ux"] * w)
    rss = il @ (w * w) - bz ** 2 / a
    dof = ws.m - 1
    ll = -0.5 * (np.log(lam).sum(1) + np.log(a) + dof * np.log(rss / dof))
    j = int(np.argmax(ll))
    return float(fn[j]), float(np.sqrt(rss[j] / dof))


def calib_one(task):
    beta0, L, k = task
    t, y = record(beta0, 0.0, k, L)
    f, s = fit_at_beta(t, y, beta0)
    return dict(beta0=beta0, L=L, k=k, f_hat=f, sigma_hat=s)


def calib(prefix, workers):
    tasks = [(b, L, k) for b in BETA0S for L in LENGTHS for k in range(N_CALIB)]
    with Pool(workers) as p:
        d = pd.DataFrame(p.map(calib_one, tasks))
    g = d.groupby(["beta0", "L"]).agg(f0=("f_hat", "median"), sigma0=("sigma_hat", "median"),
                                      f_q25=("f_hat", lambda v: v.quantile(0.25)),
                                      f_q75=("f_hat", lambda v: v.quantile(0.75))).reset_index()
    rows = []
    for _, r in g.iterrows():
        for rate in RATES:
            rows.append(dict(beta0=r.beta0, L=int(r.L), rate=rate, f0=r.f0, f_q25=r.f_q25, f_q75=r.f_q75,
                             sigma0=r.sigma0, s=rate / 10.0 / YR / r.sigma0))
    out = pd.DataFrame(rows)
    out.to_csv(prefix + "_worlds.csv", index=False)
    print(out.to_string(index=False))


# ---------------------------------------------------------------------------------------------
# the ceiling

def emw_lambda(Wimp, lr_null, alpha=ALPHA, iters=2000, omega=2.0, eps=0.05):
    """Approximately least favourable weights (EMW appendix): lambda_k <- lambda_k exp(omega
    (RP_k - alpha)), with RP_k the importance-sampled rejection rate at null point k of the
    (smoothed) test 'reject if h > sum_k lambda_k g_k'. Wimp = g_k / proposal at the null draws;
    lr_null = log(h / proposal) there."""
    N, K = Wimp.shape
    c0 = np.quantile(lr_null, 1.0 - alpha)                # uniform Lambda, mixture size ~ alpha
    loglam = np.full(K, c0)
    for _ in range(iters):
        mix = Wimp @ np.exp(loglam - loglam.max())
        stat = lr_null - loglam.max() - np.log(np.maximum(mix, 1e-300))
        phi = special.expit(stat / eps)
        rp = Wimp.T @ phi / N
        loglam += omega * (rp - alpha)
    return loglam


def evaluate(loglam, Wimp, lr_null, lr_alt_mix, alpha=ALPHA):
    """Bound (mixture size alpha) and the EMW test (size <= alpha at every grid point)."""
    N, K = Wimp.shape
    lam = np.exp(loglam - special.logsumexp(loglam))
    wmix = Wimp @ lam                                     # Lambda-mixture density / proposal
    stat_null = lr_null - np.log(np.maximum(wmix, 1e-300))
    stat_alt = lr_alt_mix(lam)
    order = np.argsort(-stat_null)
    size_curve = np.cumsum(wmix[order]) / N
    # reject the top j+1 null draws: mixture size size_curve[j] >= alpha (errs towards a higher bound)
    j = min(int(np.searchsorted(size_curve, alpha, side="left")), N - 2)
    cv_bound = float(stat_null[order][j + 1])
    bound = float(np.mean(stat_alt > cv_bound))
    ess = float(wmix.sum() ** 2 / np.sum(wmix ** 2))

    def max_rp(cv):
        return float(np.max(Wimp.T @ (stat_null > cv) / N))

    lo, hi = cv_bound, cv_bound + 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if max_rp(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return dict(bound=bound, emw_power=float(np.mean(stat_alt > hi)), cv_bound=cv_bound, cv_test=hi,
                grid_max_size_at_bound=max_rp(cv_bound), ess_mixture=ess, support=int(np.sum(lam > 1e-3)),
                lam=lam)


def ceiling_one(L, worlds, seed):
    t0 = time.time()
    t = design(L)
    ws, x = workspace(t)
    m = ws.m
    rng = np.random.default_rng(seed)
    ents = [eig_entry(ws, x, b) for b in NULL_BETAS]
    nb, nf = len(NULL_BETAS), len(NULL_FS)
    K = nb * nf
    Z = np.concatenate([draw(ents[i], f, x, N_PER, rng) for i in range(nb) for f in NULL_FS], axis=1)
    N = Z.shape[1]
    # off-grid points for checking the EMW test's size: beta midpoints and f midpoints
    mb = np.round(0.5 * (NULL_BETAS[1:] + NULL_BETAS[:-1]), 4)
    mf = special.expit(0.5 * (special.logit(NULL_FS[1:]) + special.logit(NULL_FS[:-1])))
    ents_mid = [eig_entry(ws, x, b) for b in mb]
    Zc = np.concatenate([draw(ents_mid[i], f, x, N_CHECK, rng) for i in range(len(mb)) for f in mf], axis=1)
    Nc = Zc.shape[1]
    W_ = worlds[worlds.L == L].reset_index(drop=True)
    alt_e = {b0: draw(ents[int(np.argmin(np.abs(NULL_BETAS - b0)))], float(W_[W_.beta0 == b0].f0.iloc[0]), x, N_ALT, rng)
             for b0 in BETA0S}
    Lg = np.empty((N, K))
    Lgc = np.empty((Nc, K))
    Lga = {(r.beta0, r.rate): np.empty((N_ALT, K)) for r in W_.itertuples()}
    lr_null, lr_chk, lr_alt = {}, {}, {}
    for i, ent in enumerate(ents):
        cols = slice(i * nf, (i + 1) * nf)
        for src, dst, lrd in ((Z, Lg, lr_null), (Zc, Lgc, lr_chk)):
            for c0 in range(0, src.shape[1], 20000):
                W = ent["E"].T @ src[:, c0:c0 + 20000]
                dst[c0:c0 + W.shape[1], cols] = logg(W, ent, NULL_FS, m)[0].T
                for r in W_.itertuples():
                    if abs(r.beta0 - NULL_BETAS[i]) < 1e-9:
                        lg0, q, b, c = logg(W, ent, r.f0, m)
                        lrd.setdefault((r.beta0, r.rate), np.empty(src.shape[1]))[c0:c0 + W.shape[1]] = (
                            lg0[0] + log_lr(q[0], b[0], c[0], r.s, m))
        for r in W_.itertuples():
            We = ent["E"].T @ alt_e[r.beta0]
            W = We + r.s * ent["ux"][:, None]
            Lga[(r.beta0, r.rate)][:, cols] = logg(W, ent, NULL_FS, m)[0].T
            if abs(r.beta0 - NULL_BETAS[i]) < 1e-9:
                lg0, q, b, c = logg(W, ent, r.f0, m)
                lr_alt[(r.beta0, r.rate)] = lg0[0] + log_lr(q[0], b[0], c[0], r.s, m)
    lprop = special.logsumexp(Lg, axis=1) - np.log(K)
    Wimp = np.exp(Lg - lprop[:, None])
    rows = []
    gb = np.repeat(NULL_BETAS, nf)                        # beta of each grid column
    cb = np.repeat(mb, len(mf))                           # beta of each check point
    ent0s = {b0: ents[int(np.argmin(np.abs(NULL_BETAS - b0)))] for b0 in BETA0S}
    for r in W_.itertuples():
        key = (r.beta0, r.rate)
        lrn = lr_null[key] - lprop
        # oracle: two-sided t-test at the true (beta0, f0)
        c0 = float(logg(np.ones((m, 1)), ent0s[r.beta0], r.f0, m)[3][0])
        ncp = r.s * np.sqrt(c0)
        tc = stats.t.ppf(1 - ALPHA / 2, m - 1)
        oracle = float(stats.nct.sf(tc, m - 1, ncp) + stats.nct.cdf(-tc, m - 1, ncp))
        for cap in CAPS:
            if cap < r.beta0:                             # the world itself must be in the null set's range
                continue
            cols = gb <= cap + 1e-9
            Wc = Wimp[:, cols]
            la = Lga[key][:, cols]
            lra = lr_alt[key]

            def alt_stat(lam, la=la, lra=lra):
                return lra - special.logsumexp(la + np.log(np.maximum(lam, 1e-300))[None, :], axis=1)

            loglam = emw_lambda(Wc, lrn)
            ev = evaluate(loglam, Wc, lrn, alt_stat)
            lam = ev.pop("lam")
            # size of the EMW test at the off-grid points inside the null set (direct Monte Carlo)
            stat_c = lr_chk[key] - special.logsumexp(Lgc[:, cols] + np.log(np.maximum(lam, 1e-300))[None, :], axis=1)
            rp_c = (stat_c > ev["cv_test"]).reshape(len(cb), N_CHECK).mean(1)[cb < cap]
            kb, kf = gb[cols], np.tile(NULL_FS, nb)[cols]
            top = np.argsort(-lam)[:4]
            rows.append(dict(beta0=r.beta0, L=L, rate=r.rate, cap=cap, m=m, f0=r.f0, s=r.s, ncp=ncp, oracle=oracle,
                             **ev, chk_max_size=float(rp_c.max()), chk_mean_size=float(rp_c.mean()),
                             chk_share_over_8pct=float(np.mean(rp_c > 0.08)),
                             lfd=";".join(f"b{kb[k]:.1f}/f{kf[k]:.3f}:{lam[k]:.2f}" for k in top)))
    print(f"L={L} m={m} done in {time.time() - t0:.0f}s", flush=True)
    return rows


def ceiling(prefix, workers):
    worlds = pd.read_csv(prefix + "_worlds.csv")
    with Pool(workers) as p:
        res = p.starmap(ceiling_one, [(L, worlds, 77_000 + L) for L in LENGTHS])
    d = pd.DataFrame([r for rows in res for r in rows])
    d.to_csv(prefix + "_ceiling.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.drop(columns=["lfd"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(d[["beta0", "L", "rate", "lfd"]].to_string(index=False))


# ---------------------------------------------------------------------------------------------
# trend_test in the same model worlds

_CACHE = {}


def ours_one(task):
    beta0, L, rate, f0, s, seed, kind = task
    key = (beta0, L, f0)
    if key not in _CACHE:
        t = design(L)
        ws, x = workspace(t)
        _CACHE[key] = (t, ws, x, eig_entry(ws, x, beta0))
    t, ws, x, ent = _CACHE[key]
    rng = np.random.default_rng(seed)
    z = draw(ent, f0, x, 1, rng)[:, 0] + s * x
    y = ws.Q @ z
    r = trend_test(t, y, n_boot=199, random_state=rng)
    # oracle t-test at the true (beta0, f0)
    W = ent["E"].T @ z[:, None]
    _, q, b, c = logg(W, ent, f0, ws.m)
    bhat = b[0, 0] / c[0]
    rss = q[0, 0] - b[0, 0] ** 2 / c[0]
    tt = bhat / np.sqrt(rss / (ws.m - 1) / c[0])
    return dict(kind=kind, beta0=beta0, L=L, rate=rate, f0=f0, seed=seed, p_decision=r.p_decision, p_boot=r.p_boot,
                p_boot_null=r.p_boot_null, p_plugin=r.p_plugin, noise_dom=r.diagnostics["noise_dominated"],
                beta_hat=r.beta_mle, p_oracle=float(2 * stats.t.sf(abs(tt), ws.m - 1)), mdt_test=r.mdt_test,
                slope=r.slope_per_yr)


def ours(nrep, prefix, workers):
    worlds = pd.read_csv(prefix + "_worlds.csv")
    tasks = []
    for i, r in enumerate(worlds.itertuples()):
        for k in range(nrep):
            tasks.append((r.beta0, int(r.L), r.rate, r.f0, r.s, 52_000_000 + 1000 * i + k, "matched"))
        if r.rate == RATES[0]:
            for k in range(nrep):
                tasks.append((r.beta0, int(r.L), 0.0, r.f0, 0.0, 53_000_000 + 1000 * i + k, "matched"))
    # trend-free series at the support points of the least favourable distributions (cap 2):
    # the null worlds that limit every valid test
    cpath = prefix + "_ceiling.csv"
    if os.path.exists(cpath):
        pts = set()
        for r in pd.read_csv(cpath).query("cap == 2.0").itertuples():
            for item in r.lfd.split(";"):
                bf, wgt = item.split(":")
                b, f = bf.split("/")
                if float(wgt) >= 0.15:
                    pts.add((int(r.L), float(b[1:]), float(f[1:])))
        for i, (L, b, f) in enumerate(sorted(pts)):
            for k in range(nrep):
                tasks.append((b, L, 0.0, f, 0.0, 54_000_000 + 1000 * i + k, "lfd"))
    outp = prefix + "_ours.csv"
    done = set()
    if os.path.exists(outp) and os.path.getsize(outp) > 0:
        done = set(pd.read_csv(outp).seed)
    tasks = [x for x in tasks if x[5] not in done]
    tasks.sort(key=lambda x: x[5] % 1000)                 # replicate-major: partial runs cover all worlds
    print(f"{len(tasks)} tasks", flush=True)
    header = not (os.path.exists(outp) and os.path.getsize(outp) > 0)
    t0 = time.time()
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, row in enumerate(p.imap_unordered(ours_one, tasks, chunksize=4)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if header:
                    w.writeheader()
            w.writerow(row)
            if (i + 1) % 200 == 0:
                f.flush()
                print(f"{i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    d = pd.read_csv(outp)
    g = d.groupby(["kind", "beta0", "f0", "L", "rate"]).agg(n=("seed", "size"), decision=("p_decision", lambda v: (v < ALPHA).mean()),
                                              boot=("p_boot", lambda v: (v < ALPHA).mean()),
                                              oracle=("p_oracle", lambda v: (v < ALPHA).mean()),
                                              noise_dom=("noise_dom", "mean"), beta_hat=("beta_hat", "median"))
    print(g.to_string(float_format=lambda v: f"{v:.3f}"))
    print("ours finished", flush=True)


def summary(prefix):
    ceil = pd.read_csv(prefix + "_ceiling.csv")
    path = prefix + "_ours.csv.gz" if os.path.exists(prefix + "_ours.csv.gz") else prefix + "_ours.csv"
    d = pd.read_csv(path)
    rej = lambda v: (v < ALPHA).mean()
    out = []
    pr = out.append
    pr("EMW (2015) power ceiling vs trend_test in trend_test's own model worlds")
    pr(f"alpha {ALPHA}; trend_test n_boot=199, default beta grid 0-2; {d.seed.size} series\n")
    pr("Power (% of records with p < 0.05). ceiling = min(EMW bound, oracle); 'emw test' = power of the")
    pr("EMW test itself (critical value raised until size <= 5% at every grid point)\n")
    m = d[(d.kind == "matched") & (d.rate > 0)].groupby(["beta0", "rate", "L"]).agg(
        n=("seed", "size"), decision=("p_decision", rej), boot=("p_boot", rej), boot_null=("p_boot_null", rej),
        oracle_mc=("p_oracle", rej), noise_dom=("noise_dom", "mean")).reset_index()
    rows = []
    for r in m.itertuples():
        c2 = ceil[(ceil.beta0 == r.beta0) & (ceil.rate == r.rate) & (ceil.L == r.L) & (ceil.cap == 2.0)].iloc[0]
        c15 = ceil[(ceil.beta0 == r.beta0) & (ceil.rate == r.rate) & (ceil.L == r.L) & (ceil.cap == 1.5)]
        # the noncentral t sf underflows to NaN for ncp > 11 (beta0 0.5, 40 yr): the oracle power is 1 there
        orc = 1.0 if np.isnan(c2.oracle) else c2.oracle
        rows.append(dict(beta0=r.beta0, rate=r.rate, L=r.L, f0=c2.f0, oracle=orc,
                         ceil_cap2=min(c2.bound, orc), emw_test_cap2=c2.emw_power,
                         ceil_cap15=(min(c15.bound.iloc[0], orc) if len(c15) else np.nan),
                         p_decision=r.decision, p_boot=r.boot, p_boot_null=r.boot_null, n=r.n,
                         share_noise_dom=r.noise_dom))
    pr(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    pr("\nFalse trends in the matched worlds (rate 0):\n")
    z = d[(d.kind == "matched") & (d.rate == 0)].groupby(["beta0", "L", "f0"]).agg(
        n=("seed", "size"), p_decision=("p_decision", rej), p_boot=("p_boot", rej),
        p_boot_null=("p_boot_null", rej), oracle=("p_oracle", rej)).reset_index()
    pr(z.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    pr("\nLeast favourable distributions (cap 2), weight >= 0.15, and the size of the EMW test off the grid:\n")
    for r in ceil[ceil.cap == 2.0].itertuples():
        pts = [x for x in r.lfd.split(";") if float(x.split(":")[1]) >= 0.15]
        pr(f"beta0 {r.beta0} rate {r.rate} L {r.L}: {'; '.join(pts)}   off-grid size mean {r.chk_mean_size:.3f} max {r.chk_max_size:.3f}")
    pr("\nFalse trends of trend_test at the LFD support points (beta, f), trend-free:\n")
    lf = d[d.kind == "lfd"].groupby(["beta0", "f0", "L"]).agg(
        n=("seed", "size"), p_decision=("p_decision", rej), p_boot=("p_boot", rej),
        p_boot_null=("p_boot_null", rej), oracle=("p_oracle", rej), share_noise_dom=("noise_dom", "mean"),
        beta_hat_median=("beta_hat", "median")).reset_index().rename(columns={"beta0": "beta"})
    pr(lf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    txt = "\n".join(out) + "\n"
    with open(prefix + "_summary.txt", "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "calib":
        calib(sys.argv[2], int(sys.argv[3]))
    elif mode == "ceiling":
        ceiling(sys.argv[2], int(sys.argv[3]))
    elif mode == "ours":
        ours(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif mode == "summary":
        summary(sys.argv[2])
