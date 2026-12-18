"""Memory and washout tools (fgta_wq.memory): do they recover what they claim, with honest intervals?

Common design: 25 yr of ~255 monthly grabs (15% missing, +-10 d jitter) after 10 yr of daily flow burn-in;
ln Q = 1/f^0.9 daily series (standardised) + 0.5 cos(season).

flow  y = 0.4 sin(season) + 0.3 lnQ + g1 S_tau1 + g2 S_tau2 + 1/f^1.0 noise (sd 0.5 at the samples) + nugget 0.3,
      S_tau = standardised EWMA of ln Q with memory tau. Scenarios set (tau1, g1, tau2, g2).
      Reported: detection rate (p < 0.05, B = 99 null replicates) of the first (best single) store and of a second,
      slower store on top of it; coverage of the 95% tau interval among detections (true tau inside [lo, hi], an open
      end counting as unbounded; with only a slow store the single store should find it); median log2(tau_hat / tau).
ttd   y = 0.4 sin(season) + 0.3 lnQ + gamma-TTD noise (alpha ~ U(0.4, 0.6), tau0) scaled to sd 0.5 + nugget 0.3;
      'powerlaw' uses 1/f^1.0 noise (no tau0: the right answer is an interval open at the top).
      Reported: coverage of the 95% tau0 interval, share with the upper end open, share whose lower bound is <= the
      true tau0 (one-sided validity, what a washout lower limit needs), median alpha; pooled over groups of 10
      records with a common tau0: coverage and heterogeneity-test rejection rate (should be ~5%); and pools that mix
      two tau0 values: does the heterogeneity test notice, and does the pooled lower limit stay valid?
lam   ln C = ln(A Q^(b-1) + Q^(d-1)) + 0.3 sin(season) - 0.3 tt + 1/f^beta noise (sd 0.4) + nugget 0.3,
      b = 0.2, d = 1.6, A set so the flow-independent share of time-averaged concentration equals s.
      Reported: median (estimate - truth); coverage of the 95% percentile / basic / bias-corrected bootstrap
      intervals (B = 99); median width; rate of lower bound > 5% (a 'point source detected' claim).
Usage: python catchment_memory.py {flow|ttd|lam} [reps]     (set CACHE=DIR to make a run resumable)
Outputs: catchment_memory_flow_output.txt, catchment_memory_ttd_output.txt, catchment_memory_sources_output.txt
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import brentq

import fgta_wq as fw
from fgta_wq import memory as mm
from fgta_wq.covariance import M_DEFAULT
from fgta_wq.design import ewma, harmonics

YRS, BURN = 25, 10
CACHE = os.path.join(os.environ["CACHE"], "catchment_memory") if os.environ.get("CACHE") else None
FLOW = {"null": (7, 0.0, 365, 0.0), "fast7": (7, 0.3, 365, 0.0), "fast60": (60, 0.3, 365, 0.0),
        "fast7+slow365": (7, 0.3, 365, 0.3), "slow365only": (7, 0.0, 365, 0.3)}
TTD = {"tau0_1yr": 1.0, "tau0_4yr": 4.0, "tau0_16yr": 16.0, "powerlaw": None}
LAM = {"s0_b05": (0.0, 0.5), "s15_b05": (0.15, 0.5), "s40_b05": (0.40, 0.5),
       "s0_b10": (0.0, 1.0), "s15_b10": (0.15, 1.0), "s40_b10": (0.40, 1.0)}


def base(rng):
    nd = int((YRS + BURN) * 365.25)
    off = int(BURN * 365.25)
    n = YRS * 12
    t = np.unique(np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)[rng.random(n) > 0.15]) + off
    lq = fw.simulate_daily(0.9, nd, rng)
    day = np.arange(nd)
    lq = (lq - lq[off:].mean()) / lq[off:].std() + 0.5 * np.cos(2 * np.pi * day / 365.25)
    return nd, off, t, lq, day


def noise_on_grid(nd, rng, spec):
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    S = np.zeros_like(f)
    S[1:] = spec(f[1:])
    z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    full = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    return full[s0:s0 + nd]


def _cached(name):
    return os.path.join(CACHE, name) if CACHE else None


def trial_flow(args):
    scen, seed = args
    fc = _cached(f"flow_{scen}_{seed}.npy")
    if fc and os.path.exists(fc):
        return np.load(fc)
    tau1, g1, tau2, g2 = FLOW[scen]
    rng = np.random.default_rng(seed)
    nd, off, t, lq, day = base(rng)
    s1, s2 = ewma(lq, tau1), ewma(lq, tau2)
    fr = noise_on_grid(nd, rng, lambda f: f ** -1.0)
    y = (0.4 * np.sin(2 * np.pi * t / 365.25) + 0.3 * lq[t] + g1 * (s1[t] - s1[t].mean()) / s1[t].std()
         + g2 * (s2[t] - s2[t].mean()) / s2[t].std() + 0.5 * fr[t] / fr[t].std() + 0.3 * rng.standard_normal(t.size))
    fm = mm.flow_memory(t.astype(float), y, day, np.exp(lq), B=99, rng=rng)
    sl = fm.slow
    out = np.array([fm.p_value, fm.tau, *fm.tau_ci, *fm.ci_open,
                    np.nan if sl is None else sl.p_value, np.nan if sl is None else sl.tau,
                    *(sl.tau_ci if sl is not None else (np.nan, np.nan)), *(sl.ci_open if sl is not None else (0, 0))], float)
    if fc:
        np.save(fc, out)
    return out


def trial_ttd(args):
    scen, seed = args
    fc = _cached(f"ttd_{scen}_{seed}.npy")
    if fc and os.path.exists(fc):
        return np.load(fc)
    tau0 = TTD[scen]
    rng = np.random.default_rng(seed)
    nd, off, t, lq, day = base(rng)
    alpha = 0.4 + 0.2 * rng.random()
    if tau0 is None:
        e = noise_on_grid(nd, rng, lambda f: f ** -1.0)
    else:
        td = tau0 * 365.25
        e = noise_on_grid(nd, rng, lambda f: (1 + (2 * np.pi * f * td) ** 2) ** -alpha)
    y = 0.4 * np.sin(2 * np.pi * t / 365.25) + 0.3 * lq[t] + 0.5 * e[t] / e[t].std() + 0.3 * rng.standard_normal(t.size)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), lq[t]])
    p = mm.ttd_profile(t.astype(float), y, X0)
    out = np.concatenate([[alpha, p.alpha], p.profile, p.alpha_at])
    if fc:
        np.save(fc, out)
    return out


def trial_lam(args):
    scen, seed = args
    fc = _cached(f"lam_{scen}_{seed}.npy")
    if fc and os.path.exists(fc):
        return np.load(fc)
    share, bt = LAM[scen]
    rng = np.random.default_rng(seed)
    nd, off, t, lq, day = base(rng)
    q = np.exp(lq)
    qe = q[t.min():t.max() + 1]
    b, d = 0.2, 1.6
    qref = np.median(q[t])
    D = (qe / qref) ** (d - 1)

    def sh(A):
        P = A * (qe / qref) ** (b - 1)
        return P.mean() / (P + D).mean()
    A = 0.0 if share == 0 else brentq(lambda a: sh(a) - share, 1e-9, 1e6)
    fr = noise_on_grid(nd, rng, lambda f: f ** -bt)
    tt = (t - t.mean()) / (t.max() - t.min())
    xs = q[t] / qref
    lc = (np.log(A * xs ** (b - 1) + xs ** (d - 1)) + 0.3 * np.sin(2 * np.pi * t / 365.25) - 0.3 * tt
          + 0.4 * fr[t] / fr[t].std() + 0.3 * rng.standard_normal(t.size))
    la = mm.load_apportionment(t.astype(float), np.exp(lc), q[t], q_daily=qe, B=99, rng=rng)
    cis = [mm._boot_ci(la.conc_share, la.boot[:, 0], m) for m in ("percentile", "basic", "bc")]
    out = np.array([share, la.conc_share, *np.ravel(cis)], float)
    if fc:
        np.save(fc, out)
    return out


def covers(lo, hi, op, truth):
    return ((lo <= truth) | op[0]) & ((hi >= truth) | op[1])


def report_flow(res):
    print(f"{'scenario':15s} {'fast det':>8s} {'tau cover':>9s} {'log2 tau':>8s} {'slow det':>8s} {'slow cover':>10s}")
    for scen, R in res.items():
        tau1, g1, tau2, g2 = FLOW[scen]
        det = R[:, 0] < 0.05
        cov = covers(R[:, 2], R[:, 3], (R[:, 4] > 0, R[:, 5] > 0), tau1)
        sdet = R[:, 6] < 0.05
        scov = covers(R[:, 8], R[:, 9], (R[:, 10] > 0, R[:, 11] > 0), tau2)
        tt = tau1 if g1 else tau2                           # slow-only: the single (first) store should find tau2
        cov = covers(R[:, 2], R[:, 3], (R[:, 4] > 0, R[:, 5] > 0), tt)
        fast_cov = f"{cov[det].mean():9.2f}" if (g1 or g2) and det.any() else f"{'-':>9s}"
        l2 = f"{np.median(np.log2(R[det, 1] / tt)):+8.2f}" if (g1 or g2) and det.any() else f"{'-':>8s}"
        s_cov = f"{scov[sdet].mean():10.2f}" if g1 and g2 and sdet.any() else f"{'-':>10s}"
        print(f"{scen:15s} {det.mean():8.2f} {fast_cov} {l2} {sdet.mean():8.2f} {s_cov}   (n={len(R)})")


def report_ttd(res):
    taus = mm.TAU0_YEARS_DEFAULT
    nt = taus.size
    print(f"{'scenario':10s} {'cover':>6s} {'hi open':>7s} {'lo<=true':>8s} {'alpha':>6s} {'alpha true':>10s} "
          f"{'pooled cover':>12s} {'het rej':>7s} {'pooled range (median)':>22s}")
    for scen, R in res.items():
        tau0 = TTD[scen]
        prof = R[:, 2:2 + nt]
        ok = prof >= -mm.CUT95
        lo = np.array([taus[np.flatnonzero(r).min()] for r in ok])
        hi = np.array([taus[np.flatnonzero(r).max()] for r in ok])
        hio = ok[:, -1]
        if tau0 is None:
            cov = hio
            lov = np.ones(len(R), bool)
        else:
            cov = (lo <= tau0) & ((hi >= tau0) | hio)
            lov = lo <= tau0
        pc, het, rngs = [], [], []
        for g in range(len(R) // 10):
            P = prof[g * 10:(g + 1) * 10]
            L = P.sum(0)
            okp = L >= L.max() - mm.CUT95
            plo, phi = taus[np.flatnonzero(okp).min()], taus[np.flatnonzero(okp).max()]
            pc.append(okp[-1] if tau0 is None else (plo <= tau0) & ((phi >= tau0) | okp[-1]))
            from scipy.stats import chi2
            het.append(chi2.sf(-2 * L.max(), 9) < 0.05)
            rngs.append((plo, phi))
        rl = np.median(np.array(rngs), axis=0) if rngs else (np.nan, np.nan)
        print(f"{scen:10s} {cov.mean():6.2f} {hio.mean():7.2f} {lov.mean():8.2f} {np.median(R[:, 1]):6.2f} "
              f"{np.median(R[:, 0]):10.2f} {np.mean(pc):12.2f} {np.mean(het):7.2f} {f'{rl[0]:g}-{rl[1]:g} yr':>22s}"
              f"   (n={len(R)}, groups={len(pc)})")


def report_ttd_mixed(res):
    """Pool groups of 5 + 5 records with different tau0: does the heterogeneity test notice, and is the pooled lower
    limit still below the smaller tau0 (what a washout lower limit needs)?"""
    from scipy.stats import chi2
    taus = mm.TAU0_YEARS_DEFAULT
    nt = taus.size
    print("\nmixed pools (5 records at each tau0): heterogeneity rejection, pooled lower limit <= smaller tau0, "
          "median pooled range")
    for a, b in (("tau0_1yr", "tau0_16yr"), ("tau0_1yr", "tau0_4yr"), ("tau0_4yr", "tau0_16yr")):
        A, Bp = res[a][:, 2:2 + nt], res[b][:, 2:2 + nt]
        rej, ok, rr = [], [], []
        for g in range(min(len(A), len(Bp)) // 5):
            L = np.vstack([A[g * 5:(g + 1) * 5], Bp[g * 5:(g + 1) * 5]]).sum(0)
            sel = L >= L.max() - mm.CUT95
            rej.append(chi2.sf(-2 * L.max(), 9) < 0.05)
            lo, hi = taus[np.flatnonzero(sel).min()], taus[np.flatnonzero(sel).max()]
            ok.append(lo <= TTD[a])
            rr.append((lo, hi))
        m = np.median(np.array(rr), axis=0)
        print(f"  {a} + {b}: {np.mean(rej):.2f}  {np.mean(ok):.2f}  {m[0]:g}-{m[1]:g} yr   (groups={len(rej)})")


def report_lam(res):
    print(f"{'scenario':9s} {'bias':>6s} {'cov pct':>7s} {'cov basic':>9s} {'cov bc':>6s} {'width pct':>9s} "
          f"{'lo>5% pct':>9s} {'lo>5% bc':>8s}")
    for scen, R in res.items():
        s, est = R[:, 0], R[:, 1]
        c = [(R[:, 2 + 2 * k] <= s + 1e-9) & (R[:, 3 + 2 * k] >= s - 1e-9) for k in range(3)]
        print(f"{scen:9s} {np.median(est - s):+6.3f} {c[0].mean():7.2f} {c[1].mean():9.2f} {c[2].mean():6.2f} "
              f"{np.median(R[:, 3] - R[:, 2]):9.2f} {np.mean(R[:, 2] > 0.05):9.2f} {np.mean(R[:, 6] > 0.05):8.2f}"
              f"   (n={len(R)})")


if __name__ == "__main__":
    part = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    scen = {"flow": FLOW, "ttd": TTD, "lam": LAM}[part]
    fn = {"flow": trial_flow, "ttd": trial_ttd, "lam": trial_lam}[part]
    jobs = [(s, 1000 * i + k) for i, s in enumerate(scen) for k in range(reps)]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(fn, jobs, chunksize=1))
    res = {s: np.array([o for (sj, _), o in zip(jobs, out) if sj == s]) for s in scen}
    print(__doc__.split("Usage")[0])
    {"flow": report_flow, "ttd": report_ttd, "lam": report_lam}[part](res)
    if part == "ttd":
        report_ttd_mixed(res)
