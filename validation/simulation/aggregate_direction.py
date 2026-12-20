"""Confidence in the direction of change across sites (Snelder, Fraser and Whitehead 2022): is C_T calibrated?

Question. For a domain of K sites, C_T is the confidence that more than half of the sites truly change in the modal
direction of their estimates. Snelder et al. compute it from the site confidences C_i with a normal approximation,
optionally correcting the variance for cross-site correlation (Douglas et al. 2000) with the correlation of
concurrent observations. Their site C_i comes from the (seasonal) Mann-Kendall statistic, which ignores persistence.
regional_test computes C_T from its joint bootstrap draws instead. This script asks which version means what it says.

Design, fixed before any run (K = 9 sites, so neither the truth nor the estimate can tie):
  noise   the regions of regional_pooling.py: indep, coh05, coh08 (constant coherence 0, 0.5, 0.8; beta 0.7-1.3) and
          twoscale (cross-site structure NOT of the model's form; reported, not a criterion)
  trends  each site its own linear change over the 25-yr record, in SD of y:
            het0   N(0, 0.5^2)     weak site trends, no regional tendency
            het+   N(0.3, 0.6^2)   weak site trends, a regional tendency upward
            wide   N(0, 1.5^2)     clear site trends, no regional tendency
  truth   the true majority direction: the sign of sum(sign(true slope_i))
  methods mk_ind   seasonal Mann-Kendall C_i (months as seasons), Snelder's formula, sites independent
          mk_cor   the same with the Douglas correction, rho = correlation of concurrent (same month) observations
          fg_ind   fgta_wq site confidences (regional_test), Snelder's formula, sites independent
          fg_cor   the same with the Douglas correction, rho = cross-site correlation of the site t statistics
          fg_joint C_T from the joint bootstrap draws (RegionalResult.direction.C_T)
Each method's modal direction D_T comes from its own site estimates.

Scoring: a claim is correct when D_T equals the true majority direction. Reliability by confidence class (LWP-TRENDS
classes: <= 0.67, 0.67-0.90, 0.90-0.95, > 0.95): the share correct should be at least the lower edge of the class.

Criterion, fixed before any run: fg_joint becomes the C_T that regional_test reports if, in each of indep, coh05 and
coh08 (trend scenarios pooled), the share correct is at least 0.90 among its claims with C_T > 0.90 and at least
0.67 among claims with 0.67 < C_T <= 0.90, each allowing two Monte Carlo standard errors. If it fails, the failure
is reported and the method is not tuned on these runs. Expected from theory: mk_ind is overconfident whenever there
is persistence or cross-site correlation; the Douglas correction helps but uses the correlation of observations,
not of trend errors.

Usage: python aggregate_direction.py [regions per row] [B]     (set CACHE=DIR to make a run resumable)
"""
import os, sys, zlib, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
from scipy.stats import norm
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from regional_pooling import gen, YRS

K = 9
TRENDS = {"het0": (0.0, 0.5), "het+": (0.3, 0.6), "wide": (0.0, 1.5)}
METHODS = ("mk_ind", "mk_cor", "fg_ind", "fg_cor", "fg_joint")
CLASSES = ((0.5, 0.67), (0.67, 0.90), (0.90, 0.95), (0.95, 1.0))
CACHE = os.path.join(os.environ["CACHE"], "aggregate_direction") if os.environ.get("CACHE") else None


def seasonal_mk(t, y):
    """Seasonal Kendall S and Var(S) with calendar months as seasons (no ties in continuous data)."""
    m = ((t / 365.25) % 1 * 12).astype(int)
    S, V = 0.0, 0.0
    for k in range(12):
        z = y[m == k][np.argsort(t[m == k])]
        n = z.size
        if n < 2:
            continue
        S += np.sum(np.sign(z[None, :] - z[:, None])[np.triu_indices(n, 1)])
        V += n * (n - 1) * (2 * n + 5) / 18.0
    return S, V


def mk_p_increase(S, V):
    if S == 0:
        return 0.5
    C = norm.cdf((abs(S) - 1) / np.sqrt(V))
    return C if S > 0 else 1.0 - C


def obs_corr(T, Y):
    """Pairwise correlation of concurrent observations (same year and month), Snelder et al. eq. 16."""
    ym = [np.floor(t / 365.25 * 12).astype(int) for t in T]
    R = np.eye(len(T))
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            _, a, b = np.intersect1d(ym[i], ym[j], return_indices=True)
            R[i, j] = R[j, i] = np.corrcoef(Y[i][a], Y[j][b])[0, 1] if a.size > 2 else 0.0
    return R


def trial(args):
    dgp, tr, seed, B = args
    f = os.path.join(CACHE, f"{dgp}_{tr}_{seed}_{B}.npy") if CACHE else None
    if f and os.path.exists(f):
        return np.load(f)
    sites, _, _ = gen(dgp, 0, seed, K)
    rng = np.random.default_rng(seed + 1)
    mu, sd = TRENDS[tr]
    slopes = (mu + sd * rng.standard_normal(K)) / YRS              # per year, in SD of y
    T, Y = [], []
    for i, nm in enumerate(sites):
        t, y, X0, x1 = sites[nm]
        y = y + slopes[i] * (t - t.mean()) / 365.25
        sites[nm] = (t, y, X0, x1)
        T.append(t); Y.append(y)
    truth = int(np.sign(np.sum(np.sign(slopes))))
    p_mk = np.array([mk_p_increase(*seasonal_mk(t, y)) for t, y in zip(T, Y)])
    d_mk, _, c_mk_ind = fw.aggregate_direction(p_mk)
    _, _, c_mk_cor = fw.aggregate_direction(p_mk, obs_corr(T, Y))
    r = fw.regional_test(sites, B=B, rng=seed)
    a = r.direction
    out = np.array([truth, d_mk, c_mk_ind, d_mk, c_mk_cor, a.direction, a.C_T_indep, a.direction, a.C_T_corr,
                    a.direction, a.C_T], float)
    if f:
        np.save(f, out)
    return out


def score(R, mse=True):
    """R: rows of trial(). Returns per method: list of (n, share correct) per class, and the mean C and accuracy."""
    truth = R[:, 0]
    res = {}
    for m, nm in enumerate(METHODS):
        d, c = R[:, 1 + 2 * m], R[:, 2 + 2 * m]
        ok = d == truth
        cls = []
        for lo, hi in CLASSES:
            sel = (c > lo) & (c <= hi) if lo > 0.5 else (c <= hi)
            cls.append((int(sel.sum()), float(ok[sel].mean()) if sel.any() else np.nan))
        res[nm] = (cls, float(c.mean()), float(ok.mean()))
    return res


def passes(n, share, lo):
    return n == 0 or share >= lo - 2 * np.sqrt(lo * (1 - lo) / n)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    print(f"# {NTR} regions per row, K = {K} sites, B = {B}. Each cell: claims in the class (n) and the share of them "
          f"whose modal direction is the true majority direction (should be at least the class's lower edge).")
    allR = {}
    for dgp in ("indep", "coh05", "coh08", "twoscale"):
        Rd = []
        for tr in TRENDS:
            jobs = [(dgp, tr, 7919 * i + zlib.crc32(f"agg{dgp}{tr}".encode()) % 1000, B) for i in range(NTR)]
            with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
                Rd.append(np.array(list(ex.map(trial, jobs, chunksize=1))))
        allR[dgp] = Rd
        for name, R in [(tr, x) for tr, x in zip(TRENDS, Rd)] + [("pooled", np.concatenate(Rd))]:
            print(f"\n## {dgp}, trends {name}")
            print(f"{'method':9s} " + " ".join(f"{f'{lo:.2f}-{hi:.2f}':>16s}" for lo, hi in CLASSES)
                  + f" {'mean C':>7s} {'correct':>8s}")
            for nm, (cls, mc, acc) in score(R).items():
                print(f"{nm:9s} " + " ".join(f"{n:5d} {s:>9.1%} " if n else f"{n:5d} {'-':>9s} " for n, s in cls)
                      + f" {mc:7.2f} {acc:8.1%}")
        sys.stdout.flush()
    print("\n## Criterion (fg_joint; indep, coh05, coh08 pooled over trends): share correct >= 0.90 above C_T 0.90 and "
          ">= 0.67 in 0.67-0.90, allowing 2 MC SE")
    ok_all = True
    for dgp in ("indep", "coh05", "coh08"):
        cls = score(np.concatenate(allR[dgp]))["fg_joint"][0]
        n_hi = cls[2][0] + cls[3][0]
        R = np.concatenate(allR[dgp]); c = R[:, 10]; okd = R[:, 9] == R[:, 0]
        s_hi = float(okd[c > 0.90].mean()) if n_hi else np.nan
        p_hi, p_mid = passes(n_hi, s_hi, 0.90), passes(cls[1][0], cls[1][1], 0.67)
        ok_all &= p_hi and p_mid
        print(f"  {dgp:7s} C_T > 0.90: {n_hi} claims, {s_hi:.1%} correct ({'pass' if p_hi else 'FAIL'}); "
              f"0.67-0.90: {cls[1][0]} claims, {cls[1][1]:.1%} correct ({'pass' if p_mid else 'FAIL'})")
    print(f"  overall: {'PASS' if ok_all else 'FAIL'}")
