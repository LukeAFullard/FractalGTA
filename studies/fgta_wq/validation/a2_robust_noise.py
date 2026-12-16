"""Roadmap A2: a misspecification-robust noise family for the trend test.

signal_test with the power-law family runs at ~9% false positives under two-pool OU noise (trend_calibration.py).
Here the engine's grid is widened with non-power-law shapes (covariance.ROBUST_SHAPES: broken power laws and two-pool
OU mixtures) and the test averages over noise families. Variants (same records, same seeds):
  powerlaw       1/f^beta + nugget, null simulated at the H1 REML optimum (current default)
  powerlaw_post  same family, null parameters drawn per replicate from the H1-fit posterior (null="h1post")
  robust_post    + all 24 ROBUST_SHAPES (breaks at 1, 4 and 10 yr periods), posterior null
  robust4_post   + the ROBUST_SHAPES with breaks at <= 4 yr only, posterior null
  (A first run with the robust family and the single-optimum null raised false positives at pure 1/f^1.5 from 8% to
  12%: one best-fitting flexible shape can understate long memory. Hence the posterior null.)
DGPs: the seven of trend_calibration.py, plus two misspecified processes that are NOT in the robust family:
  ou3       three storages (7 d, 200 d, 5000 d; variance shares 0.2 / 0.3 / 0.5)
  bpl_off   broken power law off the grid: f^-1.8 below a 2.5-yr period, f^-0.3 above
Power rows: pure_b10 and storage_mod with a 1-SD trend over the record.
Oracle check for bpl_off (is its failure fixable?): the TRUE broken power law is put on the menu as the only extra
shape, with prior weight 0.5 and 0.99.
Usage: python a2_robust_noise.py [trials] [B]     (set A2_CACHE=DIR to make a run resumable)
       python a2_robust_noise.py oracle [trials] [B]
"""
import os, sys, zlib, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.covariance import ROBUST_SHAPES, M_DEFAULT
from fgta_wq.design import harmonics, trend_column

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trend_calibration as tc  # noqa: E402

R4 = [s for s in ROBUST_SHAPES if s[0] != "bpl" or s[1][2] <= 4 * 365.25]
VARIANTS = {"powerlaw": {}, "powerlaw_post": {"null": "h1post"},
            "robust_post": {"noise": "robust", "null": "h1post"},
            "robust4_post": {"extra_shapes": R4, "null": "h1post"}}
CACHE = os.environ.get("A2_CACHE")


def sim_spectrum(S, nd, rng, M=M_DEFAULT):
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M)
    s0 = int(rng.integers(0, M - nd))
    return x[s0:s0 + nd]


def gen(dgp, seed, trend_sd):
    if dgp not in ("ou3", "bpl_off"):
        return tc.gen(dgp, seed, trend_sd)
    rng = np.random.default_rng(seed)
    nd = int((tc.YRS + tc.BURN) * 365.25)
    t = tc.mask(rng)
    if dgp == "ou3":
        x = (np.sqrt(0.2) * tc.ou(nd, 7, rng) + np.sqrt(0.3) * tc.ou(nd, 200, rng) + np.sqrt(0.5) * tc.ou(nd, 5000, rng))[t]
    else:
        f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
        S = np.zeros_like(f)
        fb = 1.0 / (2.5 * 365.25)
        g = f[1:]
        S[1:] = np.where(g >= fb, g ** -0.3, fb ** -0.3 * (g / fb) ** -1.8)
        x = sim_spectrum(S, nd, rng)[t]
    x = x / x.std()
    y = np.sqrt(0.75) * x + np.sqrt(0.25) * rng.standard_normal(t.size)
    y = y + 0.6 * np.sin(2 * np.pi * t / 365.25)
    sd = y.std()
    y = y + trend_sd * sd * (t - t.mean()) / (t.max() - t.min())
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    return t.astype(float), y, X0, trend_sd * sd / ((t.max() - t.min()) / 365.25)


def trial(args):
    dgp, seed, trend_sd, B = args
    f = os.path.join(CACHE, f"{dgp}_{seed}_{trend_sd}_{B}.npy") if CACHE else None
    if f and os.path.exists(f):
        return np.load(f)
    t, y, X0, true_slope = gen(dgp, seed, trend_sd)
    x1 = trend_column(t)
    out = []
    for kw in VARIANTS.values():
        r = fw.signal_test(t, y, X0, x1, B=B, rng=seed, ci=True, **kw)
        out += [r.p_boot < 0.05, r.ci95[0] <= true_slope <= r.ci95[1], r.ci95[1] - r.ci95[0],
                not r.fit_h1.noise_shape.startswith("powerlaw")]
    out = np.array(out, float)
    if f:
        np.save(f, out)
    return out


BPL_TRUE = [("bpl", (1.8, 0.3, 2.5 * 365.25))]


def oracle_trial(args):
    i, B = args
    seed = 10007 * i + zlib.crc32(b"bpl_off") % 997
    t, y, X0, _ = gen("bpl_off", seed, 0.0)
    x1 = trend_column(t)
    out = []
    for w in (0.5, 0.99):
        r = fw.signal_test(t, y, X0, x1, B=B, rng=seed, extra_shapes=BPL_TRUE, extra_weight=w, null="h1post")
        out += [r.p_boot < 0.05, r.fit_h1.noise_shape.startswith("powerlaw")]
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "oracle":
    NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 199
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        R = np.array(list(ex.map(oracle_trial, [(i, B) for i in range(NTR)])), float)
    for j, w in enumerate((0.5, 0.99)):
        print(f"bpl_off, true shape on the menu, prior weight {w}: rejection {R[:, 2 * j].mean():.1%}; "
              f"REML optimum is a power law in {R[:, 2 * j + 1].mean():.0%} of records")
    sys.exit()

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    scen = [(d, 0.0) for d in ["pure_b05", "pure_b10", "pure_b15", "ou2", "heavy_nugget", "storage_dom", "storage_mod",
                                "ou3", "bpl_off"]] + [("pure_b10", 1.0), ("storage_mod", 1.0)]
    nv = len(VARIANTS)
    print(f"# {NTR} records per row, B = {B}. Rejection rate at 5% (MC SE ~{np.sqrt(.05*.95/NTR):.1%}); "
          f"CI95 coverage; median CI width relative to powerlaw; share of fits whose optimum is a non-power-law shape")
    print(f"{'DGP':13s} {'trend':>5s} " + " ".join(f"{v:>26s}" for v in VARIANTS))
    print(f"{'':19s}" + " ".join(f"{'rej':>6s} {'cov':>5s} {'width':>6s} {'xshape':>6s}" for _ in VARIANTS))
    for dgp, tr in scen:
        jobs = [(dgp, 10007 * i + zlib.crc32(dgp.encode()) % 997 + (5 if tr else 0), tr, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)), dtype=float).reshape(NTR, nv, 4)
        w0 = np.median(R[:, 0, 2])
        print(f"{dgp:13s} {tr:5.1f} " + " ".join(
            f"{R[:, v, 0].mean():6.1%} {R[:, v, 1].mean():5.0%} {np.median(R[:, v, 2]) / w0:6.2f} {R[:, v, 3].mean():6.0%}"
            for v in range(nv)), flush=True)
