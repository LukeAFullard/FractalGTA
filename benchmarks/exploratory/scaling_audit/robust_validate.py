"""Validation of uniform_trend_test(robust=True) (docs/fgta_trend_inference.md, study 12).

The robust test replaces outlying points of the deseasonalised series by the median of their
neighbours (`uniform_trend._clip`) and calibrates on the trend-free bank clipped the same way, so
under the model the false-trend rate is at most alpha at every node by construction.

Modes
  python robust_validate.py grid L SEED R OUT.csv
      Gaussian false-trend rate of the robust test (cap 2) at beta 0-2 in steps of 0.1 and the
      61 nugget fractions of uniform_validate.fine_points, R trend-free series each.
  python robust_validate.py refine L SEED R IN.csv OUT.csv
      The 30 points with the highest rate in IN.csv again, R fresh series each.
  python robust_validate.py contam L SEED R OUT.csv
      Plain vs robust test (same construction and bank) on series from the model plus negative
      dips (dilution: a share p of samples lowered by mag x (1 + |N(0,1)|) robust SDs of the
      series' month-to-month change) or symmetric spikes, at trend-free points and at the
      worlds of emw_ceiling.py (trends of 0.5 and 1 SD per decade); R series each.
"""
import os as _os, sys as _sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_os.path.join(_HERE, "..", "..", "..", "src"), _HERE]

import sys, time
import numpy as np
import pandas as pd
from fgta_scaling import uniform_trend as U
from emw_ceiling import design
import uniform_validate as V

CASES = {  # name: (share of samples, size, sign)
    "gauss": (0.0, 0.0, -1),
    "dips2_m4": (0.02, 4.0, -1),
    "dips5_m4": (0.05, 4.0, -1),
    "dips10_m3": (0.10, 3.0, -1),
    "spikes5_m4": (0.05, 4.0, 0),
}
NULLS = [(2.0, 0.823), (2.0, 0.035), (2.0, 0.0001), (1.6, 0.156), (1.6, 0.0001), (1.0, 0.35), (1.0, 0.0001),
         (0.5, 0.999), (0.5, 0.0001)]


def prepared(L, seed):
    return U._Prepared(design(L), harmonics=2, period=365.25, cov=None, f_cut_day=0.5, max_resolved_modes=None,
                       beta_max=2.0, alternative=U.DEFAULT_ALTERNATIVE, n_per_node=U.DEFAULT_N_PER_NODE, alpha=0.05,
                       caps=[2.0], rng=np.random.default_rng(seed), clip_k=U.ROBUST_K)


def contaminate(prep, Z, rng, share, mag, sign):
    """Add dips/spikes in the time domain. Size unit: robust SD of the first difference of each
    series (the scale on which an isolated sample looks out of place)."""
    if share <= 0:
        return Z
    Q = prep.eng.ws.Q
    Y = Q @ Z
    unit = 1.4826 * np.median(np.abs(np.diff(Y, axis=0)), axis=0)
    hit = rng.random(Y.shape) < share
    sgn = -np.ones(Y.shape) if sign < 0 else rng.choice([-1.0, 1.0], size=Y.shape)
    Y = Y + hit * sgn * unit[None, :] * mag * (1.0 + np.abs(rng.standard_normal(Y.shape)))
    return Q.T @ Y


def grid(L, seed, R, outp):
    t0 = time.time()
    prep = prepared(L, seed)
    cv = prep.caps[2.0]["cv"]
    rows = []
    pts = [p for p in V.fine_points() if abs(p[0] * 10 - round(p[0] * 10)) < 1e-9]
    for i, (b, f, on) in enumerate(pts):
        rng = np.random.default_rng([seed, L, i, 77])
        T = prep.stat_z(V.null_draws(prep, b, f, R, rng), 2.0)
        rows.append(dict(L=L, seed=seed, beta=b, f=f, on_grid=on, n=R, rate=float(np.mean(T >= cv))))
        if i % 200 == 0:
            print(L, seed, i, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False)
    print("grid finished", flush=True)


def refine(L, seed, R, inp, outp):
    d = pd.read_csv(inp).sort_values("rate", ascending=False).head(30)
    prep = prepared(L, seed)
    cv = prep.caps[2.0]["cv"]
    rows = []
    for k, r in enumerate(d.itertuples()):
        rng = np.random.default_rng([seed, L, 30_000 + k])
        T = prep.stat_z(V.null_draws(prep, r.beta, r.f, R, rng), 2.0)
        rows.append(dict(L=L, seed=seed, beta=r.beta, f=r.f, rate_stage1=r.rate, n=R, rate=float(np.mean(T >= cv))))
    pd.DataFrame(rows).to_csv(outp, index=False)
    print("refine finished", flush=True)


def contam(L, seed, R, outp):
    t0 = time.time()
    prep = prepared(L, seed)
    c = prep.caps[2.0]
    eng = prep.eng
    w = pd.read_csv(_os.path.join(_HERE, "emw_worlds.csv")).query("L == @L")
    pts = [(b, f, 0.0, 0.0) for b, f in NULLS] + [(r.beta0, r.f0, r.rate, r.s) for r in w.itertuples() if r.rate > 0]
    rows = []
    for name, (share, mag, sign) in CASES.items():
        for k, (b, f, rate, s) in enumerate(pts):
            rng = np.random.default_rng([seed, L, k, int(share * 100), int(mag * 10), sign + 1])
            Z = contaminate(prep, V.null_draws(prep, b, f, R, rng, slope=s), rng, share, mag, sign)
            Q1, B1 = eng.node_quad(Z)
            T_plain = eng.stat(Q1, B1, c["bmask"], c["loglam"])
            Zc, mask = prep.clipz(Z, return_mask=True)
            Q1, B1 = eng.node_quad(Zc)
            T_rob = eng.stat(Q1, B1, c["bmask"], c["loglam"])
            rows.append(dict(L=L, seed=seed, case=name, beta=b, f=f, rate=rate, n=R,
                             plain=float(np.mean(T_plain >= c["cv_plain"])), robust=float(np.mean(T_rob >= c["cv"])),
                             clipped_per_series=float(mask.sum(axis=0).mean())))
        print(L, name, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False)
    print("contam finished", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "grid":
        grid(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif mode == "refine":
        refine(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif mode == "contam":
        contam(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
