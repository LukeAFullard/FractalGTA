"""Validation of `uniform_trend_test` (docs/fgta_trend_inference.md, study 11).

Modes
  python uniform_validate.py grid L SEED R OUT.csv
      False-trend rate by direct simulation at every point of a fine (beta, f) grid: beta 0-2 in
      steps of 0.05 and 61 nugget fractions (the 31 calibration-grid values and their logit
      midpoints),
      R trend-free series each, drawn from trend_test's own model. One test construction (seed
      SEED) for emw_ceiling.py's design of length L.
  python uniform_validate.py refine L SEED R IN.csv OUT.csv
      The 40 points with the highest rate in IN.csv, again with R fresh series each (removes the
      selection bias of taking the largest of many noisy rates).
  python uniform_validate.py villain SEED R OUT.csv
      The least favourable nulls at which study 10 tested trend_test's p_decision (including the
      random walk hidden in white noise), R trend-free series each.
  python uniform_validate.py worlds SEED OUT.csv
      Power and false-trend rate in the 18 worlds of emw_ceiling.py (2000 series each), for caps
      2 and 1.5, next to the ceiling.
  python uniform_validate.py reclen NREP OUT.csv WORKERS
      The records of record_length.py / mdt_validate.py (same seeds; spectral synthesis, not the
      test's model): beta 0.5 / 1 / 1.6, trend 0 / 0.5 / 1 SD per decade, and the spectrum that
      steepens beyond a year (0.4 to 1.8, no trend; outside the test's null set); first 10 and
      20 yr (LENGTHS) of a 40-yr jittered monthly record, each with its own test construction.
      Compare with mdt_validate_100rep.csv.gz (trend_test's p_decision on the same records).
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
from scipy import special

from fgta_scaling import uniform_trend as U
from fgta_scaling.beta_inference import F_MAX, F_MIN
from emw_ceiling import design

HERE = _os.path.dirname(_os.path.abspath(__file__))


def prepared(L, seed, caps=(2.0,)):
    return U._Prepared(design(L), harmonics=2, period=365.25, cov=None, f_cut_day=0.5, max_resolved_modes=None,
                       beta_max=2.0, alternative=U.DEFAULT_ALTERNATIVE, n_per_node=U.DEFAULT_N_PER_NODE, alpha=0.05,
                       caps=list(caps), rng=np.random.default_rng(seed))


def null_draws(prep, beta, f, n, rng, slope=0.0):
    eng = prep.eng
    e = U._eig(eng.ws, eng.x, beta)
    st = U._NodeStats(e, np.array([f]))
    return (e["E"] @ (np.sqrt(1.0 / st.il[0])[:, None] * rng.standard_normal((eng.m, n)))
            + np.sqrt(st.c[0]) * eng.x[:, None] * rng.standard_normal(n)[None, :] + slope * eng.x[:, None])


def fine_points():
    betas = np.round(np.arange(0.0, 2.0 + 1e-9, 0.05), 4)
    u = np.linspace(special.logit(F_MIN), special.logit(F_MAX), 2 * U.N_F_CHECK - 1)
    fs = special.expit(u)
    return [(b, f, bool(abs(b * 10 - round(b * 10)) < 1e-9 and k % 2 == 0)) for b in betas for k, f in enumerate(fs)]


def grid(L, seed, R, outp):
    t0 = time.time()
    prep = prepared(L, seed)
    cv = prep.caps[2.0]["cv"]
    rows = []
    for i, (b, f, on) in enumerate(fine_points()):
        rng = np.random.default_rng([seed, L, i])
        T = prep.stat_z(null_draws(prep, b, f, R, rng), 2.0)
        rows.append(dict(L=L, seed=seed, beta=b, f=f, on_grid=on, n=R, rate=float(np.mean(T >= cv))))
        if i % 200 == 0:
            print(L, seed, i, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False)
    print("grid finished", flush=True)


def refine(L, seed, R, inp, outp):
    d = pd.read_csv(inp).sort_values("rate", ascending=False).head(40)
    prep = prepared(L, seed)
    cv = prep.caps[2.0]["cv"]
    rows = []
    for k, r in enumerate(d.itertuples()):
        rng = np.random.default_rng([seed, L, 10_000 + k])
        T = prep.stat_z(null_draws(prep, r.beta, r.f, R, rng), 2.0)
        rows.append(dict(L=L, seed=seed, beta=r.beta, f=r.f, on_grid=r.on_grid, rate_stage1=r.rate, n=R,
                         rate=float(np.mean(T >= cv))))
    pd.DataFrame(rows).to_csv(outp, index=False)
    print("refine finished", flush=True)


def worlds(seed, outp):
    w = pd.read_csv(_os.path.join(HERE, "emw_worlds.csv"))
    rows = []
    for L in (10, 20, 40):
        prep = prepared(L, seed, caps=(2.0, 1.5))
        for cap in (2.0, 1.5):
            cv = prep.caps[cap]["cv"]
            for r in w[w.L == L].itertuples():
                if r.beta0 > cap:
                    continue
                for rate, s in ((r.rate, r.s), (0.0, 0.0)):
                    if rate == 0.0 and r.rate != 0.5:
                        continue
                    rng = np.random.default_rng([seed, L, int(10 * r.beta0), int(10 * rate)])
                    T = prep.stat_z(null_draws(prep, r.beta0, r.f0, 2000, rng, slope=s), cap)
                    rows.append(dict(seed=seed, L=L, cap=cap, beta0=r.beta0, rate=rate, f0=r.f0,
                                     power=float(np.mean(T >= cv))))
        print(L, "done", flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False)


def villain(seed, R, outp):
    """The least favourable nulls of study 10, where trend_test's p_decision was tested (200
    records each; up to 16% false trends): R trend-free series at each, same test construction as
    `grid`."""
    o = pd.read_csv(_os.path.join(HERE, "emw_ours.csv.gz"))
    o = o[o.kind == "lfd"]
    pdec = o.groupby(["L", "beta0", "f0"]).p_decision.apply(lambda s: float((s < 0.05).mean()))
    rows = []
    for L in (10, 20, 40):
        prep = prepared(L, seed)
        cv = prep.caps[2.0]["cv"]
        for k, ((LL, b, f), pd_rate) in enumerate(pdec.items()):
            if LL != L:
                continue
            rng = np.random.default_rng([seed, L, 20_000 + k])
            T = prep.stat_z(null_draws(prep, b, f, R, rng), 2.0)
            rows.append(dict(L=L, seed=seed, beta=b, f=f, n=R, rate=float(np.mean(T >= cv)),
                             p_decision_rate=pd_rate, p_decision_n=200))
        print(L, "done", flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False)


TIP = (1.5, 1.0)
LENGTHS = (10, 20)


def reclen_one(task):
    from record_length import _series, cells
    spec, seed = task
    rng = np.random.default_rng(seed)
    t, y = _series(spec, rng)
    rows = []
    for L in LENGTHS:
        k = t <= t[0] + L * 365.25
        r = U.uniform_trend_test(t[k], y[k], tipping_caps=TIP, random_state=rng)
        row = dict(cell=spec["name"], seed=seed, L=L, n=int(k.sum()), true_slope=spec["rate"] / 10.0,
                   p_uniform=r.p_value, slope=r.slope_per_yr, ci_lo=r.slope_ci[0], ci_hi=r.slope_ci[1],
                   beta_hat=r.beta_mle, f_hat=r.nugget_fraction, beta_tipping=r.beta_tipping, mdt=r.mdt,
                   runtime=r.runtime_sec)
        row.update({f"p_cap{c}": r.p_by_cap.get(c, np.nan) for c in TIP})
        rows.append(row)
    return rows


def reclen(nrep, outp, workers):
    from record_length import cells
    todo = [(c, 31_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
    done = set()
    if os.path.exists(outp) and os.path.getsize(outp) > 0:
        done = set(pd.read_csv(outp).seed)
    todo = [x for x in todo if x[1] not in done]
    todo.sort(key=lambda x: x[1] % 1000)
    print(f"{len(todo)} tasks", flush=True)
    t0, header = time.time(), not (os.path.exists(outp) and os.path.getsize(outp) > 0)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, rows in enumerate(p.imap_unordered(reclen_one, todo, chunksize=1)):
            for row in rows:
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if header:
                        w.writeheader()
                w.writerow(row)
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("reclen finished", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "grid":
        grid(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif mode == "refine":
        refine(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif mode == "villain":
        villain(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif mode == "worlds":
        worlds(int(sys.argv[2]), sys.argv[3])
    elif mode == "reclen":
        reclen(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
