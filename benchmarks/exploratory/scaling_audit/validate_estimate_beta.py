"""Calibration study of fgta_scaling.estimate_beta with FractalGTA's neutral generators.

Measures, per cell: coverage of the 95% / 68% likelihood-ratio intervals and of the 95% / 68%
posterior credible intervals, their widths, bias of the MLE and posterior median, and the status
mix. Cells span beta, record length, cadence, nugget size, known-nugget mode (correct and
misspecified SD, simulation cut-off at 1/24 d and 1 d), outliers (robust vs Gaussian), stochastic
seasonality and heavy-tailed noise.

Usage: python validate_estimate_beta.py NREP OUT.csv WORKERS
"""
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.path.join(_REPO, "src")); _sys.path.insert(0, _REPO)
import csv, os, sys, time
from multiprocessing import Pool

import numpy as np

from fgta_scaling import estimate_beta
from benchmarks.generators import mask_jittered_monthly_gaps, generate

YR = 365.25


def make_mask(kind, rng):
    if kind == "m12":
        return mask_jittered_monthly_gaps(rng=rng)
    if kind == "m4":
        return mask_jittered_monthly_gaps(n_months=50, n_gaps=1, rng=rng)
    if kind == "m30":
        return mask_jittered_monthly_gaps(n_months=360, n_gaps=4, rng=rng)
    if kind == "reg12":
        return np.arange(150) * YR / 12.0
    if kind == "q20":  # quarterly, 20 yr
        base = np.arange(80) * YR / 4.0
        return np.sort(base + rng.uniform(-10, 10, size=base.size)) - base[0] + 10
    if kind == "w4":  # weekly, 4 yr
        base = np.arange(208) * 7.0
        return np.sort(base + rng.uniform(-1.5, 1.5, size=base.size)) - base[0] + 2
    raise ValueError(kind)


def cell_specs():
    C = []
    add = lambda name, **kw: C.append(dict(name=name, **kw))
    for b in (0.2, 0.5, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5):
        add(f"sp_m12_b{b}", mask="m12", dgp="spectral", beta=b)
        alt = "ou" if b < 1.8 else "fgn_fbm"
        add(f"{alt}_m12_b{b}", mask="m12", dgp=alt, beta=b)
    for k in ("m4", "m30", "reg12", "q20", "w4"):
        for b in (0.5, 1.0, 1.6):
            add(f"sp_{k}_b{b}", mask=k, dgp="spectral", beta=b)
    for b in (0.5, 1.0):
        add(f"sp_m12_b{b}_nug0", mask="m12", dgp="spectral", beta=b, nug=0.0)
        add(f"sp_m12_b{b}_nug1", mask="m12", dgp="spectral", beta=b, nug=1.0)
    # Known nugget (true SD 0.3)
    for b in (0.2, 0.5, 0.8, 1.0, 1.6, 2.0):
        add(f"known_sp_m12_b{b}", mask="m12", dgp="spectral", beta=b, known=0.3)
        add(f"known_dt1_m12_b{b}", mask="m12", dgp="spectral", beta=b, known=0.3, dt=1.0)
    for b in (0.5, 1.0):
        add(f"known_lo_m12_b{b}", mask="m12", dgp="spectral", beta=b, known=0.2)
        add(f"known_hi_m12_b{b}", mask="m12", dgp="spectral", beta=b, known=0.45)
        add(f"known_sp_m30_b{b}", mask="m30", dgp="spectral", beta=b, known=0.3)
    # Robustness
    for k in ("m12", "m30"):
        add(f"out_gauss_{k}_b1.0", mask=k, dgp="spectral", beta=1.0, outliers=0.03)
        add(f"out_robust_{k}_b1.0", mask=k, dgp="spectral", beta=1.0, outliers=0.03, robust=True)
    add("clean_robust_m12_b1.0", mask="m12", dgp="spectral", beta=1.0, robust=True)
    add("t5noise_m12_b1.0", mask="m12", dgp="spectral", beta=1.0, tnoise=5)
    for b in (0.5, 1.0, 1.6):
        add(f"stochseason_m12_b{b}", mask="m12", dgp="spectral", beta=b, stoch_season=True)
    # Supplement: separate nugget-SD misspecification from the sub-daily bandwidth effect.
    # dt=1 simulations match the model's default f_cut (0.5/day); fc12 tells the model the true
    # simulation bandwidth (12/day) for dt=1/24 data.
    for b in (0.5, 1.0):
        add(f"known_lo_dt1_m12_b{b}", mask="m12", dgp="spectral", beta=b, known=0.2, dt=1.0)
        add(f"known_hi_dt1_m12_b{b}", mask="m12", dgp="spectral", beta=b, known=0.45, dt=1.0)
    for b in (0.5, 0.8, 1.0):
        add(f"known_fc12_m12_b{b}", mask="m12", dgp="spectral", beta=b, known=0.3, f_cut=12.0)
    add("known_dt1_m30_b1.0", mask="m30", dgp="spectral", beta=1.0, known=0.3, dt=1.0)
    return C


def simulate(spec, rng):
    """Draw one record (times, y) for a cell spec."""
    t = make_mask(spec["mask"], rng)
    dt = spec.get("dt", 1.0 / 24.0)
    x = generate(spec["dgp"], t, spec["beta"], rng=rng, dt=dt)
    nug = spec.get("nug", 0.3)
    if spec.get("tnoise"):
        nu = spec["tnoise"]
        e = rng.standard_t(nu, size=t.size) * nug / np.sqrt(nu / (nu - 2))
    else:
        e = nug * rng.normal(size=t.size)
    phase = rng.uniform(0, 2 * np.pi)
    if spec.get("stoch_season"):
        # annual amplitude follows a random walk across years (SD 0.15 per year)
        yrs = np.floor(t / YR).astype(int)
        amp = 0.8 + np.cumsum(rng.normal(0, 0.15, size=yrs.max() + 1))
        season = amp[yrs] * np.cos(2 * np.pi * t / YR + phase)
    else:
        season = 0.8 * np.cos(2 * np.pi * t / YR + phase)
    y = x + e + season
    if spec.get("outliers"):
        k = max(1, int(round(spec["outliers"] * t.size)))
        idx = rng.choice(t.size, size=k, replace=False)
        y[idx] += rng.choice([-1.0, 1.0], size=k) * 4.0 * np.std(x)
    return t, y


def one(task):
    spec, seed = task
    t, y = simulate(spec, np.random.default_rng(seed))
    r = estimate_beta(t, y, nugget_sd=spec.get("known"), robust=spec.get("robust", False),
                     f_cut_day=spec.get("f_cut", 0.5))
    b = spec["beta"]
    return dict(cell=spec["name"], seed=seed, beta=b, n=t.size, mle=r.beta_mle,
                lr95_lo=r.beta_ci95[0], lr95_hi=r.beta_ci95[1], lr68_lo=r.beta_ci68[0], lr68_hi=r.beta_ci68[1],
                median=r.beta_median, mean=r.beta_mean, cr95_lo=r.beta_cri95[0], cr95_hi=r.beta_cri95[1],
                cr68_lo=r.beta_cri68[0], cr68_hi=r.beta_cri68[1], status=r.status, nugfrac=r.nugget_fraction_mle,
                wmin=r.diagnostics.get("obs_weights_min"), runtime=r.runtime_sec)


def tasks(nrep):
    out, s = [], 7_000_000
    for spec in cell_specs():
        for _ in range(nrep):
            s += 1
            out.append((spec, s))
    return out


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [t for t in tasks(nrep) if t[1] not in done]
    print(f"{len(todo)} tasks", flush=True)
    t0, header = time.time(), not os.path.exists(outp)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, row in enumerate(p.imap_unordered(one, todo, chunksize=4)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if header:
                    w.writeheader()
            w.writerow(row)
            f.flush()
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("validation finished", flush=True)
