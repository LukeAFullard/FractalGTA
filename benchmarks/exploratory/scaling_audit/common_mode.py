"""Same-bottle controls: trend power when co-measured constituents share the target's wandering.

Idea: the slow wandering that hides a trend in (say) nitrate is partly driven by catchment state
(wetness, groundwater fraction, flow path) that also moves chloride, conductance or another solute
measured in the same bottle. If those controls carry the shared wandering but not the target's
trend, entering them as covariates removes part of the wandering and leaves the trend.

Model (12-yr jittered monthly mask, all wandering processes unit SD, same beta):
  target   y   = sqrt(s_y) h + sqrt(1 - s_y) u + DELTA * ramp + 0.3 e + 0.8 cos(season)
  control  c_k = sqrt(s_c) H + sqrt(1 - s_c) v_k + DELTA_C * ramp + 0.3 e_k + 0.5 cos(season_k)
h, u, v_k are independent fractal processes; H = h, or (cell "filt") h passed through a
first-order low-pass filter with a 1-yr time constant (the control responds more slowly to the
same driver) and re-standardised. ramp runs from -1/2 to 1/2 over the record, so DELTA is the
trend size in units of the target's wandering SD.

Methods (all trend_test with Monte Carlo calibration, n_boot=NB; p_boot, p_boot_null and
p_decision are recorded):
  alone   no covariates
  c1      control c_1 as a covariate
  c4      controls c_1..c_4 as four covariates
  oracle  the shared driver h itself (no control noise, no private part): the ceiling
Also recorded: the slope SE at the true beta for each method, whose squared ratio to "alone" is
the fraction of trend-masking variance left after the controls.

Usage: python common_mode.py NREP OUT.csv WORKERS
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

from fgta_scaling.trend_inference import trend_test
from validate_estimate_beta import make_mask, YR

NB = 199
DT = 1.0 / 24.0          # synthesis grid (days): same high-frequency cutoff as the other studies
EXTEND = 10.0            # synthesis domain / window, as in benchmarks.generators.spectral_synthesis
PAD = 3 * 365.25         # filter warm-up before the record (days)


def cells():
    C = []
    for s in (0.5, 0.8, 0.95):
        for d in (0.0, 2.0):
            C.append(dict(name=f"b1.6_sy{s}_d{d}", beta=1.6, sy=s, sc=0.8, delta=d, dc=0.0, filt=False))
    C.append(dict(name="b1.6_sy0.95_d1.0", beta=1.6, sy=0.95, sc=0.8, delta=1.0, dc=0.0, filt=False))
    for d in (0.0, 2.0):
        C.append(dict(name=f"b1.0_sy0.8_d{d}", beta=1.0, sy=0.8, sc=0.8, delta=d, dc=0.0, filt=False))
    for d in (0.0, 2.0):  # the controls share a trend of their own (e.g. road salt in chloride)
        C.append(dict(name=f"b1.6_sy0.8_d{d}_ctrltrend2", beta=1.6, sy=0.8, sc=0.8, delta=d, dc=2.0, filt=False))
    for d in (0.0, 2.0):  # the controls respond to the shared driver through a 1-yr low-pass filter
        C.append(dict(name=f"b1.6_sy0.8_d{d}_filt1yr", beta=1.6, sy=0.8, sc=0.8, delta=d, dc=0.0, filt=True))
    return C


def dense_processes(k, beta, span, rng):
    """k independent power-law processes on a common grid (spacing DT) over [-PAD, span]."""
    n_win = int(np.ceil((span + PAD) / DT)) + 1
    n = int(np.ceil(EXTEND * n_win)); n += n % 2
    f = np.fft.rfftfreq(n, d=DT)
    amp = np.zeros(f.size); amp[1:] = np.sqrt(0.5 * f[1:] ** (-beta))
    off = (n - n_win) // 2
    out = np.empty((k, n_win))
    for i in range(k):
        coef = amp * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
        coef[-1] = coef[-1].real
        out[i] = np.fft.irfft(coef, n=n)[off:off + n_win]
    return out


def lowpass(x, tau_days):
    """First-order (exponential) low-pass filter on the DT grid, run forward from the pad."""
    from scipy.signal import lfilter
    a = np.exp(-DT / tau_days)
    return lfilter([1 - a], [1, -a], x - x[0]) + x[0]


def simulate(spec, rng):
    t = make_mask("m12", rng)
    span = t.max() - t.min()
    P = dense_processes(6, spec["beta"], span, rng)          # h, u, v1..v4
    idx = np.rint((t - t.min() + PAD) / DT).astype(np.int64)
    win = slice(int(np.rint(PAD / DT)), None)

    def at(x):  # sample at the record times, standardised over the record window
        z = x[idx]
        return (z - z.mean()) / x[win].std()

    h, u = at(P[0]), at(P[1])
    H = at(lowpass(P[0], YR)) if spec["filt"] else h
    ramp = (t - t.mean()) / span
    y = (np.sqrt(spec["sy"]) * h + np.sqrt(1 - spec["sy"]) * u + spec["delta"] * ramp
         + 0.3 * rng.normal(size=t.size) + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi)))
    C = np.column_stack([
        np.sqrt(spec["sc"]) * H + np.sqrt(1 - spec["sc"]) * at(P[2 + k]) + spec["dc"] * ramp
        + 0.3 * rng.normal(size=t.size) + 0.5 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi))
        for k in range(4)])
    return t, y, C, h


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t, y, C, h = simulate(spec, rng)
    row = dict(cell=spec["name"], seed=seed)
    for m, cov in (("alone", None), ("c1", C[:, :1]), ("c4", C), ("oracle", h[:, None])):
        r = trend_test(t, y, covariates=cov, n_boot=NB, random_state=rng)
        k = int(np.argmin(np.abs(r.beta_grid - spec["beta"])))
        row.update({f"{m}_p_boot": r.p_boot, f"{m}_p_boot_null": r.p_boot_null, f"{m}_p_decision": r.p_decision,
                    f"{m}_noise_dom": r.diagnostics["noise_dominated"], f"{m}_p_plugin": r.p_plugin,
                    f"{m}_p_true": float(r.p_by_beta[k]), f"{m}_se_true": float(r.se_by_beta[k]),
                    f"{m}_slope": r.slope_per_yr, f"{m}_beta_hat": r.beta_mle})
    return row


METHODS = ("alone", "c1", "c4", "oracle")


def summarise(d, alpha=0.05):
    rows = []
    for c, g in d.groupby("cell", sort=False):
        r = dict(cell=c, n=len(g))
        for m in METHODS:
            r[f"{m}"] = float((g[f"{m}_p_boot"] < alpha).mean())
        for m in METHODS:
            r[f"{m}@true"] = float((g[f"{m}_p_true"] < alpha).mean())
        for m in METHODS[1:]:
            r[f"var_{m}"] = float(np.median((g[f"{m}_se_true"] / g["alone_se_true"]) ** 2))
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 31_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    print(f"{len(todo)} tasks", flush=True)
    t0, header = time.time(), not os.path.exists(outp)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, row in enumerate(p.imap_unordered(one, todo, chunksize=2)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if header:
                    w.writeheader()
            w.writerow(row); f.flush()
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    pd.set_option("display.width", 250)
    print(summarise(pd.read_csv(outp)).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("common mode finished", flush=True)
