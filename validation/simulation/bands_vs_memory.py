"""Do the flow bands (flow_timescales) show anything the package's flow model misses, and does flow_memory detect stores
that are not there? Protocol: BANDS_VS_MEMORY_PROTOCOL.md (written before this code). Simulation parts A1 and B1, and
the functions shared with the real-record parts (../usgs/bands_vs_memory_real.py).

Usage:  python bands_vs_memory.py run [workers]   -> bands_vs_memory_rows.csv
        python bands_vs_memory.py report          -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 2 records per cell (suffix _smoke).
"""
from __future__ import annotations

import json
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats

import fgta_wq as fw
from fgta_wq.covariance import cov_matrix
from fgta_wq.design import harmonics, trend_column

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flow_bands import BANDS_DEFAULT, band_flows  # noqa: E402
from flow_timescales import NOISES, YEARS, noise  # noqa: E402  (noise shapes and sizes, record length)
from load_bands_sim import flow  # noqa: E402
from sen_slope import SD_E  # noqa: E402

ALPHA = 0.05                  # level of flow_memory's detection and of the departure test (protocol)
FAMILY_ALPHA = 0.05           # split over the cells of A1 and over the N cells of B1 (protocol)
MIN_POWER = 0.5               # D cells: share of records in which the departure must be found (protocol)
CI_LEVEL = 0.95
B = 199
LEAD = 10 * 365 + 2           # days of flow before the first sample's window (protocol: 10 years)
START = 11 * 365              # first sample window day (days since 1970), as in sen_slope.make
STORE = 0.10                  # log10 per SD of a store or of same-day log Q (protocol)
BAND_NAMES = [f"{lo}-{hi} d" for _, lo, hi in BANDS_DEFAULT]
SMOKE = os.environ.get("SMOKE") == "1"
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""

# cell -> (noise, same-day coefficient, {store tau: coefficient}, band coefficients, records)
A_CELLS = {f"A1-{s}-{nz}": (nz, STORE, stores, None, 400) for s, stores in (("first", {}), ("second", {30.0: STORE}))
           for nz in NOISES}
B_CELLS = {"N1": ("b1.0", STORE, {}, None, 400), "N2": ("b1.0", STORE, {60.0: STORE}, None, 400),
           "N3": ("b1.0", -STORE, {365.0: STORE}, None, 400),
           "N4": ("b1.0", STORE, {7.0: STORE, 365.0: STORE}, None, 400),
           "D1": ("b1.0", 0.0, {}, (0.0, 0.0, 0.05, 0.0), 300),
           "D2": ("b1.0", 0.0, {}, (-0.05, 0.0, 0.05, -0.05), 300)}
CELLS = {**A_CELLS, **B_CELLS}


def _seed(*parts):
    return zlib.crc32(("bands vs memory " + " ".join(str(p) for p in parts)).encode())


def make(cell, rng):
    """(t, y, q_day, q) of one simulated record: 20 years monthly, flow from 10 years before."""
    nz, same, stores, bands, _ = CELLS[cell]
    nd = int(round(YEARS * 365.25))
    mid = np.arange(YEARS * 12) * 30.4375 + 14
    pos = np.unique(np.clip(np.rint(mid + rng.integers(-5, 6, mid.size)).astype(int), 0, nd - 1))
    q = flow(LEAD + nd, rng)
    q_day = np.arange(q.size) + START - LEAD
    t = (pos + START).astype(float)
    kind, par = NOISES[nz]
    e = noise(kind, par, nd, rng)[pos]
    ang = 2 * np.pi * t / 365.25
    y = 0.10 * np.cos(ang) + 0.08 * np.sin(ang) + e + SD_E * rng.standard_normal(t.size)
    ft = fw.flow_features(q_day, q, t.astype(int), taus=tuple(stores) or (90.0,))
    y = y + same * ft["flow"][:, 0]
    for j, c in enumerate(stores.values()):
        y = y + c * ft["sponge"][:, j]
    if bands is not None:
        y = y + band_flows(t, q_day, q) @ np.asarray(bands)
    return t, y, q_day, q


def base_design(t, q_day, q):
    """Intercept, trend, two harmonics and the rich flow terms."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(q_day, q, t.astype(int), rich=True)["flow"]
    return np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2), F])


def existing_model(t, y, q_day, q, seed):
    """Design of the existing model: base design, best single store (always), second store if flow_memory detects it."""
    X = base_design(t, q_day, q)
    fm = fw.flow_memory(t, y, q_day, q, X0=X, B=B, rng=seed, alpha=ALPHA)
    taus = [fm.tau] + ([fm.slow.tau] if fm.slow is not None and fm.slow.detected else [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = fw.flow_features(q_day, q, t.astype(int), taus=tuple(taus))["sponge"]
    return np.column_stack([X, S]), taus


def departure(t, y, q_day, q, tag, B_test=B):
    """The departure test: (p-values, coefficients, taus, design, t statistics) of each band on top of the existing model."""
    X, taus = existing_model(t, y, q_day, q, _seed("store", tag))
    F = band_flows(t, q_day, q)
    r = [fw.signal_test(t, y, X, F[:, j], B=B_test, rng=_seed("band", j, tag)) for j in range(F.shape[1])]
    return np.array([x.p_boot for x in r]), np.array([x.estimate for x in r]), taus, X, np.array(
        [x.estimate / x.se for x in r])


def departs(p):
    p = np.asarray(p, float)
    return p.min(-1) <= ALPHA / p.shape[-1]


def synthetic(t, y, X, rng):
    """One record from the fitted model with design X: GLS mean plus noise from the fitted 1/f + nugget model."""
    eng = fw.FractalEngine(t, y, X)
    f = eng.fit(False)
    lags = np.abs(t[:, None] - t[None, :]).astype(int)
    C = f.sigma2 * (cov_matrix(eng.betas[f.bi], lags) / eng.sc[f.bi] + f.eta * np.eye(t.size))
    L = np.linalg.cholesky(C)
    Xw, yw = np.linalg.solve(L, X), np.linalg.solve(L, y)
    b = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    return X @ b + L @ rng.standard_normal(t.size), C, eng, f


def strongest(p, z):
    """Index of the strongest band: smallest p-value, ties broken by the largest |t|."""
    return int(np.lexsort((-np.abs(z), p))[0])


def trial(args):
    cell, i = args
    f = CACHE_DIR / cell / f"{i}.json" if CACHE_DIR else None
    if f and f.exists():
        return json.loads(f.read_text())
    t, y, q_day, q = make(cell, np.random.default_rng(_seed(cell, i)))
    row = dict(cell=cell, i=i, n=int(t.size))
    if cell in A_CELLS:
        fm = fw.flow_memory(t, y, q_day, q, B=B, rng=_seed("memory", cell, i), alpha=ALPHA)
        row.update(p_first=fm.p_value, tau_first=fm.tau, p_second=fm.slow.p_value, tau_second=fm.slow.tau)
    else:
        p, est, taus, _, _ = departure(t, y, q_day, q, f"{cell} {i}")
        row.update({f"p_{j}": float(v) for j, v in enumerate(p)}, **{f"b_{j}": float(v) for j, v in enumerate(est)},
                   taus=" ".join(f"{v:.1f}" for v in taus))
    if f:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(row))
    return row


def run(workers):
    n = {c: 2 if SMOKE else v[-1] for c, v in CELLS.items()}
    jobs = [(c, i) for i in range(max(n.values())) for c in CELLS if i < n[c]]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=2))
    pd.DataFrame(rows).to_csv(HERE / f"bands_vs_memory_rows{SFX}.csv", index=False)


def too_high(x, n, k):
    """One-sided exact binomial test: is the rate above ALPHA, at FAMILY_ALPHA / k?"""
    return stats.binomtest(int(x), int(n), ALPHA, alternative="greater").pvalue < FAMILY_ALPHA / k


def tau_split(tau):
    tau = np.asarray(tau, float)
    return (f"tau <= 90 d {np.sum(tau <= 90)}, 90 d-1 yr {np.sum((tau > 90) & (tau <= 365.25))}, "
            f"> 1 yr {np.sum(tau > 365.25)}")


def report(df):
    L_ = ["Bands against the existing flow model, and flow_memory's false detections (BANDS_VS_MEMORY_PROTOCOL.md): "
          "simulation", f"B = {B}; level {ALPHA}; a cell fails if its rate is above {ALPHA:.0%} (one-sided exact "
          f"binomial at {FAMILY_ALPHA} / number of cells)", "", "A1: false detections by flow_memory"]
    for c in A_CELLS:
        d = df[df.cell == c]
        w = c.split("-")[1]
        hit = d[d[f"p_{w}"] <= ALPHA]
        L_.append(f"  {c:20s} n {len(d):3d}  {w} store detected {100 * len(hit) / len(d):5.1f}%  "
                  f"{'FAILS' if too_high(len(hit), len(d), len(A_CELLS)) else 'ok':5s}  ({tau_split(hit[f'tau_{w}'])})")
    L_ += ["", f"B1: departure test (smallest of {len(BAND_NAMES)} band p-values <= {ALPHA} / {len(BAND_NAMES)})"]
    P = [f"p_{j}" for j in range(len(BAND_NAMES))]
    nN = sum(c.startswith("N") for c in B_CELLS)
    for c in B_CELLS:
        d = df[df.cell == c]
        dep = departs(d[P].to_numpy())
        if c.startswith("N"):
            v = "FAILS" if too_high(dep.sum(), len(d), nN) else "ok"
        else:
            v = "ok" if dep.mean() >= MIN_POWER else f"FAILS (below {MIN_POWER:.0%})"
        L_.append(f"  {c} n {len(d):3d}  departs {100 * dep.mean():5.1f}%  {v};  by band (p <= {ALPHA}): "
                  + ", ".join(f"{b} {100 * np.mean(d[p] <= ALPHA):.1f}%" for b, p in zip(BAND_NAMES, P)))
    return "\n".join(L_)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:
        print(report(pd.read_csv(HERE / f"bands_vs_memory_rows{SFX}.csv", keep_default_na=False,
                                 na_values=["", "nan", "NaN"])))
