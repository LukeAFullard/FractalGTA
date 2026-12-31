"""Flow coupling by timescale, tested with surrogates of the daily flow record made one band at a time.
Protocol: FLOW_TIMESCALES_PROTOCOL.md (written before this code). On each record: the surrogate test and fgta_wq's
own test (signal_test) of each band coefficient.

Usage:  python flow_timescales.py run [workers]   -> flow_timescales_rows.csv
        python flow_timescales.py report          -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 3 records per cell (suffix _smoke).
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
from scipy import optimize, stats

import fgta_wq as fw
from fgta_wq.covariance import M_DEFAULT, acf_row
from fgta_wq.design import harmonics, trend_column

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from load_bands_sim import flow, window_var  # noqa: E402  (the daily flow generator, the power-law scaling)
from sen_slope import BURN, SD_E, SD_F, START  # noqa: E402  (the schedule and noise sizes of sen_slope.make)
from steep_long_periods import spectrum  # noqa: E402  (the steepening shape of section 12)

ALPHA = 0.05                  # test level scored (protocol)
FAMILY_ALPHA = 0.05           # family level of the binomial checks, split over the (cell, band) checks (protocol)
POWER = 0.8                   # oracle-GLS power that sets theta80 (protocol)
CI_LEVEL = 0.95
B = 199
YEARS = 20
N_HARM_FLOW = 2               # flow anomaly: log Q minus its fit on two annual harmonics (protocol)
BANDS = {"B1": (2, 30), "B2": (30, 120), "B3": (120, 548), "B4": (548, 1826)}    # periods in days (protocol)
BAND_NAMES = list(BANDS)
PROFILES = {"fast": (-0.05, -0.025, 0.0, 0.0), "slow": (0.0, 0.0, 0.025, 0.05)}  # log10 per SD of band flow
NOISES = {"b0.5": ("pl", 0.5), "b1.0": ("pl", 1.0), "b1.5": ("pl", 1.5), "steep": ("bent", (2.5, 1.8))}
N_NULL, N_ALT, N_PILOT, N_BOOT = 400, 300, 50, 2000
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_NULL = N_ALT = 3
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""

NULL_CELLS = {f"{nz}-{pr}": (nz, pr) for nz in NOISES for pr in PROFILES}
POWER_CELLS = {f"pow-{k}": k for k in BAND_NAMES}            # beta 1.0, only that band coupled, at theta80
POWER_NOISE = "b1.0"


def null_bands(profile):
    return [k for k, b in zip(BAND_NAMES, PROFILES[profile]) if b == 0.0]


def size_ref(band):
    """The beta 1.0 null cell in which `band` is a null (its size adjustment)."""
    return next(f"{POWER_NOISE}-{pr}" for pr in PROFILES if band in null_bands(pr))


def _seed(*parts):
    return zlib.crc32(("flow timescales " + " ".join(str(p) for p in parts)).encode())


def schedule(rng):
    """sen_slope.make's sample days: monthly, day 15 +- 0-5, over YEARS after a BURN of flow."""
    nd = int(round(YEARS * 365.25))
    mid = np.arange(YEARS * 12) * 30.4375 + 14
    pos = np.unique(np.clip(np.rint(mid + rng.integers(-5, 6, mid.size)).astype(int), 0, nd - 1))
    return pos + BURN, nd                     # positions in the daily window (flow burn first)


def flow_bands(q, day0=START - BURN):
    """Flow anomaly (log Q minus two annual harmonics) and its FFT, with the band masks. day0: the window's first day
    (days since 1970), for the harmonics."""
    N = q.size
    d = np.arange(N, dtype=float) + day0
    H = np.column_stack([np.ones(N), harmonics(d, N_HARM_FLOW)])
    lq = np.log(q)
    a = lq - H @ np.linalg.lstsq(H, lq, rcond=None)[0]
    A = np.fft.rfft(a)
    f = np.fft.rfftfreq(N)
    per = np.full(f.size, np.inf)
    per[1:] = 1.0 / f[1:]
    masks = {k: (per >= lo) & (per < hi) if k != "B4" else (per >= lo) & (per <= hi) for k, (lo, hi) in BANDS.items()}
    return A, masks, N


def band_series(A, mask, N):
    return np.fft.irfft(np.where(mask, A, 0.0), n=N)


def noise(kind, par, nd, rng):
    """The persistent noise at SD_F: power law scaled as in sen_slope.make, the steep shape to SD_F over the window."""
    if kind == "pl":
        fr = fw.simulate_daily(par, nd, rng)
        return (fr - fr.mean()) / np.sqrt(window_var(par, nd)) * SD_F
    S = spectrum(kind, par)
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    x = x[s0:s0 + nd]
    return (x - x.mean()) / x.std() * SD_F


def make(noise_key, b, rng):
    """One record: sample days t (absolute), y, X0, the standardised band regressors F (n x 4), and what the
    surrogates need (anomaly FFT, masks, window length, sample positions, observed band means and scales)."""
    pos, nd = schedule(rng)
    q = flow(BURN + nd, rng)
    A, masks, N = flow_bands(q)
    raw = np.column_stack([band_series(A, masks[k], N)[pos] for k in BAND_NAMES])
    mu, sd = raw.mean(0), raw.std(0)
    F = (raw - mu) / sd
    kind, par = NOISES[noise_key]
    e = noise(kind, par, nd, rng)[pos - BURN]
    t = (pos + START - BURN).astype(float)
    ang = 2 * np.pi * t / 365.25
    y = 0.10 * np.cos(ang) + 0.08 * np.sin(ang) + F @ np.asarray(b) + e + SD_E * rng.standard_normal(t.size)
    X0 = np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2)])
    return dict(t=t, y=y, X0=X0, F=F, A=A, masks=masks, N=N, pos=pos, mu=mu, sd=sd, nd=nd)


def surrogate_p(rec, k, rng, n_sur=B):
    """Two-sided p-value of band k's coefficient against B band-phase surrogates of the flow (protocol steps 3-5)."""
    j = BAND_NAMES.index(k)
    y, F = rec["y"], rec["F"]
    Z = np.column_stack([rec["X0"], np.delete(F, j, axis=1)])
    P = Z @ np.linalg.pinv(Z)
    yt = y - P @ y
    ft = F[:, j] - P @ F[:, j]
    b = float(ft @ yt / (ft @ ft))
    A, m, N = rec["A"], rec["masks"][k], rec["N"]
    amp = np.abs(A[m])
    ph = rng.uniform(0, 2 * np.pi, (n_sur, amp.size))
    Zs = np.zeros((n_sur, A.size), complex)
    Zs[:, m] = amp * np.exp(1j * ph)
    S = np.fft.irfft(Zs, n=N, axis=1)[:, rec["pos"]]
    S = (S - rec["mu"][j]) / rec["sd"][j]
    St = S - S @ P.T
    bs = np.sum(St * yt, axis=1) / np.sum(St * St, axis=1)
    return float((1 + np.sum(np.abs(bs) >= abs(b))) / (n_sur + 1)), b


def fgta_p(rec, k, seed):
    j = BAND_NAMES.index(k)
    X0 = np.column_stack([rec["X0"], np.delete(rec["F"], j, axis=1)])
    return float(fw.signal_test(rec["t"], rec["y"], X0, rec["F"][:, j], B=B, rng=seed).p_boot)


_TH = {}


def theta80(band):
    """Band coefficient at which GLS with the true noise covariance and the band regressors known has POWER at
    ALPHA (N_PILOT designs, beta 1.0)."""
    if band in _TH:
        return _TH[band]
    j = BAND_NAMES.index(band)
    _, beta = NOISES[POWER_NOISE]
    acf = acf_row(beta, M_DEFAULT)
    se = []
    for i in range(N_PILOT):
        rec = make(POWER_NOISE, (0, 0, 0, 0), np.random.default_rng(_seed("pilot", band, i)))
        lag = np.abs(rec["pos"][:, None] - rec["pos"][None, :])
        C = SD_F ** 2 * acf[lag] / window_var(beta, rec["nd"]) + SD_E ** 2 * np.eye(lag.shape[0])
        X = np.column_stack([rec["X0"], rec["F"]])
        Ci = np.linalg.inv(C)
        se.append(np.sqrt(np.linalg.inv(X.T @ Ci @ X)[rec["X0"].shape[1] + j, rec["X0"].shape[1] + j]))
    se = np.array(se)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    power = lambda th: float(np.mean(stats.norm.sf(zc - th / se) + stats.norm.cdf(-zc - th / se)))
    _TH[band] = float(optimize.brentq(lambda th: power(th) - POWER, 1e-9, 100 * se.max()))
    return _TH[band]


def trial(args):
    label, i = args
    fc = CACHE_DIR / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    if label in POWER_CELLS:
        band = POWER_CELLS[label]
        th = theta80(band)
        b = tuple(th if k == band else 0.0 for k in BAND_NAMES)
        noise_key, tested = POWER_NOISE, [band]
    else:
        noise_key, profile = NULL_CELLS[label]
        b, th, tested = PROFILES[profile], 0.0, null_bands(profile)
    rec = make(noise_key, b, np.random.default_rng(_seed(label, i)))
    row = dict(cell=label, i=i, theta=th, n=int(rec["t"].size))
    for k in BAND_NAMES:
        p, est = surrogate_p(rec, k, np.random.default_rng(_seed("sur", label, i, k)))
        row[f"p_sur_{k}"], row[f"b_{k}"] = p, est
        row[f"p_fgta_{k}"] = fgta_p(rec, k, _seed("fgta", label, i, k)) if k in tested else np.nan
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run(workers):
    cells = {**{c: N_NULL for c in NULL_CELLS}, **{c: N_ALT for c in POWER_CELLS}}
    jobs = [(lab, i) for i in range(max(cells.values())) for lab, n in cells.items() if i < n]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=2))
    pd.DataFrame(rows).to_csv(HERE / f"flow_timescales_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def _alpha_star(p0):
    p0 = np.sort(np.asarray(p0))
    ok = [c for c in np.unique(p0) if np.mean(p0 <= c) <= ALPHA]
    return max(ok) if ok else 0.0


def _adj(p0, p1):
    return float(np.mean(np.asarray(p1) <= _alpha_star(p0)))


METHODS = {"sur": "surrogate", "fgta": "fgta_wq"}


def report(df):
    L_ = []
    P = L_.append
    checks = [(c, k) for c, (_, pr) in NULL_CELLS.items() for k in null_bands(pr)]
    a_cell = FAMILY_ALPHA / len(checks)
    P("Flow coupling by timescale (FLOW_TIMESCALES_PROTOCOL.md): surrogates of the daily flow, one band at a time")
    P(f"bands (periods, days): " + ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in BANDS.items()))
    P(f"B = {B}; alpha = {ALPHA}; level rule: exact binomial, two-sided, at {FAMILY_ALPHA} / {len(checks)} = "
      f"{a_cell:.4f}")
    P(f"\n{'cell':12s} {'band':4s} {'n':>4s}" + "".join(f" {METHODS[m]:>10s} {'ok':>3s}" for m in METHODS))
    fails = {m: [] for m in METHODS}
    for c, k in checks:
        d = df[df.cell == c]
        line = f"{c:12s} {k:4s} {len(d):4d}"
        for m in METHODS:
            x = int((d[f"p_{m}_{k}"] <= ALPHA).sum())
            ok = stats.binomtest(x, len(d), ALPHA).pvalue >= a_cell
            if not ok:
                fails[m].append(f"{c} {k}")
            line += f" {100 * x / len(d):9.1f}% {'yes' if ok else 'NO':>3s}"
        P(line)
    q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
    adj = {}
    P("")
    for pc, k in POWER_CELLS.items():
        d1, d0 = df[df.cell == pc], df[df.cell == size_ref(k)]
        if not len(d1):
            continue
        for m in METHODS:
            adj[(k, m)] = _adj(d0[f"p_{m}_{k}"], d1[f"p_{m}_{k}"])
        rng = np.random.default_rng(_seed("report", pc))
        bs = []
        for _ in range(N_BOOT):
            i0, i1 = rng.integers(0, len(d0), len(d0)), rng.integers(0, len(d1), len(d1))
            bs.append(_adj(d0[f"p_sur_{k}"].to_numpy()[i0], d1[f"p_sur_{k}"].to_numpy()[i1])
                      - _adj(d0[f"p_fgta_{k}"].to_numpy()[i0], d1[f"p_fgta_{k}"].to_numpy()[i1]))
        lo, hi = np.quantile(bs, q)
        P(f"{pc}: theta80 = {d1.theta.iloc[0]:.4f} per SD (oracle GLS {POWER:.0%}), {len(d1)} records; raw power "
          f"surrogate {np.mean(d1[f'p_sur_{k}'] <= ALPHA):.3f}, fgta_wq {np.mean(d1[f'p_fgta_{k}'] <= ALPHA):.3f}; "
          f"size-adjusted surrogate {adj[(k, 'sur')]:.3f}, fgta_wq {adj[(k, 'fgta')]:.3f}; surrogate - fgta_wq "
          f"{100 * (adj[(k, 'sur')] - adj[(k, 'fgta')]):+.1f} points ({100 * lo:+.1f} to {100 * hi:+.1f})")
    P("")
    for m in METHODS:
        mean_adj = np.mean([adj[(k, m)] for k in BAND_NAMES if (k, m) in adj]) if adj else float("nan")
        P(f"{METHODS[m]}: {'no check fails: simulation passes' if not fails[m] else 'fails in ' + '; '.join(fails[m])}"
          f"; mean size-adjusted power over the power cells {mean_adj:.3f}")
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "report":
        print("\n".join(report(pd.read_csv(HERE / f"flow_timescales_rows{SFX}.csv", keep_default_na=False,
                                           na_values=["", "nan", "NaN"]))))
