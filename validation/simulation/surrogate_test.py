"""A surrogate-data trend test for evenly spaced records. Protocol: SURROGATE_PROTOCOL.md (written before this code;
amendment 1 adds variant B). The generator of steep_long_periods.py with every month sampled; on each record the
surrogate test (variant A: Fourier surrogates of the residuals without the trend removed; variant B: of the detrended
residuals) and fgta_wq's default test.

Usage:  python surrogate_test.py run [workers]   -> surrogate_test_rows.csv
        python surrogate_test.py report          -> stdout
        python surrogate_test.py circular        -> explanatory check, added after the result: both variants on
                                                    white noise and on truly circular power-law noise
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 3 records per cell (suffix _smoke).
"""
from __future__ import annotations

import json
import os
import sys
import time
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
from fgta_wq.covariance import M_DEFAULT
from fgta_wq.design import harmonics, trend_column

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from steep_long_periods import BURN, spectrum  # noqa: E402  (the section 12 generator's spectra)

ALPHA = 0.05                  # test level scored (protocol)
FAMILY_ALPHA = 0.05           # family level of the binomial checks, split over the null cells (protocol)
POWER = 0.8                   # oracle-GLS power that sets theta80 (protocol)
CI_LEVEL = 0.95
POWER_FLOOR_SHARE = 0.5       # decision 1: size-adjusted power at least this share of fgta_wq's in pow-pl-b1.0
B = 199
PERSISTENT_SHARE = 0.75       # the generator's variance split (steep_long_periods.gen)
SEASON_AMP = 0.6
N_NULL, N_ALT, N_PILOT, N_BOOT = 400, 300, 50, 2000
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_NULL = N_ALT = 3
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""

NULL_CELLS = {
    "pl-b0.5": ("pl", 0.5, 25), "pl-b1.0": ("pl", 1.0, 25), "pl-b1.5": ("pl", 1.5, 25),
    "pl-b1.5-short": ("pl", 1.5, 10),
    "bent-2.5-1.4": ("bent", (2.5, 1.4), 25), "bent-2.5-1.8": ("bent", (2.5, 1.8), 25),
    "bent-5-1.8": ("bent", (5.0, 1.8), 25), "bent-10-1.8": ("bent", (10.0, 1.8), 25),
}
POWER_CELLS = {"pow-pl-b1.0": "pl-b1.0", "pow-bent-2.5-1.8": "bent-2.5-1.8"}      # power cell -> its null cell
CELLS = {**NULL_CELLS, **{k: NULL_CELLS[v] for k, v in POWER_CELLS.items()}}


def _seed(*parts):
    return zlib.crc32(("surrogate " + " ".join(str(p) for p in parts)).encode())


def grid(yrs):
    """Every month, at the generator's mid-month day, no jitter, no missing months."""
    n = yrs * 12
    return np.rint(15 + np.arange(n) * 365.25 / 12).astype(int) + int(BURN * 365.25)


def gen(kind, par, yrs, rng):
    """steep_long_periods.gen with the regular grid: unit-variance noise, 75% persistent, 25% white, annual cycle."""
    nd = int((yrs + BURN) * 365.25)
    t = grid(yrs)
    S = spectrum(kind, par)
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    x = x[s0:s0 + nd][t]
    x = x / x.std()
    y = (np.sqrt(PERSISTENT_SHARE) * x + np.sqrt(1 - PERSISTENT_SHARE) * rng.standard_normal(t.size)
         + SEASON_AMP * np.sin(2 * np.pi * t / 365.25))
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    return t.astype(float), y, X0


def true_cov(kind, par, t):
    """The generator's noise covariance on t: the circular autocovariance of the spectrum, scaled so that the
    persistent part has unit expected variance about its sample mean, plus the white share."""
    acf = np.fft.irfft(spectrum(kind, par), n=M_DEFAULT)
    lag = np.abs(t[:, None] - t[None, :]).astype(int)
    C = acf[lag]
    cw = C[0, 0] - C.mean()                          # expected variance about the sample mean
    return PERSISTENT_SHARE * C / cw + (1 - PERSISTENT_SHARE) * np.eye(t.size)


_TH = {}


def theta80(label):
    """Trend (per year) at which GLS with the cell's true covariance has POWER at ALPHA (N_PILOT designs)."""
    if label in _TH:
        return _TH[label]
    kind, par, yrs = CELLS[label]
    se = []
    for i in range(N_PILOT):
        t, _, X0 = gen(kind, par, yrs, np.random.default_rng(_seed("pilot", label, i)))
        X = np.column_stack([X0, trend_column(t)])
        Si = np.linalg.inv(true_cov(kind, par, t))
        se.append(np.sqrt(np.linalg.inv(X.T @ Si @ X)[-1, -1]))
    se = np.array(se)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    power = lambda th: float(np.mean(stats.norm.sf(zc - th / se) + stats.norm.cdf(-zc - th / se)))
    _TH[label] = float(optimize.brentq(lambda th: power(th) - POWER, 1e-9, 100 * se.max()))
    return _TH[label]


def ft_surrogates(r, n_sur, rng):
    """Fourier-transform surrogates (Theiler et al. 1992): amplitudes kept, phases uniform, the zero-frequency term
    and (even length) the Nyquist term kept as they are."""
    n = r.size
    R = np.fft.rfft(r)
    ph = rng.uniform(0, 2 * np.pi, (n_sur, R.size))
    ph[:, 0] = 0.0
    if n % 2 == 0:
        ph[:, -1] = 0.0
    Z = np.abs(R)[None, :] * np.exp(1j * ph)
    Z[:, 0] = R[0]
    if n % 2 == 0:
        Z[:, -1] = R[-1]
    return np.fft.irfft(Z, n=n, axis=1)


def surrogate_p(y, X0, x1, variant, rng, n_sur=B):
    """Two-sided surrogate p-value of the OLS coefficient of x1 (protocol steps 1-5; variant 'A' or 'B')."""
    X = np.column_stack([X0, x1])
    c = np.linalg.pinv(X)[-1]                        # row giving the OLS coefficient of x1
    b = float(c @ y)
    Xr = X0 if variant == "A" else X
    r = y - Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    bs = ft_surrogates(r, n_sur, rng) @ c
    return float((1 + np.sum(np.abs(bs) >= abs(b))) / (n_sur + 1)), b


def trial(args):
    label, i = args
    fc = CACHE_DIR / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    kind, par, yrs = CELLS[label]
    th = theta80(label) if label in POWER_CELLS else 0.0
    rng = np.random.default_rng(_seed(label, i))
    t, y, X0 = gen(kind, par, yrs, rng)
    x1 = trend_column(t)
    y = y + th * x1
    pA, b = surrogate_p(y, X0, x1, "A", np.random.default_rng(_seed("A", label, i)))
    pB, _ = surrogate_p(y, X0, x1, "B", np.random.default_rng(_seed("B", label, i)))
    t0 = time.process_time()
    d = fw.signal_test(t, y, X0, x1, B=B, rng=_seed("fgta", label, i))
    row = dict(cell=label, i=i, theta=th, n=int(t.size), ols=b, p_A=pA, p_B=pB, p_fgta=float(d.p_boot),
               beta_hat=float(d.fit_h1.beta), sec_fgta=time.process_time() - t0)
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run(workers):
    jobs = [(lab, i) for i in range(max(N_NULL, N_ALT)) for lab in CELLS
            if i < (N_ALT if lab in POWER_CELLS else N_NULL)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=2))
    pd.DataFrame(rows).to_csv(HERE / f"surrogate_test_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def _alpha_star(p0):
    p0 = np.sort(np.asarray(p0))
    ok = [c for c in np.unique(p0) if np.mean(p0 <= c) <= ALPHA]
    return max(ok) if ok else 0.0


def _adj(p0, p1):
    return float(np.mean(np.asarray(p1) <= _alpha_star(p0)))


METHODS = {"A": "surrogate A", "B": "surrogate B", "fgta": "fgta_wq"}


def report(df):
    L_ = []
    P = L_.append
    k = len(NULL_CELLS)
    a_cell = FAMILY_ALPHA / k
    P("Surrogate trend test (SURROGATE_PROTOCOL.md): steep_long_periods generator, every month sampled, fresh seeds")
    P(f"B = {B}; alpha = {ALPHA}; level rule: exact binomial, two-sided, at {FAMILY_ALPHA} / {k} = {a_cell:.4f}")
    P("A: surrogates of the residuals without the trend removed; B: of the detrended residuals (amendment 1)")
    P(f"\n{'cell':14s} {'n':>4s}" + "".join(f" {METHODS[m]:>12s} {'ok':>3s}" for m in METHODS) + f" {'beta_hat':>9s}")
    fails = {m: [] for m in METHODS}
    for lab in NULL_CELLS:
        d = df[df.cell == lab]
        line = f"{lab:14s} {len(d):4d}"
        for m in METHODS:
            x, n = int((d[f"p_{m}"] <= ALPHA).sum()), len(d)
            ok = stats.binomtest(x, n, ALPHA).pvalue >= a_cell
            if not ok:
                fails[m].append(lab)
            line += f" {100 * x / n:11.1f}% {'yes' if ok else 'NO':>3s}"
        P(line + f" {d.beta_hat.median():9.2f}")
    q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
    adj = {}
    for pc, nc in POWER_CELLS.items():
        d1, d0 = df[df.cell == pc], df[df.cell == nc]
        if not len(d1):
            continue
        P(f"\n{pc}: theta80 = {d1.theta.iloc[0]:.4f}/yr (oracle GLS {POWER:.0%}), {len(d1)} records; size adjustment "
          f"from {nc}")
        for m in METHODS:
            adj[(pc, m)] = _adj(d0[f"p_{m}"], d1[f"p_{m}"])
            P(f"  {METHODS[m]:12s} raw power {np.mean(d1[f'p_{m}'] <= ALPHA):.3f}, size-adjusted {adj[(pc, m)]:.3f}")
        rng = np.random.default_rng(_seed("report", pc))
        for m in ("A", "B"):
            bs = []
            for _ in range(N_BOOT):
                i0, i1 = rng.integers(0, len(d0), len(d0)), rng.integers(0, len(d1), len(d1))
                bs.append(_adj(d0[f"p_{m}"].to_numpy()[i0], d1[f"p_{m}"].to_numpy()[i1])
                          - _adj(d0.p_fgta.to_numpy()[i0], d1.p_fgta.to_numpy()[i1]))
            lo, hi = np.quantile(bs, q)
            P(f"  {METHODS[m]} - fgta_wq: {100 * (adj[(pc, m)] - adj[(pc, 'fgta')]):+.1f} points "
              f"({100 * lo:+.1f} to {100 * hi:+.1f})")
    P("")
    passed = []
    for m in METHODS:
        msg = "no null cell fails" if not fails[m] else "fails in " + ", ".join(fails[m])
        if m in ("A", "B") and ("pow-pl-b1.0", m) in adj:
            share = adj[("pow-pl-b1.0", m)] / max(adj[("pow-pl-b1.0", "fgta")], 1e-12)
            floor = share >= POWER_FLOOR_SHARE
            msg += (f"; power share in pow-pl-b1.0 {share:.2f} (floor {POWER_FLOOR_SHARE}): "
                    f"{'met' if floor else 'NOT met'}")
            if not fails[m] and floor:
                passed.append(m)
        P(f"{METHODS[m]}: {msg}")
    if passed:
        best = max(passed, key=lambda m: adj[("pow-pl-b1.0", m)])
        P(f"Simulation passes for {', '.join(METHODS[m] for m in passed)}; goes forward to R1: {METHODS[best]}")
    else:
        P("Simulation FAILS for both surrogate variants: not added (decision 4)")
    return L_


N_CIRC = 1000


def circular_check():
    """Explanatory, added after the result (not part of any decision): on noise that really is circular, variant A
    should be exact; a failure there would be a coding error, not the wrap-round effect."""
    n = 300
    t = 15 + np.arange(n) * 365.25 / 12
    X0 = np.column_stack([np.ones(n), harmonics(t, 2)])
    x1 = trend_column(t)

    def circ(beta, rng):
        f = np.fft.rfftfreq(n)
        S = np.zeros_like(f)
        S[1:] = f[1:] ** -beta
        z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S / 2)
        z[0] = 0
        z[-1] = z[-1].real * np.sqrt(2)
        return np.fft.irfft(z, n=n)
    out = []
    for name, mk in [("white", lambda r: r.standard_normal(n)), ("circular beta 1.0", lambda r: circ(1.0, r)),
                     ("circular beta 1.5", lambda r: circ(1.5, r))]:
        rej = {"A": [], "B": []}
        for i in range(N_CIRC):
            r = np.random.default_rng([7, i])
            y = mk(r)
            for v in "AB":
                rej[v].append(surrogate_p(y, X0, x1, v, r)[0] <= ALPHA)
        se = 100 * np.sqrt(ALPHA * (1 - ALPHA) / N_CIRC)
        out.append(f"{name:18s} A {100 * np.mean(rej['A']):.1f}%  B {100 * np.mean(rej['B']):.1f}%  "
                   f"({N_CIRC} records; MC SE {se:.1f} points)")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "report":
        print("\n".join(report(pd.read_csv(HERE / f"surrogate_test_rows{SFX}.csv", keep_default_na=False,
                                           na_values=["", "nan", "NaN"]))))
    elif cmd == "circular":
        print("\n".join(circular_check()))
