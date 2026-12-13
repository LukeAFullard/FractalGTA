"""Exact detectability of signal shapes in fractal wandering (matched filter / GLS at known covariance).

For a signal of known shape s(t) and size A added to Gaussian noise with covariance V, after
removing nuisance terms X (intercept + 2 annual harmonics), the most powerful test of A = 0 has
noncentrality d = A sqrt(s' P s), P = V^-1 - V^-1 X (X' V^-1 X)^-1 X' V^-1, and two-sided 5%
power Phi(d - 1.96) + Phi(-d - 1.96). This is a ceiling: it assumes beta and the noise level are
known. A test that looks for a linear trend when the real signal has another shape has
noncentrality d_lin = A (r' P s) / sqrt(r' P r), r the ramp.

V is the covariance the simulation studies sample from: power-law spectrum f^-beta between
1 / (10 x window) and the 1/24-day grid Nyquist, standardised to unit expected sample variance
over the observed times, plus white noise SD 0.3. Times: 12-yr jittered monthly mask with gaps
(make_mask("m12")), averaged over NMASK draws; and 24-yr records built the same way.

Shapes (each with a total size of 1 in units of the wandering SD; t in years from record start, T = span):
  linear     straight trend over the whole record (the usual test)
  step       sudden shift at mid-record
  ramp4_8    no change until year 4, linear rise to full size at year 8, then flat
  pulse3     shift lasting 3 years in mid-record, then back
  ttd_step   input step at year 4 delivered through a gamma travel-time distribution (shape 0.5,
             mean 3 yr): the catchment's lagged response to a known management change
Output: d per unit size, power at sizes 1 and 2, size for 80% power, and power of the
linear-trend test applied to each shape.

Second table (scan): a step whose date is NOT known in advance. The statistic is the largest
|z| over candidate step dates at every observation between 15% and 85% of the record (same known
covariance); its 5% critical value comes from NSCAN draws of the exact null correlation of the z's.
Power is for a true step at mid-record, at year 3.5 (30% of a 12-yr record), and at year 9.

Usage: python shape_detect.py OUT.txt [NMASK]
"""
import os as _os, sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import sys
import numpy as np
from scipy.special import gammainc
from scipy.stats import norm

from benchmarks.generators import mask_jittered_monthly_gaps
from validate_estimate_beta import YR

DT = 1.0 / 24.0
EXTEND = 10.0
NUG = 0.3
Z = norm.ppf(0.975)


def acov_grid(beta, span_days):
    """Autocovariance at lags k*DT of the spectral-synthesis process (unnormalised)."""
    n_win = int(np.ceil(span_days / DT)) + 1
    n = int(np.ceil(EXTEND * n_win)); n += n % 2
    f = np.fft.rfftfreq(n, d=DT)
    S = np.zeros(f.size); S[1:] = f[1:] ** (-beta)
    S[-1] *= 0.5  # Nyquist term enters once
    # E[x_j x_{j+k}] = sum_m S_m cos(2 pi f_m k DT) (coefficient variance S_m / 2 x 2 parts)
    return np.fft.irfft(S, n=n) * n / 2.0, n


def covariance(t, beta):
    tr = t - t.min()
    c, n = acov_grid(beta, tr.max())
    idx = np.rint(tr / DT).astype(np.int64)
    K = c[np.abs(idx[:, None] - idx[None, :])]
    m = t.size
    ev = np.trace(K) / m - K.sum() / m ** 2          # expected sample variance over the record
    return K / ev + NUG ** 2 * np.eye(m)


def nuisance(t):
    w = 2 * np.pi * t / YR
    return np.column_stack([np.ones_like(t), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])


def shapes(t):
    ty = (t - t.min()) / YR
    T = ty.max()
    return {
        "linear": (ty - ty.mean()) / T,
        "step": (ty > T / 2).astype(float),
        "ramp4_8": np.clip((ty - 4.0) / 4.0, 0.0, 1.0),
        "pulse3": ((ty > T / 2 - 1.5) & (ty <= T / 2 + 1.5)).astype(float),
        "ttd_step": np.where(ty > 4.0, gammainc(0.5, np.maximum(ty - 4.0, 0.0) / 6.0), 0.0),
    }


def power(d):
    return norm.cdf(d - Z) + norm.cdf(-d - Z)


def size80(d1):
    from scipy.optimize import brentq
    return brentq(lambda a: power(a * d1) - 0.8, 1e-6, 1e6)


def mask(years, rng):
    if years == 12:
        return mask_jittered_monthly_gaps(rng=rng)
    return mask_jittered_monthly_gaps(n_months=12 * years, n_gaps=2 * years // 12, rng=rng)


def run(years, beta, nmask, seed=0):
    rng = np.random.default_rng(seed)
    acc = {}
    for _ in range(nmask):
        t = mask(years, rng)
        V = covariance(t, beta)
        X = nuisance(t)
        Vi = np.linalg.inv(V)
        ViX = Vi @ X
        P = Vi - ViX @ np.linalg.solve(X.T @ ViX, ViX.T)
        sh = shapes(t)
        r = sh["linear"]
        rPr = r @ P @ r
        for k, s in sh.items():
            d1 = np.sqrt(s @ P @ s)
            dl = abs(r @ P @ s) / np.sqrt(rPr)
            a = acc.setdefault(k, [[], []])
            a[0].append(d1); a[1].append(dl)
    return {k: (float(np.mean(v[0])), float(np.mean(v[1]))) for k, v in acc.items()}


NSCAN = 20000


def scan(years, beta, nmask, seed=1):
    """Power of the unknown-date step scan (oracle covariance) for steps at several true dates."""
    rng = np.random.default_rng(seed)
    out = {}
    for _ in range(nmask):
        t = mask(years, rng)
        ty = (t - t.min()) / YR
        T = ty.max()
        V = covariance(t, beta)
        X = nuisance(t)
        Vi = np.linalg.inv(V)
        ViX = Vi @ X
        P = Vi - ViX @ np.linalg.solve(X.T @ ViX, ViX.T)
        cands = ty[(ty > 0.15 * T) & (ty < 0.85 * T)]
        S = (ty[:, None] > cands[None, :]).astype(float)
        G = S.T @ P @ S
        sd = np.sqrt(np.diag(G))
        R = G / np.outer(sd, sd)
        L = np.linalg.cholesky(R + 1e-10 * np.eye(R.shape[0]))
        Z0 = rng.standard_normal((NSCAN, R.shape[0])) @ L.T
        crit = np.quantile(np.abs(Z0).max(axis=1), 0.95)
        for name, when in (("mid", T / 2), ("yr3.5", 3.5), ("yr9", 9.0)):
            s_true = (ty > when).astype(float)
            mu1 = (S.T @ P @ s_true) / sd
            for A in (1.0, 2.0):
                pw = float(np.mean(np.abs(Z0 + A * mu1[None, :]).max(axis=1) > crit))
                out.setdefault((name, A), []).append(pw)
            out.setdefault(("crit", 0), []).append(crit)
    return {k: float(np.mean(v)) for k, v in out.items()}


if __name__ == "__main__":
    outp = sys.argv[1]
    nmask = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    lines = []
    for years in (12, 24):
        lines.append(f"\n=== {years}-yr monthly record, wandering SD 1, white noise SD {NUG}, {nmask} masks ===")
        lines.append(f"{'beta':>4} {'shape':>9} {'d/unit':>7} {'pow@1':>6} {'pow@2':>6} {'size80':>7} "
                     f"{'vs_lin':>6}   {'linTest@1':>9} {'linTest@2':>9}")
        for beta in (0.5, 1.0, 1.6, 2.2):
            res = run(years, beta, nmask)
            d_lin = res["linear"][0]
            for k, (d1, dl) in res.items():
                lines.append(f"{beta:>4} {k:>9} {d1:7.3f} {power(d1):6.3f} {power(2 * d1):6.3f} "
                             f"{size80(d1):7.2f} {d1 / d_lin:6.2f}   {power(dl):9.3f} {power(2 * dl):9.3f}")
            print("\n".join(lines[-5:]), flush=True)
    lines.append(f"\n=== Step at an UNKNOWN date: scan over 15-85% of the record (oracle covariance), {min(nmask, 10)} masks ===")
    lines.append(f"{'yrs':>3} {'beta':>4} {'crit|z|':>7} {'mid@1':>6} {'mid@2':>6} {'y3.5@1':>6} {'y3.5@2':>6} {'y9@1':>6} {'y9@2':>6}")
    for years in (12,):
        for beta in (0.5, 1.0, 1.6, 2.2):
            r = scan(years, beta, min(nmask, 10))
            lines.append(f"{years:>3} {beta:>4} {r[('crit', 0)]:7.2f} {r[('mid', 1.0)]:6.3f} {r[('mid', 2.0)]:6.3f} "
                         f"{r[('yr3.5', 1.0)]:6.3f} {r[('yr3.5', 2.0)]:6.3f} {r[('yr9', 1.0)]:6.3f} {r[('yr9', 2.0)]:6.3f}")
            print(lines[-1], flush=True)
    txt = "\n".join(lines) + "\n"
    print(txt)
    with open(outp, "w") as f:
        f.write(__doc__.split("Usage")[0] + txt)
