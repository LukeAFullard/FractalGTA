import os
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
"""Shared simulation + alias-exact REML machinery (independent re-implementation of Sec. 2.1)."""
import numpy as np
from scipy.optimize import minimize_scalar, minimize

M = 65536                      # dense daily grid (as in the document)
FREQS = np.fft.rfftfreq(M, d=1.0)  # 0 .. 0.5 d^-1
BETA_GRID = np.round(np.arange(0.0, 1.81, 0.05), 2)

def spectrum(beta):
    S = np.zeros_like(FREQS)
    S[1:] = FREQS[1:] ** (-beta)
    return S

_VG = {}
def variogram(beta):
    """gamma(tau) = R(0) - R(tau) for daily-bandlimited 1/f^beta on the M-day circular grid."""
    b = float(np.round(beta, 3))
    if b not in _VG:
        R = np.fft.irfft(spectrum(b), n=M)
        _VG[b] = R[0] - R
    return _VG[b]

def simulate_daily(beta, n_days, rng):
    """Spectral synthesis of a daily 1/f^beta series (window of an M-day circular realization)."""
    S = spectrum(beta)
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2)
    z[0] = 0
    x = np.fft.irfft(z, n=M) * np.sqrt(M)
    start = rng.integers(0, M - n_days)
    x = x[start:start + n_days]
    return (x - x.mean()) / x.std()

def monthly_mask(n_years, rng, jitter=10, gap=0.15):
    n = int(n_years * 12)
    nominal = 15 + np.arange(n) * 365.25 / 12
    t = np.round(nominal + rng.uniform(-jitter, jitter, n)).astype(int)
    keep = rng.random(n) > gap
    t = np.unique(np.clip(t[keep], 0, int(n_years * 365.25) - 1))
    return t

def design(t, harmonics=2, extra=None):
    s = (t - t.mean()) / 365.25
    cols = [np.ones_like(s), s]
    for k in range(1, harmonics + 1):
        cols += [np.cos(2 * np.pi * k * s), np.sin(2 * np.pi * k * s)]
    X = np.column_stack(cols)
    if extra is not None:
        X = np.column_stack([X, extra])
    return X

def contrast_basis(X):
    q, _ = np.linalg.qr(X, mode="complete")
    return q[:, X.shape[1]:]   # U: n x (n-p), U^T X = 0, U^T U = I

class REML:
    """Alias-exact intrinsic REML over (beta, signal var, nugget var)."""
    def __init__(self, t, y, X, betas=BETA_GRID):
        self.t, self.y = t, y
        self.U = contrast_basis(X)
        self.z = self.U.T @ y
        self.m = self.U.shape[1]
        lag = np.abs(t[:, None] - t[None, :])
        self.cache = {}
        for b in betas:
            K = -variogram(b)[lag]            # generalized covariance (contrast-invariant)
            A = self.U.T @ K @ self.U
            A = 0.5 * (A + A.T)
            lam, V = np.linalg.eigh(A)
            lam = np.maximum(lam, 1e-12 * lam.max())
            sc = lam.mean()                   # trace-normalize to m
            self.cache[b] = (lam / sc, (V.T @ self.z) ** 2, sc)
        self.betas = np.array(list(betas))

    def prof(self, b, eta):
        lam, z2, _ = self.cache[b]
        d = lam + eta
        return -0.5 * np.sum(np.log(d)) - 0.5 * self.m * np.log(np.sum(z2 / d) / self.m)

    def fit_free(self):
        best = (-np.inf, None, None)
        for b in self.betas:
            r = minimize_scalar(lambda le: -self.prof(b, np.exp(le)), bounds=(-9, 5), method="bounded")
            ll = -r.fun
            if ll > best[0]:
                best = (ll, b, np.exp(r.x))
        return best

    def fit_anchored(self, nug_var, log_sd=0.2):
        """Unprofiled likelihood in (log sig2, log nug2) with log-normal prior on nugget variance."""
        best = (-np.inf, None)
        for b in self.betas:
            lam, z2, sc = self.cache[b]
            lam_raw = lam * sc
            def nll(p):
                s2, n2 = np.exp(p)
                d = s2 * lam_raw + n2
                return 0.5 * np.sum(np.log(d)) + 0.5 * np.sum(z2 / d) + 0.5 * ((p[1] - np.log(nug_var)) / log_sd) ** 2
            v0 = np.var(self.z)
            r = minimize(nll, [np.log(v0 / sc), np.log(nug_var)], method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-6, maxiter=400))
            if -r.fun > best[0]:
                best = (-r.fun, b)
        return best
