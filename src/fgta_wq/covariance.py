"""Alias-exact daily-bandlimited 1/f^beta covariance on exact irregular lags.

The covariance of a daily-resolution process with spectrum S(f) = f^-beta on
f in [1/M, 0.5] day^-1 is tabulated once by inverse FFT on an M-day grid and
looked up at the exact integer-day separation of every sample pair. Point
sampling of a continuous river therefore aliases exactly as in the model; no
spectral estimator or interpolation is involved.

M (the "outer scale", default 65,536 d ~ 179 yr) sets the lowest modelled
frequency. For beta < 1 it is irrelevant; for beta >= 1 it is a modelling
assumption about how far the power law extends below the record length, and it
matters for how much apparent trend persistence can produce.
"""

from __future__ import annotations

import numpy as np

M_DEFAULT = 65536
BETA_GRID_DEFAULT = np.round(np.arange(-0.2, 2.0001, 0.05), 3)

_CACHE: dict[tuple[float, int], np.ndarray] = {}


def acf_row(beta: float, M: int = M_DEFAULT) -> np.ndarray:
    """Autocovariance R(lag) for lag = 0..M-1 days (unnormalised, circular)."""
    key = (float(np.round(beta, 6)), int(M))
    if key not in _CACHE:
        f = np.fft.rfftfreq(M, d=1.0)
        S = np.zeros_like(f)
        S[1:] = f[1:] ** (-beta)
        _CACHE[key] = np.fft.irfft(S, n=M)
    return _CACHE[key]


def acf_row_band(beta: float, f_max: float, M: int = M_DEFAULT) -> np.ndarray:
    """Autocovariance of the low-frequency band f <= f_max (day^-1) of the same process.
    acf_row(beta) - acf_row_band(beta, f_max) is the covariance of the complementary high band."""
    key = (float(np.round(beta, 6)), int(M), float(f_max))
    if key not in _CACHE:
        f = np.fft.rfftfreq(M, d=1.0)
        S = np.zeros_like(f)
        sel = (f > 0) & (f <= f_max)
        S[sel] = f[sel] ** (-beta)
        _CACHE[key] = np.fft.irfft(S, n=M)
    return _CACHE[key]


def lag_matrix(t_days: np.ndarray, t2_days: np.ndarray | None = None) -> np.ndarray:
    """Integer-day absolute separations."""
    t_days = np.asarray(t_days, dtype=float)
    t2 = t_days if t2_days is None else np.asarray(t2_days, dtype=float)
    return np.rint(np.abs(t_days[:, None] - t2[None, :])).astype(np.int64)


def cov_matrix(beta: float, lags: np.ndarray, M: int = M_DEFAULT) -> np.ndarray:
    if lags.max() >= M // 2:
        raise ValueError(f"Record span {lags.max()} d exceeds half the outer scale M={M}; increase M.")
    return acf_row(beta, M)[lags]


class BlockSums:
    """Sums of a daily autocovariance over pairs of days, for observations that are means over sets of days.

    support: one integer array of day numbers per observation. For an acf row R (lags 0, 1, ...),
    sums(R)[a, b] = sum over days i of a and j of b of R(|i - j|), exactly, from the runs of consecutive days.
    xsums(R, days, X) gives K X at `days` for the daily covariance K = R(|i - j|) among `days` (rows of X), by FFT
    convolution, for the trace of the daily projected covariance.
    """

    def __init__(self, support):
        self.days = [np.asarray(d, dtype=np.int64) for d in support]
        if any(d.size == 0 for d in self.days):
            raise ValueError("every observation needs at least one day")
        if any(np.unique(d).size != d.size for d in self.days):
            raise ValueError("days within an observation must be distinct")
        self.d0 = int(min(d.min() for d in self.days))
        self.span = int(max(d.max() for d in self.days)) - self.d0 + 1
        self.L = 1 << int(np.ceil(np.log2(2 * self.span)))

    def _kernel(self, R):
        if self.span > R.size // 2:
            raise ValueError(f"Record span {self.span} d exceeds half the outer scale {R.size}; increase M.")
        k = np.zeros(self.L)
        k[:self.span] = R[:self.span]
        k[self.L - self.span + 1:] = R[1:self.span][::-1]
        return np.fft.rfft(k)

    def sums(self, R):
        """Exact, from the runs of consecutive days in each observation: the sum of R(|j - i|) over i in [p1, q1],
        j in [p2, q2] is C2(q2 - p1) - C2(q2 - q1 - 1) - C2(p2 - 1 - p1) + C2(p2 - q1 - 2), with C2 the double
        cumulative sum of R(|d|). R(0) is taken out first and its part, R(0) n_a n_b, added back exactly."""
        if self.span > R.size // 2:
            raise ValueError(f"Record span {self.span} d exceeds half the outer scale {R.size}; increase M.")
        if not hasattr(self, "_runs"):
            p, q, owner = [], [], []
            for a, d in enumerate(self.days):
                d = np.sort(d) - self.d0
                cut = np.flatnonzero(np.diff(d) > 1)
                p.append(d[np.concatenate([[0], cut + 1])])
                q.append(d[np.concatenate([cut, [d.size - 1]])])
                owner.append(np.full(p[-1].size, a))
            p, q, owner = np.concatenate(p), np.concatenate(q), np.concatenate(owner)
            self._runs = (p[:, None], q[:, None], p[None, :], q[None, :])
            self._own = np.zeros((len(self.days), p.size))
            self._own[owner, np.arange(p.size)] = 1.0
            self._n = np.array([d.size for d in self.days], float)
        p1, q1, p2, q2 = self._runs
        sp = self.span
        off = sp + 2                                                     # C2 index of difference d is d + off
        d = np.arange(-sp - 2, sp + 2)
        Rs = R[np.abs(d)] - R[0]
        C2 = np.cumsum(np.cumsum(Rs))
        Sr = C2[q2 - p1 + off] - C2[q2 - q1 - 1 + off] - C2[p2 - 1 - p1 + off] + C2[p2 - q1 - 2 + off]
        S = self._own @ Sr @ self._own.T + R[0] * np.outer(self._n, self._n)
        return 0.5 * (S + S.T)

    def xsums(self, R, days, X):
        x = np.zeros((self.L, X.shape[1]))
        x[np.asarray(days, dtype=np.int64) - self.d0] = X
        conv = np.fft.irfft(np.fft.rfft(x, axis=0) * self._kernel(R)[:, None], n=self.L, axis=0)
        return conv[np.asarray(days, dtype=np.int64) - self.d0]


def simulate_daily(beta: float, n_days: int, rng: np.random.Generator, M: int = M_DEFAULT) -> np.ndarray:
    """Draw a daily series with exactly the model covariance (window of a circular realisation).

    Returned on the model's own scale (not standardised), so that sampled values have
    covariance acf_row(beta)[lag] up to a common constant.
    """
    f = np.fft.rfftfreq(M, d=1.0)
    S = np.zeros_like(f)
    S[1:] = f[1:] ** (-beta)
    z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M) * np.sqrt(M)
    start = int(rng.integers(0, M - n_days))
    return x[start : start + n_days]


# ----------------------------------------------------------------------------- non-power-law noise shapes
def acf_row_spectrum(kind: str, params: tuple, M: int = M_DEFAULT) -> np.ndarray:
    """Autocovariance row (lag 0..M-1 days) of a daily process with a named spectral shape.

    kind="bpl"  broken power law: f^-b_hi above the break f_b, steeper or flatter f^-b_lo below it,
                params = (b_lo, b_hi, break_period_days). A 'bilinear' log-log spectrum.
    kind="ou2"  two Ornstein-Uhlenbeck storages, params = (tau_fast_days, tau_slow_days, fast_variance_share).
    """
    key = (kind, tuple(float(p) for p in params), int(M))
    if key not in _CACHE:
        f = np.fft.rfftfreq(M, d=1.0)
        S = np.zeros_like(f)
        g = f[1:]
        if kind == "bpl":
            b_lo, b_hi, per = params
            fb = 1.0 / per
            S[1:] = np.where(g >= fb, g ** (-b_hi), fb ** (-b_hi) * (g / fb) ** (-b_lo))
        elif kind == "ou2":
            t1, t2, a = params
            ou = lambda tau: 2.0 * tau / (1.0 + (2.0 * np.pi * g * tau) ** 2)
            S[1:] = a * ou(t1) + (1.0 - a) * ou(t2)
        else:
            raise ValueError(f"unknown spectral shape {kind!r}")
        _CACHE[key] = np.fft.irfft(S, n=M)
    return _CACHE[key]


# Shapes added to the power-law grid by noise="twoslope", for dense (daily or sub-daily) records. At daily resolution
# the spectrum of stream concentration is often bilinear on a log-log plot: steep (f^-1.5 to f^-3, storm recessions,
# as for discharge) at periods shorter than days to months, and close to 1/f beyond (Kirchner and Neal 2013; Aubert
# et al. 2014). One power law fitted to such a record is set by the many short periods and overstates long-period
# variance. The family is fixed: short-period exponents 1.5-3, long-period exponents 0-2 in steps of 0.25 (the slope
# the trend's uncertainty depends on most; it includes steeper-than-1/f, so the family can still represent
# long-period steepening), breaks from 3 days to a year. 238 shapes.
TWO_SLOPE_SHAPES = [("bpl", (b_lo, b_hi, float(per))) for b_hi in (1.5, 2.0, 2.5, 3.0)
                    for b_lo in np.round(np.arange(0.0, 2.001, 0.25), 2).tolist() if b_lo != b_hi  # equal: a power law
                    for per in (3, 7, 14, 30, 60, 120, 365)]
# The engine evaluates the family one shape at a time and keeps the shapes holding all but this share of the
# posterior weight, at most this many (heaviest first).
TWO_SLOPE_KEEP = (0.001, 40)

# Shapes added to the power-law grid by noise="robust": spectra a single 1/f^beta cannot follow over a 10-30 yr record.
# Low-frequency steepening (more multi-year power than the power law fitted at shorter scales implies) is the
# direction that inflates false trends, so most shapes steepen below the break.
ROBUST_SHAPES = (
    [("bpl", (b_lo, b_hi, per)) for b_lo, b_hi in [(1.5, 0.5), (2.0, 0.5), (2.0, 1.0), (1.5, 0.0)]
     for per in (365.25, 4 * 365.25, 10 * 365.25)]
    + [("ou2", (t1, t2, a)) for t1 in (30.0, 100.0) for t2 in (1000.0, 3000.0, 10000.0) for a in (0.3, 0.6)]
)
