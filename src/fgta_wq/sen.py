"""The Sen slope (Theil 1950; Sen 1968) and the seasonal Sen slope (Hirsch, Slack and Smith 1982), as descriptive
numbers.

The median of the pairwise slopes (within calendar months, pooled, for the seasonal slope), equal to MannKS /
LWP-TRENDS for records without non-detects. For records with non-detects ("<" values), censored_sen_slope gives
either the slope by the LWP-TRENDS rule (a "<" value replaced by half its limit, Snelder et al. 2021; a pair whose
slope the censoring leaves undetermined counted as zero, as LWP-TRENDS GetInterObservationSlopes and MannKS
sens_slope_method="lwp"), which compares with LAWA's published slopes, or the Akritas-Theil-Sen slope (Akritas, Murphy and LaValley 1995; Helsel 2012, NADA
cenken; as MannKS "ats"), the slope at which Kendall's S between time and the residual intervals is zero.
site_report shows them next to the GLS trend for comparison with Sen-based reporting. No test or interval is attached: a Sen test with persistence-calibrated uncertainty was built and failed
its validation (validation/simulation/SEN_SLOPE_PROTOCOL.md and SEN_SLOPE_REVISION_PROTOCOL.md; docs/validation.md),
and the trend inference is the GLS test's.
"""

from __future__ import annotations

import numpy as np


def months(t_days, epoch: str = "1970-01-01") -> np.ndarray:
    """Calendar month (1-12) of integer days since `epoch`: the seasons of the seasonal Sen slope."""
    d = np.datetime64(epoch, "D") + np.rint(np.asarray(t_days, float)).astype(np.int64).astype("timedelta64[D]")
    return d.astype("datetime64[M]").astype(int) % 12 + 1


def _pairs(x, seasons=None):
    """Index pairs (i < j) with x_j != x_i, within a season if seasons is given, and their dx."""
    x = np.asarray(x, float)
    groups = [np.arange(x.size)] if seasons is None else [np.flatnonzero(seasons == s) for s in np.unique(seasons)]
    I, J = [], []
    for g in groups:
        if g.size < 2:
            continue
        a, b = np.triu_indices(g.size, 1)
        I.append(g[a]); J.append(g[b])
    if not I:
        raise ValueError("no pairs to compute a Sen slope from")
    i, j = np.concatenate(I), np.concatenate(J)
    dx = x[j] - x[i]
    ok = dx != 0
    return i[ok], j[ok], dx[ok]


def _sen(Y, pairs, max_cells: int = 20_000_000):
    """Median pairwise slope of each column of Y (n,) or (n, m)."""
    i, j, dx = pairs
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        return float(np.median((Y[j] - Y[i]) / dx))
    m = Y.shape[1]
    out = np.empty(m)
    step = max(1, max_cells // max(i.size, 1))
    for a in range(0, m, step):
        Z = Y[:, a:a + step]
        out[a:a + step] = np.median((Z[j] - Z[i]) / dx[:, None], axis=0)
    return out


def sen_slope(x, y, seasons=None) -> float:
    """Sen slope of y on x (median of pairwise slopes; pairs with equal x skipped). With seasons (one label per value,
    e.g. months()), the seasonal Sen slope: the median of the within-season pairwise slopes, pooled."""
    return _sen(y, _pairs(x, None if seasons is None else np.asarray(seasons)))


def _time_pairs(x, seasons=None):
    """Index pairs within seasons, oriented so that x[late] > x[early] (pairs with equal x dropped), and x[late] -
    x[early]."""
    x = np.asarray(x, float)
    i, j, dx = _pairs(x, seasons)
    late = np.where(dx > 0, j, i)
    early = np.where(dx > 0, i, j)
    return late, early, np.abs(dx)


def _ats(x, y, censored, seasons=None):
    """Akritas-Theil-Sen slope: the midpoint of the set of slopes b at which Kendall's S between x and the residual
    intervals [L - b x, U - b x] is zero. A "<" value is the interval (-inf, limit - d), d a thousandth of the
    smallest gap between distinct values, so that a detected value equal to the limit lies above it (as NADA)."""
    y = np.asarray(y, float)
    c = np.asarray(censored, bool)
    lo, hi = y.copy(), y.copy()
    if c.any():
        u = np.unique(y)
        g = np.diff(u)
        g = g[g > 0]
        d = g.min() / 1000.0 if g.size else 1e-9 * max(1.0, np.abs(y).max())
        lo[c] = -np.inf
        hi[c] = y[c] - d
    late, early, dx = _time_pairs(x, seasons)
    with np.errstate(invalid="ignore"):
        A = np.sort((lo[late] - hi[early]) / dx)          # late's residual is surely above early's for b < A
        B = np.sort((hi[late] - lo[early]) / dx)          # ... surely below for b > B
    P = np.unique(np.concatenate([A[np.isfinite(A)], B[np.isfinite(B)]]))
    if P.size == 0:
        return np.nan
    span = max(1.0, np.abs(P).max())
    mids = (P[:-1] + P[1:]) / 2
    loc = np.empty(2 * P.size + 1)                        # left tail, P0, gap, P1, ..., P_last, right tail
    loc[0], loc[-1] = P[0] - span, P[-1] + span
    loc[1:-1:2] = P
    loc[2:-1:2] = mids
    S = (A.size - np.searchsorted(A, loc, side="right")) - np.searchsorted(B, loc, side="left")
    k_lo = int(np.argmax(S <= 0)) if (S <= 0).any() else None
    k_hi = int(np.flatnonzero(S >= 0)[-1]) if (S >= 0).any() else None
    if k_lo is None or k_hi is None or k_lo == 0 or k_hi == loc.size - 1:
        return np.nan                                    # S crosses zero in an unbounded tail: not identifiable
    a = P[(k_lo - 1) // 2] if k_lo % 2 == 1 else P[k_lo // 2 - 1]
    b = P[(k_hi - 1) // 2] if k_hi % 2 == 1 else P[k_hi // 2]
    return float(0.5 * (a + b))


def _lwp(x, y, censored, seasons=None, log10=True):
    """Sen slope by the LWP-TRENDS rule: "<" values at half their limit; slopes left undetermined by the censoring
    (both values "<", or a "<" value later and above, or earlier and below, a detected one) counted as zero."""
    y = np.asarray(y, float)
    c = np.asarray(censored, bool)
    ys = y.copy()
    ys[c] = y[c] + np.log10(0.5) if log10 else 0.5 * y[c]
    late, early, dx = _time_pairs(x, seasons)
    raw = y[late] - y[early]
    sl = (ys[late] - ys[early]) / dx
    cl, ce = c[late], c[early]
    amb = (cl & ce) | ((raw > 0) & cl & ~ce) | ((raw < 0) & ~cl & ce)
    sl[amb] = 0.0
    return float(np.median(sl))


def censored_sen_slope(x, y, censored, seasons=None, method: str = "ats", log10: bool = True) -> float:
    """Sen slope of y on x for a record with "<" values (censored True; y holds the limit there). method "ats": the
    Akritas-Theil-Sen slope; "lwp": the LWP-TRENDS rule (log10: y is log10 of the measured quantity, so half the
    limit is limit + log10(0.5)). With seasons, the seasonal (stratified) version. Without censored values both equal
    sen_slope."""
    if method == "ats":
        return _ats(x, y, censored, None if seasons is None else np.asarray(seasons))
    if method == "lwp":
        return _lwp(x, y, censored, None if seasons is None else np.asarray(seasons), log10)
    raise ValueError('method must be "ats" or "lwp"')
