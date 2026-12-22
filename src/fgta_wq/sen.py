"""The Sen slope (Theil 1950; Sen 1968) and the seasonal Sen slope (Hirsch, Slack and Smith 1982), as descriptive
numbers.

The median of the pairwise slopes (within calendar months, pooled, for the seasonal slope), equal to MannKS /
LWP-TRENDS for records without non-detects. site_report shows them next to the GLS trend for comparison with Sen-based
reporting. No test or interval is attached: a Sen test with persistence-calibrated uncertainty was built and failed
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
