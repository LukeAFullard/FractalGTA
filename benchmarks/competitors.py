"""Practitioner baselines for the Stage 1 benchmark (Amendment A14).

* `mann_kendall` and `seasonal_kendall`: rank trend tests (normal approximation, tie-corrected).
  These are the tests most widely used in water-quality reporting; persistence inflates their size.
* `ou_gls_trend`: GLS with continuous-time AR(1) (Ornstein-Uhlenbeck / CAR(1)) errors plus a nugget,
  fitted by REML, with a plug-in t-test on theta. This is the natural short-memory model for
  irregular data (it is what GAM + CAR(1) residual models do).
"""

from __future__ import annotations

import numpy as np
from scipy import linalg, optimize, stats


def _mk_s_var(y: np.ndarray) -> tuple[float, float]:
    n = y.size
    diff = np.sign(y[None, :] - y[:, None])
    s = float(np.sum(np.triu(diff, k=1)))
    _, counts = np.unique(y, return_counts=True)
    ties = counts[counts > 1]
    var = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    return s, float(var)


def _mk_p(s: float, var: float) -> tuple[float, float]:
    if var <= 0:
        return 0.0, 1.0
    z = (s - np.sign(s)) / np.sqrt(var)  # continuity correction
    return float(z), float(2.0 * stats.norm.sf(abs(z)))


def mann_kendall(t: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Two-sided Mann-Kendall test on y ordered by time."""
    order = np.argsort(t)
    s, var = _mk_s_var(np.asarray(y, dtype=np.float64)[order])
    z, p = _mk_p(s, var)
    return {"S": s, "z": z, "p_value": p}


def seasonal_kendall(t: np.ndarray, y: np.ndarray, n_seasons: int = 12, period: float = 365.25) -> dict[str, float]:
    """Seasonal Kendall test (Hirsch et al. 1982): sum of per-season S and variances."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    season = np.floor((t % period) / period * n_seasons).astype(int)
    s_tot, v_tot = 0.0, 0.0
    for k in range(n_seasons):
        sel = season == k
        if np.sum(sel) < 2:
            continue
        order = np.argsort(t[sel])
        s, v = _mk_s_var(y[sel][order])
        s_tot += s
        v_tot += v
    z, p = _mk_p(s_tot, v_tot)
    return {"S": s_tot, "z": z, "p_value": p}


def ou_gls_trend(
    t: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
) -> dict[str, float]:
    """REML fit of y = X0 gamma + theta s + e, Cov(e) = sigma^2 [exp(-|dt| / tau) + nu I].

    Returns theta_hat, plug-in SE, the t-test p-value (df = n - p), tau (days) and nu.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cols = [np.ones_like(t)]
    for k in range(1, harmonics + 1):
        cols += [np.cos(2 * np.pi * k * t / period), np.sin(2 * np.pi * k * t / period)]
    X = np.column_stack(cols + [np.asarray(signal, dtype=np.float64)])
    n, p = X.shape
    lag = np.abs(t[:, None] - t[None, :])
    span = float(t.max() - t.min())

    def parts(params: np.ndarray):
        tau, nu = np.exp(params[0]), np.exp(params[1])
        V = np.exp(-lag / tau)
        V[np.diag_indices(n)] += nu
        c = linalg.cho_factor(V, lower=True, check_finite=False)
        ViX = linalg.cho_solve(c, X, check_finite=False)
        XtViX = X.T @ ViX
        beta = np.linalg.solve(XtViX, ViX.T @ y)
        r = y - X @ beta
        rss = float(r @ linalg.cho_solve(c, r, check_finite=False))
        logdet = 2.0 * float(np.sum(np.log(np.diag(c[0]))))
        ld_x = float(np.linalg.slogdet(XtViX)[1])
        ll = -0.5 * (logdet + ld_x + (n - p) * np.log(rss))
        return ll, beta, rss, XtViX

    def neg(params: np.ndarray) -> float:
        try:
            return -parts(params)[0]
        except (linalg.LinAlgError, np.linalg.LinAlgError):
            return 1e300

    best = None
    for lt0 in (np.log(30.0), np.log(365.0), np.log(span)):
        for ln0 in (np.log(0.1), np.log(1.0)):
            r = optimize.minimize(neg, [lt0, ln0], method="L-BFGS-B",
                                  bounds=[(np.log(0.1), np.log(10 * span)), (np.log(1e-6), np.log(1e3))])
            if best is None or r.fun < best.fun:
                best = r
    _, beta, rss, XtViX = parts(best.x)
    sigma2 = rss / (n - p)
    se = float(np.sqrt(sigma2 * np.linalg.inv(XtViX)[-1, -1]))
    theta = float(beta[-1])
    tstat = theta / se
    return {
        "theta_hat": theta,
        "se": se,
        "p_value": float(2.0 * stats.t.sf(abs(tstat), df=n - p)),
        "tau_days": float(np.exp(best.x[0])),
        "nu": float(np.exp(best.x[1])),
    }
