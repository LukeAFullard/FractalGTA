"""Boundary-continuous Mueller-Watson cosine GLS (independent re-implementation of Sec. 2.2/2.3A)."""
import numpy as np
from scipy import stats
from common import variogram, design, REML

BETA_COARSE = np.round(np.arange(0.0, 1.81, 0.1), 2)

def ewma(x, tau):
    a = np.exp(-1.0 / tau); out = np.empty_like(x); s = x[0]
    for i, v in enumerate(x):
        s = a * s + (1 - a) * v; out[i] = s
    return out

def cosine_gls(t, y, trend, Z_slow, X_hf, beta, eta, q=14, X_full=None):
    """Project onto q cosines after partialling high-frequency nuisance X_hf (incl. intercept);
    GLS of projected y on projected [trend, Z_slow] with Omega from the 1/f^beta + nugget model.
    Returns t-stat and df for the trend coefficient."""
    n = t.size
    s = (t - t.min()) / (t.max() - t.min())
    Psi = np.sqrt(2) * np.cos(np.pi * np.outer(s, np.arange(1, q + 1)))
    P = np.eye(n) - X_hf @ np.linalg.pinv(X_hf)
    Pt = P @ Psi                                   # columns orthogonal to X_hf (contrasts)
    lag = np.abs(t[:, None] - t[None, :])
    K = -variogram(beta)[lag]
    from common import contrast_basis
    U = contrast_basis(X_hf if X_full is None else X_full)
    K = K / (np.trace(U.T @ K @ U) / U.shape[1])   # same trace normalisation as REML eta
    Om = Pt.T @ (K + eta * np.eye(n)) @ Pt
    Om = 0.5 * (Om + Om.T)
    Y = Pt.T @ y
    R = [trend] + ([] if Z_slow is None else list(np.atleast_2d(Z_slow.T)))
    Xc = Pt.T @ np.column_stack(R)
    L = np.linalg.cholesky(Om)
    Yw = np.linalg.solve(L, Y); Xw = np.linalg.solve(L, Xc)
    b, *_ = np.linalg.lstsq(Xw, Yw, rcond=None)
    df = q - Xc.shape[1]
    s2 = np.sum((Yw - Xw @ b) ** 2) / df
    cov = s2 * np.linalg.inv(Xw.T @ Xw)
    return b[0] / np.sqrt(cov[0, 0]), df, b[0], np.sqrt(cov[0, 0])

def reml_plugin(t, y, X):
    r = REML(t, y, X, betas=BETA_COARSE)
    ll, b, eta = r.fit_free()
    return b, eta
