"""PSRESP (Uttley, McHardy and Papadakis 2002), written here for study C01 (E8; NEW_METHODS_PROTOCOL.md, amendment
17). No published number exists to reproduce, so it is reported as "written here, not gated" and kept out of the
verdict. Settings, fixed before any run:

- Observed statistic: the Lomb-Scargle periodogram of the standardised series at f_k = k / T (T the record span,
  k = 1 .. floor(n / 2)), log10 power averaged in logarithmic bins 0.2 decades wide (a bin with fewer than 2
  frequencies is merged into the next).
- Model: power spectrum f^-beta on a daily grid plus white noise that is the share nu of the series' variance (the
  nugget). Grid: beta 0, 0.1, .., 2.0 and nu 0, 0.1, .., 0.6.
- Simulations: M = 100 per grid point, by Timmer and Koenig (1995): Gaussian Fourier amplitudes scaled by
  f^(-beta / 2) on a daily grid 4 times the record span (so the record sees power below 1/T, as Uttley et al.
  advise), read at the sample days, standardised; white noise of variance nu / (1 - nu) added; standardised again.
  The same random amplitudes are reused across beta, and the same white-noise draws across nu (common random
  numbers), which makes the grid smooth and costs nothing in validity.
- Fit statistic per grid point: chi2 = sum over bins of (P - mean) ^ 2 / var, with the mean and variance of the
  simulated binned log powers. The success fraction is the share of the M simulations whose own chi2 is at least
  the observed one. beta-hat is the beta of the grid point with the largest success fraction (ties: the mean of
  the tied betas); nu-hat and the largest success fraction are recorded.
"""
import numpy as np

BETAS = np.round(np.arange(0.0, 2.0001, 0.1), 2)
NUS = np.round(np.arange(0.0, 0.6001, 0.1), 2)
M = 100
OVERSAMPLE = 4
BIN_DEX = 0.2


def _ls_matrix(t, freqs):
    """Lomb-Scargle design: for each frequency the cos/sin columns with the Scargle time offset, so that the
    periodogram of any y on these times is a quadratic form computed with matrix products."""
    w = 2 * np.pi * freqs[:, None]
    tau = np.arctan2(np.sum(np.sin(2 * w * t), 1), np.sum(np.cos(2 * w * t), 1)) / (2 * w[:, 0])
    arg = w * (t[None, :] - tau[:, None])
    c, s = np.cos(arg), np.sin(arg)
    return c / np.sqrt(np.sum(c * c, 1, keepdims=True)), s / np.sqrt(np.sum(s * s, 1, keepdims=True))


def _bins(freqs):
    lf = np.log10(freqs)
    edges = np.arange(lf[0], lf[-1] + BIN_DEX, BIN_DEX)
    idx = np.clip(np.digitize(lf, edges) - 1, 0, None)
    groups, cur = [], []
    for b in np.unique(idx):
        cur = cur + list(np.flatnonzero(idx == b))
        if len(cur) >= 2:
            groups.append(np.array(cur))
            cur = []
    if cur:
        if groups:
            groups[-1] = np.r_[groups[-1], cur]
        else:
            groups.append(np.array(cur))
    return groups


def _binned_logpower(Y, C, S, groups):
    """Y: (m, n) standardised series. Returns (m, nbins) binned log10 Lomb-Scargle power."""
    P = 0.5 * ((Y @ C.T) ** 2 + (Y @ S.T) ** 2)
    L = np.log10(np.maximum(P, 1e-300))
    return np.column_stack([L[:, g].mean(1) for g in groups])


def _std(Y):
    Y = Y - Y.mean(-1, keepdims=True)
    return Y / Y.std(-1, keepdims=True)


def psresp(t, y, seed):
    """t: sample days (sorted, distinct), y: values. Returns dict(beta, nu, success, grid=success array)."""
    t = np.asarray(t, float)
    t = t - t[0]
    n = len(t)
    T = t[-1]
    freqs = np.arange(1, n // 2 + 1) / T
    C, S = _ls_matrix(t, freqs)
    groups = _bins(freqs)
    obs = _binned_logpower(_std(np.asarray(y, float))[None, :], C, S, groups)[0]
    rng = np.random.default_rng(seed)
    N = int(2 ** np.ceil(np.log2(OVERSAMPLE * (T + 1))))
    f = np.fft.rfftfreq(N)
    Z = rng.normal(size=(M, f.size)) + 1j * rng.normal(size=(M, f.size))
    start = rng.integers(0, N - int(T) - 1, size=M)
    pos = np.rint(t).astype(int)
    E = rng.normal(size=(M, n))
    succ = np.zeros((len(BETAS), len(NUS)))
    for i, b in enumerate(BETAS):
        a = np.zeros_like(f)
        a[1:] = f[1:] ** (-b / 2)
        X = np.fft.irfft(Z * a, N, axis=1)
        R = _std(X[np.arange(M)[:, None], start[:, None] + pos[None, :]])
        for j, nu in enumerate(NUS):
            Y = R if nu == 0 else _std(R + np.sqrt(nu / (1 - nu)) * E)
            L = _binned_logpower(Y, C, S, groups)
            mu, var = L.mean(0), L.var(0, ddof=1)
            chi_obs = np.sum((obs - mu) ** 2 / var)
            chi_sim = np.sum((L - mu) ** 2 / var, 1)
            succ[i, j] = np.mean(chi_sim >= chi_obs)
    best = succ.max()
    ii, jj = np.nonzero(succ == best)
    return dict(beta=float(BETAS[ii].mean()), nu=float(NUS[jj].mean()), success=float(best), bins=len(groups))
