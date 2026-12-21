"""Frozen copy of the engine with the two-slope noise option (noise="twoslope"), for the scripts of the two-slope study
only (twoslope_*.py, ../usgs/sensor_twoslope.py).

The option failed its pre-written check (twoslope_calibration.py; TWOSLOPE_STUDY.md) and is not part of the package.
This module keeps those scripts runnable: the engine below is the package engine as it was when they were run, with
the option, and `signal_test` is the package test with the null the option used by default ("h1post" for
noise="twoslope", else "h1"). Its power-law path is the package's own.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import fgta_wq
from fgta_wq.covariance import BETA_GRID_DEFAULT, M_DEFAULT, ROBUST_SHAPES, acf_row_spectrum, cov_matrix, lag_matrix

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


ETA_GRID_WIDE = np.concatenate([[0.0], np.logspace(-3.5, 1.5, 51)])       # nugget fraction up to 0.97
# Default: nugget fraction capped at 0.8. Without a cap the REML surface has a flat ridge to
# "tiny, very red signal + huge nugget" solutions that wreck beta and inflate trend SEs.
ETA_GRID_DEFAULT = ETA_GRID_WIDE[ETA_GRID_WIDE <= 4.0]
# Prior on the nugget fraction f = eta / (1 + eta): Beta(1.2, 3). A flat prior lets the
# posterior slide along the beta-nugget ridge ("redder signal + bigger nugget"): +0.19 bias at beta = 1 with a
# 25% nugget. Beta(1.2, 3) cuts all-beta RMSE from 0.239 to 0.222 over nugget fractions 0-0.6 and to 0.19-0.21
# for nuggets <= 0.25. Pass nugget_frac_prior=None for flat.
NUGGET_FRAC_PRIOR_DEFAULT = (1.2, 3.0)


def contrast_basis(X: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(X, mode="complete")
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * max(1.0, np.abs(r).max())))
    if rank < X.shape[1]:
        raise ValueError("Design matrix X0 is rank deficient; drop collinear columns.")
    return q[:, X.shape[1]:]


def projected_cov(X: np.ndarray, K: np.ndarray) -> np.ndarray:
    """U0' K U0 for U0 = contrast_basis(X), computed by applying the p Householder reflectors of the QR of X to K
    (O(p n^2) instead of the O(n^3) of two dense products). Equal to the dense product up to rounding. K is
    overwritten. Used where no random draws depend on the eigenvectors (the dense product is kept in the engine so
    that its eigenvectors, and hence its simulated replicates, stay exactly as validated)."""
    h, tau = np.linalg.qr(np.asarray(X, float), mode="raw")
    H = h.T                                                # column i holds reflector i below the diagonal
    p = X.shape[1]
    for i in range(p):
        v = H[i:, i].copy()
        v[0] = 1.0
        B = K[i:, i:]
        w = B @ v
        u = w - 0.5 * tau[i] * (v @ w) * v
        B -= tau[i] * (np.outer(v, u) + np.outer(u, v))   # H K H with H = I - tau v v'
    return K[p:, p:]


@dataclass
class FitResult:
    beta: float                      # recommended point estimate = posterior median (most robust in benchmarks)
    beta_ci95: tuple                 # profile-likelihood 95% interval (coverage 94-100% in benchmarks)
    beta_map: float                  # REML maximum (quadratically interpolated); noisier at low beta
    beta_post_ci90: tuple            # posterior 90% interval
    beta_at_bound: bool
    eta: float
    sigma2: float
    nugget_var: float                # data units
    nugget_fraction: float           # nugget / (nugget + mean contrast signal variance)
    theta: np.ndarray                # GLS coefficients of X1 at the grid optimum
    cov_theta: np.ndarray
    df: int
    loglik: float
    bi: int = field(repr=False, default=0)          # grid indices of the optimum
    ei: int = field(repr=False, default=0)
    profile: np.ndarray = field(repr=False, default=None)  # profile loglik over beta grid
    beta_post_mean: float = float("nan")
    noise_shape: str = ""          # noise shape at the REML optimum (power law, or a robust-family shape)


class FractalEngine:
    def __init__(self, t_days, y, X0, X1=None, betas=BETA_GRID_DEFAULT, eta_grid=ETA_GRID_DEFAULT,
                 M: int = M_DEFAULT, nugget_frac_prior=NUGGET_FRAC_PRIOR_DEFAULT, noise: str = "powerlaw",
                 extra_shapes=None, extra_weight: float = 0.5, support=None, support_X0=None):
        """noise="robust" adds the non-power-law shapes of covariance.ROBUST_SHAPES (broken power laws, two-pool OU)
        to the grid. Trend / signal tests then average over noise families as well as over beta and the nugget
        (prior mass `extra_weight` on the extra shapes). beta estimates are always conditional on the power-law family.
        noise="twoslope" adds the two-slope spectra of covariance.TWO_SLOPE_SHAPES (dense, daily records). Their
        likelihood is evaluated one shape at a time, and only the shapes that carry the posterior weight are kept
        (all but TWO_SLOPE_KEEP[0] of it, at most TWO_SLOPE_KEEP[1] shapes), so memory stays close to that of the
        default engine. The posterior is that of the model with X1 (without, if X1 is None).
        extra_shapes: optional explicit list of (kind, params) for covariance.acf_row_spectrum, all kept.

        support: observations that are means over sets of days (power-law noise only). One integer array of day
        numbers per observation; y, X0 and X1 hold the means over those days (t_days is used only for its size and
        order). The daily noise is sigma^2 (K_beta / sc + eta I), with K_beta normalised as the default engine
        normalises a daily record on the union of the support days with design support_X0 (daily rows at the sorted
        union of the days; an intercept if None). The mean over n_a days then has covariance
        sigma^2 (S_ab / (n_a n_b sc) + eta delta_ab / n_a), with S_ab the sum of K_beta over the day pairs. The engine
        works with every row multiplied by sqrt(n_a), so the nugget is eta I as in the default engine. With one day
        per observation and support_X0 = X0 it reproduces the default engine. decompose, bands and plan do not
        accept such an engine."""
        self.t = np.asarray(t_days, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.X0 = np.asarray(X0, dtype=float)
        self.X1 = None if X1 is None else np.atleast_2d(np.asarray(X1, dtype=float).T).T
        self.support = None
        if support is not None:
            if noise != "powerlaw" or extra_shapes is not None:
                raise ValueError("support needs noise='powerlaw' and no extra_shapes")
            self.support = [np.asarray(d, dtype=np.int64) for d in support]
            if len(self.support) != self.y.size:
                raise ValueError("support needs one array of days per observation")
            self.row_w = np.sqrt([d.size for d in self.support]).astype(float)
            self.y = self.y * self.row_w
            self.X0 = self.X0 * self.row_w[:, None]
            if self.X1 is not None:
                self.X1 = self.X1 * self.row_w[:, None]
        self.betas = np.asarray(betas, dtype=float)
        self.etas = np.asarray(eta_grid, dtype=float)
        self.M = M
        self.n = self.t.size
        self.U0 = contrast_basis(self.X0)
        self.m0 = self.U0.shape[1]
        self.k = 0 if self.X1 is None else self.X1.shape[1]
        self.z = self.U0.T @ self.y
        self.A = None if self.k == 0 else self.U0.T @ self.X1
        if noise not in ("powerlaw", "robust", "twoslope"):
            raise ValueError("noise must be 'powerlaw', 'robust' or 'twoslope'")
        self.noise = noise
        prune = extra_shapes is None and noise == "twoslope"
        if extra_shapes is None and noise == "robust":
            extra_shapes = ROBUST_SHAPES
        elif prune:
            extra_shapes = TWO_SLOPE_SHAPES
        family = list(extra_shapes or [])
        self.n_pl = self.betas.size
        # integration weights for posterior averaging: uniform prior on beta; on the nugget FRACTION
        # f = eta/(1+eta) a Beta(a, b) prior (flat if None) integrated over each grid bin. The last bin ends half a
        # bin beyond the last grid point (it used to run to f = 1, which piled >20% of the prior mass on the cap).
        self.nugget_frac_prior = nugget_frac_prior
        f = self.etas / (1.0 + self.etas)
        last = min(1.0, f[-1] + 0.5 * (f[-1] - f[-2])) if f.size > 1 else 1.0
        edges = np.concatenate([[0.0], 0.5 * (f[1:] + f[:-1]), [last]])
        if nugget_frac_prior is None:
            w = np.diff(edges)
        else:
            from scipy.stats import beta as beta_dist
            w = np.diff(beta_dist.cdf(edges, *nugget_frac_prior))
        self.log_w_eta = np.log(np.maximum(w, 1e-300))
        if self.support is not None:
            self._init_support(support_X0)
            return
        lags = lag_matrix(self.t)
        if family and lags.max() >= M // 2:
            raise ValueError(f"Record span {lags.max()} d exceeds half the outer scale M={M}; increase M.")
        self.extra_family_size = len(family)
        self.extra_kept_mass = 1.0
        if prune:
            family, self.extra_kept_mass = self._prune_shapes(family, lags)
        self.extra_shapes = family
        # One eigendecomposition per noise shape. The eigenvectors are written into one preallocated array, so the
        # peak memory is one copy of them (stacking a list doubled it), and the lag matrix is freed before they grow.
        shapes = [(b, None) for b in self.betas] + [(None, sp) for sp in self.extra_shapes]
        ns = len(shapes)
        self.lam = np.empty((ns, self.m0))
        self.V = np.empty((ns, self.m0, self.m0))
        self.sc = []
        for i, (b, sp) in enumerate(shapes):
            # the power-law shapes use the dense product, as validated; the pruned two-slope shapes use the cheaper
            # Householder product, as in their scan, so that the kept shapes are exactly those scanned
            self.lam[i], self.V[i], sc = self._shape_eig(b, sp, lags, dense=not (prune and sp is not None))
            self.sc.append(sc)
        del lags
        wx = extra_weight if self.extra_family_size else 0.0
        # each extra shape keeps its prior weight within the whole family, so pruned shapes simply drop out
        self.log_w_shape = np.log(np.concatenate([np.full(self.n_pl, (1.0 - wx) / self.n_pl),
                                                  np.full(len(self.extra_shapes), wx / max(self.extra_family_size, 1))]))
        self.At = None if self.k == 0 else np.array([V.T @ self.A for V in self.V])  # (nb, m0, k)

    def _init_support(self, support_X0):
        """Per-beta eigenpairs for observations that are means over sets of days (see __init__)."""
        from fgta_wq.covariance import BlockSums, acf_row
        bs = BlockSums(self.support)
        days = np.unique(np.concatenate(self.support))
        XS = np.ones((days.size, 1)) if support_X0 is None else np.asarray(support_X0, dtype=float)
        if XS.shape[0] != days.size:
            raise ValueError("support_X0 needs one row per distinct support day")
        G = np.linalg.inv(XS.T @ XS)
        nS, kS = XS.shape
        nb = self.betas.size
        self.lam = np.empty((nb, self.m0))
        self.V = np.empty((nb, self.m0, self.m0))
        self.sc = []
        for i, b in enumerate(self.betas):
            R = acf_row(b, self.M)
            sc = (nS * R[0] - np.trace(G @ (XS.T @ bs.xsums(R, days, XS)))) / (nS - kS)
            Kp = bs.sums(R) / np.outer(self.row_w, self.row_w)
            C = self.U0.T @ Kp @ self.U0
            C = 0.5 * (C + C.T)
            lam, self.V[i] = np.linalg.eigh(C / sc)
            self.lam[i] = np.maximum(lam, 1e-12)
            self.sc.append(sc)
        self.extra_family_size = 0
        self.extra_kept_mass = 1.0
        self.extra_shapes = []
        self.log_w_shape = np.log(np.full(nb, 1.0 / nb))
        self.At = None if self.k == 0 else np.array([V.T @ self.A for V in self.V])

    def _shape_eig(self, b, sp, lags, dense=True):
        """Eigenpairs of the trace-normalised projected covariance of one noise shape: (lam, V, scale)."""
        K = cov_matrix(b, lags, self.M) if sp is None else acf_row_spectrum(sp[0], sp[1], self.M)[lags]
        C = self.U0.T @ K @ self.U0 if dense else projected_cov(self.X0, K)
        del K
        C = 0.5 * (C + C.T)
        sc = np.trace(C) / self.m0
        lam, V = np.linalg.eigh(C / sc)
        return np.maximum(lam, 1e-12), V, sc

    def _prune_shapes(self, family, lags):
        """Posterior mass of every shape in `family` (one eigendecomposition at a time, none stored); returns the
        shapes that hold all but TWO_SLOPE_KEEP[0] of it (at most TWO_SLOPE_KEEP[1], heaviest first) and the share of
        the family's posterior mass they hold."""
        k = self.k
        lm = np.empty(len(family))
        for i, sp in enumerate(family):
            lam, V, _ = self._shape_eig(None, sp, lags, dense=False)
            At = None if k == 0 else V.T @ self.A
            ll = self._ll_shape(lam, (V.T @ self.z)[:, None], At, k, None)[0][:, 0]
            del V
            lm[i] = np.logaddexp.reduce(ll + self.log_w_eta)
        w = np.exp(lm - lm.max())
        w /= w.sum()
        order = np.argsort(-w, kind="stable")
        cum = np.cumsum(w[order])
        n_keep = min(int(np.searchsorted(cum, 1.0 - TWO_SLOPE_KEEP[0])) + 1, TWO_SLOPE_KEEP[1], len(family))
        keep = np.sort(order[:n_keep])
        return [family[i] for i in keep], float(w[keep].sum())

    def with_signal(self, X1):
        """Return a shallow copy testing different signal column(s) X1, reusing the per-beta
        eigendecompositions (which depend only on the sample times and X0). Use this to test several
        signals (trend, steps, drivers, placebos) on one series at the cost of one engine build. With
        noise="twoslope" the kept two-slope shapes are those chosen for the engine's own X1."""
        import copy
        e = copy.copy(self)
        e.X1 = np.atleast_2d(np.asarray(X1, dtype=float).T).T
        if e.support is not None:
            e.X1 = e.X1 * e.row_w[:, None]
        e.k = e.X1.shape[1]
        e.A = e.U0.T @ e.X1
        e.At = np.matmul(e.V.transpose(0, 2, 1), e.A[None, :, :])
        return e

    # ------------------------------------------------------------------ likelihood
    def _rotate(self, Z):
        """Z: (m0, B) contrast vectors -> (nb, m0, B) in each beta's eigenbasis."""
        return np.matmul(self.V.transpose(0, 2, 1), Z[None, :, :])

    def loglik_grid(self, Zt, use_X1=True, nugget_prior=None):
        """REML log-likelihood on the (beta, eta) grid for rotated contrasts Zt (nb, m0, B).

        Returns ll (nb, ne, B), plus theta (nb, ne, B, k), Ginv (nb, ne, k, k), rss/df (nb, ne, B).
        """
        nb, m0, B = Zt.shape
        k = self.k if use_X1 else 0
        ne = self.etas.size
        ll = np.empty((nb, ne, B))
        s2 = np.empty((nb, ne, B))
        theta = np.zeros((nb, ne, B, max(k, 1)))
        Ginv_all = np.zeros((nb, ne, max(k, 1), max(k, 1)))
        for bi in range(nb):
            r = self._ll_shape(self.lam[bi], Zt[bi], self.At[bi] if k > 0 else None, k, nugget_prior)
            ll[bi], s2[bi] = r[0], r[3]
            if k > 0:
                theta[bi], Ginv_all[bi] = r[1], r[2]
        return ll, theta[..., :k], Ginv_all[..., :k, :k], s2

    def _ll_shape(self, lam, Ztb, At, k, nugget_prior):
        """REML log-likelihood over the nugget grid for one noise shape: eigenvalues lam (m0,), rotated contrasts
        Ztb (m0, B), rotated signal columns At (m0, k) or None. Returns ll, s2 (ne, B), theta (ne, B, k), Ginv."""
        ne = self.etas.size
        df = Ztb.shape[0] - k
        th = Ginv = None
        W = 1.0 / (lam[:, None] + self.etas[None, :])                    # (m0, ne)
        logdet = -np.sum(np.log(W), axis=0)                               # (ne,)
        zz = np.einsum("ie,ib->eb", W, Ztb ** 2)                          # (ne, B)
        if k > 0:
            G = np.einsum("ik,ie,il->ekl", At, W, At)                     # (ne, k, k)
            h = np.einsum("ik,ie,ib->ebk", At, W, Ztb)                    # (ne, B, k)
            Ginv = np.linalg.inv(G)
            th = np.einsum("ekl,ebl->ebk", Ginv, h)
            rss = zz - np.einsum("ebk,ebk->eb", h, th)
            logdetG = np.linalg.slogdet(G)[1]
        else:
            rss = zz
            logdetG = np.zeros(ne)
        rss = np.maximum(rss, 1e-300)
        if nugget_prior is None:
            ll = (-0.5 * logdet - 0.5 * logdetG)[:, None] - 0.5 * df * np.log(rss / df)
            s2 = rss / df
        else:
            mu, sd = np.log(nugget_prior[0]), nugget_prior[1]
            leta = np.log(np.maximum(self.etas, 1e-300))[:, None]
            u = np.log(rss / df)                                          # start at profiled sigma2
            for _ in range(30):                                           # Newton on log sigma2
                g = -0.5 * df + 0.5 * rss * np.exp(-u) - (u + leta - mu) / sd**2
                H = -0.5 * rss * np.exp(-u) - 1.0 / sd**2
                u = u - g / H
            lp = -0.5 * ((u + leta - mu) / sd) ** 2
            ll = (-0.5 * logdet - 0.5 * logdetG)[:, None] - 0.5 * df * u - 0.5 * rss * np.exp(-u) + lp
            ll[self.etas == 0.0, :] = -np.inf
            s2 = np.exp(u)
        return ll, th, Ginv, s2

    # ------------------------------------------------------------------ fitting
    def fit(self, use_X1=True, nugget_prior=None, z=None) -> FitResult:
        z = self.z if z is None else z
        Zt = self._rotate(z[:, None])
        ll, th, Ginv, s2 = self.loglik_grid(Zt, use_X1, nugget_prior)
        ll, s2 = ll[..., 0], s2[..., 0]
        bi, ei = np.unravel_index(np.argmax(ll), ll.shape)          # over all noise shapes (theta, sigma2, nugget)
        llp = ll[: self.n_pl]                                       # beta is read from the power-law family only
        bp = int(np.unravel_index(np.argmax(llp), llp.shape)[0])
        prof = llp.max(axis=1)
        k = self.k if use_X1 else 0
        # quadratic interpolation of the beta profile
        b_hat = self.betas[bp]
        if 0 < bp < len(self.betas) - 1:
            y0, y1, y2 = prof[bp - 1 : bp + 2]
            den = y0 - 2 * y1 + y2
            if den < 0:
                off = 0.5 * (y0 - y2) / den
                b_hat = self.betas[bp] + np.clip(off, -0.5, 0.5) * (self.betas[1] - self.betas[0])
        cut = prof.max() - 1.92
        ok = np.where(prof >= cut)[0]
        lo_i, hi_i = ok.min(), ok.max()
        lo = self.betas[lo_i] if lo_i == 0 else np.interp(cut, [prof[lo_i - 1], prof[lo_i]], self.betas[lo_i - 1 : lo_i + 1])
        hi = self.betas[hi_i] if hi_i == len(self.betas) - 1 else np.interp(cut, [prof[hi_i + 1], prof[hi_i]], [self.betas[hi_i + 1], self.betas[hi_i]])
        Wp = np.exp(llp - llp.max() + self.log_w_eta[None, :])
        wb = Wp.sum(axis=1) / Wp.sum()
        pm = float(np.sum(wb * self.betas))
        # posterior quantiles: each grid point's mass spread over its bin, CDF read at bin edges
        h = self.betas[1] - self.betas[0] if self.betas.size > 1 else 0.0
        cdf = np.concatenate([[0.0], np.cumsum(wb)])
        bedges = np.concatenate([self.betas - h / 2, [self.betas[-1] + h / 2]])
        p90 = (float(np.interp(0.05, cdf, bedges)), float(np.interp(0.95, cdf, bedges)))
        pmed = float(np.interp(0.5, cdf, bedges))
        sig2 = float(s2[bi, ei])
        eta = float(self.etas[ei])
        theta = th[bi, ei, 0] if k else np.zeros(0)
        cov = sig2 * Ginv[bi, ei] if k else np.zeros((0, 0))
        return FitResult(
            beta=pmed, beta_ci95=(float(lo), float(hi)), beta_map=float(b_hat), beta_post_ci90=p90,
            beta_at_bound=bool(bp in (0, len(self.betas) - 1)), eta=eta, sigma2=sig2,
            nugget_var=sig2 * eta, nugget_fraction=eta / (1.0 + eta), theta=theta, cov_theta=cov,
            df=self.m0 - k, loglik=float(ll[bi, ei]), bi=int(bi), ei=int(ei), profile=prof, beta_post_mean=pm,
            noise_shape=self.shape_label(int(bi)),
        )

    def shape_label(self, i: int) -> str:
        if i < self.n_pl:
            return f"powerlaw beta={self.betas[i]:.2f}"
        kind, par = self.extra_shapes[i - self.n_pl]
        return f"{kind}{tuple(par)}"

    # ------------------------------------------------------------------ simulation
    def simulate_contrasts(self, bi, eta, sigma2, theta=None, B=1, rng=None):
        """Draw B contrast vectors z* = A theta + V_b diag(sqrt(sigma2 (lam+eta))) eps."""
        rng = np.random.default_rng() if rng is None else rng
        eps = rng.standard_normal((self.m0, B))
        Z = self.V[bi] @ (np.sqrt(sigma2 * (self.lam[bi] + eta))[:, None] * eps)
        if theta is not None and self.k:
            Z += (self.A @ np.asarray(theta))[:, None]
        return Z

    def posterior_weights(self, ll):
        """Normalised posterior weights over the (beta, eta) grid; ll (nb, ne, B) -> (nb, ne, B)."""
        lw = ll + self.log_w_eta[None, :, None] + self.log_w_shape[:, None, None]
        lw = lw - lw.max(axis=(0, 1), keepdims=True)
        w = np.exp(lw)
        return w / w.sum(axis=(0, 1), keepdims=True)

    def refit_tstats(self, Z, j=0, chunk=100, stat="bma"):
        """Refit the H1 model on each column of Z.

        stat="map": GLS at the REML grid optimum.  stat="bma": posterior-averaged coefficient and
        SD over the (beta, eta) grid (law of total variance), which is far more stable where the
        REML surface is a flat beta-nugget ridge (low beta, large nugget).
        Returns columns (theta_j, se_j, t_j, beta) with beta the MAP or posterior-mean beta.
        """
        out = []
        for c0 in range(0, Z.shape[1], chunk):
            Zt = self._rotate(Z[:, c0 : c0 + chunk])
            ll, th, Ginv, s2 = self.loglik_grid(Zt, True)
            nb, ne, B = ll.shape
            se_all = np.sqrt(s2 * Ginv[:, :, j, j][:, :, None])        # (nb, ne, B)
            thj_all = th[..., j]                                        # (nb, ne, B)
            if stat == "map":
                flat = ll.reshape(nb * ne, B).argmax(axis=0)
                bi, ei = np.unravel_index(flat, (nb, ne))
                thj = thj_all[bi, ei, np.arange(B)]
                se = se_all[bi, ei, np.arange(B)]
                bb = np.where(bi < self.n_pl, self.betas[np.minimum(bi, self.n_pl - 1)], np.nan)
            else:
                w = self.posterior_weights(ll)
                thj = np.sum(w * thj_all, axis=(0, 1))
                se = np.sqrt(np.maximum(np.sum(w * (se_all ** 2 + thj_all ** 2), axis=(0, 1)) - thj ** 2, 1e-300))
                wpl = w[: self.n_pl].sum(axis=1)                         # beta: power-law family only
                bb = np.sum(wpl * self.betas[:, None], axis=0) / np.maximum(wpl.sum(axis=0), 1e-300)
            out.append(np.column_stack([thj, se, thj / se, bb]))
        return np.vstack(out)

    def simulate_posterior(self, B, rng=None, use_X1=False, z=None, theta=None):
        """Draw B contrast vectors, each from (beta, eta, sigma2[, theta]) sampled from the grid
        posterior of the observed data (H0 if use_X1=False). Integrates over nuisance uncertainty
        instead of plugging in one REML point. theta: with use_X1=True, the noise parameters come from the fit that
        includes X1 but the signal is set to this fixed value (e.g. [0.0] for an H1-noise null) instead of the fitted one."""
        rng = np.random.default_rng() if rng is None else rng
        z = self.z if z is None else z
        ll, th, _, s2 = self.loglik_grid(self._rotate(z[:, None]), use_X1)
        w = self.posterior_weights(ll)[..., 0].ravel()
        nb, ne = ll.shape[:2]
        picks = rng.choice(nb * ne, size=B, p=w / w.sum())
        Z = np.empty((self.m0, B))
        for c, p in enumerate(picks):
            bi, ei = divmod(int(p), ne)
            sig = (theta if theta is not None else th[bi, ei, 0]) if (use_X1 and self.k) else None
            Z[:, c] = self.simulate_contrasts(bi, self.etas[ei], s2[bi, ei, 0], sig, 1, rng)[:, 0]
        return Z


def signal_test(t_days, y, X0, x1, B: int = 499, rng=None, engine=None, stat: str = "bma", null=None, **engine_kw):
    """fgta_wq.signal_test with this module's engine; null "h1post" by default for noise="twoslope"."""
    if null is None:
        noise = engine_kw.get("noise") if engine is None else engine.noise
        null = "h1post" if noise == "twoslope" else "h1"
    if engine is None:
        engine = FractalEngine(t_days, y, X0, np.asarray(x1)[:, None], **engine_kw)
    return fgta_wq.signal_test(t_days, y, X0, x1, B=B, rng=rng, engine=engine, stat=stat, null=null)
