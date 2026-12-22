"""Frozen copy of fgta_wq.bands with the flow-dependent noise variance (flow_variance=True) tested under
validation/usgs/LOAD_BANDS_PROTOCOL.md and not adopted. Kept so that load_bands_sim.py and validation/usgs/load_bands.py
reproduce their results; the package keeps the bands without that option.

Uncertainty bands for the daily decomposition, daily concentration and loads.

`decompose` gives point estimates: GLS coefficients and the kriged (BLUP) 1/f residual. Here the same model is
turned into JOINT posterior draws of everything on a daily grid, by conditional simulation:

  1. noise parameters (beta, nugget ratio eta) drawn from the REML grid posterior, and sigma^2 from its scaled
     inverse-chi^2 posterior given (beta, eta) (theta="posterior"; theta="plugin" fixes all three at the optimum);
  2. for each draw, an unconditional daily 1/f^beta series f* (exact model covariance, FFT on the M grid) and
     nugget e* at the sample days, giving fake data y* = f*(t) + e* with zero mean;
  3. the draw is   estimate(y) + [truth* - estimate(y*)],   where "estimate" is the same linear operator for
     (GLS coefficients, kriged daily residual, its slow band) and truth* = (0, f*, slow band of f*). Under a flat
     prior on the coefficients this is an exact draw from their joint posterior given (beta, eta, sigma^2),
     coefficient uncertainty included (universal kriging).

Every quantity is a function of the same draws, so bands are coherent: daily components, daily concentration
(latent, without the grab-scale nugget), trend + slow fractal, daily loads Q x C, annual (water-year) loads and
mean concentrations.

Loads: with y = log_base(concentration), the daily load is load_factor * Q * log_base**c(d). c(d) is the latent daily
concentration, so the nugget is treated as measurement / grab-scale error and left out. nugget_in_load=True instead
treats it as real within-day variability and multiplies by its lognormal mean, exp(0.5 (ln base)^2 sigma^2 eta).
On USGS data REML usually puts the nugget near zero, so the choice rarely matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from fgta_wq.covariance import acf_row, acf_row_band, lag_matrix
from fgta_wq.design import harmonics, trend_column
from fgta_wq.engine import FractalEngine, FitResult

PROBS = (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
GAMMA_GRID_DEFAULT = tuple(np.round(np.arange(-1.5, 1.5001, 0.25), 2))


def _q(x, axis=-1):
    return np.quantile(x, PROBS, axis=axis)


@dataclass
class DecompositionBands:
    day: np.ndarray                       # daily grid (integer days)
    probs: tuple                          # quantile levels of the band arrays
    bands: dict                           # name -> (len(probs), n_days) quantiles over draws
    mean: dict                            # name -> (n_days,) posterior mean
    coef: dict                            # block -> (median, 2.5%, 97.5%) of the coefficients, (k, 3)
    annual: dict | None                   # water-year table: 'year', 'n_days', then name -> (len(probs), n_years)
    fit: FitResult
    n_draws: int
    theta_draws: np.ndarray               # (B, 3) beta, eta, sigma2 of each draw; (B, 4) with gamma if flow_variance
    draws: dict | None = field(default=None)   # name -> (n_days, B) float32, if keep_draws
    fn: dict | None = field(default=None)      # flow-normalised flux / concentration by water year and their change

    def band(self, name: str, level: float = 0.9):
        """(lower, upper) of the central `level` band of a daily quantity."""
        a = (1 - level) / 2
        lo, hi = self.probs.index(round(a, 3)), self.probs.index(round(1 - a, 3))
        return self.bands[name][lo], self.bands[name][hi]

    def table(self) -> str:
        if self.annual is None:
            return "no annual table (pass q for loads)"
        i5, i50, i95 = self.probs.index(0.05), self.probs.index(0.5), self.probs.index(0.95)
        L = ["water year  days   load median [90% band]            mean conc median [90% band]"]
        for j, yr in enumerate(self.annual["year"]):
            ld, mc = self.annual["load"][:, j], self.annual["conc_mean"][:, j]
            L.append(f"{yr:10d} {self.annual['n_days'][j]:5d}   {ld[i50]:11.4g} [{ld[i5]:.4g}, {ld[i95]:.4g}]"
                     f"     {mc[i50]:.4g} [{mc[i5]:.4g}, {mc[i95]:.4g}]")
        return "\n".join(L)

    def fn_table(self) -> str:
        """Flow-normalised flux and concentration by water year, and the flow-normalised change."""
        if self.fn is None:
            return "no flow normalisation (pass flow_normalise=...)"
        F = self.fn
        i5, i50, i95 = self.probs.index(0.05), self.probs.index(0.5), self.probs.index(0.95)
        L = ["water year   FN flux median [90% band]            FN conc median [90% band]"]
        for j, yr in enumerate(F["year"]):
            a, c = F["flux"][:, j], F["conc"][:, j]
            L.append(f"{yr:10d}   {a[i50]:11.4g} [{a[i5]:.4g}, {a[i95]:.4g}]     {c[i50]:.4g} [{c[i5]:.4g}, {c[i95]:.4g}]")
        for k, lab in (("flux", "FN flux"), ("conc", "FN concentration")):
            ch, pd_ = F[f"{k}_change_pct"], F[f"{k}_change_per_decade_pct"]
            L.append(f"{lab} change {F['year'][0]}-{F['year'][-1]} (trend + C-Q drift, slow 1/f wander excluded): "
                     f"{ch[i50]:+.1f}% [90%: {ch[i5]:+.1f}, {ch[i95]:+.1f}] = {pd_[i50]:+.1f}%/decade "
                     f"[{pd_[i5]:+.1f}, {pd_[i95]:+.1f}]; P(decrease) = {F[f'p_{k}_decrease']:.2f}")
            if F.get("window"):
                cq, qq = F[f"{k}_cq_change_pct"], F[f"{k}_q_change_pct"]
                L.append(f"  of which C-Q part (stationary FN): {cq[i50]:+.1f}% [{cq[i5]:+.1f}, {cq[i95]:+.1f}]; "
                         f"flow-regime part ({2 * F['window'] + 1}-yr window): {qq[i50]:+.1f}% "
                         f"[{qq[i5]:+.1f}, {qq[i95]:+.1f}]")
        return "\n".join(L)


def _water_years(day, epoch):
    d = np.datetime64(epoch, "D") + day.astype("timedelta64[D]")
    yr = d.astype("datetime64[Y]").astype(int) + 1970
    mo = d.astype("datetime64[M]").astype(int) % 12 + 1
    return yr + (mo >= 10)


def _fn_window_years(y, w, y_min, y_max):
    """EGRET's generalised-FN window: water years y-w..y+w, shifted to keep 2w+1 years at the ends of the record."""
    lo, hi = y - w, y + w
    lo, hi = np.where(lo < y_min, y_min, lo), np.where(lo < y_min, y_min + 2 * w, hi)
    lo, hi = np.where(hi > y_max, y_max - 2 * w, lo), np.where(hi > y_max, y_max, hi)
    return np.maximum(lo, y_min), np.minimum(hi, y_max)


def decompose_bands(t_days, y, blocks: dict | None = None, daily: dict | None = None, B: int = 200, rng=None,
                    n_harmonics: int = 2, trend: bool = True, slow_cutoff_days: float = 365.25,
                    theta: str = "posterior", q=None, log_base: float | None = 10.0, load_factor: float = 1.0,
                    nugget_in_load: bool = False, epoch: str = "1970-01-01", keep_draws: bool = False,
                    chunk: int = 25, flow_normalise: tuple = (), block_names: dict | None = None,
                    fn_window: int | None = None, flow_variance: bool = False,
                    gamma_grid=GAMMA_GRID_DEFAULT, **engine_kw) -> DecompositionBands:
    """Posterior bands for the daily decomposition (same model and components as `decompose`) and for loads.

    blocks : name -> (n, k) covariates at the sample times (as in `decompose`).
    daily  : {"day": consecutive integer days covering all sample days, name: (n_days, k) for every block}.
    q      : optional daily discharge on `daily["day"]` -> daily and water-year loads.
    log_base : base of the log scale of y (10 for log10 concentrations; None if y is in natural units).
    theta  : "posterior" (integrate over beta, eta, sigma^2) or "plugin" (fix them at the REML optimum).
    flow_normalise : block names (e.g. ("flow", "sponge")) to flow-normalise, WRTDS-style: on each day those blocks
             take, in turn, their values on the same calendar day of every year of the daily grid (with that day's Q),
             and flux / concentration are averaged over them. Everything else (season, trend, other blocks, the slow
             1/f part) stays at the actual day; a "logQ*time" column (named in block_names) keeps the actual time, so
             a drifting C-Q slope counts as change. The fast 1/f part enters through its lognormal mean. Needs q and
             block_names (e.g. {"flow": feats["flow_names"], "sponge": feats["sponge_names"]}).
             Result in .fn: FN flux and concentration by water year (slow 1/f included, like WRTDS FNFlux), and the
             change between the first and last full water years of the smooth FN series (trend + C-Q drift only).
    fn_window : None (stationary FN: every year of the grid) or EGRET's windowSide w: generalised flow normalisation,
             where water year Y uses the flows of water years Y-w..Y+w only (a 2w+1-year window, shifted to keep its
             full width at the ends of the grid). Use it when the flow regime itself changes. The FN series and the
             change then include the effect of the changing flow distribution; .fn also gives the split of the
             change into a C-Q part (the stationary-FN change: EGRET's CQTC) and a flow part (total / C-Q ratio:
             EGRET's QTC, multiplicative here).
    flow_variance : noise variance that grows with flow. The noise sigma^2 (K_beta + eta I) becomes
             sigma^2 S (K_beta + eta I) S with S = diag(exp(gamma x / 2)), x = log q standardised over the sample days
             (mean 0, SD 1), so exp(gamma) is the variance ratio between one SD above mean flow and mean flow. gamma
             has a uniform prior on gamma_grid and is integrated over with beta and eta (one REML engine per gamma,
             on rows divided by S, with K_beta normalised as at gamma = 0). On the daily grid x is clamped to its range
             over the sample days. The 1/f part and the nugget on day d are scaled by exp(gamma x_d / 2); so are
             fractal_slow and fractal_fast. Needs q; not combined with flow_normalise. Use nugget_in_load=True with
             it when the grab-scale scatter is real concentration variation.

    Components (daily): level, seasonal, each block, trend, fractal_slow, fractal_fast, plus "slow" = trend +
    fractal_slow and "conc" = the latent daily log concentration; with q also "load". Regression components are
    centred on the sample-time means of their covariates (as in `decompose`); the fractal components are centred on
    their sample-time means, with the offset moved into level (the 1/f mean is not identifiable apart from it).
    """
    rng = np.random.default_rng(rng)
    if engine_kw.get("noise", "powerlaw") != "powerlaw" or engine_kw.get("extra_shapes"):
        raise ValueError("decompose_bands supports the power-law noise family only")
    if daily is None:
        raise ValueError("daily={'day': ..., block: ...} is required: bands are computed on a daily grid")
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    n = t.size
    blocks = dict(blocks or {})
    dd = np.asarray(daily["day"]).astype(np.int64)
    nd = dd.size
    if np.any(np.diff(dd) != 1):
        raise ValueError("daily['day'] must be consecutive integer days")
    pos = np.rint(t).astype(np.int64) - dd[0]
    if pos.min() < 0 or pos.max() >= nd:
        raise ValueError("every sample day must lie inside daily['day']")

    # design at the samples (X) and on the daily grid (Xd), same columns
    cols, dcols, slices = [np.ones((n, 1))], [np.ones((nd, 1))], {}
    j = 1

    def add(name, M, Md):
        nonlocal j
        M = np.atleast_2d(np.asarray(M, float).T).T
        Md = np.atleast_2d(np.asarray(Md, float).T).T
        cols.append(M); dcols.append(Md); slices[name] = slice(j, j + M.shape[1]); j += M.shape[1]

    if n_harmonics:
        add("seasonal", harmonics(t, n_harmonics), harmonics(dd, n_harmonics))
    for name, M in blocks.items():
        if name not in daily:
            raise ValueError(f"daily[{name!r}] missing")
        add(name, M, daily[name])
    if trend:
        add("trend", trend_column(t), (dd - t.mean()) / 365.25)
    X, Xd = np.column_stack(cols), np.column_stack(dcols)
    p = X.shape[1]
    centers = {nm: (X[:, sl].mean(axis=0) if nm != "trend" else np.zeros(sl.stop - sl.start))
               for nm, sl in slices.items()}

    if engine_kw.get("support") is not None:
        raise ValueError("observations that are means over days (support) are not supported here")
    if theta not in ("posterior", "plugin"):
        raise ValueError("theta must be 'posterior' or 'plugin'")
    if flow_variance:
        if q is None:
            raise ValueError("flow_variance needs the daily discharge q")
        if flow_normalise:
            raise ValueError("flow_variance is not combined with flow_normalise")
        lqd = np.log(np.asarray(q, float))
        mu_x, sd_x = lqd[pos].mean(), lqd[pos].std() + 1e-12
        xv = (lqd[pos] - mu_x) / sd_x                                   # standardised log Q at the samples
        xvd = np.clip((lqd - mu_x) / sd_x, xv.min(), xv.max())         # on the daily grid, clamped to their range
        gammas = np.asarray(gamma_grid, float)
    else:
        xv, xvd, gammas = np.zeros(n), np.zeros(nd), np.zeros(1)
    ng = gammas.size
    logdet_XX = np.linalg.slogdet(X.T @ X)[1]
    lls, s2s, fits, lws = [], [], [], []
    for g in gammas:
        sv = np.exp(g * xv / 2)
        Xg = X / sv[:, None]
        eng = FractalEngine(t, y / sv, Xg, None, **engine_kw)
        if not fits:
            sc0 = np.asarray(eng.sc, float)
        else:                                       # K_beta normalised once (as at gamma = 0) for every gamma
            eng.lam *= (np.asarray(eng.sc, float) / sc0)[:, None]
            eng.sc = list(sc0)
        fits.append(eng.fit(False))
        ll_g, _, _, s2_g = eng.loglik_grid(eng._rotate(eng.z[:, None]), False)
        # REML of the original data: Jacobian of the row scaling and the change of contrast basis
        corr = -0.5 * g * xv.sum() + 0.5 * logdet_XX - 0.5 * np.linalg.slogdet(Xg.T @ Xg)[1]
        lls.append(ll_g[..., 0] + corr)
        s2s.append(s2_g)
        if ng == 1:
            lws.append(eng.posterior_weights(ll_g)[..., 0])
        else:
            lws.append(lls[-1] + eng.log_w_eta[None, :] + eng.log_w_shape[:, None])
        M, df = eng.M, eng.m0
        # the conditional simulation below needs only the grid values: free the engine's eigenvectors before the
        # (days x samples) matrices are built, so the two are never held together
        betas_, etas_ = eng.betas, eng.etas
        del eng
    sc_ = list(sc0)
    nb, ne = lls[0].shape
    if nd >= M // 2:
        raise ValueError(f"daily grid of {nd} d exceeds half the outer scale M={M}")
    g_best = int(np.argmax([l.max() for l in lls]))
    fit = fits[g_best]
    if ng == 1:
        w = lws[0].ravel()
    else:
        lw = np.stack(lws)
        w = np.exp(lw - lw.max()).ravel()
    if theta == "posterior":
        picks = rng.choice(ng * nb * ne, size=B, p=w / w.sum())
    else:
        picks = np.full(B, g_best * nb * ne + fit.bi * ne + fit.ei)

    f = np.fft.rfftfreq(M, d=1.0)
    slow_mask = (f <= 1.0 / slow_cutoff_days)
    lag_tt, lag_dt = lag_matrix(t), lag_matrix(dd, t)
    names = ["level"] + list(slices) + ["fractal_slow", "fractal_fast", "slow", "conc"] + (["load"] if q is not None else [])
    store = {nm: np.empty((nd, B), np.float32) for nm in names}
    coefs = np.empty((B, p))
    thetas = np.empty((B, 4 if flow_variance else 3))
    qd = None if q is None else np.asarray(q, float)
    lb = None if log_base is None else np.log(log_base)

    if flow_normalise:
        if qd is None or lb is None:
            raise ValueError("flow normalisation needs q and a log scale (log_base)")
        fn_cols = np.zeros(p, bool)
        drift_col = lq_col = None
        for nm in flow_normalise:
            sl = slices[nm]
            fn_cols[sl] = True
            nms = (block_names or {}).get(nm)
            if nms is None or len(nms) != sl.stop - sl.start:
                raise ValueError(f"block_names[{nm!r}] (one name per column) is needed for flow normalisation")
            if "logQ*time" in nms:
                drift_col, lq_col = sl.start + nms.index("logQ*time"), sl.start + nms.index("logQ")
        dts = np.datetime64(epoch, "D") + dd.astype("timedelta64[D]")
        mo = dts.astype("datetime64[M]").astype(int) % 12 + 1
        dom = (dts - dts.astype("datetime64[M]").astype("datetime64[D]")).astype(int) + 1
        key = mo * 100 + np.where((mo == 2) & (dom == 29), 28, dom)
        groups = [np.flatnonzero(key == k) for k in np.unique(key)]
        Kmax = max(len(g_) for g_ in groups)
        G = np.zeros((len(groups), Kmax), np.int64)               # padded calendar-day groups (n_keys, Kmax)
        Gm = np.zeros((len(groups), Kmax), bool)
        for i_, g_ in enumerate(groups):
            G[i_, :len(g_)], Gm[i_, :len(g_)] = g_, True
        Gcnt = Gm.sum(axis=1)
        tt_d = (dd - t.mean()) / 365.25
        fn_keys = ("flux", "flux_s", "conc", "conc_s")
        fn_store = {k: np.empty((nd, B), np.float32) for k in fn_keys}
        if fn_window:
            wyd = _water_years(dd, epoch)
            lo, hi = _fn_window_years(wyd[G], int(fn_window), wyd.min(), wyd.max())          # (nk, K) per target
            ws = wyd[G]
            Wm = (Gm[:, None, :] & Gm[:, :, None] & (ws[:, None, :] >= lo[:, :, None])
                  & (ws[:, None, :] <= hi[:, :, None]))                                     # (nk, target, source)
            Wcnt = np.maximum(Wm.sum(axis=2), 1)
            Wq = Wm * (qd[G] * Gm)[:, None, :]
            fn_store.update({k + "_st": np.empty((nd, B), np.float32) for k in fn_keys})

    col = 0
    for pk in np.unique(picks):
        m_all = int(np.sum(picks == pk))
        gi, rem = divmod(int(pk), nb * ne)
        bi, ei = divmod(rem, ne)
        beta, sc, eta, gam = betas_[bi], sc_[bi], etas_[ei], gammas[gi]
        s2hat = s2s[gi][bi, ei, 0]
        sv, sd_d = np.exp(gam * xv / 2), np.exp(gam * xvd / 2)     # noise scale at the samples, on the daily grid
        Xg, yg = X / sv[:, None], y / sv                             # rows divided by S: noise K + eta I
        K = acf_row(beta, M)[lag_tt] / sc
        cf = cho_factor(K + (eta + 1e-9) * np.eye(n))
        SiX = cho_solve(cf, Xg)
        A = np.linalg.inv(Xg.T @ SiX)
        Kd = acf_row(beta, M)[lag_dt] / sc
        Kds = acf_row_band(beta, 1.0 / slow_cutoff_days, M)[lag_dt] / sc

        def est(Y):
            b = A @ (SiX.T @ Y)
            alpha = cho_solve(cf, Y - Xg @ b)
            return b, Kd @ alpha, Kds @ alpha

        b0, F0, Fs0 = est(yg[:, None])
        S = np.zeros_like(f)
        S[1:] = f[1:] ** (-beta)
        amp = np.sqrt(S / 2.0)
        done = 0
        while done < m_all:
            m = min(chunk, m_all - done)
            sig2 = np.full(m, s2hat) if theta == "plugin" else df * s2hat / rng.chisquare(df, m)
            z = (rng.standard_normal((m, f.size)) + 1j * rng.standard_normal((m, f.size))) * amp
            z[:, 0] = 0.0
            xf = np.fft.irfft(z, n=M, axis=1) * np.sqrt(M)
            xs = np.fft.irfft(z * slow_mask, n=M, axis=1) * np.sqrt(M)
            s0 = rng.integers(0, M - nd, m)
            idx = s0[:, None] + np.arange(nd)[None, :]
            scale = np.sqrt(sig2 / sc)[:, None]
            xf = np.take_along_axis(xf, idx, axis=1) * scale          # (m, nd) truth*: full 1/f on the daily grid
            xs = np.take_along_axis(xs, idx, axis=1) * scale          # its slow band
            Ys = xf[:, pos].T + np.sqrt(sig2 * eta)[None, :] * rng.standard_normal((n, m))
            bs, Fs_, Fss = est(Ys)
            bdraw = b0 - bs                                           # (p, m)
            fdraw = (F0 - Fs_ + xf.T) * sd_d[:, None]                 # (nd, m)
            fsdraw = (Fs0 - Fss + xs.T) * sd_d[:, None]
            ffdraw = fdraw - fsdraw
            ms, mf = fsdraw[pos].mean(axis=0), ffdraw[pos].mean(axis=0)
            sl_ = slice(col, col + m)
            level = bdraw[0] + ms + mf
            for nm, sl in slices.items():
                level = level + centers[nm] @ bdraw[sl]
                store[nm][:, sl_] = (Xd[:, sl] - centers[nm]) @ bdraw[sl]
            store["level"][:, sl_] = level[None, :]
            store["fractal_slow"][:, sl_] = fsdraw - ms
            store["fractal_fast"][:, sl_] = ffdraw - mf
            if "trend" in slices:
                store["slow"][:, sl_] = store["trend"][:, sl_] + store["fractal_slow"][:, sl_]
            else:
                store["slow"][:, sl_] = store["fractal_slow"][:, sl_]
            conc = Xd @ bdraw + fdraw
            store["conc"][:, sl_] = conc
            if qd is not None:
                cn = np.exp(lb * conc) if lb is not None else conc
                if nugget_in_load and lb is not None and flow_variance:
                    cn = cn * np.exp(0.5 * lb ** 2 * np.outer(sd_d ** 2, sig2 * eta))
                elif nugget_in_load and lb is not None:
                    cn = cn * np.exp(0.5 * lb ** 2 * sig2 * eta)[None, :]
                store["load"][:, sl_] = load_factor * qd[:, None] * cn
            if flow_normalise:
                vfast = (acf_row(beta, M)[0] - acf_row_band(beta, 1.0 / slow_cutoff_days, M)[0]) / sc
                ffac = 0.5 * lb ** 2 * sig2 * (vfast + (eta if nugget_in_load else 0.0))          # (m,)
                base_c = Xd[:, ~fn_cols] @ bdraw[~fn_cols]                                   # (nd, m)
                U = Xd[:, fn_cols] @ bdraw[fn_cols]                                          # flow part at the source day
                if drift_col is not None:
                    V = Xd[:, lq_col][:, None] * bdraw[drift_col][None, :]
                    U = U - V * tt_d[:, None]                                                 # move drift to target time
                else:
                    V = np.zeros_like(U)
                # all calendar days at once: E[key, target, source, draw]
                Ug, Vg, Tg = U[G], V[G], tt_d[G]                                     # (nk, K, m), (nk, K)
                E = np.exp(lb * (Ug[:, None, :, :] + Vg[:, None, :, :] * Tg[:, :, None, None]))
                E *= Gm[:, None, :, None]
                fc = E.sum(axis=2) / Gcnt[:, None, None]                             # (nk, K, m) per target
                fq = np.einsum("ktsm,ks->ktm", E, qd[G] * Gm) / Gcnt[:, None, None]
                tg = G[Gm]                                                           # target day indices
                common = np.exp(lb * base_c[tg] + ffac[None, :])
                slowf = np.exp(lb * fsdraw[tg])
                sets = [("", fq[Gm], fc[Gm])]
                if fn_window:
                    fcw = (E * Wm[..., None]).sum(axis=2) / Wcnt[..., None]
                    fqw = (E * Wq[..., None]).sum(axis=2) / Wcnt[..., None]
                    sets = [("", fqw[Gm], fcw[Gm]), ("_st", sets[0][1], sets[0][2])]
                for sfx, fq_, fc_ in sets:
                    fn_store["flux_s" + sfx][tg, sl_] = load_factor * common * fq_
                    fn_store["conc_s" + sfx][tg, sl_] = common * fc_
                    fn_store["flux" + sfx][tg, sl_] = load_factor * common * fq_ * slowf
                    fn_store["conc" + sfx][tg, sl_] = common * fc_ * slowf
            coefs[sl_] = bdraw.T
            thetas[sl_] = np.column_stack([np.full(m, beta), np.full(m, eta), sig2]
                                          + ([np.full(m, gam)] if flow_variance else []))
            col += m
            done += m

    bands = {nm: _q(v, axis=1) for nm, v in store.items()}
    mean = {nm: v.mean(axis=1) for nm, v in store.items()}
    coef = {nm: np.quantile(coefs[:, sl], [0.5, 0.025, 0.975], axis=0).T for nm, sl in slices.items()}
    annual = None
    if qd is not None:
        wy = _water_years(dd, epoch)
        yrs, cnt = np.unique(wy, return_counts=True)
        full = [(yv, c) for yv, c in zip(yrs, cnt) if c >= 365]
        conc_nat = (np.exp(lb * store["conc"]) if lb is not None else store["conc"])
        ann = {"year": np.array([yv for yv, _ in full]), "n_days": np.array([c for _, c in full]),
               "load": [], "conc_mean": [], "conc_fw": [], "q_mean": []}
        for yv, _ in full:
            s = wy == yv
            L = store["load"][s].sum(axis=0, dtype=np.float64)
            ann["load"].append(_q(L))
            ann["conc_mean"].append(_q(conc_nat[s].mean(axis=0, dtype=np.float64)))
            ann["conc_fw"].append(_q(L / (load_factor * qd[s].sum())))
            ann["q_mean"].append(qd[s].mean())
        for k in ("load", "conc_mean", "conc_fw"):
            ann[k] = np.array(ann[k]).T if ann[k] else np.zeros((len(PROBS), 0))
        ann["q_mean"] = np.array(ann["q_mean"])
        annual = ann
    fn = None
    if flow_normalise:
        wy = _water_years(dd, epoch)
        yrs, cnt = np.unique(wy, return_counts=True)
        full = [yv for yv, c in zip(yrs, cnt) if c >= 365]
        if len(full) >= 2:
            fn = {"year": np.array(full), "window": fn_window or None}
            span = full[-1] - full[0]
            yrmean = lambda key: np.array([fn_store[key][wy == yv].mean(axis=0, dtype=np.float64) for yv in full])
            for k in ("flux", "conc"):
                A, S = yrmean(k), yrmean(k + "_s")                                                         # (ny, B)
                ratio = S[-1] / S[0]
                fn[k] = _q(A, axis=1)
                fn[k + "_smooth_rel"] = _q(S / S[0][None, :], axis=1)
                fn[k + "_change_pct"] = _q(100 * (ratio - 1))
                fn[k + "_change_per_decade_pct"] = _q(100 * (ratio ** (10.0 / span) - 1))
                fn[f"p_{k}_decrease"] = float(np.mean(ratio < 1))
                if fn_window:
                    Sst = yrmean(k + "_s_st")
                    r_cq = Sst[-1] / Sst[0]
                    fn[k + "_stationary"] = _q(yrmean(k + "_st"), axis=1)
                    fn[k + "_cq_change_pct"] = _q(100 * (r_cq - 1))                    # EGRET CQTC (as a ratio)
                    fn[k + "_q_change_pct"] = _q(100 * (ratio / r_cq - 1))             # EGRET QTC (as a ratio)
                    fn[f"p_{k}_cq_decrease"] = float(np.mean(r_cq < 1))
    return DecompositionBands(dd, PROBS, bands, mean, coef, annual, fit, B, thetas,
                              store if keep_draws else None, fn)
