"""Is the two-slope failure a grid (misspecification) effect or a finite-sample effect? Exact expected-likelihood check.

Exploratory, written after twoslope_calibration.py failed. For one record design (3-year daily record with outages,
intercept + 2 harmonics, trend tested; seed 913 of twoslope_diagnose.gen), and each noise:
  - the expected REML log-likelihood (with the trend column) of every candidate noise model the engine considers
    (single power laws and the two-slope family, each with its nugget grid), under the true noise covariance;
  - the best candidate (the "pseudo-true" model: where the fit goes with unlimited data of this design);
  - the SE ratio at that candidate: true SD of its GLS trend estimate over the SE it reports (both exact).
With an infinitely long record of this design, a misspecified grid can only matter through this ratio. A ratio near
1 means the grid is not the problem and the failure must come from estimating the noise from one finite record.
Usage: python twoslope_pseudotrue.py
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fgta_wq.covariance import BETA_GRID_DEFAULT, M_DEFAULT, acf_row, acf_row_spectrum, lag_matrix  # noqa: E402
from twoslope_engine import TWO_SLOPE_SHAPES  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402
from fgta_wq.engine import ETA_GRID_DEFAULT, contrast_basis  # noqa: E402
from twoslope_diagnose import SPECS, gen, spectrum  # noqa: E402

NOISES = ["pl10", "ts_typical", "ts_flat", "ts_offgrid", "ts_steep", "steep0", "smooth", "pl15"]


def main():
    print(__doc__.split("Usage:")[0].rstrip())
    t, _, _, _ = gen("ts_steep", 913, 3.0)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    U0 = contrast_basis(X0)
    m0 = U0.shape[1]
    A = U0.T @ trend_column(t)
    lags = lag_matrix(t)
    etas = ETA_GRID_DEFAULT
    cands = [("pl", b) for b in BETA_GRID_DEFAULT] + [("bpl", sp[1]) for sp in TWO_SLOPE_SHAPES]
    eig = []
    for kind, p in cands:                                     # eigenpairs of every candidate, once
        K = acf_row(p, M_DEFAULT)[lags] if kind == "pl" else acf_row_spectrum("bpl", p, M_DEFAULT)[lags]
        C = U0.T @ K @ U0
        C = 0.5 * (C + C.T)
        lam, V = np.linalg.eigh(C / (np.trace(C) / m0))
        eig.append((np.maximum(lam, 1e-12), V.astype(np.float32)))
    print(f"\n{t.size} dates, {m0} contrasts, {len(cands)} candidate shapes x {etas.size} nuggets")
    print(f"{'noise':11s} {'truth':>22s} | {'pseudo-true model':>26s} {'nugget':>6s} | {'SE ratio':>8s} | "
          f"{'best single slope':>17s} {'SE ratio':>8s}")
    for noise in NOISES:
        kind, par, white = SPECS[noise]
        acf = np.fft.irfft(spectrum(noise), n=M_DEFAULT) / M_DEFAULT
        Sig = (1 - white) * acf[lags] / acf[0] + white * np.eye(t.size)
        Ct = U0.T @ Sig @ U0
        res = []
        for (ck, cp), (lam, V) in zip(cands, eig):
            V = V.astype(float)
            d = np.einsum("ij,ij->j", V, Ct @ V)              # diag(V' Ct V)
            b = V.T @ A
            Wm = 1.0 / (lam[:, None] + etas[None, :])         # (m0, ne)
            G = (b[:, None] ** 2 * Wm).sum(axis=0)            # A' R^-1 A
            Um = V @ (b[:, None] * Wm)                        # R^-1 A per nugget
            q = np.einsum("ie,ie->e", Um, Ct @ Um)            # A' R^-1 Ct R^-1 A
            erss = (d[:, None] * Wm).sum(axis=0) - q / G
            s2 = erss / (m0 - 1)
            ell = -0.5 * (-np.log(Wm).sum(axis=0) + np.log(G) + (m0 - 1) * np.log(s2))
            ratio = np.sqrt(q / G / s2)                       # true SD / reported SE of the GLS trend
            e = int(np.argmax(ell))
            res.append((ell[e], ck, cp, etas[e], ratio[e]))
        best = max(res, key=lambda r: r[0])
        bpl_ = max((r for r in res if r[1] == "pl"), key=lambda r: r[0])
        tr = f"{kind}{par}"
        md = f"bpl{best[2]}" if best[1] == "bpl" else f"pl({best[2]:.2f})"
        print(f"{noise:11s} {tr:>22s} | {md:>26s} {best[3] / (1 + best[3]):6.2f} | {best[4]:8.3f} | "
              f"{'pl(%.2f)' % bpl_[2]:>17s} {bpl_[4]:8.3f}", flush=True)


if __name__ == "__main__":
    main()
