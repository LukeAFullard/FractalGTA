"""Test 4: Before/after STP regime-flip joint 3-df F-test (Sec 2.3C, Gate 2 row 3).
Scenarios (20-yr monthly, beta=0.9 noise, 25% nugget, t0 = midpoint):
  null      : no step, no flip
  doc       : -0.5 SD step + 0.45 flip on both storage slopes (document's gate)
  steponly  : -0.5 SD step, no flip
  drift     : no intervention at t0; C-storage slopes drift linearly over the 20 yr (-0.4 -> +0.05)
  driftbeta : as drift but slope drift on S_slow only (slowly varying, low-frequency)
Compares 1-df step t-test vs joint 3-df Wald F (both full-sample REML-GLS)."""
import numpy as np, sys
from scipy import stats
from common import simulate_daily, monthly_mask, design, REML, M
from glsmw import ewma, BETA_COARSE

_R = {}
def Rcov(beta):
    if beta not in _R:
        S = np.zeros(M // 2 + 1); f = np.fft.rfftfreq(M); S[1:] = f[1:] ** (-beta)
        _R[beta] = np.fft.irfft(S, n=M)
    return _R[beta]

def gls(t, y, X, beta, eta):
    lag = np.abs(t[:, None] - t[None, :])
    K = Rcov(beta)[lag]; K = K / np.mean(np.diag(K))
    from common import contrast_basis
    U = contrast_basis(X); sc = np.trace(U.T @ K @ U) / U.shape[1]
    Sig = K / sc + eta * np.eye(t.size)
    L = np.linalg.cholesky(Sig)
    Xw = np.linalg.solve(L, X); yw = np.linalg.solve(L, y)
    b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    df = t.size - X.shape[1]
    s2 = np.sum((yw - Xw @ b) ** 2) / df
    V = np.linalg.inv(Xw.T @ Xw)
    return b, V, s2, df

def gen(scn, seed, YRS=20, BURN=5):
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25); off = int(BURN * 365.25)
    lq = simulate_daily(0.9, nd, rng)
    t = monthly_mask(YRS, rng) + off
    S = ewma(lq, 1095)[t]; W = (lq - ewma(lq, 1095))[t]
    W = ewma(lq - ewma(lq, 1095), 7)[t]
    S = (S - S.mean()) / S.std(); W = (W - W.mean()) / W.std()
    noise = simulate_daily(0.9, nd, rng)[t]
    sd = noise.std()
    y = noise + rng.normal(0, np.sqrt(sd**2 / 3), t.size)   # 25% nugget
    sd = y.std()
    I = (t >= np.median(t)).astype(float)
    frac = (t - t.min()) / (t.max() - t.min())
    gF = gS = -0.4
    if scn in ("drift",):
        gSv = -0.4 + 0.45 * frac; gFv = -0.4 + 0.45 * frac
    elif scn == "driftbeta":
        gSv = -0.4 + 0.45 * frac; gFv = np.full_like(frac, gF)
    else:
        gSv = np.full_like(frac, gS); gFv = np.full_like(frac, gF)
    y = y + sd * (gFv * W + gSv * S)
    if scn in ("doc", "steponly"):
        y = y - 0.5 * sd * I
    if scn == "doc":
        y = y + sd * 0.45 * I * (S + W)
    if scn == "flipS":
        y = y + sd * 0.45 * I * S
    if scn == "flipF":
        y = y + sd * 0.45 * I * W
    return t, y, S, W, I

def run(scn, seed):
    t, y, S, W, I = gen(scn, seed)
    H = design(t)[:, [0, 2, 3, 4, 5]]
    Xs = np.column_stack([H, W, S, I])
    Xf = np.column_stack([Xs, I * S, I * W])
    # step-only model
    r = REML(t, y, Xs, betas=BETA_COARSE); _, b, e = r.fit_free()
    bs, Vs, s2s, dfs = gls(t, y, Xs, b, e)
    p_step = 2 * stats.t.sf(abs(bs[-1] / np.sqrt(s2s * Vs[-1, -1])), dfs)
    # full model, joint 3-df Wald F on (I, I*S, I*W)
    r = REML(t, y, Xf, betas=BETA_COARSE); _, b, e = r.fit_free()
    bf, Vf, s2f, dff = gls(t, y, Xf, b, e)
    idx = [-3, -2, -1]
    d = bf[idx]; F = d @ np.linalg.solve(Vf[np.ix_(idx, idx)], d) / (3 * s2f)
    p_joint = stats.f.sf(F, 3, dff)
    return p_step, p_joint

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    scns = sys.argv[2].split(",") if len(sys.argv) > 2 else ["null", "doc", "steponly", "drift", "driftbeta", "flipS", "flipF"]
    for scn in scns:
        with ProcessPoolExecutor(4) as ex:
            res = np.array(list(ex.map(run, [scn] * n, range(n))))
        rs, rj = (res < 0.05).mean(0)
        print(f"{scn:9s}  step-only 1-df rej={rs*100:5.1f}%   joint 3-df rej={rj*100:5.1f}%   (n={n})"); sys.stdout.flush()
