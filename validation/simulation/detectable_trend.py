"""Does the minimum detectable trend (MDT) that a record reports for itself match the power the test
really has, and are the equivalence ("no change larger than m") statements calibrated?

Exact ground truth from null records. `signal_test` refits with the trend column in the REML model, so adding a
trend theta to a record shifts its estimate by exactly theta and changes nothing else (SE, beta posterior,
bootstrap critical value). For every null record we therefore know the ACTUAL outcome of the test had the record
carried any trend: reject iff |t_obs + theta / se_obs| > c. Averaging that over records gives the true power curve
of the test for the DGP. Each record's own prediction, `SignalTest.power` / `mdt`, uses only its bootstrap
replicates. (Check in the module: estimate shift = theta to 1e-16, null replicates unchanged to 1e-13.)

Sizes are linear trends in SD of y over the record (as in trend_calibration.py: "1 SD" = a change of one SD of y
from start to end). DGPs from trend_calibration.py (25 yr of monthly grabs with gaps), plus the first 10 yr only.
Two predictions are compared:
  h1     the test's own null replicates (noise parameters at the REML fit), i.e. SignalTest.power / mdt
  post   replicates with (beta, eta, sigma2) drawn from the posterior of the fit (judged against the same critical
         value), which averages over the uncertainty in beta
Equivalence (TOST at 5%, from the 90% bootstrap-t interval): share of records that claim "no trend larger than m"
when the true trend is 0, and when it is exactly +m or -m (must be <= 5%: a false equivalence claim).
Usage: python detectable_trend.py [records] [B]     (set CACHE=DIR to make a run resumable; NWORK workers)
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import numpy as np

import fgta_wq as fw
from fgta_wq.design import trend_column

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trend_calibration import gen  # noqa: E402

CACHE = os.path.join(os.environ["CACHE"], "detectable_trend") if os.environ.get("CACHE") else None
S = np.round(np.arange(0, 12.0001, 0.05), 3)        # trend sizes, SD of y over the record
SCEN = {
    "beta 0.5": ("pure_b05", None),
    "beta 1.0": ("pure_b10", None),
    "beta 1.5": ("pure_b15", None),
    "beta 1.0, first 10 yr": ("pure_b10", 10),
    "heavy-tailed nugget": ("heavy_nugget", None),
    "storage_mod": ("storage_mod", None),
    "two-pool OU (misspecified)": ("ou2", None),
}


def trial(args):
    name, seed, B = args
    key = "".join(ch if ch.isalnum() else "_" for ch in name)
    f_c = os.path.join(CACHE, f"{key}_{seed}_{B}.npz") if CACHE else None
    if f_c and os.path.exists(f_c):
        return dict(np.load(f_c))
    dgp, yrs = SCEN[name]
    t, y, X0, _ = gen(dgp, seed, 0.0)
    if yrs:
        m = t < t.min() + yrs * 365.25
        t, y, X0 = t[m], y[m], X0[m]
    x1 = trend_column(t)                                   # years
    L = (t.max() - t.min()) / 365.25
    sd = y.std()
    eng = fw.FractalEngine(t, y, X0, x1[:, None])
    rng = np.random.default_rng(seed + 1)
    r = fw.signal_test(t, y, X0, x1, B=B, rng=rng, engine=eng)
    c = r.critical(0.05)
    unit = sd / L                                          # coefficient per yr of a 1-SD-over-record trend
    rp = eng.refit_tstats(eng.simulate_posterior(B, rng, use_X1=True, theta=np.zeros(1)))
    tp, sp = rp[:, 2], rp[:, 1]
    th = S * unit
    pred_post = np.mean(np.abs(tp[None, :] + th[:, None] / sp[None, :]) > c, axis=1)
    up = np.sort(sp * (c - tp)); dn = np.sort(sp * (c + tp)); k = int(np.ceil(0.8 * B)) - 1
    lo90, hi90 = r.ci(0.90)
    out = dict(t=r.t, se=r.se / unit, est=r.estimate / unit, c=c, lo90=lo90 / unit, hi90=hi90 / unit,
               mdt_h1=r.mdt(0.8) / unit, mdt_post=max(up[k], dn[k]) / unit, beta=r.fit_h1.beta,
               pred_h1=r.power(th), pred_post=pred_post)
    out = {k_: np.asarray(v, float) for k_, v in out.items()}
    if f_c:
        np.savez(f_c, **out)
    return out


def first_cross(curve, level):
    """Smallest size from which the curve stays >= level."""
    bad = np.where(curve < level)[0]
    j = 0 if bad.size == 0 else bad[-1] + 1
    return S[j] if j < S.size else np.inf


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    print(f"# {NTR} null records per scenario; B = {B}; trend sizes in SD of y over the record; alpha = 0.05")
    print("# true power: actual test outcomes with the trend added (exact). pred: mean of the records' own predictions")
    hdr = (f"{'scenario':27s} {'true MDT80':>10s} {'record MDT80: median [10%, 90%]':>32s} {'>= true':>7s} "
           f"{'post median':>11s} | {'at true power 0.2 / 0.5 / 0.8: mean predicted h1 ; post':>56s} | "
           f"{'pow 1SD':>7s} {'equiv m=true MDT80: at 0 ; at +-m':>34s} {'med beta':>8s}")
    print(hdr)
    for sc in SCEN:
        jobs = [(sc, 10007 * i + 11, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = list(ex.map(trial, jobs))
        g = lambda k: np.array([r[k] for r in R])
        tt, se, c = g("t"), g("se"), g("c")
        true = np.mean(np.abs(tt[:, None] + S[None, :] / se[:, None]) > c[:, None], axis=0)
        ph1, ppo = g("pred_h1").mean(0), g("pred_post").mean(0)
        m80 = first_cross(true, 0.8)
        md, mp = g("mdt_h1"), g("mdt_post")
        cells = []
        for lev in (0.2, 0.5, 0.8):
            j = int(np.argmin(np.abs(S - first_cross(true, lev))))
            cells.append(f"{ph1[j]:.2f};{ppo[j]:.2f}")
        p1 = true[int(np.argmin(np.abs(S - 1.0)))]
        lo, hi = g("lo90"), g("hi90")
        mm = m80
        eq0 = np.mean((lo > -mm) & (hi < mm))
        eq_b = max(np.mean((lo + mm > -mm) & (hi + mm < mm)), np.mean((lo - mm > -mm) & (hi - mm < mm)))
        print(f"{sc:27s} {m80:10.2f} {np.median(md):12.2f} [{np.quantile(md, 0.1):5.2f}, {np.quantile(md, 0.9):5.2f}]"
              f"{'':9s} {np.mean(md >= m80):7.2f} {np.median(mp):11.2f} | "
              f"{'   /   '.join(cells):>56s} | {p1:7.3f} {f'{eq0:.2f} ; {eq_b:.3f}':>34s} {np.median(g('beta')):8.2f}",
              flush=True)
