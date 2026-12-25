"""Study 1 of COMPETITORS_PROTOCOL.md: estimating beta from irregular samples.

Estimators:
  E1  fgta_wq REML (1/f^beta + nugget, intercept-only mean); the posterior median, as the package reports
  E2  Kirchner and Neal (2013) weighted wavelet spectrum with the Kirchner (2005) aliasing filter (Pyleoclim)
  E3  CARFIMA(1, H, 0) maximum likelihood (R package carfima), beta = 2H - 1        [carfima_fit.R]
  E4  Lomb-Scargle periodogram, slope over all frequencies (C1a of Zhang, Harman and Kirchner 2018)

Designs:
  gate  E2 alone: S1 at beta = 1, all 8 gap scenarios, 100 replicates (the reproduction gate)
  s1    the design of Zhang, Harman and Kirchner (2018): fractional noise by inverse Fourier filtering, 9,125 days,
        gaps 1 + NB(mu, lambda), beta 0..2 by 0.25, 100 replicates (E1, E2, E4)
  s2    the real sample days of the 120 head-to-head templates; daily 1/f^beta + nugget (0, 25, 50% of the sample
        variance); beta 0.25..1.5 by 0.25; one draw per template and cell (E1, E2, E4; E3 where beta < 1)

Usage:
  python beta_estimators.py gate  OUTDIR [jobs]
  python beta_estimators.py s1    OUTDIR [jobs]
  python beta_estimators.py s2    OUTDIR W_H2H [jobs]
  python -I beta_estimators.py real_prep W_SENSOR OUTDIR       residuals, reference beta, subsamples (design R)
  python beta_estimators.py real  OUTDIR [jobs]
  python beta_estimators.py score OUTDIR
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src")]
if os.environ.get("PYLEO_SHIM"):
    sys.path.insert(0, os.environ["PYLEO_SHIM"])     # a stub for pyleoclim's unused download dependency

N_DAYS = 9125
GAPS = [(mu, lam) for mu in (1, 14) for lam in (0.01, 0.1, 1, 10)]
GATE = {(1, 0.01): 0.37, (1, 0.1): 0.18, (1, 1): -0.07, (1, 10): -0.09,
        (14, 0.01): 0.59, (14, 0.1): 0.41, (14, 1): -0.38, (14, 10): -0.37}


def seed(*key) -> int:
    return zlib.crc32(" ".join(map(str, key)).encode())


# ------------------------------------------------------------------ simulation
def fourier_noise(beta: float, n: int, rng) -> np.ndarray:
    """Fractional noise by inverse Fourier filtering (band-limited at the Nyquist frequency)."""
    f = np.fft.rfftfreq(n)
    a = np.zeros_like(f)
    a[1:] = f[1:] ** (-beta / 2)
    z = (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) * a
    return np.fft.irfft(z, n)


def nb_days(n: int, mu: float, lam: float, rng) -> np.ndarray:
    """Sample days with gaps 1 + NB(mean mu, shape lambda): mean interval 1 + mu."""
    d = np.cumsum(1 + rng.negative_binomial(lam, lam / (lam + mu), size=n)) - 1
    return d[d < n]


# ------------------------------------------------------------------ estimators
def e1(t, y) -> float:
    from fgta_wq import estimate_beta
    return float(estimate_beta(np.asarray(t, float), np.asarray(y, float), np.ones((len(y), 1))).beta)


def e2(t, y) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pyleoclim.utils import spectral
        r = spectral.wwz_psd(np.asarray(y, float), np.asarray(t, float), anti_alias=True, avgs=2, nproc=1)
        return float(spectral.beta_estimation(r.psd, r.freq).beta)


def e4(t, y) -> float:
    from astropy.timeseries import LombScargle
    t = np.asarray(t, float)
    T = t.max() - t.min()
    f = np.arange(1, len(t) // 2 + 1) / T            # Fourier frequencies of the span, up to the mean Nyquist
    p = LombScargle(t, y, normalization="psd").power(f)
    ok = p > 0
    return float(-np.polyfit(np.log(f[ok]), np.log(p[ok]), 1)[0])


EST = {"E1": e1, "E2": e2, "E4": e4}

S2_BETAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
S2_NUGGETS = (0.0, 0.25, 0.5)
S2_DAYS = {}        # tid -> sample days since 1992-10-01 (filled by run_design)
LONG = 65536        # generate over 65,536 days and keep the record window, so the window has no circular wrap


def s2_series(key, rng):
    """Daily 1/f^beta noise (inverse Fourier over 65,536 days, record window kept) on the template's real sample
    days, plus a nugget that is the stated share of the sample variance."""
    _, tid, beta, nug = key.split("_")
    beta, nug = float(beta), float(nug)
    d = S2_DAYS[tid]
    y = fourier_noise(beta, LONG, rng)[d]
    y = (y - y.mean()) / y.std()
    if nug > 0:
        y = y + rng.normal(scale=np.sqrt(nug / (1 - nug)), size=y.size)
    return d.astype(float), y


def _one(job):
    out, key, est_names, design = job
    fo = out / f"{key}.json"
    if fo.exists():
        return
    rng = np.random.default_rng(seed(design, key))
    if design in ("gate", "s1"):
        _, mu, lam, beta, rep = key.split("_")
        mu, lam, beta = int(mu), float(lam), float(beta)
        y = fourier_noise(beta, N_DAYS, rng)
        d = nb_days(N_DAYS, mu, lam, rng)
        t, yy = d.astype(float), y[d]
    elif design == "s2":
        t, yy = s2_series(key, rng)
    else:
        raise ValueError(design)
    res = dict(key=key, n=int(len(t)))
    for e in est_names:
        try:
            res[e] = EST[e](t, yy)
        except Exception as ex:                       # recorded as a failure of that estimator
            res[e] = None
            res[e + "_error"] = repr(ex)[:200]
    fo.write_text(json.dumps(res))


def _init_days(days):
    S2_DAYS.update(days)


def template_days(W: Path):
    """Sample days of each head-to-head template (water years 1993-2012), counted from 1 October 1992."""
    T = pd.read_csv(W / "templates.csv", dtype=str)
    for tid in T.tid:
        r = pd.read_csv(W / "rec" / tid / "real.csv")
        d = (pd.to_datetime(r.date) - pd.Timestamp("1992-10-01")).dt.days.to_numpy()
        S2_DAYS[tid] = np.unique(d)


def run_design(design: str, out: Path, jobs: int):
    out.mkdir(parents=True, exist_ok=True)
    if design == "gate":
        keys = [f"g_{mu}_{lam}_1.0_{r}" for mu, lam in GAPS for r in range(100)]
        ests = ["E2"]
    elif design == "s1":
        keys = [f"s1_{mu}_{lam}_{b}_{r}" for mu, lam in GAPS for b in np.round(np.arange(0, 2.001, 0.25), 2)
                for r in range(100)]
        ests = None                      # per key: E1 only at mu = 14 and replicates 0-9 (its cost; amendment)
    elif design == "s2":
        keys = [f"s2_{tid}_{b}_{nu}" for tid in sorted(S2_DAYS) for b in S2_BETAS for nu in S2_NUGGETS]
        ests = ["E1", "E2", "E4"]
        # E3 input: the same series (same seeds) for beta < 1, for carfima_fit.R
        rows = []
        for k in keys:
            if float(k.split("_")[2]) < 1:
                t, y = s2_series(k, np.random.default_rng(seed(design, k)))
                rows.append(pd.DataFrame(dict(key=k, t=t, y=y)))
        pd.concat(rows).to_csv(out / "e3_input.csv", index=False)
    def ests_for(k):
        if ests is not None:
            return ests
        _, mu, _, _, rep = k.split("_")
        return ["E1", "E2", "E4"] if mu == "14" and int(rep) < 10 else ["E2", "E4"]
    jl = [(out, k, ests_for(k), design) for k in keys if not (out / f"{k}.json").exists()]
    print(f"{design}: {len(jl)} series to do", flush=True)
    with ProcessPoolExecutor(jobs, initializer=_init_days, initargs=(S2_DAYS,), max_tasks_per_child=10) as ex:
        for i, _ in enumerate(ex.map(_one, jl, chunksize=4)):
            if i % 200 == 0:
                print(design, i, flush=True)
    print("done", flush=True)


def load(out: Path) -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    D = pd.DataFrame(rows)
    p = D.key.str.split("_", expand=True)
    D["mu"], D["lam"], D["beta_true"] = p[1].astype(int), p[2].astype(float), p[3].astype(float)
    return D


def score_gate(out: Path) -> bool:
    D = load(out)
    print("Reproduction gate for E2 (C2 of Zhang, Harman and Kirchner 2018), beta = 1, 100 replicates per scenario")
    print(f"{'mu':>3} {'lambda':>7} {'n':>5} {'published':>10} {'reproduced':>11} {'difference':>11}  within 0.05")
    passed = 0
    for (mu, lam), g in D.groupby(["mu", "lam"]):
        b = g.E2.astype(float).mean() - 1.0
        tgt = GATE[(mu, lam)]
        ok = abs(b - tgt) <= 0.05
        passed += ok
        print(f"{mu:>3} {lam:>7} {int(g.n.median()):>5} {tgt:>+10.2f} {b:>+11.2f} {b - tgt:>+11.2f}  {'yes' if ok else 'no'}"
              f"   (failures: {int(g.E2.isna().sum())})")
    verdict = passed >= 6
    print(f"scenarios within 0.05: {passed} of 8 -> gate {'PASSED' if verdict else 'FAILED'} (needs 6)")
    return verdict


# ------------------------------------------------------------------ design R: real sensor records
def whittle_beta(x: np.ndarray, fmax: float = 1 / 60) -> float:
    """Whittle fit of c f^-beta to the periodogram of an evenly spaced daily series, at frequencies <= fmax."""
    from scipy.optimize import minimize_scalar
    x = x - x.mean()
    n = x.size
    f = np.fft.rfftfreq(n)[1:]
    I = np.abs(np.fft.rfft(x)[1:]) ** 2 / n
    k = f <= fmax
    f, I = f[k], I[k]

    def nll(b):
        g = f ** (-b)
        c = np.mean(I / g)
        return np.sum(np.log(c * g) + I / (c * g))
    return float(minimize_scalar(nll, bounds=(-1, 3), method="bounded").x)


def real_prep(WS: Path, out: Path):
    """Residual daily series, reference beta and subsample days for the sensor sites with span >= 8 years."""
    sys.path.insert(0, str(HERE.parent / "wrtds"))
    import sensor_loads as sl
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(WS / "sites.csv", dtype={"site": str})
    S = S[S.span_years >= 8]
    ref, series = [], []
    for s in S.to_dict("records"):
        d = pd.read_csv(WS / "raw" / f"{s['site']}.csv.gz", parse_dates=["date"]).set_index("date")
        win = pd.date_range(s["start"], s["end"], freq="D")
        d = d.reindex(win)
        ok = (d.no3 > 0) & (d.q_cfs > 0)
        tt = (win - win[0]).days.to_numpy(float)
        w = 2 * np.pi * tt / 365.25
        X = np.column_stack([np.ones_like(tt), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w),
                             np.log(d.q_cfs.where(ok, 1.0)), np.log(d.q_cfs.where(ok, 1.0)) ** 2])
        y = np.log10(d.no3.where(ok, 1.0)).to_numpy()
        m = ok.to_numpy()
        coef = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
        r = pd.Series(np.where(m, y - X @ coef, np.nan), index=win)
        # reference: gaps <= 30 days interpolated, longer gaps cut, longest piece
        gap = r.isna()
        run = (gap != gap.shift()).cumsum()
        size = gap.groupby(run).transform("sum")
        ri = r.interpolate(limit_area="inside").where(~gap | (size <= 30))
        piece = ri.notna()
        pid = (piece != piece.shift()).cumsum()[piece]
        longest = pid.value_counts().idxmax()
        seg = ri[pid[pid == longest].index]
        ref.append(dict(site=s["site"], start=str(win[0].date()), end=str(win[-1].date()), days=int(m.sum()),
                        ref_days=int(seg.size), beta_ref=whittle_beta(seg.to_numpy())))
        # subsamples on observed days only
        designs = [("weekly", k, win[win.weekday == k]) for k in (1, 3)]
        designs += [("monthly", k, win[win.day == k]) for k in (5, 12, 19, 26)]
        for k in range(4):
            rng = np.random.default_rng(seed("real nb", s["site"], k))
            dd = nb_days(len(win), 14, 1, rng)
            designs.append(("irregular", k, win[dd]))
        for scheme, k, days in designs:
            rr = r.reindex(days).dropna()
            series.append(pd.DataFrame(dict(key=f"r_{s['site']}_{scheme}_{k}", t=(rr.index - win[0]).days,
                                            y=rr.to_numpy())))
    pd.DataFrame(ref).to_csv(out / "reference.csv", index=False)
    pd.concat(series).to_csv(out / "series.csv", index=False)
    print(f"sites {len(ref)}; subsamples {sum(1 for _ in series)}")


def _one_real(job):
    out, key, t, y = job
    fo = out / f"{key}.json"
    if fo.exists():
        return
    res = dict(key=key, n=int(len(t)))
    for e in ("E1", "E2", "E4"):
        try:
            res[e] = EST[e](t, y)
        except Exception as ex:                       # noqa: BLE001
            res[e] = None
            res[e + "_error"] = repr(ex)[:200]
    fo.write_text(json.dumps(res))


def real_run(out: Path, jobs: int):
    D = pd.read_csv(out / "series.csv")
    jl = [(out, k, g.t.to_numpy(float), g.y.to_numpy(float)) for k, g in D.groupby("key")
          if not (out / f"{k}.json").exists()]
    print(f"real: {len(jl)} subsamples to do", flush=True)
    with ProcessPoolExecutor(jobs, max_tasks_per_child=10) as ex:
        list(ex.map(_one_real, jl, chunksize=1))
    print("done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] in ("gate", "s1"):
        run_design(a[0], Path(a[1]), int(a[2]) if len(a) > 2 else 2)
    elif a[0] == "s2":
        template_days(Path(a[2]))
        run_design("s2", Path(a[1]), int(a[3]) if len(a) > 3 else 2)
    elif a[0] == "real_prep":
        real_prep(Path(a[1]), Path(a[2]))
    elif a[0] == "real":
        real_run(Path(a[1]), int(a[2]) if len(a) > 2 else 2)
    elif a[0] == "score_gate":
        score_gate(Path(a[1]))
    else:
        raise SystemExit(__doc__)
