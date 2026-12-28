"""Study 1 of COMPETITORS_PROTOCOL.md: estimating beta from irregular samples.

Estimators:
  E1  fgta_wq REML (1/f^beta + nugget, intercept-only mean); the posterior median, as the package reports
  E2  Kirchner and Neal (2013) weighted wavelet spectrum with the Kirchner (2005) aliasing filter (Pyleoclim)
  E3  CARFIMA(1, H, 0) maximum likelihood (R package carfima), beta = 2H - 1        [carfima_fit.R]
  E4  Lomb-Scargle periodogram, slope over all frequencies (C1a of Zhang, Harman and Kirchner 2018)
  E5  Haar structure function (Lovejoy and Schertzer 2012), irregular sampling; beta = 1 + 2H  [added later; protocol]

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
E5 (protocol amendment of 27 Dec 2026; results in their own folder, the same series regenerated from the same seeds):
  python beta_estimators.py haar_gate HDIR [jobs]                regular daily noise, beta 0.5-2 (the gate)
  python beta_estimators.py haar s1|s2|real HDIR [W_H2H|REALDIR] [jobs]
  python beta_estimators.py score_haar_gate HDIR
  python beta_estimators.py score_s1|score_s2|score_real OUTDIR [...] --e5 HDIR     tables with E5 added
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


def e5(t, y) -> float:
    """Haar structure function for irregular samples (protocol amendment of 27 Dec 2026): Haar fluctuations over
    windows [t_i, t_i + D) starting at every sample, mean of the second half minus mean of the first; RMS per scale;
    20 log-spaced scales from twice the mean sampling interval to a third of the span; beta = 1 + 2 * slope."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    o = np.argsort(t, kind="stable")
    t, y = t[o], y[o]
    span = t[-1] - t[0]
    cs = np.concatenate([[0.0], np.cumsum(y)])
    S, L = [], []
    for D in np.exp(np.linspace(np.log(2 * span / (len(t) - 1)), np.log(span / 3), 20)):
        st = t[t + D <= t[-1]]
        i0 = np.searchsorted(t, st, "left")
        im = np.searchsorted(t, st + D / 2, "left")
        i1 = np.searchsorted(t, st + D, "left")
        n1, n2 = im - i0, i1 - im
        ok = (n1 > 0) & (n2 > 0)
        if ok.sum() < 10:
            continue
        m1 = (cs[im] - cs[i0])[ok] / n1[ok]
        m2 = (cs[i1] - cs[im])[ok] / n2[ok]
        S.append(np.sqrt(np.mean((m2 - m1) ** 2)))
        L.append(D)
    if len(S) < 5:
        raise ValueError("fewer than 5 scales with at least 10 Haar fluctuations")
    return float(1 + 2 * np.polyfit(np.log(L), np.log(S), 1)[0])


EST = {"E1": e1, "E2": e2, "E4": e4, "E5": e5}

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


def _series(design: str, key: str):
    """The series of one key, regenerated from its seed (identical on every call)."""
    rng = np.random.default_rng(seed(design, key))
    if design == "haar_gate":
        _, beta, rep = key.split("_")
        return np.arange(N_DAYS, dtype=float), fourier_noise(float(beta), N_DAYS, rng)
    if design in ("gate", "s1"):
        _, mu, lam, beta, rep = key.split("_")
        mu, lam, beta = int(mu), float(lam), float(beta)
        y = fourier_noise(beta, N_DAYS, rng)
        d = nb_days(N_DAYS, mu, lam, rng)
        return d.astype(float), y[d]
    if design == "s2":
        return s2_series(key, rng)
    raise ValueError(design)


def _keys(design: str) -> list[str]:
    if design == "haar_gate":
        return [f"hg_{b}_{r}" for b in (0.5, 1.0, 1.5, 2.0) for r in range(100)]
    if design == "gate":
        return [f"g_{mu}_{lam}_1.0_{r}" for mu, lam in GAPS for r in range(100)]
    if design == "s1":
        return [f"s1_{mu}_{lam}_{b}_{r}" for mu, lam in GAPS for b in np.round(np.arange(0, 2.001, 0.25), 2)
                for r in range(100)]
    if design == "s2":
        return [f"s2_{tid}_{b}_{nu}" for tid in sorted(S2_DAYS) for b in S2_BETAS for nu in S2_NUGGETS]
    raise ValueError(design)


def dump_series(design: str, fo: Path):
    """All series of a design as one csv (key, t, y), for estimators run outside Python (E5-RS)."""
    rows = []
    for k in _keys(design):
        t, y = _series(design, k)
        rows.append(pd.DataFrame(dict(key=k, t=t, y=y)))
    pd.concat(rows).to_csv(fo, index=False, float_format="%.10g")
    print(f"{design}: {len(rows)} series written to {fo}")


def _one(job):
    out, key, est_names, design = job
    fo = out / f"{key}.json"
    if fo.exists():
        return
    t, yy = _series(design, key)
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


def run_design(design: str, out: Path, jobs: int, only: list[str] | None = None):
    """only: run just these estimators on every series of the design (E5: same keys and seeds, its own folder)."""
    out.mkdir(parents=True, exist_ok=True)
    if design == "haar_gate":
        keys = [f"hg_{b}_{r}" for b in (0.5, 1.0, 1.5, 2.0) for r in range(100)]
        ests = ["E5"]
    elif design == "gate":
        keys = [f"g_{mu}_{lam}_1.0_{r}" for mu, lam in GAPS for r in range(100)]
        ests = ["E2"]
    elif design == "s1":
        keys = [f"s1_{mu}_{lam}_{b}_{r}" for mu, lam in GAPS for b in np.round(np.arange(0, 2.001, 0.25), 2)
                for r in range(100)]
        ests = None                      # per key: E1 only at mu = 14 and replicates 0-9 (its cost; amendment)
    elif design == "s2":
        keys = [f"s2_{tid}_{b}_{nu}" for tid in sorted(S2_DAYS) for b in S2_BETAS for nu in S2_NUGGETS]
        ests = ["E1", "E2", "E4"]
    if design == "s2" and only is None:
        # E3 input: the same series (same seeds) for beta < 1, for carfima_fit.R
        rows = []
        for k in keys:
            if float(k.split("_")[2]) < 1:
                t, y = s2_series(k, np.random.default_rng(seed(design, k)))
                rows.append(pd.DataFrame(dict(key=k, t=t, y=y)))
        pd.concat(rows).to_csv(out / "e3_input.csv", index=False)
    def ests_for(k):
        if only is not None:
            return only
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
    out, key, t, y, ests = job
    fo = out / f"{key}.json"
    if fo.exists():
        return
    res = dict(key=key, n=int(len(t)))
    for e in ests:
        try:
            res[e] = EST[e](t, y)
        except Exception as ex:                       # noqa: BLE001
            res[e] = None
            res[e + "_error"] = repr(ex)[:200]
    fo.write_text(json.dumps(res))


def real_run(out: Path, jobs: int, src: Path | None = None, ests=("E1", "E2", "E4")):
    out.mkdir(parents=True, exist_ok=True)
    D = pd.read_csv((src or out) / "series.csv")
    jl = [(out, k, g.t.to_numpy(float), g.y.to_numpy(float), list(ests)) for k, g in D.groupby("key")
          if not (out / f"{k}.json").exists()]
    print(f"real: {len(jl)} subsamples to do", flush=True)
    with ProcessPoolExecutor(jobs, max_tasks_per_child=10) as ex:
        list(ex.map(_one_real, jl, chunksize=1))
    print("done", flush=True)


# ============================================================================ scoring of S1, S2 and R
# C1a (Lomb-Scargle, all frequencies) bias at beta = 1, read from Zhang, Harman and Kirchner (2018) Figs. 6d and 8d
C1A_PUBLISHED = {(1, 0.01): 0.0, (1, 0.1): -0.15, (1, 1.0): -0.55, (1, 10.0): -0.70,
                 (14, 0.01): 0.05, (14, 0.1): -0.25, (14, 1.0): -0.90, (14, 10.0): -1.00}
LABEL = {"E1": "E1 fgta_wq REML", "E2": "E2 Pyleoclim WWZ", "E3": "E3 CARFIMA(1,H,0)", "E4": "E4 Lomb-Scargle",
         "E5": "E5 Haar", "E5RS": "E5-RS Haar (RScaling)", "E6": "E6 Hector (monthly grid)",
         "E6d": "E6d Hector (daily grid)"}
E6_DIR: Path | None = None           # hector_compare.py beta output for the design being scored (--e6)
E5RS_CSV: Path | None = None         # haar_rscaling.R output for the design being scored (--e5rs)


def _add_e5rs(X: pd.DataFrame) -> pd.DataFrame:
    """E5-RS (the authors' RScaling code, run by haar_rscaling.R on the same series) joined by key."""
    if E5RS_CSV is None:
        return X
    R = pd.read_csv(E5RS_CSV, keep_default_na=False, na_values=["NA"]).set_index("key")
    missing = int((~X.key.isin(R.index)).sum())
    if missing:
        raise SystemExit(f"E5-RS results missing for {missing} series")
    X = X.copy()
    X["E5RS"] = X.key.map(R.E5RS.astype(float))
    err = R.error.astype(str).where(R.E5RS.notna() | (R.error.astype(str) != ""), "no estimate")
    X["E5RS_error"] = X.key.map(err).fillna("")
    return X


def _add_e5(X: pd.DataFrame, e5dir: Path | None) -> pd.DataFrame:
    """E5's results (their own folder, same keys) joined to the other estimators' rows."""
    if e5dir is None:
        return X
    v, err = {}, {}
    for f in e5dir.glob("*.json"):
        j = json.loads(f.read_text())
        v[j["key"]], err[j["key"]] = j.get("E5"), j.get("E5_error", "")
    missing = int((~X.key.isin(list(v))).sum())
    if missing:
        raise SystemExit(f"E5 results missing for {missing} series")
    X = X.copy()
    X["E5"] = X.key.map(v)
    X["E5_error"] = X.key.map(err).fillna("")
    return X


def _add_e6(X: pd.DataFrame) -> pd.DataFrame:
    """E6 and E6d (Hector, HECTOR_PROTOCOL.md; run by hector_compare.py beta on the same series) joined by key."""
    if E6_DIR is None:
        return X
    J = {}
    for f in E6_DIR.glob("*.json"):
        j = json.loads(f.read_text())
        J[j["key"]] = j
    missing = int((~X.key.isin(list(J))).sum())
    if missing:
        raise SystemExit(f"E6 results missing for {missing} series")
    X = X.copy()
    for e in ("E6", "E6d"):
        X[e] = X.key.map(lambda k: J[k].get(e))
        X[e + "_error"] = X.key.map(lambda k: J[k].get(e + "_error", "") or "")
    return X


def score_haar_gate(out: Path) -> bool:
    rows = [json.loads(f.read_text()) for f in sorted(out.glob("hg_*.json"))]
    X = pd.DataFrame(rows)
    X["beta"] = X.key.str.split("_").str[1].astype(float)
    print("Gate for E5 (Haar): regular daily noise, 9,125 days, 100 replicates; mean bias within 0.15 at every beta")
    ok = True
    for b, g in X.groupby("beta"):
        v = g.E5.astype(float)
        bias = v.mean() - b
        ok &= bool(abs(bias) <= 0.15) and v.notna().all()
        print(f"  beta {b:.1f}: n {v.notna().sum():3d} (failed {v.isna().sum()}), mean bias {bias:+.3f}, SD {v.std():.3f}")
    print(f"gate {'PASSED' if ok else 'FAILED'}")
    return ok


def _paired(X, ests):
    """The protocol's paired rule: a series on which any scored estimator failed (an error, not a design gap such as
    E3 at beta >= 1 or E1 outside its S1 cells) is dropped for every estimator."""
    bad = np.zeros(len(X), bool)
    for e in ests:
        if f"{e}_error" in X:
            bad |= X[f"{e}_error"].fillna("").astype(str).ne("").to_numpy()
    print(f"  paired rule: {int(bad.sum())} of {len(X)} series dropped for every estimator (a scored estimator failed)")
    return X[~bad]


def _cells(rows, keys, ests):
    """Bias, SD and RMSE of beta per cell (rows: dicts with the cell keys, 'beta' and one value per estimator)."""
    X = pd.DataFrame(rows)
    out = []
    for cell, g in X.groupby(keys):
        for e in ests:
            if e not in g:
                continue
            v = g[e].astype(float) - g.beta
            ok = v.notna()
            if ok.sum() == 0:
                continue
            out.append(dict(zip(keys, cell if isinstance(cell, tuple) else (cell,)), est=e, n=int(ok.sum()),
                            failed=int((~ok).sum()), bias=float(v[ok].mean()), sd=float(v[ok].std(ddof=1)),
                            rmse=float(np.sqrt((v[ok] ** 2).mean()))))
    return pd.DataFrame(out)


def score_s1(out: Path, e5dir: Path | None = None):
    E = ["E1", "E2", "E4"] + (["E5"] if e5dir else []) + (["E5RS"] if E5RS_CSV else [])
    rows = []
    for f in sorted(out.glob("s1_*.json")):
        j = json.loads(f.read_text())
        _, mu, lam, beta, rep = j["key"].split("_")
        rows.append(dict(key=j["key"], mu=int(mu), lam=float(lam), beta=float(beta), rep=int(rep),
                         **{e: j.get(e) for e in ("E1", "E2", "E4")},
                         **{f"{e}_error": j.get(f"{e}_error", "") for e in ("E1", "E2", "E4")}))
    X = _add_e5rs(_add_e5(pd.DataFrame(rows), e5dir))
    for e in E:
        print(f"  {LABEL[e]}: failed fits {int(X[f'{e}_error'].astype(str).ne('').sum())}")
    C = _cells(_paired(X, E).to_dict("records"), ["mu", "lam", "beta"], E)
    print(f"S1 (the design of Zhang, Harman and Kirchner 2018): {len(rows)} series. E1 at mu = 14 only, 10 replicates.")
    print("\nSimulator check: E4 (= their C1a) bias at beta = 1 against their Figs. 6d and 8d")
    for (mu, lam), pub in C1A_PUBLISHED.items():
        r = C[(C.mu == mu) & (C.lam == lam) & (C.beta == 1.0) & (C.est == "E4")]
        print(f"  mu {mu:2d} lambda {lam:5}: published {pub:+.2f}, here {r.bias.iloc[0]:+.2f}")
    print("\nBias / RMSE per cell (rows: gap scenario and beta)")
    W = C.pivot_table(index=["mu", "lam", "beta"], columns="est", values=["bias", "rmse"])
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(W.round(2).to_string())
    return C


def score_s2(out: Path, e3_csv: Path | None = None, unpaired: bool = False, e5dir: Path | None = None):
    rows = []
    for f in sorted(out.glob("s2_*.json")):
        j = json.loads(f.read_text())
        _, tid, beta, nug = j["key"].split("_")
        rows.append(dict(key=j["key"], tid=tid, beta=float(beta), nug=float(nug), n=j["n"],
                         **{e: j.get(e) for e in ("E1", "E2", "E4")},
                         **{f"{e}_error": j.get(f"{e}_error", "") for e in ("E1", "E2", "E4")}))
    X = _add_e6(_add_e5rs(_add_e5(pd.DataFrame(rows), e5dir)))
    if e3_csv is not None and e3_csv.exists():
        e3 = pd.read_csv(e3_csv).drop_duplicates("key").set_index("key")
        X["E3"] = X.key.map(e3.beta)
        X["E3_error"] = X.key.map(e3.error.fillna("").astype(str)).fillna("")
        X.loc[X.beta >= 1.0, ["E3", "E3_error"]] = [np.nan, ""]   # E3 runs and is scored on beta < 1 only
    ests = [e for e in ("E1", "E2", "E3", "E4", "E5", "E5RS", "E6", "E6d") if e in X]
    nfail = {e: int(X[f"{e}_error"].astype(str).ne("").sum()) for e in ests}
    ntpl = {e: int(X[X[f"{e}_error"].astype(str).ne("")].tid.nunique()) for e in ests}
    if not unpaired:
        X = _paired(X, ests)
    C = _cells(X.to_dict("records"), ["nug", "beta"], ests)
    print(f"S2 (the 120 templates' sample dates): {len(X)} series scored ({'unpaired' if unpaired else 'paired'}), "
          f"median {X.n.median():.0f} samples")
    for e in ests:
        print(f"  {LABEL[e]}: failed fits {nfail[e]} (on {ntpl[e]} templates)")
    W = C.pivot_table(index=["nug", "beta"], columns="est", values=["bias", "sd", "rmse"])
    with pd.option_context("display.width", 200):
        print(W.round(3).to_string())
    print("\nVerdict cells: nugget 25% or 50%, beta 0.5 to 1.5. Each competitor is compared on the cells it is scored on.")
    V = C[(C.nug > 0) & (C.beta >= 0.5) & (C.beta <= 1.5)]
    holds = True
    for e in ests:
        if e == "E1":
            continue
        cells = V[V.est == e][["nug", "beta"]]
        m_e = V[V.est == e].rmse.median()
        m_1 = V[(V.est == "E1")].merge(cells, on=["nug", "beta"]).rmse.median()
        ok = m_1 <= 1.10 * m_e
        holds &= ok
        print(f"  median RMSE over {len(cells)} cells: E1 {m_1:.3f}, {LABEL[e]} {m_e:.3f} -> E1 / competitor "
              f"{m_1 / m_e:.2f} ({'within' if ok else 'more than'} 10% above)")
    print(f"E1 holds up: {'yes' if holds else 'no'}")
    return C


def score_real(out: Path, e5dir: Path | None = None):
    ref = pd.read_csv(out / "reference.csv", dtype={"site": str}).set_index("site").beta_ref
    rows = []
    for f in sorted(out.glob("r_*.json")):
        j = json.loads(f.read_text())
        _, site, scheme, rep = j["key"].split("_")
        rows.append(dict(key=j["key"], site=site, scheme=scheme, rep=rep, n=j["n"], beta=ref[site],
                         **{e: j.get(e) for e in ("E1", "E2", "E4")},
                         **{f"{e}_error": j.get(f"{e}_error", "") for e in ("E1", "E2", "E4")}))
    X = _add_e6(_add_e5rs(_add_e5(pd.DataFrame(rows), e5dir)))
    e3f = out / "e3.csv"
    if e3f.exists():
        e3 = pd.read_csv(e3f).drop_duplicates("key").set_index("key")
        X["E3"] = X.key.map(e3.beta)
        X["E3_error"] = X.key.map(e3.error.fillna("").astype(str)).fillna("")
    ests = [e for e in ("E1", "E2", "E3", "E4", "E5", "E5RS", "E6", "E6d") if e in X]
    for e in ests:
        print(f"  {LABEL[e]}: failed fits {int(X[f'{e}_error'].astype(str).ne('').sum())}")
    X = _paired(X, ests)
    print(f"R (real sensor records): {X.site.nunique()} sites, {len(X)} subsamples; reference beta median "
          f"{ref.median():.2f} (range {ref.min():.2f} to {ref.max():.2f})")
    C = _cells(X.to_dict("records"), ["scheme"], ests)
    print(C.round(3).to_string(index=False))
    print("\nAgreement between replicates: median over sites of the SD of beta across replicates of one design")
    for sc, g in X.groupby("scheme"):
        print(f"  {sc:9s} " + "  ".join(f"{e} {g.groupby('site')[e].std().median():.3f}" for e in ests))
    return C


if __name__ == "__main__":
    a = sys.argv[1:]
    e5d = None
    if "--e5rs" in a:
        i = a.index("--e5rs")
        E5RS_CSV = Path(a[i + 1])
        a = a[:i] + a[i + 2:]
    if "--e6" in a:
        i = a.index("--e6")
        E6_DIR = Path(a[i + 1])
        a = a[:i] + a[i + 2:]
    if "--e5" in a:
        i = a.index("--e5")
        e5d = Path(a[i + 1])
        a = a[:i] + a[i + 2:]
    if a[0] == "haar_gate":
        run_design("haar_gate", Path(a[1]), int(a[2]) if len(a) > 2 else 2)
    elif a[0] == "score_haar_gate":
        score_haar_gate(Path(a[1]))
    elif a[0] == "score_haar_gate_rs":           # score_haar_gate_rs OUT.csv  (E5-RS gate)
        R = pd.read_csv(a[1], keep_default_na=False, na_values=["NA"])
        R["beta"] = R.key.str.split("_").str[1].astype(float)
        print("Gate for E5-RS (RScaling): regular daily noise, 9,125 days, 100 replicates; mean bias within 0.15 at every beta")
        ok = True
        for b, g in R.groupby("beta"):
            v = g.E5RS.astype(float)
            ok &= bool(abs(v.mean() - b) <= 0.15) and v.notna().all()
            print(f"  beta {b:.1f}: n {v.notna().sum():3d} (failed {v.isna().sum()}), mean bias {v.mean() - b:+.3f}, SD {v.std():.3f}")
        print(f"gate {'PASSED' if ok else 'FAILED'}")
    elif a[0] == "dump":                    # dump DESIGN OUT.csv [W_H2H]   (E5-RS input)
        if a[1] == "s2":
            template_days(Path(a[3]))
        dump_series(a[1], Path(a[2]))
    elif a[0] == "haar":
        d, hd = a[1], Path(a[2])
        if d == "s1":
            run_design("s1", hd, int(a[3]) if len(a) > 3 else 2, only=["E5"])
        elif d == "s2":
            template_days(Path(a[3]))
            run_design("s2", hd, int(a[4]) if len(a) > 4 else 2, only=["E5"])
        elif d == "real":
            real_run(hd, int(a[4]) if len(a) > 4 else 2, src=Path(a[3]), ests=("E5",))
    elif a[0] in ("gate", "s1"):
        run_design(a[0], Path(a[1]), int(a[2]) if len(a) > 2 else 2)
    elif a[0] == "s2":
        template_days(Path(a[2]))
        run_design("s2", Path(a[1]), int(a[3]) if len(a) > 3 else 2)
    elif a[0] == "real_prep":
        real_prep(Path(a[1]), Path(a[2]))
    elif a[0] == "real":
        real_run(Path(a[1]), int(a[2]) if len(a) > 2 else 2)
    elif a[0] == "score_s1":
        score_s1(Path(a[1]), e5d)
    elif a[0] == "score_s2":
        score_s2(Path(a[1]), Path(a[2]) if len(a) > 2 else None, unpaired=len(a) > 3 and a[3] == "unpaired", e5dir=e5d)
    elif a[0] == "score_real":
        score_real(Path(a[1]), e5d)
    elif a[0] == "score_gate":
        score_gate(Path(a[1]))
    else:
        raise SystemExit(__doc__)
