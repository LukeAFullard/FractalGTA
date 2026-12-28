"""fgta_wq against Hector (hector-ts 3.2.3), as fixed in HECTOR_PROTOCOL.md.

Hector is installed separately (pip install hector-ts==3.2.3; licence: free for non-commercial use) and is not part
of fgta_wq. Each Hector fit writes a .mom file and a control file to a private temporary directory and runs
Hector's own estimatetrend steps in-process (Control, Observations, DesignMatrix, Covariance, MLE), clearing
Hector's singletons between fits.

Usage (W = a work directory outside the repository; downloaded data are read with python -I):
  python -I hector_compare.py gate W                    G-H2 (simulated daily power law) and the timing run
  python -I hector_compare.py sim W [workers]           H1: simulation, nulls and power
  python -I hector_compare.py real W RECDIR [workers]   H2: real-residual nulls on the 120 templates
                                                        (RECDIR: the head-to-head's rec/ directory)
  python -I hector_compare.py beta W s2 W_H2H [workers]        H3: Hector's beta (E6 monthly grid, E6d daily) on S2
  python -I hector_compare.py beta W real REALDIR [workers]    H3: the same on study 1's real subsamples
  python -I hector_compare.py score W                   C1-C5 and what follows
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simulation"))
sys.path.insert(0, str(HERE))
B = 199
MJD0 = 51818.0                    # MJD of 2000-10-01, the simulators' origin
MONTH = 30.4375
SIM_NOISES = ("pl10", "pl15", "ts_typical", "ts_flat", "ts_offgrid", "ts_steep", "steep0", "smooth", "ts_long")
POWER_NOISES = ("pl10", "ts_typical", "ts_flat", "ts_steep")
SIM_LENGTHS, SIM_NULL, SIM_POWER = (5, 10, 20), 400, 200
CHUNK = 25
FGTA_ONLY = False      # the 90% rerun: fgta_wq only, same records and seeds, into h1_f90 / h2_f90
OUT_H1, OUT_H2 = "h1", "h2"


def harm(t):
    w = 2 * np.pi * t / 365.25
    return np.column_stack([np.ones_like(t), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])


# ============================================================================ Hector
def hector_fit(t_days, y, grid="monthly", noise="PL", origin=pd.Timestamp("2000-10-01"), mean="trend"):
    """One Hector estimatetrend fit. t_days: days since origin; y: values. Returns trend per year, its sigma,
    beta of the power-law (or GGM) component, and the white fraction. mean="trend": offset, trend, annual and
    semi-annual terms (H1, H2); mean="intercept": offset only, as study 1's E1 (H3)."""
    import hector.control as hc
    from hector.control import Control
    from hector.observations import Observations
    from hector.designmatrix import DesignMatrix
    from hector.covariance import Covariance
    from hector.mle import MLE
    t_days = np.asarray(t_days, float)
    y = np.asarray(y, float)
    if grid == "monthly":
        d = origin + pd.to_timedelta(t_days, unit="D")
        m = (d.year * 12 + d.month - 1).to_numpy()
        df = pd.DataFrame({"m": m, "y": y}).groupby("m").y.mean()
        mjd = MJD0 + MONTH * (df.index.to_numpy() - m.min())
        vals, period = df.to_numpy(), MONTH
    else:
        mjd, vals, period = MJD0 + np.round(t_days), y, 1.0
    models = {"PL": "Powerlaw White", "GGM": "GGM White"}[noise]
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        try:
            os.chdir(td)
            with open("x.mom", "w") as f:
                f.write(f"# sampling period {period}\n")
                for a, b in zip(mjd, vals):
                    f.write(f"{a:.4f} {b:.10g}\n")
            with open("x.ctl", "w") as f:
                f.write("DataFile x.mom\nDataDirectory ./\nOutputFile out.mom\n"
                        + ("DegreePolynomial 1\nperiodicsignals 365.25 182.625\n" if mean == "trend" else
                           "DegreePolynomial 0\n")
                        + "interpolate no\nestimateoffsets no\n"
                        f"NoiseModels {models}\nPhysicalUnit u\nuseRMLE yes\nVerbose no\n")
                if noise == "GGM":
                    f.write("GGM_1mphi 6.9e-06\n")
            hc.SingletonMeta.clear_all()
            Control("x.ctl")
            obs, dm, cov = Observations(), DesignMatrix(), Covariance()
            mle = MLE()
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                theta, C_theta, noise_params, sigma_eta = mle.estimate_parameters()
                err = np.sqrt(np.diagonal(C_theta))
                out = {}
                obs.show_results(out)
                mle.show_results(out)
                cov.show_results(out, noise_params, sigma_eta)
                dm.show_results(out, theta, err)
        finally:
            os.chdir(cwd)
            hc.SingletonMeta.clear_all()
    nm = out["NoiseModel"]
    comp = nm.get("Powerlaw") or nm.get("GGM") or {}
    beta = 2.0 * float(comp.get("d", np.nan))
    return dict(trend=float(out.get("trend", np.nan)), sigma=float(out.get("trend_sigma", np.nan)), beta=beta,
                white=float(nm.get("White", {}).get("fraction", np.nan)), n=int(out["N"]),
                gap=float(out.get("gap_percentage", np.nan)))


def hector_safe(t, y, **kw):
    try:
        return hector_fit(t, y, **kw)
    except Exception as ex:            # noqa: BLE001
        return dict(error=repr(ex)[:160])


def fgta_fit(t, y, seed):
    import fgta_wq as fw
    X0 = harm(t)
    x1 = (t - t.mean()) / 365.25
    try:
        o = fw.signal_test(t, y, X0, x1, B=B, rng=np.random.default_rng(seed))
        return dict(trend=float(o.estimate), p=float(o.p_boot), p_plugin=float(o.p_plugin),
                    lo=float(o.ci95[0]), hi=float(o.ci95[1]), lo90=float(o.ci(0.90)[0]),
                    hi90=float(o.ci(0.90)[1]), beta=float(o.fit_h1.beta))
    except Exception as ex:            # noqa: BLE001
        return dict(error=repr(ex)[:160])


def both(t, y, seed, truth_per_year, daily):
    from scipy.stats import norm
    row = dict(truth=truth_per_year, n=int(t.size))
    f = fgta_fit(t, y, seed)
    for k, v in f.items():
        row[f"f_{k}"] = v
    if FGTA_ONLY:
        return row
    grids = [("m", "monthly")] + ([("d", "daily")] if daily else [])
    for gk, g in grids:
        for nk in ("PL", "GGM"):
            h = hector_safe(t, y, grid=g, noise=nk)
            pre = f"h{gk}{nk}_"
            for k, v in h.items():
                row[pre + k] = v
            if "sigma" in h and np.isfinite(h["sigma"]) and h["sigma"] > 0:
                row[pre + "p"] = float(2 * norm.sf(abs(h["trend"]) / h["sigma"]))
    return row


# ============================================================================ gates
def gate(work: Path):
    """G-H2: 200 ten-year daily power-law records (beta 1, white share 25%), full daily grid. Timing run."""
    import long_record as lr
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(200):
        sd = zlib.crc32(f"hectorgate|{i}".encode())
        rng = np.random.default_rng(sd)
        nd = int(10 * 365.25)
        S = lr.spectrum("pl", (1.0,))
        z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
        z[0] = 0.0
        x = np.fft.irfft(z, n=lr.M_DEFAULT)
        s0 = int(rng.integers(0, lr.M_DEFAULT - nd))
        x = x[s0:s0 + nd]
        x = x / x.std()
        t = np.arange(nd, dtype=float)
        y = np.sqrt(0.75) * x + np.sqrt(0.25) * rng.standard_normal(nd)
        h = hector_safe(t, y, grid="daily", noise="PL")
        rows.append(dict(i=i, **h))
        if i % 50 == 0:
            print("gate", i, h, flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(work / "gate_h2.csv", index=False)
    mb = float(G.beta.mean())
    print(f"G-H2: {G.beta.notna().sum()} fits, mean beta {mb:.3f} (sd {G.beta.std():.3f}); white fraction "
          f"{G.white.mean():.3f}; {'PASS' if abs(mb - 1) <= 0.05 else 'FAIL'} (|mean - 1| <= 0.05)")
    # timing: one 10-year monthly-grab record on the daily grid
    t, y, _ = lr.gen("pl", (1.0,), 0.25, zlib.crc32(b"hectortiming"), 10, 0.0)
    idx = np.isin(t, lr.l1_days(t))
    t, y = t[idx].astype(float), y[idx]
    t0 = time.time()
    h = hector_safe(t, y, grid="daily", noise="PL")
    dt = time.time() - t0
    t0 = time.time()
    hm = hector_safe(t, y, grid="monthly", noise="PL")
    dm = time.time() - t0
    print(f"timing: daily grid {dt:.1f} s ({h}); monthly grid {dm:.1f} s ({hm})")
    print(f"daily grid {'RUN' if dt <= 60 else 'NOT RUN'} (<= 60 s)")
    (work / "gate.json").write_text(json.dumps(dict(gh2_mean_beta=mb, gh2_pass=bool(abs(mb - 1) <= 0.05),
                                                    daily_seconds=dt, daily=bool(dt <= 60))))


def gate_own_model(work: Path):
    """Diagnosis after G-H2 failed (disclosed): the same check on records drawn from Hector's own power-law model,
    fractionally integrated noise x_t = sum_k h_k w_(t-k), h_k = Gamma(k+d) / (k! Gamma(d)), started at the first
    day, with d = beta / 2 = 0.5, plus white noise with fraction 0.25 of the driving-noise variance."""
    from scipy.special import gammaln
    nd = int(10 * 365.25)
    d = 0.5
    k = np.arange(nd)
    h = np.exp(gammaln(k + d) - gammaln(k + 1) - gammaln(d))
    rows = []
    for i in range(200):
        rng = np.random.default_rng(zlib.crc32(f"hectorgate2|{i}".encode()))
        w = rng.standard_normal(nd)
        x = np.fft.irfft(np.fft.rfft(w, 2 * nd) * np.fft.rfft(h, 2 * nd), 2 * nd)[:nd]
        y = np.sqrt(0.75) * x + np.sqrt(0.25) * rng.standard_normal(nd)
        rows.append(dict(i=i, **hector_safe(np.arange(nd, dtype=float), y, grid="daily", noise="PL")))
    G = pd.DataFrame(rows)
    G.to_csv(work / "gate_h2_own_model.csv", index=False)
    print(f"G-H2 on Hector's own model: mean beta {G.beta.mean():.3f} (sd {G.beta.std():.3f}); white fraction "
          f"{G.white.mean():.3f} (truth 0.25); |mean - 1| {'<=' if abs(G.beta.mean() - 1) <= 0.05 else '>'} 0.05")


def daily_on(work: Path) -> bool:
    return bool(json.loads((work / "gate.json").read_text())["daily"])


# ============================================================================ H1 simulation
def sim_chunk(args):
    work, kind_, noise, years, c0, c1, daily = args
    fo = work / OUT_H1 / f"{kind_}_{noise}_{years}_{c0}.csv"
    if fo.exists():
        return
    warnings.simplefilter("ignore")
    import long_record as lr
    kind, par, white = lr.NOISES[noise]
    rows = []
    for i in range(c0, c1):
        sd = zlib.crc32(f"hectorsim|{noise}|{years}|{i}|{kind_}".encode()) if kind_ == "power" else \
            zlib.crc32(f"hectorsim|{noise}|{years}|{i}".encode())
        t, y, _ = lr.gen(kind, par, white, sd, years, 0.0)
        idx = np.isin(t, lr.l1_days(t))
        t, y = t[idx].astype(float), y[idx]
        X = harm(t)
        r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        truth = 0.0
        if kind_ == "power":                          # one residual SD over the record
            span = (t.max() - t.min()) / 365.25
            truth = float(r.std()) / span
            y = y + truth * (t - t.mean()) / 365.25
        row = dict(kind=kind_, noise=noise, years=years, i=i, **both(t, y, sd, truth, daily))
        rows.append(row)
    fo.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(fo, index=False)


def _f90_init():
    global FGTA_ONLY, OUT_H1, OUT_H2
    FGTA_ONLY, OUT_H1, OUT_H2 = True, "h1_f90", "h2_f90"


def rerun90(work: Path, workers: int):
    """fgta_wq's 90% interval (SignalTest.ci(0.90)) on the H1 and H2 records, regenerated with the same seeds.
    Its p-values must equal the first run's."""
    _f90_init()
    jobs = [(work, k, nz, yy, c, c + CHUNK, False) for k, nzs, n in (("zero", SIM_NOISES, SIM_NULL),
            ("power", POWER_NOISES, SIM_POWER)) for nz in nzs for yy in SIM_LENGTHS for c in range(0, n, CHUNK)]
    jobs = [j for j in jobs if not (work / OUT_H1 / f"{j[1]}_{j[2]}_{j[3]}_{j[4]}.csv").exists()]
    ids = sorted(p.stem for p in (work / "real_records").glob("*.csv"))
    jr = [(work, tid, d, k, False) for k in ("zero", "power") for tid in ids for d in range(3)
          if not (work / OUT_H2 / f"{k}_{tid}_{d}.csv").exists()]
    print(f"90% rerun: {len(jobs)} H1 chunks, {len(jr)} H2 records", flush=True)
    with ProcessPoolExecutor(workers, initializer=_f90_init, max_tasks_per_child=8) as ex:
        list(ex.map(real_chunk, jr, chunksize=4))
        list(ex.map(sim_chunk, jobs, chunksize=1))
    print("done", flush=True)


def sim(work: Path, workers: int):
    daily = daily_on(work)
    jobs = [(work, "zero", nz, yy, c, c + CHUNK, daily) for nz in SIM_NOISES for yy in SIM_LENGTHS
            for c in range(0, SIM_NULL, CHUNK)]
    jobs += [(work, "power", nz, yy, c, c + CHUNK, daily) for nz in POWER_NOISES for yy in SIM_LENGTHS
             for c in range(0, SIM_POWER, CHUNK)]
    jobs = [j for j in jobs if not (work / "h1" / f"{j[1]}_{j[2]}_{j[3]}_{j[4]}.csv").exists()]
    print(f"H1 chunks to do: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=4) as ex:
        for _ in ex.map(sim_chunk, jobs, chunksize=1):
            pass
    print("done", flush=True)


# ============================================================================ H2 real-residual nulls
def real_null(t, y, seed, block_years=5.0):
    """Residuals after OLS (intercept, 2 harmonics, trend), resampled in 5-year blocks of calendar time,
    with the fitted intercept and harmonics added back (the head-to-head's G4 construction)."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([harm(t), (t - t.mean()) / 365.25])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    L = block_years * 365.25
    t0, t1 = t.min(), t.max()
    nb = int(np.ceil((t1 - t0 + 1) / L))
    rn = np.empty_like(r)
    for k in range(nb):
        a = t0 + k * L
        sel = (t >= a) & (t < a + L)
        if not sel.any():
            continue
        s = t0 + rng.uniform(0, max(t1 - t0 + 1 - L, 0.0))       # source block start (circular)
        tt = ((t[sel] - a) + (s - t0)) % (t1 - t0 + 1) + t0
        j = np.searchsorted(t, tt)
        j = np.clip(j, 0, t.size - 1)
        jm = np.clip(j - 1, 0, t.size - 1)
        j = np.where(np.abs(t[jm] - tt) < np.abs(t[j] - tt), jm, j)
        rn[sel] = r[j]
    return X[:, :5] @ b[:5] + rn, float(r.std())


def real_chunk(args):
    work, tid, draw, kind_, daily = args
    fo = work / OUT_H2 / f"{kind_}_{tid}_{draw}.csv"
    if fo.exists():
        return
    warnings.simplefilter("ignore")
    R = pd.read_csv(work / "real_records" / f"{tid}.csv")
    t = R.t.to_numpy(float)
    y = R.y.to_numpy(float)
    sd = zlib.crc32(f"hectorreal|{tid}|{draw}".encode())
    yn, rsd = real_null(t, y, sd)
    truth = 0.0
    if kind_ == "power":
        truth = rsd / ((t.max() - t.min()) / 365.25)
        yn = yn + truth * (t - t.mean()) / 365.25
    row = dict(kind=kind_, template=tid, draw=draw, **both(t, yn, sd, truth, daily))
    fo.parent.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(fo, index=False)


def real(work: Path, recdir: Path, workers: int):
    """recdir: the head-to-head's rec/ directory (rec/{tid}/real.csv: date, value, censored; water years 1993-2012).
    Values are used as given (Hector has no censoring); y = log10(value), t = days since 2000-10-01."""
    out = work / "real_records"
    out.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(HERE.parent / "wrtds" / "head_to_head_templates.csv", dtype=str)
    for tid in T.tid:
        f = out / f"{tid}.csv"
        src = recdir / tid / "real.csv"
        if f.exists() or not src.exists():
            continue
        d = pd.read_csv(src)
        d = d[d.value > 0]
        tt = (pd.to_datetime(d.date) - pd.Timestamp("2000-10-01")).dt.days.to_numpy()
        pd.DataFrame(dict(t=tt, y=np.log10(d.value.to_numpy()), censored=d.censored.to_numpy())) \
            .groupby("t", as_index=False).mean().to_csv(f, index=False)
    ids = sorted(p.stem for p in out.glob("*.csv"))
    print(f"templates {len(T)}, records {len(ids)}", flush=True)
    daily = daily_on(work)
    jobs = [(work, tid, d, k, daily) for k in ("zero", "power") for tid in ids for d in range(3)]
    jobs = [j for j in jobs if not (work / "h2" / f"{j[3]}_{j[1]}_{j[2]}.csv").exists()]
    print(f"H2 records to do: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=8) as ex:
        for _ in ex.map(real_chunk, jobs, chunksize=1):
            pass
    print("done", flush=True)


# ============================================================================ scoring
METHODS = {"F": "fgta_wq signal_test", "hmPL": "Hector monthly grid, power law + white (primary)",
           "hmGGM": "Hector monthly grid, GGM + white", "hdPL": "Hector daily grid, power law + white",
           "hdGGM": "Hector daily grid, GGM + white"}
LO, HI = 0.035, 0.075


def _load(d: Path) -> pd.DataFrame:
    X = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in sorted(d.glob("*.csv"))],
                  ignore_index=True)
    X["p_F"] = X.f_p
    for m in METHODS:
        if m != "F":
            X[f"p_{m}"] = X.get(f"{m}_p")
    return X


def _paired_drop(X: pd.DataFrame, by: list[str]) -> tuple[pd.DataFrame, int]:
    """A record on which any method fails is dropped for all (protocol: failures)."""
    ok = np.ones(len(X), bool)
    for m in METHODS:
        ok &= X[f"p_{m}"].notna().to_numpy()
    return X[ok].copy(), int((~ok).sum())


def _cover(X, m, level=0.90):
    """Coverage at the protocol's 90% (C4): fgta_wq's SignalTest.ci(0.90), from the rerun with the same seeds;
    Hector's trend +- 1.645 sigma. level=0.95 is also reported."""
    if m == "F":
        lo, hi = (X.f_lo90, X.f_hi90) if level == 0.90 else (X.f_lo, X.f_hi)
        return (lo <= X.truth) & (X.truth <= hi), hi - lo
    z = 1.645 if level == 0.90 else 1.96
    lo, hi = X[f"{m}_trend"] - z * X[f"{m}_sigma"], X[f"{m}_trend"] + z * X[f"{m}_sigma"]
    return (lo <= X.truth) & (X.truth <= hi), hi - lo


def _join90(X, work, d, keys):
    """Join fgta_wq's 90% interval from the rerun; its p-values must equal the first run's."""
    R = _load(work / d)[keys + ["f_p", "f_lo90", "f_hi90"]].rename(columns={"f_p": "f_p_rerun"})
    X = X.merge(R, on=keys, how="left", validate="one_to_one")
    if X.f_lo90.isna().any() or not np.allclose(X.f_p, X.f_p_rerun):
        raise SystemExit(f"90% rerun incomplete or not identical in {d}")
    return X


def _eqfp(Z, P, m, rng=None):
    """Detection at equal false positives: alpha = the method's own 5% quantile of p under the matching null."""
    a = np.quantile(Z[f"p_{m}"].to_numpy(), 0.05)
    return float((P[f"p_{m}"].to_numpy() <= a).mean())


def score(work: Path):
    rng = np.random.default_rng(20261228)
    out = []
    pr = lambda s="": out.append(s)                       # noqa: E731
    pr("fgta_wq against Hector (HECTOR_PROTOCOL.md): scores")
    # ---------------------------------------------------------------- H1
    X, nd = _paired_drop(_load(work / "h1"), [])
    X = _join90(X, work, "h1_f90", ["kind", "noise", "years", "i"])
    pr(f"\nH1 simulation: {len(X) + nd} records, {nd} dropped for a failed fit (any method)")
    for m in METHODS:
        if m != "F":
            pr(f"  {METHODS[m]}: failed {int(X.get(f'{m}_error', pd.Series(dtype=str)).notna().sum())} (after the drop)")
    Z = X[X.kind == "zero"]
    pr("\n=== C1: false positives at alpha = 0.05 (calibrated: 3.5-7.5%); per noise and length, 400 records")
    pr("  " + "noise      years " + " ".join(f"{m:>7s}" for m in METHODS) + "   plug-in(F)")
    c1 = {m: [] for m in METHODS}
    for (nz, yy), g in Z.groupby(["noise", "years"], sort=False):
        r = {m: (g[f"p_{m}"] <= 0.05).mean() for m in METHODS}
        crit = nz != "ts_long"
        for m in METHODS:
            if crit:
                c1[m].append(LO <= r[m] <= HI)
        pr(f"  {nz:10s} {yy:3d}   " + " ".join(f"{100 * r[m]:6.1f}{'' if (LO <= r[m] <= HI) else '*'}"
                                         for m in METHODS) + f"   {100 * (g.f_p_plugin <= 0.05).mean():6.1f}"
           + ("" if crit else "   (reported only)"))
    pr("  * outside 3.5-7.5%.  Criterion cells inside the band: " +
       ", ".join(f"{m} {sum(v)}/{len(v)}" for m, v in c1.items()))
    pr("\n=== C3 (H1): detection at equal false positives (alpha = each method's 5% quantile under the cell's null)")
    c3 = []
    P = X[X.kind == "power"]
    for (nz, yy), g in P.groupby(["noise", "years"], sort=False):
        z = Z[(Z.noise == nz) & (Z.years == yy)]
        det = {m: _eqfp(z, g, m) for m in METHODS}
        bs = []
        for _ in range(2000):
            zi, gi = z.iloc[rng.integers(0, len(z), len(z))], g.iloc[rng.integers(0, len(g), len(g))]
            bs.append(_eqfp(zi, gi, "hmPL") - _eqfp(zi, gi, "F"))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        c3.append(hi >= 0)
        pr(f"  {nz:10s} {yy:3d}  " + "  ".join(f"{m} {100 * det[m]:5.1f}" for m in METHODS) +
           f"   hmPL - F {100 * (det['hmPL'] - det['F']):+5.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})")
    for lev in (0.90, 0.95):
        pr(f"\n=== C4 (H1): coverage of the true trend by the {lev:.0%} interval, and median width (trend-free / power)"
           + ("  [the protocol's level]" if lev == 0.90 else "  [also reported]"))
        for m in METHODS:
            cz, wz = _cover(Z, m, lev)
            cp, wp = _cover(P, m, lev)
            pr(f"  {METHODS[m]:52s} coverage {100 * cz.mean():5.1f}% (zero) {100 * cp.mean():5.1f}% (power); "
               f"median width {wz.median():.4f} / {wp.median():.4f}")
        pr("  by length, coverage on trend-free records: " + "; ".join(
            f"{yy}y " + " ".join(f"{m} {100 * _cover(Z[Z.years == yy], m, lev)[0].mean():.1f}"
                                 for m in ("F", "hmPL", "hdPL")) for yy in SIM_LENGTHS))
    pr("\n=== C5 (H1): beta against the generator's low-frequency beta (trend-free records)")
    import long_record as lr
    Z = Z.copy()
    Z["b_true"] = Z.noise.map(lambda n: lr.NOISES[n][1][0])
    for nz, g in Z.groupby("noise", sort=False):
        pr(f"  {nz:10s} truth {g.b_true.iloc[0]:.2f}  " + "  ".join(
            f"{k} bias {np.mean(g[c] - g.b_true):+.2f} rmse {np.sqrt(np.mean((g[c] - g.b_true) ** 2)):.2f}"
            for k, c in (("F", "f_beta"), ("hmPL", "hmPL_beta"), ("hdPL", "hdPL_beta"))))
    pr(f"  share of fits at Hector's upper bound (beta >= 0.997): monthly {100 * (Z.hmPL_beta >= 0.997).mean():.1f}%, "
       f"daily {100 * (Z.hdPL_beta >= 0.997).mean():.1f}%")
    # ---------------------------------------------------------------- H2
    Y, nd2 = _paired_drop(_load(work / "h2"), [])
    Y = _join90(Y, work, "h2_f90", ["kind", "template", "draw"])
    pr(f"\nH2 real-residual nulls: {len(Y) + nd2} records ({Y.template.nunique()} templates), {nd2} dropped")
    Zr, Pr = Y[Y.kind == "zero"], Y[Y.kind == "power"]
    tids = Zr.template.unique()
    pr("\n=== C2: false positives at alpha = 0.05 on the 120 templates' real residuals (95% interval resampling templates)")
    c2 = {}
    for m in METHODS:
        rej = (Zr[f"p_{m}"] <= 0.05).to_numpy().astype(float)
        tt = Zr.template.to_numpy()
        idx = {k: np.flatnonzero(tt == k) for k in tids}
        bs = [np.mean(np.concatenate([rej[idx[k]] for k in rng.choice(tids, tids.size)])) for _ in range(2000)]
        lo, hi = np.quantile(bs, [0.025, 0.975])
        c2[m] = LO <= rej.mean() <= HI
        pr(f"  {METHODS[m]:52s} {100 * rej.mean():5.1f}% ({100 * lo:4.1f}-{100 * hi:4.1f})  "
           f"{'calibrated' if c2[m] else 'OUTSIDE 3.5-7.5%'}")
    pr(f"  fgta_wq plug-in p (noise treated as known, reported only): {100 * (Zr.f_p_plugin <= 0.05).mean():.1f}%")
    pr("\n=== C3 (H2): detection at equal false positives, paired difference resampling templates")
    det = {m: _eqfp(Zr, Pr, m) for m in METHODS}
    bs = []
    iz = {k: np.flatnonzero(Zr.template.to_numpy() == k) for k in tids}
    ip = {k: np.flatnonzero(Pr.template.to_numpy() == k) for k in tids}
    az = {m: Zr[f"p_{m}"].to_numpy() for m in ("F", "hmPL")}
    ap = {m: Pr[f"p_{m}"].to_numpy() for m in ("F", "hmPL")}
    for _ in range(2000):
        s = rng.choice(tids, tids.size)
        jz = np.concatenate([iz[k] for k in s])
        jp = np.concatenate([ip[k] for k in s])
        d = [float((ap[m][jp] <= np.quantile(az[m][jz], 0.05)).mean()) for m in ("hmPL", "F")]
        bs.append(d[0] - d[1])
    lo, hi = np.quantile(bs, [0.025, 0.975])
    c3.append(hi >= 0)
    pr("  " + "  ".join(f"{m} {100 * det[m]:5.1f}" for m in METHODS) +
       f"   hmPL - F {100 * (det['hmPL'] - det['F']):+5.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})")
    pr("  at alpha = 0.05 as stated: " + "  ".join(f"{m} {100 * (Pr[f'p_{m}'] <= 0.05).mean():5.1f}" for m in METHODS))
    for lev in (0.90, 0.95):
        pr(f"\n=== C4 (H2): coverage and median width of the {lev:.0%} interval")
        for m in METHODS:
            cz, wz = _cover(Zr, m, lev)
            cp, wp = _cover(Pr, m, lev)
            pr(f"  {METHODS[m]:52s} coverage {100 * cz.mean():5.1f}% (zero) {100 * cp.mean():5.1f}% (power); "
               f"median width {wz.median():.4f}")
    pr("  beta (median over records): " + "  ".join(f"{k} {Zr[c].median():.2f}" for k, c in
                                                  (("F", "f_beta"), ("hmPL", "hmPL_beta"), ("hdPL", "hdPL_beta"))))
    # ---------------------------------------------------------------- what follows
    pr("\n=== What follows (fixed in the protocol; primary Hector = monthly grid, power law + white)")
    hcal = all(c1["hmPL"]) and c2["hmPL"]
    pr(f"  Hector calibrated in every C1 criterion cell and in C2: {'yes' if hcal else 'no'} "
       f"(C1 {sum(c1['hmPL'])}/{len(c1['hmPL'])}, C2 {'in' if c2['hmPL'] else 'out of'} band)")
    pr(f"  C3: no detection loss against fgta_wq in {sum(c3)} of {len(c3)} comparisons")
    fout = [m for m in ("F",) if not (all(c1[m]) and c2[m])]
    pr(f"  fgta_wq calibrated in every C1 criterion cell and in C2: {'yes' if not fout else 'no'} "
       f"(C1 {sum(c1['F'])}/{len(c1['F'])}, C2 {'in' if c2['F'] else 'out of'} band)")
    if hcal and all(c3):
        pr("  -> Hector's model-based interval does as well for as-measured trends on monthly records; the bootstrap is "
           "justified by what Hector does not do, not by calibration")
    else:
        pr("  -> Hector is outside the band or loses detection where shown above; that is the evidence for the bootstrap")
    txt = "\n".join(out)
    print(txt)
    (work / "scores.txt").write_text(txt + "\n")


# ============================================================================ H3: beta (E6) in study 1
def _beta_one(job):
    out, key, t, y, origin = job
    fo = out / f"{key}.json"
    if fo.exists():
        return
    warnings.simplefilter("ignore")
    res = dict(key=key, n=int(len(t)))
    for e, g in (("E6", "monthly"), ("E6d", "daily")):
        h = hector_safe(t, y, grid=g, noise="PL", origin=origin, mean="intercept")
        res[e] = h.get("beta")
        res[e + "_error"] = h.get("error", "")
    fo.write_text(json.dumps(res))


def beta(work: Path, design: str, src: Path, workers: int):
    """design s2: study 1's S2 series (regenerated from their seeds; src = the head-to-head work directory);
    design real: study 1's real subsamples (src = the folder with series.csv and reference.csv)."""
    import beta_estimators as be
    out = work / f"h3_{design}"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if design == "s2":
        be.template_days(src)
        o = pd.Timestamp("1992-10-01")
        for k in be._keys("s2"):
            if not (out / f"{k}.json").exists():
                tt, yy = be._series("s2", k)
                jobs.append((out, k, tt, yy, o))
    else:
        ref = pd.read_csv(src / "reference.csv", dtype={"site": str}).set_index("site")
        D = pd.read_csv(src / "series.csv")
        for k, g in D.groupby("key"):
            if not (out / f"{k}.json").exists():
                jobs.append((out, k, g.t.to_numpy(float), g.y.to_numpy(float),
                             pd.Timestamp(ref.loc[k.split("_")[1], "start"])))
    print(f"H3 {design}: {len(jobs)} series to do", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=20) as ex:
        list(ex.map(_beta_one, jobs, chunksize=4))
    print("done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a[0] == "gate":
        gate(Path(a[1]))
    elif a[0] == "gate_own_model":
        gate_own_model(Path(a[1]))
    elif a[0] == "sim":
        sim(Path(a[1]), int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "real":
        real(Path(a[1]), Path(a[2]), int(a[3]) if len(a) > 3 else 4)
    elif a[0] == "rerun90":
        rerun90(Path(a[1]), int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "score":
        score(Path(a[1]))
    elif a[0] == "beta":
        beta(Path(a[1]), a[2], Path(a[3]), int(a[4]) if len(a) > 4 else 4)
    else:
        raise SystemExit(__doc__)
