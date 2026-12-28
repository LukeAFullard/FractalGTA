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
  python -I hector_compare.py beta W [workers]          H3: Hector's beta (E6) on study 1's records and cells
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
B = 199
MJD0 = 51818.0                    # MJD of 2000-10-01, the simulators' origin
MONTH = 30.4375
SIM_NOISES = ("pl10", "pl15", "ts_typical", "ts_flat", "ts_offgrid", "ts_steep", "steep0", "smooth", "ts_long")
POWER_NOISES = ("pl10", "ts_typical", "ts_flat", "ts_steep")
SIM_LENGTHS, SIM_NULL, SIM_POWER = (5, 10, 20), 400, 200
CHUNK = 25


def harm(t):
    w = 2 * np.pi * t / 365.25
    return np.column_stack([np.ones_like(t), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])


# ============================================================================ Hector
def hector_fit(t_days, y, grid="monthly", noise="PL", origin=pd.Timestamp("2000-10-01")):
    """One Hector estimatetrend fit. t_days: days since origin; y: values. Returns trend per year, its sigma,
    beta of the power-law (or GGM) component, and the white fraction."""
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
                f.write("DataFile x.mom\nDataDirectory ./\nOutputFile out.mom\nDegreePolynomial 1\n"
                        "interpolate no\nperiodicsignals 365.25 182.625\nestimateoffsets no\n"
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
    return dict(trend=float(out["trend"]), sigma=float(out["trend_sigma"]), beta=beta,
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
                    lo=float(o.ci95[0]), hi=float(o.ci95[1]), beta=float(o.fit_h1.beta))
    except Exception as ex:            # noqa: BLE001
        return dict(error=repr(ex)[:160])


def both(t, y, seed, truth_per_year, daily):
    from scipy.stats import norm
    row = dict(truth=truth_per_year, n=int(t.size))
    f = fgta_fit(t, y, seed)
    for k, v in f.items():
        row[f"f_{k}"] = v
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
    fo = work / "h1" / f"{kind_}_{noise}_{years}_{c0}.csv"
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


def sim(work: Path, workers: int):
    daily = daily_on(work)
    jobs = [(work, "null", nz, yy, c, c + CHUNK, daily) for nz in SIM_NOISES for yy in SIM_LENGTHS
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
    fo = work / "h2" / f"{kind_}_{tid}_{draw}.csv"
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
    jobs = [(work, tid, d, k, daily) for k in ("null", "power") for tid in ids for d in range(3)]
    jobs = [j for j in jobs if not (work / "h2" / f"{j[3]}_{j[1]}_{j[2]}.csv").exists()]
    print(f"H2 records to do: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=8) as ex:
        for _ in ex.map(real_chunk, jobs, chunksize=1):
            pass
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
    else:
        raise SystemExit(__doc__)
