"""Can New Zealand's monitoring detect a 30% fall? (validation/nz/MONITORING_POWER_PROTOCOL.md)

Usage
    python monitoring_power.py gate    OUT [workers]             the formula against gw-detect-power (pip: komanawa-gw-detect-power)
    python monitoring_power.py fit     CACHE OUT [workers]       noise of the set A records (FGTA_SITES=lawa)
    python monitoring_power.py power   OUT [workers]             parts 1 and 2 (after fit)
    python monitoring_power.py check   OUT [workers]             the formulas against simulation, 30 records
    python monitoring_power.py package OUT [workers]             fgta_wq's own test, 100 records
    python monitoring_power.py decades CSVDIR OUT [workers]      part 3 (set C)
    python monitoring_power.py score   OUT SITES                 tables and decisions (SITES: the LAWA sites.csv)
Each stage writes one monitoring_power_*_rows.csv.gz to OUT.
"""
from __future__ import annotations

import copy
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import linalg, stats

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "usgs"), str(HERE.parent)]
import fgta_wq as fw  # noqa: E402
from fgta_wq.covariance import acf_row, cov_matrix, lag_matrix  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

ALPHA = 0.05                                 # one-sided, towards a fall
POWER = 0.80
FALL = 0.30
YEARS = (5, 20)
MORE_YEARS = (5, 10, 15, 20, 25, 30, 40, 50)          # monthly sampling only
FREQS = (4, 12, 26, 52, 104, 364)
YEAR = 365.25
DAILY = 364
N_CHECK, N_CHECK_SIM = 30, 2000
N_PACKAGE, B = 100, 199
PACKAGE_PLANS = ((20, 12, 200), (5, 12, 200), (20, 52, 100))          # years, samples a year, datasets
JITTER = 1e-9
N_GATE_SIM = 4000
LEVEL = 10.0                                 # any level: the test sees only the slope and the noise
# Table S5 (median SD, natural log, no flow, all sites) and Table 2 (median samples a year for a 30% fall in 5 and 20
# years) of McDowell et al. (2024)
PUBLISHED = {"Clarity": (0.817, 104, 26), "NO3-N": (0.874, 56, 26), "NH4-N": (0.502, 26, 12), "TN": (0.503, 26, 12),
             "DRP": (0.474, 26, 12), "TP": (0.630, 52, 12), "Turbidity": (1.010, 364, 52), "E. coli": (1.349, 364, 52)}


def seed(*a):
    return zlib.crc32(("monitoring power " + " ".join(map(str, a))).encode())


# ---------------------------------------------------------------- independent noise: McDowell et al.'s calculation
def claimed_power(sd, n, fall=FALL, alpha=ALPHA, n_par=2):
    """One-sided power of ordinary regression for a straight fall, independent noise (sd in natural-log units)."""
    d = np.log(1 - fall) / (sd * np.sqrt(12.0 / n))
    return stats.nct.cdf(stats.t.ppf(alpha, n - n_par), n - n_par, d)


# ---------------------------------------------------------------- noise of a record
def noise_cov(kind, p, lags):
    """Covariance at integer-day lags of a fitted noise model; p = (shape, signal variance, nugget variance)."""
    shape, v, nug = p
    if kind == "I":
        R = np.zeros(lags.shape)
    elif kind == "C":
        R = v * np.exp(-lags / shape)
    else:
        R = v * acf_row(shape)[lags]
    return R + nug * (lags == 0)


def fit_noise(t, y, X):
    """The three noise models fitted to y on X (X includes the trend). 1/f and AR(1) by REML, each plus a nugget."""
    from baselines import FRACS, TAUS
    n, k = X.shape
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    out = {"I": (0.0, 0.0, float(r @ r / (n - k)))}
    lag, best = lag_matrix(t), None
    for tau in TAUS:
        R = np.exp(-lag / tau)
        for f in FRACS:
            cf = linalg.cho_factor((1 - f) * R + f * np.eye(n) + JITTER * np.eye(n), lower=True)
            KX = linalg.cho_solve(cf, X)
            A = X.T @ KX
            e = y - X @ np.linalg.solve(A, KX.T @ y)
            q = e @ linalg.cho_solve(cf, e)
            ll = -0.5 * (2 * np.log(np.diag(cf[0])).sum() + np.linalg.slogdet(A)[1] + (n - k) * np.log(q))
            if best is None or ll > best[0]:
                best = (ll, float(tau), (1 - f) * q / (n - k), f * q / (n - k))
    out["C"] = best[1:]
    m = fw.NoiseModel.from_record(t, y, X[:, :-1])
    a, nug = m.scales()
    out["F"] = (m.beta, a, nug)
    return out, m


# ---------------------------------------------------------------- a planned schedule
def plan_days(years, freq):
    n = years * freq
    return np.arange(n, dtype=float) if freq == DAILY else np.rint(np.arange(n) * YEAR / freq)


def plan_design(years, freq):
    """Level, season and trend (last column: the share of the fall reached)."""
    t = plan_days(years, freq)
    return t, np.column_stack([np.ones(t.size), harmonics(t, 1 if freq < 5 else 2), t / (years * YEAR)])


@lru_cache(maxsize=4)
def _plan(years, freq):
    t, X = plan_design(years, freq)
    W = X @ np.linalg.inv(X.T @ X)
    return t, X, W, None if freq == DAILY else lag_matrix(t)


def variances(kind, p, years, freq):
    """(SD of the regression slope, the SD regression reports, SD of the GLS slope) for the total change."""
    t, X, W, lags = _plan(years, freq)
    n, k = X.shape
    w = W[:, -1]
    if kind == "I":                                      # all three are the textbook standard error
        return (float(np.sqrt(p[2] * np.linalg.inv(X.T @ X)[-1, -1])),) * 3
    if freq == DAILY:                                    # consecutive days: Toeplitz
        c = noise_cov(kind, p, np.arange(n))
        c[0] += JITTER * c[0]
        SW = linalg.matmul_toeplitz(c, np.column_stack([w, X]))
        SiX = linalg.solve_toeplitz(c, X)
        tr, Sw, SX = n * c[0], SW[:, 0], SW[:, 1:]
    else:
        S = noise_cov(kind, p, lags)
        S[np.diag_indices(n)] *= 1 + JITTER
        Sw, SX = S @ w, S @ X
        SiX = linalg.cho_solve(linalg.cho_factor(S, lower=True), X)
        tr = np.trace(S)
    s2 = (tr - np.trace(W.T @ SX)) / (n - k)            # expected residual variance of ordinary regression
    return (float(np.sqrt(w @ Sw)), float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[-1, -1])),
            float(np.sqrt(np.linalg.inv(X.T @ SiX)[-1, -1])))


def powers(v, n, k, fall=FALL, alpha=ALPHA):
    sd, rep, gls = v
    d, c, z = np.log10(1 - fall), stats.t.ppf(alpha, n - k), stats.norm.ppf(alpha)
    return dict(actual=stats.norm.cdf((c * rep - d) / sd), false=stats.norm.cdf(c * rep / sd),
                honest=stats.norm.cdf(z - d / sd), best=stats.norm.cdf(z - d / gls), sd=sd, reported=rep, gls=gls)


# ---------------------------------------------------------------- stages
def fit_one(a):
    import trend_designs as td
    (w, q, lab, sp), cache = a
    d = td.load(w, q, sp, cache)
    if d is None:
        return []
    t, y, X, _ = d
    out = []
    for nm, des in (("raw", "raw"), ("flow", "flow_drift")):
        f, m = fit_noise(t, y, np.column_stack([X[des], trend_column(t)]))
        row = dict(site=lab, species=sp, design=nm, n=t.size, white_share=m.white_share)
        for kind, p in f.items():
            row.update({f"{kind}_shape": p[0], f"{kind}_v": p[1], f"{kind}_nug": p[2]})
        out.append(row)
    return out


def par(row, kind):
    return tuple(float(row[f"{kind}_{c}"]) for c in ("shape", "v", "nug"))


def power_one(a):
    row, kind, years, freq = a
    k = plan_design(years, min(freq, 52))[1].shape[1]
    r = powers(variances(kind, par(row, kind), years, freq), years * freq, k)
    if kind == "I":                                      # the exact (noncentral t) power of the regression test
        sd = np.sqrt(par(row, kind)[2]) * np.log(10)
        r.update(actual=claimed_power(sd, years * freq, n_par=k), false=ALPHA)
    return dict(site=row["site"], species=row["species"], design=row["design"], noise=kind, years=years, freq=freq, **r)


def check_one(a):
    row, kind, years, freq = a
    rng = np.random.default_rng(seed("check", row["site"], row["species"], kind, years))
    t, X, W, lags = _plan(years, freq)
    n, k = X.shape
    L = np.linalg.cholesky(noise_cov(kind, par(row, kind), lags) + 1e-10 * np.eye(n))
    e = L @ rng.standard_normal((n, N_CHECK_SIM))
    b = W.T @ e
    se = np.sqrt(((e - X @ b) ** 2).sum(0) / (n - k) * np.linalg.inv(X.T @ X)[-1, -1])
    c, d = stats.t.ppf(ALPHA, n - k), np.log10(1 - FALL)
    f = powers(variances(kind, par(row, kind), years, freq), n, k)
    return dict(site=row["site"], species=row["species"], noise=kind, years=years, sim_false=(b[-1] / se < c).mean(),
                sim_actual=((b[-1] + d) / se < c).mean(), false=f["false"], actual=f["actual"])


@lru_cache(maxsize=1)
def _engine(years, freq):
    t, X = plan_design(years, freq)
    return t, X, fw.FractalEngine(t, np.random.default_rng(0).standard_normal(t.size), X[:, :-1], X[:, -1:])


def package_one(a):
    """Power and false-alarm rate of fgta_wq's own test (one-sided ALPHA: two-sided 2 ALPHA and the sign)."""
    row, years, freq, n_sim = a
    rng = np.random.default_rng(seed("package", row["site"], row["species"], years, freq))
    t, X, eng = _engine(years, freq)
    beta, v, nug = par(row, "F")
    bi = int(np.argmin(np.abs(eng.betas - beta)))
    C = eng.U0.T @ cov_matrix(float(eng.betas[bi]), lag_matrix(t)) @ eng.U0
    s2 = v * np.trace(C) / eng.m0
    Z = eng.simulate_contrasts(bi, nug / s2, s2, None, n_sim, rng)
    d, hit, false = np.log10(1 - FALL), 0, 0
    for j in range(n_sim):
        e = copy.copy(eng)
        e.z = Z[:, j]
        r = fw.signal_test(t, None, X[:, :-1], X[:, -1], B=B, rng=rng, engine=e)
        c = r.critical(2 * ALPHA)
        false += r.t < -c
        hit += r.t + d / r.se < -c
    return dict(site=row["site"], species=row["species"], years=years, freq=freq, beta=beta, n_sim=n_sim,
                power=hit / n_sim, false=false / n_sim)


def decades_one(f):
    import trend_continuation as tc
    import trend_continuation_stage2 as s2
    f = Path(f)
    d = tc.nz_raw(f)
    ms = [None if d is None else tc.monthly(d, *tc.NZ_WINDOWS[w]) for w in (1, 2)]
    if any(m is None or len(m) < s2.MIN_FRESH for m in ms):
        return []
    (t1, y1, _), (t2, y2, _) = (s2.arrays(m, True) for m in ms)
    Xs = [np.column_stack([np.ones(t.size), harmonics(t, 2), trend_column(t)]) for t in (t1, t2)]
    fits, _ = fit_noise(t1, y1, Xs[0])
    site, suffix = f.stem.split("__")
    out = dict(record=f.stem, site=site, indicator=tc.INDICATORS[suffix], n1=t1.size, n2=t2.size)
    lags = lag_matrix(np.concatenate([t1, t2]))
    for kind, p in fits.items():
        S = noise_cov(kind, p, lags)
        S[np.diag_indices(len(S))] *= 1 + JITTER
        n1, w = t1.size, []
        for X, B_ in zip(Xs, (S[:n1, :n1], S[n1:, n1:])):
            SiX = np.linalg.solve(B_, X)
            w.append((SiX @ np.linalg.inv(X.T @ SiX))[:, -1])
        g = np.concatenate([-w[0], w[1]])
        out.update({f"{kind}_diff": g @ np.concatenate([y1, y2]), f"{kind}_sd": np.sqrt(g @ S @ g), f"{kind}_shape": p[0]})
    return [out]


def gate_one(a):
    from komanawa.gw_detect_power import DetectionPowerSlope
    nm, sd, years, freq = a
    n = years * freq
    dp = DetectionPowerSlope(significance_mode="linear-regression", nsims=N_GATE_SIM, min_p_value=2 * ALPHA,
                             expect_slope=-1, efficent_mode=False, ncores=1)
    r = dp.power_calc(idv=nm, error=sd, true_conc_ts=LEVEL + np.linspace(0, np.log(1 - FALL), n), seed=seed("gate", nm, n))
    return dict(indicator=nm, years=years, freq=freq, package=float(r["power"]) / 100, formula=claimed_power(sd, n))


def run(fn, work, workers, chunk=4):
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(fn, work, chunksize=chunk), 1):
            rows += r if isinstance(r, list) else [r]
            if i % 500 == 0:
                print(i, "of", len(work), flush=True)
    return rows


def rows_file(out, name):
    return Path(out) / f"monitoring_power_{name}_rows.csv.gz"


def read(out, name):
    return pd.read_csv(rows_file(out, name), keep_default_na=False, na_values=["", "nan", "NaN"])


def main():
    stage, a = sys.argv[1], sys.argv[2:]
    limit = int(os.environ.get("POWER_LIMIT", "0")) or None            # a few records, for a trial of the code
    if stage == "score":
        import monitoring_power_score
        return monitoring_power_score.main(Path(a[0]), Path(a[1]))
    out = Path(a[1] if stage in ("fit", "decades") else a[0])
    out.mkdir(parents=True, exist_ok=True)
    w = int(a[-1]) if a[-1].isdigit() else 4
    if stage == "gate":
        rows = run(gate_one, [(k, v[0], y, f) for k, v in PUBLISHED.items() for y in YEARS for f in FREQS], w, 1)
    elif stage == "fit":
        import usgs_data as ud
        js = [(x, y, lab, sp) for x, y, lab in ud.SITES for sp in ud.SPECIES if not ud.left_out(lab, sp, "placebo")]
        rows = run(fit_one, [(j, Path(a[0])) for j in js][:limit], w)
    elif stage == "decades":
        import trend_continuation_stage2 as s2
        rows = run(decades_one, [str(f) for f in s2.nz_pairs(Path(a[0]))][:limit], w)
    else:
        F = read(out, "fit")
        recs = F.to_dict("records")[:limit]
        raw = [r for r in recs if r["design"] == "raw"]
        rng = np.random.default_rng(seed(stage, "records"))
        if stage == "power":
            work = [(r, "I", y, f) for y in YEARS for f in FREQS for r in recs]
            work += [(r, k, y, f) for y in YEARS for f in FREQS for k in "CF" for r in recs]
            work += [(r, k, y, 12) for y in MORE_YEARS if y not in YEARS for k in "CF" for r in recs]
            rows = run(power_one, work, w, 32)
        elif stage == "check":
            pick = rng.permutation(len(raw))[:N_CHECK]
            rows = run(check_one, [(raw[i], k, y, 12) for y in YEARS for k in "CF" for i in pick], w)
        else:
            pick = rng.permutation(len(raw))[:limit or N_PACKAGE]
            rows = run(package_one, [(raw[i], *p) for p in PACKAGE_PLANS for i in pick], w, 5)
    pd.DataFrame(rows).to_csv(rows_file(out, stage), index=False, float_format="%.6g")
    print("done", stage, len(rows), flush=True)


if __name__ == "__main__":
    main()
