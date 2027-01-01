"""Why do trends change more between decades than the noise model allows? (validation/nz/DECADE_MISSES_PROTOCOL.md)

Usage
    python decade_misses.py prep-nz  CSVDIR OUT               the 1,473 New Zealand pairs (LAWA csv files)
    python decade_misses.py prep-nzf CACHE OUT                North Island records with flow (FGTA_SITES=lawa)
    python decade_misses.py prep-us  NATIONAL OUT [workers]   US pairs (samples of Oelsner et al. 2017: data/, flow/)
    python decade_misses.py fit      OUT SET [workers]        real pairs: z and fitted noise (SET: nz, nzf or us)
    python decade_misses.py same     OUT SET [workers]        benchmark with one beta per indicator
    python decade_misses.py spread   OUT SET [workers]        benchmark with the corrected and the as-fitted spread
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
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
from baselines import FRACS, TAUS  # noqa: E402
from fgta_wq.covariance import acf_row, lag_matrix  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

LEVEL = 0.05                                 # two-sided: a miss is |z| beyond the normal quantile
B = 200                                      # simulated pairs of decades per record
MIN_MONTHS = 60
JITTER = 1e-9                                # as in monitoring_power.py
DECIMALS_Q = 0.90
MIN_GROUP = 10                               # indicators with fewer records take the spread ratio of the whole set
US_WINDOWS = ((1983, 1992), (1993, 2002), (2003, 2012))              # water years
NZF_WINDOWS = (("2004-04-01", "2014-03-31"), ("2014-04-01", "2024-03-31"))
Z_MISS = stats.norm.ppf(1 - LEVEL / 2)
MODELS = ("F", "C", "I", "Ff", "Fb")         # 1/f; AR(1); independent; 1/f with flow terms; 1/f backwards


def seed(*a):
    return zlib.crc32(("decade misses " + " ".join(map(str, a))).encode())


# ---------------------------------------------------------------- data
def decimals(v):
    s = [f"{x:.10g}" for x in v]
    return float(np.quantile([len(x.split(".")[1]) if "." in x else 0 for x in s], DECIMALS_Q))


def pair(country, record, site, indicator, region, m1, m2, which=1, flow=None):
    """m1, m2: one decade each, columns time and value (natural units)."""
    epoch = pd.Timestamp("1970-01-01")
    t = [((m.time.dt.normalize() - epoch).dt.days).to_numpy(float) for m in (m1, m2)]
    return dict(country=country, record=record, site=site, indicator=indicator, region=region, which=which, t=t,
                y=[np.log10(m.value.to_numpy(float)) for m in (m1, m2)], flow=flow,
                dec=[decimals(m.value) for m in (m1, m2)])


def prep_nz(csvdir: Path):
    import trend_continuation as tc
    import trend_continuation_stage2 as s2
    reg = pd.read_csv(csvdir / "sites.csv", keep_default_na=False, na_values=["", "nan", "NaN"])
    reg = reg.drop_duplicates("LAWASiteID").set_index("LAWASiteID")["Region"]
    out = []
    for f in s2.nz_pairs(csvdir):
        d = tc.nz_raw(f)
        ms = [None if d is None else tc.monthly(d, *tc.NZ_WINDOWS[w]) for w in (1, 2)]
        if any(m is None or len(m) < MIN_MONTHS for m in ms):
            continue
        site, suffix = f.stem.split("__")
        out.append(pair("nz", f.stem, site, tc.INDICATORS[suffix], reg[site], *ms))
    return out


def flow_columns(qday, q, days):
    """Flow terms of the `flow_drift` design on the sample days; None if the flow record does not cover them."""
    try:
        X = fw.flow_features(qday, q, days.astype(int), taus=(90.0, 1095.0), cq_drift=True)["flow"]
    except (ValueError, IndexError, KeyError):
        return None
    return X if np.isfinite(X).all() else None


def prep_nzf(cache: Path):
    import trend_designs as td
    import usgs_data as ud
    out, epoch = [], pd.Timestamp("1970-01-01")
    for x, q, lab in ud.SITES:
        for sp in ud.SPECIES:
            if ud.left_out(lab, sp, "placebo"):
                continue
            data = ud.load_series(x, q, sp, cache)
            if data is None:
                continue
            g, t, y = data[:3]
            time = epoch + pd.to_timedelta(t, unit="D")
            idx = [np.flatnonzero((time >= a) & (time <= b)) for a, b in NZF_WINDOWS]
            if any(i.size < MIN_MONTHS or g.censored.to_numpy(bool)[i].any() for i in idx):
                continue
            X = td.load(x, q, sp, cache)[2]["flow_drift"][:, 5:]                # without level and season
            out.append(dict(country="nzf", record=f"{lab}_{sp}", site=lab, indicator=sp, region=None, which=1,
                            t=[t[i] for i in idx], y=[y[i] for i in idx], flow=[X[i] for i in idx],
                            dec=[decimals(g.value.to_numpy()[i]) for i in idx]))
    pairs = pd.read_csv(cache / "lawa_sites_paired.csv", dtype=str)
    return out, pairs


def prep_us_one(a):
    import national_trends as nt
    import trend_continuation as tc
    import usgs_data as ud
    f, flowdir = a
    used = {s for w, q, _ in ud.SITES + ud.HOLDOUT_SITES for s in (w, q)}
    param, site = f.stem[: -len("_Sample")].split("_", 1)
    d = pd.read_csv(f)
    info = nt.info_for(f.parents[1], site, param)
    gauge = nt.gauge_id(info["Gage_number"])
    if site in used or gauge in used or site.split("_")[-1] in used:
        return []
    d = pd.DataFrame(dict(time=pd.to_datetime(d.Date), value=d.ConcAve.astype(float), censored=d.Uncen == 0))
    ms = [tc.monthly(d, f"{a - 1}-10-01", f"{b}-09-30") for a, b in US_WINDOWS]
    ok = [m is not None and len(m) >= MIN_MONTHS for m in ms]
    out, q = [], None
    for w in range(len(ms) - 1):
        if not (ok[w] and ok[w + 1]):
            continue
        q = nt.daily_flow(flowdir, gauge) if q is None else q
        p = pair("us", f"{site}_{param}_{w + 1}", site, param, info["state_cd"], ms[w], ms[w + 1], w + 1)
        if q is not None:
            X = flow_columns(q.day.to_numpy(), q.q.to_numpy(float), np.concatenate(p["t"]))
            if X is not None:
                p["flow"] = [X[: p["t"][0].size], X[p["t"][0].size:]]
        out.append(p)
    return out


# ---------------------------------------------------------------- scoring one pair of decades
def design(t, flow=None):
    """Level, season, (flow terms,) trend."""
    return np.column_stack([np.ones(t.size), harmonics(t, 2), *([] if flow is None else [flow]), trend_column(t)])


class Scorer:
    """Fits a noise model to the first decade of each column of Y and scores the change of trend to the second."""

    def __init__(self, p, kind):
        a, b = (1, 0) if kind == "Fb" else (0, 1)
        fl = p["flow"] if kind == "Ff" else [None, None]
        self.kind, self.t = kind[0], [p["t"][a], p["t"][b]]
        self.X = [design(self.t[0], fl[a]), design(self.t[1], fl[b])]
        self.n1 = self.t[0].size
        self.y = np.concatenate([p["y"][a], p["y"][b]])[:, None]
        self.lags, self.cache = lag_matrix(np.concatenate(self.t)), {}
        X1 = self.X[0]
        if self.kind == "F":
            self.eng = fw.FractalEngine(self.t[0], self.y[: self.n1, 0], X1[:, :-1], X1[:, -1:])
            self.grid = (self.eng.betas, self.eng.etas)
        elif self.kind == "C":
            self.grid = (TAUS, FRACS)
            n, k = X1.shape
            self.P, self.const = np.empty((TAUS.size, FRACS.size, n, n)), np.empty((TAUS.size, FRACS.size))
            lag = self.lags[:n, :n]
            for i, tau in enumerate(TAUS):
                for j, f in enumerate(FRACS):
                    L = np.linalg.cholesky((1 - f) * np.exp(-lag / tau) + (f + JITTER) * np.eye(n))
                    W = linalg.solve_triangular(L, np.column_stack([X1, np.eye(n)]), lower=True)
                    Q, R = np.linalg.qr(W[:, :k])
                    E = W[:, k:] - Q @ (Q.T @ W[:, k:])
                    self.P[i, j] = E.T @ E
                    self.const[i, j] = -np.log(np.diag(L)).sum() - np.log(np.abs(np.diag(R))).sum()
        else:
            self.grid = (np.zeros(1), np.zeros(1))

    def loglik(self, Y1):
        """(log-likelihood, noise variance), each (shapes, nuggets, columns)."""
        n, k = self.X[0].shape
        if self.kind == "F":
            ll, _, _, s2 = self.eng.loglik_grid(self.eng._rotate(self.eng.U0.T @ Y1), True)
            return ll, s2
        if self.kind == "C":
            s2 = np.einsum("ijab,ac,bc->ijc", self.P, Y1, Y1, optimize=True) / (n - k)
            return self.const[:, :, None] - 0.5 * (n - k) * np.log(s2), s2
        r = Y1 - self.X[0] @ np.linalg.lstsq(self.X[0], Y1, rcond=None)[0]
        s2 = ((r ** 2).sum(0) / (n - k))[None, None]
        return np.zeros(s2.shape), s2

    def cov(self, i, j):
        """Covariance of both decades for unit noise variance at a grid point."""
        x, e = self.grid[0][i], self.grid[1][j]
        if self.kind == "F":
            K, U = acf_row(float(x))[self.lags], self.eng.U0
            S = K / (np.trace(U.T @ K[: self.n1, : self.n1] @ U) / U.shape[1])
            nug = e
        elif self.kind == "C":
            S, nug = (1 - e) * np.exp(-self.lags / x), e
        else:
            S, nug = np.zeros(self.lags.shape), 1.0
        S = S + nug * (self.lags == 0)
        S[np.diag_indices(len(S))] *= 1 + JITTER
        return S

    def contrast(self, i, j):
        """Weights of the change of trend (GLS in each decade) and its SD for unit noise variance."""
        if (i, j) not in self.cache:
            S, w, n = self.cov(i, j), [], self.n1
            for X, V in zip(self.X, (S[:n, :n], S[n:, n:])):
                A = linalg.cho_solve(linalg.cho_factor(V, lower=True), X)
                w.append(np.linalg.solve(X.T @ A, A.T)[-1])
            g = np.concatenate([-w[0], w[1]])
            self.cache[i, j] = g, np.sqrt(g @ S @ g)
        return self.cache[i, j]

    def score(self, Y):
        """(z, index of the fitted shape, index of the fitted nugget) of each column."""
        ll, s2 = self.loglik(Y[: self.n1])
        ns, ne, m = ll.shape
        i, j = np.unravel_index(ll.reshape(ns * ne, m).argmax(0), (ns, ne))
        z = np.empty(m)
        for a, b in set(zip(i.tolist(), j.tolist())):
            c = np.flatnonzero((i == a) & (j == b))
            g, sd = self.contrast(a, b)
            z[c] = g @ Y[:, c] / (sd * np.sqrt(s2[a, b, c]))
        return z, i, j

    def simulate(self, shape, rng):
        """B pairs of decades with the given shape, the nugget refitted to the record at that shape; no change of
        trend. Also the z of each with the noise known (a check: exactly standard normal)."""
        i = int(np.abs(np.log(self.grid[0]) - np.log(shape)).argmin() if self.kind == "C"
                else np.abs(self.grid[0] - shape).argmin())
        j = int(self.loglik(self.y[: self.n1])[0][i, :, 0].argmax())
        Y = np.linalg.cholesky(self.cov(i, j)) @ rng.standard_normal((self.y.size, B))
        g, sd = self.contrast(i, j)
        return Y, g @ Y / sd


def scatter_change(s, Y):
    """log10 ratio of the residual SD (level, season, trend) of the second decade to the first."""
    r, out = (Y[: s.n1], Y[s.n1:]), []
    for X, v in zip(s.X, r):
        e = v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        out.append(np.sqrt((e ** 2).sum(0) / (len(e) - X.shape[1])))
    return np.log10(out[1] / out[0])


def models(p):
    return [k for k in MODELS if k != "Ff" or p["flow"] is not None]


def fit_one(p):
    row = {k: p[k] for k in ("country", "record", "site", "indicator", "region", "which")}
    row.update(n1=p["t"][0].size, n2=p["t"][1].size, dec1=p["dec"][0], dec2=p["dec"][1], flow=p["flow"] is not None)
    for k in models(p):
        s = Scorer(p, k)
        z, i, j = s.score(s.y)
        row.update({f"{k}_z": z[0], f"{k}_shape": s.grid[0][i[0]], f"{k}_nug": s.grid[1][j[0]]})
        if k == "F":
            row["scatter"] = scatter_change(s, s.y)[0]
    return row


def sim_one(a):
    """a: (pair, its real z by model, {(model, version): shape})."""
    p, real, shapes = a
    row, keep, done = {k: p[k] for k in ("country", "record", "site", "indicator")}, {}, {}
    for (k, version), shape in shapes.items():
        if k not in done:
            done[k] = Scorer(p, k)
        s = done[k]
        Y, known = s.simulate(shape, np.random.default_rng(seed(p["country"], p["record"], k, version)))
        z, i, _ = s.score(Y)
        x = np.log10(s.grid[0][i]) if k == "C" else s.grid[0][i]
        row.update({f"{k}_{version}_miss": (np.abs(z) > Z_MISS).mean(), f"{k}_{version}_z2": (z ** 2).mean(),
                    f"{k}_{version}_known": (np.abs(known) > Z_MISS).mean(), f"{k}_{version}_x": x.mean(),
                    f"{k}_{version}_xvar": x.var(ddof=1)})
        if version == "fitted":
            row[f"{k}_own_p"] = (1 + (np.abs(z) >= abs(real[k])).sum()) / (B + 1)
        if version == "corrected" and k in ("F", "Ff"):
            keep[k] = np.round(100 * z).clip(-32000, 32000).astype(np.int16)
        if version == "corrected" and k == "F":
            row["scatter_sim"] = np.abs(scatter_change(s, Y)).mean()
    return row, keep


# ---------------------------------------------------------------- stages
def rows_file(out, st, what):
    return Path(out) / f"decade_misses_{st}_{what}_rows.csv.gz"


def read(out, st, what):
    return pd.read_csv(rows_file(out, st, what), keep_default_na=False, na_values=["", "nan", "NaN"],
                       dtype={"site": str, "region": str})


def medians(F, k):
    x = np.log10(F[f"{k}_shape"]) if k == "C" else F[f"{k}_shape"]
    return x, x.groupby(F.indicator).transform("median").where(x.notna())          # no flow: no flow model


def same_shapes(F):
    out = {}
    for k in MODELS:
        if f"{k}_shape" in F:
            _, m = medians(F, k)
            out[k, "same"] = 10 ** m if k == "C" else m
    return out


def spread_shapes(F, S, models=("F", "C", "Ff")):
    """Corrected: pulled towards the indicator's median until the spread is the observed one less the estimation
    error seen in "same"."""
    out, factors = {}, {}
    for k in models:
        if f"{k}_shape" not in F:
            continue
        x, m = medians(F, k)
        ok = x.notna()
        dev2 = ((x - x.groupby(F.indicator).transform("mean")) ** 2)[ok]
        g = pd.DataFrame(dict(ind=F.indicator[ok], obs=dev2, err=S[f"{k}_same_xvar"][ok]))
        t = g.groupby("ind").agg(n=("obs", "size"), obs=("obs", "sum"), err=("err", "mean"))
        t["obs"] /= (t.n - 1).clip(lower=1)
        allr = np.sqrt(max(0.0, 1 - g.err.mean() / (g.obs.sum() / (len(g) - len(t)))))
        f = np.sqrt((1 - t.err / t.obs).clip(lower=0))
        f = f.where(t.n >= MIN_GROUP, allr)
        factors[k] = f
        for version, v in (("corrected", m + F.indicator.map(f) * (x - m)), ("fitted", x)):
            out[k, version] = 10 ** v if k == "C" else v
    return out, pd.DataFrame(factors)


def run(fn, work, workers, chunk=4):
    out = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(fn, work, chunksize=chunk), 1):
            out.append(r)
            if i % 500 == 0:
                print(i, "of", len(work), flush=True)
    return out


def main():
    stage, a = sys.argv[1], sys.argv[2:]
    w = int(a[-1]) if a[-1].isdigit() else 4
    limit = int(os.environ.get("MISSES_LIMIT", "0")) or None          # a few records, for a trial of the code
    if stage.startswith("prep"):
        src, out, st = Path(a[0]), Path(a[1]), stage[5:]
        out.mkdir(parents=True, exist_ok=True)
        if st == "nz":
            P = prep_nz(src)
        elif st == "nzf":
            P, _ = prep_nzf(src)
        else:
            fs = sorted((src / "data" / "Sample").glob("*_Sample.csv"))
            P = [p for r in run(prep_us_one, [(f, src / "flow") for f in fs], w, 32) for p in r]
        (out / f"{st}_pairs.pkl").write_bytes(pickle.dumps(P))
        print("done", stage, len(P), "pairs", len({p["site"] for p in P}), "sites",
              sum(p["flow"] is not None for p in P), "with flow", flush=True)
        return
    out, st = Path(a[0]), a[1]
    P = pickle.loads((out / f"{st}_pairs.pkl").read_bytes())[:limit]
    if stage == "fit":
        pd.DataFrame(run(fit_one, P, w)).to_csv(rows_file(out, st, "fit"), index=False, float_format="%.6g")
    else:
        F = read(out, st, "fit")
        if stage == "same":
            shapes = same_shapes(F)
        else:
            shapes, factors = spread_shapes(F, read(out, st, "same"))
            factors.to_csv(out / f"decade_misses_{st}_spread_factors.csv", float_format="%.3f")
        work = []
        for i, p in enumerate(P):
            mine = {key: float(v.iloc[i]) for key, v in shapes.items() if np.isfinite(v.iloc[i])}
            work.append((p, {k: F[f"{k}_z"].iloc[i] for k in {key[0] for key in mine}}, mine))
        res = run(sim_one, work, w)
        pd.DataFrame([r for r, _ in res]).to_csv(rows_file(out, st, stage), index=False, float_format="%.6g")
        if stage == "spread":
            empty = np.full(B, np.iinfo(np.int16).min, np.int16)
            np.savez_compressed(out / f"decade_misses_{st}_z.npz",
                                **{k: np.array([q.get(k, empty) for _, q in res]) for k in ("F", "Ff")})
    print("done", stage, st, len(P), flush=True)


if __name__ == "__main__":
    main()
