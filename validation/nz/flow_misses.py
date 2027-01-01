"""Why do flow-adjusted trends change more between decades than the model allows? (validation/nz/FLOW_MISSES_PROTOCOL.md)

Usage, in this order (flow_misses_data.py makes OUT/flow_pairs.pkl)
    python flow_misses.py noise  OUT [workers]    noise fitted to the first decades only
    python flow_misses.py same   OUT [workers]    benchmark with one beta per variable
    python flow_misses.py spread OUT [workers]    benchmark with the corrected and the as-fitted spread of beta
    python flow_misses.py gate   OUT [workers]    stage 0: simulated studies with a known reason
    python flow_misses.py real   OUT [workers]    the real second decades; only after stage 0 is committed
"""
from __future__ import annotations

import pickle
import sys
import zlib
from pathlib import Path

import decade_misses as dm  # noqa: I001  (sets the thread limits and the paths first)
import numpy as np
import pandas as pd
from scipy import stats

import fgta_wq as fw
from fgta_wq.design import trend_column

MODELS = ("raw", "drift", "curve", "storage", "full")      # as measured; default flow terms; + curve and season; + storage; both
TAUS = (90.0, 1095.0)                                       # days; the storage terms of the package
B = dm.B                                                    # simulated pairs of decades per record, and simulated studies in stage 0
TRUTHS = ("nothing", "F1", "F2", "F3")
F1_EXCESS = 0.055                                           # excess produced by the real changes of F1: that of the last study
SCATTER_REAL, SCATTER_MODEL = 0.082, 0.043                  # mean |log10 scatter ratio| in the last study, US (F3)
TAU_GRID = np.r_[0.0, np.geomspace(1e-4, 1.0, 120)]         # spread of the real change, log10 units a year


def seed(*a):
    return zlib.crc32(("flow misses " + " ".join(map(str, a))).encode())


def designs(p):
    """Columns of each model's flow terms, per decade."""
    days, n1 = np.concatenate(p["t"]).astype(int), p["t"][0].size
    plain = fw.flow_features(*p["q"], days, taus=TAUS, cq_drift=True)
    rich = fw.flow_features(*p["q"], days, taus=TAUS, rich=True)
    X = dict(raw=None, drift=plain["flow"], curve=rich["flow"], storage=np.column_stack([plain["flow"], plain["sponge"]]),
             full=np.column_stack([rich["flow"], rich["sponge"]]))
    return {k: None if x is None else [x[:n1], x[n1:]] for k, x in X.items()}


class Scorer(dm.Scorer):
    """decade_misses.Scorer with 1/f noise and given flow terms; also the change itself, its predicted SD, and z with each
    decade's own noise level (test T3)."""

    def __init__(self, p, flow):
        super().__init__(p | {"flow": flow}, "F" if flow is None else "Ff")
        self.parts = {}

    def at(self, shape):
        """Grid index of a shape and of the nugget refitted to the first decade at that shape, and the noise variance."""
        i = int(np.abs(self.grid[0] - shape).argmin())
        ll, s2 = self.loglik(self.y[: self.n1])
        j = int(ll[i, :, 0].argmax())
        return i, j, float(s2[i, j, 0])

    def coefficients(self, i, j):
        """GLS coefficients of the first decade (level, season, flow terms, trend)."""
        V = self.cov(i, j)[: self.n1, : self.n1]
        W = np.linalg.solve(V, self.X[0])
        return np.linalg.solve(self.X[0].T @ W, W.T @ self.y[: self.n1, 0])

    def noise(self, shape, rng):
        i, j, s2 = self.at(shape)
        L = np.linalg.cholesky(self.cov(i, j))
        return np.sqrt(s2) * (L @ rng.standard_normal((self.y.size, B))), (i, j, s2)

    def score(self, Y):
        """dict of z, sd (predicted), own (z with each decade's own noise level), shape: one value per column."""
        n = self.n1
        ll, s2 = self.loglik(Y[:n])
        ns, ne, m = ll.shape
        i, j = np.unravel_index(ll.reshape(ns * ne, m).argmax(0), (ns, ne))
        r = [np.sqrt(((v - X @ np.linalg.lstsq(X, v, rcond=None)[0]) ** 2).sum(0) / (len(v) - X.shape[1]))
             for X, v in zip(self.X, (Y[:n], Y[n:]))]
        ratio = r[1] / r[0]
        out = {k: np.empty(m) for k in ("z", "sd", "own")}
        for a, b in set(zip(i.tolist(), j.tolist())):
            c = np.flatnonzero((i == a) & (j == b))
            g, sd = self.contrast(a, b)
            if (a, b) not in self.parts:
                S = self.cov(a, b)
                self.parts[a, b] = (g[:n] @ S[:n, :n] @ g[:n], g[n:] @ S[n:, n:] @ g[n:], g[:n] @ S[:n, n:] @ g[n:])
            v1, v2, v12 = self.parts[a, b]
            d, s = g @ Y[:, c], np.sqrt(s2[a, b, c])
            out["z"][c], out["sd"][c] = d / (sd * s), sd * s
            out["own"][c] = d / (s * np.sqrt(v1 + ratio[c] ** 2 * v2 + 2 * ratio[c] * v12))
        return out | {"shape": self.grid[0][i], "nug": self.grid[1][j], "ratio": ratio}


KEYS = ("country", "record", "site", "indicator", "region", "seen")


def noise_one(p):
    row = {k: p[k] for k in KEYS} | dict(n1=p["t"][0].size, n2=p["t"][1].size, nd1=p["nd"][0], nd2=p["nd"][1])
    lq = np.log10(np.interp(np.concatenate(p["t"]), *p["q"]))
    row["flow_shift"] = (lq[row["n1"]:].mean() - lq[: row["n1"]].mean()) / lq.std()         # sampled flows, second less first decade
    for k, X in designs(p).items():
        s = Scorer(p, X)
        ll = s.loglik(s.y[: s.n1])[0][:, :, 0]                                              # the second decade is not used
        i, j = np.unravel_index(ll.argmax(), ll.shape)
        row |= {f"{k}_shape": s.grid[0][i], f"{k}_nug": s.grid[1][j]}
    return row


def sim_one(a):
    """a: (pair, {(model, version): shape})."""
    p, shapes = a
    row, keep, D = {k: p[k] for k in ("country", "record", "site", "indicator")}, {}, designs(p)
    for k in MODELS:
        s = Scorer(p, D[k])
        for (kk, version), shape in shapes.items():
            if kk != k:
                continue
            Y, (i, j, s2) = s.noise(shape, np.random.default_rng(seed(p["record"], k, version)))
            g, sd = s.contrast(i, j)
            o = s.score(Y)
            row |= {f"{k}_{version}_miss": (np.abs(o["z"]) > dm.Z_MISS).mean(),
                    f"{k}_{version}_known": (np.abs(g @ Y / (sd * np.sqrt(s2))) > dm.Z_MISS).mean(),
                    f"{k}_{version}_own": (np.abs(o["own"]) > dm.Z_MISS).mean(),
                    f"{k}_{version}_ratio": np.abs(np.log10(o["ratio"])).mean(),
                    f"{k}_{version}_xvar": o["shape"].var(ddof=1)}
            if version == "corrected" and k in ("raw", "drift"):
                keep[k] = o["z"].astype(np.float32), o["sd"].astype(np.float32)
    return row, keep


def miss_curve(z, sd):
    """Expected share of misses for each spread of the real change in TAU_GRID, from simulated z and predicted SD."""
    s = TAU_GRID[:, None] / sd
    with np.errstate(divide="ignore"):
        p = np.where(s > 0, stats.norm.sf((dm.Z_MISS - z) / s) + stats.norm.cdf((-dm.Z_MISS - z) / s), np.abs(z) > dm.Z_MISS)
    return p.mean(1)


def gate_one(a):
    """Simulated second decades with a known reason. a: (pair, {model: corrected shape}, spread of the change for F1)."""
    p, shape, tau = a
    D, rng = designs(p), np.random.default_rng(seed(p["record"], "gate"))
    S = {k: Scorer(p, D[k]) for k in ("raw", "drift", "full")}
    n1, out = S["raw"].n1, {}
    spread = np.sqrt((SCATTER_REAL ** 2 - SCATTER_MODEL ** 2) * np.pi / 2)                  # SD of a normal from its mean size
    base = {}
    for k in ("drift", "full"):
        s = S[k]
        E, (i, j, _) = s.noise(shape[k], rng)
        c = s.coefficients(i, j)
        base[k] = np.concatenate([X[:, :-1] @ c[:-1] for X in s.X])[:, None], E              # no trend
    for truth in TRUTHS:
        mean, E = base["full" if truth == "F2" else "drift"]
        Y = mean + E
        if truth == "F1":
            Y[n1:] += trend_column(p["t"][1])[:, None] * rng.normal(0, tau, B)
        if truth == "F3":
            Y[n1:] += E[n1:] * (10 ** rng.normal(0, spread, B) - 1)
        for k, s in S.items():
            o = s.score(Y)
            out[truth, k] = np.abs(o["z"]) > dm.Z_MISS
            if k == "drift":
                out[truth, "own"] = np.abs(o["own"]) > dm.Z_MISS
    return out


def real_one(p):
    row = {k: p[k] for k in KEYS}
    for k, X in designs(p).items():
        s = Scorer(p, X)
        o = s.score(s.y)
        row |= {f"{k}_{v}": o[v][0] for v in ("z", "sd", "own", "shape", "ratio")}
    return row


# ---------------------------------------------------------------- stages
def rows_file(out, what):
    return Path(out) / f"flow_misses_{what}_rows.csv.gz"


def read(out, what):
    return pd.read_csv(rows_file(out, what), keep_default_na=False, na_values=["", "nan", "NaN"], dtype={"site": str, "region": str})


def main():
    stage, out = sys.argv[1], Path(sys.argv[2])
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    P = pickle.loads((out / "flow_pairs.pkl").read_bytes())

    def save(R, what):
        pd.DataFrame(R).to_csv(rows_file(out, what), index=False, float_format="%.6g")

    if stage == "noise":
        save(dm.run(noise_one, P, w), "noise")
    elif stage in ("same", "spread"):
        F = read(out, "noise")
        if stage == "same":
            shapes = {(k, "same"): dm.medians(F, k)[1] for k in MODELS}
        else:
            shapes, factors = dm.spread_shapes(F, read(out, "same"), MODELS)
            factors.to_csv(out / "flow_misses_spread_factors.csv", float_format="%.3f")
        R = dm.run(sim_one, [(p, {key: float(v.iloc[i]) for key, v in shapes.items()}) for i, p in enumerate(P)], w)
        save([r for r, _ in R], stage)
        if stage == "spread":
            pd.DataFrame({k: shapes[k, "corrected"] for k in MODELS}).to_csv(out / "flow_misses_shapes.csv", index=False)
            np.savez_compressed(out / "flow_misses_curves.npz", **{k: np.array([miss_curve(*q[k]) for _, q in R]).astype(np.float32)
                                                                   for k in ("raw", "drift")})
    elif stage == "gate":
        shape = pd.read_csv(out / "flow_misses_shapes.csv").to_dict("records")
        curve = np.load(out / "flow_misses_curves.npz")["drift"].mean(0)
        tau = float(np.interp(curve[0] + F1_EXCESS, curve, TAU_GRID))
        R = dm.run(gate_one, [(p, shape[i], tau) for i, p in enumerate(P)], w)
        np.savez_compressed(out / "flow_misses_gate.npz", tau=tau,
                            **{f"{t}_{k}": np.array([r[t, k] for r in R]) for t in TRUTHS for k in ("raw", "drift", "full", "own")})
    elif stage == "real":
        save(dm.run(real_one, P, w), "real")
    print("done", stage, len(P), flush=True)


if __name__ == "__main__":
    main()
