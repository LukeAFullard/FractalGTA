"""Score the flow-misses study (validation/nz/FLOW_MISSES_PROTOCOL.md).

Usage: python flow_misses_score.py gate OUT        stage 0: which tests can tell the reasons apart
       python flow_misses_score.py real OUT        stages 1 and 2 (reads OUT/flow_misses_gate.json for the tests allowed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import decade_misses as dm  # noqa: I001
import flow_misses as fm
import numpy as np
import pandas as pd

LEVEL = 0.95
N_BOOT = 4000                                # resamples of whole regions
N_BOOT_GATE = 1000                           # the same, within each simulated study
MARGIN = 0.05                                # stage 1: an excess below this is "not repeated" / "small"
SHARE_REMOVED = 0.5                          # T2, T3: at least this share of the excess must go
GATE_POWER, GATE_FALSE = 0.80, 0.10          # stage 0
CHECK = 0.01                                 # with the noise known, misses must be within this of the nominal share
NAMES = {"us": "US 2003-2012 -> 2013-2022", "en": "England 2000-2009 -> 2010-2019"}


class Boot:
    """Resamples whole regions within each country. weights: (1 + draws) x records; the first row is the sample itself."""

    def __init__(self, D, n, name):
        codes, groups = pd.factorize(D.region)
        country = np.array([g[:2] for g in groups])
        rng, W = np.random.default_rng(fm.seed("score", name)), np.zeros((n, len(groups)))
        for c in np.unique(country):
            j = np.flatnonzero(country == c)
            W[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), n)
        self.C = np.zeros((len(groups), len(D)))
        self.C[codes, np.arange(len(D))] = 1
        self.W = np.vstack([np.ones(len(groups)), W])
        self.n = self.W @ self.C.sum(1)

    def mean(self, x):
        """Mean of x (records, or records x columns) in the sample and in each draw."""
        m = self.W @ (self.C @ np.asarray(x, float))
        return m / (self.n if m.ndim == 1 else self.n[:, None])


def ci(v):
    return v[0], *np.quantile(v[1:], [(1 - LEVEL) / 2, (1 + LEVEL) / 2])


def pts(v):
    return "{:+.1f} [{:+.1f}, {:+.1f}] points".format(*(100 * x for x in ci(v)))


def one_size(b, miss_drift, miss_raw, curves):
    """T1: (observed - predicted as-measured share, spread of the change), in the sample and in each draw."""
    share = b.mean(miss_drift)
    cd, cr = curves
    i = np.array([np.interp(s, np.maximum.accumulate(c), np.arange(len(c))) if s > c[0] else 0.0 for s, c in zip(share, cd)])
    lo = np.floor(i).astype(int).clip(max=cd.shape[1] - 2)
    f, r = i - lo, np.arange(len(i))
    pred = cr[r, lo] * (1 - f) + cr[r, lo + 1] * f
    return b.mean(miss_raw) - pred, fm.TAU_GRID[lo] * (1 - f) + fm.TAU_GRID[lo + 1] * f, pred


def removed(excess, other):
    """T2 and T3: does the excess fall by at least the given share, with the interval of the fall above 0?"""
    fall = excess - other
    return fall, bool(excess[0] > 0 and fall[0] >= SHARE_REMOVED * excess[0] and ci(fall)[1] > 0)


def load(out):
    N, S, C = (fm.read(out, k) for k in ("noise", "same", "spread"))
    D = pd.concat([N, S.filter(regex="^.*_same_"), C.filter(regex="_(corrected|fitted)_")], axis=1)
    return D, np.load(out / "flow_misses_curves.npz")


def gate(out):
    D, curves = load(out)
    Z = np.load(out / "flow_misses_gate.npz")
    b = Boot(D, N_BOOT_GATE, "gate")
    C = b.mean(curves["drift"]), b.mean(curves["raw"])
    bench = {k: D[f"{k}_corrected_miss"] for k in ("drift", "full")} | {"own": D.drift_corrected_own}
    print(f"STAGE 0: {fm.B} simulated studies of {len(D)} pairs per reason; spread of the real change in F1 {float(Z['tau']):.4f} "
          "log10 units a year")
    rate = {}
    for t in fm.TRUTHS:
        res = []
        for s in range(fm.B):
            m = {k: Z[f"{t}_{k}"][:, s].astype(float) for k in ("raw", "drift", "full", "own")}
            e = {k: b.mean(m[k] - bench[k]) for k in bench}
            _, lo, hi = ci(e["drift"])
            res.append(dict(excess=e["drift"][0], real=lo > 0, small=hi <= MARGIN, T1=ci(one_size(b, m["drift"], m["raw"], C)[0])[2] < 0,
                            T2=removed(e["drift"], e["full"])[1], T3=removed(e["drift"], e["own"])[1],
                            raw=m["raw"].mean() - D.raw_corrected_miss.mean(), full=e["full"][0], own=e["own"][0]))
        r = pd.DataFrame(res).astype(float).mean()
        rate[t] = r
        print(f"  truth {t:8s}: mean excess {100 * r.excess:+.1f} points (as measured {100 * r.raw:+.1f}; fuller model {100 * r.full:+.1f}; "
              f"own noise level {100 * r.own:+.1f}); confirmed {r.real:.0%}, 'not repeated' {r.small:.0%}; "
              f"T1 refutes F1 {r.T1:.0%}, T2 passes {r.T2:.0%}, T3 passes {r.T3:.0%}")
    use = {"T1": min(rate["F2"].T1, rate["F3"].T1) >= GATE_POWER and rate["F1"].T1 <= GATE_FALSE,
           "T2": rate["F2"].T2 >= GATE_POWER and max(rate[t].T2 for t in ("nothing", "F1", "F3")) <= GATE_FALSE,
           "T3": rate["F3"].T3 >= GATE_POWER and max(rate[t].T3 for t in ("nothing", "F1", "F2")) <= GATE_FALSE}
    use = {k: bool(v) for k, v in use.items()}
    print("  tests that may decide:", use)
    (out / "flow_misses_gate.json").write_text(json.dumps(use) + "\n")


def stage1(D, name):
    b = Boot(D, N_BOOT, name)
    print(f"\n{name}: {len(D)} pairs, {D.site.nunique()} sites, {D.region.nunique()} regions")
    e = {}
    for k, lab in (("drift", "flow-adjusted"), ("raw", "as measured")):
        e[k] = b.mean(D[f"{k}_miss"] - D[f"{k}_corrected_miss"])
        v = "; ".join(f"{u} {D[f'{k}_{u}_miss'].mean():.1%}" for u in ("same", "corrected", "fitted"))
        print(f"  {lab:13s} real {D[f'{k}_miss'].mean():.1%}; benchmark {D[f'{k}_corrected_miss'].mean():.1%} ({v}); excess {pts(e[k])}")
    return b, e["drift"]


def real(out):
    D, curves = load(out)
    use = json.loads((out / "flow_misses_gate.json").read_text())
    R = fm.read(out, "real")
    assert (R.record == D.record).all()
    for k in fm.MODELS:
        D[f"{k}_miss"] = (R[f"{k}_z"].abs() > dm.Z_MISS).astype(float)
        D[f"{k}_ratio"] = R[f"{k}_ratio"]
    D["own_miss"] = (R.drift_own.abs() > dm.Z_MISS).astype(float)
    known = D.filter(regex="_known$").mean()
    ok = known.sub(1 - LEVEL).abs().max() <= CHECK
    print(f"CHECK: misses with the noise known {known.min():.1%} to {known.max():.1%} -> {'PASSED' if ok else 'FAILED'}")
    print("\nSTAGE 1")
    b, e = stage1(D, "All new records (decides)")
    _, lo, hi = ci(e)
    print("  VERDICT:", {(1, 1): "CONFIRMED, BUT SMALL", (1, 0): "CONFIRMED", (0, 1): "NOT REPEATED", (0, 0): "UNDECIDED"}[int(lo > 0), int(hi <= MARGIN)])
    for c, nm in NAMES.items():
        stage1(D[D.country == c].reset_index(drop=True), nm)
    for s, nm in ((True, "US sites of the last study"), (False, "US sites new to this question")):
        stage1(D[(D.country == "us") & (D.seen == s)].reset_index(drop=True), nm)

    print("\nSTAGE 2" + ("" if lo > 0 else " (descriptive only: stage 1 did not confirm an excess)"))
    word = {k: "may decide" if v else "DROPPED in stage 0" for k, v in use.items()}
    gap, tau, pred = one_size(b, D.drift_miss, D.raw_miss, (b.mean(curves["drift"]), b.mean(curves["raw"])))
    print(f"  T1 ({word['T1']}) one size fits both: spread of the real change {tau[0]:.4f} log10 units a year; as-measured misses "
          f"{D.raw_miss.mean():.1%} observed, {pred[0]:.1%} predicted; difference {pts(gap)} -> {'F1 REFUTED' if ci(gap)[2] < 0 else 'F1 fits'}")
    for t, k, lab in (("T2", "full", "fuller flow model"), ("T3", "own", "each decade's own noise level"),
                      ("--", "curve", "only the curve and season terms (reported)"), ("--", "storage", "only the storage terms (reported)")):
        bench = D.drift_corrected_own if k == "own" else D[f"{k}_corrected_miss"]
        o = b.mean(D[f"{k}_miss"] - bench)
        fall, passed = removed(e, o)
        print(f"  {t} ({word.get(t, 'no rule')}) {lab}: real {D[f'{k}_miss'].mean():.1%}, benchmark {bench.mean():.1%}, excess {pts(o)}; "
              f"fall {pts(fall)}" + (f" -> {'PASS' if passed else 'fail'}" if t in word else ""))
    print(f"  mean |log10 scatter ratio| between decades, flow-adjusted: real {np.log10(D.drift_ratio).abs().mean():.3f}, "
          f"simulated {D.drift_corrected_ratio.mean():.3f}")
    D["x"] = D.drift_miss - D.drift_corrected_miss
    big = D.flow_shift.abs() > D.flow_shift.abs().median()
    bb = [np.where(big, D.x, 0) / big.mean(), np.where(~big, D.x, 0) / (~big).mean()]
    print(f"  excess where sampled flows differed more between the decades {100 * D.x[big].mean():+.1f}, less {100 * D.x[~big].mean():+.1f}; "
          f"difference {pts(b.mean(bb[0] - bb[1]))}")
    print("  by variable (n, real, benchmark):", "; ".join(
        f"{c} {i}: {len(g)}, {g.drift_miss.mean():.0%}, {g.drift_corrected_miss.mean():.0%}" for (c, i), g in D.groupby(["country", "indicator"])))


if __name__ == "__main__":
    {"gate": gate, "real": real}[sys.argv[1]](Path(sys.argv[2]))
