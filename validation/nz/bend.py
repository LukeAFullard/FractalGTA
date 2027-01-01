"""Is a trend with a bend more useful than a straight one? Stage 1: are the answers valid? (validation/nz/BEND_PROTOCOL.md)

The model: log concentration = level + season + b1 (time before t0) + b2 (time after t0) + 1/f noise; the bend is b2 - b1.
    K, M    the date is given: signal_test with ramp_column next to the trend (bend), or next to the time before t0 (recent slope)
    S       the date is searched: bend_scan below, modelled on fgta_wq.scan.step_scan

Usage
    python bend.py sim OUT [workers]                     simulated records on the sample dates of OUT/flow_pairs.pkl (bend_rivers.py)
    python bend.py placebo us|lawa OUT CACHE [workers]   unrelated red series beside a trend with a bend, real records
    python bend.py score OUT                             the checks of stage 1
    python bend.py late W FLOW OUT [workers]             also reported: late changes added to US records (W, FLOW: wrtds/head_to_head.py)
"""
from __future__ import annotations

import os
import sys
import zlib
from pathlib import Path

if __name__ == "__main__" and sys.argv[1:3] == ["placebo", "lawa"]:
    os.environ["FGTA_SITES"] = "lawa"                    # read when usgs_data is imported
import decade_misses as dm  # noqa: E402,I001  (sets the thread limits and the paths first)
import json  # noqa: E402
import pickle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics  # noqa: E402

ALPHA, LEVEL = 0.05, 0.95                    # of the tests and of the intervals
B = 199                                      # bootstrap replicates
SPLIT = (pd.Timestamp("2010-01-01") - pd.Timestamp("1970-01-01")).days
MIDDLE = 0.0                                 # years from SPLIT: option M
DATES = (-5.0, MIDDLE, 5.0)                  # given dates (option K)
TRIM, MAX_DATES = 0.15, 30                   # option S: samples outside the first and last candidate; number of candidates
SD, NUGGET = 0.2, 0.3                        # of the simulated residuals: log10 units; share of variance
NOISE = {"b0": 0.0, "b0.5": 0.5, "b1": 1.0, "b1.4": 1.4, "ar1": None, "two_pool": None}
AR_TAU = 90.0                                # days
POOLS = ((0.6, 30.0), (0.8, 2000.0))         # weight, days (docs/validation.md section 1)
N_RECORDS = 1000
BEND = 0.03                                  # log10 units a year
OFF = 3.0                                    # years from the given date to the real bend or step
SIZES = (0.01, 0.03, 0.05)                   # bends for the habit "keep the bend if p < alpha"
MAX_FALSE, MIN_COVER, WORSE = 0.10, 0.90, 0.025
PLACEBO_RANGE = (0.025, 0.075)


def seed(*a):
    return zlib.crc32(" ".join(map(str, ("bend", *a))).encode())


def years(t):
    return (np.asarray(t, float) - SPLIT) / 365.25


# ---------------------------------------------------------------- the three options
def engines(t, dates=DATES, flow=None, **kw):
    """Engines on the dates t, to be given data with load(). flow: flow terms, one row for each date."""
    y = years(t)
    base = np.column_stack([np.ones(y.size), harmonics(t, 2)] + ([] if flow is None else [flow]))
    zero, trend = np.zeros(y.size), np.column_stack([base, y])
    E = {"straight": fw.FractalEngine(t, zero, base, y, **kw)}
    bend = fw.FractalEngine(t, zero, trend, np.maximum(y, 0), **kw)
    for d in dates:
        E["bend", d] = bend.with_signal(np.maximum(y - d, 0))
        E["recent", d] = fw.FractalEngine(t, zero, np.column_stack([base, np.minimum(y - d, 0)]), np.maximum(y - d, 0), **kw)
    late = y >= MIDDLE
    E["last"] = fw.FractalEngine(np.asarray(t)[late], zero[late], base[late], y[late], **kw)
    return E


def load(e, y):
    """The engine with other data on the same dates (the decompositions do not depend on the data)."""
    e = e.with_signal(e.X1)
    e.y = np.asarray(y, float)
    e.z = e.U0.T @ e.y
    return e


def test(e, y, rng, b=B):
    return fw.signal_test(e.t, y, e.X0, e.X1[:, 0], B=b, rng=rng, engine=load(e, y))


def estimates(e, Y):
    """Coefficient and its SD for each column of Y."""
    r = e.refit_tstats(e.U0.T @ Y)
    return r[:, 0], r[:, 1]


def candidates(t, trim=TRIM, most=MAX_DATES):
    y = np.sort(years(t))
    k = int(np.ceil(trim * y.size))
    return np.linspace(y[k], y[-k - 1], most)


def scan_all(e, At, Ct, Z, chunk=100):
    """Bend, its t and the recent slope for every candidate date (columns of Ct) and column of Z, averaged over the noise grid.
    e: engine without a trend; At, Ct: trend and ramps in the eigenbasis of each beta. The same likelihood as refit_tstats."""
    df, out = e.m0 - 2, []
    for c in range(0, Z.shape[1], chunk):
        Zt = e._rotate(Z[:, c: c + chunk])
        mx = np.full((Ct.shape[2], Zt.shape[2]), -np.inf)
        S = np.zeros((4, *mx.shape))
        for i in range(e.n_pl):
            W = 1 / (e.lam[i][:, None] + e.etas)                                             # (m0, ne)
            a, R, z = At[i], Ct[i], Zt[i]
            g11, g12, g22 = a ** 2 @ W, W.T @ (a[:, None] * R), W.T @ R ** 2                     # (ne), (ne, C), (ne, C)
            h1 = W.T @ (a[:, None] * z)                                                         # (ne, b)
            h2 = np.stack([(R * w[:, None]).T @ z for w in W.T])                                # (ne, C, b)
            q = g22 - g12 ** 2 / g11[:, None]
            d = (h2 - (g12 / g11[:, None])[:, :, None] * h1[:, None]) / q[:, :, None]
            b1 = (h1[:, None] - g12[:, :, None] * d) / g11[:, None, None]
            rss = np.maximum((W.T @ z ** 2 - h1 ** 2 / g11[:, None])[:, None] - q[:, :, None] * d ** 2, 1e-300)
            ll = (0.5 * np.log(W).sum(0) - 0.5 * np.log(g11) + e.log_w_eta)[:, None, None] - 0.5 * np.log(q)[:, :, None] \
                - 0.5 * df * np.log(rss / df) + e.log_w_shape[i]
            new = np.maximum(mx, ll.max(0))
            w = np.exp(ll - new)
            S *= np.exp(mx - new)
            S += np.stack([w.sum(0), (w * d).sum(0), (w * (rss / df / q[:, :, None] + d ** 2)).sum(0), (w * (b1 + d)).sum(0)])
            mx = new
        d = S[1] / S[0]
        out.append(np.stack([d, d / np.sqrt(np.maximum(S[2] / S[0] - d ** 2, 1e-300)), S[3] / S[0]]))
    return np.concatenate(out, 2)


class Scan:
    """Option S on fixed dates: the search is repeated in every simulated record."""

    def __init__(self, e, t):
        y = years(t)
        self.dates = candidates(t)
        self.e, self.ramps = e, np.maximum(y[:, None] - self.dates, 0)
        self.trend = e.with_signal(y)
        self.At = self.trend.At[:, :, 0]
        self.Ct = np.matmul(e.V.transpose(0, 2, 1), (e.U0.T @ self.ramps)[None])

    def __call__(self, y, rng, interval=True, b=B, level=LEVEL):
        e, k = self.e, np.arange(b)
        z = e.U0.T @ y
        d, t, r = scan_all(e, self.At, self.Ct, z[:, None])[:, :, 0]
        j = int(np.argmax(t ** 2))
        null = scan_all(e, self.At, self.Ct, self.trend.simulate_posterior(b, rng, True, z, np.zeros(1)))[1]
        out = dict(date=self.dates[j], bend=d[j], recent=r[j], p=(1 + np.sum((null ** 2).max(0) >= t[j] ** 2)) / (b + 1))
        if interval:
            one = e.with_signal(np.column_stack([self.trend.X1[:, 0], self.ramps[:, j]]))
            D, T, R = scan_all(e, self.At, self.Ct, one.simulate_posterior(b, rng, True, z, np.array([r[j] - d[j], d[j]])))
            i, q = np.argmax(T ** 2, 0), [(1 - level) / 2, (1 + level) / 2]
            lo, hi = np.quantile(D[i, k], q)
            out["bend_ci"] = (2 * d[j] - hi, 2 * d[j] - lo)
            lo, hi = np.quantile(R[i, k], q)
            out["recent_ci"] = (2 * r[j] - hi, 2 * r[j] - lo)
            out["date_ci"] = tuple(self.dates[[np.quantile(i, q[0], method="lower"), np.quantile(i, q[1], method="higher")]])
        return out


# ---------------------------------------------------------------- simulation
def noise(kind, t, rng):
    n = int(t[-1] - t[0]) + 1
    if NOISE[kind] is not None:
        x = fw.simulate_daily(NOISE[kind], n, rng) if NOISE[kind] else rng.standard_normal(n)
    else:
        from scipy.signal import lfilter

        def store(tau):
            a = np.exp(-1 / tau)
            e = rng.standard_normal(n)
            e[0] /= np.sqrt(1 - a * a)                                                          # starts in its steady state
            return lfilter([np.sqrt(1 - a * a)], [1, -a], e)
        x = store(AR_TAU) if kind == "ar1" else sum(w * store(tau) for w, tau in POOLS)
    x = x[t - t[0]]
    x = (x - x.mean()) / x.std()
    return SD * (np.sqrt(1 - NUGGET) * x + np.sqrt(NUGGET) * rng.standard_normal(t.size))


def other_truths(y):
    """Changes that are no bend at the given date, each with its average slope after that date."""
    end = y.max()
    half = (end - y.min()) / 2
    F = {"late bend": BEND * np.maximum(y - OFF, 0), "early bend": BEND * np.maximum(y + OFF, 0),
         "late step": BEND * half * (y >= OFF), "early step": BEND * half * (y >= -OFF),
         "curve": BEND * (y - y.min()) ** 2 / (4 * half)}
    target = {"late bend": BEND * (end - OFF) / end, "early bend": BEND, "late step": BEND * half / end, "early step": 0.0,
              "curve": BEND * ((end - y.min()) ** 2 - y.min() ** 2) / (4 * half * end)}
    return F, target


def sim_site(a):
    """All records of one set of sample dates. With a given date every result is the same whatever the level, season and slopes are,
    so one noise record serves the truths: no trend, a straight trend, and a bend at that date."""
    t, work = a
    E, y = engines(t), years(t)
    S = Scan(E["straight"], t)
    F, target = other_truths(y)
    FF = np.column_stack([F[k] for k in F])
    rows = []
    for kind, k in work:
        rng = np.random.default_rng(seed("sim", kind, k))
        x = noise(kind, t, rng)
        row = dict(noise=kind, record=k, n=t.size)
        r = test(E["straight"], x, rng)
        row |= dict(p_straight=r.p_boot, cover_straight=covers(r, 0), beta=r.fit_h1.beta)
        for d in DATES:
            q, g = test(E["bend", d], x, rng), test(E["recent", d], x, rng)
            row |= {f"p_bend_{d:g}": q.p_boot, f"cover_bend_{d:g}": covers(q, 0), f"p_recent_{d:g}": g.p_boot, f"cover_recent_{d:g}": covers(g, 0)}
            if d == MIDDLE:
                row |= dict(e_recent=g.estimate, e_bend=q.estimate)
                for s in SIZES:                                       # the habit: bend if p <= alpha, else the straight line
                    p = (1 + np.sum(np.abs(q.t_null) >= abs(q.estimate + s) / q.se)) / (B + 1)
                    u = test(E["straight"], x + s * np.maximum(y, 0), rng)
                    row |= {f"keep_{s:g}": p <= ALPHA, f"cover_line_{s:g}": covers(u, s),
                            f"cover_habit_{s:g}": covers(g, 0) if p <= ALPHA else covers(u, s)}
                row["cover_habit_0"] = covers(g, 0) if q.p_boot <= ALPHA else row["cover_straight"]
        row["e_straight"], row["e_last"] = r.estimate, estimates(E["last"], x[y >= MIDDLE][:, None])[0][0]
        for name, e, part in (("straight", E["straight"], y > -np.inf), ("recent", E["recent", MIDDLE], y > -np.inf), ("last", E["last"], y >= MIDDLE)):
            for f, v in zip(F, estimates(e, (x[:, None] + FF)[part])[0]):
                row[f"err_{name}_{f}"] = v - target[f]
        s = S(x, rng, interval=False)
        row["p_search"] = s["p"]
        s = S(x + BEND * np.maximum(y, 0), rng)
        row |= dict(p_search_bend=s["p"], date=s["date"], cover_search_date=s["date_ci"][0] <= MIDDLE <= s["date_ci"][1],
                    cover_search_bend=s["bend_ci"][0] <= BEND <= s["bend_ci"][1], cover_search_recent=s["recent_ci"][0] <= BEND <= s["recent_ci"][1])
        rows.append(row)
    return rows


def covers(r, truth):
    lo, hi = r.ci(LEVEL)
    return bool(lo <= truth <= hi)


def stage_sim(out, w, n=N_RECORDS):
    P = pickle.loads((out / "flow_pairs.pkl").read_bytes())
    T = [np.concatenate(p["t"]).astype(np.int64) for p in sorted(P, key=lambda p: p["record"])]
    work = [(t, [(k, r) for k in NOISE for r in range(i, n, len(T))]) for i, t in enumerate(T)]
    R = pd.DataFrame([r for q in dm.run(sim_site, [a for a in work if a[1]], w, 1) for r in q])
    R.to_csv(out / "bend_sim_rows.csv.gz", index=False, float_format="%.5g")
    print(len(R), "records on the dates of", len(T), "sites")


# ---------------------------------------------------------------- real noise
def placebo_record(a):
    import placebo_calibration as pc
    import trend_designs as td
    from double_bootstrap_real import DESIGN
    w, q, lab, sp, cache = a
    d = td.load(w, q, sp, cache)
    if d is None:
        return []
    t, y, X = d[:3]
    c = (t - t.mean()) / 365.25
    mid = (t.min() + t.max()) / 2
    X0 = np.column_stack([X[DESIGN], c, np.maximum(t - mid, 0) / 365.25])
    rng = np.random.default_rng(seed("placebo", lab, sp))
    base, rows = None, []
    for b in pc.PLACEBO_BETAS:
        x = pc.placebo(b, t, rng)
        base = base or fw.FractalEngine(t, y, X0, x)
        rows.append(dict(site=lab, species=sp, placebo_beta=b, p=fw.signal_test(t, y, X0, x, B=B, rng=rng, engine=base.with_signal(x)).p_boot))
    return rows


def stage_placebo(which, out, cache, w):
    import usgs_data as ud
    jobs = [(a, q, lab, sp, cache) for a, q, lab in ud.SITES for sp in ud.SPECIES if not ud.left_out(lab, sp, "placebo")]
    R = pd.DataFrame([r for q in dm.run(placebo_record, jobs, w, 1) for r in q])
    R.to_csv(out / f"bend_placebo_{which}_rows.csv", index=False)
    print(len(R), "placebo tests on", R.groupby(["site", "species"]).ngroups, which, "records")


# ---------------------------------------------------------------- late changes in US records (not deciding)
LATE_KINDS = {"late_p": 1, "late_m": -1, "orig": 0}


def late_record(a):
    import usgs_data  # noqa: F401  (sets the path)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrtds"))
    import head_to_head as hh
    W, cache, tid, gauge = a
    D = {k: pd.read_csv(W / "ds" / f"B_{k}_{tid}.csv") for k in LATE_KINDS}
    if any(d.censored.any() for d in D.values()):
        return []
    t = hh.day(D["orig"].date).to_numpy()
    q = hh.daily_flow(cache, gauge)
    q = q[(q.date >= hh.LEAD0) & (q.date <= hh.WIN1)]
    F = fw.flow_features(hh.day(q.date).to_numpy(), q.q.to_numpy(float), t, cq_drift=True)["flow"]
    a, b = hh.day(hh.WIN0), hh.day(hh.WIN1)
    c, base = (t - t.mean()) / 365.25, np.column_stack([np.ones(t.size), harmonics(t, 2), F])
    ramp = {n: np.maximum(t - d, 0) / 365.25 for n, d in (("true", a + (b - a) * 2 / 3), ("middle", (a + b) / 2))}       # hh.shape_fn
    X = {"straight trend": (base, c), "ramp alone, true date": (base, ramp["true"]),
         "bend, true date": (np.column_stack([base, c]), ramp["true"]), "bend, middle": (np.column_stack([base, c]), ramp["middle"]),
         "recent slope, true date": (np.column_stack([base, c - ramp["true"]]), ramp["true"]),
         "recent slope, middle": (np.column_stack([base, c - ramp["middle"]]), ramp["middle"])}
    rows = []
    for n, (X0, x) in X.items():
        e = fw.FractalEngine(t, np.zeros(t.size), X0, x)
        for k, sign in LATE_KINDS.items():
            r = test(e, np.log10(D[k].value.to_numpy(float)), np.random.default_rng(seed("late", tid, n)))      # the same draws for each kind
            rows.append(dict(tid=tid, test=n, kind=k, sign=sign, estimate=r.estimate, p=r.p_boot))
    return rows


def stage_late(W, cache, out, w):
    T = pd.read_csv(W / "templates.csv", dtype=str)
    T = T[[(W / "ds" / f"B_orig_{i}.csv").exists() for i in T.tid]]
    R = pd.DataFrame([r for q in dm.run(late_record, [(W, cache, i, g) for i, g in zip(T.tid, T.gauge)], w, 1) for r in q])
    R.to_csv(out / "bend_late_rows.csv", index=False, float_format="%.5g")


def report_late(out):
    R = pd.read_csv(out / "bend_late_rows.csv")
    print(f"Late changes of +-40% in the last third of 20-year US records without non-detects ({R.tid.nunique()} records), flow-adjusted")
    Q = R[R.sign != 0]
    hit = ((Q.p <= ALPHA) & (Q.estimate * Q.sign > 0)).groupby(Q.test, sort=False).mean()
    own = (R[R.sign == 0].p <= ALPHA).groupby(R[R.sign == 0].test, sort=False).mean()
    for n in hit.index:
        print(f"  {n:28s} found in the right direction {100 * hit[n]:5.1f}%; the record before the change was added {100 * own[n]:5.1f}%")


# ---------------------------------------------------------------- the checks
def stage_score(out):
    D = pd.read_csv(out / "bend_sim_rows.csv.gz")
    G = D.groupby("noise", sort=False)
    misspecified = [k for k in NOISE if NOISE[k] is None]
    pc = lambda x: f"{100 * x:5.1f}"  # noqa: E731
    rate = lambda c: G[c].agg(lambda p: (p <= ALPHA).mean())  # noqa: E731
    ok = {"K": [], "M": [], "S": []}
    S0, C0 = rate("p_straight"), G["cover_straight"].mean()
    print(f"{len(D)} simulated records, {G.size().iloc[0]} for each noise; tests at alpha = {ALPHA:g}, {100 * LEVEL:g}% intervals, B = {B}\n")
    print("A, B. False positives, %                " + " ".join(f"{k:>9s}" for k in NOISE) + "   check")

    def line(name, r, checks=(), base=S0, top=MAX_FALSE):
        good = all(r[k] <= base[k] + WORSE and (k in misspecified or r[k] <= top) for k in NOISE)
        for c in checks:
            ok[c].append(good)
        print(f"  {name:38s}" + " ".join(f"{pc(r[k]):>9s}" for k in NOISE) + ("   passes" if good else "   FAILS") * bool(checks))

    def cover(name, r, checks, compare=True):
        good = all(k in misspecified or (r[k] >= MIN_COVER and (not compare or r[k] >= C0[k] - WORSE)) for k in NOISE)
        for c in checks:
            ok[c].append(good)
        print(f"  {name:38s}" + " ".join(f"{pc(r[k]):>9s}" for k in NOISE) + ("   passes" if good else "   FAILS") * bool(checks))
    line("straight trend", S0)
    for d in DATES:
        line(f"bend at a given date, {d:+g} years", rate(f"p_bend_{d:g}"), ("K", "M") if d == MIDDLE else ("K",))
    for d in DATES:
        line(f"recent slope, date {d:+g} years", rate(f"p_recent_{d:g}"), ("K", "M") if d == MIDDLE else ("K",))
    s = rate("p_search")                                              # A for S has no comparison with the straight trend
    good = all(s[k] <= (S0[k] + WORSE if k in misspecified else MAX_FALSE) for k in NOISE)
    ok["S"].append(good)
    print(f"  {'bend, date searched':38s}" + " ".join(f"{pc(s[k]):>9s}" for k in NOISE) + ("   passes" if good else "   FAILS"))
    print("\nC, D. Intervals that contain the truth, %")
    cover("straight trend", C0, ())
    for what in ("bend", "recent"):
        for d in DATES:
            cover(f"{what}, date {d:+g} years", G[f"cover_{what}_{d:g}"].mean(), ("K", "M") if d == MIDDLE else ("K",))
    for what in ("bend", "recent", "date"):
        cover(f"searched: {what}", G[f"cover_search_{what}"].mean(), ("S",), False)
    print(f"\nFound (p <= {ALPHA:g}) when the bend is {BEND:g} a year, %")
    line("date searched", rate("p_search_bend"))
    print(f"\nThe habit: the bend if p <= {ALPHA:g}, else the straight line. Its interval contains the recent slope, %")
    own = G[f"cover_recent_{MIDDLE:g}"].mean()
    for z in (0, *SIZES):
        r = G[f"cover_habit_{z:g}"].mean()
        warn = any(r[k] < MIN_COVER or r[k] < own[k] - WORSE for k in NOISE if k not in misspecified)
        print(f"  {f'bend {z:g} a year':38s}" + " ".join(f"{pc(r[k]):>9s}" for k in NOISE) + ("   too narrow" if warn else ""))
    print("\nRecent slope, root mean square error / mean error, 0.0001 log10 units a year")
    for f, cols in {"bend at the date": None, **{c[13:]: 1 for c in D if c.startswith("err_straight_")}}.items():
        for e in ("straight", "recent", "last"):
            if cols is None:
                x = D[f"e_{e}"] if e != "straight" else None
                if x is None:
                    continue
            else:
                x = D[f"err_{e}_{f}"]
            g = (1e4 * x).groupby(D.noise, sort=False)
            print(f"  {f + ', ' + dict(straight='straight line', recent='bend', last='last decade only')[e]:38s}"
                  + " ".join(f"{np.sqrt((v ** 2).mean()):4.0f}/{v.mean():+4.0f}" for _, v in g))
    print("\nE. Unrelated red series beside a trend with a bend, real records")
    rates = []
    for which in ("us", "lawa"):
        R = pd.read_csv(out / f"bend_placebo_{which}_rows.csv")
        r = R.p <= ALPHA
        g = r.groupby([R.site, R.species]).agg(["sum", "count"]).to_numpy()
        i = np.random.default_rng(seed("placebo", which)).integers(0, len(g), (2000, len(g)))
        lo, hi = np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
        rates.append(r.mean())
        print(f"  {which}: {pc(r.mean())}% [{pc(lo)}, {pc(hi)}] of {len(R)} tests on {len(g)} records; by persistence of the series",
              {b: round(100 * v, 1) for b, v in r.groupby(R.placebo_beta).mean().items()})
    good = all(PLACEBO_RANGE[0] <= r <= PLACEBO_RANGE[1] for r in rates)
    print("  check", "passes" if good else "FAILS")
    for c in "KM":
        ok[c].append(good)
    V = {c: bool(all(v)) for c, v in ok.items()}
    print("\nSTAGE 1:", ", ".join(f"{c} {'passes' if v else 'FAILS'}" for c, v in V.items()))
    (out / "bend_stage1.json").write_text(json.dumps(V))


def main():
    stage, a = sys.argv[1], sys.argv[2:]
    w = int(a.pop()) if a[-1].isdigit() else 4
    if stage == "placebo":
        stage_placebo(a[0], Path(a[1]), Path(a[2]), w)
    elif stage == "sim":
        stage_sim(Path(a[0]), w)
    elif stage == "late":
        stage_late(*map(Path, a), w)
        report_late(Path(a[2]))
    else:
        stage_score(Path(a[0]))


if __name__ == "__main__":
    main()
