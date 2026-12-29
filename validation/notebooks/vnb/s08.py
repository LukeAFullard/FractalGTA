"""Study S08, new methods (NEW_METHODS_PROTOCOL.md): change-point tests on the records of the unknown-date step scan
(docs/validation.md §7).

The records are those of validation/simulation/step_scan.py, rebuilt with its own generator (trend_calibration.gen),
seeds (10007 i + 3) and change rules: 7 step-free scenarios (false alarms), 2 with a linear trend, and 6 with a
step. fgta_wq's step scan is the S08 script notebook's row; it is not run again here. Each change-point test gets the
residuals of the scan's design (intercept, two harmonics, flow terms in storage_mod, and a trend column where the
scenario says "+trend in X0") in time order, as the protocol fixes for tests without covariates.

Methods: Pettitt (1979) and Buishand (1982) range and U tests (R package trend 1.1.10), and EnvCpt 1.1.5 (Beaulieu
and Killick 2018), which reports a change when its lowest-AIC model contains a change point.
"""
import numpy as np
import pandas as pd

from . import core

STUDY = "S08"
N_RECORDS, N_SMOKE = 300, 3
METHODS = ["pettitt", "buishand_range", "buishand_u", "envcpt"]


def _key(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def record(name, seed):
    """One record exactly as step_scan.trial builds it (before its scan)."""
    from fgta_wq.design import trend_column
    from step_scan import SCEN
    from trend_calibration import gen
    dgp, kind, size, at, trX0, _ = SCEN[name]
    t, y, X0, _ = gen(dgp, seed, 0.0)
    sd = y.std()
    if kind == "trend":
        y = y + size * sd * (t - t.mean()) / (t.max() - t.min())
    elif kind == "step":
        t_true = t.min() + at * (t.max() - t.min())
        y = y + size * sd * (t >= t_true)
    if trX0:
        X0 = np.column_stack([X0, trend_column(t)])
    return t, y, X0


def load_items(smoke=False):
    from step_scan import SCEN
    n = N_SMOKE if smoke else N_RECORDS
    items = []
    for name, spec in SCEN.items():
        for i in range(n):
            seed = 10007 * i + 3
            kind = spec[1] or "none"
            items.append((f"{_key(name)}_{i:03d}", dict(scenario=name, trend_true=0.0 if kind == "none" else 1.0),
                          dict(name=name, seed=seed)))
    return items


def m_new(p):
    from . import newm
    t, y, X0 = record(p["name"], p["seed"])
    coef, *_ = np.linalg.lstsq(X0, y, rcond=None)
    return newm.r_method(p["method"], t, y - X0 @ coef, seed=p["seed"])


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    from . import newm
    newm.setup(method)
    items = [(rid, meta, dict(pl, method=method)) for rid, meta, pl in load_items(smoke)]
    return core.run_records(STUDY, method, items, m_new, chunk=10, workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def first_look(rows):
    from . import s02
    ok = rows[rows.error.fillna("") == ""].copy()
    ok["reject"] = s02._decisions(ok, str(ok.method.iloc[0]) if len(ok) else "").astype(float) if len(ok) else []
    return ok.groupby("scenario", sort=False).agg(records=("reject", "size"), reject_at_5pct=("reject", "mean"),
                                                 median_seconds=("seconds", "median"))


def documented():
    """fgta_wq's step scan (and the known-date test) from validation/simulation/step_scan_output.txt."""
    from step_scan import SCEN
    rows = []
    text = (core.REPO / "validation" / "simulation" / "step_scan_output.txt").read_text().splitlines()
    for name in SCEN:
        line = next((x for x in text if x.startswith(name + " ") or x.startswith(name + "\t")), None)
        if line is None:
            continue
        f = line[len(name):].split()
        rows.append(dict(scenario=name, fgta_wq_step_scan=float(f[0].rstrip("%")) / 100 if "%" in f[0]
                         else float(f[0])))
    return pd.DataFrame(rows)


def compare(smoke=False):
    """Share of records where each method reports a change, per scenario, beside fgta_wq's documented step scan:
    the false-alarm rate on step-free records (calibrated if 2.5-7.5%), the detection rate on records with a step,
    and what each test makes of a smooth trend."""
    from . import s02
    from step_scan import SCEN
    out = []
    for m in core.methods_with_results(STUDY, smoke):
        d = core.collect(STUDY, m, smoke)
        if d.empty:
            continue
        ok = d[d.error.fillna("") == ""].copy()
        ok["rej"] = s02._decisions(ok, m).astype(float)
        for name in SCEN:
            g = ok[ok.scenario == name]
            if len(g):
                r, lo, hi, n = core.rate_ci(g.rej.astype(bool))
                out.append(dict(method=m, scenario=name, n=n, failed=int((d.scenario == name).sum()) - n,
                                reject=r, reject_lo=lo, reject_hi=hi))
    tab = pd.DataFrame(out)
    if tab.empty:
        return tab
    w = tab.pivot_table(index="scenario", columns="method", values="reject", sort=False).reset_index()
    return w.merge(documented(), on="scenario", how="left")
