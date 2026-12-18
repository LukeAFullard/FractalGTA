"""Why does the flow-adjusted trend lose power with the rich flow terms? 20 uncensored log series (random, seed 3),
the flow-adjusted trend test (B = 99) with four flow designs: plain (log Q, log Q^2), rich (+ cubic, seasonal C-Q,
C-Q drift), no_drift (rich without the C-Q drift term) and drift_only (plain + C-Q drift).
Result (flow_terms_power_output.txt): the C-Q drift term costs nothing; the curvature and seasonal C-Q terms raise
beta and the MDT. Usage: python flow_terms_power.py
"""
import sys, warnings, json
warnings.filterwarnings("ignore")
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import final_usgs as f, fgta_wq as fw
from fgta_wq.design import harmonics, trend_column

def one(args):
    lab, sp = args
    w, q, _ = [s for s in f.ru.SITES if s[2] == lab][0]
    t, y, c, st, qd, qv, ul = f.load(w, q, sp)
    if c.any():
        return None
    tr = trend_column(t)
    out = dict(site=lab, what=sp)
    for nm, kw in [("plain", dict()), ("rich", dict(rich=True)),
                   ("no_drift", dict(quadratic=True, cubic=True, season_interaction=True)),
                   ("drift_only", dict(cq_drift=True))]:
        F = fw.flow_features(qd, qv, t.astype(int), taus=(90.,), **kw)
        X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), F["flow"]])
        r = fw.signal_test(t, y, X0, tr, B=99, rng=1)
        out[nm + "_mdt"] = fw.pct_per_decade(r.mdt(0.8)); out[nm + "_se"] = r.se; out[nm + "_beta"] = r.fit_h1.beta
        out[nm + "_est"] = fw.pct_per_decade(r.estimate)
    return out

d = pd.read_csv(str(HERE / "final_usgs_rows.csv"))
d = d[d.trend_units.str.startswith("%") & (d.cens_frac == 0)].sample(20, random_state=3)
with ProcessPoolExecutor(4) as ex:
    rows = [r for r in ex.map(one, list(zip(d.site, d.what))) if r]
v = pd.DataFrame(rows); v.to_csv(str(HERE / "flow_terms_power_rows.csv"), index=False)
for nm in ["rich", "no_drift", "drift_only"]:
    print(nm, "MDT ratio vs plain median %.2f; SE ratio %.2f; beta change median %+.2f" % (
        (v[nm + "_mdt"] / v.plain_mdt).median(), (v[nm + "_se"] / v.plain_se).median(), (v[nm + "_beta"] - v.plain_beta).median()))
print(v[["site","what","plain_mdt","rich_mdt","no_drift_mdt","drift_only_mdt","plain_beta","rich_beta","plain_est","rich_est"]].round(2).to_string())
