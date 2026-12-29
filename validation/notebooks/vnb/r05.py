"""Study R05, new methods (NEW_METHODS_PROTOCOL.md): regional trend tests on the 9 Chesapeake Bay rivers
(docs/validation.md §8), beside fgta_wq's regional test.

The data are R01's frozen USGS download; the sites, species and designs are those of validation/usgs/regional.py:
for each species with at least 3 sites, the flow-adjusted trend (level, two harmonics, log flow and its square)
and the sponge-normalised trend (plus the two storage terms). Each site's residuals of that design without the
trend go to Regional Kendall (rkt, blocks = site x calendar month, correct = TRUE) and to the multisite Mann-Kendall
test (trend::mult.mk.test on the months in which every site was sampled). The C-Q drift test of regional.py is not
applicable: these tests test a trend in time, not a change in the C-Q slope. This is an application with no known
truth: the table shows each method's p-value beside fgta_wq's documented common, random-effects and naive tests,
and no verdict is drawn (protocol: "the same scores as those studies").
"""
import os

import numpy as np
import pandas as pd

from . import core

STUDY = "R05"
METHODS = ["regional_kendall", "multisite_mk"]
TESTS = ["trend_flow", "trend_sponge"]
MIN_SITES = 3


def _cache(smoke):
    from . import script
    dest = core.work_dir(STUDY, "new_methods_data", smoke) / "data"
    if not (dest / "cache").exists():
        script._unpack_data(STUDY, smoke, dest)
    return dest / "cache"


def _usgs(smoke):
    if smoke:
        os.environ.setdefault("FGTA_SITES_ONLY", "Choptank|Patuxent|Merrimack")
    import importlib
    from . import r01  # noqa: F401              # puts validation/usgs on sys.path
    import usgs_data as ud
    return importlib.reload(ud)


def load_items(smoke=False):
    ud = _usgs(smoke)
    cache = str(_cache(smoke))
    items = []
    for sp in ud.SPECIES:
        for test in TESTS:
            items.append((f"{sp}|{test}", dict(scenario=test, trend_true=np.nan),
                          dict(species=sp, test=test, cache=cache, smoke=smoke)))
    return items


def m_new(p):
    from pathlib import Path
    from fgta_wq.design import harmonics
    from . import newm
    ud = _usgs(p["smoke"])
    region = [s for s in ud.SITES if s[2] != "Kansas"]          # regional.py's REGION
    sites = {}
    for w, q, lab in region:
        d = ud.load_series(w, q, p["species"], Path(p["cache"]))
        if d is None:
            continue
        g, t, y, feats, _, _ = d
        base = [np.ones(t.size), harmonics(t, 2), feats["flow"]]
        X0 = np.column_stack(base + ([feats["sponge"]] if p["test"] == "trend_sponge" else []))
        coef, *_ = np.linalg.lstsq(X0, y, rcond=None)
        sites[lab] = (t, y - X0 @ coef)
    need = 2 if p["smoke"] else MIN_SITES                         # smoke data hold 2 Chesapeake sites
    if len(sites) < need:
        return dict(p=np.nan, extra=dict(sites=len(sites), skipped="fewer than 3 sites, as in regional.py"))
    out = newm.regional_test(p["method"], sites, seed=0)
    out["extra"]["sites"] = len(sites)
    return out


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    from . import newm
    newm.setup(method)
    items = [(rid, meta, dict(pl, method=method)) for rid, meta, pl in load_items(smoke)]
    return core.run_records(STUDY, method, items, m_new, chunk=2, workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def first_look(rows):
    return rows[["record_id", "p", "extra", "error"]]


def compare(smoke=False):
    """Each method's p-value per species and design, beside fgta_wq's documented regional rows."""
    doc = pd.read_csv(core.REPO / "validation" / "usgs" / "regional_rows.csv")
    doc = doc[doc.test.isin(TESTS)][["species", "test", "K", "common_est", "common_p", "random_p", "naive_p"]]
    doc = doc.rename(columns={"common_est": "fgta_wq_common_est", "common_p": "fgta_wq_common_p",
                              "random_p": "fgta_wq_random_p", "naive_p": "naive_p"})
    for m in METHODS:
        d = core.collect(STUDY, m, smoke)
        if d.empty:
            continue
        d = d.assign(species=d.record_id.str.split("|").str[0], test=d.record_id.str.split("|").str[1])
        doc = doc.merge(d[["species", "test", "p"]].rename(columns={"p": f"{m}_p"}), on=["species", "test"],
                        how="outer")
    return doc
