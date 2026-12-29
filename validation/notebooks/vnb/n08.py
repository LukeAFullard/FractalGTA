"""Study N08, new methods (NEW_METHODS_PROTOCOL.md, amendment 15): the censored-data tests on the real placebos of
the censored placebo study (docs/validation.md §20; validation/nz/censored_placebo.py).

Every LAWA record with a censored value is tested against the same 4 segments of real US river discharge as the
documented run: the gauge and start month of each draw are read from censored_placebo_rows.csv, so every placebo
test is paired with the documented censored Kendall (LWP rules) and fgta_wq rows. The record is the documented one
(lawa_trend_comparison.monthly: one sample per calendar month in the 10- or 20-year window), on log10, with "<"
values at their limit and flagged censored. As in the documented run, ">" values enter at their reported value:
none of these methods takes right-censoring. The placebo takes the place of time:
  usgs_kendall_ats     smwrQW::kendallATS.test(placebo, record): Kendall test with the Akritas-Theil-Sen slope
  nada2_cenken         NADA2::cenken(record, censored, placebo)
  nada2_censeaken      NADA2::censeaken(placebo, record, censored, calendar month): seasonal, permutation p
  carx                 carx 0.7.1: censored regression with AR(1) errors on the window's monthly grid, intercept, two
                       harmonics and the placebo; the placebo coefficient's test. About 84 s per test, so it runs on
                       the first of each record's 4 draws only (1,892 tests), fixed before any run
restrend's censSeaken and ESTREND's Tobit regression test against time only (censSeaken takes a regular series,
tobitTrends sample dates); a placebo cannot take time's place, so they are not run here (amendment 15).
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import core

for _p in (core.REPO / "validation" / "nz", core.REPO / "validation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STUDY = "N08"
METHODS = ["usgs_kendall_ats", "nada2_cenken", "nada2_censeaken", "carx"]
SMOKE_RECORDS = 3
FIRST_DRAW_ONLY = {"carx"}          # about 84 s per test: the first of the 4 draws of every record (amendment 15)
DOC = core.REPO / "validation" / "nz" / "lawa" / "censored_placebo_rows.csv"


def _data(smoke):
    """The study's inputs (LAWA records and the US discharge cache), unpacked once per session."""
    from .script import _unpack_data
    d = core.work_dir(STUDY, "data", smoke, fresh=False)
    if not (d / "DONE").exists():
        _unpack_data(STUDY, smoke, d)
        (d / "DONE").write_text("unpacked")
    return d


def documented_rows():
    """The documented placebo tests, one row per (record, draw); the draw number is part of the id because two
    draws of one record can share a gauge and start month."""
    D = pd.read_csv(DOC, dtype={"gauge": str})
    D["draw"] = D.groupby("record").cumcount()
    D["record_id"] = D.record.map("{:05d}".format) + "_d" + D.draw.astype(str) + "_" + D.gauge + "_" + D.start
    return D


def load_items(method, smoke=False):
    import lawa_trend_comparison as L
    data = _data(smoke)
    T = L.rows(data / "nz" / "lawa_trends.xlsx", data / "nz" / "lawa")
    D = documented_rows()
    recs = sorted(D.record.unique())
    if smoke:
        recs = recs[:SMOKE_RECORDS]
    D = D[D.record.isin(recs)]
    if method in FIRST_DRAW_ONLY:
        D = D[D.draw == 0]
    items = []
    for r in D.itertuples():
        row = T.loc[r.record]
        assert row.LAWASiteID == r.site and row.Indicator == r.indicator and int(row.TrendPeriod) == r.period
        items.append((r.record_id,
                      dict(scenario=f"{r.period} years, {r.band} censored", trend_true=0.0),
                      dict(method=method, file=str(row.file), period=int(r.period), gauge=r.gauge, start=r.start,
                           cache=str(data / "cache"), share=float(r.share), site=r.site)))
    return items


def placebo(cache, gauge, start, period, months):
    """The documented draw's segment of monthly mean log10 discharge, at the record's months."""
    import kendall_placebo as KP
    import lawa_trend_comparison as L
    bank = KP.placebo_bank(Path(cache))
    s0 = KP.SPAN.get_loc(pd.Period(start, "M"))
    seg = bank[gauge][s0:s0 + 12 * period]
    w0 = pd.Period(L.WINDOWS[period][0], "M")
    k = np.array([(p - w0).n for p in months])
    return seg[k], k


def frame(method, d, reg, k, period):
    """The table the R method reads, from the monthly record d, the placebo reg and the window month index k."""
    from fgta_wq.design import harmonics
    import lawa_trend_comparison as L
    y = np.log10(d.value.to_numpy(float))
    cens = (d.censor == "<").to_numpy().astype(int)
    if method in ("usgs_kendall_ats", "nada2_cenken", "nada2_censeaken"):
        return pd.DataFrame(dict(dec=reg, value=y, cens=cens, month=d.time.dt.month.to_numpy()))
    if method == "carx":
        W = 12 * period
        t = ((d.time.dt.normalize() - L.EPOCH).dt.days).to_numpy()
        X = np.column_stack([np.ones(len(t)), harmonics(t, 2), reg])
        g = pd.DataFrame(dict(value=np.full(W, np.nan), cens=np.full(W, np.nan), dl=np.full(W, np.nan)))
        g.loc[k, "value"], g.loc[k, "cens"], g.loc[k, "dl"] = y, cens, y
        for j in range(X.shape[1]):
            col = np.zeros(W)
            col[k] = X[:, j]
            g[f"x{j + 1}"] = col
        return g
    raise KeyError(method)


def m_new(p):
    import lawa_trend_comparison as L
    from . import newm
    d = L.monthly(Path(p["file"]), p["period"])
    reg, k = placebo(p["cache"], p["gauge"], p["start"], p["period"], d.time.dt.to_period("M"))
    seed = zlib.crc32(f"n08 {p['method']} {p['file']} {p['gauge']} {p['start']}".encode())
    out = newm.r_frame(p["method"], frame(p["method"], d, reg, k, p["period"]), seed=seed)
    if p["method"] == "carx":
        e = out["extra"]
        out = dict(p=out["p"], estimate=e.pop("estimate"), se=e.pop("se"), lo95=e.pop("lo95"), hi95=e.pop("hi95"),
                   extra=e)
    out.setdefault("extra", {}).update(site=p["site"], share=p["share"], n=int(len(d)),
                                       n_lt=int((d.censor == "<").sum()))
    return out


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    from . import newm
    assert method in METHODS, method
    newm.setup(method)
    return core.run_records(STUDY, method, load_items(method, smoke), m_new, chunk=20, workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def _rate(rej, site, n=2000):
    """False-positive rate with a 95% interval from resampling sites (as censored_placebo.py scores)."""
    groups = [g.to_numpy() for _, g in rej.groupby(site)]
    rng = np.random.default_rng(1)
    bs = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return float(rej.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def compare(smoke=False):
    """False positives at alpha = 0.05 on the primary set (at most 40% censored) and per record length and censored
    share, for each new method beside the documented censored Kendall (LWP rules) and fgta_wq on the same placebo
    tests (all draws, and the first draws that carx has). Rejection is p < 0.05, the documented study's rule. Reported without a verdict (protocol)."""
    D = documented_rows().set_index("record_id")
    out = []

    def add(method, name, rej, site, sel, failed=0):
        if sel.sum():
            r, lo, hi = _rate(rej[sel], site[sel])
            out.append(dict(method=method, subset=name, n=int(sel.sum()), rate=r, lo95=lo, hi95=hi, failed=failed))

    sets = {"primary (at most 40% censored)": lambda x: x.share <= 0.40,
            "10 years": lambda x: (x.share <= 0.40) & (x.period == 10),
            "20 years": lambda x: (x.share <= 0.40) & (x.period == 20),
            "censored at most 5%": lambda x: x.share <= 0.05,
            "censored 5-15%": lambda x: (x.share > 0.05) & (x.share <= 0.15),
            "censored 15-40%": lambda x: (x.share > 0.15) & (x.share <= 0.40),
            "censored above 40%": lambda x: x.share > 0.40}
    have = None
    for m in METHODS:
        d = core.collect(STUDY, m, smoke)
        if d.empty:
            continue
        good = d.error.fillna("") == ""
        ok = d[good].set_index("record_id").join(D[["share", "period", "site"]], how="inner")
        have = ok.index if have is None else have.union(ok.index)
        for name, f in sets.items():
            add(m, name, ok.p < 0.05, ok.site, f(ok), failed=int((~good).sum()))
    firsts = D.index[D.draw == 0]
    for col, method in (("kendall_p", "Kendall, censored (LWP rules; documented)"),
                        ("fgta_p", "fgta_wq, no trend term (documented)"),
                        ("fgta_trend_p", "fgta_wq, trend term (documented)")):
        for label, idx in (("", D.index), (", first draws", firsts)):
            ref = D.loc[idx] if not smoke or have is None else D.loc[idx.intersection(have)]
            for name, f in sets.items():
                add(method + label, name, ref[col] < 0.05, ref.site, f(ref))
    tab = pd.DataFrame(out)
    return tab[["method", "subset", "n", "rate", "lo95", "hi95", "failed"]] if not tab.empty else tab
