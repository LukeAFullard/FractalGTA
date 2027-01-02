"""Analyses 1, 2 and 4 of LAWA_PROTOCOL.md: the LAWA North Island records by region.

  describe          per-region medians of the site-report columns (lawa/results_rows.csv), with context
  test              do regions differ in beta, nugget share and detectable trend? Kruskal-Wallis H over gauge
                    scores, permutation p (9,999 permutations of region labels across gauges), Holm across the three
  constituents      exploratory, added after the protocol's analyses: does beta differ between constituents?
                    medians with gauge-bootstrap intervals, paired differences within gauges, and a permutation test
                    shuffling constituent labels within gauges
  pool CACHE [B] [workers] [SEED_ERROR] [SEED_LABEL]   regional_test per region and constituent with at least 4 records, flow- and storage-adjusted
                    design (site_report's sponge_drift); rows to lawa/regional_rows.csv. SEED_ERROR and
                    SEED_LABEL as in usgs/regional.py; documented run: 499 4 0.05

Usage: FGTA_SITES=lawa python lawa_regions.py describe|test|constituents|pool ...
"""
from __future__ import annotations

import csv
import os
import sys
import zlib
from pathlib import Path

os.environ["FGTA_SITES"] = "lawa"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "usgs"))
sys.path.insert(0, str(HERE))
import lawa_data as ld  # noqa: E402

QUANT = [("beta", "persistence beta"), ("nugget_frac", "nugget share"), ("log_mdt", "log10 detectable trend")]
MIN_GAUGES, PERM, BOOT = 3, 9999, 2000


def rows():
    d = pd.read_csv(ld.OUT / "results_rows.csv")
    reg = ld.regions()
    d["region"] = d.site.map(reg)
    d["gauge"] = d.site.str.rsplit("_", n=1).str[1]
    d["per_year"] = d.N / d.years
    m = pd.to_numeric(d.sponge_mdt80, errors="coerce")
    d["log_mdt"] = np.log10(m.where((m > 0) & np.isfinite(m)))
    return d


def context(cache):
    info = pd.read_csv(cache / "camels_nz" / "1.CAMELS_NZ_Catchment_information.csv", encoding="utf-8-sig",
                       dtype={"Station_ID": str})
    lc = pd.read_csv(cache / "camels_nz" / "3.CAMELS_NZ_Landcover_attribute.csv", encoding="utf-8-sig",
                     dtype={"Station_ID": str})
    return (dict(zip(info.Station_ID, pd.to_numeric(info.uparea, errors="coerce"))),
            dict(zip(lc.Station_ID, lc.LANDCOVER)))


def describe(cache=None):
    d = rows()
    area, cover = context(cache) if cache else ({}, {})
    cols = [("N", "dates"), ("years", "years"), ("per_year", "per yr"), ("cens_frac", "cens"), ("beta", "beta"),
            ("nugget_frac", "nugget"), ("raw_mdt80", "MDT raw"), ("sponge_mdt80", "MDT f+s")]
    print(f"# LAWA North Island records: {len(d)} site reports from {d.gauge.nunique()} gauges. Medians by region; "
          f"MDT = detectable trend at 80% power, % per decade; C > 0.90 for as measured / flow / flow+storage")
    hdr = f"{'region':20s} {'gauges':>6s} {'recs':>5s} " + " ".join(f"{lab:>8s}" for _, lab in cols)
    print(hdr + f" {'C>0.90 r/f/s':>14s} {'area km2':>9s} {'pasture':>8s}")
    for reg, D in list(d.groupby("region")) + [("all", d)]:
        med = [pd.to_numeric(D[c], errors="coerce").median() for c, _ in cols]
        cshare = "/".join(f"{(pd.to_numeric(D[f'{k}_pdir'], errors='coerce') > 0.9).mean() * 100:.0f}"
                          for k in ("raw", "flow", "sponge"))
        g = D.gauge.unique()
        a = np.nanmedian([area.get(x, np.nan) for x in g]) if area else np.nan
        p = np.mean([cover.get(x) == "P" for x in g]) if cover else np.nan
        print(f"{reg:20s} {len(g):6d} {len(D):5d} " + " ".join(f"{v:8.3g}" for v in med)
              + f" {cshare:>14s} {a:9.0f} {p:8.0%}")
    print("\n# Median beta by region and constituent (records in brackets)")
    sp = sorted(d.what.unique())
    print(f"{'region':20s} " + " ".join(f"{s:>10s}" for s in sp))
    for reg, D in d.groupby("region"):
        print(f"{reg:20s} " + " ".join(
            f"{D[D.what == s].beta.median():6.2f} ({(D.what == s).sum():2d})" if (D.what == s).any() else f"{'-':>10s}"
            for s in sp))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def test():
    from scipy.stats import kruskal
    d = rows()
    out, praw = [], []
    print(f"# Do regions differ? Gauge scores (record value minus its constituent's median, mean per gauge); "
          f"Kruskal-Wallis H over regions with at least {MIN_GAUGES} gauges; p from {PERM} permutations of region "
          f"labels across gauges; Holm across the three quantities.")
    for col, lab in QUANT:
        x = d[["region", "gauge", "what", col]].dropna()
        x = x.assign(score=x[col] - x.groupby("what")[col].transform("median"))
        G = x.groupby("gauge").agg(region=("region", "first"), score=("score", "mean"))
        keep = G.region.value_counts()
        G = G[G.region.isin(keep[keep >= MIN_GAUGES].index)]
        regs = sorted(G.region.unique())
        lab_arr, sc = G.region.to_numpy(), G.score.to_numpy()

        def H(labels):
            return kruskal(*[sc[labels == r] for r in regs]).statistic
        h0 = H(lab_arr)
        rng = np.random.default_rng(zlib.crc32(col.encode()))
        hp = np.array([H(rng.permutation(lab_arr)) for _ in range(PERM)])
        p = (1 + np.sum(hp >= h0)) / (PERM + 1)
        praw.append(p)
        out.append((col, lab, G, regs, h0, p))
    padj = holm(praw)
    for (col, lab, G, regs, h0, p), pa in zip(out, padj):
        print(f"\n## {lab}: {len(G)} gauges in {len(regs)} regions; H = {h0:.2f}, permutation p = {p:.4f}, "
              f"Holm-adjusted p = {pa:.4f}")
        rng = np.random.default_rng(zlib.crc32(("boot" + col).encode()))
        for r in regs:
            s = G[G.region == r].score.to_numpy()
            bm = [np.median(rng.choice(s, s.size)) for _ in range(BOOT)]
            print(f"  {r:20s} {s.size:3d} gauges  median score {np.median(s):+.3f}  "
                  f"(90% interval {np.quantile(bm, 0.05):+.3f} to {np.quantile(bm, 0.95):+.3f})")


PAIRS = [("TN", "ECOLI"), ("DRP", "ECOLI"), ("DRP", "TP"), ("TN", "TP"), ("NO3", "TN"), ("TURB", "CLAR")]


def constituents():
    d = rows()
    rng = np.random.default_rng(zlib.crc32(b"constituents"))
    print("# EXPLORATORY (not in LAWA_PROTOCOL.md): persistence beta by constituent. Median beta with a 90% interval "
          "from 2,000 bootstraps over gauges; median width of the records' 95% beta intervals.")
    print(f"{'constituent':12s} {'records':>7s} {'median':>7s} {'90% interval':>14s} {'IQR':>11s} {'CI width':>9s}")
    for sp in d.groupby("what").beta.median().sort_values().index:
        x = d[d.what == sp]
        g = [v.to_numpy() for _, v in x.groupby("gauge").beta]
        bs = [np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(BOOT)]
        print(f"{sp:12s} {len(x):7d} {x.beta.median():7.2f} {np.quantile(bs, .05):7.2f}-{np.quantile(bs, .95):.2f}"
              f" {x.beta.quantile(.25):5.2f}-{x.beta.quantile(.75):.2f} {(x.beta_hi - x.beta_lo).median():9.2f}")
    p = d.pivot_table(index="gauge", columns="what", values="beta")
    print("\n# Paired within gauges (pairs chosen after seeing the medians above)")
    for a, b in PAIRS:
        z = (p[a] - p[b]).dropna()
        print(f"  {a} - {b}: {len(z)} gauges, median difference {z.median():+.2f}, {a} higher at {np.mean(z > 0):.0%}")

    def stat(D):
        return D.groupby("what").beta.median().var()
    s0, cnt, n = stat(d), 0, 1999
    for _ in range(n):
        D = d.assign(what=d.groupby("gauge").what.transform(lambda v: rng.permutation(v.to_numpy())))
        cnt += stat(D) >= s0
    print(f"\n# Permutation test (variance of the constituent medians; labels shuffled within gauges, {n} "
          f"permutations): p = {(1 + cnt) / (n + 1):.4f}")


def _pool_one(args):
    reg, sp, members, cache, B, seed_error, tag = args
    from regional import draws_columns, pooled
    import fgta_wq as fw
    import trend_designs as td
    from fgta_wq.design import trend_column
    sites = {}
    for w, q, lab in members:
        x = td.load(w, q, sp, cache)
        if x is not None:
            t, y, X, _ = x
            sites[lab] = (t, y, X["sponge_drift"], trend_column(t))
    if len(sites) < 4:
        return None
    r = pooled(sites, B, f"lawa{reg}{sp}{tag}", seed_error)
    conv = fw.pct_per_decade
    e = r.random
    return dict(region=reg, species=sp, K=len(sites), rho=r.rho_exchangeable,
                random_est=conv(e.estimate), random_lo=conv(e.ci95[0]), random_hi=conv(e.ci95[1]), random_p=e.p,
                random_tau=conv(e.tau), common_est=conv(r.common.estimate), common_p=r.common.p,
                naive_p=r.naive.p, modal=r.direction.direction, share=r.direction.share,
                n_site_p05=sum(s.p_boot < 0.05 for s in r.sites), beta_mu=r.beta_mu, **draws_columns(r))


def pool(cache, B, workers, seed_error=None, tag=""):
    import usgs_data as ud
    from concurrent.futures import ProcessPoolExecutor
    reg = ld.regions()
    by = {}
    for w, q, lab in ud.SITES:
        for sp in ud.SPECIES:
            if not ud.left_out(lab, sp, "pool"):
                by.setdefault((reg[lab], sp), []).append((w, q, lab))
    jobs = [(r, sp, m, cache, B, seed_error, tag) for (r, sp), m in sorted(by.items()) if len(m) >= 4]
    with ProcessPoolExecutor(workers) as ex:
        res = [x for x in ex.map(_pool_one, jobs, chunksize=1) if x]
    R = pd.DataFrame(res)
    R.to_csv(ld.OUT / f"regional_rows{'_' + tag if tag else ''}.csv", index=False)
    print(f"# Regional pooled trends (regional_test, B = {B}"
          + (f" or more, for a seed error of {seed_error:g} standard errors" if seed_error else "") + "), flow- and storage-adjusted design, records with at most "
          f"40% non-detects; region x constituent with at least 4 records. Trends in % per decade. Random-effects "
          f"pooled estimate; share = share of site estimates in the modal direction (C_T is not reported).")
    for sp, D in R.groupby("species"):
        print(f"\n## {sp}")
        for _, x in D.iterrows():
            print(f"  {x.region:20s} K {x.K:2d}  rho {x.rho:.2f}  random {x.random_est:+7.1f} "
                  f"({x.random_lo:+.1f} to {x.random_hi:+.1f}), p = {x.random_p:.3f}; "
                  f"{x.share:.0%} of sites {'up' if x.modal > 0 else 'down'}; sites p<0.05: {x.n_site_p05}"
                  + (f"; B = {x.B}" if seed_error else ""))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "describe":
        describe(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "test":
        test()
    elif cmd == "constituents":
        constituents()
    else:
        pool(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 199,
             int(sys.argv[4]) if len(sys.argv) > 4 else 4, float(sys.argv[5]) if len(sys.argv) > 5 else None,
             sys.argv[6] if len(sys.argv) > 6 else "")
