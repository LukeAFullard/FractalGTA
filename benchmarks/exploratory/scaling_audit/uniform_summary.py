"""Tables for docs/fgta_trend_inference.md, studies 11 and 12, from the uniform_* result files.

Usage: python uniform_summary.py > uniform_summary.txt
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
pd.set_option("display.width", 220)


def rd(name):
    return pd.read_csv(os.path.join(HERE, name))


def pct(x):
    return f"{100 * x:.1f}"


def validity():
    print("== Study 11: false-trend rate on the fine (beta, f) grid (direct simulation, cap 2) ==")
    for L in (10, 20, 40):
        g = rd(f"uniform_grid_L{L}.csv.gz")
        r = rd(f"uniform_refine_L{L}.csv")
        print(f"{L} yr: {len(g)} points x {int(g.n.iloc[0])} series: mean {pct(g.rate.mean())}%, "
              f"max {pct(g.rate.max())}%, points above 5.5%: {int((g.rate > 0.055).sum())}; "
              f"40 highest re-run with {int(r.n.iloc[0])} series: max {pct(r.rate.max())}% "
              f"(SE {pct(np.sqrt(0.05 * 0.95 / r.n.iloc[0]))})")
        print(r.sort_values("rate", ascending=False).head(5)[["beta", "f", "rate_stage1", "rate"]].to_string(index=False))
    v = rd("uniform_villain.csv")
    print("\nleast favourable nulls of study 10 (trend_test p_decision, 200 records each, vs this test):")
    print(v[["L", "beta", "f", "p_decision_rate", "rate", "n"]].to_string(index=False))


def power():
    print("\n== Study 11: power in the worlds of study 10 (mean over test constructions) ==")
    w = pd.concat([rd(f) for f in sorted(os.listdir(HERE)) if f.startswith("uniform_worlds_s")])
    nseed = w.seed.nunique()
    c = rd("emw_ceiling.csv")
    c["ceiling"] = np.fmin(c.bound, c.oracle)
    o = rd("emw_ours.csv.gz")
    o = o[o.kind == "matched"]
    pdec = o.groupby(["beta0", "L", "rate"]).p_decision.apply(lambda s: float((s < 0.05).mean())).rename("p_decision")
    pw = w.groupby(["cap", "beta0", "L", "rate"]).power.mean().rename("uniform").reset_index()
    t = pw.merge(c[["beta0", "L", "rate", "cap", "ceiling"]], on=["beta0", "L", "rate", "cap"], how="left")
    t = t.merge(pdec.reset_index(), on=["beta0", "L", "rate"], how="left")
    print(f"{nseed} test constructions x 2000 series per cell")
    for cap in (2.0, 1.5):
        print(f"cap {cap}: uniform / ceiling / p_decision (cap-2 trend_test), %")
        tt = t[t.cap == cap].copy()
        tt["cell"] = [f"{100 * a:.1f} / {'-' if np.isnan(b) else f'{100 * b:.1f}'} / {100 * p:.1f}"
                      for a, b, p in zip(tt.uniform, tt.ceiling, tt.p_decision)]
        print(tt.pivot_table(index=["beta0", "rate"], columns="L", values="cell", aggfunc="first").to_string())
    wap = pd.concat([rd(f"uniform_wap_L{L}.csv") for L in (10, 20, 40)])
    print("\nweighted average power over the test's own alternatives vs the EMW bound for them (cap 2):")
    print(wap[["L", "wap", "bound", "se", "n_alt"]].to_string(index=False))


def reclen():
    print("\n== Study 11: records of studies 6/8 (spectral synthesis) ==")
    d = rd("uniform_reclen.csv.gz")
    m = rd("mdt_validate_100rep.csv.gz")
    m = m[m.seed.isin(d.seed)]
    a = d.groupby(["cell", "L"]).agg(n=("seed", "size"), uniform=("p_uniform", lambda s: (s <= 0.05).mean()),
                                    cap15=("p_cap1.5", lambda s: (s <= 0.05).mean()),
                                    cap10=("p_cap1.0", lambda s: (s <= 0.05).mean()),
                                    ci_cover=("true_slope", "size"),
                                    mdt_med=("mdt", "median"), runtime=("runtime", "median"))
    cov = d.assign(c=(d.ci_lo <= d.true_slope) & (d.true_slope <= d.ci_hi)).groupby(["cell", "L"]).c.mean()
    a["ci_cover"] = cov
    b = m.groupby(["cell", "L"]).p_decision.apply(lambda s: (s < 0.05).mean()).rename("p_decision")
    a = a.join(b)
    print(a.to_string(float_format=lambda v: f"{v:.3f}"))


def robust():
    print("\n== Study 12: robust=True, Gaussian false-trend rate (cap 2) ==")
    for L in (10, 20, 40):
        g = rd(f"robust_grid_L{L}.csv.gz")
        r = rd(f"robust_refine_L{L}.csv")
        print(f"  {L} yr: grid of {len(g)} points, mean {g.rate.mean():.4f}, max {g.rate.max():.4f}, "
              f"points > 0.055: {(g.rate > 0.055).sum()}; refined max (n={r.n.iloc[0]}) {r.rate.max():.4f}")
    d = pd.concat([rd(f"robust_contam_L{L}.csv") for L in (10, 20, 40)])
    print("\n== Study 12: contamination; largest false-trend rate over the trend-free points ==")
    print(d[d.rate == 0].groupby(["case", "L"])[["plain", "robust"]].max().unstack("L")
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print("\npower at the worlds (trend 0.5 / 1 SD per decade):")
    w = d[d.rate > 0].pivot_table(index=["beta", "rate", "case"], columns="L", values=["plain", "robust"])
    print(w.to_string(float_format=lambda v: f"{v:.2f}"))
    print("\npoints treated per series:")
    print(d.groupby(["case", "L"]).clipped_per_series.mean().unstack().to_string(float_format=lambda v: f"{v:.2f}"))


def flow():
    print("\n== Study 12: flow adjustment (simulation, 20 yr) ==")
    d = rd("flow_uniform.csv.gz")
    rows = []
    for c, g in d.groupby("cell", sort=False):
        r = dict(cell=c, n=len(g))
        for tag in ("raw", "flow"):
            r[f"{tag}_pdec"] = (g[f"{tag}_p_decision"] < 0.05).mean()
            r[f"{tag}_unif"] = (g[f"{tag}_p_uniform"] <= 0.05).mean()
            r[f"{tag}_unif15"] = (g[f"{tag}_p_uniform_cap15"] <= 0.05).mean()
            r[f"{tag}_mdt"] = np.median(g[f"{tag}_mdt"]) * 10
            r[f"{tag}_beta"] = np.median(g[f"{tag}_beta_hat"])
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n== Study 12: 12 USGS nitrate records ==")
    u = rd("usgs_uniform.csv")
    cols = ["site", "subset", "flow", "robust", "n", "n_clipped", "beta_hat", "f_hat", "p_uniform", "beta_tipping",
            "cap_consistent", "ci_empty", "slope_sd_dec", "ci_lo_sd_dec", "ci_hi_sd_dec", "mdt_sd_dec", "p_decision",
            "mdt_test_sd_dec"]
    u = u.sort_values(["site", "subset", "flow", "robust"])
    print(u[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n== Study 12: non-Gaussian diagnostics of the USGS records ==")
    print(rd("usgs_nongaussian.csv").to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    for f in (validity, power, robust, flow):
        try:
            f()
        except FileNotFoundError as e:
            print(f"[{f.__name__}: missing {e.filename}]")
