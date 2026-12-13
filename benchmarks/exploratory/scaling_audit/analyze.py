import sys, pandas as pd, numpy as np
d = pd.read_csv(sys.argv[1])
d["brk"] = d.sel != "single"; d["sfbrk"] = ~d.sf_sel.isin(["single", "na"])
d["cov"] = (d.ci_lo <= d.beta) & (d.beta <= d.ci_hi)
d["ciw"] = d.ci_hi - d.ci_lo
d["hitub"] = d.ci_hi >= 2.89
d["mle_err"] = d.prof_b - d.beta
d["err"] = d.b_single - d.beta
g = d[d.beta_lo.isna()].groupby("cell", sort=False)
out = g.agg(n=("seed", "size"), N=("n", "median"), bias=("err", "mean"), sd=("b_single", "std"),
            mle_bias=("mle_err", "mean"), mle_sd=("prof_b", "std"),
            fbr=("brk", "mean"), sf_fbr=("sfbrk", "mean"), sf_bias=("sf_b", lambda s: np.nan),
            cov=("cov", "mean"), ciw=("ciw", "median"), ci_ub=("hitub", "mean"), nug=("nug", "median"))
out["sf_bias"] = g.apply(lambda x: (x.sf_b - x.beta).mean())
out["rmse"] = g.apply(lambda x: np.sqrt(((x.b_single - x.beta) ** 2).mean()))
print(out.round(3).to_string())
b = d[d.beta_lo.notna()]
if len(b):
    gb = b.groupby("cell", sort=False)
    ob = gb.agg(n=("seed", "size"), conv=("sel", lambda s: (s == "convex").mean()), conc=("sel", lambda s: (s == "concave").mean()),
                sf_conv=("sf_sel", lambda s: (s == "convex").mean()), b_low=("b_low", "median"), b_high=("b_high", "median"),
                fb=("fb_yr", "median"), res=("resolvable", "mean"))
    print(ob.round(3).to_string())
print("jitter>0:", (d.jit > 0).sum(), " max cond:", d.cond.max())
