"""Summarise regional_lf.py output (plan Appendix C [P1])."""
import sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "regional_lf_regions.csv")
V = [("c_oracle", "oracle (true beta, site r)"), ("c_single", "site alone, plug-in"),
     ("c_single_bayes", "site alone, Bayes"), ("c_reg", "regional plug-in"),
     ("c_eb", "regional EB"), ("c_eb_b", "regional EB + beta unc."), ("c_hier", "hierarchical (site beta)"),
     ("c_rob", "robust prior (eps=0.25)"), ("c_max", "cautious max rule"),
     ("c_eb_cls", "beta-class EB"), ("c_eb_b_cls", "beta-class EB + beta unc."), ("c_hier_cls", "beta-class hierarchical"),
     ("c_max_cls", "beta-class cautious max")]
pd.set_option("display.width", 200)
for sc, g in d.groupby("scen"):
    n = g[g.theta == 0]
    print(f"\n=== {sc}: {g.reg.nunique()} regions, {len(n)} null sites (MC SE {100*np.sqrt(.05*.95/len(n)):.1f} pp)")
    print(f"    regional EB beta-hat: median {g.groupby('reg').b_eb.first().median():.2f}, "
          f"IQR {g.groupby('reg').b_eb.first().quantile(.25):.2f}-{g.groupby('reg').b_eb.first().quantile(.75):.2f}")
    rows = []
    for c, lab in [v for v in V if v[0] in g]:
        r = {"critical value": lab, "size %": 100 * np.mean(np.abs(n.t) > n[c]), "median crit": n[c].median()}
        for th in (1, 2, 3):
            a = g[g.theta == th]; r[f"power th={th} %"] = 100 * np.mean(np.abs(a.t) > a[c])
        rows.append(r)
    r = {"critical value": "Mann-Kendall (raw)", "size %": 100 * np.mean(n.mk_p < .05), "median crit": np.nan}
    for th in (1, 2, 3):
        a = g[g.theta == th]; r[f"power th={th} %"] = 100 * np.mean(a.mk_p < .05)
    rows.append(r)
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    if g.beta.nunique() > 1:
        n = n.assign(bin=pd.cut(n.beta, [0, 0.8, 1.2, 1.6, 2.0]))
        print("    size % by site's true beta:")
        print((n.groupby("bin", observed=True).apply(lambda h: pd.Series(
            {c: 100 * np.mean(np.abs(h.t) > h[c]) for c, _ in V if c in h} | {"n": len(h)}))).round(1).to_string())
