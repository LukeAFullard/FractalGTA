"""Should the richer flow model of guide section 4a.1 become the flow adjustment for trend reporting?

A4's hybrid study found that a richer parametric flow model predicts held-out grabs best (+16% / +11% over WRTDS).
Before using it for trends, two checks on the 77 real USGS series:

  trends   the flow-adjusted and sponge-normalised trend under the current and the rich designs (same data, same
           B and seeds). Do estimates, SEs and conclusions change?
  placebo  the A1 placebo test (independent synthetic 1/f^b covariates on the real grab dates; true effect zero)
           with the rich sponge design as the mean model. Is the test still calibrated with ~6 more columns?

Designs (log Q standardised, so the trend coefficient is the trend at mean log Q):
  flow          level + 2 harmonics + log Q + (log Q)^2                                        + trend  (current)
  sponge        flow + S90 + S1095                                                             + trend  (current)
  rich_flow     flow + (log Q)^3 + log Q x season (1 harmonic) + log Q x time                  + trend
  rich_sponge   rich_flow + S90 + S1095                                                        + trend
  rich_sponge_nodrift   rich_sponge without log Q x time (C-Q slope held constant)

Usage: python rich_design_usgs.py trends|placebo|score OUTDIR CACHE [B]
Per-series results are cached in OUTDIR, so a run can be resumed.
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_usgs_fgta_wq as ru  # noqa: E402
import placebo_calibration as pc  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

DESIGNS = ["flow", "sponge", "rich_flow", "rich_sponge", "rich_sponge_nodrift"]


def designs(t, feats):
    one = np.ones((t.size, 1))
    H2, H1 = harmonics(t, 2), harmonics(t, 1)
    lq = feats["flow"][:, 0]
    q3 = lq ** 3
    tt = trend_column(t)
    extra = [((q3 - q3.mean()) / q3.std())[:, None], lq[:, None] * H1]
    drift = (lq * tt)[:, None]
    base = [one, H2, feats["flow"]]
    return {"flow": np.column_stack(base),
            "sponge": np.column_stack(base + [feats["sponge"]]),
            "rich_flow": np.column_stack(base + extra + [drift]),
            "rich_sponge": np.column_stack(base + extra + [drift, feats["sponge"]]),
            "rich_sponge_nodrift": np.column_stack(base + extra + [feats["sponge"]])}


def trends_one(args):
    w, q, lab, sp, cache, outdir, B = args
    f = outdir / f"trend_{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    data = ru.load_series(w, q, sp, cache)
    if data is None:
        f.write_text("null")
        return None
    g, t, y, feats, _, _ = data
    tr = trend_column(t)
    row = dict(site=lab, species=sp, N=int(t.size))
    for nm, X0 in designs(t, feats).items():
        rng = np.random.default_rng(zlib.crc32(f"{lab}{sp}".encode()))
        r = fw.signal_test(t, y, X0, tr, B=B, rng=rng)
        row.update({f"slope_{nm}": r.estimate, f"se_{nm}": r.se, f"lo_{nm}": r.ci95[0], f"hi_{nm}": r.ci95[1],
                    f"p_{nm}": r.p_boot, f"beta_{nm}": r.fit_h1.beta, f"nug_{nm}": r.fit_h1.nugget_fraction})
    f.write_text(json.dumps(row))
    return row


def placebo_one(args):
    w, q, lab, sp, cache, outdir, B = args
    f = outdir / f"placebo_{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    data = ru.load_series(w, q, sp, cache)
    if data is None:
        f.write_text("[]")
        return []
    g, t, y, feats, _, _ = data
    X0 = np.column_stack([designs(t, feats)["rich_sponge"], trend_column(t)])
    rng = np.random.default_rng(zlib.crc32(f"placebo{lab}{sp}".encode()))      # same placebos as A1
    pls = [(b, k, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS for k in range(4)]
    base = fw.FractalEngine(t, y, X0, pls[0][2][:, None])
    rows = []
    for b, k, x1 in pls:
        r = fw.signal_test(t, y, X0, x1, B=B, rng=rng, ci=False, engine=base.with_signal(x1[:, None]))
        rows.append(dict(site=lab, species=sp, N=int(t.size), placebo_beta=b, draw=k, p_boot=r.p_boot,
                         p_plug=r.p_plugin))
    f.write_text(json.dumps(rows))
    return rows


def score(outdir: Path):
    out = []
    T = pd.DataFrame([r for r in (json.loads(p.read_text()) for p in sorted(outdir.glob("trend_*.json"))) if r])
    T.to_csv(HERE / "rich_design_rows.csv", index=False)
    out.append(f"# Trend under current vs rich flow designs, {len(T)} series (slopes per year in log10 units; "
               "DO in mg/L)")
    out.append(f"{'design':22s} {'median SE':>10s} {'SE vs current':>14s} {'p<0.05':>7s} {'median beta':>11s}")
    for nm in DESIGNS:
        ref = "flow" if "flow" in nm else "sponge"
        ratio = (T[f"se_{nm}"] / T[f"se_{ref}"]).median()
        out.append(f"{nm:22s} {T[f'se_{nm}'].median():10.4f} {ratio:14.2f} {int((T[f'p_{nm}'] < 0.05).sum()):5d}/{len(T)}"
                   f" {T[f'beta_{nm}'].median():11.2f}")
    for a, b in [("flow", "rich_flow"), ("sponge", "rich_sponge"), ("rich_sponge", "rich_sponge_nodrift")]:
        sa, sb = T[f"slope_{a}"], T[f"slope_{b}"]
        sig_a, sig_b = T[f"p_{a}"] < 0.05, T[f"p_{b}"] < 0.05
        z = (sb - sa) / T[f"se_{a}"]
        out.append(f"\n## {a} -> {b}")
        out.append(f"Spearman r of slopes {stats.spearmanr(sa, sb)[0]:.2f}; same sign {np.mean(np.sign(sa) == np.sign(sb)):.0%};"
                   f" median |change| = {np.median(np.abs(z)):.2f} SE (of {a}); |change| > 1 SE in {int((np.abs(z) > 1).sum())}")
        out.append(f"significance: both {int((sig_a & sig_b).sum())}, only {a} {int((sig_a & ~sig_b).sum())}, "
                   f"only {b} {int((~sig_a & sig_b).sum())}, neither {int((~sig_a & ~sig_b).sum())}")
        ch = T[(sig_a != sig_b) | (np.abs(z) > 1.5)]
        for _, r in ch.iterrows():
            out.append(f"  {r.site:12s} {r.species:5s} {a}: {r[f'slope_{a}']:+.4f} (p {r[f'p_{a}']:.3f})  "
                       f"{b}: {r[f'slope_{b}']:+.4f} (p {r[f'p_{b}']:.3f})")
    P = [r for p in sorted(outdir.glob("placebo_*.json")) for r in json.loads(p.read_text())]
    if P:
        P = pd.DataFrame(P)
        P.to_csv(HERE / "rich_design_placebo_rows.csv", index=False)
        P["rej"] = P.p_boot < 0.05
        P["rej_plug"] = P.p_plug < 0.05
        lo, hi = pc.cluster_ci(P.rename(columns={"rej": "r"}), "r")
        out.append(f"\n# A1 placebo test with the rich_sponge design: {len(P)} tests on "
                   f"{P.groupby(['site', 'species']).ngroups} series, target 5%")
        out.append(f"bootstrap: {100 * P.rej.mean():.1f}% ({100 * lo:.1f}-{100 * hi:.1f}); by placebo b: "
                   + ", ".join(f"{b}: {100 * d.rej.mean():.1f}%" for b, d in P.groupby("placebo_beta"))
                   + f"; plug-in {100 * P.rej_plug.mean():.1f}%")
        out.append("by species: " + ", ".join(f"{sp} {100 * d.rej.mean():.1f}%" for sp, d in P.groupby("species")))
        q = np.quantile(P.p_boot, [0.05, 0.1, 0.25, 0.5])
        out.append("p-value quantiles 5/10/25/50%: " + " ".join(f"{x:.3f}" for x in q))
    return "\n".join(out)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache = Path(sys.argv[3])
    B = int(sys.argv[4]) if len(sys.argv) > 4 else (299 if stage == "trends" else 199)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, outdir, B) for w, q, lab in ru.SITES for sp in ru.SPECIES]
    fn = trends_one if stage == "trends" else placebo_one
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        for r in ex.map(fn, jobs):
            if r:
                rr = r[0] if isinstance(r, list) else r
                print(f"# done {rr['site']} {rr['species']}", file=sys.stderr, flush=True)
