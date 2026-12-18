"""Catchment memory on the 77 USGS series: flow-memory half-lives, gamma travel-time tau0 (per site and pooled by
species), the flow-independent (point-like) share of nutrients, and zero-input washout envelopes.

Per series (cached as JSON, resumable):
  flow memory   fgta_wq.memory.flow_memory: season + logQ + logQ^2 + trend + EWMA store, B = 199 null replicates,
                plus a second slower store (tau >= max(90 d, 4 x first)).
  tau0          ttd_profile with X0 = season + logQ + logQ^2 ('flow') and with a trend column added ('flow+trend').
  flow-indep.   load_apportionment (season + trend nuisance, B = 199), nutrients only (NO3, NH4, TP, SRP).
Pooled by species: pool_ttd over sites, heterogeneity test, washout envelopes (diffuse-only).
Usage: python memory_usgs.py [workers]    cache: $MEM_CACHE (default scratch dir below)
"""
import json
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_usgs_fgta_wq as ru  # noqa: E402
import usgs_data as ud  # noqa: E402
from fgta_wq import memory as mm  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

DATA = Path(os.environ.get("USGS_CACHE", "/tmp/claude-0/s/424234741324/scratchpad/usgs/cache"))
OUT = Path(os.environ.get("MEM_CACHE", "/tmp/claude-0/s/424234741324/scratchpad/mem_usgs"))
NUTRIENTS = ("NO3", "NH4", "TP", "SRP")


def load(w, q, sp):
    d = ru.load_series(w, q, sp, DATA)
    if d is None:
        return None
    g, t, y, feats, _, _ = d
    qd = ud.fetch_daily_q(q, ru.Q0, ru.WQ1, DATA)
    qd["date"] = pd.to_datetime(qd["date"])
    qday = ((qd["date"] - ru.EPOCH).dt.days).to_numpy()
    return g, t, y, feats, qday, qd["q"].to_numpy()


def run(args):
    w, q, lab, sp = args
    f = OUT / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = load(w, q, sp)
    if d is None:
        return None
    g, t, y, feats, qday, qv = d
    rng = np.random.default_rng(zlib.crc32(f"{lab}_{sp}".encode()))
    log10 = ru.SPECIES[sp][1]
    fm = mm.flow_memory(t, y, qday, qv, B=199, rng=rng, log10=log10)
    row = dict(site=lab, species=sp, N=int(t.size), cens=float(g.censored.mean()),
               fm_p=fm.p_value, fm_tau=fm.tau, fm_lo=fm.tau_ci[0], fm_hi=fm.tau_ci[1], fm_lo_open=fm.ci_open[0],
               fm_hi_open=fm.ci_open[1], fm_coef=fm.coef, fm_coef_se=fm.coef_se, fm_profile=list(fm.profile))
    sl = fm.slow
    row.update(sl_p=np.nan if sl is None else sl.p_value, sl_tau=np.nan if sl is None else sl.tau,
               sl_lo=np.nan if sl is None else sl.tau_ci[0], sl_hi=np.nan if sl is None else sl.tau_ci[1],
               sl_hi_open=bool(sl is not None and sl.ci_open[1]))
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"]])
    for tag, X in (("flow", X0), ("trend", np.column_stack([X0, trend_column(t)]))):
        p = mm.ttd_profile(t, y, X)
        row.update({f"ttd_{tag}_alpha": p.alpha, f"ttd_{tag}_tau0": p.tau0, f"ttd_{tag}_lo": p.tau0_ci[0],
                    f"ttd_{tag}_hi": p.tau0_ci[1], f"ttd_{tag}_hi_open": p.ci_open[1], f"ttd_{tag}": p.to_dict()})
    if sp in NUTRIENTS:
        qs = pd.Series(qv, index=qday)
        qsamp = qs.reindex(t.astype(int)).to_numpy()
        span = qs.loc[int(t.min()):int(t.max())].to_numpy()
        la = mm.load_apportionment(t, 10 ** y, qsamp, q_daily=span, B=199, rng=rng)
        row.update(ps=la.conc_share, ps_lo=la.conc_share_ci[0], ps_hi=la.conc_share_ci[1], ls=la.load_share,
                   ls_lo=la.load_share_ci[0], ls_hi=la.load_share_ci[1], lam_b=la.params[1], lam_d=la.params[3],
                   lam_rmse=la.rmse_ln)
    row = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
    f.write_text(json.dumps(row))
    return row


def profile_obj(r, tag):
    return mm.TTDProfile.from_dict(r[f"ttd_{tag}"])


def hl(v, open_=False):
    return f"{'<=' if open_ else ''}{v * np.log(2):.0f}"


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp) for w, q, lab in ru.SITES for sp in ru.SPECIES]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(run, jobs, chunksize=1) if r is not None]
    rows_all = rows
    d = pd.DataFrame(rows)
    flat = d.drop(columns=[c for c in d.columns if c.endswith("_profile") or c in ("ttd_flow", "ttd_trend")])
    flat.to_csv(HERE / "memory_usgs_rows.csv", index=False)
    print(__doc__.split("Usage")[0])
    print(f"series: {len(d)}")

    # ---------------------------------------------------------------- 1. flow memory
    det = d.fm_p < 0.05
    print("\n## 1. Flow memory (how long a wet/dry spell keeps acting on concentration)")
    print(f"store detected (bootstrap p < 0.05): {det.sum()} of {len(d)};  slow store on top: {(d.sl_p < 0.05).sum()}")
    print("half-life in days, 95% range; '<=' lower end at the 2-day grid edge; '-' not detected; "
          "slow store (months) in brackets when detected")
    cell = {}
    for _, r in d.iterrows():
        if r.fm_p >= 0.05:
            c = "-"
        else:
            c = f"{r.fm_tau * np.log(2):.0f} ({hl(r.fm_lo, r.fm_lo_open)}-{hl(r.fm_hi)}{'+' if r.fm_hi_open else ''})"
            if r.sl_p < 0.05:
                c += f" [{r.sl_tau * np.log(2) / 30.44:.0f}{'+' if r.sl_hi_open else ''} mo]"
        cell[(r.site, r.species)] = c
    tab = pd.Series(cell).unstack().reindex(columns=list(ru.SPECIES)).fillna("")
    print(tab.to_string())
    print("\nby species (detected series): median half-life (days) and median 95% range")
    g = d[det].assign(h=d.fm_tau * np.log(2), lo=d.fm_lo * np.log(2), hi=d.fm_hi * np.log(2))
    print(g.groupby("species").agg(n=("h", "size"), half_life=("h", "median"), lo=("lo", "median"),
                                   hi=("hi", "median")).round(0).to_string())

    # ---------------------------------------------------------------- 2. point share
    print("\n## 2. Flow-independent share of time-averaged concentration, % (95% range)")
    print("(effluent, septic, or steady groundwater-fed baseflow: 100% NO3 in coastal-plain farm catchments is the latter)")
    n = d[d.species.isin(NUTRIENTS)]
    cell = {(r.site, r.species): f"{100 * r.ps:.0f} ({100 * r.ps_lo:.0f}-{100 * r.ps_hi:.0f})" for _, r in n.iterrows()}
    print(pd.Series(cell).unstack().reindex(columns=list(NUTRIENTS)).fillna("").to_string())
    print(f"lower bound > 5% (flow-independent source supported): {(n.ps_lo > 0.05).sum()} of {len(n)}")

    # ---------------------------------------------------------------- 3. tau0 and washout
    print("\n## 3. Zero-input washout (gamma travel-time tau0), per site: 95% tau0 range in years")
    for tag in ("flow", "trend"):
        hi_open = d[f"ttd_{tag}_hi_open"].sum()
        lo_info = (d[f"ttd_{tag}_lo"] >= 2).sum()
        print(f"[{tag}] upper end open (only a lower limit): {hi_open} of {len(d)};  lower limit >= 2 yr: {lo_info}")
    print("\nper site, this site's data alone ('flow' design): time to half / to 10% after a total input shut-off,")
    print("as 'at least' values (fast edge of the 95% envelope), a range where tau0 is bounded on both sides, or 'at")
    print("most' where it is bounded above and reaches the bottom of the grid (0.1 yr)")
    cell = {}
    for r in rows_all:
        env = mm.washout_envelope(profile_obj(r, "flow"))
        b50, b90 = env.times["t50"], env.times["t90"]
        if env.open_slow:
            cell[(r["site"], r["species"])] = f">={mm._yr(b50[1])} / >={mm._yr(b90[1])}"
        else:
            def rg(b):
                if env.open_fast:                       # tau0 range reaches the bottom of the grid: an upper limit
                    return f"<={mm._yr(b[2])}"
                return f"{mm._yr(b[1])}-{mm._yr(b[2])}"
            cell[(r["site"], r["species"])] = f"{rg(b50)} / {rg(b90)}"
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        print(pd.Series(cell).unstack().reindex(columns=list(ru.SPECIES)).fillna("").to_string())
    print("\npooled by species (common tau0, site-specific alpha) and washout after a total input shut-off")
    print(f"{'species':7s} {'design':6s} {'het p':>6s} {'tau0 (yr)':>12s} {'alpha':>5s} {'t50':>22s} {'t90':>22s}")
    pooled = {}
    for sp in ru.SPECIES:
        sub = [r for r in rows_all if r["species"] == sp]
        for tag in ("flow", "trend"):
            P = mm.pool_ttd([profile_obj(r, tag) for r in sub])
            env = mm.washout_envelope(P)
            pooled[(sp, tag)] = (P, env)
            rng_s = f"{P.tau0_ci[0]:g}-{P.tau0_ci[1]:g}{'+' if P.ci_open[1] else ''}"

            def tt(k):
                b, lo, hi = env.times[k][:3]
                return f"{mm._yr(b)} ({mm._yr(lo)}-{mm._yr(hi)}{'+' if env.open_slow else ''})"
            print(f"{sp:7s} {tag:6s} {P.heterogeneity_p:6.2f} {rng_s:>12s} {P.alpha:5.2f} {tt('t50'):>22s} {tt('t90'):>22s}")
    print("\nRead the pooled rows only where het p is not small (NO3, NH4 and DO: do not pool; the test can only reject,")
    print("so a large p is not proof of a common tau0). Site-level statements use each site's own lower limit.")
    print("A two-speed washout (flow-independent share removed at once) is site-specific and only applies where that")
    print("share is effluent, not groundwater-fed baseflow: see memory_example.py.")
