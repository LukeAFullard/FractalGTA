"""Study C02: fgta_wq against WRTDS with antecedent flow (validation/competitors/COMPETITORS_PROTOCOL.md, study 2;
docs/validation.md §15).

The competitors are the USGS's own code: WRTDSplus 1.0.0 (four-dimensional WRTDS with a fourth variable Z) on EGRET.
  C1   Z = long-term flow anomaly (LTFA), with WRTDSplus's trend test runPairsBoot4D (arenas A, B, C, D)
  C1b  Z = mid-term flow anomaly (MTFA) (arenas C, D)
  C2   Zhang and Ball (2017) average discounted flow, ln ADF as a sixth regression term (definition from the R package
       adc; arenas C, D)
  secondary: fgta_wq's flow- and storage-adjusted test with LTFA in place of its storage terms (arenas A, B)
The flow anomalies come from waterData::compAnom(which = 1), WRTDSplus's own route; ADF from adc::sdf (delta 0.95).

The notebooks run the original scripts' functions unchanged: validation/competitors/antecedent.py and antecedent.R.
They use the datasets of study W04 (arenas A, B and D: the same records, seeds and folds) and the sensor downloads of
study W04C (arena C), so the W04 and W04C data notebooks must have been run first. The fgta_wq, WRTDS and WRTDS-K
results the comparison uses are W04's and W04C's: they were computed on the same data.

Inputs (data notebook, C02 inputs):
  - z: for each template, LTFA, MTFA, STFA and ln ADF over the gap-free run of daily flow that ends on 30 September
    2012 (`antecedent.py zprep`, which calls `antecedent.R z`);
  - c_sites, c_runs: the arena C sites and the 108 head-to-head runs that every method completed
    (validation/competitors/arena_c_sites.csv, arena_c_runs.csv); each run's grab samples are counted and summed
    again from the W04C download and compared with the committed fingerprint.

Scale (COMPETITORS_PROTOCOL.md, 25 December 2026): the four-dimensional bootstrap costs about 10 times WRTDS's, so
arenas A and B use the protocol's reduced set (960 datasets: arena A draw 0; arena B linear changes and the unchanged
records). One test takes about 75 CPU-minutes. Arena D does not run templates on which a fold leaves WRTDSplus too few
training samples (the script's rule, written before the runs).
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import core
from . import w04
from . import w04c

STUDY = "C02"
V = core.REPO / "validation"
for _p in (V, V / "competitors", V / "wrtds"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

R_PACKAGES = ["EGRET", "EGRETci", "jsonlite", "adc"]
R_SOURCES = [
    # WRTDSplus is not on CRAN; the USGS's GitLab, tag 1.0.0 (CC0), the commit the documented runs used
    dict(package="WRTDSplus", kind="git", url="https://code.usgs.gov/water/wrtdsplus.git", tag="1.0.0",
         commit="e3e63ff7b9967b901f74e84caeb890a12b980cf5",
         deps=["EGRET", "EGRETci", "survival", "oce", "foreach", "metR", "dplyr", "ggplot2", "plotly", "rlang"]),
    # waterData was archived by CRAN; version 1.0 is the one the documented runs used. Its compAnom(which = 1) is
    # the same computation as in the last archived version, 1.0.8, which only adds a check of the record's length.
    dict(package="waterData", kind="tarball",
         url="https://cran.r-project.org/src/contrib/Archive/waterData/waterData_1.0.tar.gz",
         sha256="4173a4e9466fd74d6fd7663c31972067e6b1783d13fe88ce6dd9b2cf40a26fcb",
         deps=["lattice", "latticeExtra", "XML"]),
]
KINDS = {"ltfa": "WRTDSplus, Z = long-term flow anomaly (C1)", "mtfa": "WRTDSplus, Z = mid-term flow anomaly (C1b)",
         "adf": "Zhang-Ball ln ADF, definition from adc (C2)"}
LN10 = np.log(10.0)


def ensure_r():
    return core.ensure_r(R_PACKAGES, sources=R_SOURCES)


# ---------------------------------------------------------------- inputs

def _need(study, name, smoke):
    try:
        return core.read_input(study, name, smoke, dtype=str)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{study} inputs not found: run the {study} data notebook first ({e})") from None


def _w04c_sites(smoke):
    tmp = core.work_dir(STUDY, "w04c_sites", smoke)
    core.unpack_files(_need("W04C", "sites", smoke), tmp)
    return set(pd.read_csv(tmp / "sites.csv", dtype={"site": str}).site)


def build_inputs(smoke=False, workers=None):
    import antecedent as ant
    import sensor_loads as sl
    ensure_r()
    work = core.work_dir(STUDY, "data", smoke)
    W, cache, WS = work / "W", work / "flowcache", work / "WS"
    core.unpack_files(_need("W04", "w_records", smoke), W)
    core.unpack_files(_need("W04", "flowcache", smoke), cache)
    ant.zprep(W, cache)
    T = pd.read_csv(W / "templates.csv", dtype=str)
    missing = [t for t in T.tid if not (W / "z" / f"{t}.csv").exists()]
    print(f"antecedent-flow variables: {len(T) - len(missing)} of {len(T)} templates"
          + (f"; failed: {missing}" if missing else ""))

    sites = pd.read_csv(V / "competitors" / "arena_c_sites.csv", dtype=str)
    runs = pd.read_csv(V / "competitors" / "arena_c_runs.csv", dtype={"site": str})
    if smoke:
        keep = _w04c_sites(smoke)
        sites, runs = sites[sites.site.isin(keep)], runs[runs.site.isin(keep)]
    WS.mkdir(parents=True, exist_ok=True)
    sites.to_csv(WS / "sites.csv", index=False)
    runs.to_csv(WS / "c_runs.csv", index=False)
    core.unpack_files(_need("W04C", "raw", smoke), WS)
    S = sites.set_index("site")
    diff = []
    for r in runs.itertuples():
        s = S.loc[r.site].to_dict()
        s["site"] = r.site
        d, a, b, q = sl.load_site(WS, s)
        g = sl.grabs(d, a, b, r.scheme, int(r.rep))
        if len(g) != r.n_grabs or abs(round(float(g.value.sum()), 4) - r.grab_sum) > 1e-6:
            diff.append(f"{r.name} ({len(g)} grabs, sum {g.value.sum():.4f}; committed {r.n_grabs}, {r.grab_sum})")
    print(f"arena C: {len(runs)} runs at {len(sites)} sites; grab samples that differ from the committed fingerprint "
          f"(a revised USGS record): {len(diff)}" + (": " + "; ".join(diff[:10]) if diff else ""))
    return {
        "z": core.pack_files(W, sorted((W / "z").glob("T*.csv"))),
        "c_sites": core.pack_files(WS, [WS / "sites.csv"]),
        "c_runs": core.pack_files(WS, [WS / "c_runs.csv"]),
    }


# ---------------------------------------------------------------- method runs

def _work(method, smoke, shard, w04_parts, c02_parts=("z",)):
    work = core.work_dir(STUDY, f"{method}_shard{shard}", smoke)
    where = {"w_records": work / "W", "w_datasets": work / "W", "flowcache": work / "flowcache",
             "d_folds": work / "WD", "z": work / "W"}
    for name in w04_parts:
        core.unpack_files(_need("W04", name, smoke), where[name])
    for name in c02_parts:
        core.unpack_files(core.read_input(STUDY, name, smoke, dtype=str), where[name])
    return work / "W", work / "flowcache", work / "WD"


def _items_ab(method, smoke, shard):
    import antecedent as ant
    import head_to_head as hh
    fgta = method.startswith("fgta")
    W, cache, _ = _work(method, smoke, shard, ["w_records", "w_datasets"] + (["flowcache"] if fgta else []))
    for sub in ("out_ltfa", "out_fgta_ltfa"):
        (W / sub).mkdir(exist_ok=True)
    T = pd.read_csv(W / "templates.csv", dtype=str).set_index("tid")
    D = ant.reduced(hh._order(pd.read_csv(W / "datasets.csv", dtype={"tid": str})))
    return [(r.name, dict(scenario=w04._scenario(r), trend_true=float(r.target)),
             dict(name=r.name, tid=r.tid, seed=int(r.seed), gauge=T.gauge[r.tid], wq=T.windowQ[r.tid], W=str(W),
                  cache=str(cache)))
            for r in D.itertuples()]


def m_wrtdsplus_ltfa_test(p):
    import antecedent as ant
    W = Path(p["W"])
    out = W / "out_ltfa"
    fo, fe, log = out / f"{p['name']}.json", out / f"{p['name']}.fails", out / f"{p['name']}.log"
    fo.unlink(missing_ok=True)
    fe.unlink(missing_ok=True)
    for attempt in range(3):   # as in the original: an error is recorded only on the third failure
        ant.test_one((p["name"], p["tid"], p["wq"], p["seed"], W, "ltfa", out))
        if fo.exists():
            break
        core.check_environment_fault(log.read_text() if log.exists() else "")
        time.sleep(30 * (attempt + 1))
    j = json.loads(fo.read_text())
    if "error" in j:
        text = log.read_text() if log.exists() else ""
        core.check_environment_fault(text)
        raise RuntimeError(j["error"] + (" | " + text[-300:] if text else ""))
    return dict(p=j["pValC"], estimate=j["logchange"], extra=j)


def m_fgta_wq_ltfa_test(p):
    import antecedent as ant
    W = Path(p["W"])
    fo = W / "out_fgta_ltfa" / f"{p['name']}.json"
    fo.unlink(missing_ok=True)
    ant.fgta_ltfa_one((p["name"], p["tid"], p["gauge"], p["seed"], W, Path(p["cache"])))
    j = json.loads(fo.read_text())
    if "error" in j:
        raise RuntimeError(j["error"])
    return dict(p=j["ltfa"]["p"], estimate=j["ltfa"]["est"], extra=j)


def _items_d(method, smoke, shard):
    W, _, WD = _work(method, smoke, shard, ["w_records", "d_folds"])
    T = pd.read_csv(W / "templates.csv", dtype=str)
    return [(t.tid, dict(scenario="D", trend_true=np.nan), dict(tid=t.tid, WD=str(WD), W=str(W)))
            for t in T.itertuples()]


def m_cv(kind, p):
    import antecedent as ant
    WD, W, tid = Path(p["WD"]), Path(p["W"]), p["tid"]
    sd = WD / tid
    if ant.too_few(WD, tid):
        raise RuntimeError("not run: a fold leaves WRTDSplus at most 100 training samples or at most 50 "
                           "uncensored ones, so it would stop (the script's rule, written before the runs)")
    cvf, fails, log = sd / f"cv_{kind}.csv", sd / f"cv_{kind}.fails", sd / f"cv_{kind}.log"
    cvf.unlink(missing_ok=True)
    fails.unlink(missing_ok=True)
    for _ in range(2):          # as in the original: a fit that fails twice is given up
        ant.cv_one((WD, W, tid, kind))
        if cvf.exists():
            break
        core.check_environment_fault(log.read_text() if log.exists() else "")
    if not cvf.exists():
        raise RuntimeError("antecedent.R cv failed twice: " + (log.read_text()[-300:] if log.exists() else ""))
    # as antecedent.cv_summary: held-out uncensored samples, RMSE in log10, sha256 of the file (16 characters)
    smp = pd.read_csv(sd / "sample.csv")
    m = pd.read_csv(cvf).merge(smp[["date", "value", "remark"]], on="date")
    m = m[m.remark.fillna("") != "<"]
    h = hashlib.sha256(cvf.read_bytes()).hexdigest()[:16]
    rows = []
    for scheme, g in m.groupby("scheme"):
        e = np.log10(g.value) - g.yhat / LN10
        rows.append(dict(record_suffix=f"_{scheme}", scenario=f"D_{scheme}",
                         estimate=float(np.sqrt(np.mean(e ** 2))),
                         extra=dict(n=len(g), sha256=h, statistic="RMSE of log10 concentration")))
    rows[0]["extra"]["files"] = {f"cv_{kind}.csv": cvf.read_text()}
    return dict(rows=rows)


def _items_c(method, smoke, shard):
    work = core.work_dir(STUDY, f"{method}_shard{shard}", smoke)
    WS = work / "WS"
    for name in ("c_sites", "c_runs"):
        core.unpack_files(core.read_input(STUDY, name, smoke, dtype=str), WS)
    core.unpack_files(_need("W04C", "raw", smoke), WS)
    R = pd.read_csv(WS / "c_runs.csv", dtype={"site": str})
    return [(r["name"], dict(scenario=f"C_{r['scheme']}", trend_true=np.nan), dict(WS=str(WS), run=r))
            for r in R.to_dict("records")]


def m_loads(kind, p):
    import antecedent as ant
    WS, r = Path(p["WS"]), p["run"]
    (WS / f"runs_{kind}").mkdir(exist_ok=True)
    fo = WS / f"runs_{kind}" / f"{r['name']}.json"
    fo.unlink(missing_ok=True)
    ant.loads_one((WS, r, kind))
    j = json.loads(fo.read_text())
    if "error" in j:            # kept as the original wrote it, so the comparison can rebuild the file exactly
        log = WS / f"tmp_{kind}" / r["name"] / "r.log"
        core.check_environment_fault(j["error"] + (log.read_text() if log.exists() else ""))
        return dict(rows=[dict(error=j["error"][:500], extra=dict(json=j))])
    fp = dict(n_grabs=j.get("n_grabs"), grab_sum=j.get("grab_sum"),
              same_grabs_as_committed=bool(j.get("n_grabs") == r["n_grabs"]
                                           and abs(j.get("grab_sum", np.nan) - r["grab_sum"]) <= 1e-6))
    return dict(rows=[dict(record_suffix=f"_wy{u['wy']}", estimate=u["est"],
                           extra=dict(fp, json=j) if i == 0 else fp)
                      for i, u in enumerate(j["units"])])


METHODS = {
    "wrtdsplus_ltfa_test": dict(fn=m_wrtdsplus_ltfa_test, items=_items_ab, chunk=1, r=True),
    "fgta_wq_ltfa_test": dict(fn=m_fgta_wq_ltfa_test, items=_items_ab, chunk=10, r=False),
    "wrtdsplus_ltfa_prediction": dict(fn=partial(m_cv, "ltfa"), items=_items_d, chunk=1, r=True),
    "wrtdsplus_mtfa_prediction": dict(fn=partial(m_cv, "mtfa"), items=_items_d, chunk=1, r=True),
    "zhang_ball_adf_prediction": dict(fn=partial(m_cv, "adf"), items=_items_d, chunk=1, r=True),
    "wrtdsplus_ltfa_loads": dict(fn=partial(m_loads, "ltfa"), items=_items_c, chunk=1, r=True),
    "wrtdsplus_mtfa_loads": dict(fn=partial(m_loads, "mtfa"), items=_items_c, chunk=1, r=True),
    "zhang_ball_adf_loads": dict(fn=partial(m_loads, "adf"), items=_items_c, chunk=1, r=True),
}
PREDICTION = {"ltfa": "wrtdsplus_ltfa_prediction", "mtfa": "wrtdsplus_mtfa_prediction",
              "adf": "zhang_ball_adf_prediction"}
LOADS = {"ltfa": "wrtdsplus_ltfa_loads", "mtfa": "wrtdsplus_mtfa_loads", "adf": "zhang_ball_adf_loads"}


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    spec = METHODS[method]
    if spec["r"]:
        ensure_r()
    if smoke and method == "wrtdsplus_ltfa_test":
        os.environ["C02_NBOOT"] = "10"          # smoke tests only: 10 bootstrap replicates instead of 100
    else:
        os.environ.pop("C02_NBOOT", None)
    items = spec["items"](method, smoke, shard)
    return core.run_records(STUDY, method, items, spec["fn"], chunk=spec["chunk"], workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


first_look = w04.first_look


# ---------------------------------------------------------------- comparison

def _documented_sections():
    """study2_scores.txt split at its '## ' headings."""
    text = (V / "competitors" / "study2_scores.txt").read_text()
    parts, key = {}, None
    for line in text.splitlines():
        if line.startswith("## ") and not line.startswith("## fold"):
            key = line[3:].strip()
            parts[key] = []
        elif key:
            parts[key].append(line)
    return {k: "\n".join(v).strip("\n") + "\n" for k, v in parts.items()}


def _scored(fn, args, doc_text, out, name):
    """Run an original score function, keep what it printed and returned, and diff the printout against the
    documented section."""
    box = {}
    work = core.work_dir(STUDY, f"doc_{name}", False)
    doc = work / f"documented_{name}.txt"
    doc.write_text(doc_text)
    w04._score(lambda *a: box.update(X=fn(*a)), args, work / "no_rows_file", doc, out, f"{name}.txt")
    return box.get("X")


def report(smoke=False):
    out = core.tree(smoke) / "compare" / STUDY
    out.mkdir(parents=True, exist_ok=True)
    docs = _documented_sections()
    print("=" * 100, "\nArenas A and B: trend tests\n" + "=" * 100)
    report_ab(smoke, out, docs["Arenas A and B"])
    print("\n" + "=" * 100, "\nArena C: annual nitrate loads\n" + "=" * 100)
    report_c(smoke, out, docs["Arena C"])
    print("\n" + "=" * 100, "\nArena D: held-out prediction\n" + "=" * 100)
    report_d(smoke, out, docs["Arena D"])
    if smoke:
        print("\nSMOKE TEST: WRTDSplus's bootstrap ran 10 replicates (not 100), so its p-values cannot match; G5 records "
              "use the rotation of the smoke templates only; the scores cover a few templates, not the study.")


def report_ab(smoke, out, doc_text):
    import antecedent as ant
    W, have = w04.ab_workdir(smoke, name="compare_for_C02")
    have["wrtdsplus_ltfa_test"] = w04.write_outputs(STUDY, "wrtdsplus_ltfa_test", smoke, W / "out_ltfa")
    have["fgta_wq_ltfa_test"] = w04.write_outputs(STUDY, "fgta_wq_ltfa_test", smoke, W / "out_fgta_ltfa")
    D = ant.reduced(pd.read_csv(W / "datasets.csv", dtype={"tid": str}))
    every = D.name.isin(set.intersection(*have.values()))
    print(f"reduced datasets: {len(D)}; with results from all four tests: {int(every.sum())} "
          + ", ".join(f"({m}: {int(D.name.isin(h).sum())})" for m, h in have.items()))
    if not every.any():
        print("nothing to score yet")
        return
    D[every].to_csv(W / "datasets.csv", index=False)
    X = _scored(ant.score_trend, (W, "ltfa"), doc_text, out, "arenas_A_B")
    if X is None:
        return
    new = X.rename(columns={"l_p": "ltfa2_p", "l_est": "ltfa2_est", "l_C": "ltfa2_C"})
    new.to_csv(out / "study2_trend_rows.csv", index=False)
    doc = pd.read_csv(V / "competitors" / "study2_trend_rows.csv", dtype={"tid": str}, float_precision="round_trip")
    a = w04._agree(new, doc, "name", ["c_p", "c_logchange", "ltfa2_p", "ltfa2_est", "ltfa2_C"])
    a.to_csv(out / "study2_trend_rows_vs_documented.csv", index=False)
    print("\nPer dataset, rerun against the committed study2_trend_rows.csv (C differs by 0.5/(B+1) after the "
          "direction-confidence correction; bootstrap p-values, PROTOCOL.md 'Expected differences'):")
    print(a.to_string(index=False))


def report_c(smoke, out, doc_text):
    import antecedent as ant
    WS = core.work_dir(STUDY, "compare_c", smoke)
    written, incomplete = w04c.write_runs(WS, smoke)
    rows, have = [], {}
    for kind, method in LOADS.items():
        d = WS / f"runs_{kind}"
        d.mkdir()
        R = core.collect(STUDY, method, smoke)
        base = R.record_id.str.replace(r"_wy\d+$", "", regex=True)
        have[method] = set(base)
        for name, g in R.groupby(base):
            e = [str(x) for x in g.error.dropna() if str(x)]
            j = next((w04._extra(r)["json"] for r in g.itertuples() if "json" in w04._extra(r)), None)
            if j is None:               # the notebook itself failed (traceback in extra)
                j = dict(error=e[0] if e else "no result")
            (d / f"{name}.json").write_text(json.dumps(j))
            for u in j.get("units", []):
                rows.append(dict(name=name, kind=kind, wy=float(u["wy"]), est=u["est"], n_grabs=j.get("n_grabs"),
                                 grab_sum=j.get("grab_sum")))
    runs = pd.read_csv(V / "competitors" / "arena_c_runs.csv", dtype={"site": str})
    print(f"W04C runs complete: {written} (incomplete {incomplete}); C02 runs per competitor: "
          + ", ".join(f"{m} {len(h)}" for m, h in have.items()))
    if not written or not all(have.values()):
        print("nothing to score yet")
        return
    # score_loads reads every W04C run; keep only the runs this study ran (the smoke test runs a few sites)
    ran = set.intersection(*have.values())
    for f in (WS / "runs").glob("*.json"):
        if f.stem not in ran:
            f.unlink()
    print(f"runs scored: {len(ran)} of the {len(runs)} committed")
    _scored(ant.score_loads, (WS,), doc_text, out, "arena_C")
    new = pd.DataFrame(rows)
    new.to_csv(out / "arena_c_competitor_rows.csv", index=False)
    doc = pd.read_csv(V / "competitors" / "arena_c_competitor_rows.csv", dtype={"site": str},
                      float_precision="round_trip")
    a = w04._agree(new, doc, ["name", "kind", "wy"], ["est", "n_grabs", "grab_sum"])
    a.to_csv(out / "arena_c_competitor_rows_vs_documented.csv", index=False)
    print("\nPer run and water year, rerun against the committed arena_c_competitor_rows.csv:")
    print(a.to_string(index=False))


def report_d(smoke, out, doc_text):
    import antecedent as ant
    work = core.work_dir(STUDY, "compare_d", smoke)
    WD = work / "WD"
    core.unpack_files(_need("W04", "d_folds", smoke), WD)
    fg = w04.prediction_files("W04", "fgta_wq_prediction", smoke)
    comp = {k: w04.prediction_files(STUDY, m, smoke) for k, m in PREDICTION.items()}
    for t, files in fg.items():
        (WD / t / "fgta_cv.csv").write_text(files["fgta_cv.csv"])
    for k, got in comp.items():
        for t, files in got.items():
            (WD / t / f"cv_{k}.csv").write_text(files[f"cv_{k}.csv"])
    tids = sorted(p.name for p in WD.iterdir() if p.is_dir())
    print(f"templates: {len(tids)}; fgta_wq (W04) {len(fg)}; " + ", ".join(f"{k} {len(v)}" for k, v in comp.items()))
    if not fg or not all(comp.values()):
        print("nothing to score yet")
        return
    _scored(ant.score_cv, (WD,), doc_text, out, "arena_D")
    rows = []
    for k, m in PREDICTION.items():
        R = core.collect(STUDY, m, smoke)
        for r in R[R.error.fillna("") == ""].itertuples():
            e = w04._extra(r)
            tid, scheme = r.record_id.split("_", 1)
            rows.append(dict(tid=tid, kind=k, scheme=scheme, n=e["n"], rmse=r.estimate, sha256=e["sha256"]))
    new = pd.DataFrame(rows)
    new.to_csv(out / "study2_cv_rows.csv", index=False)
    doc = pd.read_csv(V / "competitors" / "study2_cv_rows.csv", dtype={"tid": str}, float_precision="round_trip")
    a = w04._agree(new.assign(rmse=new.rmse.round(6)), doc, ["tid", "kind", "scheme"], ["n", "rmse"])
    j = new.merge(doc, on=["tid", "kind", "scheme"], suffixes=("", "_doc"))
    print("\nPer template, rerun against the committed study2_cv_rows.csv (rmse is rounded to 6 decimals there):")
    print(a.to_string(index=False))
    print(f"cross-validation files identical to the documented ones (sha256): {int((j.sha256 == j.sha256_doc).sum())} "
          f"of {len(j)}")
    a.to_csv(out / "study2_cv_rows_vs_documented.csv", index=False)
