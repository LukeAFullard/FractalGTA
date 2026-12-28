"""Study W04: fgta_wq against WRTDS, the WRTDS bootstrap test and WRTDS-K on 120 fresh USGS records
(validation/wrtds/HEAD_TO_HEAD_PROTOCOL.md; docs/validation.md §15): arenas A, B and D. Arena C (annual loads
against sensor records) is study W04C.

The notebooks run the original scripts' own functions, unchanged: validation/wrtds/head_to_head.py (records,
WRTDS truth fits, datasets, fgta_wq and WRTDS runs, scoring), head_to_head.R, prediction_fresh.py and wrtds.R. What
this module adds is the frozen copy of their files, one notebook per method, and the results format.

Inputs (data notebook, W04 inputs):
  - the 120 templates of validation/wrtds/head_to_head_templates.csv: samples from the De Cicco et al. (2017)
    ScienceBase release, NWIS daily discharge; `head_to_head.py fetch` and `rebuild`;
  - the WRTDS fit of each real record (`truth`, EGRET), which arena A uses as the no-trend truth;
  - the arena A datasets (5 noise generators x 3 draws) and arena B datasets (the real record and 3 change shapes
    x 2 signs), `make`;
  - the arena D folds (`prediction_fresh.py prep`).
  The rebuilt datasets are checked against the sha256 and the rounded fingerprints of the original machine's
  files (validation/competitors/qwtrend_inputs_manifest.csv and qwtrend_inputs_fingerprint.csv), which cover the
  first draw of arena A, the original and linear-change records of arena B, and every arena D file.

Methods (one notebook each):
  wrtds_bootstrap_test   arenas A, B: EGRET runPairs + EGRETci runPairsBoot, 100 replicates, 200-day blocks
  fgta_wq_site_report    arenas A, B: site_report; rows for the flow-adjusted and the flow-and-storage test
  wrtds_prediction       arena D: WRTDS surfaces (yHat, SE) on held-out samples
  wrtds_k_prediction     arena D: WRTDS-K (EGRET WRTDSKalman, rho 0.9) on held-out samples
  fgta_wq_prediction     arena D: fgta_wq mean model, with kriged residual, and with storage terms
WRTDS-K is computed from a WRTDS fit, so its notebook fits WRTDS again (the same call as the WRTDS notebook); the
comparison notebook checks that the two runs' WRTDS columns are identical.
"""
import contextlib
import difflib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import core

STUDY = "W04"
V = core.REPO / "validation"
for _p in (V, V / "usgs", V / "competitors", V / "wrtds"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

TEMPLATES = V / "wrtds" / "head_to_head_templates.csv"
SMOKE_TIDS = ["T004", "T096", "T066"]          # the smallest records the documented arena D scored; T066 has non-detects
R_PACKAGES = ["EGRET", "EGRETci", "jsonlite"]
LN10 = np.log(10.0)


# ---------------------------------------------------------------- inputs

def _pack_dir(base, patterns):
    files = [f for pat in patterns for f in sorted(Path(base).glob(pat)) if f.is_file()]
    return core.pack_files(base, files)


def build_inputs(smoke=False, workers=None):
    """Download, fit and generate every input with the original functions, check them against the original
    machine's files, and return them as frozen tables."""
    import head_to_head as hh
    import prediction_fresh as pf
    core.ensure_r(R_PACKAGES)
    workers = workers or os.cpu_count() or 1
    work = core.work_dir(STUDY, "data", smoke, fresh=False)        # downloads are kept between sessions
    W, WD, cache, release = work / "W", work / "WD", work / "flowcache", work / "release"
    import shutil
    for d in (W, WD, work / "check"):
        if d.exists():
            shutil.rmtree(d)
    T = pd.read_csv(TEMPLATES, dtype=str)
    if smoke:
        T = T[T.tid.isin(SMOKE_TIDS)]
    tcsv = work / "templates.csv"
    T.to_csv(tcsv, index=False)
    hh.fetch(tcsv, release, cache)
    hh.rebuild(tcsv, release, cache, W)
    hh.truth(W, workers)
    hh.make(W, cache)
    pf.prep(W, cache, WD)
    check = check_against_original(W, cache, WD, work / "check")
    d = core.data_dir(STUDY, smoke)
    d.mkdir(parents=True, exist_ok=True)
    check.to_csv(d / "check_against_original.csv", index=False)
    return {
        "w_records": _pack_dir(W, ["templates.csv", "rec/*/*.csv"]),
        "w_truth": _pack_dir(W, ["truth/*.csv", "truth/*.json"]),
        "w_datasets": _pack_dir(W, ["datasets.csv", "noise_info.json", "ds/*.csv"]),
        "flowcache": _pack_dir(cache, ["dv_*.csv.gz"]),
        "d_folds": _pack_dir(WD, ["*/sample.csv", "*/daily.csv"]),
    }


def check_against_original(W, cache, WD, out):
    """The QWTREND input files (validation/competitors/qwtrend_inputs.py) rebuilt from these datasets, compared
    with the original machine's: exact sha256, and the sha256 of the values rounded to 12, 9 and 6 significant
    digits. T020's arena A datasets were already known not to reproduce across machines (COMPETITORS_PROTOCOL.md)."""
    import qwtrend_inputs as qi
    with contextlib.redirect_stdout(io.StringIO()):
        qi.main(W, cache, WD, out)
        qi.fingerprint(out, out / "fingerprint.csv")
    exp = pd.read_csv(V / "competitors" / "qwtrend_inputs_manifest.csv").set_index("file").sha256
    got = pd.read_csv(out / "manifest.csv").set_index("file").sha256
    fe = pd.read_csv(V / "competitors" / "qwtrend_inputs_fingerprint.csv").set_index("file")
    fg = pd.read_csv(out / "fingerprint.csv").set_index("file")
    rows = []
    for f in got.index:
        if f not in exp.index or "/" not in f:
            continue
        r = dict(file=f, folder=f.split("/")[0] + ("_" + f.split("/")[1][0] if f.startswith("ab/") else ""),
                 exact=bool(got[f] == exp[f]))
        if f in fe.index and f in fg.index:
            r["rows_equal"] = bool(fe.rows[f] == fg.rows[f])
            for k in (12, 9, 6):
                r[f"sig{k}"] = bool(fe[f"sha_sig{k}"][f] == fg[f"sha_sig{k}"][f])
        rows.append(r)
    C = pd.DataFrame(rows)
    print(f"Check against the original machine's files: {len(C)} files compared "
          f"(of {len(got)} rebuilt, {len(exp)} on the original)")
    if len(C):
        print(C.groupby("folder")[["exact", "sig12", "sig9", "sig6"]].agg(["sum", "size"]).to_string())
        bad = C[C.sig9.eq(False)]
        if len(bad):
            print("files that differ at 9 significant digits:", " ".join(bad.file[:30]),
                  "..." if len(bad) > 30 else "")
    return C


# ---------------------------------------------------------------- method runs

def _unpack(method, smoke, shard, parts):
    """A fresh local work directory with the frozen files unpacked where the original scripts expect them."""
    work = core.work_dir(STUDY, f"{method}_shard{shard}", smoke)
    where = {"w_records": work / "W", "w_truth": work / "W", "w_datasets": work / "W",
             "flowcache": work / "flowcache", "d_folds": work / "WD"}
    for name in parts:
        core.unpack_files(core.read_input(STUDY, name, smoke, dtype=str), where[name])
    return work / "W", work / "flowcache", work / "WD"


def _scenario(r):
    if r.arena == "A":
        return f"A_{r.kind}"
    return "B_orig" if r.kind == "orig" else f"B_{r.kind}_{'p' if r.sign > 0 else 'm'}"


def _items_ab(method, smoke, shard):
    import head_to_head as hh
    W, cache, _ = _unpack(method, smoke, shard, ["w_records", "w_datasets"] +
                          (["flowcache"] if method.startswith("fgta") else []))
    for sub in ("out_fgta", "out_wrtds", "logs"):
        (W / sub).mkdir(exist_ok=True)
    T = pd.read_csv(W / "templates.csv", dtype=str).set_index("tid")
    D = hh._order(pd.read_csv(W / "datasets.csv", dtype={"tid": str}))      # the original's run order
    if smoke:
        D = D[D.draw == 0]
    return [(r.name, dict(scenario=_scenario(r), trend_true=float(r.target)),
             dict(name=r.name, tid=r.tid, seed=int(r.seed), gauge=T.gauge[r.tid], wq=T.windowQ[r.tid], W=str(W),
                  cache=str(cache)))
            for r in D.itertuples()]


def m_wrtds_bootstrap_test(p):
    import head_to_head as hh
    W = Path(p["W"])
    fo = W / "out_wrtds" / f"{p['name']}.json"
    fo.unlink(missing_ok=True)
    (W / "logs" / f"{p['name']}.fails").unlink(missing_ok=True)
    import time
    for attempt in range(3):   # as in the original: a failure counts only on the third attempt
        hh.wrtds_one((p["name"], p["tid"], p["wq"], p["seed"], W))
        if fo.exists():
            break
        time.sleep(30 * (attempt + 1))     # a passing environment fault (e.g. a library being written) clears
    j = json.loads(fo.read_text())
    if "error" in j:
        log = W / "logs" / f"{p['name']}.log"
        text = log.read_text() if log.exists() else ""
        core.check_environment_fault(text)
        raise RuntimeError(j["error"] + (" | " + text[-300:] if text else ""))
    return dict(p=j["pValC"], estimate=j["logchange"], extra=j)


def m_fgta_wq_site_report(p):
    import head_to_head as hh
    W = Path(p["W"])
    fo = W / "out_fgta" / f"{p['name']}.json"
    fo.unlink(missing_ok=True)
    hh.fgta_one((p["name"], p["tid"], p["gauge"], p["seed"], W, Path(p["cache"])))
    j = json.loads(fo.read_text())
    if "error" in j:
        raise RuntimeError(j["error"])
    rows = []
    for key, label in (("flow", "flow"), ("sponge", "flow_storage")):
        t = j.get(key) or {}
        rows.append(dict(method=f"fgta_wq_site_report/{label}", p=t.get("p", np.nan), estimate=t.get("est", np.nan),
                         error="" if t else f"no {key} test: {j.get('errors')}"[:500], extra=j))
    return dict(rows=rows)


def _items_d(method, smoke, shard):
    W, cache, WD = _unpack(method, smoke, shard, ["w_records", "d_folds"] +
                           (["flowcache"] if method.startswith("fgta") else []))
    T = pd.read_csv(W / "templates.csv", dtype=str)
    return [(t.tid, dict(scenario="D", trend_true=np.nan), dict(sd=str(WD / t.tid), gauge=t.gauge, cache=str(cache)))
            for t in T.itertuples()]


def _cv_rows(m, predict, kind, label_method=None):
    """One row per cross-validation scheme: RMSE (log10) and 90% coverage on held-out uncensored samples, as in
    prediction_fresh.score. predict(m) gives the prediction and the 90% half-width (or the interval limits)."""
    m = m[m.remark.fillna("") != "<"].reset_index(drop=True)
    y = np.log10(m.value.to_numpy(float))
    pred, half = predict(m)
    rows = []
    for scheme in ("fold_random", "fold_year"):
        s = (m.scheme == scheme).to_numpy()
        e = y[s] - pred[s]
        if kind == "interval":
            lo, hi = half
            cov = float(np.mean((y[s] >= lo[s]) & (y[s] <= hi[s])))
        else:
            cov = float(np.mean(np.abs(e) <= half[s]))
        r = dict(record_suffix=f"_{scheme}", scenario=f"D_{scheme}", estimate=float(np.sqrt(np.mean(e ** 2))),
                 extra=dict(n=int(s.sum()), cov90=cov, statistic="RMSE of log10 concentration"))
        if label_method:
            r["method"] = label_method
        rows.append(r)
    return rows


def _wrtds_cv(p):
    import prediction_fresh as pf
    sd = Path(p["sd"])
    for f in ("wrtds_cv.csv", "wrtds_annual.csv", "wrtds.log"):
        (sd / f).unlink(missing_ok=True)
    pf.wrtds_one(sd)
    if not (sd / "wrtds_cv.csv").exists():
        text = (sd / "wrtds.log").read_text() if (sd / "wrtds.log").exists() else ""
        core.check_environment_fault(text)
        raise RuntimeError("wrtds.R wrote no predictions: " + text[-300:])
    files = {f: (sd / f).read_text() for f in ("wrtds_cv.csv", "wrtds_annual.csv") if (sd / f).exists()}
    return pd.read_csv(sd / "wrtds_cv.csv"), files


def m_wrtds_prediction(p):
    m, files = _wrtds_cv(p)
    rows = _cv_rows(m, lambda m: ((m.yHat / LN10).to_numpy(), (1.645 * m.SE / LN10).to_numpy()), "halfwidth")
    rows[0]["extra"]["files"] = files
    return dict(rows=rows)


def m_wrtds_k_prediction(p):
    m, files = _wrtds_cv(p)
    rows = _cv_rows(m, lambda m: ((m.kLog / LN10).to_numpy(),
                                  ((m.kLog05 / LN10).to_numpy(), (m.kLog95 / LN10).to_numpy())), "interval")
    rows[0]["extra"]["files"] = files
    return dict(rows=rows)


def m_fgta_wq_prediction(p):
    import prediction_fresh as pf
    sd = Path(p["sd"])
    (sd / "fgta_cv.csv").unlink(missing_ok=True)
    pf.fgta_one((sd, Path(p["cache"]), p["gauge"]))
    f = pd.read_csv(sd / "fgta_cv.csv")
    s = pd.read_csv(sd / "sample.csv")[["date", "value", "remark"]]
    m = f.merge(s, on="date", how="left")
    rows = []
    for col, label in (("flow_reg", "flow"), ("flow_krig", "flow_krig"), ("sponge_krig", "flow_storage_krig")):
        rows += _cv_rows(m, lambda m, c=col: (m[c].to_numpy(), (1.645 * m[f"{c}_sd"]).to_numpy()), "halfwidth",
                         f"fgta_wq_prediction/{label}")
    rows[0]["extra"]["files"] = {"fgta_cv.csv": (sd / "fgta_cv.csv").read_text()}
    return dict(rows=rows)


METHODS = {
    "wrtds_bootstrap_test": dict(fn=m_wrtds_bootstrap_test, items=_items_ab, chunk=2, r=True),
    "fgta_wq_site_report": dict(fn=m_fgta_wq_site_report, items=_items_ab, chunk=10, r=False),
    "wrtds_prediction": dict(fn=m_wrtds_prediction, items=_items_d, chunk=2, r=True),
    "wrtds_k_prediction": dict(fn=m_wrtds_k_prediction, items=_items_d, chunk=2, r=True),
    "fgta_wq_prediction": dict(fn=m_fgta_wq_prediction, items=_items_d, chunk=5, r=False),
}


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    spec = METHODS[method]
    if spec["r"]:
        core.ensure_r(R_PACKAGES)
    if smoke and method == "wrtds_bootstrap_test":
        os.environ["H2H_NBOOT"] = "10"          # smoke tests only: 10 bootstrap replicates instead of 100
    else:
        os.environ.pop("H2H_NBOOT", None)
    items = spec["items"](method, smoke, shard)
    return core.run_records(STUDY, method, items, spec["fn"], chunk=spec["chunk"], workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def first_look(rows):
    ok = rows[rows.error.fillna("") == ""]
    if ok.p.notna().any():
        return ok.assign(reject=ok.p <= 0.05).groupby(["method", "scenario"], sort=False).agg(
            records=("p", "size"), reject_at_5pct=("reject", "mean"), median_seconds=("seconds", "median"))
    return ok.groupby(["method", "scenario"], sort=False).agg(records=("estimate", "size"),
                                                              median_rmse=("estimate", "median"),
                                                              median_seconds=("seconds", "median"))


# ---------------------------------------------------------------- comparison

@contextlib.contextmanager
def _kept(path):
    """The original scoring functions write their rows file into the repository; keep the committed file and hand
    back what the rerun wrote."""
    path = Path(path)
    old = path.read_bytes() if path.exists() else None
    box = {}
    try:
        yield box
    finally:
        if path.exists():
            box["new"] = path.read_bytes()
        if old is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(old)


def _score(fn, args, rows_file, documented_output, out_dir, out_name):
    """Run an original score function, save its printed output and rows, and show how they differ from the
    committed ones."""
    buf = io.StringIO()
    with _kept(rows_file) as box, contextlib.redirect_stdout(buf):
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            print(f"\nSCORING STOPPED: {type(e).__name__}: {e} (incomplete results?)")
    text = buf.getvalue()
    (out_dir / out_name).write_text(text)
    print(text)
    new = (pd.read_csv(io.BytesIO(box["new"]), dtype={"tid": str, "site": str}, float_precision="round_trip")
           if "new" in box else None)
    if new is not None:
        new.to_csv(out_dir / Path(rows_file).name, index=False)
    if Path(documented_output).exists():
        d = list(difflib.unified_diff(Path(documented_output).read_text().splitlines(), text.splitlines(),
                                      "documented", "rerun", lineterm="", n=0))
        print(f"\n--- differences from the committed {Path(documented_output).name}: {len(d)} diff lines")
        print("\n".join(d[:200]))
    return new


def _agree(new, doc, key, cols):
    j = new.merge(doc, on=key, suffixes=("", "_doc"))
    out = []
    for c in cols:
        if c not in j or f"{c}_doc" not in j:
            continue
        a, b = pd.to_numeric(j[c], errors="coerce"), pd.to_numeric(j[f"{c}_doc"], errors="coerce")
        both = a.notna() & b.notna()
        rel = (a[both] - b[both]).abs() / np.maximum(b[both].abs(), 1e-300)
        out.append(dict(column=c, compared=int(both.sum()), identical=float((a[both] == b[both]).mean()),
                        within_1e9_relative=float((rel <= 1e-9).mean()),
                        max_abs_diff=float((a[both] - b[both]).abs().max()) if both.any() else np.nan,
                        missing_in_rerun=int((a.isna() & b.notna()).sum())))
    return pd.DataFrame(out)


def report(smoke=False):
    out = core.tree(smoke) / "compare" / STUDY
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 100, "\nArenas A and B: trend tests\n" + "=" * 100)
    report_ab(smoke, out)
    print("\n" + "=" * 100, "\nArena D: held-out prediction\n" + "=" * 100)
    report_d(smoke, out)


def _extra(row):
    return json.loads(row.extra) if isinstance(row.extra, str) and row.extra else {}


def write_outputs(study, method, smoke, dest):
    """The original per-dataset JSON files, rebuilt from a method's rows (one per record). Returns the record ids."""
    dest.mkdir(parents=True, exist_ok=True)
    R = core.collect(study, method, smoke).drop_duplicates("record_id")
    for r in R.itertuples():
        j = _extra(r)
        if not j or "traceback" in j:          # the run itself failed (the original writes an error JSON)
            j = dict(name=r.record_id, error=str(r.error))
        (dest / f"{r.record_id}.json").write_text(json.dumps(j))
    return set(R.record_id)


def ab_workdir(smoke, name="compare"):
    """A head-to-head work directory with W04's datasets and the original out_wrtds and out_fgta files."""
    work = core.work_dir(STUDY, name, smoke)
    W = work / "W"
    for part in ("w_records", "w_datasets"):
        core.unpack_files(core.read_input(STUDY, part, smoke, dtype=str), W)
    have = {m: write_outputs(STUDY, m, smoke, W / sub)
            for m, sub in (("wrtds_bootstrap_test", "out_wrtds"), ("fgta_wq_site_report", "out_fgta"))}
    return W, have


def report_ab(smoke, out):
    import head_to_head as hh
    W, have = ab_workdir(smoke)
    D = pd.read_csv(W / "datasets.csv", dtype={"tid": str})
    both = D.name.isin(have["wrtds_bootstrap_test"] & have["fgta_wq_site_report"])
    print(f"datasets: {len(D)}; with results from both methods: {int(both.sum())}; WRTDS bootstrap only "
          f"{len(have['wrtds_bootstrap_test'] - have['fgta_wq_site_report'])}; fgta_wq only "
          f"{len(have['fgta_wq_site_report'] - have['wrtds_bootstrap_test'])}")
    if not both.any():
        print("nothing to score yet")
        return
    D[both].to_csv(W / "datasets.csv", index=False)
    new = _score(hh.score, (W,), V / "wrtds" / "head_to_head_rows.csv", V / "wrtds" / "head_to_head_output.txt",
                 out, "head_to_head_output.txt")
    if new is not None:
        doc = pd.read_csv(V / "wrtds" / "head_to_head_rows.csv", dtype={"tid": str}, float_precision="round_trip")
        a = _agree(new, doc, "name", ["w_p", "w_logchange", "w_C", "flow_p", "flow_est", "flow_C", "sponge_p",
                                      "sponge_est", "sponge_C", "beta"])
        a.to_csv(out / "head_to_head_rows_vs_documented.csv", index=False)
        print("\nPer dataset, rerun against the committed head_to_head_rows.csv "
              "(C differs by 0.5/(B+1) after the direction-confidence correction):")
        print(a.to_string(index=False))
        print("Bootstrap p-values and C reproduce exactly only in the documented software environment: estimates and "
              "beta agree to about 1e-9, and those last-digit differences move a few replicates across the observed "
              "statistic (PROTOCOL.md, 'Expected differences').")
        if smoke:
            print("SMOKE TEST: the WRTDS bootstrap ran 10 replicates (not 100), so w_p and w_C cannot match; G5 "
                  "records use the rotation of the smoke templates only, so they differ from the full run.")


def prediction_files(study, method, smoke):
    """{template: {file name: text}}: the files a prediction notebook stored with its first row per template."""
    got = {}
    for r in core.collect(study, method, smoke).itertuples():
        j = _extra(r)
        if "files" in j and not (isinstance(r.error, str) and r.error):
            got[r.record_id.split("_")[0]] = j["files"]
    return got


def report_d(smoke, out):
    import prediction_fresh as pf
    work = core.work_dir(STUDY, "compare_d", smoke)
    WD = work / "WD"
    W = work / "W"
    core.unpack_files(core.read_input(STUDY, "w_records", smoke, dtype=str), W)
    T = pd.read_csv(W / "templates.csv", dtype=str)
    got = {m: prediction_files(STUDY, m, smoke)
           for m in ("wrtds_prediction", "wrtds_k_prediction", "fgta_wq_prediction")}
    diffs = []
    for t in T.tid:
        (WD / t).mkdir(parents=True, exist_ok=True)
        w, k, f = (got[m].get(t) for m in ("wrtds_prediction", "wrtds_k_prediction", "fgta_wq_prediction"))
        if w is None or k is None or f is None:
            continue
        mw = pd.read_csv(io.StringIO(w["wrtds_cv.csv"]))
        mk = pd.read_csv(io.StringIO(k["wrtds_cv.csv"]))
        for c in ("yHat", "SE", "ConcDay"):
            diffs.append(float(np.nanmax(np.abs(mw[c].to_numpy(float) - mk[c].to_numpy(float)))))
        mk[["yHat", "SE", "ConcDay"]] = mw[["yHat", "SE", "ConcDay"]]
        mk.to_csv(WD / t / "wrtds_cv.csv", index=False)
        (WD / t / "fgta_cv.csv").write_text(f["fgta_cv.csv"])
    print(f"templates with all three methods: {sum(all(t in got[m] for m in got) for t in T.tid)} of {len(T)}; "
          f"largest difference between the WRTDS and WRTDS-K notebooks' WRTDS columns: "
          f"{max(diffs) if diffs else float('nan'):.3g}")
    new = _score(pf.score, (WD,), V / "wrtds" / "prediction_fresh_rows.csv", V / "wrtds" / "prediction_fresh_output.txt",
                 out, "prediction_fresh_output.txt")
    if new is not None:
        doc = pd.read_csv(V / "wrtds" / "prediction_fresh_rows.csv", dtype={"tid": str}, float_precision="round_trip")
        cols = [c for c in doc.columns if c.startswith(("rmse", "cov90"))]
        a = _agree(new, doc, ["tid", "scheme"], cols)
        a.to_csv(out / "prediction_fresh_rows_vs_documented.csv", index=False)
        print("\nPer template, rerun against the committed prediction_fresh_rows.csv:")
        print(a.to_string(index=False))
