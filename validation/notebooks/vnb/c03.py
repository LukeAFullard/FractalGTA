"""Study C03: fgta_wq against QWTREND (validation/competitors/COMPETITORS_PROTOCOL.md, C3; docs/validation.md §15).

QWTREND (R-QWTREND 2018 V4, USGS OFR 2020-1014) fits its model with a 32-bit Windows program, which does not run in
Colab (Linux), nor under Wine in the container where the study was prepared. QWTREND therefore ran on GitHub's
Windows runners (`.github/workflows/qwtrend-arenas.yml`, run 52195222663), which committed its results to the
repository (`qwtrend_trend_rows.csv`, `qwtrend_cv_summary.csv`). These notebooks:

  data       rebuild QWTREND's input files from W04's frozen datasets (`qwtrend_inputs.py`, unchanged) and compare
             them, file by file, with the inputs the Windows runner used (`qwtrend_runner_fingerprint.csv`) and
             with the datasets machine's (`qwtrend_inputs_fingerprint.csv`), to 9 significant digits (the transfer
             rule of 28 December 2026). This ties the committed QWTREND results to the data of the notebooks.
  qwtrend    collects the committed QWTREND results as rows of the shared results format, one per arena A/B dataset
             and per arena D template and fold scheme, after checking that the committed files are the ones the
             workflow wrote (sha256 fixed here). Each row records whether its input files agree with the runner's.
  compare    rebuilds the committed result files from the rows and runs `qwtrend_score.py` unchanged, with W04's
             WRTDS and fgta_wq results (computed on the same data), and diffs the output against the committed
             `qwtrend_scores.txt`.

W04's data notebook must have been run first. The scores also need W04's WRTDS bootstrap test, fgta_wq site report
and fgta_wq prediction results.
"""
import hashlib
import json
import runpy
import shutil
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import core
from . import w04

STUDY = "C03"
V = core.REPO / "validation"
COMP = V / "competitors"
for _p in (V, COMP, V / "wrtds"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# The committed QWTREND results: written by the qwtrend-arenas workflow, run 52195222663 (commit d587017)
RUN = dict(workflow=".github/workflows/qwtrend-arenas.yml", run_id="52195222663",
           commit="d58701742d50be3d9ede182ab4be44230fd1c552",
           url="https://github.com/LukeAFullard/FractalGTA/actions/runs/52195222663")
COMMITTED = {
    "qwtrend_trend_rows.csv": "604d7133d1e236c979e16d39a81d555c65b4ca8d8103509571f22e28b9874e9f",
    "qwtrend_cv_summary.csv": "eb49066a97ce18aee025d9868dedf28c0942e40f37caa25b22bdaec9297386db",
    "qwtrend_runner_fingerprint.csv": "e474aeb9f82c514afe97d27aaf0c54fb62010e6331447da34c84b05ae1a05a00",
    "qwtrend_inputs_fingerprint.csv": "1cb11ff5d2d8635e6d7249634d79c6929285f11727e269c16da0cbff734e0754",
}


def _t020a(f):
    return f.startswith("ab/A_") and "_T020_" in f


# ---------------------------------------------------------------- inputs

def _need(study, name, smoke):
    try:
        return core.read_input(study, name, smoke, dtype=str)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{study} inputs not found: run the {study} data notebook first ({e})") from None


def _sig9_differences(fp: pd.DataFrame, ref: Path):
    """Files whose values differ at 9 significant digits from a committed fingerprint, over the files both have."""
    a = fp.set_index("file").sha_sig9
    b = pd.read_csv(ref).set_index("file").sha_sig9
    common = a.index.intersection(b.index)
    return [f for f in common if a[f] != b[f]], len(common), len(a.index.difference(b.index))


def build_inputs(smoke=False, workers=None):
    import qwtrend_inputs as qi
    work = core.work_dir(STUDY, "data", smoke)
    W, cache, WD, out = work / "W", work / "flowcache", work / "WD", work / "in"
    for name, dest in (("w_records", W), ("w_datasets", W), ("flowcache", cache), ("d_folds", WD)):
        core.unpack_files(_need("W04", name, smoke), dest)
    qi.main(W, cache, WD, out)
    qi.fingerprint(out, work / "fingerprint.csv")
    fp = pd.read_csv(work / "fingerprint.csv", dtype=str, keep_default_na=False)
    man = pd.read_csv(out / "manifest.csv").set_index("file").sha256
    exp = pd.read_csv(COMP / "qwtrend_inputs_manifest.csv").set_index("file").sha256
    common = man.index.intersection(exp.index)
    exact = [f for f in common if man[f] != exp[f]]
    print(f"\nexact sha256 against the datasets machine's manifest: {len(common) - len(exact)} of {len(common)} files "
          f"identical (files here only: {len(man.index.difference(exp.index))})")
    for ref, label in (("qwtrend_runner_fingerprint.csv", "the Windows runner's inputs"),
                       ("qwtrend_inputs_fingerprint.csv", "the datasets machine's inputs")):
        bad, n, only = _sig9_differences(fp, COMP / ref)
        other = [f for f in bad if not _t020a(f)]
        tids = sorted({f.split("/")[1][:4] if f.startswith(("d/", "flow/")) else f.split("_")[2] for f in other})
        print(f"against {label}: {n} files compared (here only: {only}); differ at 9 significant digits: "
              f"{len(other)} outside T020 arena A (templates {len(tids)}: {' '.join(tids[:30])}); "
              f"T020 arena A: {len(bad) - len(other)}")
    if smoke:
        print("SMOKE TEST: generator G5 rotates the smoke templates only, so G5 files differ from the full study's")
    files = sorted(p for p in out.rglob("*.csv"))
    return {"q_inputs": core.pack_files(out, files), "q_fingerprint": fp}


# ---------------------------------------------------------------- method: collect the committed QWTREND results

@lru_cache(maxsize=None)
def _committed(name):
    p = COMP / name
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != COMMITTED[name]:
        raise RuntimeError(f"{name} is not the file the qwtrend-arenas workflow committed (sha256 {h[:16]}…, "
                           f"expected {COMMITTED[name][:16]}…): check out the code at the notebooks' REF")
    return pd.read_csv(p, dtype=str, keep_default_na=False)


@lru_cache(maxsize=None)
def _runner_sig9():
    return _committed("qwtrend_runner_fingerprint.csv").set_index("file").sha_sig9.to_dict()


def _items(method, smoke, shard):
    work = core.work_dir(STUDY, f"{method}_shard{shard}", smoke)
    core.unpack_files(core.read_input(STUDY, "q_inputs", smoke, dtype=str), work / "in")
    core.unpack_files(_need("W04", "w_datasets", smoke), work / "W")
    fp = core.read_input(STUDY, "q_fingerprint", smoke, dtype=str).set_index("file").sha_sig9.to_dict()
    J = pd.read_csv(work / "in" / "jobs.csv", dtype=str)
    D = pd.read_csv(work / "W" / "datasets.csv", dtype={"tid": str}).set_index("name")
    items = []
    for j in J.itertuples():
        files = ([f"ab/{j.name}.csv"] if j.kind == "ab" else [f"d/{j.tid}.csv"]) + [f"flow/{j.tid}.csv"]
        sig9 = {f: fp.get(f) for f in files}
        if j.kind == "ab":
            r = D.loc[j.name]
            meta = dict(scenario=w04._scenario(r), trend_true=float(r.target))
        else:
            meta = dict(scenario="D", trend_true=np.nan)
        items.append((j.name, meta, dict(kind=j.kind, name=j.name, tid=j.tid, sig9=sig9)))
    return items


def m_qwtrend(p):
    runner = _runner_sig9()
    match = {f: (h is not None and runner.get(f) == h) for f, h in p["sig9"].items()}
    prov = dict(source=f"committed by {RUN['workflow']} (GitHub Windows runners), run {RUN['run_id']}",
                run_url=RUN["url"], inputs_agree_with_runner_sig9=all(match.values()),
                inputs_differ=[f for f, ok in match.items() if not ok])
    if p["kind"] == "ab":
        T = _committed("qwtrend_trend_rows.csv")
        r = T[T.name == p["name"]]
        if len(r) != 1:
            raise RuntimeError(f"no committed QWTREND row for {p['name']}")
        r = r.iloc[0].to_dict()
        num = lambda c: float(r[c]) if r[c] != "" else np.nan  # noqa: E731
        return dict(rows=[dict(p=num("p"), estimate=num("coef"), se=num("se"), error=r["error"],
                               extra=dict(prov, row=r, statistic="estimate: QWTREND trend coefficient CV(log); "
                                                                  "p: generalised likelihood ratio test"))])
    S = _committed("qwtrend_cv_summary.csv")
    g = S[S.tid == p["tid"]]
    if not len(g):
        raise RuntimeError(f"no committed QWTREND summary for {p['tid']}")
    if (g.sha256 == "missing").any():
        r = g.iloc[0].to_dict()
        return dict(rows=[dict(error=r["error"] or "QWTREND failed", extra=dict(prov, rows=[r]))])
    return dict(rows=[dict(record_suffix=f"_{r['scheme']}", scenario=f"D_{r['scheme']}", estimate=float(r["rmse"]),
                           extra=dict(prov, row=r, n=int(r["n"]), sha256=r["sha256"],
                                      statistic="RMSE of log10 concentration"))
                      for r in g.to_dict("records")])


METHODS = {"qwtrend": dict(fn=m_qwtrend, items=_items, chunk=100)}


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    spec = METHODS[method]
    for name in COMMITTED:
        _committed(name)            # stops at once if the committed files are not the workflow's
    print(f"QWTREND results: committed by {RUN['workflow']}, run {RUN['run_id']} ({RUN['url']}); not computed in "
          "this runtime (QWTREND's fitting program is Windows-only)")
    items = spec["items"](method, smoke, shard)
    rows = core.run_records(STUDY, method, items, spec["fn"], chunk=spec["chunk"], workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)
    ex = rows.extra.fillna("").map(lambda s: json.loads(s) if s else {})
    bad = rows[~ex.map(lambda e: e.get("inputs_agree_with_runner_sig9", True))]
    print(f"rows whose input files differ from the Windows runner's at 9 significant digits: {len(bad)}"
          + (f" ({' '.join(sorted(set(bad.record_id))[:20])})" if len(bad) else ""))
    return rows


def first_look(rows):
    """Arenas A and B: the share of datasets with p <= 0.05; arena D: the median RMSE (log10)."""
    ok = rows[rows.error.fillna("") == ""]
    d = ok.scenario.str.startswith("D")
    a = ok[~d].assign(reject=ok.p <= 0.05).groupby("scenario", sort=False).agg(
        records=("p", "size"), reject_at_5pct=("reject", "mean"))
    b = ok[d].groupby("scenario", sort=False).agg(records=("estimate", "size"), median_rmse=("estimate", "median"))
    return pd.concat([a, b])


# ---------------------------------------------------------------- comparison

def _rebuilt_tables(smoke):
    """The committed result files, rebuilt from the rows (the committed text of every row)."""
    R = core.collect(STUDY, "qwtrend", smoke)
    trend, cv = [], []
    for r in R.drop_duplicates("record_id").itertuples():
        e = w04._extra(r)
        if "row" in e and "name" in e["row"]:
            trend.append(e["row"])
        elif "row" in e:
            cv.append(e["row"])
        elif "rows" in e:
            cv += e["rows"]
    cols_t = list(_committed("qwtrend_trend_rows.csv").columns)
    cols_c = list(_committed("qwtrend_cv_summary.csv").columns)
    T = pd.DataFrame(trend, columns=cols_t).sort_values("name")
    C = pd.DataFrame(cv, columns=cols_c)
    C = C.sort_values(["tid", "scheme"], kind="stable")
    return T, C


def report(smoke=False):
    out = core.tree(smoke) / "compare" / STUDY
    out.mkdir(parents=True, exist_ok=True)
    work = core.work_dir(STUDY, "compare", smoke)
    comp = work / "competitors"
    comp.mkdir()
    T, C = _rebuilt_tables(smoke)
    print(f"QWTREND rows collected: {len(T)} arena A/B datasets, {C.tid.nunique()} arena D templates")
    if not len(T):
        print("nothing to score yet")
        return
    T.to_csv(comp / "qwtrend_trend_rows.csv", index=False)
    C.to_csv(comp / "qwtrend_cv_summary.csv", index=False)
    for name in ("qwtrend_trend_rows.csv", "qwtrend_cv_summary.csv"):
        h = hashlib.sha256((comp / name).read_bytes()).hexdigest()
        print(f"{name} rebuilt from the rows: sha256 {'identical to' if h == COMMITTED[name] else 'differs from'} "
              f"the committed file" + (" (expected in a smoke test: a subset)" if smoke and h != COMMITTED[name]
                                        else ""))
        shutil.copy(comp / name, out / name)
    for name in ("qwtrend_inputs_fingerprint.csv", "qwtrend_runner_fingerprint.csv"):
        shutil.copy(COMP / name, comp / name)
    shutil.copy(COMP / "qwtrend_score.py", comp / "qwtrend_score.py")

    # this runtime's inputs against the runner's (the link between the notebooks' data and the committed results)
    fp = core.read_input(STUDY, "q_fingerprint", smoke, dtype=str)
    bad, n, _ = _sig9_differences(fp, COMP / "qwtrend_runner_fingerprint.csv")
    other = [f for f in bad if not _t020a(f)]
    print(f"input files rebuilt here against the Windows runner's: {n} compared; differ at 9 significant digits "
          f"outside T020 arena A: {len(other)}" + (f" ({' '.join(other[:20])})" if other else ""))

    # W04's WRTDS and fgta_wq results on the reduced datasets that QWTREND has
    W, have = w04.ab_workdir(smoke, name="compare_for_C03")
    D = pd.read_csv(W / "datasets.csv", dtype={"tid": str})
    D = D[D.name.isin(have["wrtds_bootstrap_test"] & have["fgta_wq_site_report"])]
    print(f"reduced datasets with QWTREND, W04 WRTDS and W04 fgta_wq results: {int(D.name.isin(T.name).sum())} "
          f"of {len(T)}")
    if not D.name.isin(T.name).any():
        print("nothing to score yet (W04's WRTDS and fgta_wq results are needed)")
        return
    D.to_csv(W / "datasets.csv", index=False)
    WD = work / "WD"
    core.unpack_files(_need("W04", "d_folds", smoke), WD)
    fg = w04.prediction_files("W04", "fgta_wq_prediction", smoke)
    for t, files in fg.items():
        (WD / t / "fgta_cv.csv").write_text(files["fgta_cv.csv"])
    for sd in [p for p in WD.iterdir() if p.is_dir() and p.name not in set(C.tid)]:
        shutil.rmtree(sd)                    # templates QWTREND has not been collected for (smoke)
    print(f"arena D: fgta_wq predictions (W04) for {len(fg)} templates")

    def score():
        argv = sys.argv
        sys.argv = [str(comp / "qwtrend_score.py"), str(W), str(WD)]
        try:
            runpy.run_path(str(comp / "qwtrend_score.py"), run_name="__main__")
        except SystemExit as e:
            if e.code not in (None, 0):
                print(f"\nSCORING STOPPED: {e.code}")
        finally:
            sys.argv = argv
    w04._score(score, (), work / "no_rows_file", COMP / "qwtrend_scores.txt", out, "qwtrend_scores.txt")
    print("\nNotes: W04's bootstrap p-values can differ slightly between software environments (PROTOCOL.md, "
          "'Expected differences'), which can move a rejection rate or detection rate by a dataset. QWTREND's own "
          "values are the committed ones and cannot differ.")
    if smoke and not (C.sha256 == "missing").any():
        # qwtrend_score.score_d stops when no template failed (pandas reads the empty error column as numbers),
        # which happens only in a subset; score the arena D part directly so the smoke test exercises it
        import antecedent as ant
        print("\nSMOKE TEST: arena D scored directly with antecedent.score_cv_summary (no QWTREND template failed "
              "in the subset, which stops qwtrend_score.score_d):")
        with tempfile.TemporaryDirectory() as d:
            C.drop(columns="error").to_csv(Path(d) / "qwt.csv", index=False)
            ant.score_cv_summary(WD, Path(d), kinds=("qwt",))
    if smoke:
        print("SMOKE TEST: a few templates only; G5 records use the rotation of the smoke templates, so their inputs "
              "differ from the runner's and the scores are not the study's.")
