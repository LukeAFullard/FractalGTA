"""Where each notebook runs, and in which order (RUN_PLAN.csv, written by `python -m vnb.runplan`).

  colab     the Colab queue (00_queue/run_queue.ipynb) runs it, one notebook after another. Every notebook resumes
            where it stopped (finished chunks, finished script commands and finished CARFIMA series are kept), so
            one that is longer than a runtime finishes over several runtimes: open the queue again and Run all.
  actions   GitHub Actions (.github/workflows/validation-long.yml). The data notebooks of W04, W04C and C02 run
            there once (the "inputs" run), and the queue imports their inputs. The long method notebooks (more
            than 30 CPU-hours, and not needing the LAWA data, which only the shared folder holds) use those
            inputs, are split into `nshard` jobs of about 3 hours on 4 CPUs (the limit is 6), and give one archive
            of the merged rows, which the Colab queue checks and merges into the shared folder
            (vnb/runqueue.py, merge_incoming).

Estimates are CPU-hours, from the documented runs or from smoke timings (basis column). Notebooks without one are
documented as taking minutes to a few hours on 4 cores; the queue records every notebook's measured run time in
queue/log.csv, which replaces these estimates.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PLAN = HERE / "RUN_PLAN.csv"
SHARD_HOURS = 3          # target wall-clock hours per Actions job, half the 6-hour limit
RUNNER_CPUS = 4

# The inputs of W04, W04C and C02 are built once, on Actions (the workflow's "inputs" run), and every machine uses
# those same files: the Colab queue imports them, and every Actions run of a long notebook downloads them. Two
# clean builds on different machines agree to about 15 significant digits but not bit for bit (floating-point
# library builds differ), and the merge rule asks for identical inputs.
INPUTS_RUN = ["01_data/W04_head_to_head_records.ipynb", "01_data/W04C_sensor_records.ipynb",
              "01_data/C02_antecedent_flow.ipynb"]
INPUTS_STUDIES = ["W04", "W04C", "C02"]
NEEDS = {"C01": ["W04", "W04C"], "C02": ["W04", "W04C"], "C03": ["W04"], "C04": ["W04"]}   # besides their own


def data_needs(study):
    """The studies whose data notebooks must have run before a notebook of `study` (its own included)."""
    return [study] + NEEDS.get(study, [])


# notebook -> (where, CPU-hours, basis, data notebooks that must run first on the runner)
W04D = INPUTS_RUN[:1]
C02D = INPUTS_RUN
LONG = {
    **{p: ("actions", "", "built once by the inputs run of the Actions workflow; the queue imports them", [])
       for p in INPUTS_RUN},
    "30_usgs/W04_wrtds_bootstrap_test.ipynb": ("actions", 295, "documented: w_seconds in wrtds/head_to_head_rows.csv",
                                               W04D),
    "30_usgs/C02_wrtdsplus_ltfa_test.ipynb": ("actions", 1218, "documented: c_seconds in "
                                              "competitors/study2_trend_rows.csv", C02D),
    "30_usgs/C02_wrtdsplus_ltfa_prediction.ipynb": ("actions", 300, "documented: study 2 took about 2,100 CPU-hours; "
                                                    "arena D cross-validation is most of the rest, three methods",
                                                    C02D),
    "30_usgs/C02_wrtdsplus_mtfa_prediction.ipynb": ("actions", 300, "as above", C02D),
    "30_usgs/C02_zhang_ball_adf_prediction.ipynb": ("actions", 300, "as above", C02D),
    "40_regression/S05_carx.ipynb": ("actions", 105, "smoke: median 157 s per record x 2,400 records", []),
    "60_beta/C01_pioran.ipynb": ("actions", 30, "smoke: median 57 s per series x 2,160 series, plus Julia "
                                 "compilation", W04D),
    "20_mann_kendall/N08_carx.ipynb": ("colab", 44, "smoke: 84 s per test x 1,892 tests; needs the LAWA data; "
                                       "about 22 hours on 2 CPUs, so several runtimes", []),
    "60_beta/C01_beta_estimators.ipynb": ("colab", 65, "documented: E3 CARFIMA 63 CPU-hours (study1_s2_e3.csv, "
                                          "study1_real_e3.csv) plus E1-E5; several runtimes", []),
}


def nshard(path):
    where, est, _, _ = LONG[path]
    if path in INPUTS_RUN:
        return 0
    return max(1, math.ceil(est / (SHARD_HOURS * RUNNER_CPUS)))


DATA_ORDER = ["S02", "R01", "R14", "W04", "W04C", "N01", "N04", "C02", "C03"]   # C02 and C03 read W04's inputs


def study_kind(path):
    nb = json.loads(Path(HERE / path).read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    m = re.search(r'STUDY, KIND = "([^"]+)", "([^"]+)"', src)
    return m.groups() if m else (None, None)


def build():
    rows = []
    for f in sorted(HERE.glob("[0-9][0-9]_*/*.ipynb")):
        path = str(f.relative_to(HERE))
        if path.startswith("00_queue/"):
            continue
        study, kind = study_kind(path)
        folder = path.split("/")[0]
        if folder == "01_data":
            group = 0
            sub = DATA_ORDER.index(study) if study in DATA_ORDER else len(DATA_ORDER)
        elif folder == "90_compare":
            group, sub = 3, 0
        else:
            group = 1 if "GATES" in path else 2
            sub = 0
        where, est, basis, _ = LONG.get(path, ("colab", "", "", []))
        rows.append(dict(path=path, study=study, kind=kind, group=group, sub=sub, where=where, cpu_hours=est,
                         basis=basis))
    rows.sort(key=lambda r: (r["group"], r["sub"], r["path"]))
    for i, r in enumerate(rows):
        r["order"] = i + 1
        r["nshard"] = (nshard(r["path"]) or "") if r["where"] == "actions" else ""
    cols = ["order", "path", "study", "kind", "where", "cpu_hours", "nshard", "basis"]
    with open(PLAN, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    missing = set(LONG) - {r["path"] for r in rows}
    if missing:
        raise SystemExit(f"LONG names notebooks that do not exist: {sorted(missing)}")
    return rows


def plan(where=None):
    with open(PLAN) as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if where is None or r["where"] == where]


def actions_matrix(path, smoke=False):
    """The Actions workflow's plan for one notebook: its data notebooks and shard list (JSON on stdout). A smoke
    test runs in two shards."""
    if path == "inputs":
        return dict(notebook="inputs", study="inputs", kind="inputs", data=INPUTS_RUN, nshard=0, shards=[])
    if path not in LONG or LONG[path][0] != "actions" or path in INPUTS_RUN:
        raise SystemExit(f"{path} is not an Actions notebook in vnb/runplan.py")
    n = min(2, nshard(path)) if smoke else nshard(path)
    study = study_kind(path)
    return dict(notebook=path, study=study[0], kind=study[1], data=LONG[path][3], nshard=n, shards=list(range(n)))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "matrix":
        print(json.dumps(actions_matrix(sys.argv[2], "--smoke" in sys.argv)))
        raise SystemExit
    rows = build()
    from collections import Counter
    print(f"{PLAN}: {len(rows)} notebooks;", dict(Counter(r["where"] for r in rows)))
