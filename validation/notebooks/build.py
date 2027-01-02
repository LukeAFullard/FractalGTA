"""Write every validation notebook from one template (validation/notebooks/PROTOCOL.md).

    python validation/notebooks/build.py

The notebooks are generated, not edited by hand, so that they all install the same code (REF), use the same
shared folder and record each run the same way. Change this file and rebuild.
"""
import hashlib
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
REF = "claude/brave-fermat-62wj32"     # stage 0 (pilot); set to a tag before stage 2 (protocol rule 1)
GITHUB = "https://github.com/LukeAFullard/FractalGTA"

PARAMS = f'''# Parameters
REF = "{REF}"          # the git reference of the code under test (protocol rule 1)
SMOKE = False          # True: a few records per scenario, written under smoke/ and never reported
WORKERS = None         # processes; None uses every CPU of the runtime
SHARD, NSHARD = 0, 1   # long runs: open the notebook in NSHARD runtimes at once, each with its own SHARD (0, 1, ...)'''

SETUP = f'''# Setup: the code at REF, the shared folder, one thread per process
import os, subprocess, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
IN_COLAB = "google.colab" in sys.modules and not os.environ.get("VNB_QUEUE")   # the queue has set up already
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    REPO = "/content/FractalGTA"
    if not os.path.isdir(REPO):
        subprocess.run(["git", "clone", "-q", "{GITHUB}.git", REPO], check=True)
    subprocess.run(["git", "-C", REPO, "fetch", "-q", "origin", REF], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", REPO + "[validation]"], check=True)
else:
    REPO = os.environ.get("VNB_REPO") or os.path.abspath("../../..")
paths = [REPO + "/src", REPO + "/validation", REPO + "/validation/simulation", REPO + "/validation/notebooks"]
for p in reversed(paths):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["PYTHONPATH"] = os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")])   # for worker processes
import vnb
SMOKE = SMOKE or os.environ.get("VNB_SMOKE") == "1"
env = vnb.core.environment()
print("code:", env["git_commit"], "| clean checkout:", env["git_clean"], "| CPUs:", env["cpu_count"])
print("shared folder:", vnb.core.tree(SMOKE))'''

SAVE = '''# Keep a copy of this executed notebook, with its outputs, next to the results (Colab only)
vnb.save_executed_notebook(STUDY, KIND, smoke=SMOKE)'''

HOW = f'''**How to run.** Open in Colab (File > Open notebook > GitHub, or the link below), choose a CPU runtime,
then Runtime > Run all. Results go to `MyDrive/FractalGTA_validation/`. If the runtime disconnects, run all
again: finished chunks are kept and skipped.

Protocol: [validation/notebooks/PROTOCOL.md]({GITHUB}/blob/main/validation/notebooks/PROTOCOL.md).'''


def colab_link(path):
    return f"https://colab.research.google.com/github/LukeAFullard/FractalGTA/blob/{REF}/validation/notebooks/{path}"


def notebook(path, title, about, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    head = f"# {title}\n\n{about}\n\n{HOW}\n\n[Open in Colab]({colab_link(path)})"
    nb.cells = [nbf.v4.new_markdown_cell(head), nbf.v4.new_code_cell(PARAMS), nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    for i, c in enumerate(nb.cells):      # ids from the content, so a rebuild changes only what changed
        c["id"] = hashlib.sha1(f"{path}|{i}|{c.source}".encode()).hexdigest()[:8]
    out = HERE / path
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    return out


QUEUE_PARAMS = f'''# Parameters
REF = "{REF}"          # the git reference of the code under test; every notebook in the queue runs this code
SMOKE = False          # True: a few records per scenario (a cheap rehearsal of the whole queue), under smoke/
WORKERS = None         # processes per notebook; None uses every CPU of the runtime
ONLY = None            # e.g. ["01_data/", "20_mann_kendall/S19"]: only notebooks whose path starts with one of these
STOP_AFTER_HOURS = None   # start no new notebook after this many hours (set it a little below your runtime's limit)
ALSO_LONG = False      # True: also run here the notebooks the plan gives to GitHub Actions (days of compute)'''

QUEUE_SETUP = f'''# Setup, once for the whole queue: the code at REF, the shared folder, and the settings the notebooks inherit
import os, subprocess, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    REPO = "/content/FractalGTA"
    if not os.path.isdir(REPO):
        subprocess.run(["git", "clone", "-q", "{GITHUB}.git", REPO], check=True)
    subprocess.run(["git", "-C", REPO, "fetch", "-q", "origin", REF], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", REPO + "[validation]", "nbclient"], check=True)
    # a plain IPython kernel for the notebooks (Colab's own kernel expects a browser on the other end)
    subprocess.run([sys.executable, "-m", "ipykernel", "install", "--user", "--name", "vnb-python3"], check=True,
                   capture_output=True)
    os.environ.update(VNB_QUEUE="colab", VNB_ROOT="/content/drive/MyDrive/FractalGTA_validation",
                      VNB_WORK="/content/vnb_work", VNB_KERNEL="vnb-python3")
else:
    REPO = os.environ.get("VNB_REPO") or os.path.abspath("../../..")
    os.environ.setdefault("VNB_QUEUE", "local")
os.environ["VNB_REPO"] = REPO
paths = [REPO + "/src", REPO + "/validation", REPO + "/validation/simulation", REPO + "/validation/notebooks"]
for p in reversed(paths):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["PYTHONPATH"] = os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")])
import vnb
SMOKE = SMOKE or os.environ.get("VNB_SMOKE") == "1"
env = vnb.core.environment()
print("code:", env["git_commit"], "| clean checkout:", env["git_clean"], "| CPUs:", env["cpu_count"])
print("shared folder:", vnb.core.tree(SMOKE))'''


def queue_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    path = "00_queue/run_queue.ipynb"
    head = ("# The Colab queue: every notebook of the plan, one after another\n\n"
            "This notebook runs, in order, every notebook that `RUN_PLAN.csv` assigns to Colab (`where = colab`): "
            "the data notebooks first, then the method notebooks, then the comparisons. Each runs unchanged in its "
            "own kernel, with this notebook's `REF`, `SMOKE` and `WORKERS`; its executed copy, with every output, is "
            "saved next to its results in `MyDrive/FractalGTA_validation/`, exactly as when it is run by hand.\n\n"
            "**How to run.** Open in Colab, choose a CPU runtime, then Runtime > Run all. If the runtime stops "
            "(time limit, disconnect), open it again and Run all: finished notebooks are skipped "
            "(`queue/done/`), and a notebook that was interrupted resumes from its finished chunks. Keep the "
            "browser tab open unless your Colab plan runs notebooks in the background. A comparison "
            "notebook runs only when every method notebook of its study is done, wherever it ran (the long runs "
            "on GitHub Actions write their done markers when their results are merged). `queue/log.csv` records "
            "each notebook's run time, status and code commit.\n\n"
            "**First time:** run once with `SMOKE = True`, a cheap rehearsal of the whole queue that writes only "
            "under `smoke/`.\n\n"
            "**Cost.** The queue adds nothing to what the notebooks cost when run one by one: it uses the runtime's "
            "compute units while it runs.\n\n"
            f"Plan and protocol: [RUN_PLAN.csv]({GITHUB}/blob/main/validation/notebooks/RUN_PLAN.csv), "
            f"[PROTOCOL.md]({GITHUB}/blob/main/validation/notebooks/PROTOCOL.md).\n\n"
            f"[Open in Colab]({colab_link(path)})")
    nb.cells = [nbf.v4.new_markdown_cell(head), nbf.v4.new_code_cell(QUEUE_PARAMS), nbf.v4.new_code_cell(QUEUE_SETUP),
                nbf.v4.new_markdown_cell("## The plan"),
                nbf.v4.new_code_cell('from collections import Counter\nplan = vnb.runplan.plan()\n'
                                     'print(Counter(r["where"] for r in plan))\n'
                                     'mine = [r for r in plan if r["where"] == "colab"]\n'
                                     'print(len(mine), "notebooks in this queue")\n'
                                     'print("waiting in incoming/:", sorted(p.name for p in (vnb.core.tree(SMOKE) / "incoming").glob("*")'
                                     ' if p.name != "merged") if (vnb.core.tree(SMOKE) / "incoming").exists() else "none")'),
                nbf.v4.new_markdown_cell("## Run"),
                nbf.v4.new_code_cell('summary = vnb.runqueue.run(REF, where=("colab", "actions") if ALSO_LONG else "colab", smoke=SMOKE, workers=WORKERS, only=ONLY,\n'
                                     '                         stop_after_hours=STOP_AFTER_HOURS)'),
                nbf.v4.new_markdown_cell("## The log"),
                nbf.v4.new_code_cell('import pandas as pd\nlog = vnb.runqueue.qdir(SMOKE) / "log.csv"\n'
                                     'if log.exists():\n'
                                     '    print(pd.read_csv(log).tail(40)[["path", "status", "hours", "error"]]'
                                     '.to_string(index=False))')]
    for i, c in enumerate(nb.cells):
        c["id"] = hashlib.sha1(f"{path}|{i}|{c.source}".encode()).hexdigest()[:8]
    out = HERE / path
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    return out


def data_notebook(path, study, title, about):
    return notebook(path, title, about, [
        ("md", "## Build and freeze the inputs\n\nInputs are written once. If they exist already, they are checked, "
               "not replaced."),
        ("code", f'STUDY, KIND = "{study}", "data"\n'
                 'S = vnb.study(STUDY)\n'
                 'frames = S.build_inputs(smoke=SMOKE)\n'
                 'sums = vnb.write_inputs(STUDY, frames, smoke=SMOKE)\n'
                 'for name, df in frames.items():\n'
                 '    print(f"{name:32s} {len(df):8d} rows  {sums[name + \'.csv.gz\']}")'),
        ("md", f"## Checksums to commit\n\nAfter the full (non-smoke) run, copy this into "
               f"`validation/notebooks/checksums/{study}.json`. Method notebooks then check their inputs "
               "against it."),
        ("code", 'import json\nprint(json.dumps(sums, indent=1, sort_keys=True))'),
        ("code", SAVE),
    ])


def method_notebook(path, study, method, title, about):
    return notebook(path, title, about, [
        ("md", "## Run"),
        ("code", f'STUDY, KIND = "{study}", "{method}"\n'
                 'S = vnb.study(STUDY)\n'
                 'shards = dict(shard=SHARD, nshard=NSHARD) if NSHARD > 1 else {}\n'
                 'rows = S.run(KIND, smoke=SMOKE, workers=WORKERS, **shards)\n'
                 'print(len(rows), "rows;", int((rows.error.fillna("") != "").sum()), "failed")'),
        ("md", "## A first look\n\nBy scenario: the share of records with p ≤ 0.05, or the method's error. The "
               "comparison notebook gives the scored results; this is only a check that the run looks sane."),
        ("code", 'if hasattr(S, "first_look"):\n'
                 '    print(S.first_look(rows).round(3).to_string())\n'
                 'else:\n'
                 '    ok = rows[rows.error.fillna("") == ""]\n'
                 '    print(ok.assign(reject=ok.p <= 0.05).groupby("scenario", sort=False)'
                 '.agg(records=("p", "size"), reject_at_5pct=("reject", "mean"), '
                 'median_seconds=("seconds", "median")).round(3).to_string())\n'
                 'errors = rows[rows.error.fillna("") != ""]\n'
                 'if len(errors):\n'
                 '    print("\\nfailed records (kept, with their error):")\n'
                 '    print(errors[["record_id", "error"]].head(20).to_string(index=False))'),
        ("code", SAVE),
    ])


def compare_notebook(path, study, title, about):
    return notebook(path, title, about, [
        ("md", "## Every method's results, scored"),
        ("code", f'STUDY, KIND = "{study}", "compare"\n'
                 'import pandas as pd\n'
                 'pd.set_option("display.width", 200)\n'
                 'S = vnb.study(STUDY)\n'
                 'print("methods with results:", vnb.core.methods_with_results(STUDY, SMOKE))\n'
                 'tab = S.compare(smoke=SMOKE)\n'
                 'j = S.compare_with_documented(tab)\n'
                 'out = vnb.core.tree(SMOKE) / "compare" / STUDY\n'
                 'out.mkdir(parents=True, exist_ok=True)\n'
                 'j.to_csv(out / "scores.csv", index=False)\n'
                 'print(j.round(3).to_string())'),
        ("md", "## Rejection rate at 5%: rerun against the documented number\n\nTrend-free scenarios give the "
               "false-positive rate (target 5%); scenarios with a trend give the power."),
        ("code", 'w = j.pivot_table(index=["scenario", "trend_sd", "subset"], columns="method", values="reject", '
                 'sort=False)\n'
                 'print(w.round(3).to_string())\n'
                 'print()\n'
                 'print("largest |rerun - documented|:", j.reject_minus_doc.abs().max().round(3))'),
        ("md", "## Verdicts of NEW_METHODS_PROTOCOL.md\n\nFixed before any new method ran, and applied to every "
               "method, `fgta_wq` included. **Calibrated** in a scenario: a trend-free rejection rate between "
               "2.5% and 7.5%. **Size-adjusted power**: power at the method's own empirical 5% critical value "
               "from the same noise's trend-free records (a test that over-rejects no longer looks powerful). "
               "**Against fgta_wq**: McNemar's test on the paired records. A new method counts against `fgta_wq` "
               "only if it is calibrated wherever `fgta_wq` is and significantly more powerful (size-adjusted) in "
               "one power scenario without being significantly less powerful in the other."),
        ("code", 'if hasattr(S, "verdicts"):\n'
                 '    cal, pw = S.verdicts(smoke=SMOKE)\n'
                 '    print(cal.pivot_table(index="scenario", columns="method", values="reject", sort=False)'
                 '.round(3).to_string())\n'
                 '    print("\\ncalibrated (2.5-7.5%):")\n'
                 '    print(cal.pivot_table(index="scenario", columns="method", values="calibrated", sort=False)'
                 '.to_string())\n'
                 '    print("\\npower and size-adjusted power:")\n'
                 '    print(pw.round(3).to_string(index=False))\n'
                 '    v = S.counts_against_fgta(cal, pw)\n'
                 '    print("\\nthe protocol rule:")\n'
                 '    print(v.to_string(index=False))\n'
                 '    cal.to_csv(out / "calibration.csv", index=False)\n'
                 '    pw.to_csv(out / "power.csv", index=False)\n'
                 '    v.to_csv(out / "verdicts.csv", index=False)'),
        ("code", SAVE),
    ])


def new_study_notebooks(study, about, methods, compare_title, compare_about, compare_md):
    """A study's new-method notebooks (NEW_METHODS_PROTOCOL.md): one per method, and one comparison notebook that
    prints the study module's compare()."""
    out = []
    for method, (folder, title, how) in methods.items():
        out.append(method_notebook(f"{folder}/{study}_{method}.ipynb", study, method, f"{study} · {title}",
                                   f"{about}\n\n{NEW_NOTE}\n\n**Method.** {how}"))
    out.append(notebook(f"90_compare/{study}_new_methods_compare.ipynb", f"{study} · {compare_title}", compare_about, [
        ("md", compare_md),
        ("code", f'import pandas as pd\npd.set_option("display.width", 200)\nSTUDY, KIND = "{study}_new_methods", "compare"\nS = vnb.study("{study}")\n'
                 'tab = S.compare(smoke=SMOKE)\n'
                 f'out = vnb.core.tree(SMOKE) / "compare" / "{study}_new_methods"\n'
                 'out.mkdir(parents=True, exist_ok=True)\n'
                 'tab.to_csv(out / "rates.csv", index=False)\n'
                 'print(tab.round(3).to_string(index=False))'),
        ("code", SAVE)]))
    return out


def report_notebook(path, study, title, about, sections):
    """A comparison notebook that rebuilds the original scripts' result files from every method's rows and scores
    them with the original scoring code (study module's report)."""
    cells = [("md", "## Every method's results, scored with the original scoring code\n\n" + sections),
             ("code", f'STUDY, KIND = "{study}", "compare"\n'
                      'S = vnb.study(STUDY)\n'
                      'S.report(smoke=SMOKE)'),
             ("code", SAVE)]
    return notebook(path, title, about, cells)


R_NOTE = ("**R.** This notebook installs R packages from the Posit Package Manager CRAN snapshot of 20 December "
          "2026 (EGRET 3.0.12 and EGRETci 2.0.5, the versions of the first run, with every dependency as of that "
          "day). The versions are printed and recorded in the manifest.")

W04_ABOUT = ("Study W04 (docs/validation.md §15; protocol `validation/wrtds/HEAD_TO_HEAD_PROTOCOL.md`): `fgta_wq` "
             "against WRTDS, the WRTDS bootstrap test and WRTDS-K on 120 fresh USGS records chosen by the USGS for "
             "WRTDS (De Cicco et al. 2017 release). Arena A: 1,800 records with no trend (5 noise generators x 3 "
             "draws; the truth is each record's own WRTDS surface). Arena B: the 120 real records with known "
             "changes added (linear, step, late ramp; both signs). Arena D: held-out prediction (5 random folds, "
             "5 folds of whole years). Arena C, annual loads, is study W04C.")

W04C_ABOUT = ("Study W04C, arena C of the WRTDS head-to-head (docs/validation.md §15; protocol "
              "`validation/wrtds/HEAD_TO_HEAD_PROTOCOL.md`): annual nitrate loads at 32 USGS sensor sites. Grab "
              "samples are taken from the sensor record (weekly, 2 replicates; monthly, 4 replicates) and each "
              "method's water-year loads are scored against the sensor's measured load.")

W04_DATA = ("**What this notebook does.** Downloads the release's sample files and NWIS daily discharge for the 120 "
            "templates, fits WRTDS to each real record (the arena A truth), writes the arena A and B datasets and "
            "the arena D folds with the original functions (`head_to_head.py fetch`, `rebuild`, `truth`, `make`; "
            "`prediction_fresh.py prep`), and checks them against the original machine's files "
            "(`validation/competitors/qwtrend_inputs_manifest.csv`, `qwtrend_inputs_fingerprint.csv`). About "
            "20 minutes on 4 CPUs.\n\n" + "R_NOTE")

W04_METHODS = [
    ("30_usgs/W04_wrtds_bootstrap_test.ipynb", "wrtds_bootstrap_test", "WRTDS with the WRTDS bootstrap test (arenas A, B)",
     "EGRET `runPairs` (flow-normalised concentration, water years 1993 to 2012, stationary flow normalisation) and "
     "EGRETci `runPairsBoot` (100 replicates, 200-day blocks), with the USGS national settings (windowY 7, "
     "windowQ from the release, windowS 0.5): `head_to_head.R test`. 2,640 records; about 8 minutes each on one "
     "CPU, so about 350 CPU-hours. Use several runtimes at once (`SHARD`, `NSHARD`).", True),
    ("10_fgta_wq/W04_fgta_wq_site_report.ipynb", "fgta_wq_site_report", "fgta_wq site_report (arenas A, B)",
     "`fgta_wq.site_report` (B = 499) on each record with its daily discharge: the flow-adjusted and the "
     "flow-and-storage trend tests (`head_to_head.py fgta_one`). Two rows per record, one per test.", False),
    ("30_usgs/W04_wrtds_prediction.ipynb", "wrtds_prediction", "WRTDS predictions of held-out samples (arena D)",
     "EGRET `modelEstimation` (default windows) fitted on each training set; the surface estimate `yHat` and its "
     "`SE` at the held-out samples (`wrtds.R`, as called by `prediction_fresh.py`). wrtds.R also runs WRTDS-K; "
     "only the WRTDS columns are this method's.", True),
    ("30_usgs/W04_wrtds_k_prediction.ipynb", "wrtds_k_prediction", "WRTDS-K predictions of held-out samples (arena D)",
     "EGRET `WRTDSKalman` (rho 0.9, 100 iterations), in a copy that also keeps the mean log concentration, on the "
     "WRTDS fit of each training set (`wrtds.R`). The same call as the WRTDS notebook; the comparison notebook "
     "checks that the two runs' WRTDS columns are identical.", True),
    ("10_fgta_wq/W04_fgta_wq_prediction.ipynb", "fgta_wq_prediction", "fgta_wq predictions of held-out samples (arena D)",
     "`fgta_wq.predict`: the mean model (flow terms, trend), with the kriged 1/f residual, and with storage terms "
     "(`prediction_fresh.py fgta_one`). One row per variant and fold scheme.", False),
]

W04C_DATA = ("**What this notebook does.** Downloads approved daily nitrate and discharge (NWIS, to 30 September "
             "2025) for the 32 sites of the documented run with the original query (`sensor_loads.download`), finds "
             "each site's scored water years with the original rule (`span`), and reports any site whose scored "
             "years differ from the documented run. A few minutes.")

W04C_METHODS = [
    ("30_usgs/W04C_wrtds_loads.ipynb", "wrtds_loads", "WRTDS annual loads (arena C)",
     "EGRET `modelEstimation` (windowY 7, windowQ 2, windowS 0.5) on the grab samples; daily flux from the "
     "surfaces, summed by water year over the days with measured load (`head_to_head.R loads`).", True),
    ("30_usgs/W04C_wrtds_k_loads.ipynb", "wrtds_k_loads", "WRTDS-K annual loads (arena C)",
     "EGRET `WRTDSKalman` (defaults) on the same WRTDS fit (`head_to_head.R loads`); daily flux summed by water "
     "year. EGRET gives no interval for a year's load.", True),
    ("10_fgta_wq/W04C_fgta_wq_loads.ipynb", "fgta_wq_loads", "fgta_wq annual loads (arena C)",
     "`fgta_wq.decompose_bands` (B = 200, flow and storage terms, log10 concentration); the median of the "
     "water-year load draws and their 90% band (`sensor_loads.fgta_part`).", False),
]


C02_ABOUT = ("Study C02 (docs/validation.md §15; protocol `validation/competitors/COMPETITORS_PROTOCOL.md`, study "
             "2): `fgta_wq` against WRTDS with antecedent flow, with the USGS's own code, WRTDSplus 1.0.0 "
             "(four-dimensional WRTDS with a fourth variable Z) on EGRET. C1: Z = long-term flow anomaly (LTFA), "
             "with WRTDSplus's trend test `runPairsBoot4D`; C1b: Z = mid-term flow anomaly (MTFA); C2: Zhang and "
             "Ball (2017) average discounted flow (definition from the R package `adc`). Arenas A, B and D use the "
             "datasets of study W04 and arena C the sensor downloads of study W04C, so run those data notebooks "
             "first; the comparison uses W04's and W04C's `fgta_wq`, WRTDS and WRTDS-K results on the same data. "
             "Arenas A and B use the protocol's reduced set (960 datasets: arena A, draw 0; arena B, linear "
             "changes and the unchanged records), because the four-dimensional bootstrap costs about 10 times "
             "WRTDS's.")

C02_R_NOTE = (R_NOTE + " WRTDSplus is not on CRAN: it is cloned from the USGS GitLab at tag 1.0.0 and installed "
              "only if the tag is the commit of the documented runs. `waterData` was archived by CRAN: version 1.0, "
              "the one the documented runs used, is installed from the CRAN archive only if its sha256 matches. "
              "Its `compAnom(which = 1)` computes the same anomalies as the last archived version, 1.0.8.")

C02_DATA = ("**What this notebook does.** Computes, for each of W04's templates, the long-, mid- and short-term "
            "flow anomalies (`waterData::compAnom`) and ln ADF (`adc::sdf`, delta 0.95) over the gap-free run of "
            "daily flow that ends on 30 September 2012 (`antecedent.py zprep`). For arena C it takes the committed "
            "site and run lists (`arena_c_sites.csv`, `arena_c_runs.csv`) and checks each run's grab samples "
            "against their committed count and sum in W04C's download. A few minutes.\n\n" + "C02_R_NOTE")

C02_METHODS = [
    ("30_usgs/C02_wrtdsplus_ltfa_test.ipynb", "wrtdsplus_ltfa_test",
     "WRTDSplus with LTFA and its trend test (C1; arenas A, B)",
     "WRTDSplus `runPairsPlus` (four-dimensional, Z = LTFA, `windowZ` = 3 SD of Z, `nVectorZ` = 15, the "
     "settings of the package's flow-anomaly vignette; national windows otherwise) and `runPairsBoot4D` (100 "
     "replicates, 200-day blocks), water years 1993 to 2012 (`antecedent.R test`). 960 datasets, about 75 "
     "minutes each on one CPU: about 1,200 CPU-hours. Use several runtimes at once (`SHARD`, `NSHARD`).", True),
    ("10_fgta_wq/C02_fgta_wq_ltfa_test.ipynb", "fgta_wq_ltfa_test",
     "fgta_wq with LTFA in place of its storage terms (secondary; arenas A, B)",
     "`site_report`'s flow- and storage-adjusted test with its two storage columns replaced by the long-term flow "
     "anomaly; the same data, limits, B = 499 and seed (`antecedent.py fgta_ltfa_one`). It shows whether the two "
     "kinds of antecedent-flow variable differ.", False),
    ("30_usgs/C02_wrtdsplus_ltfa_prediction.ipynb", "wrtdsplus_ltfa_prediction",
     "WRTDSplus with LTFA: held-out prediction (C1; arena D)",
     "WRTDSplus `modelEstimationPlus` (four-dimensional, Z = LTFA) fitted on each training set; `yHat` at the "
     "held-out samples (`antecedent.R cv`). Templates on which a fold leaves at most 100 training samples or at "
     "most 50 uncensored ones are not run, because WRTDSplus stops there (the script's rule).", True),
    ("30_usgs/C02_wrtdsplus_mtfa_prediction.ipynb", "wrtdsplus_mtfa_prediction",
     "WRTDSplus with MTFA: held-out prediction (C1b; arena D)",
     "As C1 with Z = the mid-term flow anomaly (`antecedent.R cv`).", True),
    ("30_usgs/C02_zhang_ball_adf_prediction.ipynb", "zhang_ball_adf_prediction",
     "Zhang–Ball average discounted flow: held-out prediction (C2; arena D)",
     "ln ADF as a sixth regression term with WRTDS's weights in time, flow and season only (WRTDSplus with "
     "`windowZ` = 10^6, so every weight in Z is 1; `antecedent.R cv`).", True),
    ("30_usgs/C02_wrtdsplus_ltfa_loads.ipynb", "wrtdsplus_ltfa_loads", "WRTDSplus with LTFA: annual loads (C1; arena C)",
     "WRTDSplus `modelEstimationPlus` (Z = LTFA, windowQ 2) on the grab samples; daily flux summed by water year "
     "over the days with measured load (`antecedent.py loads_one`).", True),
    ("30_usgs/C02_wrtdsplus_mtfa_loads.ipynb", "wrtdsplus_mtfa_loads", "WRTDSplus with MTFA: annual loads (C1b; arena C)",
     "As C1 with Z = the mid-term flow anomaly.", True),
    ("30_usgs/C02_zhang_ball_adf_loads.ipynb", "zhang_ball_adf_loads",
     "Zhang–Ball average discounted flow: annual loads (C2; arena C)",
     "ln ADF as a sixth regression term (WRTDSplus with `windowZ` = 10^6).", True),
]


C03_ABOUT = ("Study C03 (docs/validation.md §15; protocol `validation/competitors/COMPETITORS_PROTOCOL.md`, C3): "
             "`fgta_wq` against QWTREND (R-QWTREND 2018 V4, USGS OFR 2020-1014), the USGS's parametric "
             "trend model with flow anomalies and serially correlated (PARMA) errors. QWTREND fits its model with a "
             "32-bit Windows program, which does not run on Colab, so it ran on GitHub's Windows runners "
             "(`.github/workflows/qwtrend-arenas.yml`, [run 52195222663]"
             "(https://github.com/LukeAFullard/FractalGTA/actions/runs/52195222663)), which committed its results "
             "(`qwtrend_trend_rows.csv`, `qwtrend_cv_summary.csv`). These notebooks rebuild QWTREND's inputs from "
             "W04's frozen datasets and check them against the runner's, collect the committed results as rows, and "
             "score them with W04's WRTDS and `fgta_wq` results on the same data. Arenas A and B use the reduced "
             "set of study 2 (960 datasets); arena D all 120 templates. Run the W04 data notebook first.")

C03_DATA = ("**What this notebook does.** Writes QWTREND's input files (`qwtrend_inputs.py`, unchanged) from W04's "
            "frozen datasets, flow records and folds, and compares every file with the inputs the Windows runner "
            "used (`qwtrend_runner_fingerprint.csv`) and with those of the machine that made the datasets "
            "(`qwtrend_inputs_fingerprint.csv`). Files that agree to 9 significant digits count as identical (the "
            "transfer rule of the protocol's amendment of 28 December 2026); T020's arena A datasets are excluded "
            "for every method. A minute.")

C03_METHOD = ("Collects QWTREND's committed results: for each arena A/B dataset, the generalised likelihood ratio "
              "p-value and the trend coefficient CV(log) (two fits, no trend and one monotonic trend over water "
              "years 1993-2012; PARMA model 3, else 2, else 1); for each arena D template, the RMSE of the held-out "
              "uncensored samples per fold scheme (the fitted five-day mean, frv0 + seas + tnd). The committed "
              "files are checked against their sha256 first, and each row records whether its input files agree "
              "with the runner's. Nothing is fitted here: QWTREND's program is Windows-only. The workflow, as it "
              "ran, takes its inputs from the artifact of run 52173802081, which GitHub keeps until 3 January "
              "2027; a later rerun of QWTREND itself needs the workflow to take the inputs this study's data "
              "notebook writes instead. A minute.")


S02_ABOUT = ("Study S02 (docs/validation.md §2): the trend test on simulated records, 7 trend-free scenarios and "
             "2 with a trend, 300 records each, with the seeds of `validation/simulation/trend_calibration.py`.")

S02_METHODS = [
    ("10_fgta_wq/S02_fgta_wq_trend_test.ipynb", "fgta_wq", "fgta_wq: the calibrated trend test",
     "`fgta_wq.signal_test`, B = 199: GLS under 1/f^β noise plus a nugget, with a parametric bootstrap that "
     "re-estimates β, the nugget and the scale in every replicate."),
    ("40_regression/S02_ols_t_test.ipynb", "ols", "OLS t-test",
     "Ordinary least squares with the same mean model, serial correlation ignored (`baselines.ols_fit`)."),
    ("40_regression/S02_ols_block_bootstrap.ipynb", "ols_block_boot", "OLS with a moving-block bootstrap",
     "The OLS slope with a block-bootstrap standard error, blocks of about 200 days, as in the WRTDS bootstrap "
     "test of Hirsch, Archfield and De Cicco (2015) (`baselines.block_boot`)."),
    ("20_mann_kendall/S02_seasonal_kendall.ipynb", "seasonal_kendall", "Seasonal Kendall test",
     "Hirsch, Slack and Smith (1982), 12 monthly seasons, on the residuals of the mean model without the trend "
     "(`baselines.seasonal_kendall`). No correction for serial dependence."),
    ("20_mann_kendall/S02_hamed_rao.ipynb", "hamed_rao", "Hamed and Rao (1998) modified Mann–Kendall test",
     "Variance correction for short-range autocorrelation, on the same residuals treated as an evenly spaced "
     "series (`baselines.hamed_rao`)."),
    ("20_mann_kendall/S02_hamed_2008_ltp.ipynb", "hamed_2008", "Hamed (2008) Mann–Kendall test under long-term persistence",
     "Variance of S under fractional Gaussian noise with a maximum-likelihood Hurst exponent, following "
     "HKprocess::MannKendallLTP (`baselines.hamed_ltp`)."),
    ("40_regression/S02_gls_car1.ipynb", "gls_car1", "GLS with continuous-time AR(1) errors",
     "REML GLS with exponential (CAR(1)) correlation and a nugget, plug-in t-test: the error model of GAM-based "
     "trend tools (`baselines.car1`)."),
]

R01_ABOUT = ("Study R01 (docs/validation.md §13): the real-river placebo test. Each of the 77 real USGS records "
             "of the development set is tested against 12 synthetic 1/f^b placebo series (b = 0.5, 1, 1.5; 4 draws) "
             "sampled on its own dates: 924 pairs, rebuilt with `placebo_calibration.py`'s own code and seeds from "
             "R01's frozen download (run the R01 data notebook first). A placebo has no relation to the river, so "
             "every rejection is a false positive.")
R01_HOW = ("{what}, on the residuals of the script's design (level, two harmonics, flow, storage, linear trend) "
           "**ordered by the placebo**, so the method sees the placebo as its time axis (protocol: a lower bound on "
           "its over-reporting against time).")
R01_NEW = {
    "yue_wang": ("20_mann_kendall", "Yue and Wang (2004) Mann–Kendall", R01_HOW.format(what="`modifiedmk::mmky`")),
    "prewhitening_pw": ("20_mann_kendall", "Pre-whitened Mann–Kendall", R01_HOW.format(what="`modifiedmk::pwmk`")),
    "prewhitening_bcpw": ("20_mann_kendall", "Bias-corrected pre-whitening", R01_HOW.format(what="`modifiedmk::bcpw`")),
    "tfpw_yue": ("20_mann_kendall", "Trend-free pre-whitening (Yue et al. 2002)",
                 R01_HOW.format(what="`modifiedmk::tfpwmk`")),
    "tfpw_ws": ("20_mann_kendall", "Trend-free pre-whitening (Wang and Swail 2001)",
                R01_HOW.format(what="`mannkendall` 1.1.1, `tfpw_ws`")),
    "vctfpw": ("20_mann_kendall", "Variance-corrected TFPW", R01_HOW.format(what="`mannkendall` 1.1.1, `vctfpw`")),
    "three_pw": ("20_mann_kendall", "3PW", R01_HOW.format(what="`mannkendall` 1.1.1, `3pw`")),
    "block_bootstrap_mk": ("20_mann_kendall", "Block-bootstrap Mann–Kendall",
                           R01_HOW.format(what="`modifiedmk::bbsmk` (its own decision is counted)")),
    "sieve_t": ("20_mann_kendall", "Sieve-bootstrap t-test", R01_HOW.format(what="`funtimes::notrend_test(test = \"t\")`")),
    "sieve_mk": ("20_mann_kendall", "Sieve-bootstrap Mann–Kendall",
                 R01_HOW.format(what="`funtimes::notrend_test(test = \"MK\")`")),
    "partial_mk": ("20_mann_kendall", "Partial Mann–Kendall with flow",
                   "`trend::partial.mk.test(y, flow)` on the record and its same-day log flow, **ordered by the "
                   "placebo** (a lower bound, as for the other Kendall-type tests)."),
    "arma_errors": ("40_regression", "Regression with ARMA errors",
                    "statsmodels `SARIMAX` on the monthly grid, the script's design plus the placebo as exogenous "
                    "columns, ARMA(p, q) with p, q ≤ 2 by AIC; the z-test of the placebo's coefficient (read "
                    "directly, like the script's own regression tests)."),
    "fixed_b": ("40_regression", "Fixed-b test (Kiefer, Vogelsang and Bunzel 2000)",
                "Written here (`vnb/gated.py`; no maintained package): the OLS t-test of the placebo's coefficient in the script's design plus the placebo (read directly) with the Bartlett-kernel HAC "
     "variance at bandwidth M = T (Kiefer, Vogelsang and Bunzel 2000). Its p-value is simulated (9,999 draws) with "
     "the record's own design under i.i.d. normal errors. **Gate:** `40_regression/GATES_written_here.ipynb`."),
    "hlt": ("40_regression", "Harvey, Leybourne and Taylor (2007) robust trend test",
            R01_HOW.format(what="z_λ, written here (`vnb/gated.py`; gate in `40_regression/GATES_written_here.ipynb`)")),
    "tfpwcu": ("20_mann_kendall", "TFPWcu (Serinaldi and Kilsby 2016)",
               R01_HOW.format(what="Mann–Kendall after TFPWcu, written here from the paper (`vnb/gated.py`; gate in "
                                   "`40_regression/GATES_written_here.ipynb`)")),
}

S09_ABOUT = ("Study S09 (docs/validation.md §8): simulated regions of 8 sites sampled on different days, with noise "
             "correlated across sites, rebuilt in the notebook with `regional_pooling.py`'s own generator, seeds and "
             "rows (200 regions per row). Each site's residuals of its mean model without the trend go to the test.")
S09_NEW = {
    "regional_kendall": ("20_mann_kendall", "Regional Kendall test (Helsel and Frans 2006)",
                         "`rkt::rkt(year, r, block, correct = TRUE)` (rkt 1.9) with block = site × calendar month, "
                         "the package's documented code for sites and seasons; the correction allows for "
                         "correlation between blocks."),
    "multisite_mk": ("20_mann_kendall", "Multisite Mann–Kendall test (Lettenmaier 1988)",
                     "`trend::mult.mk.test` (trend 1.1.10) on the monthly grid of every site. The function refuses "
                     "missing values, so only the months in which every site has a sample are kept (recorded in "
                     "`extra`: about 80 of 300)."),
}

S05_ABOUT = ("Study S05 (docs/validation.md §5): left-censored records (30–50% below a reporting limit, constant or "
             "falling limits), rebuilt in the notebook with `censoring.py`'s own generator, seeds, limits and trends "
             "(300 records per scenario). Each method gets the record as a user holds it: values, censored ones at "
             "their limit, with the censoring flag.")
S05_NEW = {
    "estrend_censseaken": ("30_usgs", "ESTREND censored Seasonal Kendall",
                           "`restrend::censSeaken` (restrend 0.4.2, USGS GitHub commit 1c0ff8a) on the monthly grid "
                           "from a January, its default 12 seasons and its own choice of corrected or raw p-value. "
                           "**Slow:** about 70 s a record (its run time grows steeply with record length)."),
    "estrend_tobit": ("30_usgs", "ESTREND Tobit regression",
                      "`restrend::tobitTrends` inside a restrend project (`setProj(type = \"tobit\")`): first-order "
                      "Fourier season, linear time, and flow in the storage scenario. `use.logs = FALSE`, because "
                      "the records are already on the log scale."),
    "usgs_kendall_ats": ("30_usgs", "Kendall test with the Akritas–Theil–Sen slope (smwrQW)",
                         "`smwrQW::kendallATS.test` (smwrQW 0.7.14, USGS GitHub commit 7f9d3f2) on every sample."),
    "nada2_cenken": ("20_mann_kendall", "Censored Kendall test with the ATS slope (NADA2)",
                     "`NADA2::cenken` (NADA2 2.0.2) on every sample."),
    "nada2_censeaken": ("20_mann_kendall", "Censored Seasonal Kendall with a permutation p-value (NADA2)",
                        "`NADA2::censeaken` with calendar months as seasons and its default 4,999 permutations."),
    "carx": ("40_regression", "Censored regression with AR(1) errors (carx)",
             "`carx` 0.7.1 (CRAN archive, sha256 70bf82a7…) on the monthly grid with the script's design plus the "
             "trend; the trend coefficient's test from carx's bootstrap standard errors (its default 1,000 "
             "resamples). **Slow:** about 4 minutes a record; shard it (NSHARD) on several runtimes."),
}

N01_ABOUT = ("Study N01 (docs/validation.md §19): annual and whole-record loads at the McDowell et al. (2025) New "
             "Zealand sensor sites (nitrate-N; total P from turbidity), from grab samples drawn out of the sensor "
             "records with `high_frequency_loads.py`'s own designs and truth. Needs the N01 data notebook first.")


def LOADS_NEW(study):
    unit = "cfs" if study == "W04C" else "m³/s"
    return {
        "loadest_loads": ("30_usgs", "LOADEST",
                          f"`rloadest` 0.4.5 (USGS GitHub, commit 8a8119f): the best of its nine models by AIC "
                          f"(`selBestModel`), AMLE, calibrated on the grabs with the day's mean discharge ({unit}); "
                          "`predLoad` over each period's scored days gives the load and its 95% interval "
                          "(`vnb/r/loads.R`)."),
        "loadflex_loads": ("30_usgs", "loadflex composite method (Aulenbach and Hooper 2006)",
                           "`loadflex` 1.9.5 (USGS GitHub, commit 1cb86c8): `loadComp` with the LOADEST model chosen "
                           "above, its defaults otherwise (flux residuals, linear interpolation); daily fluxes summed "
                           "over the scored days. No interval (`aggregateSolute` gives none)."),
    }


C01_ABOUT = ("Study C01 (docs/validation.md §3; `validation/competitors/COMPETITORS_PROTOCOL.md`, study 1): design "
             "S2, the real sample days of the 120 head-to-head templates with daily 1/f^β noise (β 0.25–1.5) and a "
             "nugget of 0, 25 or 50% (2,160 series), rebuilt with `beta_estimators.py`'s generator and seeds. "
             "Needs W04's data notebook first.")
C01_NEW = {"pioran": ("60_beta", "E7 Pioran (Lefkir et al. 2025)",
                      "Pioran 1.2.0 in Julia 1.11.9 (checksum checked; the environment's versions are pinned in "
                      "`vnb/jl/Manifest.toml`). The model, priors and sampler of the authors' example script "
                      "`single_pl.jl` (single bending power law, 20 SHO basis functions, NUTS 0.8, 500 adaptation "
                      "steps, 1,000 draws), with the prior of α₁ widened to Uniform(0, 2) so that it contains every "
                      "design β (amendment 17). β = posterior median of α₁. The first notebook run installs and "
                      "precompiles Julia packages, which takes a while."),
           "psresp": ("60_beta", "E8 PSRESP (Uttley et al. 2002), written here",
                      "`vnb/psresp.py`: binned Lomb–Scargle periodogram, a grid of β and white-noise share, 100 "
                      "Timmer–König simulations per grid point, β at the largest success fraction. Written here, "
                      "not gated, kept out of the verdict.")}

N08_ABOUT = ("Study N08 (docs/validation.md §20; protocol `validation/nz/CENSORED_PLACEBO_PROTOCOL.md`): every "
             "LAWA record with a censored value, tested against the same 4 segments of real US river discharge as "
             "the documented run (gauge and start month read from `censored_placebo_rows.csv`), so every placebo "
             "test is paired with the documented censored Kendall and fgta_wq rows. Needs the inputs of the USGS "
             "and NZ data notebooks. The placebo takes the place of time; \">\" values enter at their reported "
             "value, as in the documented run.")
_N08_HOW = {"usgs_kendall_ats": ("smwrQW `kendallATS.test` (USGS)", "smwrQW 0.7.14 (pinned commit): "
                                 "`kendallATS.test(placebo, record)`, the Kendall test with the Akritas–Theil–Sen "
                                 "slope; log10 values, \"<\" at their limit and flagged."),
            "nada2_cenken": ("NADA2 `cenken`", "NADA2 2.0.2: `cenken(record, censored, placebo)`."),
            "nada2_censeaken": ("NADA2 `censeaken`", "NADA2 2.0.2: `censeaken(placebo, record, censored, month)`, "
                                "seasonal Kendall by calendar month with its permutation p."),
            "carx": ("carx (censored regression, AR(1) errors)", "carx 0.7.1 (CRAN archive, sha256 checked): the "
                     "window's monthly grid, intercept, two harmonics and the placebo; the placebo coefficient's "
                     "test. About 84 s per test, so it runs on the first of each record's 4 draws only (1,892 "
                     "tests), fixed before any run.")}
N08_NEW = {m: ("20_mann_kendall", t, h) for m, (t, h) in _N08_HOW.items()}

S19_ABOUT = ("Study S19 (docs/validation.md §2): the records of the Sen slope revision (`sen_slope_revision.py`: 20 "
             "cells of noise family, β, length and flow; 300 trend-free and 150 trended records each), rebuilt with "
             "the script's generator and seeds.")
S19_NEW = {"midas": ("50_other_fields", "MIDAS (Blewitt et al. 2016)",
                     "The authors' own code: `midas.f` from the Nevada Geodetic Laboratory's MIDAS release (sha256 "
                     "checked), compiled with gfortran. **Gate, run before every use:** it must reproduce the "
                     "release's test output (`DUTC.IGS08.vel`) exactly. Each record's residuals of its mean model "
                     "without the trend, time in decimal years; z = velocity / MIDAS's uncertainty, two-sided "
                     "normal p. MIDAS's code multiplies its uncertainty by an ad hoc factor of 3, set for daily GPS "
                     "series; it is kept, as published.")}

S03W_ABOUT = ("Weatherhead et al. (1998) beside studies S03 and S04 (docs/validation.md §4): the trend the published "
              "formula says a record can detect, from the AR(1) coefficient and standard deviation of its monthly "
              "residuals and its length, for every record of S03's scenarios and S04's designs (rebuilt with their "
              "scripts' own generators and seeds, 300 each). No test is run and no verdict is scored.")
S03W_NEW = {"weatherhead": ("50_other_fields", "Weatherhead et al. (1998) years-to-detect formula",
                            "Eq. 3 of Weatherhead et al. (1998) turned round for a fixed record length: "
                            "ω = 3.3 σ_N √((1+φ)/(1−φ)) / n^{3/2} (detection with probability 0.90), and the same "
                            "with 2.84 for 80%. Seconds for the whole study.")}

R05_ABOUT = ("Study R05 (docs/validation.md §8): the 9 Chesapeake Bay rivers of R01's frozen USGS download (run the "
             "R01 data notebook first), with `regional.py`'s sites, species and designs. The C-Q drift test is not "
             "applicable to these trend-in-time tests.")

S08_ABOUT = ("Study S08 (docs/validation.md §7): records of the unknown-date step scan, rebuilt in the notebook with "
             "`step_scan.py`'s own generator, seeds and change rules (300 records per scenario): step-free "
             "scenarios, smooth trends and steps of 1 or 2 SD. Each change-point test gets the residuals of the "
             "scan's design in time order.")
S08_NEW = {
    "pettitt": ("40_regression", "Pettitt (1979) change-point test", "`trend::pettitt.test` (trend 1.1.10), defaults."),
    "buishand_range": ("40_regression", "Buishand (1982) range test", "`trend::br.test`, defaults."),
    "buishand_u": ("40_regression", "Buishand (1982) U test", "`trend::bu.test`, defaults."),
    "envcpt": ("40_regression", "EnvCpt (Beaulieu and Killick 2018)",
               "`EnvCpt::envcpt` 1.1.5 with its twelve models; a change is reported when the lowest-AIC model is a "
               "change-point model that contains a change point (one with none has its twin's AIC). A decision, "
               "not a p-value."),
}

NEW_NOTE = ("**A new method** ([NEW_METHODS_PROTOCOL.md](../NEW_METHODS_PROTOCOL.md), approved 29 December 2026, "
            "before any of these methods ran): its software, version and settings, the records and the verdicts "
            "were fixed there. The code is `vnb/newm.py` (and `vnb/r/new_tests.R` for R packages, run unchanged "
            "with their documented defaults). Tests without covariates get the residuals of the mean model "
            "without the trend, samples in time order, as the existing Mann–Kendall rows do.")
RES = "on the residuals of the mean model without the trend"
S02_NEW = [
    ("20_mann_kendall/S02_hirsch_slack_seasonal_kendall.ipynb", "hirsch_slack_sk",
     "Seasonal Kendall with the Hirsch–Slack (1984) correction",
     f"`rkt::rkt(year, r, month, correct = TRUE)` (rkt 1.9), {RES}; the corrected p-value. Before it runs, the "
     "notebook checks rkt's correction against `trend::csmk.test` on complete records (S and the corrected "
     "variance must agree; csmk.test omits the continuity correction that rkt applies)."),
    ("20_mann_kendall/S02_yue_wang.ipynb", "yue_wang", "Yue and Wang (2004) effective-sample-size Mann–Kendall",
     f"`modifiedmk::mmky` (modifiedmk 1.6), {RES}."),
    ("20_mann_kendall/S02_prewhitening.ipynb", "prewhitening_pw", "Pre-whitened Mann–Kendall (Kulkarni and von Storch 1995)",
     f"`modifiedmk::pwmk`, {RES}."),
    ("20_mann_kendall/S02_bias_corrected_prewhitening.ipynb", "prewhitening_bcpw",
     "Bias-corrected pre-whitening (Hamed 2009)", f"`modifiedmk::bcpw`, {RES}."),
    ("20_mann_kendall/S02_tfpw_yue.ipynb", "tfpw_yue", "Trend-free pre-whitening (Yue et al. 2002)",
     f"`modifiedmk::tfpwmk`, {RES}."),
    ("20_mann_kendall/S02_tfpw_wang_swail.ipynb", "tfpw_ws", "Trend-free pre-whitening (Wang and Swail 2001)",
     f"`mannkendall` 1.1.1 (the 3PW authors' code), `pw_method='tfpw_ws'`, {RES}, one series, its defaults."),
    ("20_mann_kendall/S02_vctfpw.ipynb", "vctfpw", "Variance-corrected TFPW (Wang et al. 2015)",
     f"`mannkendall` 1.1.1, `pw_method='vctfpw'`, {RES}."),
    ("20_mann_kendall/S02_3pw.ipynb", "three_pw", "3PW (Collaud Coen et al. 2020)",
     f"`mannkendall` 1.1.1, `pw_method='3pw'` (the larger of the PW and TFPW-Y p-values), {RES}."),
    ("20_mann_kendall/S02_block_bootstrap_mk.ipynb", "block_bootstrap_mk",
     "Block-bootstrap Mann–Kendall (Önöz and Bayazit 2012)",
     f"`modifiedmk::bbsmk` with its defaults, {RES}. The package gives a decision, not a p-value: a trend when "
     "the observed Z lies outside the bootstrapped 95% interval of Z, and that decision is counted. Its size-"
     "adjusted power is therefore not computable. About 25 s per record."),
    ("20_mann_kendall/S02_sieve_bootstrap_t.ipynb", "sieve_t", "Sieve-bootstrap t-test (Noguchi, Gel and Duguay 2011)",
     f"`funtimes::notrend_test(test = \"t\")` (funtimes 10.0), {RES}."),
    ("20_mann_kendall/S02_sieve_bootstrap_mk.ipynb", "sieve_mk", "Sieve-bootstrap Mann–Kendall (Noguchi, Gel and Duguay 2011)",
     f"`funtimes::notrend_test(test = \"MK\")`, {RES}."),
    ("20_mann_kendall/S02_partial_mk.ipynb", "partial_mk", "Partial Mann–Kendall with flow (Libiseller and Grimvall 2002)",
     "`trend::partial.mk.test(y, flow)` (trend 1.1.10) on the record itself with same-day flow as the covariate; "
     "the two storage scenarios only, as they are the ones with flow."),
    ("30_usgs/S02_estrend_seasonal_kendall.ipynb", "estrend_sk", "ESTREND flow-adjusted Seasonal Kendall",
     "restrend 0.4.2 (USGS GitHub, commit 1c0ff8a), ESTREND's uncensored route: `setProj(type = \"seasonal\")` "
     "with the record and its same-day flow, `flowAdjust` (LOWESS of concentration on flow, its default span), "
     "then `SKTrends` on the flow-adjusted values with its own choice of seasons. `use.logs = FALSE`: the record "
     "and the flow are already logarithms. The two storage scenarios only, as they are the ones with flow."),
    ("30_usgs/S02_seawave_q.ipynb", "seawave_q", "SEAWAVE-Q (Vecchia et al. 2008)",
     "`seawaveQ` 2.0.2 (CRAN archive, by checksum), linear trend model (`mclass = 1`) with its own choice of "
     "seasonal wave (pulse input and half-life), and the 30-day and 1-day flow anomalies from "
     "`waterData::compAnom(which = 1)` (waterData 1.0.8, CRAN archive), named `flowa30` and `flowa1` as in the "
     "package's examples. The daily flow is rebuilt from each record's seed with the script's generator, and "
     "checked against the record's same-day flow column. The record's values are log10 concentrations; SEAWAVE-Q "
     "is given the concentrations and takes the logarithm itself. The row reports whether the record meets the "
     "package's own requirement (at least 10 uncensored values). The two storage scenarios only."),
    ("40_regression/S02_inla_fgn.ipynb", "inla_fgn", "Bayesian trend with fractional Gaussian noise (R-INLA)",
     "R-INLA (stable repository; version recorded in each row) on the monthly grid: Gaussian observations around "
     "the script's design plus the trend, with `f(month, model = \"fgn\")` and INLA's default priors. A trend is "
     "reported when the 95% credible interval of the trend coefficient excludes zero; the row's p is the two-sided "
     "posterior tail probability, which is below 0.05 exactly then. fGn covers 0 < β < 1, so only the β = 0.5 "
     "scenario is inside its range; it enters no verdict (both power scenarios have β = 1). About 4 s per record."),
    ("20_mann_kendall/S02_correlated_seasonal_kendall.ipynb", "correlated_sk_hm",
     "Correlated Seasonal Kendall (Hipel and McLeod 1994)",
     "`pymannkendall.correlated_seasonal_test(period=12)` (pyMannKendall 1.4.3) on the monthly grid of the "
     "residuals. The package drops every year with a missing month, as a user would meet it; the years it used "
     "are recorded in `extra`."),
    ("40_regression/S02_arma_errors.ipynb", "arma_errors", "Regression with ARMA errors (Abaurrea et al. 2011)",
     "statsmodels 0.15.0 `SARIMAX` on the monthly grid with the full design as exogenous columns, ARMA(p, q) with "
     "p, q ≤ 2 by AIC, and the z-test of the trend coefficient."),
    ("40_regression/S02_fixed_b.ipynb", "fixed_b", "Fixed-b trend test (Kiefer, Vogelsang and Bunzel 2000)",
     "Written here (`vnb/gated.py`; no maintained package): the OLS t-test of the trend coefficient in the full design with the Bartlett-kernel HAC "
     "variance at bandwidth M = T (Kiefer, Vogelsang and Bunzel 2000). Its p-value is simulated (9,999 draws) with "
     "the record's own design under i.i.d. normal errors. **Gate:** `40_regression/GATES_written_here.ipynb`."),
    ("40_regression/S02_hlt.ipynb", "hlt", "Harvey, Leybourne and Taylor (2007) robust trend test",
     "Written here (`vnb/gated.py`): z_λ as specified in the paper, on the residuals of the mean model without "
     "the trend, in time order (one sample per step). Standard normal p-value. **Gate:** "
     "`40_regression/GATES_written_here.ipynb`."),
    ("20_mann_kendall/S02_tfpwcu.ipynb", "tfpwcu", "TFPWcu: corrected trend-free pre-whitening (Serinaldi and Kilsby 2016)",
     "Written here from the paper (`vnb/gated.py`; no published implementation): Sen's slope, the lag-1 "
     "autocorrelation of the detrended series with the paper's two-stage bias correction, the residuals re-inflated "
     "by 1/(1 − ρ) and the slope added back, then the two-sided Mann–Kendall test; unconditional pre-whitening "
     f"(protocol, amendment 18). {RES}, in time order, one sample per step. **Gate:** "
     "`40_regression/GATES_written_here.ipynb`."),
]


# ---------------------------------------------------------------- studies that rerun an original script (vnb/script.py)

SCRIPT_HOW = ("**How it runs.** The notebook copies the repository's `validation/` folder to the runtime's disk and runs "
              "the original script there, unchanged, with the documented command lines below. Caches and output "
              "folders are in the shared folder, so a runtime that disconnects resumes where it stopped (run all "
              "again); a command that finished is not run again. The output is compared with the committed one in "
              "the study's comparison notebook.")


def _commands_md(spec):
    lines = []
    for c in spec["commands"]:
        if "echo" in c:
            continue
        if "inputs" in c:
            lines.append(f"# {c['inputs']}'s frozen inputs ({', '.join(c['names'])}) unpacked to {c['dest']}")
            continue
        if "code" in c:
            first = next((x for x in c["code"].strip().splitlines() if not x.startswith(("import", "from"))), c["code"].strip().splitlines()[-1])
            lines.append(f"# a short driver (shown in vnb/script_studies.py): {first.strip()[:70]} ...")
            continue
        env = " ".join(f"{k}={v}" for k, v in c.get("env", {}).items())
        cache = "CACHE=<shared folder> " if c.get("cache") else ""
        prog = "Rscript validation/" if c.get("rscript") else "python validation/"
        for a in c.get("parallel", [c.get("args")]):
            lines.append(cache + (env + " " if env else "") + prog + " ".join(a)
                         + (f" > {c['stdout']}" if c.get("stdout") else "")
                         + ("   &" if "parallel" in c else ""))
    lines = [x.replace("{V}/", "validation/").replace("{out}", "<out>").replace("{workers}", "<CPUs>")
             .replace("{data}", "<inputs>").replace("{results}", "<results>") for x in lines]
    return "```\n" + "\n".join(lines) + "\n```"


def script_method_notebook(path, study, method, st, spec):
    about = (f"Study {study} ({st['section']}): {st['title']}.\n\n**Method.** {spec['about']}\n\n{SCRIPT_HOW}\n\n"
             + _commands_md(spec) + (f"\n\n**Note.** {st['notes']}" if st.get("notes") else ""))
    return notebook(path, f"{study} · {spec['title']}", about, [
        *spec.get("intro", []),
        ("md", "## Run"),
        ("code", f'STUDY, KIND = "{study}", "{method}"\n'
                 'out = vnb.script.run(STUDY, KIND, smoke=SMOKE, workers=WORKERS)'),
        ("code", SAVE),
    ])


def script_compare_notebook(path, study, st):
    about = (f"Study {study} ({st['section']}): {st['title']}. Compares every output of the study's notebooks with "
             "the committed file, line by line: identical lines, lines that differ only in their numbers (with the "
             "largest difference), and other differences, then the diff itself.")
    return notebook(path, f"{study} · comparison with the committed outputs", about, [
        ("code", f'STUDY, KIND = "{study}", "compare"\n'
                 'vnb.script.report(STUDY, smoke=SMOKE)'),
        ("code", SAVE),
    ])


def script_data_notebook(path, study, title, about):
    return notebook(path, title, about, [
        ("md", "## Fetch and freeze the inputs\n\nInputs are written once. If they exist already, they are "
               "checked, not replaced."),
        ("code", f'STUDY, KIND = "{study}", "data"\n'
                 'frames = vnb.script.build_inputs(STUDY, smoke=SMOKE, workers=WORKERS)\n'
                 'sums = vnb.write_inputs(STUDY, frames, smoke=SMOKE)\n'
                 'for name, df in frames.items():\n'
                 '    print(f"{name:32s} {len(df):8d} files  {sums[name + \'.csv.gz\']}")'),
        ("md", f"## Checksums to commit\n\nAfter the full (non-smoke) run, copy this into "
               f"`validation/notebooks/checksums/{study}.json`."),
        ("code", 'import json\nprint(json.dumps(sums, indent=1, sort_keys=True))'),
        ("code", SAVE),
    ])


def _readme_table(STUDIES, DATA):
    """The README's table of the script studies, between its markers."""
    data_nb = {k: d["notebook"] for k, d in DATA.items()}
    rows = ["| Study | Data | Method notebooks | Comparison |", "| :--- | :--- | :--- | :--- |"]
    for study, st in STUDIES.items():
        keys = st.get("data") or []
        keys = [keys] if isinstance(keys, str) else keys
        data = ", ".join(f"[{DATA[k]['study']}]({data_nb[k]})" for k in keys) or "simulated in the notebook"
        meths = "; ".join(f"[{m['title']}]({m['notebook']})" for m in st["methods"].values())
        rows.append(f"| {study}: {st['title']} ({st['section']}) | {data} | {meths} | "
                    f"[compare](90_compare/{study}_compare.ipynb) |")
    p = HERE / "README.md"
    s = p.read_text()
    a, b = "<!-- script-studies: generated by build.py -->", "<!-- end script-studies -->"
    s = s[:s.index(a) + len(a)] + "\n" + "\n".join(rows) + "\n" + s[s.index(b):]
    p.write_text(s)


def build_script_studies():
    import sys
    sys.path.insert(0, str(HERE))
    from vnb.script_studies import STUDIES, DATA
    written = [queue_notebook()]
    for key, d in DATA.items():
        written.append(script_data_notebook(d["notebook"], d["study"], d["title"], d["about"]))
    for study, st in STUDIES.items():
        for method, spec in st["methods"].items():
            written.append(script_method_notebook(spec["notebook"], study, method, st, spec))
        written.append(script_compare_notebook(f"90_compare/{study}_compare.ipynb", study, st))
    _readme_table(STUDIES, DATA)
    return written


def build():
    written = [data_notebook("01_data/S02_simulated_trend_records.ipynb", "S02",
                             "S02 inputs: simulated records for the trend test", S02_ABOUT)]
    for path, method, title, about in S02_METHODS:
        written.append(method_notebook(path, "S02", method, f"S02 · {title}", f"{S02_ABOUT}\n\n**Method.** {about}"))
    written.append(notebook("40_regression/GATES_written_here.ipynb", "Gates of the methods written here",
                            "NEW_METHODS_PROTOCOL.md allows code written here only where no published "
                            "implementation exists, and only after it reproduces a published number. A method that "
                            "fails is reported as \"not reproduced\" and is not compared. This notebook reruns the "
                            "gates and writes `compare/GATES/gates.csv`.", [
        ("md", "## Fixed-b (Kiefer, Vogelsang and Bunzel 2000)\n\nLocation model, i.i.d. N(0, 1) errors, T = 1,000, "
               "100,000 replicates. The simulated 97.5% quantile of the t-statistic must be within 1% of 4.771, the "
               "analytical value for the Bartlett kernel at b = 1 (Kiefer and Vogelsang 2005, Table I). The "
               "protocol named the trend model; its b = 1 value is in Vogelsang and Franses (2005), which could not "
               "be reached, so the published location-model value is used (amendment 8)."),
        ("code", 'STUDY, KIND = "GATES", "compare"\nimport pandas as pd\nfrom vnb import gated\nrows = [gated.gate_fixed_b(reps=20_000 if SMOKE else 100_000)]\n'
                 'print(rows[0])'),
        ("md", "## Harvey, Leybourne and Taylor (2007)\n\nEmpirical size of z_λ (upper tail, nominal 5%) in the "
               "paper's design (22) with θ = 0: c = 0 (a unit root) and c = T (white noise), T = 100 and 200. Each "
               "must be within two combined Monte Carlo standard errors of the paper's Table 2 (50,000 replications "
               "there, 20,000 here)."),
        ("code", 'rows += gated.gate_hlt(reps=2_000 if SMOKE else 20_000, workers=WORKERS)\n'
                 'tab = pd.DataFrame(rows)\n'
                 'out = vnb.core.tree(SMOKE) / "compare" / "GATES"\nout.mkdir(parents=True, exist_ok=True)\n'
                 'tab.to_csv(out / "gates.csv", index=False)\nprint(tab.to_string(index=False))'),
        ("md", "## TFPWcu (Serinaldi and Kilsby 2016)\n\nFig. 1d of the paper: the Mann–Kendall test after TFPWcu on "
               "Gaussian AR(1) series without trend, 1,000 series per cell, nominal 5%; the bar heights are read "
               "exactly from the figure's vector drawing commands (protocol, amendment 18). Gate: ρ = 0.5 and 0.9 at "
               "T = 20 and 100, each within two combined Monte Carlo standard errors (20,000 series here). The other "
               "76 cells are reproduced and reported, outside the gate. MIDAS is gated with study S19 "
               "(amendment 14)."),
        ("code", 'sk = pd.DataFrame(gated.gate_tfpwcu(reps=2_000 if SMOKE else 20_000, workers=WORKERS))\n'
                 'print(sk[sk.gate_cell].to_string(index=False))\n'
                 'other = sk[~sk.gate_cell]\n'
                 'print(f"other cells beyond {gated.GATE_N_SE} combined SE: {int((~other.passed).sum())} of {len(other)}")\n'
                 'print(sk.pivot(index="rho", columns="T", values="reproduced").round(3).to_string())\n'
                 'sk.to_csv(out / "tfpwcu_fig1d.csv", index=False)\n'
                 'tab = pd.concat([tab, sk[sk.gate_cell].drop(columns=["gate_cell"])], ignore_index=True)\n'
                 'tab.to_csv(out / "gates.csv", index=False)'),
        ("code", SAVE)]))
    written += new_study_notebooks("R01", R01_ABOUT, R01_NEW, "new methods against the placebo",
                                   R01_ABOUT + " Reads every new method's rows and puts them beside the documented "
                                   "rows of the R01 script (fgta_wq, OLS, the block bootstrap, GLS CAR(1)).",
                                   "## Rejection rates on real-river placebos\n\nTarget 5%. **Kendall-type rows are "
                                   "lower bounds** on each test's over-reporting against time (the placebo is its time "
                                   "axis; time is the smoothest regressor) and enter no verdict. Regression rows are "
                                   "read directly. The 95% interval resamples whole records, as the script does. The "
                                   "seasonal tests are not applicable here: they pair seasons by year, which a placebo "
                                   "axis does not have (S02 and N07 carry them).")
    written += new_study_notebooks("S09", S09_ABOUT, S09_NEW, "regional tests",
                                   S09_ABOUT + " Reads both regional tests' rows and puts them beside fgta_wq's "
                                   "documented common and random-effects tests and the naive pooled test.",
                                   "## Rejection rates at 5%\n\nOn the rows without a trend, and on the "
                                   "heterogeneous row (regional mean zero), this is the false-positive rate; "
                                   "calibrated if 2.5–7.5%. On the rows with a common trend, power (raw: the "
                                   "methods are not calibrated alike, so read power only beside the null rows).")
    written += new_study_notebooks("R05", R05_ABOUT, {k: (f, t, h + " On each species' flow-adjusted and "
                                   "sponge-normalised residuals (regional.py's designs without the trend).")
                                   for k, (f, t, h) in S09_NEW.items()}, "regional tests on the Chesapeake rivers",
                                   R05_ABOUT + " Puts both tests' p-values beside fgta_wq's documented regional rows.",
                                   "## p-values per species and design\n\nAn application with no known truth: no "
                                   "verdict (protocol). Where the tests disagree with fgta_wq, S09 (simulated regions "
                                   "with correlated sites) says which to believe.")
    written += new_study_notebooks("S05", S05_ABOUT, S05_NEW, "censored-data trend tests",
                                   S05_ABOUT + " Reads every censored method's rows and puts them beside the documented "
                                   "S05 methods (the uncensored reference, half-limit, Tobit imputation, kriging, and "
                                   "fgta_wq's censored test).",
                                   "## Rejection rates at 5%\n\nOn the no-trend scenarios this is the false-positive "
                                   "rate (calibrated if 2.5–7.5%); the falling-limit scenarios are where substitution "
                                   "manufactures trends. On the trend scenarios, power (raw; read it only beside the "
                                   "null rows).")
    written += new_study_notebooks("S03W", S03W_ABOUT, S03W_NEW, "Weatherhead et al. (1998) beside S03 and S04",
                                   S03W_ABOUT,
                                   "## Detectable trends: the published formula beside the measured ones\n\n"
                                   "`weatherhead_80` and `weatherhead_90`: the median over records of the trend the "
                                   "formula says each record detects with 80% and 90% probability (`w80_p10`, "
                                   "`w80_p90`: its 10th and 90th percentiles over records). `fgta_wq_true`: S03, the "
                                   "trend fgta_wq's test really detects with 80% power; S04, the calibrated plan's "
                                   "detectable decline, with the power it reached (`fgta_wq_true_power`). S03 rows are "
                                   "in standard deviations of the record over its length, S04 rows in % per decade. "
                                   "A table, not a verdict: the formula assumes AR(1) noise, and where the noise "
                                   "persists longer the two columns part.")
    LOAD_MD = ("## Annual loads against the sensor\n\nPer grab design: each method's median error and median "
               "absolute error of the scored loads (% of the sensor's load), on the cases every method has, and the "
               "coverage of its 95% interval. A new method counts against fgta_wq if its median absolute error is "
               "more than 10% (relative) below fgta_wq's and its 95% interval covers the measured load at least as "
               "often. loadflex 1.9.5 gives no interval for a summed load, so it cannot meet the second condition: "
               "its error is reported.")
    written += new_study_notebooks("W04C", W04C_ABOUT, LOADS_NEW("W04C"), "LOADEST and loadflex against the sensor loads",
                                   W04C_ABOUT + " This notebook adds LOADEST and the loadflex composite method "
                                   "(NEW_METHODS_PROTOCOL.md) to the three methods of the documented arena.", LOAD_MD)
    written += new_study_notebooks("N01", N01_ABOUT, LOADS_NEW("N01"), "LOADEST and loadflex against the NZ sensor loads",
                                   N01_ABOUT, LOAD_MD.replace("Per grab design", "Per constituent, grab design and "
                                   "unit (water year, whole record)") + " fgta_wq's row is the documented run's, "
                                   "with its 90% band (the script keeps no draws for a 95% band).")
    written += new_study_notebooks("C01", C01_ABOUT, C01_NEW, "Pioran and PSRESP against study 1's estimators",
                                   C01_ABOUT, "## Bias, SD and RMSE of β per cell, and study 1's verdict\n\nPer "
                                   "cell (β, nugget) over the templates: bias, standard deviation and RMSE of each "
                                   "estimator (E1-E5 from study 1's documented rows). The `verdict` rows are paired: "
                                   "E1's and the competitor's median RMSE over the cells with a 25% or 50% nugget "
                                   "and β 0.5–1.5 (in `bias` and `sd`), and their ratio (`rmse`). E1 holds up if "
                                   "the ratio is at most 1.10 against every competitor. E8 is kept out of it.")
    written += new_study_notebooks("N08", N08_ABOUT, N08_NEW, "Censored tests on the LAWA placebos", N08_ABOUT,
                                   "## False positives on real placebos\n\n`rate`: share of placebo tests with "
                                   "p < 0.05 (the documented study's rule), with a 95% interval from resampling "
                                   "sites; the primary set is records at most 40% censored. Each method beside the "
                                   "documented censored Kendall (LWP rules) and fgta_wq on the same placebo tests "
                                   "(all draws, and the first draws that carx runs on). Reported without a verdict.")
    written += new_study_notebooks("S19", S19_ABOUT, S19_NEW, "MIDAS beside the Sen slope tests", S19_ABOUT,
                                   "## False positives, detection and coverage per cell\n\n`fp`: share of the "
                                   "300 trend-free records with p ≤ 0.05 (calibrated if 2.5–7.5%). `detect`: share "
                                   "of the 150 records with a trend of −0.01 log10/yr. `cover90`: coverage of the "
                                   "true slope by the 90% interval. MIDAS beside the documented Sen, seasonal Sen and "
                                   "signal_test rows of the same records. Reported per cell, without a verdict.")
    written += new_study_notebooks("S08", S08_ABOUT, S08_NEW, "change-point tests",
                                   S08_ABOUT + " Reads every change-point test's rows and puts them beside fgta_wq's "
                                   "documented step scan.",
                                   "## Share of records where each test reports a change\n\nOn step-free records "
                                   "this is the false-alarm rate (calibrated if 2.5–7.5%); on records with a step, "
                                   "the detection rate; on records with a smooth trend, how often each test reports a "
                                   "step that is not there. No verdict (protocol).")
    for path, method, title, about in S02_NEW:
        written.append(method_notebook(path, "S02", method, f"S02 · {title}",
                                       f"{S02_ABOUT}\n\n{NEW_NOTE}\n\n**Method.** {about}"))
    written.append(compare_notebook("90_compare/S02_compare.ipynb", "S02", "S02 · comparison of every method",
                                    S02_ABOUT + " Reads every method's results and scores them against the "
                                    "documented numbers."))
    written.append(data_notebook("01_data/W04_head_to_head_records.ipynb", "W04",
                                 "W04 inputs: the 120 head-to-head records, WRTDS truth fits and datasets",
                                 W04_ABOUT + "\n\n" + W04_DATA.replace("R_NOTE", R_NOTE)))
    for path, method, title, about, r in W04_METHODS:
        written.append(method_notebook(path, "W04", method, f"W04 · {title}",
                                       f"{W04_ABOUT}\n\n**Method.** {about}" + (f"\n\n{R_NOTE}" if r else "")))
    written.append(report_notebook("90_compare/W04_compare.ipynb", "W04", "W04 · comparison: arenas A, B and D",
                                   W04_ABOUT, "Arenas A and B with `head_to_head.py score`, arena D with "
                                   "`prediction_fresh.py score`. Each output is shown with its differences from the "
                                   "committed output file, and each rerun row is compared with the committed rows. "
                                   "Run it again as results come in; it scores whatever is complete."))
    written.append(data_notebook("01_data/W04C_sensor_records.ipynb", "W04C",
                                 "W04C inputs: the 32 sensor sites", W04C_ABOUT + "\n\n" + W04C_DATA))
    for path, method, title, about, r in W04C_METHODS:
        written.append(method_notebook(path, "W04C", method, f"W04C · {title}",
                                       f"{W04C_ABOUT}\n\n**Method.** {about}" + (f"\n\n{R_NOTE}" if r else "")))
    written.append(report_notebook("90_compare/W04C_compare.ipynb", "W04C", "W04C · comparison: annual loads",
                                   W04C_ABOUT, "`sensor_loads.py score` on the three methods' water-year loads, with "
                                   "its differences from the committed output and rows."))
    written.append(data_notebook("01_data/C02_antecedent_flow.ipynb", "C02",
                                 "C02 inputs: antecedent-flow variables and the arena C run list",
                                 C02_ABOUT + "\n\n" + C02_DATA.replace("C02_R_NOTE", C02_R_NOTE)))
    for path, method, title, about, r in C02_METHODS:
        written.append(method_notebook(path, "C02", method, f"C02 · {title}",
                                       f"{C02_ABOUT}\n\n**Method.** {about}" + (f"\n\n{C02_R_NOTE}" if r else "")))
    written.append(report_notebook("90_compare/C02_compare.ipynb", "C02",
                                   "C02 · comparison: antecedent-flow WRTDS against fgta_wq", C02_ABOUT,
                                   "`antecedent.py score_trend` (arenas A and B, with W04's WRTDS and `fgta_wq` "
                                   "results), `score_loads` (arena C, with W04C's WRTDS-K and `fgta_wq` loads) and "
                                   "`score_cv` (arena D, with W04's `fgta_wq` predictions), each with its "
                                   "differences from the committed `study2_scores.txt` and rows."))
    written.append(data_notebook("01_data/C03_qwtrend_inputs.ipynb", "C03",
                                 "C03 inputs: QWTREND's input files, checked against the Windows runner's",
                                 C03_ABOUT + "\n\n" + C03_DATA))
    written.append(method_notebook("30_usgs/C03_qwtrend.ipynb", "C03", "qwtrend",
                                   "C03 · QWTREND (Windows runner results, collected)",
                                   f"{C03_ABOUT}\n\n**Method.** {C03_METHOD}"))
    written.append(report_notebook("90_compare/C03_compare.ipynb", "C03", "C03 · comparison: QWTREND against fgta_wq",
                                   C03_ABOUT, "The committed result files are rebuilt from the rows (their sha256 "
                                   "must equal the committed files'), then `qwtrend_score.py` runs unchanged with "
                                   "W04's WRTDS bootstrap test, `fgta_wq` site report and `fgta_wq` prediction "
                                   "results, and its output is diffed against the committed `qwtrend_scores.txt`."))
    written += build_script_studies()
    for w in written:
        print(w.relative_to(HERE))


if __name__ == "__main__":
    build()
