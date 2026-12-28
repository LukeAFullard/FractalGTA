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
WORKERS = None         # processes; None uses every CPU of the runtime'''

SETUP = f'''# Setup: the code at REF, the shared folder, one thread per process
import os, subprocess, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
IN_COLAB = "google.colab" in sys.modules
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
                 'rows = S.run(KIND, smoke=SMOKE, workers=WORKERS)\n'
                 'print(len(rows), "rows;", int((rows.error.fillna("") != "").sum()), "failed")'),
        ("md", "## A first look\n\nShare of records with p ≤ 0.05, by scenario. The comparison notebook gives the "
               "scored results; this is only a check that the run looks sane."),
        ("code", 'ok = rows[rows.error.fillna("") == ""]\n'
                 'print(ok.assign(reject=ok.p <= 0.05).groupby("scenario", sort=False)'
                 '.agg(records=("p", "size"), reject_at_5pct=("reject", "mean"), '
                 'median_seconds=("seconds", "median")).round(3).to_string())'),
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
        ("code", SAVE),
    ])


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


def build():
    written = [data_notebook("01_data/S02_simulated_trend_records.ipynb", "S02",
                             "S02 inputs: simulated records for the trend test", S02_ABOUT)]
    for path, method, title, about in S02_METHODS:
        written.append(method_notebook(path, "S02", method, f"S02 · {title}", f"{S02_ABOUT}\n\n**Method.** {about}"))
    written.append(compare_notebook("90_compare/S02_compare.ipynb", "S02", "S02 · comparison of every method",
                                    S02_ABOUT + " Reads every method's results and scores them against the "
                                    "documented numbers."))
    for w in written:
        print(w.relative_to(HERE))


if __name__ == "__main__":
    build()
