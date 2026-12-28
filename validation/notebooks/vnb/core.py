"""Shared machinery for the validation notebooks (validation/notebooks/PROTOCOL.md).

- where inputs and results go (the shared folder: Google Drive in Colab, VNB_ROOT elsewhere);
- frozen inputs with SHA-256 checksums;
- a manifest for every notebook session;
- a resumable runner that writes results in chunks of records, in the results format of the protocol.
"""
import datetime
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["study", "method", "record_id", "scenario", "trend_true", "p", "estimate", "se",
           "lo90", "hi90", "lo95", "hi95", "extra", "seconds", "error"]
DRIVE_ROOT = Path("/content/drive/MyDrive/FractalGTA_validation")
REPO = Path(__file__).resolve().parents[3]


def in_colab():
    return "google.colab" in sys.modules


def root():
    """The shared folder: VNB_ROOT if set, else Google Drive in Colab, else ./vnb_root."""
    if os.environ.get("VNB_ROOT"):
        return Path(os.environ["VNB_ROOT"])
    if in_colab():
        return DRIVE_ROOT
    return Path.cwd() / "vnb_root"


def smoke_mode(flag=None):
    return bool(flag) or os.environ.get("VNB_SMOKE") == "1"


def tree(smoke):
    return root() / "smoke" if smoke else root()


def _stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


def environment(extra_packages=()):
    """What a manifest records about the machine and the software."""
    versions = {}
    for name in ("numpy", "scipy", "pandas", "fgta_wq", *extra_packages):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception as e:  # recorded, not fatal
            versions[name] = f"not importable: {e}"
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_clean": _git("status", "--porcelain") == "",
        "python": sys.version.split()[0],
        "packages": versions,
        "platform": platform.platform(),
        "cpu_model": cpu,
        "cpu_count": os.cpu_count(),
        "colab": in_colab(),
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }


# ---------------------------------------------------------------- frozen inputs

def _csv_gz_bytes(df):
    """Deterministic bytes: CSV with round-trip floats, gzip without a time stamp."""
    text = df.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as fh:
        fh.write(text.encode())
    return buf.getvalue()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def data_dir(study, smoke=False):
    return tree(smoke) / "data" / study


def write_inputs(study, frames, smoke=False, force=False, meta=None):
    """Write a study's frozen inputs ({name: DataFrame}) as CSV.gz with checksums. Existing inputs are never
    overwritten unless force=True; identical ones are accepted as they are."""
    d = data_dir(study, smoke)
    d.mkdir(parents=True, exist_ok=True)
    ck_file = d / "CHECKSUMS.json"
    old = json.loads(ck_file.read_text()) if ck_file.exists() else {}
    sums = {}
    for name, df in frames.items():
        b = _csv_gz_bytes(df)
        s = hashlib.sha256(b).hexdigest()
        f = d / f"{name}.csv.gz"
        if f.exists() and not force:
            if sha256(f) != s:
                raise RuntimeError(f"{f} exists with different content; inputs are frozen (force=True replaces "
                                   "them, and every method using them must then be rerun)")
        else:
            f.write_bytes(b)
        sums[f.name] = s
    sums = {**old, **sums} if not force else sums
    ck_file.write_text(json.dumps(sums, indent=1, sort_keys=True) + "\n")
    committed = None if smoke else expected_checksums(study)
    match = None
    if committed is not None:
        diff = sorted(k for k in sums if committed.get(k) != sums[k])
        match = not diff
        print("inputs identical to the ones in the repository's checksums" if match else
              f"WARNING: {len(diff)} input file(s) differ from validation/notebooks/checksums/{study}.json "
              f"({', '.join(diff[:5])}): these results will be on different inputs from the published ones")
    man = {"study": study, "kind": "data", "written": _stamp(), "files": sums, "matches_repository": match,
           "meta": meta or {}, **environment()}
    (d / f"manifest_{_stamp()}.json").write_text(json.dumps(man, indent=1) + "\n")
    return sums


def expected_checksums(study):
    """Checksums committed to the repository (validation/notebooks/checksums/<study>.json), if any."""
    f = Path(__file__).resolve().parents[1] / "checksums" / f"{study}.json"
    return json.loads(f.read_text()) if f.exists() else None


def read_input(study, name, smoke=False):
    """Read one frozen input after checking its checksum against the shared folder's CHECKSUMS.json (a mismatch
    stops: the inputs changed after the data notebook ran). A difference from the checksums committed to the
    repository is reported, not fatal: it means a rerun on other inputs, e.g. a reviewer's own download."""
    d = data_dir(study, smoke)
    f = d / f"{name}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f}: run the study's data notebook first")
    got = sha256(f)
    sums = json.loads((d / "CHECKSUMS.json").read_text())
    if sums.get(f.name) != got:
        raise RuntimeError(f"{f}: checksum {got} does not match CHECKSUMS.json; the inputs have changed")
    committed = None if smoke else expected_checksums(study)
    if committed is not None and committed.get(f.name) != got:
        print(f"WARNING: {f.name} differs from validation/notebooks/checksums/{study}.json: these are not the "
              "published inputs")
    return pd.read_csv(f, float_precision="round_trip")


def input_checksums(study, smoke=False):
    f = data_dir(study, smoke) / "CHECKSUMS.json"
    return json.loads(f.read_text()) if f.exists() else {}


# ---------------------------------------------------------------- resumable runner

def _run_chunk(fn, study, method, items):
    out = []
    for rid, meta, payload in items:
        t0 = time.time()
        row = {"study": study, "method": method, "record_id": rid, **meta}
        try:
            res = fn(payload)
            extra = res.pop("extra", None)
            row.update(res)
            row["extra"] = json.dumps(extra, sort_keys=True) if extra else ""
            row["error"] = ""
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:500]
            row["extra"] = json.dumps({"traceback": traceback.format_exc()[-2000:]})
        row["seconds"] = round(time.time() - t0, 3)
        out.append(row)
    return out


def results_dir(study, method, smoke=False):
    return tree(smoke) / "results" / study / method


def run_records(study, method, items, fn, chunk=10, workers=None, smoke=False, extra_packages=()):
    """Run fn on every item and write the rows in chunks.

    items: list of (record_id, meta dict, payload); meta holds scenario and trend_true. fn(payload) returns a dict
    of results-format columns (p, estimate, se, lo90, hi90, lo95, hi95, extra). fn must be a module-level function.
    Finished chunks are skipped; the record list must match the one of earlier sessions (plan.json).
    """
    d = results_dir(study, method, smoke)
    rows_dir = d / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    ids = [str(r[0]) for r in items]
    plan = {"study": study, "method": method, "n": len(ids), "chunk": chunk,
            "records_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    pf = d / "plan.json"
    if pf.exists():
        old = json.loads(pf.read_text())
        if old != plan:
            raise RuntimeError(f"{pf}: the record list or chunk size differs from the earlier session; "
                               "start a new results folder instead of mixing runs")
    else:
        pf.write_text(json.dumps(plan, indent=1) + "\n")
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    todo = [(k, c) for k, c in enumerate(chunks) if not (rows_dir / f"chunk_{k:05d}.csv").exists()]
    started = _stamp()
    t0 = time.time()
    workers = workers or os.cpu_count() or 1
    print(f"{study} / {method}: {len(items)} records in {len(chunks)} chunks; {len(chunks) - len(todo)} done "
          f"before; running {len(todo)} on {workers} workers", flush=True)
    done = 0
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(_run_chunk, fn, study, method, c): k for k, c in todo}
            for fu in as_completed(futs):
                k = futs[fu]
                df = pd.DataFrame(fu.result()).reindex(columns=COLUMNS)
                tmp = rows_dir / f".chunk_{k:05d}.csv.part"
                df.to_csv(tmp, index=False, float_format="%.17g")
                tmp.replace(rows_dir / f"chunk_{k:05d}.csv")
                done += 1
                if done % max(1, len(todo) // 20) == 0 or done == len(todo):
                    el = time.time() - t0
                    print(f"  {done}/{len(todo)} chunks, {el / 60:.1f} min, about "
                          f"{el / done * (len(todo) - done) / 60:.0f} min to go", flush=True)
    man = {"study": study, "method": method, "kind": "results", "started": started, "ended": _stamp(),
           "chunks_run": done, "chunks_total": len(chunks), "workers": workers,
           "wall_seconds": round(time.time() - t0, 1), "inputs": input_checksums(study, smoke),
           **environment(extra_packages)}
    (d / f"manifest_{man['started']}.json").write_text(json.dumps(man, indent=1) + "\n")
    return collect(study, method, smoke)


def collect(study, method, smoke=False):
    """All rows of one method in one study (empty frame if none)."""
    rows_dir = results_dir(study, method, smoke) / "rows"
    files = sorted(rows_dir.glob("chunk_*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""], float_precision="round_trip") for f in files], ignore_index=True)


def methods_with_results(study, smoke=False):
    d = tree(smoke) / "results" / study
    return sorted(p.name for p in d.iterdir() if (p / "rows").exists()) if d.exists() else []


def save_executed_notebook(study, method_or_kind, smoke=False):
    """In Colab, save the executed notebook (with its outputs) next to the results."""
    if not in_colab():
        print("Not in Colab: save the executed notebook yourself (File > Save) if you want a record.")
        return None
    from google.colab import _message  # noqa: available only in Colab
    nb = _message.blocking_request("get_ipynb", request="", timeout_sec=120)["ipynb"]
    if method_or_kind == "data":
        d = data_dir(study, smoke)
    elif method_or_kind == "compare":
        d = tree(smoke) / "compare" / study
    else:
        d = results_dir(study, method_or_kind, smoke)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"executed_{_stamp()}.ipynb"
    f.write_text(json.dumps(nb))
    print(f"saved {f}")
    return f


def rate_ci(x):
    """Share of True with its 95% Wilson interval (the Monte Carlo error of a rate; unlike the normal
    approximation it does not collapse to zero width at 0% or 100%)."""
    x = np.asarray(x, bool)
    n = x.size
    if not n:
        return np.nan, np.nan, np.nan, 0
    p, z = x.mean(), 1.959963984540054
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, 0.0 if p == 0 else max(c - h, 0.0), 1.0 if p == 1 else min(c + h, 1.0), n
