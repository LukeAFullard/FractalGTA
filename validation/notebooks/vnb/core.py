"""Shared machinery for the validation notebooks (validation/notebooks/PROTOCOL.md).

- where inputs and results go (the shared folder: Google Drive in Colab, VNB_ROOT elsewhere);
- frozen inputs with SHA-256 checksums;
- a manifest for every notebook session;
- a resumable runner that writes results in chunks of records, in the results format of the protocol.
"""
import base64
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
           "lo90", "hi90", "lo95", "hi95", "extra", "seconds", "error", "truth"]
DRIVE_ROOT = Path("/content/drive/MyDrive/FractalGTA_validation")
REPO = Path(__file__).resolve().parents[3]


def in_colab():
    """True in a Colab runtime, also inside a notebook that the Colab queue runs in a child kernel."""
    return "google.colab" in sys.modules or os.environ.get("VNB_QUEUE") == "colab"


def in_queue():
    """True inside a notebook run by the queue (vnb/runqueue.py), which saves the executed notebook itself."""
    return bool(os.environ.get("VNB_QUEUE_SAVE"))


def root():
    """The shared folder: VNB_ROOT if set, else Google Drive in Colab, else ./vnb_root."""
    if os.environ.get("VNB_ROOT"):
        return Path(os.environ["VNB_ROOT"])
    if in_colab():
        return DRIVE_ROOT
    return Path.cwd() / "vnb_root"


def work_dir(study, name, smoke=False, fresh=True):
    """A scratch directory on the runtime's local disk (not the shared folder), where a study's original scripts
    read and write their own files. VNB_WORK if set, else /content/vnb_work in Colab, else ./vnb_work."""
    import shutil
    base = Path(os.environ.get("VNB_WORK") or ("/content/vnb_work" if in_colab() else Path.cwd() / "vnb_work"))
    d = base / ("smoke" if smoke else "full") / study / name
    if fresh and d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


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
        "r": json.loads(os.environ["VNB_R_INFO"]) if os.environ.get("VNB_R_INFO") else None,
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


def read_input(study, name, smoke=False, dtype=None):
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
    if dtype is not None:
        return pd.read_csv(f, dtype=dtype, keep_default_na=False)
    return pd.read_csv(f, float_precision="round_trip")


BINARY = "\x00base64:"          # marks a binary file in a pack_files table (text files never start with NUL)


def pack_files(base, files):
    """Files under base as a table (path relative to base, text): a frozen input that rewrites them byte for byte.
    Used where the original scripts read and write their own files, so that they run unchanged."""
    base = Path(base)
    rows = []
    for f in sorted(Path(x) for x in files):
        raw = f.read_bytes()
        if f.suffix == ".gz":
            raw = gzip.decompress(raw)
        try:
            text = raw.decode()
        except UnicodeDecodeError:                      # a binary file (e.g. a workbook): kept as base64
            text = BINARY + base64.b64encode(raw).decode()
        rows.append(dict(path=f.relative_to(base).as_posix(), text=text))
    return pd.DataFrame(rows, columns=["path", "text"])


def unpack_files(df, base):
    """Write the files of a pack_files table under base (files ending .gz are compressed again)."""
    base = Path(base)
    for r in df.itertuples():
        f = base / r.path
        f.parent.mkdir(parents=True, exist_ok=True)
        b = base64.b64decode(r.text[len(BINARY):]) if r.text.startswith(BINARY) else r.text.encode()
        if f.suffix == ".gz":
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as fh:
                fh.write(b)
            b = buf.getvalue()
        f.write_bytes(b)
    return base


# ---------------------------------------------------------------- R

R_SNAPSHOT = "2026-12-20"       # Posit Package Manager CRAN snapshot: EGRET 3.0.12 and EGRETci 2.0.5, as first run


def r_lib():
    return Path(os.environ.get("VNB_R_LIB", "/content/Rlib" if in_colab() else str(Path.cwd() / "vnb_rlib")))


R_BASE = {"R", "base", "compiler", "datasets", "graphics", "grDevices", "grid", "methods", "parallel", "splines",
          "stats", "stats4", "tcltk", "tools", "utils"}


def _description_deps(target):
    """The Depends, Imports and LinkingTo packages of an R source package (a folder or a .tar.gz)."""
    import re
    import tarfile
    target = Path(target)
    if target.is_dir():
        text = (target / "DESCRIPTION").read_text(errors="replace")
    else:
        with tarfile.open(target) as t:
            m = next(x for x in t.getmembers() if re.fullmatch(r"[^/]+/DESCRIPTION", x.name))
            text = t.extractfile(m).read().decode(errors="replace")
    fields, key = {}, None
    for line in text.splitlines():
        if line[:1] in (" ", "\t") and key:
            fields[key] += " " + line.strip()
        elif ":" in line:
            key, val = line.split(":", 1)
            fields[key.strip()] = val.strip()
    out = []
    for k in ("Depends", "Imports", "LinkingTo"):
        for item in fields.get(k, "").split(","):
            nm = re.sub(r"\(.*?\)", "", item).strip()
            if nm:
                out.append(nm)
    return out


def _install_pinned_sources(sources, lib, repo_opts):
    """Packages that are not in the CRAN snapshot, installed from source at a pinned identity: a git tag whose
    commit must match, or an archived tarball whose sha256 must match. Their dependencies come from the snapshot.
    Returns {package: description of the source}."""
    import shutil
    import tempfile
    import urllib.request
    done = {}
    for src in sources:
        name = src["package"]
        have = subprocess.run(["Rscript", "-e", f'cat(nzchar(system.file(package = "{name}", lib.loc = "{lib}")))'],
                              capture_output=True, text=True).stdout.strip()
        tmp = Path(tempfile.mkdtemp(prefix=f"src_{name}_"))
        if src["kind"] == "git":
            ident = (f"{src['url']} tag {src['tag']}, commit {src['commit']}" if src.get("tag")
                     else f"{src['url']} commit {src['commit']}")
        else:
            ident = f"{src['url']} (sha256 {src['sha256']})"
        if have != "TRUE":
            if src["kind"] == "git" and not src.get("tag"):          # pinned by commit only
                subprocess.run(["git", "clone", "-q", src["url"], str(tmp / name)], check=True)
                subprocess.run(["git", "-c", "advice.detachedHead=false", "-C", str(tmp / name), "checkout", "-q",
                                src["commit"]], check=True)
                target = tmp / name
            elif src["kind"] == "git":
                subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1", "--branch", src["tag"], src["url"],
                                str(tmp / name)], check=True)
                head = subprocess.run(["git", "-C", str(tmp / name), "rev-parse", "HEAD"], capture_output=True,
                                      text=True).stdout.strip()
                if head != src["commit"]:
                    raise RuntimeError(f"{name}: {src.get('tag') or 'checkout'} is commit {head}, expected {src['commit']}")
                target = tmp / name
            else:
                req = urllib.request.Request(src["url"], headers={"User-Agent": "fgta-wq-research/0.1"})
                target = tmp / Path(src["url"]).name
                target.write_bytes(urllib.request.urlopen(req, timeout=120).read())
                if sha256(target) != src["sha256"]:
                    raise RuntimeError(f"{name}: tarball sha256 {sha256(target)}, expected {src['sha256']}")
            # dependencies: those the package's DESCRIPTION names, and any listed in the spec, from the snapshot
            # into the same library (not whatever another library of the machine happens to hold)
            others = {x["package"] for x in sources}
            deps = [d for d in dict.fromkeys(_description_deps(target) + list(src.get("deps", ())))
                    if d not in others and d not in R_BASE]
            if deps:
                dk = ", ".join(f'"{d}"' for d in deps)
                code = (repo_opts + f'need <- setdiff(c({dk}), rownames(installed.packages(lib.loc = "{lib}"))); '
                        f'if (length(need)) install.packages(need, lib = "{lib}"); '
                        f'miss <- setdiff(c({dk}), rownames(installed.packages(lib.loc = "{lib}"))); '
                        'if (length(miss)) stop("not installed: ", paste(miss, collapse = ", "))')
                r = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True)
                if r.returncode != 0:
                    raise RuntimeError(f"dependencies of {name} failed:\n" + r.stderr[-2000:])
            r = subprocess.run(["R", "CMD", "INSTALL", "--no-test-load", f"--library={lib}", str(target)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"R CMD INSTALL {name} failed:\n" + (r.stdout + r.stderr)[-3000:])
        shutil.rmtree(tmp, ignore_errors=True)
        done[name] = ident
    return done


def ensure_r(packages, snapshot=R_SNAPSHOT, sources=(), extra_repos=None):
    """Install R packages from a dated CRAN snapshot (Linux binaries from Posit Package Manager, so every package
    and dependency has the version of that day) into r_lib(), and make Rscript subprocesses use that library.
    `sources` lists packages that are not on CRAN, pinned by commit or checksum (_install_pinned_sources).
    `extra_repos` ({name: url}) adds a package repository besides the snapshot (R-INLA's, which is not on CRAN and
    has no dated snapshot; the installed version is recorded).
    Returns the installed versions, for the manifest."""
    import shutil
    if shutil.which("Rscript") is None and in_colab():
        subprocess.run(["apt-get", "install", "-y", "-qq", "r-base"], check=True)
    lib = r_lib()
    lib.mkdir(parents=True, exist_ok=True)
    os.environ["R_LIBS_USER"] = str(lib)
    os.environ["R_LIBS"] = str(lib)
    codename = "jammy"
    try:
        for line in open("/etc/os-release"):
            if line.startswith("VERSION_CODENAME="):
                codename = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    repo = f"https://packagemanager.posit.co/cran/__linux__/{codename}/{snapshot}"
    repos = f'CRAN = "{repo}"' + "".join(f', {k} = "{v}"' for k, v in (extra_repos or {}).items())
    pk = ", ".join(f'"{p}"' for p in packages)
    code = (f'.libPaths(c("{lib}", .libPaths())); '
            f'options(repos = c({repos}), Ncpus = {os.cpu_count() or 1}, HTTPUserAgent = sprintf('
            '"R/%s R (%s)", getRversion(), paste(getRversion(), R.version["platform"], R.version["arch"], '
            'R.version["os"]))); '
            f'need <- setdiff(c({pk}), rownames(installed.packages(lib.loc = "{lib}"))); '
            'if (length(need)) install.packages(need, lib = "' + str(lib) + '"); '
            f'for (p in c({pk})) cat(p, as.character(packageVersion(p, lib.loc = "{lib}")), "\n")')
    t0 = time.time()
    res = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("R package installation failed:\n" + res.stdout[-3000:] + res.stderr[-3000:])
    versions = dict(line.split() for line in res.stdout.strip().splitlines() if len(line.split()) == 2)
    pinned = {}
    if sources:
        opts = (f'.libPaths(c("{lib}", .libPaths())); options(repos = c(CRAN = "{repo}"), '
                f'Ncpus = {os.cpu_count() or 1}, HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(), '
                'paste(getRversion(), R.version["platform"], R.version["arch"], R.version["os"]))); ')
        pinned = _install_pinned_sources(sources, lib, opts)
        for src in sources:
            v = subprocess.run(["Rscript", "-e", f'cat(as.character(packageVersion("{src["package"]}", '
                                f'lib.loc = "{lib}")))'], capture_output=True, text=True).stdout.strip()
            versions[src["package"]] = v
        pk = ", ".join(f'"{p}"' for p in list(packages) + [s_["package"] for s_ in sources])
    load = (f'.libPaths(c("{lib}", .libPaths())); '
            f'for (p in c({pk})) suppressPackageStartupMessages(library(p, character.only = TRUE))')
    chk = subprocess.run(["Rscript", "-e", load], capture_output=True, text=True)
    if chk.returncode != 0 and in_colab():
        # Linux binaries need the system libraries of spatial packages (sf, a dependency of dataRetrieval)
        print("loading failed; installing system libraries:", chk.stderr[-300:])
        subprocess.run(["apt-get", "install", "-y", "-qq", "libgdal-dev", "libgeos-dev", "libproj-dev",
                        "libudunits2-dev"], check=True)
        chk = subprocess.run(["Rscript", "-e", load], capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError("the R packages do not load:\n" + chk.stderr[-3000:])
    rv = subprocess.run(["Rscript", "-e", 'cat(R.version.string)'], capture_output=True, text=True).stdout
    info = {"R": rv.strip(), "snapshot": repo, "packages": versions, "pinned_sources": pinned}
    os.environ["VNB_R_INFO"] = json.dumps(info)
    print(f"{rv.strip()}; packages from {repo} ({time.time() - t0:.0f} s):",
          ", ".join(f"{k} {v}" for k, v in versions.items()))
    return info


def input_checksums(study, smoke=False):
    f = data_dir(study, smoke) / "CHECKSUMS.json"
    return json.loads(f.read_text()) if f.exists() else {}


# ---------------------------------------------------------------- resumable runner

class EnvironmentFault(RuntimeError):
    """A failure of the runtime, not of the method (an R package missing, a shared library not found). It stops the
    session without recording the chunk, so a rerun completes those records; it is never reported as a method
    failure."""


ENV_FAULTS = ("there is no package called", "cannot open shared object", "Rscript: not found",
              "No such file or directory: 'Rscript'")


def check_environment_fault(text):
    """Raise EnvironmentFault if an error message or log shows a runtime fault rather than a method failure."""
    for pat in ENV_FAULTS:
        if pat in (text or ""):
            raise EnvironmentFault(f"runtime fault, not a method failure ({pat}): {text[-400:]}")


def _run_chunk(fn, study, method, items):
    out = []
    for rid, meta, payload in items:
        t0 = time.time()
        row = {"study": study, "method": method, "record_id": rid, **meta}
        try:
            res = fn(payload)
            subs = res.pop("rows", None)
            if subs is None:          # one row per record
                extra = res.pop("extra", None)
                row.update(res)
                row["extra"] = json.dumps(extra, sort_keys=True) if extra else ""
                row["error"] = ""
                rows = [row]
            else:                     # several rows per record (variants of a method, or one row per year)
                rows = []
                for sub in subs:
                    r = dict(row)
                    sub = dict(sub)
                    if "record_suffix" in sub:
                        r["record_id"] = f"{rid}{sub.pop('record_suffix')}"
                    extra = sub.pop("extra", None)
                    r.update(sub)
                    r["extra"] = json.dumps(extra, sort_keys=True) if extra else ""
                    r["error"] = sub.get("error", "")
                    rows.append(r)
        except EnvironmentFault:
            raise
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:500]
            row["extra"] = json.dumps({"traceback": traceback.format_exc()[-2000:]})
            rows = [row]
        sec = round(time.time() - t0, 3)
        for r in rows:
            r["seconds"] = sec
        out.extend(rows)
    return out


def as_dict(extra):
    """A row's `extra` column (JSON text, or empty) as a dict."""
    if isinstance(extra, dict):
        return extra
    return json.loads(extra) if isinstance(extra, str) and extra.strip() else {}


def results_dir(study, method, smoke=False):
    return tree(smoke) / "results" / study / method


def run_records(study, method, items, fn, chunk=10, workers=None, smoke=False, extra_packages=(), shard=0,
                nshard=1):
    """Run fn on every item and write the rows in chunks.

    items: list of (record_id, meta dict, payload); meta holds scenario and trend_true. fn(payload) returns a dict
    of results-format columns (p, estimate, se, lo90, hi90, lo95, hi95, extra). fn must be a module-level function.
    Finished chunks are skipped; the record list must match the one of earlier sessions (plan.json).
    fn may instead return {"rows": [...]}: several rows for the record, each a dict of results-format columns, with
    an optional "record_suffix" added to the record id and an optional "method" (a variant of the method).
    shard, nshard: this session runs the chunks whose number is shard modulo nshard, so that several sessions (for
    example several Colab runtimes) can share one long run; each writes its own chunks and manifest.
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
    todo = [(k, c) for k, c in enumerate(chunks) if k % nshard == shard and
            not (rows_dir / f"chunk_{k:05d}.csv").exists()]
    started = _stamp()
    t0 = time.time()
    workers = workers or os.cpu_count() or 1
    mine = sum(1 for k in range(len(chunks)) if k % nshard == shard)
    print(f"{study} / {method}: {len(items)} records in {len(chunks)} chunks"
          + (f"; shard {shard} of {nshard} has {mine}" if nshard > 1 else "")
          + f"; {mine - len(todo)} done before; running {len(todo)} on {workers} workers", flush=True)
    done = 0
    fault = None
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(_run_chunk, fn, study, method, c): k for k, c in todo}
            for fu in as_completed(futs):
                k = futs[fu]
                try:
                    res = fu.result()
                except Exception as e:      # a runtime fault: stop, keep the finished chunks, record nothing else
                    if fault is None:
                        fault = e
                        print(f"stopping: {type(e).__name__}: {e}", flush=True)
                        for f in futs:
                            f.cancel()
                    continue
                df = pd.DataFrame(res).reindex(columns=COLUMNS)
                tmp = rows_dir / f".chunk_{k:05d}.csv.part"
                df.to_csv(tmp, index=False, float_format="%.17g")
                tmp.replace(rows_dir / f"chunk_{k:05d}.csv")
                done += 1
                if done % max(1, len(todo) // 20) == 0 or done == len(todo):
                    el = time.time() - t0
                    print(f"  {done}/{len(todo)} chunks, {el / 60:.1f} min, about "
                          f"{el / done * (len(todo) - done) / 60:.0f} min to go", flush=True)
    man = {"study": study, "method": method, "kind": "results", "started": started, "ended": _stamp(),
           "chunks_run": done, "chunks_total": len(chunks), "workers": workers, "shard": shard, "nshard": nshard,
           "wall_seconds": round(time.time() - t0, 1), "inputs": input_checksums(study, smoke),
           "stopped_by": f"{type(fault).__name__}: {fault}" if fault else None, **environment(extra_packages)}
    tag = f"_shard{shard:03d}of{nshard}" if nshard > 1 else ""
    (d / f"manifest_{man['started']}{tag}.json").write_text(json.dumps(man, indent=1) + "\n")
    if fault is not None:
        raise fault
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
    """In Colab, save the executed notebook (with its outputs) next to the results. Under the queue, tell the queue
    where, and it writes the executed notebook there when the run ends."""
    if in_queue():
        if method_or_kind == "data":
            d = data_dir(study, smoke)
        elif method_or_kind == "compare":
            d = tree(smoke) / "compare" / study
        else:
            d = results_dir(study, method_or_kind, smoke)
        Path(os.environ["VNB_QUEUE_SAVE"]).write_text(json.dumps({"dir": str(d)}))
        print(f"the queue saves this executed notebook in {d}")
        return d
    if not in_colab() or "google.colab" not in sys.modules:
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
