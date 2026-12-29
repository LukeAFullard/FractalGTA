"""The queue: run notebooks one after another in one runtime (00_queue/run_queue.ipynb in Colab).

Each notebook runs unchanged in its own kernel (nbclient), with its parameter cell set to the queue's REF, SMOKE and
WORKERS. Its executed copy, with every output, is saved where the notebook itself would save it (next to its
results), and the queue writes in the shared folder's queue/ directory:
  log.csv               one line per notebook run: start, end, hours, status, code commit, CPUs, error
  done/<notebook>.json  written when a notebook finished without error; a finished notebook is not run again
A notebook that fails is logged and the queue goes on; its finished chunks are kept, so running the queue again
resumes it. Comparison notebooks are cheap: they run again on every pass, and only once every method notebook of
their study (and of the studies they read) is done, wherever it ran (the merge step of the long runs writes done/
markers too).
"""
import csv
import datetime
import hashlib
import json
import math
import os
import re
import tempfile
import time
import traceback
from pathlib import Path

from . import core, runplan

NB_DIR = Path(__file__).resolve().parent.parent
READS = {"C02": ["W04", "W04C"], "C03": ["W04"]}      # comparison notebooks that also score other studies' rows


def qdir(smoke):
    d = core.tree(smoke) / "queue"
    (d / "done").mkdir(parents=True, exist_ok=True)
    return d


def _marker(smoke, path):
    return qdir(smoke) / "done" / (path.replace("/", "__") + ".json")


def is_done(smoke, path):
    return _marker(smoke, path).exists()


def mark_done(smoke, path, **info):
    _marker(smoke, path).write_text(json.dumps(dict(path=path, **info), indent=1))


def _params(src, ref, smoke, workers, shard, nshard):
    src = re.sub(r'^REF = .*$', f'REF = "{ref}"', src, flags=re.M)
    src = re.sub(r'^SMOKE = .*$', f'SMOKE = {bool(smoke)}', src, flags=re.M)
    src = re.sub(r'^WORKERS = .*$', f'WORKERS = {workers!r}', src, flags=re.M)
    src = re.sub(r'^SHARD, NSHARD = .*$', f'SHARD, NSHARD = {int(shard)}, {int(nshard)}', src, flags=re.M)
    return src


def run_one(path, ref, smoke=False, workers=None, shard=0, nshard=1, timeout=None):
    """Execute one notebook in a fresh kernel. Returns (status, error, executed notebook path)."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    nb = nbformat.read(NB_DIR / path, as_version=4)
    if not nb.cells[1].source.startswith("# Parameters"):
        raise RuntimeError(f"{path}: the second cell is not the parameter cell")
    nb.cells[1].source = _params(nb.cells[1].source, ref, smoke, workers, shard, nshard)
    with tempfile.TemporaryDirectory() as tmp:
        where = Path(tmp) / "save.json"
        os.environ["VNB_QUEUE_SAVE"] = str(where)
        status, err = "ok", ""
        try:
            NotebookClient(nb, timeout=timeout, kernel_name=os.environ.get("VNB_KERNEL", "python3"),
                           resources={"metadata": {"path": str((NB_DIR / path).parent)}}).execute()
        except CellExecutionError as e:
            status, err = "failed", str(e).strip().splitlines()[-1][:500] if str(e).strip() else repr(e)
        except Exception as e:                          # kernel died, timeout
            status, err = "failed", f"{type(e).__name__}: {e}"[:500]
        finally:
            os.environ.pop("VNB_QUEUE_SAVE", None)
        d = Path(json.loads(where.read_text())["dir"]) if where.exists() else qdir(smoke) / "executed"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"_shard{shard:03d}of{nshard}" if nshard > 1 else ""
    out = d / f"executed_{core._stamp()}{tag}_{'ok' if status == 'ok' else 'FAILED'}.ipynb"
    nbformat.write(nb, out)
    return status, err, out


def _log(smoke, row):
    f = qdir(smoke) / "log.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _waiting(smoke, row, rows_all):
    """For a comparison notebook: the method notebooks, wherever they run, that are not done yet among those of its
    study and of the studies it reads."""
    study = row["study"].replace("_new_methods", "")
    studies = {study, *READS.get(study, [])}
    return [r["path"] for r in rows_all if r["study"] in studies and not r["path"].startswith(("01_data/", "90_compare/"))
            and not is_done(smoke, r["path"])]


def run(ref, where="colab", smoke=False, workers=None, only=None, stop_after_hours=None):
    """Run every notebook of the plan marked `where` (one place or several), in the plan's order. only: path prefixes to restrict to.
    stop_after_hours: start no new notebook after this many hours (a runtime's limit is near).
    Archives of Actions runs waiting in the shared folder's incoming/ are checked and merged first."""
    merge_incoming(smoke)
    rows_all = runplan.plan()
    where = (where,) if isinstance(where, str) else tuple(where)
    rows = [r for r in rows_all if r["where"] in where and (not only or r["path"].startswith(tuple(only)))]
    env = core.environment()
    t_start = time.time()
    summary = []
    print(f"queue: {len(rows)} notebooks ({' + '.join(where)}); code {env['git_commit'][:12]}; {env['cpu_count']} CPUs; "
          f"shared folder {core.tree(smoke)}", flush=True)
    for r in rows:
        path = r["path"]
        compare = path.startswith("90_compare/")
        if not compare and is_done(smoke, path):
            summary.append((path, "done before"))
            continue
        base = (r["study"] or "").replace("_new_methods", "")
        absent = [st for st in runplan.data_needs(base) if st in runplan.INPUTS_STUDIES and "actions" not in where
                  and not (core.data_dir(st, smoke) / "CHECKSUMS.json").exists()]
        if absent and not path.startswith("01_data/"):
            summary.append((path, f"waiting for the inputs of {'+'.join(absent)} (the Actions inputs run)"))
            continue
        if compare:
            need = _waiting(smoke, r, rows_all)
            if need:
                summary.append((path, f"waiting for {len(need)} notebooks"))
                continue
        if stop_after_hours and (time.time() - t_start) / 3600 > stop_after_hours:
            summary.append((path, "not started (time limit)"))
            continue
        t0 = time.time()
        began = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        print(f"\n[{r['order']}] {path} ...", flush=True)
        try:
            status, err, out = run_one(path, ref, smoke, workers)
        except Exception:
            status, err, out = "failed", traceback.format_exc(limit=2)[-500:], ""
        hours = (time.time() - t0) / 3600
        print(f"    {status} in {hours * 60:.1f} min{(': ' + err) if err else ''}", flush=True)
        _log(smoke, dict(path=path, start=began, end=datetime.datetime.now(datetime.timezone.utc)
                         .isoformat(timespec="seconds"), hours=round(hours, 4), status=status,
                         commit=env["git_commit"], cpus=env["cpu_count"], executed=str(out), error=err))
        if status == "ok" and not compare:
            mark_done(smoke, path, commit=env["git_commit"], hours=hours, where=where, executed=str(out))
        summary.append((path, f"{status} ({hours * 60:.1f} min)"))
    print("\nqueue summary:")
    for path, s in summary:
        print(f"  {s:28s} {path}")
    return summary


# ---------------------------------------------------------------- the long runs on GitHub Actions

ARCHIVE_INFO = "ACTIONS_RUN.json"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _same_rows(data, path):
    """Two copies of a chunk hold the same results: equal bytes, or equal in every column but the run time."""
    import io
    import pandas as pd
    if hashlib.sha256(data).hexdigest() == _sha(path):
        return True
    a = pd.read_csv(io.BytesIO(data), keep_default_na=False, dtype=str)
    b = pd.read_csv(path, keep_default_na=False, dtype=str)
    return list(a.columns) == list(b.columns) and a.drop(columns="seconds", errors="ignore").equals(
        b.drop(columns="seconds", errors="ignore"))


def _data_studies(paths):
    return [runplan.study_kind(p)[0] for p in paths]


INPUTS_INFO = "INPUTS.json"


def actions_data(ref, path, smoke=False):
    """On the runner: run the data notebooks that `path` needs (raises if one fails), and write INPUTS.json: the
    record that lets the Colab queue import these inputs (vnb/runplan.py, INPUTS_RUN)."""
    nbs = runplan.actions_matrix(path)["data"]
    for nb in nbs:
        print(f"data notebook {nb}", flush=True)
        status, err, out = run_one(nb, ref, smoke)
        print(f"    {status}{(': ' + err) if err else ''}  ({out})", flush=True)
        if status != "ok":
            raise SystemExit(f"{nb} failed: {err}")
    studies = _data_studies(nbs)
    info = dict(kind="inputs", notebooks=nbs, studies=studies, smoke=bool(smoke), ref=ref,
                commit=core.environment()["git_commit"], made=core._stamp(),
                run_url=os.environ.get("VNB_RUN_URL", ""),
                checksums={st: core.input_checksums(st, smoke) for st in studies})
    core.root().mkdir(parents=True, exist_ok=True)
    (core.root() / INPUTS_INFO).write_text(json.dumps(info, indent=1))


def actions_shard(ref, path, shard, nshard, smoke=False):
    """On the runner: one shard of the method notebook. A failure is reported in the shard's status file and the
    job still uploads the chunks it finished; the collect job decides whether the run is complete."""
    m = runplan.actions_matrix(path)
    t0 = time.time()
    try:
        status, err, out = run_one(path, ref, smoke, workers=None, shard=shard, nshard=nshard)
    except Exception:
        status, err, out = "failed", traceback.format_exc(limit=2)[-500:], ""
    d = core.results_dir(m["study"], m["kind"], smoke)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"shard_{shard:03d}_status.json").write_text(json.dumps(
        dict(shard=shard, nshard=nshard, status=status, error=err, hours=round((time.time() - t0) / 3600, 3),
             executed=Path(out).name if out else "", **{k: core.environment()[k] for k in ("git_commit",
                                                                                         "cpu_count")}), indent=1))
    print(f"shard {shard} of {nshard}: {status}{(': ' + err) if err else ''}", flush=True)


def actions_collect(ref, path, parts, out_dir, smoke=False, run_url=""):
    """On the runner: merge the shard folders into one archive folder (uploaded as one artifact, which GitHub
    serves as a zip file), after checking that they are parts of one run. `parts` are folders laid out like the
    shared folder (a resumed run's shards hold the earlier run's chunks too)."""
    import shutil
    m = runplan.actions_matrix(path)
    rel = Path("results") / m["study"] / m["kind"]
    if smoke:
        rel = Path("smoke") / rel
    plans, chunks, other, problems = set(), {}, {}, []
    for part in parts:
        d = Path(part) / rel
        if not d.exists():
            problems.append(f"{part}: no results folder")
            continue
        if (d / "plan.json").exists():
            plans.add((d / "plan.json").read_text())
        for f in sorted((d / "rows").glob("chunk_*.csv")):
            h = _sha(f)
            if f.name in chunks and chunks[f.name][0] != h and not _same_rows(f.read_bytes(), chunks[f.name][1]):
                raise SystemExit(f"{f.name} differs between two parts: the parts are not one run")
            chunks.setdefault(f.name, (h, f))
        for f in d.iterdir():
            if f.is_file() and f.name != "plan.json":
                other.setdefault(f.name, f)
    if len(plans) != 1:
        raise SystemExit(f"expected one plan.json across the parts, found {len(plans)}")
    plan = json.loads(plans.pop())
    expect = {f"chunk_{k:05d}.csv" for k in range(math.ceil(plan["n"] / plan["chunk"]))}
    extra = set(chunks) - expect
    if extra:
        raise SystemExit(f"chunks outside the plan: {sorted(extra)[:5]}")
    missing = sorted(expect - set(chunks))
    shard_status = [json.loads(f.read_text()) for n_, f in sorted(other.items()) if n_.startswith("shard_")]
    data = {}
    for st in _data_studies(m["data"]):
        cf = None
        for part in parts:
            c = Path(part) / ("smoke" if smoke else "") / "data" / st / "CHECKSUMS.json"
            if c.exists():
                cf = c
                break
        if cf is None:
            raise SystemExit(f"no CHECKSUMS.json of the {st} inputs among the parts")
        data[st] = json.loads(cf.read_text())
    commits = {s_["git_commit"] for s_ in shard_status}
    info = dict(notebook=path, study=m["study"], method=m["kind"], ref=ref, commits=sorted(commits),
                smoke=bool(smoke), run_url=run_url, plan=plan, chunks_expected=len(expect),
                chunks_present=len(expect) - len(missing), complete=not missing, missing=missing[:50],
                shards=shard_status, data_checksums=data, made=core._stamp())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def put(src, name):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / name)
    (out / ARCHIVE_INFO).write_text(json.dumps(info, indent=1))
    (out / "results").mkdir(exist_ok=True)
    (out / "results" / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    for name, (_, f) in sorted(chunks.items()):
        put(f, f"results/rows/{name}")
    for name, f in sorted(other.items()):
        put(f, f"results/{name}")
    for st in data:
        for part in parts:
            d = Path(part) / ("smoke" if smoke else "") / "data" / st
            for f in sorted(d.glob("executed_*.ipynb")):
                put(f, f"actions_data/{st}/{f.name}")
    print(f"{out_dir}: {len(chunks)} of {len(expect)} chunks; complete: {not missing}; commits {sorted(commits)}")
    if missing:
        print(f"missing chunks: {missing[:20]}{' ...' if len(missing) > 20 else ''}. Run the workflow again with "
              "resume_run set to this run's id: the finished chunks are kept.")
    return info


class _Archive:
    """An archive as GitHub serves it (a zip file) or unpacked (a folder)."""

    def __init__(self, path):
        import zipfile
        self.path = Path(path)
        self.z = None if self.path.is_dir() else zipfile.ZipFile(self.path)

    def names(self):
        if self.z is not None:
            return [n for n in self.z.namelist() if not n.endswith("/")]
        return [str(f.relative_to(self.path)) for f in sorted(self.path.rglob("*")) if f.is_file()]

    def read(self, name):
        return self.z.read(name) if self.z is not None else (self.path / name).read_bytes()

    def close(self):
        if self.z is not None:
            self.z.close()


def _incoming(smoke):
    d = core.tree(smoke) / "incoming"
    (d / "merged").mkdir(parents=True, exist_ok=True)
    return d


def merge_incoming(smoke=False, allow_other_commit=False):
    """Check and merge the archives of Actions runs that wait in the shared folder's incoming/ (each downloaded
    from its run's page as a zip file). An archive is merged only if it was made by the code the queue runs, the
    runner's inputs have the checksums of the shared folder's inputs (the runner rebuilt the same data), its plan
    matches any rows already in the shared folder, and no chunk it holds differs from one already there. Nothing is
    copied unless every check passes. A complete archive marks its notebook done. An archive whose data notebooks
    have not run here yet waits."""
    import shutil
    inc = _incoming(smoke)
    commit = core.environment()["git_commit"]
    for zf in sorted(p for p in inc.iterdir() if p.suffix == ".zip" or (p.is_dir() and p.name != "merged")):
        arc = _Archive(zf)
        try:
            names = arc.names()
            if ARCHIVE_INFO not in names and INPUTS_INFO not in names:
                print(f"{zf.name}: not an archive of an Actions run (no {ARCHIVE_INFO} or {INPUTS_INFO}); left "
                      "in place")
                continue
            if INPUTS_INFO in names:
                _merge_inputs(arc, names, zf, smoke, commit, allow_other_commit, inc)
                continue
            info = json.loads(arc.read(ARCHIVE_INFO))
            tag = f"{zf.name} ({info['notebook']})"
            if info["smoke"] != bool(smoke):
                print(f"{tag}: smoke={info['smoke']}, the queue runs smoke={bool(smoke)}; left in place")
                continue
            if info["commits"] != [commit] and not allow_other_commit:
                print(f"{tag}: made by code {info['commits']}, the queue runs {commit}; not merged. Run the workflow "
                      "with the queue's REF, or pass allow_other_commit=True (and say so in the write-up)")
                continue
            wait = [st for st in info["data_checksums"] if not (core.data_dir(st, smoke) / "CHECKSUMS.json").exists()]
            if wait:
                print(f"{tag}: waits for the data notebooks of {wait} to run here")
                continue
            bad = [st for st, c in info["data_checksums"].items()
                   if json.loads((core.data_dir(st, smoke) / "CHECKSUMS.json").read_text()) != c]
            if bad:
                print(f"{tag}: the runner's inputs of {bad} differ from the shared folder's; not merged")
                continue
            d = core.results_dir(info["study"], info["method"], smoke)
            if (d / "plan.json").exists() and json.loads((d / "plan.json").read_text()) != info["plan"]:
                print(f"{tag}: its plan differs from the rows already in {d}; not merged")
                continue
            rows = [n for n in names if n.startswith("results/rows/")]
            clash = [n for n in rows if (d / n[8:]).exists() and not _same_rows(arc.read(n), d / n[8:])]
            if clash:
                print(f"{tag}: {len(clash)} chunks differ from those already in {d}; not merged")
                continue
            added = 0
            for n in names:
                if n.startswith("results/"):
                    target = d / n[8:]
                elif n.startswith("actions_data/"):
                    target = d / n
                else:
                    continue
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(arc.read(n))
                    added += n in rows
            run_id = (info.get("run_url") or "").rstrip("/").split("/")[-1] or info["made"]
            (d / f"actions_run_{run_id}.json").write_text(json.dumps(info, indent=1))
        finally:
            arc.close()
        if info["complete"]:
            mark_done(smoke, info["notebook"], commit=commit, where="actions", run_url=info.get("run_url", ""),
                      hours=sum(s_.get("hours", 0) for s_ in info["shards"]), archive=zf.name)
        print(f"{tag}: merged {added} new chunks into {d}; {info['chunks_present']} of {info['chunks_expected']} "
              f"chunks{'; done' if info['complete'] else '; incomplete: rerun the workflow with resume_run'}")
        shutil.move(str(zf), str(inc / "merged" / f"{core._stamp()}_{zf.name}"))


def _merge_inputs(arc, names, zf, smoke, commit, allow_other_commit, inc):
    """Import the inputs that the Actions inputs run built (W04, W04C, C02), so that the queue's notebooks and
    the long runs on Actions use the same files. A study whose inputs are already in the shared folder must have
    exactly these checksums; nothing is copied unless every study passes."""
    import shutil
    info = json.loads(arc.read(INPUTS_INFO))
    tag = f"{zf.name} (inputs of {', '.join(info['studies'])})"
    if info["smoke"] != bool(smoke):
        print(f"{tag}: smoke={info['smoke']}, the queue runs smoke={bool(smoke)}; left in place")
        return
    if info["commit"] != commit and not allow_other_commit:
        print(f"{tag}: built by code {info['commit']}, the queue runs {commit}; not imported")
        return
    pre = ("smoke/" if smoke else "") + "data/"
    for st in info["studies"]:
        f = core.data_dir(st, smoke) / "CHECKSUMS.json"
        if f.exists() and json.loads(f.read_text()) != info["checksums"][st]:
            print(f"{tag}: the shared folder already holds {st} inputs with other checksums ({f.parent}); not "
                  "imported. Those inputs were built elsewhere: move that folder aside and run the queue again")
            return
        files = {n[len(pre) + len(st) + 1:] for n in names if n.startswith(f"{pre}{st}/")}
        if not set(info["checksums"][st]) <= files:
            print(f"{tag}: the archive lacks some {st} input files; not imported")
            return
        for name, h in info["checksums"][st].items():
            if hashlib.sha256(arc.read(f"{pre}{st}/{name}")).hexdigest() != h:
                print(f"{tag}: {st}/{name} does not have the checksum the inputs run recorded; not imported")
                return
    for st in info["studies"]:
        d = core.data_dir(st, smoke)
        for n in names:
            if n.startswith(f"{pre}{st}/"):
                target = d / n[len(pre) + len(st) + 1:]
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(arc.read(n))
        (d / f"inputs_run_{info['made']}.json").write_text(json.dumps(info, indent=1))
    for nb in info["notebooks"]:
        mark_done(smoke, nb, commit=info["commit"], where="actions (inputs run)", run_url=info.get("run_url", ""),
                  archive=zf.name)
    print(f"{tag}: imported into {core.tree(smoke) / 'data'}")
    arc.close()
    shutil.move(str(zf), str(inc / "merged" / f"{core._stamp()}_{zf.name}"))


def unpack_archive(zf, smoke=False):
    """Lay an archive's rows out in the shared folder (VNB_ROOT) as they were, so a rerun of the workflow resumes:
    run_records skips the chunks that are there."""
    arc = _Archive(zf)
    info = json.loads(arc.read(ARCHIVE_INFO))
    d = core.results_dir(info["study"], info["method"], smoke)
    for n in arc.names():
        if n.startswith("results/"):
            (d / n[8:]).parent.mkdir(parents=True, exist_ok=True)
            (d / n[8:]).write_bytes(arc.read(n))
    arc.close()
    print(f"{zf}: {info['chunks_present']} of {info['chunks_expected']} chunks laid out in {d}")


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m vnb.runqueue")
    ap.add_argument("what", choices=["data", "shard", "collect", "unpack", "colab"])
    ap.add_argument("--archive")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--notebook")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--parts", nargs="*", default=[])
    ap.add_argument("--out")
    ap.add_argument("--run-url", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "data":
        actions_data(a.ref, a.notebook, a.smoke)
    elif a.what == "shard":
        actions_shard(a.ref, a.notebook, a.shard, a.nshard, a.smoke)
    elif a.what == "collect":
        actions_collect(a.ref, a.notebook, a.parts, a.out, a.smoke, a.run_url)
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            info = json.loads((Path(a.out) / ARCHIVE_INFO).read_text())
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
                fh.write(f"### {info['notebook']}\n\n{info['chunks_present']} of {info['chunks_expected']} chunks; "
                         f"complete: **{info['complete']}**; code {', '.join(info['commits'])}\n\n"
                         + ("Download the `result-...` artifact below and put the zip file, as it is, in "
                            "`MyDrive/FractalGTA_validation/incoming/`; the Colab queue checks and merges it.\n"
                            if info["complete"] else "Run the workflow again with `resume_run` set to this run's id."
                            "\n"))
    elif a.what == "unpack":
        unpack_archive(a.archive, a.smoke)
    else:
        run(a.ref, "colab", a.smoke)


if __name__ == "__main__":
    import sys
    _main(sys.argv[1:])
