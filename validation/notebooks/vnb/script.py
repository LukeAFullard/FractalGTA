"""Studies that rerun an original validation script unchanged (PROTOCOL.md).

Most studies are one script, or a few, that print the committed output file (and sometimes write a committed rows
file). Their notebooks do not re-implement anything: they copy the repository's `validation/` folder to the
runtime's local disk, run the documented command lines there, and keep what the scripts print and
write. The study registry (`script_studies.py`) gives, for each method notebook, the command lines exactly as
documented (from the script's docstring, validation/README.md and the header of the committed output), the smoke
test's smaller arguments, and the files to compare with the committed ones.

Resuming: every script that has a cache (`CACHE=DIR`) or an output directory (`run OUT_DIR`) gets one in the shared
folder, so a runtime that disconnects resumes where it stopped; a command that finished is not run again.

Placeholders in command lines: {V} the copied validation folder, {out} the method's output directory in the shared
folder, {data} the unpacked inputs of the study's data notebook, {workers} the number of processes.
"""
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from . import core
from .script_studies import STUDIES, DATA


def _spec(study, method):
    return STUDIES[study]["methods"][method]


def out_dir(study, method, smoke=False):
    return core.results_dir(study, method, smoke)


def _copy_validation(dest):
    src = core.REPO / "validation"
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("notebooks", "figures", "__pycache__", "*.pyc"))
    return dest


def _subst(x, ctx):
    return x.format(**ctx) if isinstance(x, str) else x


# ---------------------------------------------------------------- data notebooks

def _restore_copy(c, data):
    """A saved copy of a source whose server may be down: an optional zip anywhere under sources/ of the shared folder.
    Used only if its SHA-256 is the recorded one; the scripts then find these files and do not ask the server. The use
    is printed (kept in the executed notebook) and written to the frozen inputs (c["note"])."""
    zips = sorted((core.root() / "sources").rglob(c["pattern"]))
    if not zips:
        print(f"no saved copy of {c['what']} in sources/: it is downloaded from its server", flush=True)
        return
    good = [z for z in zips if hashlib.sha256(z.read_bytes()).hexdigest() == c["sha256"]]
    if not good:
        raise ValueError(f"{zips[0]} is not the recorded copy of {c['what']} (SHA-256 differs): upload it again")
    dest = data / c["dest"]
    with zipfile.ZipFile(good[0]) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        z.extractall(dest)
    text = f"{c['what']}: {len(names)} files from the saved copy {good[0].name} (downloaded {c['date']}, SHA-256 {c['sha256']}), not from the server"
    (data / c["note"]).write_text(text + "\n")
    print(text, flush=True)


def build_inputs(study, smoke=False, workers=None):
    """Run the data source's fetch commands and freeze the files they wrote (pack_files tables)."""
    spec = [d for d in DATA.values() if d["study"] == study][0]          # the data source this study owns
    work = core.work_dir(study, "data", smoke, fresh=False)        # downloads are kept between sessions
    V = work / "validation"
    if V.exists():
        shutil.rmtree(V)
    _copy_validation(V)
    data = work / "data"
    data.mkdir(exist_ok=True)
    for name, d in spec.get("from_drive", {}).items():               # inputs the user put in the shared folder
        src = core.root() / d
        if not src.exists():
            raise FileNotFoundError(f"{src}: {spec['from_drive_help']}")
        (data / name).mkdir(parents=True, exist_ok=True)
        for f in sorted(src.rglob("*")):
            if f.is_file():
                g = data / name / f.relative_to(src)
                g.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, g)
    for c in spec.get("saved_copies", []):
        _restore_copy(c, data)
    ctx = dict(V=str(V), data=str(data), workers=str(workers or os.cpu_count() or 1), out=str(data),
               results=str(core.tree(smoke) / "results"))
    for i, c in enumerate(spec["commands"]):
        _run_command(c, ctx, smoke, work / "logs", f"data_{i}")
    frames = {}
    for name, patterns in spec["freeze"].items():
        files = [f for p in patterns for f in sorted(data.glob(p)) if f.is_file()]
        if smoke and spec.get("smoke_keep"):
            files = [f for f in files if re.search(spec["smoke_keep"], f.name)] or files
        frames[name] = core.pack_files(data, files)
        print(f"{name}: {len(files)} files")
    return frames


def _unpack_data(study, smoke, dest):
    keys = STUDIES[study].get("data")
    if not keys:
        return None
    for key in [keys] if isinstance(keys, str) else keys:
        owner = DATA[key]["study"]
        for name in DATA[key]["freeze"]:
            try:
                df = core.read_input(owner, name, smoke, dtype=str)
            except FileNotFoundError as e:
                raise FileNotFoundError(f"inputs of {owner} not found: run its data notebook first ({e})") from None
            core.unpack_files(df, dest)
    return dest


# ---------------------------------------------------------------- method notebooks

def _run_command(c, ctx, smoke, logdir, tag):
    """One command line: python -I script args, its stdout to a file if asked. Returns seconds."""
    logdir.mkdir(parents=True, exist_ok=True)
    if "echo" in c:                                      # a header line of the committed output, kept as written
        return 0.0
    if "inputs" in c:                                    # another study's frozen inputs, unpacked where needed
        dest = Path(_subst(c["dest"], ctx))
        for name in c["names"]:
            core.unpack_files(core.read_input(c["inputs"], name, smoke, dtype=str), dest)
        print(f"$ unpack {c['inputs']} inputs {', '.join(c['names'])} -> {dest}", flush=True)
        return 0.0
    if "parallel" in c:                                  # several copies at once (they share one resumable output)
        t0 = time.time()
        if smoke and c.get("smoke") == "import":
            return _run_command({k: v for k, v in c.items() if k != "parallel"} | {"args": c["parallel"][0]},
                                ctx, smoke, logdir, tag)
        import threading
        errs = []

        def one(j, a):
            try:
                _run_command({k: v for k, v in c.items() if k != "parallel"} | {"args": a}, ctx, smoke, logdir,
                             f"{tag}_{j}")
            except Exception as e:                       # noqa: BLE001
                errs.append(e)
        th = [threading.Thread(target=one, args=(j, a)) for j, a in enumerate(c["parallel"])]
        for x in th:
            x.start()
        for x in th:
            x.join()
        if errs:
            raise errs[0]
        return time.time() - t0
    args = c.get("smoke_args") if smoke and c.get("smoke_args") is not None else c["args"]
    args = [_subst(a, ctx) for a in args]
    if "code" in c:                                     # a short driver that calls the original functions
        args = ["-c"] + args
    if smoke and c.get("smoke") == "skip_if_missing" and not Path(args[1]).exists():
        print(f"(smoke test: skipped; {args[1]} comes from another study's full run)")
        return 0.0
    script = Path(ctx["V"]) / args[0]
    # -E -s: no PYTHON* variables and no user site-packages; unlike -I, the script's own folder stays on sys.path,
    # as in the documented runs (several scripts import their neighbours). Downloaded data never sit in that folder.
    cmd = [sys.executable, "-E", "-s", str(script), *args[1:]]
    if "code" in c:
        cmd = [sys.executable, "-E", "-s", "-c", c["code"], *args[1:]]
    if c.get("rscript"):                           # an original R script
        cmd = ["Rscript", str(script), *args[1:]]
    if smoke and c.get("smoke") == "import":     # no smaller setting exists: the smoke test only imports the script
        cmd = [sys.executable, "-E", "-s", "-c", "import importlib.util as u, os, sys; p = sys.argv[1]; "
               "sys.argv = [p]; sys.path.insert(0, os.path.dirname(p)); "
               "s = u.spec_from_file_location('m', p); s.loader.exec_module(u.module_from_spec(s)); "
               "print('imported', p)", str(script)]
        if c.get("rscript"):                     # an R script: parsed, not run
            cmd = ["Rscript", "-e", "f <- commandArgs(TRUE)[1]; invisible(parse(file = f)); cat('parsed', f, '\\n')",
                   str(script)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NWORK=ctx["workers"], NPROC=ctx["workers"])
    if c.get("cache"):
        env["CACHE"] = str(Path(ctx["out"]) / "cache")
    for k, v in c.get("env", {}).items():
        env[k] = _subst(v, ctx)
    if smoke:
        env.update(ctx.get("smoke_env", {}))
    print("$ " + " ".join(f"{k}={env[k]}" for k in c.get("env", {})) + (" " if c.get("env") else "")
          + ("Rscript " if c.get("rscript") else "python ") + " ".join([args[0], *args[1:]])
          + ("   (smoke test: import only)" if smoke and c.get("smoke") == "import" else ""), flush=True)
    t0 = time.time()
    err = logdir / f"{tag}.err"
    stdout = logdir / f"{tag}.out"
    with open(stdout, "w") as fo, open(err, "w") as fe:
        p = subprocess.run(cmd, cwd=str(Path(ctx["V"]).parent), env=env, stdout=fo, stderr=fe)
    sec = time.time() - t0
    text = err.read_text(errors="replace")
    core.check_environment_fault(text)
    if p.returncode != 0:
        raise RuntimeError(f"{args[0]} exited with {p.returncode}:\n{text[-3000:]}")
    return sec


def _pip(reqs):
    """Pinned Python packages a script needs beyond the package's own (e.g. mannks==0.8.0)."""
    import importlib.metadata as md
    for r in reqs:
        name, ver = r.split("==")
        try:
            if md.version(name) == ver:
                continue
        except md.PackageNotFoundError:
            pass
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", r], check=True)
        print(f"installed {r}")


def run(study, method, smoke=False, workers=None):
    """Run a method notebook's command lines in order; finished ones are skipped (shared-folder markers)."""
    spec = _spec(study, method)
    _pip(spec.get("pip", []))
    if spec.get("r"):                                  # R packages from the dated CRAN snapshot (core.ensure_r)
        core.ensure_r(spec["r"], sources=spec.get("r_sources", ()))
    out = out_dir(study, method, smoke)
    (out / "done").mkdir(parents=True, exist_ok=True)
    work = core.work_dir(study, method, smoke)
    V = _copy_validation(work / "validation")
    data = _unpack_data(study, smoke, work / "data")
    workers = workers or os.cpu_count() or 1
    ctx = dict(V=str(V), out=str(out), data=str(data or ""), workers=str(workers),
               results=str(core.tree(smoke) / "results"), smoke_env=STUDIES[study].get("smoke_env", {}))
    log = []
    for i, c in enumerate(spec["commands"]):
        key = hashlib.sha256(json.dumps([c, smoke], sort_keys=True).encode()).hexdigest()[:12]
        mark = out / "done" / f"{i:02d}_{key}"
        target = out / c["stdout"] if c.get("stdout") else None
        if mark.exists():
            print(f"[{i}] done in an earlier session: {c.get('args', c.get('echo', c.get('inputs')))}")
            continue
        if "echo" in c:
            sec = 0.0
            text = c["echo"] + "\n"
        else:
            sec = _run_command(c, ctx, smoke, work / "logs", f"{i:02d}")
            lf = work / "logs" / f"{i:02d}.out"
            text = lf.read_text() if lf.exists() else ""
        if target is not None:                       # the first command writing a file creates it, later ones append
            target.parent.mkdir(parents=True, exist_ok=True)
            first = next(j for j, d in enumerate(spec["commands"]) if d.get("stdout") == c["stdout"]) == i
            with open(target, "w" if first else "a") as fh:
                fh.write(text)
        elif text.strip():
            (out / "logs").mkdir(exist_ok=True)
            (out / "logs" / f"{i:02d}.out").write_text(text)
        for rel in spec.get("files", []):                # files the scripts write into validation/
            f = V / rel
            if f.exists():
                g = out / "files" / rel
                g.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, g)
        mark.write_text(json.dumps(dict(seconds=round(sec, 1), finished=core._stamp())))
        log.append(dict(command=c, seconds=round(sec, 1)))
        print(f"[{i}] finished in {sec / 60:.1f} min", flush=True)
    man = dict(study=study, method=method, smoke=smoke, workers=workers, commands=spec["commands"], ran=log,
               **core.environment())
    (out / f"manifest_{core._stamp()}.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
    outputs = [c["stdout"] for c in spec["commands"] if c.get("stdout")]
    for o in dict.fromkeys(outputs):
        f = out / o
        if f.exists():
            print(f"\n----- {o} -----")
            print(f.read_text()[-4000:])
    return out


# ---------------------------------------------------------------- comparison

NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?%?")


def _numbers(line):
    return [float(m.rstrip("%")) for m in NUM.findall(line)]


def compare_text(new, old):
    """Line-by-line agreement of a rerun output with the committed one: identical lines, and for lines that differ
    only in their numbers, the largest absolute difference of those numbers."""
    a, b = new.splitlines(), old.splitlines()
    sm = difflib.SequenceMatcher(None, b, a, autojunk=False)
    same = sum(blk.size for blk in sm.get_matching_blocks())
    worst, numeric_only, other = 0.0, 0, 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            other += max(i2 - i1, j2 - j1) if tag != "equal" else 0
            continue
        for x, y in zip(b[i1:i2], a[j1:j2]):
            if NUM.sub("#", x) == NUM.sub("#", y):
                nx, ny = _numbers(x), _numbers(y)
                numeric_only += 1
                worst = max(worst, max((abs(p - q) for p, q in zip(nx, ny)), default=0.0))
            else:
                other += 1
        other += abs((i2 - i1) - (j2 - j1))
    return dict(committed_lines=len(b), rerun_lines=len(a), identical_lines=same,
                lines_differing_only_in_numbers=numeric_only, largest_number_difference=worst,
                other_differing_lines=other)


def report(study, smoke=False):
    st = STUDIES[study]
    dest = core.tree(smoke) / "compare" / study
    dest.mkdir(parents=True, exist_ok=True)
    summary = []
    for method, spec in st["methods"].items():
        out = out_dir(study, method, smoke)
        for rerun_rel, committed_rel in spec.get("compare", {}).items():
            f = out / rerun_rel
            g = core.REPO / "validation" / committed_rel
            print("=" * 100 + f"\n{method}: {rerun_rel}  against  validation/{committed_rel}\n" + "=" * 100)
            if not f.exists():
                print("not run yet")
                summary.append(dict(method=method, file=committed_rel, status="not run yet"))
                continue
            new, old = f.read_text(), g.read_text()
            c = compare_text(new, old)
            shutil.copy2(f, dest / Path(committed_rel).name)
            print(json.dumps(c, indent=1))
            if committed_rel.endswith(".txt"):
                d = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "committed", "rerun",
                                              lineterm="", n=0))
                print(f"--- {len(d)} diff lines" + (":" if d else ""))
                print("\n".join(d[:150]))
            summary.append(dict(method=method, file=committed_rel, status="compared", **c))
    import pandas as pd
    S = pd.DataFrame(summary)
    S.to_csv(dest / "summary.csv", index=False)
    print("\n" + S.to_string(index=False))
    notes = st.get("notes")
    if notes:
        print("\nNotes: " + notes)
    if smoke:
        print("\nSMOKE TEST: the smoke arguments run a few records, so the numbers cannot match the committed output; "
              "this checks that every command runs and that its output has the committed layout.")
