"""Study C01, new estimators of beta (NEW_METHODS_PROTOCOL.md, amendment 17): E7 Pioran and E8 PSRESP on study 1's
design S2 (validation/competitors/beta_estimators.py): the real sample days of the 120 head-to-head templates, daily
1/f^beta noise with beta 0.25 .. 1.5 and a nugget of 0, 25 or 50% of the variance, one draw per template and cell
(2,160 series), regenerated with the script's own generator and seeds. E1-E5 are study 1's documented rows
(study1_s2_rows.csv, study1_e5_rows.csv, study1_s2_e3.csv); study 1's verdict is re-applied with E7 among the
competitors. E8 is written here and not gated, so it is reported and kept out of the verdict.

  pioran   E7: Pioran 1.2.0 (Julia), the model, priors and sampler of the authors' example script
           (vnb/jl/pioran_fit.jl; one change, the prior of alpha_1, amendment 17); beta = posterior median of alpha_1
  psresp   E8: PSRESP written here (vnb/psresp.py)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import core

COMP = core.REPO / "validation" / "competitors"
if str(COMP) not in sys.path:
    sys.path.insert(0, str(COMP))

STUDY = "C01"
METHODS = ["pioran", "psresp"]
SMOKE_TEMPLATES = 2
JL_DIR = Path(__file__).resolve().parent / "jl"
JULIA_URL = "https://julialang-s3.julialang.org/bin/linux/x64/1.11/julia-1.11.9-linux-x86_64.tar.gz"
JULIA_SHA256 = "b36363356d7a05eaf8b7b9e7a91c710f6bd3d2940be4d4e6d14b9a9f2927de35"


# ------------------------------------------------------------------------------------------------ series
def _h2h(smoke):
    """W04's template records (sample days), unpacked once per session."""
    d = core.work_dir(STUDY, "h2h", smoke, fresh=False)
    if not (d / "DONE").exists():
        core.unpack_files(core.read_input("W04", "w_records", smoke, dtype=str), d)
        (d / "DONE").write_text("unpacked")
    hits = sorted(d.rglob("templates.csv"))
    if not hits:
        raise FileNotFoundError(f"templates.csv not found in W04's inputs under {d}: run W04's data notebook first")
    return hits[0].parent


def _days(w):
    import beta_estimators as be
    if not be.S2_DAYS:
        be.template_days(Path(w))
    return be


def series(w, key):
    be = _days(w)
    return be._series("s2", key)


def load_items(method, smoke=False):
    be = _days(_h2h(smoke))
    tids = sorted(be.S2_DAYS)[:SMOKE_TEMPLATES] if smoke else sorted(be.S2_DAYS)
    w = str(_h2h(smoke))
    items = []
    for tid in tids:
        for b in be.S2_BETAS:
            for nu in be.S2_NUGGETS:
                key = f"s2_{tid}_{b}_{nu}"
                items.append((key, dict(scenario=f"beta {b}, nugget {nu}", trend_true=float(b)),
                              dict(key=key, w=w, method=method)))
    return items


# ------------------------------------------------------------------------------------------------ Julia
def julia_env():
    """Julia 1.11.9 (checksum checked) and the pinned environment of vnb/jl (Project.toml + Manifest.toml)."""
    base = core.work_dir(STUDY, "julia", False, fresh=False)
    exe = base / "julia-1.11.9" / "bin" / "julia"
    if not exe.exists():
        import urllib.request
        tgz = base / "julia.tgz"
        req = urllib.request.Request(JULIA_URL, headers={"User-Agent": "fgta-wq-research/0.1"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tgz, "wb") as f:
            shutil.copyfileobj(r, f)
        got = hashlib.sha256(tgz.read_bytes()).hexdigest()
        if got != JULIA_SHA256:
            raise RuntimeError(f"Julia archive sha256 {got}, expected {JULIA_SHA256}")
        with tarfile.open(tgz) as tf:
            tf.extractall(base)
    env = base / "env"
    env.mkdir(exist_ok=True)
    for f in ("Project.toml", "Manifest.toml"):
        shutil.copy(JL_DIR / f, env / f)
    os.environ.setdefault("JULIA_DEPOT_PATH", str(base / "depot"))
    os.environ.setdefault("JULIA_PKG_SERVER", "https://pkg.julialang.org")
    if not (base / "INSTANTIATED").exists():
        subprocess.run([str(exe), f"--project={env}", "-e",
                        "using Pkg; Pkg.instantiate(); Pkg.precompile(); Pkg.status()"], check=True)
        (base / "INSTANTIATED").write_text("ok")
    return exe, env


_JL = None


def _server():
    """One Julia process per worker, kept for the worker's life (Julia compiles on first use)."""
    global _JL
    if _JL is None or _JL.poll() is not None:
        exe, env = julia_env()
        _JL = subprocess.Popen([str(exe), f"--project={env}", "--threads=1", str(JL_DIR / "pioran_fit.jl")],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        hello = json.loads(_readline())
        if not hello.get("ready"):
            raise RuntimeError(f"Pioran server did not start: {hello}")
    return _JL


def _readline():
    while True:
        line = _JL.stdout.readline()
        if not line:
            raise RuntimeError("Pioran server ended")
        line = line.strip()
        if line.startswith("{"):
            return line


def m_pioran(p):
    import zlib
    t, y = series(p["w"], p["key"])
    jl = _server()
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "s.csv"
        pd.DataFrame(dict(t=t, y=y)).to_csv(f, index=False, float_format="%.17g")
        jl.stdin.write(f"{f} {zlib.crc32(('pioran ' + p['key']).encode())}\n")
        jl.stdin.flush()
        r = json.loads(_readline())
    if "error" in r:
        raise RuntimeError(r["error"])
    b = r.pop("beta")
    return dict(estimate=b, lo90=r.pop("beta_q05"), hi90=r.pop("beta_q95"), extra=r)


def m_psresp(p):
    import zlib
    from .psresp import psresp
    t, y = series(p["w"], p["key"])
    r = psresp(t, y, zlib.crc32(("psresp " + p["key"]).encode()))
    return dict(estimate=r.pop("beta"), extra=r)


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    assert method in METHODS, method
    if method == "pioran":
        julia_env()                                  # install and precompile once, before the workers start
    fn = m_pioran if method == "pioran" else m_psresp
    return core.run_records(STUDY, method, load_items(method, smoke), fn, chunk=20 if method == "pioran" else 60,
                            workers=workers, smoke=smoke, shard=shard, nshard=nshard)


# ------------------------------------------------------------------------------------------------ scoring
def documented():
    """Study 1's S2 estimates: E1, E2, E4 (study1_s2_rows.csv), E3 (study1_s2_e3.csv, beta < 1), E5
    (study1_e5_rows.csv). One column per estimator, indexed by key."""
    D = pd.read_csv(COMP / "study1_s2_rows.csv").set_index("key")[["E1", "E2", "E4"]]
    e5 = pd.read_csv(COMP / "study1_e5_rows.csv")
    D = D.join(e5[e5.design == "s2"].set_index("key")[["E5"]], how="left")
    e3 = pd.read_csv(COMP / "study1_s2_e3.csv")
    col = "E3" if "E3" in e3.columns else [c for c in e3.columns if c.lower().startswith("beta")][0]
    D = D.join(e3.drop_duplicates("key").set_index("key")[[col]].rename(columns={col: "E3"}), how="left")
    return D


def compare(smoke=False):
    """Per cell (beta, nugget): bias, standard deviation and RMSE of each estimator over the templates, on the
    series every estimator in the row has; then study 1's verdict with E7 among the competitors: over the cells
    with a 25% or 50% nugget and beta 0.5 to 1.5, E1 holds up if its median RMSE is no more than 10% (relative)
    above the best competitor's (paired: each comparison on the series both estimators have; in the verdict rows
    bias and sd hold E1's and the competitor's median RMSE, rmse their ratio). E8 (written here, not gated) is shown and kept out of the verdict."""
    D = documented()
    for m, lab in (("pioran", "E7"), ("psresp", "E8")):
        d = core.collect(STUDY, m, smoke)
        if not d.empty:
            ok = d[d.error.fillna("") == ""]
            D = D.join(ok.set_index("record_id")[["estimate"]].rename(columns={"estimate": lab}), how="left")
    if smoke:
        have = [c for c in ("E7", "E8") if c in D]
        D = D.dropna(subset=have, how="all") if have else D.iloc[:0]
    k = D.index.to_series().str.split("_", expand=True)
    D["beta_true"], D["nugget"] = k[2].astype(float), k[3].astype(float)
    ests = [c for c in ("E1", "E2", "E3", "E4", "E5", "E7", "E8") if c in D]
    rows = []
    for (b, nu), g in D.groupby(["beta_true", "nugget"]):
        for e in ests:
            x = g[e].dropna() - b
            if len(x):
                rows.append(dict(beta=b, nugget=nu, estimator=e, n=len(x), bias=x.mean(), sd=x.std(),
                                 rmse=float(np.sqrt(np.mean(x ** 2)))))
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    V = D[(D.nugget > 0) & (D.beta_true >= 0.5) & (D.beta_true <= 1.5)]
    lines = []
    for e in [x for x in ("E2", "E3", "E4", "E5", "E7") if x in ests]:
        P = V.dropna(subset=["E1", e])                  # paired: the series both estimators have (study 1's rule)
        r = {c: P.groupby(["beta_true", "nugget"])[c].apply(lambda x: np.sqrt(np.mean((x - x.name[0]) ** 2)))
             for c in ("E1", e)}
        r1, rc = r["E1"].median(), r[e].median()
        lines.append(dict(beta="verdict", nugget=np.nan, estimator=f"E1 / {e}", n=int(r[e].size), bias=r1,
                          sd=rc, rmse=r1 / rc if rc else np.nan))
    return pd.concat([T, pd.DataFrame(lines)], ignore_index=True)
