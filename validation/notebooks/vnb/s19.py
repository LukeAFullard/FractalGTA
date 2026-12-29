"""Study S19, new method (NEW_METHODS_PROTOCOL.md, amendment 14): MIDAS (Blewitt et al. 2016), the median of
slopes between samples one year apart, on the records of the Sen slope revision (docs/validation.md §2).

MIDAS is the authors' own code: midas.f from the Nevada Geodetic Laboratory's MIDAS release
(https://geodesy.unr.edu/MIDAS_release.tar, checked by sha256), compiled with gfortran as its mkmidas_official script
does. Gate, run before every use: the compiled program must reproduce the release's own test output
(DUTC.IGS08.vel, from DUTC.IGS08.tenv and DUTC.IGS08.step) character for character.

Records: sen_slope_revision.py's 20 cells (Gaussian noise with beta 0.5, 1.0, 1.5; t(3) and contaminated noise;
10 and 20 years; with and without flow) x (300 trend-free and 150 with -0.01 log10/yr), rebuilt with sen_slope.make
and the script's seeds ("sen2 " + label). As for the other tests without covariates, MIDAS gets the residuals of the
record's mean model without the trend (intercept, two harmonics, and the flow terms in the flow cells), with time
in decimal years (days / 365.25). Monthly samples are never exactly one year apart, so MIDAS's pair rule falls back,
as its code does, to the next unused partner more than a year later. The residuals are divided by their standard
deviation before MIDAS (its output has six decimals) and its velocity and uncertainty multiplied back; MIDAS is
equivariant to scale, so this changes nothing but the printed precision.

Test: z = v / sigma_v with MIDAS's own uncertainty; two-sided normal p; intervals v +- z_(1-a/2) sigma_v.
"""
import hashlib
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

for _p in (core.REPO / "validation" / "simulation",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STUDY = "S19"
METHODS = ["midas"]
N_SMOKE = 3
MIDAS_URL = "https://geodesy.unr.edu/MIDAS_release.tar"
MIDAS_SHA256 = "dc234ffb0bae846a33dffaf002c052a8c2fb41954aceec72b63bf874c43628d8"


def _download(url, dest):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "fgta-wq-research/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def midas_binary():
    """The compiled MIDAS program (built once per session in the work folder), after its gate."""
    d = core.work_dir(STUDY, "midas_build", False, fresh=False)
    exe = d / "midas.e"
    if exe.exists() and (d / "GATE_PASSED").exists():
        return exe
    tar = d / "MIDAS_release.tar"
    if not tar.exists():
        _download(MIDAS_URL, tar)
    got = hashlib.sha256(tar.read_bytes()).hexdigest()
    if got != MIDAS_SHA256:
        raise RuntimeError(f"MIDAS_release.tar has sha256 {got}, expected {MIDAS_SHA256}: the release changed")
    with tarfile.open(tar) as tf:
        for name in ("midas.f", "DUTC.IGS08.tenv", "DUTC.IGS08.step", "DUTC.IGS08.vel"):
            m = tf.getmember(f"MIDAS_release/{name}")
            with tf.extractfile(m) as src, open(d / name, "wb") as dst:
                dst.write(src.read())
    if shutil.which("gfortran") is None and core.in_colab():
        subprocess.run(["apt-get", "install", "-y", "-qq", "gfortran"], check=True)
    subprocess.run(["gfortran", "-fcheck=bounds", "midas.f", "-o", "midas.e"], cwd=d, check=True)
    gate = gate_midas(exe, d)
    print(gate["message"])
    if not gate["passed"]:
        raise RuntimeError("MIDAS gate failed: " + gate["message"])
    (d / "GATE_PASSED").write_text(gate["message"])
    return exe


def gate_midas(exe, d):
    """The release's own test: DUTC.IGS08.tenv with its step file must give DUTC.IGS08.vel exactly."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(d / "DUTC.IGS08.tenv", tmp / "MIDAS.TENV")
        steps = [ln for ln in (d / "DUTC.IGS08.step").read_text().splitlines() if "DUTC" in ln]
        (tmp / "MIDAS.STEPIN").write_text("\n".join(steps) + "\n")
        out = subprocess.run([str(exe)], cwd=tmp, capture_output=True, text=True).stdout.strip()
    want = (d / "DUTC.IGS08.vel").read_text().strip()
    ok = out.split() == want.split()
    return dict(passed=ok, message=("MIDAS gate: the authors' test output DUTC.IGS08.vel reproduced exactly"
                                    if ok else f"MIDAS gate FAILED:\n got  {out}\n want {want}"))


def run_midas(exe, t_years, r):
    """MIDAS on one series (the same series in all three components). Returns (v, sigma_v, extra)."""
    s = float(np.std(r))
    z = (r - np.mean(r)) / s
    with tempfile.TemporaryDirectory() as tmp:
        lines = [f"SSSS {tt:.6f} {v:.8f} {v:.8f} {v:.8f}" for tt, v in zip(t_years, z)]
        Path(tmp, "MIDAS.TENU").write_text("\n".join(lines) + "\n")
        q = subprocess.run([str(exe)], cwd=tmp, capture_output=True, text=True)
    f = q.stdout.split()
    if q.returncode != 0 or len(f) < 24:
        raise RuntimeError(f"MIDAS gave no velocity: {q.stdout[-300:]} {q.stderr[-300:]}")
    v, sv = float(f[10]) * s, float(f[13]) * s            # up component (columns 11 and 14 of vel_format)
    return v, sv, dict(pairs=int(f[7]), good_epochs=int(f[6]), outlier_fraction=float(f[19]),
                       pair_sd=float(f[22]) * s)


def record(fam, beta, L, model, s, i):
    """One record and its mean model exactly as sen_slope_revision.one builds them."""
    import warnings
    import zlib
    import fgta_wq as fw
    from sen_slope import label, make
    lab = label(fam, beta, L, model, s, i)
    rng = np.random.default_rng(zlib.crc32(("sen2 " + lab).encode()))
    t, y, qd, q = make(fam, beta, L, model, s, rng)
    X0 = np.column_stack([np.ones(t.size), fw.harmonics(t, 2)])
    if model == "flow":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F = fw.flow_features(qd, q, t, quadratic=True, cq_drift=True)
        X0 = np.column_stack([X0, F["flow"]])
    return t, y, X0


def load_items(smoke=False):
    from sen_slope import CELLS, TRENDS, label
    items = []
    for fam, beta, L, model in CELLS:
        for s, n in TRENDS.items():
            for i in range(N_SMOKE if smoke else n):
                items.append((label(fam, beta, L, model, s, i),
                              dict(scenario=f"{fam} b{beta:.1f} L{L} {model}", trend_true=s),
                              dict(cell=(fam, beta, L, model), s=s, i=i)))
    return items


def m_midas(p):
    from scipy.stats import norm
    exe = midas_binary()
    t, y, X0 = record(*p["cell"], p["s"], p["i"])
    r = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
    v, sv, ex = run_midas(exe, t / 365.25, r)
    z = v / sv
    q90, q95 = norm.ppf(0.95), norm.ppf(0.975)
    return dict(p=float(2 * norm.sf(abs(z))), estimate=v, se=sv, lo90=v - q90 * sv, hi90=v + q90 * sv,
                lo95=v - q95 * sv, hi95=v + q95 * sv, extra=dict(ex, n=int(t.size)))


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    assert method in METHODS, method
    midas_binary()                                       # build and gate once, before the workers start
    return core.run_records(STUDY, method, load_items(smoke), m_midas, chunk=50, workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def documented():
    """Sen, seasonal Sen and signal_test on the same records (sen_slope_revision_records.csv)."""
    D = pd.read_csv(core.REPO / "validation" / "simulation" / "sen_slope_revision_records.csv")
    D["scenario"] = D.fam + " b" + D.beta.map("{:.1f}".format) + " L" + D.L.astype(str) + " " + D.model
    return D


def compare(smoke=False):
    """Per cell: the false-positive rate on trend-free records (2.5-7.5% is calibrated), and on records with the
    trend the detection rate and the coverage of the 90% interval, for MIDAS beside the documented Sen, seasonal
    Sen and signal_test (the documented values use all records; MIDAS's are on the records it has)."""
    d = core.collect(STUDY, "midas", smoke)
    out = []
    if not d.empty:
        ok = d[d.error.fillna("") == ""]
        for sc, g in ok.groupby("scenario", sort=False):
            g0, g1 = g[g.trend_true == 0], g[g.trend_true != 0]
            out.append(dict(scenario=sc, method="midas", fp=float((g0.p <= 0.05).mean()),
                            detect=float((g1.p <= 0.05).mean()),
                            cover90=float(((g1.lo90 <= g1.trend_true) & (g1.trend_true <= g1.hi90)).mean()),
                            n=len(g), failed=int((d.scenario == sc).sum()) - len(g)))
    D = documented()
    for (sc, m), g in D.groupby(["scenario", "method"], sort=False):
        g0, g1 = g[g.s == 0], g[g.s != 0]
        out.append(dict(scenario=sc, method=f"{m} (documented)", fp=float(g0.reject.mean()),
                        detect=float(g1.reject.mean()), cover90=float(g1.cover.mean()), n=len(g), failed=0))
    tab = pd.DataFrame(out)
    return tab.pivot_table(index="scenario", columns="method", values=["fp", "detect", "cover90"]).round(3)
