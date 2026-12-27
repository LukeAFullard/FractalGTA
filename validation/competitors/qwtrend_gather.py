"""Combine the Windows shards' QWTREND results (qwtrend_run.R) into the files that are committed and scored.

  qwtrend_trend_rows.csv    one row per arena A/B dataset (as qwtrend_run.R wrote them)
  qwtrend_cv_summary.csv    per template and fold scheme: held-out uncensored samples and RMSE in log10, in the
                            format of antecedent.py cv_summary (kind "qwt"), so score_cv_summary scores it unchanged;
                            a template with an error has one row with sha256 "missing" and the error
  qwtrend_runner_manifest.csv  sha256 of every input file as the runner rebuilt it

Usage: python qwtrend_gather.py RESULTS INDIR OUTDIR
  RESULTS holds one folder per shard (trend_rows.csv, cv_rows.csv); INDIR is qwtrend_inputs.py's output.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(res: Path, indir: Path, out: Path):
    tr = [pd.read_csv(f) for f in sorted(res.rglob("trend_rows.csv"))]
    cv = [pd.read_csv(f, dtype={"tid": str, "scheme": str, "date": str}) for f in sorted(res.rglob("cv_rows.csv"))]
    T = pd.concat(tr).sort_values("name") if tr else pd.DataFrame()
    T.to_csv(out / "qwtrend_trend_rows.csv", index=False, float_format="%.10g")
    C = pd.concat(cv) if cv else pd.DataFrame(columns=["tid"])
    rows = []
    for tid, g in C.groupby("tid", sort=True):
        err = g.error.fillna("")
        if (err != "").any():
            rows.append(dict(tid=tid, kind="qwt", scheme="", n=0, rmse=np.nan, sha256="missing",
                             error=err[err != ""].iloc[0]))
            continue
        g = g.sort_values(["scheme", "fold", "date"], kind="stable")
        h = hashlib.sha256(g[["scheme", "fold", "date", "yhat_log10"]].to_csv(index=False).encode()).hexdigest()[:16]
        s = pd.read_csv(indir / "d" / f"{tid}.csv", dtype={"date": str})
        m = g.merge(s[["date", "P_c", "R_c"]], on="date")          # as cv_summary merges with sample.csv
        m = m[~m.R_c.str.endswith("<")]
        for scheme, gs in m.groupby("scheme"):
            e = np.log10(gs.P_c) - gs.yhat_log10
            rows.append(dict(tid=tid, kind="qwt", scheme=scheme, n=len(gs), rmse=float(np.sqrt(np.mean(e ** 2))),
                             sha256=h, error=""))
    pd.DataFrame(rows, columns=["tid", "kind", "scheme", "n", "rmse", "sha256", "error"]).to_csv(
        out / "qwtrend_cv_summary.csv", index=False, float_format="%.6f")
    shutil.copy(indir / "manifest.csv", out / "qwtrend_runner_manifest.csv")
    nt = len(T)
    ne = int((T.error.fillna("") != "").sum()) if nt else 0
    nc = len({r["tid"] for r in rows})
    nce = len({r["tid"] for r in rows if r["sha256"] == "missing"})
    print(f"trend rows {nt} ({ne} errors); cv templates {nc} ({nce} errors)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*(Path(a) for a in sys.argv[1:]))
