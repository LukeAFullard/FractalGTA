"""Input files for C3 (QWTREND) in arenas A, B and D (COMPETITORS_PROTOCOL.md, 27 Dec 2026 amendments).

Writes, under OUT:
  flow/{tid}.csv   date, flow: the head-to-head's NWIS daily discharge for calendar years 1991-2012 (days with data)
  ab/{name}.csv    date, P_c, R_c: the reduced arena A and B datasets of study 2; R_c is "S<" if censored, else "S="
  d/{tid}.csv      date, P_c, R_c, fold_random, fold_year: arena D samples and folds (prediction_fresh.py prep)
  jobs.csv         kind (ab or cv), name, tid
and prints the sha256 of every input file taken together, with and without T020's arena A datasets (those are not
reproducible across machines and are scored for no method). The workflow compares the first with the value
computed on the machine that made the datasets before QWTREND runs.

Usage:
  python -I qwtrend_inputs.py W FLOWCACHE WD OUT        write the inputs
  python -I qwtrend_inputs.py compare EXPECTED RUNNER   compare two manifests (file, sha256); list templates that differ
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wrtds"), str(HERE.parent)]
from head_to_head import daily_flow  # noqa: E402

Q0, Q1 = pd.Timestamp("1991-01-01"), pd.Timestamp("2012-12-31")


def reduced(D: pd.DataFrame) -> pd.DataFrame:
    """Study 2's reduced scale (antecedent.reduced)."""
    return D[((D.arena == "A") & (D.draw == 0)) | ((D.arena == "B") & D.kind.isin(["linear", "orig"]))]


def remark(c) -> list[str]:
    return ["S<" if int(x) == 1 else "S=" for x in c]


def main(W: Path, cache: Path, WD: Path, out: Path):
    T = pd.read_csv(W / "templates.csv", dtype=str)
    D = reduced(pd.read_csv(W / "datasets.csv", dtype={"tid": str})).sort_values("name")
    for sub in ("flow", "ab", "d"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for t in T.itertuples():
        q = daily_flow(cache, t.gauge)
        q = q[(q.date >= Q0) & (q.date <= Q1) & q.q.notna()]
        pd.DataFrame({"date": q.date.dt.strftime("%Y-%m-%d"), "flow": q.q.to_numpy()}).to_csv(
            out / "flow" / f"{t.tid}.csv", index=False)
        s = pd.read_csv(WD / t.tid / "sample.csv")
        pd.DataFrame({"date": s.date, "P_c": s.value, "R_c": remark(s.remark.fillna("") == "<"),
                      "fold_random": s.fold_random, "fold_year": s.fold_year}).to_csv(out / "d" / f"{t.tid}.csv",
                                                                                     index=False)
    for d in D.itertuples():
        s = pd.read_csv(W / "ds" / f"{d.name}.csv")
        pd.DataFrame({"date": s.date, "P_c": s.value, "R_c": remark(s.censored)}).to_csv(out / "ab" / f"{d.name}.csv",
                                                                                         index=False)
    jobs = [("ab", n, t) for n, t in zip(D.name, D.tid)] + [("cv", t, t) for t in T.tid]
    pd.DataFrame(jobs, columns=["kind", "name", "tid"]).to_csv(out / "jobs.csv", index=False)
    files = sorted(p for p in out.rglob("*.csv") if p.name != "manifest.csv")
    h_all, h_rep, rows = hashlib.sha256(), hashlib.sha256(), []
    for p in files:
        b = p.read_bytes()
        rel = p.relative_to(out).as_posix()
        rows.append((rel, hashlib.sha256(b).hexdigest()))
        h_all.update(rel.encode() + b"\0" + b)
        if not (rel.startswith("ab/A_") and "_T020_" in rel):
            h_rep.update(rel.encode() + b"\0" + b)
    pd.DataFrame(rows, columns=["file", "sha256"]).to_csv(out / "manifest.csv", index=False)
    print(f"files {len(files)}; ab {len(D)}; templates {len(T)}")
    print(f"sha256 all inputs:             {h_all.hexdigest()}")
    print(f"sha256 without T020 arena A:   {h_rep.hexdigest()}")


def compare(expected: Path, runner: Path):
    """Files whose sha256 differs, or that only one side has; the templates they belong to. T020's arena A datasets are
    listed apart (they are scored for no method)."""
    e = pd.read_csv(expected).set_index("file").sha256
    r = pd.read_csv(runner).set_index("file").sha256
    files = sorted(set(e.index) | set(r.index))
    bad = [f for f in files if e.get(f) != r.get(f)]
    t020 = [f for f in bad if f.startswith("ab/A_") and "_T020_" in f]
    other = [f for f in bad if f not in t020]
    tids = sorted({m.group(0) for f in other if (m := re.search(r"T\d{3}", f))})
    msg = (f"{len(files)} files; differ: {len(other)} (templates {len(tids)}: {' '.join(tids[:40])}); "
           f"T020 arena A differ: {len(t020)}")
    print(f"::notice title=QWTREND inputs against the datasets machine::{msg}")


def fingerprint(indir: Path, out: Path):
    """Per input file: the sha256 of its numeric values rounded to 12, 9 and 6 significant digits (text columns
    included as they are), and the sum of each numeric column. Two machines' fingerprints show how far apart files
    with different exact hashes are, without moving the data."""
    import hashlib
    rows = []
    for f in sorted(p for p in indir.rglob("*.csv") if p.parent != indir):
        D = pd.read_csv(f, dtype=str, keep_default_na=False)
        num = {c: pd.to_numeric(D[c], errors="coerce") for c in D.columns}
        num = {c: v for c, v in num.items() if v.notna().all() and len(v)}
        r = dict(file=str(f.relative_to(indir)), rows=len(D))
        for d in (12, 9, 6):
            h = hashlib.sha256()
            for c in D.columns:
                v = (",".join(format(x, f".{d}g") for x in num[c].to_numpy(float))
                     if c in num else "|".join(D[c]))
                h.update(c.encode() + v.encode())
            r[f"sha_sig{d}"] = h.hexdigest()
        r["sums"] = ";".join(f"{c}={num[c].sum():.17g}" for c in num)
        rows.append(r)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"fingerprints: {len(rows)} files")


def fpcompare(a: Path, b: Path):
    A = pd.read_csv(a).set_index("file")
    B = pd.read_csv(b).set_index("file")
    common = A.index.intersection(B.index)
    msg = [f"files {len(common)} in common (only here {len(A.index.difference(B.index))}, "
           f"only there {len(B.index.difference(A.index))}); rows differ {int((A.rows[common] != B.rows[common]).sum())}"]
    for d in (12, 9, 6):
        bad = common[A.loc[common, f"sha_sig{d}"] != B.loc[common, f"sha_sig{d}"]]
        tids = sorted({m.group(0) for m in (re.search(r"T\d{3}", f) for f in bad) if m})
        kinds = pd.Series([f.split("/")[0] for f in bad]).value_counts().to_dict()
        msg.append(f"differ at {d} significant digits: {len(bad)} files, {len(tids)} templates, by folder {kinds}")
    rel = []
    for f in common:
        sa = dict(kv.split("=") for kv in str(A.sums[f]).split(";") if "=" in kv)
        sb = dict(kv.split("=") for kv in str(B.sums[f]).split(";") if "=" in kv)
        for c in set(sa) & set(sb):
            x, y = float(sa[c]), float(sb[c])
            rel.append((abs(x - y) / max(abs(x), abs(y), 1e-300), f, c))
    rel.sort(reverse=True)
    msg.append("largest relative differences of column sums: " +
               ", ".join(f"{f}:{c} {r:.2e}" for r, f, c in rel[:5]))
    text = "; ".join(msg)
    print(text)
    print(f"::notice title=Input fingerprints, runner against datasets machine::{text}")


def fpcheck(a: Path, b: Path):
    """The transfer rule (amendment of 28 Dec 2026): every file outside T020 arena A agrees to 9 significant digits."""
    A = pd.read_csv(a).set_index("file").sha_sig9
    B = pd.read_csv(b).set_index("file").sha_sig9
    bad = [f for f in sorted(set(A.index) | set(B.index)) if A.get(f) != B.get(f)
           and not (f.startswith("ab/A_") and "_T020_" in f)]
    ok = not bad
    print(f"::notice title=Transfer rule (9 significant digits)::{'PASS' if ok else 'FAIL'}: {len(bad)} files differ "
          f"outside T020 arena A{': ' + ' '.join(bad[:20]) if bad else ''}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "fpcheck":
        fpcheck(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "fingerprint":
        fingerprint(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "fpcompare":
        fpcompare(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        compare(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 5:
        main(*(Path(a) for a in sys.argv[1:]))
    else:
        raise SystemExit(__doc__)
