"""Where does fgta_wq lose detection power against QWTREND, WRTDSplus and WRTDS? (post hoc diagnosis)

Written after the arena results had been read. It runs no new fits: it re-reads the committed and stored arena rows
and breaks the arena B detection gap down. Nothing here is a verdict; any change suggested by it needs its own
protocol and fresh records.

  1. The "equal false positives" level: the protocol sets each method's α from G4. Here α is set from each
     generator in turn, and from all five pooled, to show how much the gap depends on that choice.
  2. Where the gap sits: detection at equal false positives (G4, as in the protocol) by template features.
  3. Statistic or calibration: the area under the ROC curve of each method's p-value, pooling arena A null datasets
     of one generator with arena B linear changes. It does not depend on α.

Usage: python -I power_gap_diagnosis.py W > power_gap_diagnosis.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wrtds"), str(HERE.parent)]
import head_to_head as hh  # noqa: E402
from antecedent import reduced  # noqa: E402
from qwtrend_score import differing_templates  # noqa: E402

METHODS = [("QWTREND", "q_p", "q_coef"), ("WRTDSplus", "c_p", "c_logchange"), ("WRTDS", "w_p", "w_logchange"),
           ("fgta flow-adj", "flow_p", "flow_est"), ("fgta flow+storage", "sponge_p", "sponge_est")]


def load(W: Path) -> pd.DataFrame:
    D = reduced(pd.read_csv(W / "datasets.csv", dtype={"tid": str}))
    X = hh.load(W)
    X = X[X.name.isin(D.name)].copy()
    Q = pd.read_csv(HERE / "qwtrend_trend_rows.csv", dtype={"tid": str})[["name", "p", "coef", "error"]]
    Q = Q.rename(columns={"p": "q_p", "coef": "q_coef", "error": "q_error"})
    C = pd.read_csv(HERE / "study2_trend_rows.csv", dtype={"tid": str})[["name", "c_p", "c_logchange", "c_error"]]
    X = X.merge(Q, on="name", how="left").merge(C, on="name", how="left")
    skip, _ = differing_templates()
    X = X[~((X.tid == "T020") & (X.arena == "A")) & ~X.tid.isin(skip)]
    bad = ((X.fgta_error != "") | (X.wrtds_error != "") | X.q_error.fillna("x").ne("") & X.q_p.isna()
           | X.q_error.fillna("").ne("") | X.c_error.fillna("").ne(""))
    for _, pc, _ in METHODS:
        bad |= X[pc].isna()
    print(f"Datasets with every method present: {int((~bad).sum())} of {len(X)} (arenas A and B, linear and orig)")
    T = pd.read_csv(W / "templates.csv", dtype={"tid": str})
    info = json.loads((W / "noise_info.json").read_text())["templates"]
    T["beta_tmpl"] = T.tid.map(lambda t: info.get(t, {}).get("beta", np.nan))
    T["white"] = T.tid.map(lambda t: info.get(t, {}).get("white_share", np.nan))
    T["per_year"] = T.n / 20.0
    return X[~bad].merge(T[["tid", "param", "n", "per_year", "cens_frac", "beta_tmpl", "white"]], on="tid")


def auc(null_p: np.ndarray, alt_p: np.ndarray, alt_right: np.ndarray) -> float:
    # P(an alternative in the right direction has a smaller p than a null); wrong-direction alternatives count as p = 1
    a = np.where(alt_right, alt_p, 1.0)
    allp = np.concatenate([null_p, a])
    r = pd.Series(allp).rank().to_numpy()
    n0, n1 = len(null_p), len(a)
    return 1.0 - (r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def main(W: Path):
    X = load(W)
    A = X[X.arena == "A"]
    B = X[(X.arena == "B") & (X.kind == "linear")].copy()
    print(f"Arena A null datasets {len(A)}; arena B linear changes {len(B)} on {B.tid.nunique()} records\n")
    right = {pc: (np.sign(B[ec]) == np.sign(B.target)).to_numpy() for _, pc, ec in METHODS}

    print("=== 1. Detection of linear changes at equal false positives, by the generator that sets α")
    print("    (α = the 5% quantile of the method's p-values under that generator; 'all' pools G1-G5)")
    gens = list(hh.GENS) + ["all"]
    print("    " + " " * 18 + "".join(f"{g:>14s}" for g in gens))
    for lab, pc, _ in METHODS:
        cells = []
        for g in gens:
            a = A if g == "all" else A[A.kind == g]
            al = float(np.quantile(a[pc], 0.05))
            cells.append(f"{100 * np.mean(right[pc] & (B[pc] < al)):5.1f} ({al:.3f})")
        print(f"    {lab:18s}" + "".join(f"{c:>14s}" for c in cells))
    print("    cells: detection % (α)\n")

    print("=== 2. Where the gap sits (α from G4, as the protocol fixed). Detection % per group")
    al4 = {pc: float(np.quantile(A[A.kind == "G4"][pc], 0.05)) for _, pc, _ in METHODS}
    for pc in al4:
        B[f"d_{pc}"] = right[pc] & (B[pc] < al4[pc])
    B["fit_beta"] = B.tid.map(X[X.kind == "orig"].set_index("tid").beta)
    groups = [("samples per year", pd.cut(B.per_year, [0, 6, 9, 12, 100], labels=["<6", "6-9", "9-12", ">12"])),
              ("fgta β on the record", pd.cut(B.fit_beta, [-1, 0.5, 0.8, 1.1, 3], labels=["<0.5", "0.5-0.8",
                                                                                        "0.8-1.1", ">1.1"])),
              ("censored share", pd.cut(B.cens_frac, [-0.01, 0.0, 0.1, 1], labels=["0", "0-10%", ">10%"])),
              ("white-noise share", pd.cut(B.white, [-0.01, 0.05, 0.2, 1], labels=["<5%", "5-20%", ">20%"])),
              ("sign of change", B.target.gt(0).map({True: "increase", False: "decrease"}))]
    for name, gcol in groups:
        print(f"  by {name}")
        tab = B.groupby(gcol, observed=True)[[f"d_{pc}" for _, pc, _ in METHODS]].mean() * 100
        tab.columns = [lab for lab, _, _ in METHODS]
        tab.insert(0, "n", B.groupby(gcol, observed=True).size())
        print(tab.round(1).to_string().replace("\n", "\n    ").join(["    ", ""]))
    print("  by constituent (10 or more datasets)")
    g = B.groupby("param")
    tab = g[[f"d_{pc}" for _, pc, _ in METHODS]].mean() * 100
    tab.columns = [lab for lab, _, _ in METHODS]
    tab.insert(0, "n", g.size())
    print(tab[tab.n >= 10].round(1).to_string().replace("\n", "\n    ").join(["    ", ""]))

    print("\n=== 3. Ranking power, free of α: AUC of p (null = arena A generator; alternative = arena B linear)")
    print("    " + " " * 18 + "".join(f"{g:>8s}" for g in hh.GENS))
    for lab, pc, _ in METHODS:
        print(f"    {lab:18s}" + "".join(f"{auc(A[A.kind == g][pc].to_numpy(), B[pc].to_numpy(), right[pc]):8.3f}"
                                         for g in hh.GENS))
    print("\n=== 4. fgta β on the trend-free datasets of each generator against the template's β (median)")
    for g in hh.GENS:
        a = A[A.kind == g]
        print(f"    {g}: fitted {a.beta.median():.2f}; template {a.beta_tmpl.median():.2f}")


if __name__ == "__main__" and len(sys.argv) == 2:
    main(Path(sys.argv[1]))


def by_beta_fp(W: Path):
    """False positives at the G4 equal-false-positive α, by the persistence of the record (fgta β on the original)."""
    X = load(W)
    A = X[X.arena == "A"].copy()
    A["fit_beta"] = A.tid.map(X[X.kind == "orig"].set_index("tid").beta)
    al4 = {pc: float(np.quantile(A[A.kind == "G4"][pc], 0.05)) for _, pc, _ in METHODS}
    bins = pd.cut(A.fit_beta, [-1, 0.8, 1.1, 3], labels=["β<0.8", "0.8-1.1", "β>1.1"])
    print("\n=== 5. False positives at the α of section 2 (equal false positives under G4), by record persistence")
    for g in ("G1", "G2", "G3", "G4", "G5"):
        a = A[A.kind == g]
        tab = pd.DataFrame({lab: (a[pc] < al4[pc]).groupby(bins[a.index], observed=True).mean() * 100
                            for lab, pc, _ in METHODS})
        tab.insert(0, "n", bins[a.index].value_counts())
        print(f"  {g}\n" + tab.round(1).to_string().replace("\n", "\n    ").join(["    ", ""]))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "fp":
    by_beta_fp(Path(sys.argv[1]))
