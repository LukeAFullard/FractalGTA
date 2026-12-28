"""Score C3 (QWTREND) in arenas A, B and D (COMPETITORS_PROTOCOL.md, 27 Dec 2026 amendments).

Reads the committed tables qwtrend_trend_rows.csv, qwtrend_cv_summary.csv and the two input manifests (the datasets
machine's and the runner's), and the head-to-head's fgta_wq and WRTDS results in W, and fgta_wq's arena D
predictions in WD.

Usage: python -I qwtrend_score.py W WD > qwtrend_scores.txt
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wrtds"), str(HERE.parent)]
import head_to_head as hh  # noqa: E402
from antecedent import reduced, score_cv_summary  # noqa: E402

BRACKET = 0.9963125      # m(2012.25) - m(1993.25) for the monotonic trend 1992.75-2012.75


def differing_templates() -> tuple[list[str], int]:
    # transfer rule (amendment of 28 Dec 2026): files agreeing to 9 significant digits count as identical
    e = pd.read_csv(HERE / "qwtrend_inputs_fingerprint.csv").set_index("file").sha_sig9
    r = pd.read_csv(HERE / "qwtrend_runner_fingerprint.csv").set_index("file").sha_sig9
    bad = [f for f in sorted(set(e.index) | set(r.index)) if e.get(f) != r.get(f)]
    t020 = [f for f in bad if f.startswith("ab/A_") and "_T020_" in f]
    tids = sorted({m.group(0) for f in bad if f not in t020 and (m := re.search(r"T\d{3}", f))})
    return tids, len(t020)


def score_trend(W: Path, skip: list[str]):
    D = reduced(pd.read_csv(W / "datasets.csv", dtype={"tid": str}))
    X = hh.load(W)
    X = X[X.name.isin(D.name)].copy()
    Q = pd.read_csv(HERE / "qwtrend_trend_rows.csv", dtype={"tid": str}).rename(
        columns={c: f"q_{c}" for c in ("modnum", "ll0", "ll1", "ecode0", "ecode1", "coef", "se", "glr", "p", "p_wald",
                                       "seconds", "error")})
    X = X.merge(Q.drop(columns="tid"), on="name", how="left")
    X["q_error"] = X.q_error.fillna("")
    X.loc[X.q_p.isna() & (X.q_error == ""), "q_error"] = "missing"
    print(f"QWTREND rows: {len(Q)} of {len(X)} datasets; with an error: {int((Q.q_error.fillna('') != '').sum())}")
    errs = Q.q_error.fillna("")
    for msg, k in errs[errs != ""].str.slice(0, 90).value_counts().items():
        print(f"  {k:4d}  {msg}")
    ok = Q[errs == ""]
    print(f"PARMA model used (modnum): {ok.q_modnum.value_counts().sort_index().to_dict()}; "
          f"median seconds per dataset {ok.q_seconds.median():.0f}; GLR statistic negative (p = 1): "
          f"{int((ok.q_glr < 0).sum())}")
    t020 = (X.tid == "T020") & (X.arena == "A")
    sk = X.tid.isin(skip)
    print(f"Excluded for every method: T020 arena A {int(t020.sum())}; templates whose inputs differ on the runner "
          f"{int((sk & ~t020).sum())}")
    X = X[~t020 & ~sk]
    bad = X[(X.fgta_error != "") | (X.wrtds_error != "") | (X.q_error != "") | X.flow_p.isna() | X.w_p.isna()
            | X.sponge_p.isna() | X.q_p.isna()]
    print(f"Datasets: {len(X)}; failed in any method (dropped for all): {len(bad)}")
    X = X.drop(bad.index)
    tests = [("QWTREND (C3)", "q_p", "q_coef"), ("WRTDS bootstrap", "w_p", "w_logchange"),
             ("fgta_wq flow-adjusted", "flow_p", "flow_est"), ("fgta_wq flow and storage", "sponge_p", "sponge_est")]
    A = X[X.arena == "A"]
    print("\n=== Arena A: no trend, one draw per template. Rejection at 0.05 (95% interval resampling templates)")
    for g in hh.GENS:
        a = A[A.kind == g]
        for lab, pc, _ in tests:
            p = a[pc].to_numpy()
            ci = hh.boot_ci(p, a.tid.to_numpy(), lambda i: np.mean(p[i] < 0.05))
            print(f"{g:4s} {lab:26s} n {len(a):4d}  {100 * np.mean(p < 0.05):5.1f}% ({100 * ci[0]:4.1f}-"
                  f"{100 * ci[1]:4.1f})")
    cal = {lab: all(3.5 <= 100 * np.mean(A[A.kind == g][pc] < 0.05) <= 6.5 for g in hh.GENS) for lab, pc, _ in tests}
    print("Calibrated (3.5-6.5%) under every generator: " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in cal.items()))
    a4 = A[A.kind == "G4"]
    aeq = {pc: float(np.quantile(a4[pc], 0.05)) for _, pc, _ in tests}
    print(f"Alpha giving 5% false positives under G4 (n {len(a4)}): "
          + ", ".join(f"{lab} {aeq[pc]:.3f}" for lab, pc, _ in tests))
    B = X[X.arena == "B"]
    O = B[B.kind == "orig"].set_index("tid")
    C = B[(B.kind == "linear") & B.tid.isin(O.index)].copy()
    C["q_hat"] = (C.q_coef.to_numpy() - O.q_coef.reindex(C.tid).to_numpy()) * hh.LN10 * BRACKET
    C["w_hat"] = C.w_logchange.to_numpy() - O.w_logchange.reindex(C.tid).to_numpy()
    for m in ("flow", "sponge"):
        C[f"{m}_hat"] = (C[f"{m}_est"].to_numpy() - O[f"{m}_est"].reindex(C.tid).to_numpy()) * 19 * hh.LN10
    print(f"\n=== Arena B: linear changes on {C.tid.nunique()} real records, {len(C)} datasets "
          f"(target ±{hh.TARGET:.3f})")
    det = {}
    for lab, pc, ec in tests:
        right = np.sign(C[ec].to_numpy()) == np.sign(C.target.to_numpy())
        p = C[pc].to_numpy()
        d1, d2 = right & (p < 0.05), right & (p < aeq[pc])
        det[pc] = d2
        err = C[pc.replace("_p", "_hat")] - C.target
        print(f"  {lab:26s} detection {100 * d1.mean():5.1f}% at 0.05, {100 * d2.mean():5.1f}% at equal false "
              f"positives; size bias {err.mean():+.3f}, median abs err {err.abs().median():.3f}, RMSE "
              f"{np.sqrt((err ** 2).mean()):.3f}")
    grp = C.tid.to_numpy()
    for pc, lab in (("flow_p", "flow-adjusted"), ("sponge_p", "flow and storage")):
        diff = det[pc].astype(float) - det["q_p"].astype(float)
        ci = hh.boot_ci(diff, grp, lambda i: diff[i].mean())
        verdict = "at least as powerful" if 100 * diff.mean() >= -5 else "less powerful"
        print(f"  fgta_wq {lab} minus QWTREND at equal false positives: {100 * diff.mean():+.1f} points "
              f"({100 * ci[0]:+.1f} to {100 * ci[1]:+.1f}) -> {verdict} (criterion: no more than 5 points below)")


def score_d(WD: Path, skip: list[str]):
    S = pd.read_csv(HERE / "qwtrend_cv_summary.csv", dtype={"tid": str, "scheme": str})
    err = S[S.sha256 == "missing"]
    print(f"\n=== Arena D. QWTREND template fits with an error: {len(err)}")
    for msg, k in err.error.fillna("").str.slice(0, 90).value_counts().items():
        print(f"  {k:4d}  {msg}")
    S = S[~S.tid.isin(skip)]
    with tempfile.TemporaryDirectory() as d:
        S.drop(columns="error").to_csv(Path(d) / "qwt.csv", index=False)
        score_cv_summary(WD, Path(d), kinds=("qwt",))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    W, WD = Path(sys.argv[1]), Path(sys.argv[2])
    skip, n020 = differing_templates()
    print(f"Inputs rebuilt on the runner that differ from the datasets machine's: templates {len(skip)} "
          f"{' '.join(skip)}; T020 arena A files {n020}")
    if len(skip) > 12:
        raise SystemExit("more than 12 templates differ: nothing is scored (protocol)")
    score_trend(W, skip)
    score_d(WD, skip)
