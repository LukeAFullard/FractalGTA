"""Long-period beta from calendar-month means: interval check (LONG_BETA_PROTOCOL.md).

run OUT.csv     400 records per named noise and length; beta, its intervals and the pseudo-true beta
report OUT.csv  criterion B1 and the summaries the protocol reports without a criterion
Runs resume: records already in OUT.csv are skipped.
"""
import os
import sys
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fgta_wq as fw
from fgta_wq.design import trend_column
from long_record import CRITERION_NOISES, LENGTHS, NOISES, design, gen, l2_support, mean_cov, true_acf

N = 400
B1_MIN = 0.90


def pseudo_true(eng, cov):
    """Grid beta maximising the expected REML log-likelihood (scale profiled) under the true covariance `cov` of
    the monthly means, on the contrasts of the nuisance design; refined by quadratic interpolation over beta."""
    w = eng.row_w
    Sc = eng.U0.T @ (cov * np.outer(w, w)) @ eng.U0                # the engine works with rows times sqrt(n_a)
    m = eng.m0
    prof = np.empty(eng.betas.size)
    for i in range(eng.betas.size):
        d = np.einsum("ij,ij->j", Sc @ eng.V[i], eng.V[i])         # diag(V' Sc V)
        L = eng.lam[i][:, None] + eng.etas[None, :]
        ell = -0.5 * np.log(L).sum(axis=0) - 0.5 * m * np.log((d[:, None] / L).sum(axis=0) / m)
        prof[i] = ell.max()
    j = int(np.argmax(prof))
    b = eng.betas[j]
    if 0 < j < prof.size - 1:
        y0, y1, y2 = prof[j - 1:j + 2]
        den = y0 - 2 * y1 + y2
        if den < 0:
            b += np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) * (eng.betas[1] - eng.betas[0])
    return float(b)


def task(args):
    noise, years, i = args
    kind, par, white = NOISES[noise]
    seed = zlib.crc32(f"longbeta|{noise}|{years}|{i}".encode())
    t, y, sx = gen(kind, par, white, seed, years, 0.0)
    sup = l2_support(t)
    pos = [np.searchsorted(t, d) for d in sup]
    ym = np.array([y[p].mean() for p in pos])
    allday = np.unique(np.concatenate(sup)).astype(float)
    c = allday.mean()
    X0 = np.array([design(d).mean(axis=0) for d in sup])
    x1 = np.array([((d - c) / 365.25).mean() for d in sup])
    tm = np.array([d.mean() for d in sup])
    eng = fw.FractalEngine(tm, ym, X0, x1[:, None], support=sup, support_X0=design(allday))
    f = eng.fit(True)
    pt = pseudo_true(eng, mean_cov(true_acf(kind, par), sx, white, sup))
    return dict(key=f"{noise}|{years}|{i}", noise=noise, years=years, i=i, seed=seed, b_lo=par[0], months=len(sup),
                beta=f.beta, ci_lo=f.beta_ci95[0], ci_hi=f.beta_ci95[1], post_lo=f.beta_post_ci90[0],
                post_hi=f.beta_post_ci90[1], at_bound=f.beta_at_bound, pseudo=pt)


def run(out, nwork):
    jobs = [(n, y, i) for y in LENGTHS for n in NOISES for i in range(N)]
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {r["key"] for r in rows}
    todo = [j for j in jobs if "|".join(map(str, j)) not in done]
    print(f"{len(todo)} of {len(jobs)} records to run", flush=True)
    with ProcessPoolExecutor(nwork) as ex:
        for k, r in enumerate(ex.map(task, todo, chunksize=4)):
            rows.append(r)
            if (k + 1) % 400 == 0 or k + 1 == len(todo):
                pd.DataFrame(rows).to_csv(out + ".tmp", index=False)
                os.replace(out + ".tmp", out)
                print(f"{k + 1} done", flush=True)


def report(out):
    pd.set_option("display.width", 200)
    d = pd.read_csv(out)
    d["cov95"] = (d.ci_lo <= d.b_lo) & (d.b_lo <= d.ci_hi)
    d["cov90post"] = (d.post_lo <= d.b_lo) & (d.b_lo <= d.post_hi)
    d["cov95_pseudo"] = (d.ci_lo <= d.pseudo) & (d.pseudo <= d.ci_hi)
    d["err"] = d.beta - d.b_lo
    rows = []
    for n in NOISES:
        for y in LENGTHS:
            g = d[(d.noise == n) & (d.years == y)]
            if g.empty:
                continue
            c = g.cov95.mean()
            rows.append(dict(noise=n, years=y, records=len(g), cover95=c, cover90post=g.cov90post.mean(),
                             cover95_pseudo=g.cov95_pseudo.mean(), bias=g.err.median(),
                             rmse=float(np.sqrt(np.mean(g.err ** 2))), pseudo_minus_true=(g.pseudo - g.b_lo).median(),
                             width95=(g.ci_hi - g.ci_lo).median(), at_bound=g.at_bound.mean(),
                             B1="" if n not in CRITERION_NOISES else
                             ("incomplete" if len(g) < N else "pass" if c >= B1_MIN else "FAIL")))
    T = pd.DataFrame(rows)
    print("LONG-PERIOD BETA FROM CALENDAR-MONTH MEANS (L2): interval check, LONG_BETA_PROTOCOL.md")
    print(f"{N} records per row; B1: the 95% profile interval covers the true long-period slope in at least "
          f"{B1_MIN:.0%} of records")
    print("cover95 / cover90post: coverage of the true slope by the 95% profile and 90% posterior intervals; "
          "cover95_pseudo: coverage of the pseudo-true beta; bias: median beta - true slope; pseudo_minus_true: median "
          "pseudo-true - true slope; width95: median width of the 95% interval; at_bound: share at the grid edge\n")
    print(T.drop(columns=["records"] if (T.records == N).all() else []).to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    ok = {y: all(T[(T.noise == n) & (T.years == y)].B1.eq("pass").any() for n in CRITERION_NOISES) for y in LENGTHS}
    star = None
    for y in sorted(LENGTHS, reverse=True):
        if not ok[y]:
            break
        star = y
    print(f"\nB1 passes for all eight criterion noises, by length: {ok}")
    print(f"Minimum length: {star} years" if star else f"Minimum length: none up to {max(LENGTHS)} years")
    c = T[T.noise.isin(CRITERION_NOISES)]
    print(f"Criterion noises: coverage {c.cover95.min():.3f}-{c.cover95.max():.3f}; bias {c.bias.min():.3f} to "
          f"{c.bias.max():.3f}; RMSE {c.rmse.min():.3f}-{c.rmse.max():.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(os.environ.get("NWORK", "4")))
    else:
        report(sys.argv[2])
