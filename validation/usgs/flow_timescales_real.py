"""Flow coupling by timescale: placebo flows on the LAWA North Island records (FLOW_TIMESCALES_PROTOCOL.md, R1, as
fixed in amendment 1). Each record is paired with the daily discharge of three US rivers, which cannot drive it; every
band coefficient is then a true null. Both methods (band-phase flow surrogates and fgta_wq's signal_test), B = 199.

Usage:  FGTA_SITES=lawa python flow_timescales_real.py run OUTDIR LAWA_CACHE USGS_CACHE [workers]
        FGTA_SITES=lawa python flow_timescales_real.py score OUTDIR
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simulation"))
import usgs_data as ud  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402
from flow_timescales import ALPHA, BAND_NAMES, BURN, METHODS, band_series, fgta_p, flow_bands, surrogate_p  # noqa: E402

N_FLOWS = 3             # placebo US flows per record (amendment 1)
MIN_COVER = 0.99        # share of window days with positive discharge for a pairing to be kept (amendment 1)
MAX_RATE = 0.075        # pass: pooled and per-band rate at most this; pooled interval includes ALPHA (protocol)
CI_LEVEL = 0.95
N_BOOT = 2000


def us_sites(usgs_cache):
    return sorted({f.name.split("_")[1] for f in Path(usgs_cache).glob("dv_*.csv.gz")})


def us_flow(site, usgs_cache, day0, day1):
    """Daily discharge on days day0..day1 (days since 1970), gaps filled by linear interpolation of log Q; None if
    positive discharge covers less than MIN_COVER of the window."""
    f = next(Path(usgs_cache).glob(f"dv_{site}_*.csv.gz"))
    d = pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"])
    day = (pd.to_datetime(d["date"]) - ud.EPOCH).dt.days.to_numpy()
    q = d["q"].to_numpy(float)
    keep = (day >= day0) & (day <= day1) & (q > 0)
    days = np.arange(day0, day1 + 1)
    if np.unique(day[keep]).size < MIN_COVER * days.size:
        return None
    s = pd.Series(np.log(q[keep]), index=day[keep]).groupby(level=0).mean()
    return np.exp(np.interp(days, s.index.to_numpy(), s.to_numpy()))


def one(args):
    w, q, lab, sp, cache, usgs_cache, outdir = args
    f = outdir / "rows" / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = ud.load_series(w, q, sp, cache)
    rows = []
    if d is not None:
        _, t, y, _, _, _ = d
        day0, day1 = int(t.min()) - BURN, int(t.max())
        pos = t.astype(int) - day0
        X0 = np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2)])
        rng = np.random.default_rng(zlib.crc32(f"flow timescales R1 {lab} {sp}".encode()))
        for us in rng.choice(us_sites(usgs_cache), N_FLOWS, replace=False):
            qd = us_flow(us, usgs_cache, day0, day1)
            row = dict(site=lab, species=sp, us_site=str(us), n=int(t.size), kept=qd is not None)
            if qd is not None:
                A, masks, N = flow_bands(qd, day0)
                raw = np.column_stack([band_series(A, masks[k], N)[pos] for k in BAND_NAMES])
                mu, sd = raw.mean(0), raw.std(0)
                rec = dict(t=t, y=y, X0=X0, F=(raw - mu) / sd, A=A, masks=masks, N=N, pos=pos, mu=mu, sd=sd)
                for k in BAND_NAMES:
                    tag = f"R1 {lab} {sp} {us} {k}"
                    row[f"p_sur_{k}"], row[f"b_{k}"] = surrogate_p(rec, k, np.random.default_rng(
                        zlib.crc32(("sur " + tag).encode())))
                    row[f"p_fgta_{k}"] = fgta_p(rec, k, zlib.crc32(("fgta " + tag).encode()))
            rows.append(row)
    f.write_text(json.dumps(rows))
    return rows


def score(outdir):
    rows = [r for f in sorted((outdir / "rows").glob("*.json")) for r in json.loads(f.read_text())]
    df = pd.DataFrame(rows)
    k_df = df[df.kept]
    L_ = [f"Flow coupling by timescale, R1: LAWA North Island records with placebo US flows (amendment 1)",
          f"{df[['site', 'species']].drop_duplicates().shape[0]} records; {len(df)} pairings drawn, {len(k_df)} kept "
          f"(US discharge on at least {MIN_COVER:.0%} of the window's days); alpha = {ALPHA}",
          f"pass: pooled rate at most {MAX_RATE:.1%} with its {CI_LEVEL:.0%} interval (resampling whole records) "
          f"including {ALPHA:.0%}, and no band above {MAX_RATE:.1%}", ""]
    recs = [g for _, g in k_df.groupby(["site", "species"])]
    rng = np.random.default_rng(zlib.crc32(b"flow timescales R1 score"))
    idx = [rng.integers(0, len(recs), len(recs)) for _ in range(N_BOOT)]
    q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
    for m, name in METHODS.items():
        cols = [f"p_{m}_{k}" for k in BAND_NAMES]
        rej = [(g[cols].to_numpy() <= ALPHA) for g in recs]
        x = np.array([r.sum() for r in rej])
        nn = np.array([r.size for r in rej])
        rate = x.sum() / nn.sum()
        bs = [x[i].sum() / nn[i].sum() for i in idx]
        lo, hi = np.quantile(bs, q)
        band = {k: float(np.mean(k_df[f"p_{m}_{k}"] <= ALPHA)) for k in BAND_NAMES}
        ok = rate <= MAX_RATE and lo <= ALPHA <= hi and max(band.values()) <= MAX_RATE
        L_.append(f"{name:10s} pooled {100 * rate:.1f}% ({100 * lo:.1f}-{100 * hi:.1f}%), {nn.sum()} tests; by band "
                  + ", ".join(f"{k} {100 * v:.1f}%" for k, v in band.items()) + f"; {'PASS' if ok else 'FAIL'}")
        by_sp = k_df.groupby("species").apply(lambda g: np.mean(g[cols].to_numpy() <= ALPHA))
        L_.append(f"{'':10s} by constituent: " + ", ".join(f"{s} {100 * v:.1f}%" for s, v in by_sp.items()))
    return "\n".join(L_)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache, usgs_cache = Path(sys.argv[3]), Path(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    (outdir / "rows").mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, usgs_cache, outdir) for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, "placebo")]
    with ProcessPoolExecutor(workers) as ex:
        n = sum(len(r) > 0 for r in ex.map(one, jobs, chunksize=1))
    print(f"# {n} records", file=sys.stderr)
