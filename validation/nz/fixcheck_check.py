"""Does fgta_wq.fixcheck name falls that are really found 80% of the time? (FIXCHECK_PROTOCOL.md)

For each pair of nearby sites, indicator and pretend date (January 2012, 2016, 2020): fixcheck sees only the 8 years
before and plans for 4 years after. The real samples of the 4 years after are lowered by exactly the fall it named and
its own test is run. `found` should be 80%; `false_alarm` (nothing added) should be 5%.

  north CACHE [workers]        LAWA North Island pairs, on which the margin was set (needs lawa_data.py prep)
  sites CACHE                  list the South Island river sites, their sampling dates, and choose the pairs from
                               those dates alone (writes fixcheck/south_pairs.csv; thousands of small requests)
  south CACHE [workers]        the blind check on those pairs (fetches their samples on the first run)
  persistence CACHE [workers]  the same South Island cases with tests that ignore or simplify persistence (added
                               after the results)

Usage: python validation/nz/fixcheck_check.py north|sites|south|persistence CACHE [workers]
"""
from __future__ import annotations

import html
import itertools
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from fgta_wq import FractalEngine, fixcheck as fc  # noqa: E402
from fgta_wq.design import harmonics  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixcheck"
DATES = ("2012-01-01", "2016-01-01", "2020-01-01")
YEARS_BEFORE, YEARS_AFTER = 8, 4
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------------------------- North Island (LAWA)
LAWA = {"NH4": "Ammoniacal_nitrogen", "DRP": "Dissolved_reactive_phosphorus", "TP": "Total_phosphorus",
        "TN": "Total_nitrogen", "TON": "Total_oxidised_nitrogen", "ECOLI": "E_coli", "TURB": "Turbidity_NTU",
        "CLAR": "Clarity_BDISC"}
DISCHARGE = re.compile(r"(?:d/s|\bds\b|below|downstream).*(?:stp|ox ?pond|affco|ppcs|winstone|riverlands|fonterra|pncc)"
                       r"|sewage", re.I)
# (upstream, downstream) of discharges without a documented upgrade; the six with one were left out
PLANTS = [("HRC-00078", "LAWA-101948"), ("HRC-00080", "LAWA-101931"), ("HRC-00081", "LAWA-101932"),
          ("HRC-00083", "LAWA-101941"), ("HRC-00077", "LAWA-101925"), ("LAWA-101943", "LAWA-101942"),
          ("LAWA-101938", "LAWA-101937"), ("HRC-00086", "LAWA-101939"), ("HRC-00067", "LAWA-101953"),
          ("HRC-00064", "LAWA-101944"), ("HRC-00065", "LAWA-101934"), ("HRC-00066", "LAWA-101929"),
          ("HRC-00070", "LAWA-101956"), ("HRC-00085", "LAWA-101959"), ("LAWA-101958", "LAWA-101957"),
          ("HRC-00087", "LAWA-101960")]


def km(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return 6371 * np.hypot(la[:, None] - la, (lo[:, None] - lo) * np.cos((la[:, None] + la) / 2))


def north_pairs(cache):
    """Sites within 2 km in one catchment, neither at a discharge."""
    s = pd.read_csv(cache / "lawa" / "sites.csv", dtype=str).sort_values("LAWASiteID").reset_index(drop=True)
    cat = s.Catchment.fillna("").str.lower().str.replace(r"\b(?:river|stream|catchment)\b", "", regex=True).str.strip()
    c, p = cat.to_numpy(), s.SiteID.str.contains(DISCHARGE).to_numpy()
    near = np.triu((km(s.Latitude, s.Longitude) <= 2) & (c[:, None] == c), 1) & ~p[:, None] & ~p[None]
    return [(s.LAWASiteID[i], s.LAWASiteID[j]) for i, j in zip(*np.where(near))]


def read_north(cache, site, ind):
    f = cache / "lawa" / f"{site}__{LAWA[ind]}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, dtype=str).fillna("")
    x, sym = pd.to_numeric(d.value, errors="coerce"), d.censor.str.strip()
    d = pd.DataFrame({"day": pd.to_datetime(d.time.str[:10]), "v": np.where(sym == "<", "<", "") + x.astype(str)})
    return d[(sym != ">") & (x > 0)].drop_duplicates("day")


# ---------------------------------------------------------------------------------------------- South Island (councils)
SERVERS = {"ecan": "http://wateruse.ecan.govt.nz/WQAll.hts", "es": "http://odp.es.govt.nz/WQ.hts",
           "mdc": "https://hydro.marlborough.govt.nz/mdcwq.hts", "wcrc": "https://hilltop.wcrc.govt.nz/data.hts"}
NAMES = {"DRP": ["Dissolved Reactive Phosphorus", "Phosphorus (Dissolved Reactive)"],
         "NH4": ["Ammoniacal Nitrogen", "Ammonia - Nitrogen", "Nitrogen (Total Ammoniacal)"],
         "TP": ["Total Phosphorus", "Phosphorus (Total)"], "TN": ["Total Nitrogen", "Nitrogen (Total)"],
         "TON": ["Nitrite-Nitrate Nitrogen", "Nitrate-N Nitrite-N", "Nitrogen (Nitrate Nitrite)"],
         "ECOLI": ["E. coli", "E-Coli <CFU>"], "TURB": ["Turbidity", "Turbidity (Lab)"],
         "CLAR": ["Black Disc Clarity", "Clarity (Black Disc, Field)"]}
NOT_RIVER = re.compile(r"stp|sewage|oxidation|discharge|outfall|effluent|wwtp|bore|well\b|wairau valley|lake|lagoon"
                       r"|estuary|beach|harbour|\bbay\b|groundwater|rain|\bd/s\b|\bu/s\b.*(?:plant|works)|meat"
                       r"|dairy fact|freezing|fonterra|alliance|mill", re.I)
RIVER = re.compile(r"river|stream|creek|drain|brook|\bstm\b|\brv\b", re.I)


def get(server, tries=3, **q):
    url = SERVERS[server] + "?" + urllib.parse.urlencode({"Service": "Hilltop", **q}, quote_via=urllib.parse.quote)
    for i in range(tries):
        try:
            r = urllib.request.Request(url, headers={"User-Agent": "python"})
            return urllib.request.urlopen(r, timeout=60).read().decode("utf8", "ignore")
        except Exception:
            time.sleep(2 * (i + 1))
    return ""


def site_lists(cache):
    """River sites with a neighbour within 5 km, and what each holds from when to when (sites.csv, held.csv)."""
    f_sites, f_held = cache / "fixcheck" / "sites.csv", cache / "fixcheck" / "held.csv"
    if not f_held.exists():
        f_held.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for srv in SERVERS:
            s = get(srv, Request="SiteList", Location="LatLong")
            rows += [(srv, html.unescape(m[1]), float(m[2]), float(m[3])) for m in re.finditer(
                r'<Site Name="([^"]*)">\s*<Latitude>([-\d.]+)</Latitude>\s*<Longitude>([-\d.]+)</Longitude>', s)]
        k = pd.DataFrame(rows, columns=["srv", "site", "lat", "lon"])
        k = k[~k.site.str.contains(NOT_RIVER)]
        k = k[((k.srv != "ecan") | k.site.str.match(r"SQ\d+")) & ((k.srv != "mdc") | k.site.str.contains(RIVER))]
        for srv in ("ecan", "mdc"):                              # the long lists: only sites that ever held DRP
            s = get(srv, Request="SiteList", Measurement=NAMES["DRP"][0])
            k = k[(k.srv != srv) | k.site.isin({html.unescape(x) for x in re.findall(r'<Site Name="([^"]*)"', s)})]
        k = k[near(k).any(axis=1)]

        def one(a):
            out = []
            for ds in re.finditer(r'<DataSource Name="[^"]*"[^>]*>(.*?)</DataSource>',
                                  get(a[0], Request="MeasurementList", Site=a[1]), re.S):
                if "<DataType>WQData</DataType>" in ds[1]:
                    t = [re.search(rf"<{e}>([^<]+)", ds[1]) for e in ("From", "To")]
                    out += [(*a, html.unescape(m), *(x[1][:10] if x else "" for x in t))
                            for m in re.findall(r'<Measurement Name="([^"]*)"', ds[1])]
            return out
        with ThreadPoolExecutor(6) as ex:
            held = [r for o in ex.map(one, zip(k.srv, k.site)) for r in o]
        k.to_csv(f_sites, index=False)
        pd.DataFrame(held, columns=["srv", "site", "meas", "from", "to"]).to_csv(f_held, index=False)
    h = pd.read_csv(f_held, dtype=str)
    h = h[(h["to"] >= "2015") & (h["from"] <= "2017")]
    h = h[h["to"].str[:4].astype(int) - h["from"].str[:4].astype(int) >= 6]
    return pd.read_csv(f_sites, dtype={"site": str}), {a: set(g.meas) for a, g in h.groupby(["srv", "site"])}


def near(k, d=5):
    D = np.where(k.srv.to_numpy()[:, None] == k.srv.to_numpy(), km(k.lat, k.lon), 99)
    np.fill_diagonal(D, 99)
    return D <= d


def read_south(cache, srv, site, ind, held=None):
    f = cache / "fixcheck" / "samples" / f"{srv}__{urllib.parse.quote(site, safe='')}__{ind}.csv"
    if held is not None and not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for name in (n for n in NAMES[ind] if n in held.get((srv, site), ())):
            s = get(srv, Request="GetData", Site=site, Measurement=name, From="2004-01-01", To="2023-12-31")
            rows = re.findall(r"<E><T>([^<]+)</T>\s*<(?:Value|I1)>([^<]*)</(?:Value|I1)>", s)
            if rows:
                break
        pd.DataFrame([(t[:10], html.unescape(v).strip()) for t, v in rows], columns=["day", "v"]).to_csv(f, index=False)
    if not f.exists():
        return None
    d = pd.read_csv(f, dtype=str).drop_duplicates("day")
    return d.assign(day=pd.to_datetime(d.day)) if len(d) else None


def south_pairs(cache):
    """The closest pairs first, each site once: both sampled for DRP on the same day in at least 80% of the months of
    the shorter record, with at least 72 such months possible. Uses sampling dates only."""
    k, held = site_lists(cache)
    k = k[[bool(held.get(a, set()) & set(NAMES["DRP"])) for a in zip(k.srv, k.site)]]
    k = k[~k.site.str.contains(NOT_RIVER) & ((k.srv != "mdc") | k.site.str.contains(RIVER))]
    k = k[near(k).any(axis=1)].reset_index(drop=True)
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(lambda a: read_south(cache, *a, "DRP", held), zip(k.srv, k.site)))
    days = [set() if g is None else set(g.day) for g in got]
    months = [{(d.year, d.month) for d in q} for q in days]
    D, ok, used, P = km(k.lat, k.lon), near(k), set(), []
    for i, j in sorted(((i, j) for i in range(len(k)) for j in range(i) if ok[i, j]), key=lambda q: D[q]):
        if i in used or j in used or D[i, j] < .02:
            continue
        both, short = len({(d.year, d.month) for d in days[i] & days[j]}), min(len(months[i]), len(months[j]))
        if short >= 72 and both >= .8 * short:
            P.append((k.srv[i], k.site[i], k.site[j], round(D[i, j], 2), both))
            used |= {i, j}
    P = pd.DataFrame(P, columns=["srv", "a", "b", "km", "months"])
    P.to_csv(OUT / "south_pairs.csv", index=False)
    print(f"{len(P)} pairs {P.srv.value_counts().to_dict()}, median {P.km.median()} km apart")


# ---------------------------------------------------------------------------------------------- the check
def window(A, B, t0):
    """Same-day samples of the 8 years before and 4 after, or None if fewer than 80% of months have them."""
    if A is None or B is None:
        return None
    j = A.merge(B, on="day", suffixes=("_u", "_d")).sort_values("day")
    if len(j) < .8 * min(A.day.dt.to_period("M").nunique(), B.day.dt.to_period("M").nunique()):
        return None
    return j[(j.day >= t0 - pd.DateOffset(years=YEARS_BEFORE)) & (j.day < t0 + pd.DateOffset(years=YEARS_AFTER))]


def one_case(a):
    kind, cache, (srv, u, d), ind, t0 = a
    t0 = pd.Timestamp(t0)
    read = (lambda s: read_north(cache, s, ind)) if srv == "lawa" else (lambda s: read_south(cache, srv, s, ind))
    j = window(read(u), read(d), t0)
    if j is None or (j.day < t0).sum() < 36:
        return None
    past = j[j.day < t0]
    r = fc.check(past.day, past.v_u, past.v_d, years=YEARS_AFTER, higher_is_better=ind == "CLAR", find_years=False)
    if "need" not in r:
        return None
    x = fc.monthly_pairs(j.day, j.v_u, j.v_d)
    after = (x.day >= t0).to_numpy()
    if after.sum() < 36 or x.at_limit[after].mean() >= fc.MAX_AT_LIMIT:
        return None
    y = ((-1 if ind == "CLAR" else 1) * (x.down - x.up)).to_numpy()
    q = fc.step_test(x.t, y, x.t[after].min())
    named, needed = -np.log10(1 - r["need"] / 100), q.estimate + q.critical(.05) * q.se      # needed: just found
    return dict(kind=kind, source=srv, pair=f"{u}|{d}", indicator=ind, date=str(t0.date()),
                months_after=int(after.sum()), named=round(named, 5), needed=round(needed, 5), found=needed < named,
                false_alarm=q.p_boot < .05)


def share(R, col, n=4000):
    """Share with a 95% interval from resampling pairs."""
    G = np.array([[g[col].sum(), len(g)] for _, g in R.groupby("pair")], float)
    k = G[np.random.default_rng(1).integers(0, len(G), (n, len(G)))].sum(1)
    lo, hi = np.quantile(k[:, 0] / k[:, 1], [.025, .975])
    return f"{100 * R[col].mean():.1f}% ({100 * lo:.1f} to {100 * hi:.1f})"


def run(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame([r for r in ex.map(one_case, jobs, chunksize=4) if r])


def report(R):
    for kind, g in R.groupby("kind"):
        print(f"{kind}: {len(g)} cases, {g.pair.nunique()} pairs | found {share(g, 'found')} | "
              f"false alarms {share(g, 'false_alarm')}")
        for by in ("date", "indicator", "source"):
            m = g.groupby(by).found.mean()
            print(f"  found by {by}: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in m.items()))


def north(cache, workers):
    kinds = (("no discharge", north_pairs(cache)), ("discharge", PLANTS))
    jobs = [(k, cache, ("lawa", *p), i, t) for k, P in kinds for p, i, t in itertools.product(P, LAWA, DATES)]
    R = run(jobs, workers)
    R.to_csv(OUT / "north_rows.csv", index=False)
    print(f"# North Island, with the margin {fc.MARGIN} that was set on these cases")
    report(R)
    k = np.quantile(R.needed / (R.named / fc.MARGIN), .8)
    print(f"margin that finds 80% of all {len(R)} cases: {k:.3f}")


def south(cache, workers):
    P = pd.read_csv(OUT / "south_pairs.csv", dtype=str)
    todo = [(r.srv, s, i) for r in P.itertuples() for s in (r.a, r.b) for i in NAMES]
    held = site_lists(cache)[1]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda a: read_south(cache, *a, held) is None, todo))
    pairs = P[["srv", "a", "b"]].itertuples(index=False, name=None)
    R = run([("South Island", cache, p, i, t) for p, i, t in itertools.product(pairs, NAMES, DATES)], workers)
    R.to_csv(OUT / "south_rows.csv", index=False)
    print(f"# South Island, margin {fc.MARGIN} fixed beforehand")
    report(R)


# ---------------------------------------------------------------------------------------------- after the results
def ols_step(t, y, a, ar1):
    X = np.column_stack([np.ones(t.size), harmonics(t, 2), a])

    def fit(X, y):
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return b, y - X @ b
    b, e = fit(X, y)
    rho = np.corrcoef(e[1:], e[:-1])[0, 1]
    if ar1:                                                      # Prais-Winsten, samples taken as evenly spaced
        w = np.sqrt(1 - rho ** 2)
        X, y = np.vstack([w * X[:1], X[1:] - rho * X[:-1]]), np.r_[w * y[:1], y[1:] - rho * y[:-1]]
        b, e = fit(X, y)
    se = np.sqrt(e @ e / (y.size - X.shape[1]) * np.linalg.inv(X.T @ X)[-1, -1])
    return 2 * stats.t.sf(abs(b[-1] / se), y.size - X.shape[1]) < .05, rho


def simpler(a):
    cache, r = a
    t0, (u, d) = pd.Timestamp(r["date"]), r["pair"].split("|")
    j = window(read_south(cache, r["source"], u, r["indicator"]), read_south(cache, r["source"], d, r["indicator"]), t0)
    x = fc.monthly_pairs(j.day, j.v_u, j.v_d)
    t, after, out = x.t.to_numpy(float), (x.day >= t0).to_numpy(float), dict(pair=r["pair"], fgta_wq=r["false_alarm"])
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    for k, y in (("paired", (x.down - x.up).to_numpy()), ("downstream alone", x.down.to_numpy())):
        out[f"{k}: OLS"], out[f"{k}: lag-1"] = ols_step(t, y, after, False)
        out[f"{k}: AR(1)"] = ols_step(t, y, after, True)[0]
        out[f"{k}: beta"] = FractalEngine(t, y, X0, after[:, None]).fit(True).beta
    return out


def persistence(cache, workers):
    rows = pd.read_csv(OUT / "south_rows.csv", dtype={"pair": str}).to_dict("records")
    with ProcessPoolExecutor(workers) as ex:
        R = pd.DataFrame(list(ex.map(simpler, [(cache, r) for r in rows], chunksize=8)))
    print("# South Island cases, nothing added: share called a step at p < 0.05 (added after the results)")
    for c in ("fgta_wq", "paired: OLS", "paired: AR(1)", "downstream alone: OLS", "downstream alone: AR(1)"):
        print(f"{c:26s} {share(R, c)}")
    for c in ("paired: lag-1", "paired: beta", "downstream alone: lag-1", "downstream alone: beta"):
        print(f"{c:26s} median {R[c].median():.2f}, quartiles {R[c].quantile(.25):.2f} to {R[c].quantile(.75):.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("north", "sites", "south", "persistence"):
        sys.exit(__doc__)
    OUT.mkdir(exist_ok=True)
    cache_dir, n = Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    if sys.argv[1] == "sites":
        south_pairs(cache_dir)
    else:
        {"north": north, "south": south, "persistence": persistence}[sys.argv[1]](cache_dir, n)
