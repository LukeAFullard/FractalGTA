"""New records for validation/nz/FLOW_MISSES_PROTOCOL.md: download, and build the pairs of decades.

Usage
    python flow_misses_data.py sites-us RAW             USGS river sites with a nutrient sampled often in both decades
    python flow_misses_data.py us RAW                   their samples (Water Quality Portal) and daily flow (NWIS)
    python flow_misses_data.py england RAW              Environment Agency samples near NRFA gauges, and daily flow
    python flow_misses_data.py pairs RAW OUT [RADIUS_KM [MAX_ND]]    counts, and OUT/flow_pairs.pkl
Sources: US Geological Survey; Environment Agency (Open Government Licence v3.0); National River Flow Archive, UKCEH.
"""
from __future__ import annotations

import csv
import io
import json
import pickle
import re
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "usgs"), str(HERE.parent)]
AGENT = "fgta-wq-research/0.1"
WQP = "https://www.waterqualitydata.us/data"
NWIS = "https://waterservices.usgs.gov/nwis"
EA = "https://environment.data.gov.uk/water-quality"
NRFA = "https://nrfaapps.ceh.ac.uk/nrfa/ws"
STATES = [f"{i:02d}" for i in range(1, 57) if i not in (3, 7, 14, 43, 52)]
US_CODES = {"00631": "Nitrate", "00618": "Nitrate", "00665": "Total Phosphorus", "00671": "Orthophosphate, filtered",
            "80154": "Suspended sediment concentration", "00600": "Total Nitrogen", "62855": "Total Nitrogen",
            "00530": "Total suspended solids", "00680": "Total organic carbon", "00681": "Dissolved organic carbon"}
EN_CODES = {"0116": "Oxidised nitrogen", "0180": "Orthophosphate"}
WINDOWS = {"us": (("2002-10-01", "2012-09-30"), ("2012-10-01", "2022-09-30")),
           "en": (("2000-01-01", "2009-12-31"), ("2010-01-01", "2019-12-31"))}
MAX_RADIUS = 2.0                             # km; the download covers the first extension of the protocol
MIN_FLOW_DAYS = 0.95                         # share of days with a flow above zero, from three years before the first sample
BURN_DAYS = 3 * 365
GENERIC = r"\b(river|brook|beck|stream|burn|water|upper|lower|little|great|north|south|east|west)\b"


def curl(url, *more, ok=lambda r: bool(r)):
    for k in range(5):
        r = subprocess.run(["curl", "-sg", "--compressed", "-m", "110", "-A", AGENT, *more, url], capture_output=True, text=True).stdout
        if ok(r):
            return r
        time.sleep(2 * (k + 1))
    raise OSError(f"no usable answer from {url[:160]}")


# ---------------------------------------------------------------- United States
def sites_us(raw):
    def one(s):
        r = curl(f"{WQP}/summary/monitoringLocation/search?statecode=US%3A{s}&providers=NWIS&siteType=Stream"
                 "&characteristicType=Nutrient&summaryYears=all&dataProfile=periodOfRecord&mimeType=csv",
                 ok=lambda r: r.startswith("Provider"))
        c = {}
        for x in csv.DictReader(io.StringIO(r)):
            y = int(x["YearSummarized"] or 0)
            w = 0 if 2003 <= y <= 2012 else 1 if 2013 <= y <= 2022 else None
            if w is not None:
                c.setdefault((x["MonitoringLocationIdentifier"][5:], x["CharacteristicName"]), [0, 0])[w] += int(x["ActivityCount"])
        return {k[0]: s for k, v in c.items() if min(v) >= 60}
    with ThreadPoolExecutor(6) as ex:
        S = {k: v for r in ex.map(one, STATES) for k, v in r.items()}
    import usgs_data as ud
    used = {s for w, q, _ in ud.SITES + ud.HOLDOUT_SITES for s in (w, q)}
    S = {k: v for k, v in S.items() if k not in used}
    (raw / "us_sites.json").write_text(json.dumps(S))
    print(len(S), "sites")


def fetch_us(raw):
    S = sorted(json.loads((raw / "us_sites.json").read_text()))
    (raw / "us_flow").mkdir(exist_ok=True)

    def flow(s):
        f = raw / "us_flow" / f"{s}.csv"
        if f.exists():
            return
        r = curl(f"{NWIS}/dv/?format=rdb&sites={s}&parameterCd=00060&statCd=00003&startDT=1985-10-01&endDT=2022-09-30&siteStatus=all",
                 ok=lambda r: r.startswith("#") or "No sites" in r or "404" in r[:400])
        L = [x.split("\t") for x in r.splitlines() if x and not x.startswith("#")]
        if len(L) < 3 or "agency_cd" not in L[0]:
            f.write_text("day,q\n")
            return
        j = [i for i, h in enumerate(L[0]) if h.endswith("00060_00003")]
        rows = []
        for x in L[2:]:
            v = next((x[i] for i in j if i < len(x) and re.fullmatch(r"-?[\d.]+", x[i])), None)
            if v is not None:
                rows.append(f"{x[2]},{v}")
        f.write_text("day,q\n" + "\n".join(rows) + "\n")

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(flow, S))
    T = [s for s in S if (raw / "us_flow" / f"{s}.csv").stat().st_size > 50]
    print(len(T), "sites with daily flow", flush=True)
    keep = ["MonitoringLocationIdentifier", "USGSPCode", "ActivityStartDate", "ActivityStartTime/Time", "ActivityTypeCode",
            "ActivityMediaSubdivisionName", "ResultMeasureValue", "ResultDetectionConditionText", "MeasureQualifierCode",
            "ResultStatusIdentifier", "DetectionQuantitationLimitMeasure/MeasureValue"]

    def samples(ch):
        f = raw / f"us_samples_{ch[0]}.csv"
        if f.exists():
            return
        r = curl(f"{WQP}/Result/search?" + "&".join(f"siteid=USGS-{s}" for s in ch)
                 + "&startDateLo=10-01-2002&startDateHi=09-30-2022&pCode=" + ";".join(US_CODES)
                 + "&mimeType=csv&dataProfile=resultPhysChem", ok=lambda r: r.startswith("OrganizationIdentifier") and r.rstrip().endswith(("NWIS", "ProviderName")))
        pd.read_csv(io.StringIO(r), dtype=str, keep_default_na=False)[keep].to_csv(f, index=False)

    with ThreadPoolExecutor(5) as ex:
        list(ex.map(samples, [T[i: i + 4] for i in range(0, len(T), 4)]))


# ---------------------------------------------------------------- England
def ea(path, **q):
    u = f"{EA}{path}?" + urllib.parse.urlencode(q)
    return json.loads(curl(u, "-H", "Accept: application/ld+json", "-H", "API-Version: 1", ok=lambda r: r.startswith('{"@context"')))


def river(name):
    return re.sub(r"\s+", " ", re.sub(GENERIC, "", name.lower())).strip() or name.lower()


def fetch_england(raw):
    f = raw / "nrfa_stations.csv"
    if not f.exists():
        f.write_text(curl(f"{NRFA}/station-info?station=*&format=csv&fields=id,name,river,easting,northing,gdf-start-date,gdf-end-date,"
                          "measuring-authority-id,hydrometric-area", ok=lambda r: r.startswith("id,")))
    G = [g for g in csv.DictReader(open(f)) if g["measuring-authority-id"].startswith("EA") and g["gdf-start-date"] < "1999"
         and g["gdf-end-date"] >= "2019-12-31"]
    print(len(G), "gauges", flush=True)

    def points(g):
        h = raw / "en_points" / f"{g['id']}.json"
        if not h.exists():
            e, n = float(g["easting"]), float(g["northing"])
            d = ea("/sampling-point", limit=250, easting=int(e), northing=int(n), radius=MAX_RADIUS, samplingPointType="F6")
            out = []
            for m in d["member"]:
                x, y = map(float, re.search(r"POINT\(([\d.]+) ([\d.]+)\)", m["geometry"]["asWKT"]).groups())
                if river(g["river"]) in m["prefLabel"].lower():
                    out.append(dict(point=m["notation"], label=m["prefLabel"], km=float(np.hypot(x - e, y - n)) / 1000))
            h.write_text(json.dumps(out))
        return json.loads(h.read_text())

    def samples(a):
        h = raw / "en_samples" / f"{a[0]}_{a[1]}.json"
        if h.exists():
            return
        rows, k = [], 0
        while True:
            d = ea(f"/sampling-point/{a[0]}/observation", limit=250, skip=k, determinand=a[1], dateFrom="2000-01-01", dateTo="2019-12-31")
            for x in d["member"]:
                s = x["hasSample"]
                rows.append([x["phenomenonTime"], str(x["hasSimpleResult"]), str(x.get("hasUnit")), s["sampleMaterialType"]["notation"]])
            k += 250
            if k >= d["totalItems"]:
                break
        h.write_text(json.dumps(rows))

    def flow(i):
        h = raw / "en_flow" / f"{i}.csv"
        if not h.exists():
            h.write_text(curl(f"{NRFA}/time-series?format=nrfa-csv&data-type=gdf&station={i}", ok=lambda r: "data" in r[-200000:] or len(r) > 500))

    for d in ("en_points", "en_samples", "en_flow"):
        (raw / d).mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        P = dict(zip([g["id"] for g in G], ex.map(points, G)))
        todo = sorted({(p["point"], c) for v in P.values() for p in v for c in EN_CODES})
        print(len(todo), "point-variables", flush=True)
        list(ex.map(samples, todo))
        list(ex.map(flow, [i for i, v in P.items() if v]))


# ---------------------------------------------------------------- pairs of decades
def read_flow(f, country):
    if country == "us":
        d = pd.read_csv(f, parse_dates=["day"])
    else:
        L = [x.split(",") for x in open(f) if re.match(r"\d{4}-\d\d-\d\d,", x)]
        d = pd.DataFrame(dict(day=pd.to_datetime([x[0] for x in L]), q=pd.to_numeric([x[1].strip() for x in L], errors="coerce")))
    return d[d.q > 0].drop_duplicates("day").sort_values("day").reset_index(drop=True)


def windows(d, country, max_nd):
    """Monthly values of both decades as decade_misses.py takes them, or the reason why not. Non-detects: none allowed by
    default; otherwise up to the share max_nd of each decade's months, entered at half their limit."""
    import trend_continuation as tc
    out, nd = [], []
    for a, b in WINDOWS[country]:
        w = d[(d.time >= a) & (d.time < pd.Timestamp(b) + pd.Timedelta(days=1))]
        m = tc.monthly(w.assign(value=np.where(w.censored, w.value / 2, w.value), nd=w.censored, censored=False), a, b)
        if m is None or len(m) < 60:
            return "fewer than 60 months"
        if (max_nd == 0 and w.censored.any()) or m.nd.mean() > max_nd:
            return "non-detects"
        out.append(m), nd.append(int(m.nd.sum()))
    return out, nd


def records_us(raw):
    S = json.loads((raw / "us_sites.json").read_text())
    D = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(raw.glob("us_samples_*.csv"))], ignore_index=True)
    D = D[~D.ActivityTypeCode.str.startswith("Quality Control") & D.ActivityMediaSubdivisionName.isin(["Surface Water", ""])]
    D["censored"] = D.ResultDetectionConditionText != ""
    lim = pd.to_numeric(D["DetectionQuantitationLimitMeasure/MeasureValue"], errors="coerce")
    D["value"] = pd.to_numeric(D.ResultMeasureValue, errors="coerce").where(~D.censored, lim)
    clock = D["ActivityStartTime/Time"].where(D["ActivityStartTime/Time"].str.match(r"\d\d:\d\d:\d\d$"), "12:00:00")
    D["time"] = pd.to_datetime(D.ActivityStartDate + " " + clock)
    D = D[D.censored | D.value.notna()]
    D["site"] = D.MonitoringLocationIdentifier.str[5:]
    for (s, v), g in D.groupby(["site", D.USGSPCode.map(US_CODES)]):
        yield s, v, S[s], raw / "us_flow" / f"{s}.csv", [(c, x) for c, x in g.groupby("USGSPCode")]


def records_en(raw, radius):
    G = {g["id"]: g for g in csv.DictReader(open(raw / "nrfa_stations.csv"))}
    near = {}                                                       # a point belongs to its nearest gauge
    for f in sorted((raw / "en_points").glob("*.json")):
        for p in json.loads(f.read_text()):
            if p["km"] <= radius and p["km"] < near.get(p["point"], (np.inf,))[0]:
                near[p["point"]] = (p["km"], f.stem)
    by = {}
    for p, (_, i) in sorted(near.items()):
        by.setdefault(i, []).append(p)
    for i, pts in sorted(by.items()):
        for c, v in EN_CODES.items():
            best = None
            for p in pts:
                R = [r for r in json.loads((raw / "en_samples" / f"{p}_{c}.json").read_text()) if r[3] == "2AZZ" and r[2] == "mg/l"]
                if best is None or len(R) > len(best[1]):
                    best = p, R
            if not best or not best[1]:
                continue
            R = pd.DataFrame(best[1], columns=["time", "text", "unit", "material"])
            R["censored"] = ~R.text.str.match(r"^[\d.]")
            R["value"] = pd.to_numeric(R.text.str.lstrip("<>"), errors="coerce")
            R["time"] = pd.to_datetime(R.time)
            yield best[0], v, G[i]["hydrometric-area"], raw / "en_flow" / f"{i}.csv", [(c, R[R.value.notna()])]


def pairs(raw, out, radius=1.0, max_nd=0.0):
    import decade_misses as dm
    seen = json.loads((raw / "seen_sites.json").read_text())        # sites of the last study, for the separate report
    P, why = [], {}
    for country, R in (("us", records_us(raw)), ("en", records_en(raw, radius))):
        for site, v, region, ff, versions in R:
            got = [(c, windows(d, country, max_nd)) for c, d in versions]
            ok = [(sum(map(len, w[0])), c, w) for c, w in got if not isinstance(w, str)]
            if not ok:
                r = got[0][1] if len(got) == 1 or any("fewer" in w for _, w in got) else "non-detects"
                why[country, r] = why.get((country, r), 0) + 1
                continue
            _, code, (ms, nd) = max(ok, key=lambda x: x[:2])
            q = read_flow(ff, country)
            first, last = ms[0].time.iloc[0].normalize(), ms[1].time.iloc[-1].normalize()
            a = first - pd.Timedelta(days=BURN_DAYS)
            if q.empty or q.day.iloc[0] > a or q.day.iloc[-1] < last or ((q.day >= a) & (q.day <= last)).sum() < MIN_FLOW_DAYS * ((last - a).days + 1):
                why[country, "flow"] = why.get((country, "flow"), 0) + 1
                continue
            p = dm.pair(country, f"{country}_{site}_{v}", site, v, f"{country}{region}", *ms)
            p.update(code=code, nd=nd, seen=site in seen, q=((q.day - pd.Timestamp("1970-01-01")).dt.days.to_numpy(), q.q.to_numpy(float)))
            P.append(p)
    print("left out:", why)
    for c in ("us", "en"):
        X = pd.DataFrame([dict(site=p["site"], v=p["indicator"], region=p["region"], seen=p["seen"]) for p in P if p["country"] == c])
        print(c, len(X), "pairs", X.site.nunique(), "sites", X.region.nunique(), "regions;", int(X.seen.sum()), "at sites of the last study;",
              X.v.value_counts().to_dict())
    print("TOTAL", len(P))
    out.mkdir(parents=True, exist_ok=True)
    (out / "flow_pairs.pkl").write_bytes(pickle.dumps(P))


def main():
    stage, raw = sys.argv[1], Path(sys.argv[2])
    raw.mkdir(parents=True, exist_ok=True)
    if stage == "pairs":
        pairs(raw, Path(sys.argv[3]), *map(float, sys.argv[4:6]))
    else:
        {"sites-us": sites_us, "us": fetch_us, "england": fetch_england}[stage](raw)
    print("done", stage, flush=True)


if __name__ == "__main__":
    main()
