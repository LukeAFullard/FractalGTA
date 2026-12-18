# Out-of-sample test: protocol

Written and committed **before any data from these sites was downloaded**. The git history of this file is the
record of that. Results go in `RESULTS.md` next to this file, whatever they are.

## Why

Every real-river check so far uses the same 77–78 records (10 rivers, 9 in the Chesapeake Bay basin), and the
method's defaults were chosen while looking at them. A method can pass checks on the data it was developed on and
still fail elsewhere. This test applies the method, frozen, to rivers it has never seen.

## What is frozen

- The package `fgta_wq` and every validation script as of commit `428752d` (main, 2026-12-18). No change to the
  method, its defaults, the noise model, the flow terms or the bootstrap sizes. Only the list of sites and the
  directory the result tables are written to may change.
- The data rules of `validation/usgs/usgs_data.py`: samples 1995–2025 from the USGS Samples API, daily discharge
  from 1985 from NWIS, the same 8 constituents, the same tidying.
- The bootstrap sizes and seeds of the scripts: placebo B = 199, trend B = 299, site_report B = 499.

## Sites

The candidate sites are fixed below: long-term USGS river monitoring sites (mostly National Water Quality Network
large-river sites) outside the Chesapeake Bay and Kansas River basins, spread over the US, chosen from memory of
the network before any data were seen, and only where water quality and discharge are measured at the same site
number. **No site is added, removed or replaced after the first download.** A site or record that fails the rules
below is reported as excluded, with the reason.

| Site | River |
| :--- | :--- |
| 01100000 | Merrimack River below Concord River at Lowell, MA |
| 01184000 | Connecticut River at Thompsonville, CT |
| 01357500 | Mohawk River at Cohoes, NY |
| 01463500 | Delaware River at Trenton, NJ |
| 02089500 | Neuse River at Kinston, NC |
| 02198500 | Savannah River near Clyo, GA |
| 02320500 | Suwannee River at Branford, FL |
| 02358000 | Apalachicola River at Chattahoochee, FL |
| 03378500 | Wabash River at New Harmony, IN |
| 03612600 | Ohio River at Olmsted, IL |
| 04193500 | Maumee River at Waterville, OH |
| 05082500 | Red River of the North at Grand Forks, ND |
| 05330000 | Minnesota River near Jordan, MN |
| 05420500 | Mississippi River at Clinton, IA |
| 05586100 | Illinois River at Valley City, IL |
| 06329500 | Yellowstone River near Sidney, MT |
| 06610000 | Missouri River at Omaha, NE |
| 06934500 | Missouri River at Hermann, MO |
| 07022000 | Mississippi River at Thebes, IL |
| 08116650 | Brazos River near Rosharon, TX |
| 08313000 | Rio Grande at Otowi Bridge, NM |
| 09380000 | Colorado River at Lees Ferry, AZ |
| 11303500 | San Joaquin River near Vernalis, CA |
| 11447650 | Sacramento River at Freeport, CA |
| 12472800 | Columbia River below Priest Rapids Dam, WA |

Records: every site × constituent passing the existing rules (at least 100 sample dates; at most 40% censored for
the placebo test; the 68-record rule of `injected_trends.py` for the injected changes: log scale, at most 60%
censored).

## Tests and pass criteria

**1. Placebo test** (`trend_designs.py placebo`, the 12 placebos per record of `placebo_calibration.py`). For each of
the three `site_report` designs (as measured, flow-adjusted, flow- and storage-adjusted):

- P1. False-positive rate at α = 0.05 at most 7.5%, and its record-resampling 95% interval includes 5%.

**2. Injected known changes** (`injected_trends.py`, scenarios none, down, up, step; lowflow if time allows,
reported but not scored). For each of the three trend models:

- I1. Gradual change: the share found (mean of down and up) within 10 points of the mean power the records
  predicted for themselves.
- I2. Wrong-direction detections: at most 1% of the down and up runs.
- I3. Flow-normalised concentration change (down and up): median error within ±2 (log10 units × 100, about ±5%),
  interquartile range of the error no wider than 4.
- I4. Step scan: at most 10% of unchanged records show a step at p < 0.05, and at least 70% of the detected
  injected steps are dated within a year.

Reported without a criterion: step size coverage (known to be low, §14 of docs/validation.md), detection rates,
equivalence statements, the uncensored-record equivariance check.

## What follows from the result

A criterion that fails is reported as failed in `RESULTS.md`, `docs/validation.md` and the README, with its numbers.
It is not fixed by changing the method and re-running on these sites: these sites stop being out of sample once
the method is changed because of them. A fix would need its own new test data.
