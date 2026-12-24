# Does `fixcheck` name falls that are really found? Protocol and results

`fgta_wq.fixcheck` says, before an upgrade: "after N years of samples, a fall of X% at the downstream site would be found
80% of the time". This checks that claim on real rivers.

Each part below was written on 23 December 2026 before the step it describes was run. It was done in a separate working
folder, so the dated commits are not in this repository's history. The text is condensed; the rules are unchanged.

## First check

**Method.** Pairs of nearby sites, sampled the same day, neither at a discharge: LAWA North Island sites within 2 km in one
catchment. Pretend dates January 2012, 2016 and 2020. The tool sees only the 8 years before the date and plans for 4 years
after. The real samples of the 4 years after are then lowered by exactly the fall the tool named, and its test is run.

- **C1, power:** found in 70% to 90% of cases, and the 95% interval (resampling pairs) includes 80%.
- **C2, false alarms:** with nothing added, flagged in at most 7.5%, and the 95% interval includes 5%.

Known beforehand: these pairs gave 5.7% false alarms in an earlier test with other dates and 8 years after. Also reported,
without a rule: 16 treatment plant and factory discharges without a documented upgrade.

**Result: failed.** That version planned both the paired test (downstream compared with upstream) and downstream alone, and
used whichever needed the smaller fall. Rows: `fixcheck/first_version_rows.csv`.

| | Cases | Found | False alarms |
| :--- | :---: | :---: | :---: |
| No discharge, test chosen by the tool | 472 (41 pairs) | 63% (57 to 69) | 7.6% (5.3 to 10.2) |
| the same, paired test only | 472 | 68% (62 to 74) | 5.9% (3.4 to 8.7) |
| the same, downstream only | 472 | 71% (66 to 77) | 6.8% (4.4 to 9.5) |
| Discharges, test chosen by the tool | 254 (16 pairs) | 66% (56 to 75) | 6.7% (3.3 to 10.3) |

Choosing the better-looking test flattered the result. The rest of the shortfall is the uncertainty of the noise estimated
from 8 years of monthly samples.

## Revision and second check

**Changes.** (1) Always the paired test. (2) The named fall is multiplied, on the log scale, by one margin: the value with which
the paired test finds 80% of all 726 North Island cases above. It came out at 1.257; 1.26 is used.

**Second check, on rivers not used before.** The margin was fixed before any of these values were downloaded.

- **Source:** the public servers of the South Island councils: Canterbury, Southland, Marlborough and West Coast (West Coast lists no
  usable samples for these years).
- **Pairs:** river sites within 5 km (2 km was expected to leave too few), both sampled for dissolved reactive phosphorus on the same day in
  at least 80% of the months of the shorter record. Names that mention a discharge are left out. Each site is used once,
  closest pairs first. Chosen from sampling dates only: 70 pairs, `fixcheck/south_pairs.csv`.
- **Dates, indicators and rules C1 and C2:** as before. Run once.

**Result: passed.** 403 cases from 37 pairs had enough samples.

| | Cases | Found (C1) | False alarms (C2) |
| :--- | :---: | :---: | :---: |
| South Island | 403 (37 pairs) | 81.6% (77.6 to 85.7) | 6.7% (3.8 to 10.1) |

## Added after the results

The same 403 cases, nothing added, with simpler step tests (`fixcheck/persistence_output.txt`): ordinary regression calls
32% of them a step at p < 0.05, and AR(1) errors 26%, against 6.7% here. The lag-1 correlation of the paired values is small
(median 0.08), but their persistence is not (median β 0.70, against 0.78 for downstream alone).

## Limits

- The South Island pairs are nearby river sites, not known discharges. They may lie on different streams. The margin was
  set partly on discharges, but no discharge was in the blind check.
- Some "false alarms" may be real changes that nobody recorded.
- Monthly sampling, 8 years before and 4 after. Other plans are not checked.

The runs were repeated with the script in this folder (`fixcheck_check.py`), which gives the same cases and answers.
