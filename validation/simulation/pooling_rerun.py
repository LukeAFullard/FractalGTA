"""The documented regional results with more draws, beside the earlier ones and a second seed
(POOLING_WEIGHTS_PROTOCOL.md, amendment 15).

Usage: python pooling_rerun.py > pooling_weights/rerun_output.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

V = Path(__file__).resolve().parents[1]
ALPHA, MOVED = 0.05, 0.2                      # level of the tests; listed if the estimate moves by more than this (SE)
START = 499                                   # draws of the first run (amendment 15)
LIMIT = {"common": 0.05, "random": 0.10}      # largest accepted SD between seeds, in standard errors
RUNS = {"Chesapeake (B = 499 before)": (V / "usgs", "B499", ["species", "test"]),
        "North Island (B = 199 before)": (V / "nz" / "lawa", "B199", ["region", "species"])}


def read(d, tag, keys):
    return pd.read_csv(d / f"regional_rows{'_' + tag if tag else ''}.csv", keep_default_na=False, na_values=["", "nan", "NaN"]).set_index(keys)


def p_text(p, digits=4):
    """A p-value with the digits given; below the last digit it is shown as a bound, never as zero."""
    return f"{p:.{digits}f}" if p >= 10.0 ** -digits else f"<{10.0 ** -digits:.{digits}f}"


def to_fit(r, old, m):
    """The earlier estimate in the units of the fit: % per decade back to log10 per year (the rest per decade)."""
    new = r[f"{m}_est_fit"]
    pct = np.isclose(100 * (10 ** (10 * new) - 1), r[f"{m}_est"], rtol=1e-6, atol=1e-9)
    return np.where(pct, np.log10(1 + old[f"{m}_est"] / 100) / 10, old[f"{m}_est"] / 10)


for name, (d, tag, keys) in RUNS.items():
    new, old, two = read(d, "", keys), read(d, tag, keys), read(d, "second", keys)
    assert new.index.equals(old.index) and new.index.equals(two.index)
    print(f"\n=== {name}: {len(new)} tests; draws now {new.B.min()} to {new.B.max()}, median {new.B.median():g}; "
          f"{(new.B > START).sum()} needed more than {START}")
    for m in LIMIT:
        se = new[f"{m}_se_fit"]
        sd = np.sqrt(np.mean(((new[f"{m}_est_fit"] - two[f"{m}_est_fit"]) / se) ** 2) / 2)
        big = ((new[f"{m}_est_fit"] - two[f"{m}_est_fit"]) / se).abs().max()
        move = (new[f"{m}_est_fit"] - to_fit(new, old, m)) / se
        side = (new[f"{m}_p"] <= ALPHA) != (old[f"{m}_p"] <= ALPHA)
        border = (new[f"{m}_p"] <= ALPHA) != (two[f"{m}_p"] <= ALPHA)
        print(f"\n{m}: p <= {ALPHA:g} in {(old[f'{m}_p'] <= ALPHA).sum()} before, {(new[f'{m}_p'] <= ALPHA).sum()} now, "
              f"{(two[f'{m}_p'] <= ALPHA).sum()} with the second seed")
        print(f"    SD between seeds now {sd:.3f} SE (limit {LIMIT[m]:g}): {'PASS' if sd <= LIMIT[m] else 'FAIL'}; largest difference {big:.2f} SE")
        print(f"    moved from before: root mean square {np.sqrt(np.mean(move ** 2)):.2f} SE, largest {move.abs().max():.2f} SE")
        for k in new.index[side | border | (move.abs() > MOVED)]:
            why = [w for w, s in (("CROSSES", side[k]), ("borderline", border[k])) if s]
            print(f"    {' / '.join(map(str, k)):32s} {old.loc[k, f'{m}_est']:+8.3g} (p {old.loc[k, f'{m}_p']:.3f}) -> {new.loc[k, f'{m}_est']:+8.3g} "
                  f"(p {p_text(new.loc[k, f'{m}_p'])}); second seed {two.loc[k, f'{m}_est']:+8.3g} (p {p_text(two.loc[k, f'{m}_p'])}); "
                  f"moved {move[k]:+.2f} SE  {' '.join(why)}")
