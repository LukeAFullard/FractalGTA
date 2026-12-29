# Contributing

fgta_wq is written to be defended in peer review. Every change follows these rules.

## 1. No hard-coded levels or thresholds

A confidence level, test level (alpha), band level, power, critical value or decision threshold is never written into
the code as a bare number. Each is a documented argument that the user can set, with the usual value as its default.

- **Arguments, not literals.** `def f(..., alpha=0.05, level=None)`: `level` defaults to `1 - alpha` where an interval
  and a test must agree. Inside the function the value is used through the argument, never retyped.
- **Exact quantiles, not rounded ones.** Write `chi2.ppf(level, 1) / 2` and `norm.ppf(1 - alpha / 2)`, not `1.92` and
  `1.96`.
- **Printed text follows the level.** Statements and tables print the level they were computed at
  (`f"{100 * level:g}% interval"`), never a fixed "95%".
- **Results keep what other levels need.** A result object that reports an interval also offers `interval(level)` or
  `ci(level)` (from the stored profile, posterior or bootstrap draws), so no rerun is needed for another level.
- **Field names that state a level** (`ci95`, `beta_post_ci90`) hold exactly that level; any other level comes from
  the method.
- **Named constants** are allowed only at module level, in UPPERCASE, with a comment that says what they are, and are
  used only as defaults or as numerical safeguards (for example keeping a correlation matrix positive definite).
- **Definitions are not levels.** t90 (time to 10% remaining), optimiser starting values, search grids and figure
  layout are marked `# level-ok: <reason>` on the line.

`tests/test_levels.py` enforces this: it fails on the usual level and critical-value literals anywhere in
`src/fgta_wq` outside the allowed places, on fixed "95%" or "90%" labels in printed text, and it checks that
changing each level changes the result while the default equals asking for that level explicitly.

## 2. Every method change needs a reason given in advance

- A theoretical reason for the change, written down before any result is seen.
- A protocol in `validation/` written before the code and the runs: what will be checked, on which data, and the
  pass and fail rules.
- A test on data or random seeds not used to develop the change.
- Anything decided after results are seen is reported as an amendment, with its date and reason.

A change that fails its protocol is not added. Its failure is reported in `docs/validation.md`.

## 3. Tests and documentation

- `python -m pytest -q tests` passes before every commit.
- New arguments are documented in the docstring and in `docs/api.md`.
- Validation results go in `docs/validation.md`, with the script that produced them.
