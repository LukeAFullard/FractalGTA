# Instructions for AI assistants working on this repository

Follow CONTRIBUTING.md. In particular:

- **No hard-coded levels or thresholds.** Every confidence level, alpha, band level, power, critical value and decision
  threshold is a documented argument with a default; quantiles are computed exactly (`chi2.ppf`, `norm.ppf`), never
  typed as 1.92 or 1.96; printed text shows the level actually used. `tests/test_levels.py` must pass.
- **No method change without a reason given in advance:** theory first, a protocol written before code and results,
  a test on fresh data or seeds, and any decision made after seeing results reported as an amendment.
