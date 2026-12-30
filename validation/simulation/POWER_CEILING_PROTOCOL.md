# How much trend-detection power is left to gain? — protocol

Written before any code or result of this measurement. It changes nothing in the package; it decides whether one
method change (borrowing the persistence estimate from other sites) is worth a protocol of its own.

## The question

The trend test holds its level, and finds trends about as often as the alternatives at equal false positives. But it
must estimate the noise (β, the nugget and the scale) from the same record, and that costs power. How much? If the
noise were known, how much more often would a trend be found? And how much of that would come back if only β were
known, the part that borrowing from other sites could supply?

## Three tests on the same records

Every record is analysed by all three, so the comparisons are paired.

- **C, the package's test:** `signal_test` with its defaults (BMA statistic over the (β, η) grid, the null simulated
  at the REML fit with the trend, B = 199 replicates; B is lower than the default 499 to keep the run short, as in
  the robustness studies).
- **O2, β known:** the same test on an engine whose β grid holds only the true β. The nugget and the scale are still
  estimated, and the null is simulated in the same way. This is the most that borrowing β could give, if the
  borrowed value were exact.
- **O1, everything known:** GLS with the true covariance and a z-test on the known variance, rejecting at
  |z| > Φ⁻¹(1 − α/2). This is the most power any test calibrated under this model can have for a linear trend (the
  GLS estimator is the best linear unbiased one, and with known variance the z-test is uniformly most powerful
  unbiased).

## Records

- Monthly sampling with the §22 sampler (±10-day jitter, 15% of months missing), 10 or 20 years, new dates for every
  record.
- Mean model: intercept and two seasonal harmonics; the trend column is centred years.
- Noise drawn exactly from the model in contrast space, z = V_β diag(√(λ_β + η)) ε, σ² = 1, with β on the package's
  grid and η = f / (1 − f) for nugget share f. So every test sees data from the model's own family: this measures the
  cost of estimating the noise, not of getting its form wrong.
- Cells: β ∈ {0.5, 1.0, 1.5} × {10, 20} years with f = 0.25 (6 cells), plus β 1.0, 20 years with f = 0.5 (1 cell):
  7 cells.
- Per cell: 400 records with no trend, 300 with the trend θ₅₀ and 300 with θ₈₀. θ₅₀ and θ₈₀ are the trends that
  give O1 50% and 80% power at α = 0.05, from the mean GLS standard error over 50 pilot designs of the cell. That is
  a property of the design, computed before any test is run.
- Seeds: `zlib.crc32` of "power-ceiling " plus the cell label, the effect and the record number.

## What is reported

- For each test and cell: the false-positive rate at α = 0.05 (and 0.10); raw power at α = 0.05; and size-adjusted
  power, at the α* where that test rejects 5% of the cell's trend-free records (for O1, α* = α).
- The gaps at θ₈₀ and θ₅₀, size-adjusted, with 95% intervals from resampling records (paired):
  **G2 = O2 − C** (what borrowing β exactly could add) and **G1 = O1 − C** (the absolute ceiling). G1 − G2 is the
  cost of estimating the nugget and the scale, which borrowing β does not touch.

## Reading, fixed now

- **Borrowing β is worth a protocol** only if, in at least one cell, G2 at θ₈₀ exceeds 5 points (the margin used in
  every head-to-head of this package) with its 95% interval above 0. Its protocol would then target those cells and
  face its own checks: a borrowed β carries the regional spread between sites and, as the group studies showed,
  β̂'s dependence on the nugget share.
- **Otherwise** no protocol for it: within one record, power is close to what knowing β would give, and the remaining
  gap to O1 (if any) is the cost of estimating the nugget and the scale.
- The result is written up either way.

## Amendments

None yet.
