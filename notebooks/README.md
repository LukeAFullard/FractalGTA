# FGTA Colab experiments: a step-by-step guide

These notebooks run the studies added to the plan after the 2026-12-05 audit (plan v5.3, amendments A10–A15). They are designed for **free Google Colab** (CPU only, 2 cores). Results are saved to Google Drive as each batch finishes, so a disconnected session loses at most one batch.

| Notebook | Question | Quick run | Full run |
| :--- | :--- | :--- | :--- |
| `00_setup_and_smoke` | Does everything install, pass its tests, and run at the expected speed? | ~5 min | — |
| `01_beta_recovery` | Can FGTA recover a known β from one record? Are its β intervals honest? How does it compare with Lomb–Scargle and Haar? How do β and a trend interact? | ~25 min | 3–5 h |
| `02_scaling_breaks` | What happens to trend tests when β changes at a frequency? Can the break be detected? | ~45 min | +2 h (burst mask) |
| `03_calibration_pilot` | Are FGTA's tests the right size? How bad are Mann–Kendall and OU-GLS? Do the Case B intervals cover? | ~2 h | +3 h (full Case B bootstrap) |
| `04_real_data_beta` | Do FGTA's β estimates for Plynlimon (and NZ) solutes agree with Kirchner & Neal (2013)? | ~10 min per file | — |
| `05_final_calibration` | Final false-positive rates, power and interval coverage for FGTA and competitors (run in parts: one notebook per part in `05_parts/`) | — | A1, A2, B1, B2, C: 1.5–3 h each; optional D, E: 2–2.5 h each |

## 1. Open a notebook in Colab

**Option A (direct link).** Open one of these links:

- <https://colab.research.google.com/github/LukeAFullard/FractalGTA/blob/claude/zen-goldberg-kh28ci/notebooks/00_setup_and_smoke.ipynb>
- Replace `00_setup_and_smoke` with `01_beta_recovery`, `02_scaling_breaks`, `03_calibration_pilot` or `04_real_data_beta` for the others.

**Option B (menu).** In Colab choose **File → Open notebook → GitHub**, enter `LukeAFullard/FractalGTA`, pick the branch `claude/zen-goldberg-kh28ci`, and select a notebook.

Once the branch is merged into `main`, use `main` in the link and in the `BRANCH =` line of the setup cell.

## 2. Run order

1. **`00_setup_and_smoke`** first, once. When asked, allow Google Drive access. Results go to `MyDrive/FGTA_results/`. Check that:
   - the tests print `passed` with no failures;
   - the speed check prints about **1–2 ms per evaluation**. If it prints more than 10 ms, use **Runtime → Restart session** and run the setup cell again before anything else;
   - the worked example gives β = 1.15 with interval [0.92, 1.62] (the true value, 1.4, is inside it; see the note under the example).
2. **`01`, `02` and `03`** are independent. You can open them in separate browser tabs and run them at the same time. Each Colab tab gets its own machine.
3. **`04`** needs data that you download yourself (instructions are inside the notebook).
4. **`05`** gives the reportable calibration numbers. Colab gives one runtime per notebook file, so open the per-part copies `05_parts/05_A1.ipynb`, `05_A2`, `05_B1`, `05_B2`, `05_C` (optionally `05_D`, `05_E`) in separate tabs, choose Runtime → Run all in each, then run the summary section once (in any of them) and paste the output.

In every notebook, run the cells in order with **Runtime → Run all**, or step through with Shift+Enter. Each notebook has a `QUICK = True` switch at the top of its experiment cell. Start with the quick setting, check the output makes sense, then switch to `QUICK = False` for the version to report.

## 3. If Colab disconnects

Re-open the notebook, run the setup cell, then re-run the experiment cell you were on. It reads the CSV in `FGTA_results/`, skips everything already done, and continues. Each replicate's random seed comes from its cell and replicate number, so the resumed results are identical to an uninterrupted run. To restart a study from scratch, delete its CSV from Drive.

## 4. What to send back

Each notebook ends with a cell that prints its summary tables. Paste that output into the chat, or share the `FGTA_results` folder. Each notebook's final section states the decision its numbers feed into, for example whether to proceed to the full 96-cell benchmark, or whether a scaling-break check becomes mandatory before trend reporting.

## 5. Tips

- **Keep the tab open.** Free Colab disconnects after a period of inactivity and has a session limit of several hours. Long runs are resumable, so split them over sessions if needed.
- **No GPU needed.** These are CPU workloads; a GPU runtime gives no speedup.
- **Threads.** The setup cell limits BLAS to one thread and uses both cores as separate worker processes. That is about 10× faster than the default for these matrix sizes. Don't remove it.
- **Bigger machines.** On Colab Pro or a local workstation, set `N_JOBS` to the number of cores after the setup cell. Results are identical; only the speed changes.
- **Running locally instead.** `pip install -e .` in the repository, set `OMP_NUM_THREADS=1`, and run the notebooks in Jupyter. Set `USE_DRIVE = False` and the `ROOT` path in the setup cell.
