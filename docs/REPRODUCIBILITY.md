# Reproducibility record

How to rerun the project, what makes the results repeatable, and what happened when the full pipeline was rerun from a fresh clone.

## Rerun it yourself

```bash
git clone <repository> thesis && cd thesis
python3.13 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run_pipeline.py --output reproduction --compare
```

`reproduction/logs/` then holds one log per stage, `run_summary.json` (versions, git commit, duration and status of every stage) and
`reproduction_report.md` (the file-by-file comparison with the frozen results). If a run is interrupted, continue with
`--from <stage>`; every stage reads only files that earlier stages wrote.

## Environment

* Python 3.13.18 on Linux x86_64 (glibc 2.39); two CPU cores and 8 GB of memory are enough.
* `requirements.txt` pins the eight direct dependencies; `requirements-lock.txt` pins all 29 packages of the tested environment.
* Every run records the versions it used in `logs/run_summary.json`.

## Sources of randomness

| Source | How it is fixed | Where |
|---|---|---|
| Random Forest and XGBoost fits | seeds 42, 1, 2, 3, 4 | `config.SEEDS` |
| XGBoost threading | `n_jobs=1`, so the sum over trees is always taken in the same order | `models.build_estimator` |
| Random Forest threading | seeded trees; predictions averaged over threads (identical in every rerun so far) | `models.build_estimator` |
| Moving-block bootstrap, Sprint 4 inference | seed 2026 | `inference.moving_block_ci` |
| Sprint 5 resampling | seed 2026 | `sprint5_common.SEED` |
| HARMONIE audit sample | seed 2026 | `audit_harmonie_provenance.py` |
| Sprint 6 permutations | seed 2026, one stream per window and method | `sprint6_explain.PFI_SEED` |
| Jitter in the SHAP figure | seed 6 | `sprint6_figures.fig_shap` |
| Python hashing | `PYTHONHASHSEED=0` for every stage | `run_pipeline.py` |

## Data

All inputs are in `data/` (see `data/README.md`). The raw subsets in `data/raw/` are listed with SHA-256 hashes in
`data/raw/MANIFEST.csv`, together with the hash of the original download they were cut from. They rebuild the modelling table
byte for byte (SHA-256 `445e6bbb...3cf3`). The cached CBS and Energy-Charts downloads are shipped, so no stage needs the network.

## Clean-room rerun, 11 November 2026

Procedure: a fresh `git clone` of commit `91aa47a` (branch `sprint6`), a new virtual environment installed from
`requirements-lock.txt` (`pip freeze` matched the lock file exactly), no network access needed, then
`python run_pipeline.py --output <new folder> --compare`.

Result: all 27 stages finished with exit code 0 in 33.6 minutes on two cores; all 73 tests passed.

| Stage | Minutes | Stage | Minutes | Stage | Minutes |
|---|---|---|---|---|---|
| dataset | 0.1 | selection | 0.3 | harmonie-provenance | 0.1 |
| audit-time | 0.1 | heldout | 3.4 | sprint5-errors | 1.4 |
| audit-break | 0.0 | contrasts | 0.1 | sprint5-regional | 0.0 |
| audit-harmonie | 0.0 | diagnostics-heldout | 0.0 | sprint5-mitigation | 0.4 |
| eda | 0.0 | report-assets | 0.0 | sprint5-figures | 0.1 |
| tune | 2.0 | break | 0.1 | sprint5-tables | 0.0 |
| sarima | 1.1 | post-break-refit | 0.9 | sprint6 | 13.8 |
| ml | 6.4 | harmonised | 2.6 | sprint6-figures | 0.1 |
| exploratory | 0.3 | | | tests | 0.1 |
| diagnostics | 0.1 | | | | |

Comparison with the frozen results (`verification/compare_reproduction.py`): **reproduced**.

| Status | Files |
|---|---|
| Byte-identical | 138 (105 data files and all 33 figures) |
| Equal within the last printed digit | 10 |
| Not produced by the pipeline | 1 (`results/sprint3/xgb_replica_validation.csv`, written by `legacy/validate_replica.py`) |

Why ten files are not byte-identical:

* **Row or column order (six files).** The frozen XGBoost results come from the P1 replay (`--only-xgboost`), which appended the
  refitted XGBoost rows and columns after the stored ones. A full run writes the same rows in model order.
* **Last printed digit (five files, at most 0.001 MW or 0.0001 for a standard deviation).** In the P1 replay the forecasts and fold
  metrics of the other models were read back from the stored CSV files, which are rounded to three or four decimals; a full run
  computes daily losses, contrasts and fold spreads from unrounded numbers. Two of these files also differ in order.
* **Sign of zero (one file).** `results/sprint6/pfi_dayparts.csv` has eight Random Forest values at night that are zero up to about
  1e-12; Random Forest adds its trees on two threads in varying order, so they print as `-0.0000` or `0.0000`.

An earlier clean-room run of commit `c25f300` (stages 1 to 24) found two problems that are now fixed:
`results/sprint3/fold_demand_levels.csv` had no code that produced it (now written by `src/diagnostics.py`, byte-identical), and
the frozen figures had been rendered with a DejaVu Sans file from another matplotlib installation found through a shared font cache
(now re-rendered in the pinned environment). A first attempt at the rerun of `91aa47a` was stopped by a restart of the machine
during stage 8; the run reported above started again from an empty output folder and ran without interruption.

## Second run of the robustness stages, 14 November 2026

The seven stages added for the post hoc robustness analyses (`robust-tune`, `robust-validate`, `robust-heldout`, `robust-monthly`,
`robust-anchor-tune`, `robust-anchor-evaluate`, `robust-report`; P8 to P11 in `docs/post_hoc_analyses.md`) were not part of the
clean-room rerun above. After their first run they were run a second time in the same pinned environment
(`requirements-lock.txt`, `PYTHONHASHSEED=0`, `MPLBACKEND=Agg`), with `THESIS_OUTPUT` pointing to an empty folder that held only
copies of the inputs these stages read.

Result: all seven stages finished without errors in 40.5 minutes on two cores (tune 12.7, validate 9.5, heldout 3.8, monthly 13.3,
anchored tuning 0.8, anchored evaluation 0.5, report 0.0). All 28 output files were byte-identical to the first run: the 27 files
in `results/robustness/` (including `plan_manifest.json`, `heldout_reproduction_check.json` and `thesis_tables.tex`) and
`figures/robustness/fig_robustness.png`. All 81 tests pass.

This is a second run on the same machine, not a clean-room rerun from a fresh clone; the stages also check themselves: the set-D
models of `robust-heldout` reproduce the stored protocol forecasts to within 0.001 MW, and the October refit of `robust-monthly`
equals the one-time refit.

## Second run of the P12 stages, 16 November 2026

The four stages added for the test on unseen data (`availability`, `newtest-build`, `newtest-score`, `newtest-report`; P12 in
`docs/post_hoc_analyses.md`) were run a second time in the same pinned environment (`PYTHONHASHSEED=0`, `MPLBACKEND=Agg`) with
`THESIS_OUTPUT` pointing to an empty folder that held only copies of the inputs these stages read (`results/` of the earlier stages,
`results/new_test_2026/plan_manifest.json` and `data/model_ready_v2.csv`). The report stage was repeated after its last change to the
table layout.

Result: all four stages finished without errors in 11.1 minutes on two cores (scoring 10.9). All 19 output files were byte-identical to
the first run: `data/model_ready_2026.csv`, the 15 result files in `results/new_test_2026/` (forecasts, scores, hypotheses, monthly MAE,
descriptive extras, manifests and `thesis_tables.tex`), the two files in `results/availability/` and
`figures/new_test_2026/fig_newtest_2026.png`. All 88 tests pass.

## Re-extraction of reforecast days, 16 November 2026

`verification/run_reproduction_incremental.py` (a resumable wrapper around `verification/reproduce_harmonie_sample.py`, same sample of
20 days with seed 2026 and same tolerances) downloaded the reforecast files of these days again from the KNMI Data Platform and
re-extracted them: 480 of 480 hours within tolerance, maximum absolute differences 1.8e-15 degrees C (temperature), 1.4e-14
percentage points (humidity) and 0 J/m2 (radiation), no GRIB header problems. KNMI's public anonymous key was used; the key is read
from `KNMI_API_KEY` and never printed or written. Results: `results/verification/harmonie_reproduction_check.csv` and
`harmonie_reproduction_summary.json`.

## Figures redrawn for the thesis layout, 6 December 2026

For thesis V2.8 the figures were redrawn at the text width of the thesis (`plot_style.apply_thesis`, see the changelog) and one
figure was added (`figures/sprint5/fig9_predicted_vs_actual.png`). The nine stages that draw them (eda, audit-break,
report-assets, break, post-break-refit, sprint5-figures, sprint6-figures, robust-report, newtest-report) were rerun in the
development tree with `PYTHONHASHSEED=0`. All 594 result and data files were byte-identical to the frozen ones before and after
the reruns, and a second run of the stages reproduced all 36 figures byte for byte. The byte-identical figure comparisons in the
sections above were made with the earlier rendering.

## What is not covered

* The extraction of the HARMONIE forecasts from the KNMI archive (GRIB files) needs a KNMI API key (the anonymous key that KNMI
  publishes for its open data is enough) and is not a pipeline stage. The pipeline starts from the extracted CSV files in
  `data/raw/04_HARMONIE_Uit_GRIB_Geextraheerd/` and `data/raw/06_HARMONIE_operationeel_2026/`.
  `verification/reproduce_harmonie_sample.py` re-extracts a sample of reforecast days with the key in `KNMI_API_KEY`;
  `scripts/extract_harmonie_operational_2026.py` repeats the extraction of the operational 2026 forecasts as long as KNMI keeps them
  online (the dataset page says that the P1 files have been retained since 8 January 2026).
* Only Linux with Python 3.13.18 was tested. Other platforms may give small floating-point differences, and figures can differ in
  text placement when other font files are used.
