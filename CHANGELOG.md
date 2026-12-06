# Changelog

Dates are in 2026. Git history starts on 9 November with a snapshot of the project as delivered after Sprint 5 (tag `sprint5-delivered`);
the earlier history is summarised from the sprint reports.

## Thesis V2.8, 6 December: figures for the thesis layout

The DSS thesis guidelines ask for figure text that stays readable at the text width and for panels stacked rather than side by
side. Only the drawing changed; no number changed.

* `src/plot_style.py`: `apply_thesis()` draws figures at about the text width of the thesis (6.2 in) with 8 to 8.5 pt text. The
  original `apply()` is unchanged and still draws the audit figures that are not in the thesis.
* The figure code of `eda`, `audit_target_break`, `make_report_assets`, `break_investigation`, `post_break_refit`,
  `sprint5_figures`, `sprint6_figures` and the report stages of `robustness` and `new_test_2026` uses it: panels are stacked or
  arranged two by two, figure titles are gone (the thesis captions describe the figures), "pre-break" and "post-break" read
  "Before 1 April 2023" and "From 1 April 2023", and the RQ2 forest plots show both periods in one panel per step.
* New figure `figures/sprint5/fig9_predicted_vs_actual.png` (`sprint5_figures.fig_predicted_vs_actual`): forecast against actual
  hourly load on the held-out year, before and from 1 April 2023, for XGBoost D (mean of its five seeds) and SARIMAX D.
* Check: after rerunning these nine stages in the development tree, all 594 result and data files (CSV, JSON, TeX, TXT, MD) were
  byte-identical to the frozen ones, and a second run reproduced all 36 figures byte for byte. The figure comparisons recorded
  in `docs/REPRODUCIBILITY.md` for 11, 14 and 16 November refer to the earlier rendering.

## Thesis V2.7, 6 December: licence

* `LICENSE`: the code is released under the MIT licence; the data keep their own licences (README, `data/README.md`).

## Thesis V2.6, 6 December: public release

Public repository: https://github.com/bpaksoy-ctrl/thesis-weather-load-forecast. It is a clean export with a fresh history,
because the development history contains ENTSO-E files.

Left out of the public version
* The raw ENTSO-E Power Statistics files and the OPSD file (`data/raw/01_ENTSOE_Origineel/`, `data/raw/03_OPSD_Raw/`,
  `data/raw/07_ENTSOE_2025_2026/01_ENTSOE_Origineel/`): the ENTSO-E terms of use do not allow redistribution, and OPSD
  re-publishes ENTSO-E data.
* 18 derived files that contain the hourly load series: the modelling tables, the hourly prediction files, the SHAP rows and the
  Energy-Charts responses. `EXCLUDED_FILES.csv` lists all 28 files with size, SHA-256 and reason.

Added
* `scripts/restore_entsoe_opsd.py`: cuts your own ENTSO-E and OPSD downloads exactly as the shipped subsets were cut and checks
  them against the manifests. Tested by restoring all ten files byte for byte; the modelling table rebuilt from them has the
  documented SHA-256.
* Skip guards in four test files: tests that need the ENTSO-E files or the rebuilt modelling table are skipped when these are
  absent (public version without the data: 65 passed, 23 skipped; with all files: 88 passed).

## Thesis V2.4, 1 December: independent re-implementation (P13, not committed)

Added
* `verification/independent_reimplementation/reimplement.py`: rebuilds the 1,070 target days, lags, calendar indicators and
  sets A, C and D from the raw ENTSO-E files and the stored HARMONIE extractions, written from the thesis text without code
  from `src/`; refits XGBoost (frozen settings, seeds 0-4) and Linear Regression D and scores the validation folds, the
  held-out year and the 2026 test. Every score agrees with the pipeline to within 2 MW.
* `verification/independent_reimplementation/time_base_checks.py`: weekday morning rise by month (UTC labels move one hour
  under summer time in every year, 2026 included), HARMONIE radiation against KNMI observations by hour offset (best at the
  same offset in all four periods), the weekday midday-minus-night slope on radiation, and errors by hour.
* `results/independent_reimplementation/`: `reimplementation.json`, `time_base_checks.json` (hourly forecast files are written
  locally but not shipped).

## Thesis V2.2, 16 November: test on unseen data from 2026 (P12), availability and provenance (not committed)

Added
* `docs/new_test_2026_plan.md` and `docs/new_test_2026_plan_amendment1.md`: plan of the test on unseen data with hypotheses H1 to H4,
  hashed in `results/new_test_2026/plan_manifest.json` before any 2026 forecast was extracted or any 2026 load value analysed.
* `scripts/extract_harmonie_operational_2026.py` and `data/raw/06_HARMONIE_operationeel_2026/`: point extraction of the operational
  HARMONIE-AROME Cy43 P1 forecasts (run of D-1 06:00 UTC, 9 January to 30 June 2026) and the KNMI file list.
* `data/raw/07_ENTSOE_2025_2026/`: ENTSO-E load files for 2025 and 2026 with hashes.
* `src/new_test_2026.py` (stages `newtest-build`, `newtest-score`, `newtest-report`) and `src/availability.py` with
  `scripts/harmonie_publication_times.py` (stage `availability`): 38 stages in total.
* `tests/test_new_test_2026.py`: plan hashes, lead times, gate closure, inputs known at the origin and the SARIMAX recursion on the
  2026 grid (88 tests in total).
* `verification/run_reproduction_incremental.py`: resumable re-extraction check; 20 reforecast days reproduced to floating-point
  precision (`results/verification/`).
* `docs/REPRODUCIBILITY.md`: second run of the four new stages, all 19 output files byte-identical; the re-extraction check.

Results
* All four hypotheses supported, with the models fitted on 713 days and with refits on 1,070 days (`results/new_test_2026/`).
* Operational 06:00 UTC runs of 2026: median publication 08:34 UTC, 311 of 312 before gate closure (`results/availability/`).

Not changed
* The modelling table, the protocol amendments, the frozen selections, every pre-registered score and the robustness results.

## Thesis V2.0, 14 November: robustness analyses P8 to P11 (not committed)

Added
* `docs/robustness_plan.md` (written before the runs) and `src/robustness.py`: equal information (P8, sets A+ to D+ with the load
  published at the origin), tuning per information set (P9) and monthly refits over the held-out year (P10). Five new pipeline stages.
* `docs/robustness_plan_addendum_P11.md` and `src/robustness_anchor.py`: exploratory anchored models (P11), two pipeline stages.
* `tests/test_robustness.py`: leakage checks of the recent-load features and consistency checks of the outputs (81 tests in total).
* `results/robustness/` and `figures/robustness/fig_robustness.png`.
* `docs/REPRODUCIBILITY.md`: a second run of the seven robustness stages into a separate folder reproduced all 28 output
  files byte for byte.

Corrected
* `data/dutch_public_holidays.csv`: Easter Sunday 2021 and 2023 added (C1). Both days are excluded from the sample (lags on clock-change
  days), so the rerun stages (`exploratory`, `sprint5-*`) wrote identical files.

Not changed
* The modelling table, the protocol amendments, the frozen selections and every pre-registered score.

## Thesis V1.1 and V1.2, 14 November: review of the break evidence (not committed)

Added
* `scripts/cbs_revision_check.py` and `data/external/cbs_84575NED_monthly_rev20261113.json`: CBS revised table 84575NED for
  2021-2025 on 13 November 2026, after the audit. The script repeats the CBS comparison of P2 with both versions and writes
  `results/break_investigation/cbs_revision_check.json`. Coverage in March and April 2023 is unchanged (87.9% and 100.7%); the mean
  coverage after the change moves from 99.3% to 99.1% and the solar slope before the change from 0.41 to 0.40.

Changed
* Wording only: the docstring of `src/break_investigation.py`, `data/README.md` and `docs/post_hoc_analyses.md` no longer call
  Energy-Charts independent (it re-publishes ENTSO-E data) and record which CBS version was used.
* `figures/report/fig15_break_cbs.png`: the panel titles no longer interpret the gap as missing consumption ("Share of Dutch
  electricity supply in the ENTSO-E series" and "What the ENTSO-E series leaves out" became "ENTSO-E load relative to CBS net
  supply" and "Gap between CBS net supply and ENTSO-E load"). Before the change, the old code reproduced the frozen file byte for
  byte in the clean-room environment; the new file was rendered in that same environment. Plotted values are unchanged.

Not changed
* Documentation of P1 made explicit in `README.md`, `docs/design_decisions.md` and the Sprint 1-4 entry above: XGBoost was scored on the
  corrected held-out year twice (replica, then real library) and the scoring script was forced to replace the replica scores.
* No frozen result, score or selection; apart from the two panel titles of Figure 15, no figure. `docs/protocol_amendments.md` is untouched.

## Sprint 6, 11 November: RQ3 explanations and reproducibility (branch `sprint6`, tag `sprint6`)

Added
* `src/sprint6_explain.py`: permutation importance (marginal, grouped, conditional day-swap), TreeSHAP for XGBoost D, ALE curves,
  model-internal measures and held-out explanations for XGBoost D, SARIMAX D, Polynomial LR D and Random Forest D. Every explained
  model is refitted and checked against its stored forecasts first. Results in `results/sprint6/`.
* `src/sprint6_figures.py`: six RQ3 figures and the pipeline flowchart (`figures/sprint6/`).
* `run_pipeline.py`: one entry point for all 27 stages, with logs, a run summary and relocatable outputs (`THESIS_OUTPUT`).
* `data/raw/` with `MANIFEST.csv`, cut by `scripts/make_raw_subsets.py`: the raw data the pipeline needs, so a fresh clone runs offline.
  The Energy-Charts cache in `data/external/` is now shipped as well (CC BY 4.0).
* `verification/compare_reproduction.py`: file-by-file comparison of a rerun with the frozen results.
* `requirements-lock.txt` (every package of the tested environment), `data/README.md`, `docs/design_decisions.md`,
  `docs/REPRODUCIBILITY.md`, this changelog, `tests/test_sprint6.py`, `.gitignore`.
* `src/diagnostics.py` now writes `results/sprint3/fold_demand_levels.csv`, which existed without the code that made it; the new code
  reproduces the stored file byte for byte.

Changed
* Paths are central in `src/config.py`; `THESIS_RAW` defaults to the shipped `data/raw`.
* The frozen figures were re-rendered in the pinned environment. The earlier renders used a DejaVu Sans file from another matplotlib
  installation on the same machine, which shifted text by a few pixels. No number changed.
* `src/run_xgboost_real.py` and `src/validate_replica.py` moved to `legacy/`; `notebook_facts.json` moved to `data/harmonie_notebook_facts.json`.
* Unused imports and variables removed; the stub `sarima_setup.fold_origins` removed. No output changed (checked by the clean-room rerun).

Not changed
* No frozen score, selection, hyperparameter or held-out result. `docs/protocol_amendments.md` is untouched because its hash is in the
  freeze manifest.

## Sprint 5 and the HARMONIE audit, 9 November

* RQ4 error analysis (`src/sprint5_*.py`): errors by hour, day type, demand level and weather; regional check with ten KNMI stations;
  holiday indicator and rolling bias correction chosen on validation only.
* HARMONIE provenance and leakage audit (P5): the forecasts come from the run of D-1 06:00 UTC and contain no later information.

## Robust rebuild of Sprints 1 to 4, 9 November

* The ENTSO-E hour labels are read as UTC (amendment A1); the earlier project had read them as local time.
* Set B uses the protocol window (A2); Random Forest, SARIMA/SARIMAX and five seeds are run as pre-registered (A3, A5); the XGBoost grid
  gained four deeper candidates (A4).
* The held-out year was re-scored once on the corrected table (A6), reported in full and split at 1 April 2023 (A7). For XGBoost this
  first corrected scoring used the NumPy replica; P1 below repeated the XGBoost tuning, refit and held-out scoring with the real library
  (same grid, selection rule, seeds and selected configuration) and overwrote the replica scores with `--force`.
* Post-hoc: real `xgboost` replaces the NumPy replica (P1); investigation of the April 2023 change (P2 to P4).

## Sprints 1 to 4, before November

Carried out in an earlier project. Its scores were computed on the misaligned table and are superseded; `data/reference/` keeps its
key columns and scores for the old-versus-new comparison.
