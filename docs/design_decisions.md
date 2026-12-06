# Code walkthrough and design decisions

This document walks through the pipeline in the order in which `python run_pipeline.py` runs it. For every significant step it says
what the code does, where it lives, why it was done this way (and what the alternative was), and how it is checked.
`python run_pipeline.py --list` prints the same stages with one line each.

Conventions used everywhere:

* All shared definitions (paths, sample, folds, feature sets, search grids, seeds) are in `src/config.py`, so every module uses one
  definition. Inputs come from `data/` (or `THESIS_RAW`); outputs go to `THESIS_OUTPUT` (default: the repository).
* Errors are forecast minus actual (MW). MAE is the primary metric because the Sprint 2 protocol fixed it and it is in the unit of the grid operator.
* Nothing after the frozen selection (stage 11) changes a model choice. Later analyses are labelled post-hoc in `docs/post_hoc_analyses.md`.

## 1. From raw files to the modelling table (Sprint 1)

| Step | Where | Decision and reason | Check |
|---|---|---|---|
| Read the load | `build_dataset.read_entsoe_nl` | ENTSO-E hour labels are UTC (amendment A1). The earlier pipeline read them as local time, which shifted demand by 1 or 2 hours against weather and calendar. | `src/audit_alignment.py`: OPSD comparison, DST ramp, solar cross-lag; `tests/test_data_alignment.py` |
| Target days | `build_dataset` | A target day is a Dutch calendar day with 24 local hours. Days with a DST change (23 or 25 hours) are dropped, so every forecast is a 24-hour vector. 1,070 days remain. | `data_utils.load_model_ready` asserts 24 rows per day and no duplicate timestamps |
| Forecast origin | `config.ORIGIN_HOUR_UTC = 6` | Forecasts are issued on D-1 at 06:00 UTC, before the day-ahead gate closure (10:00 UTC in summer, 11:00 UTC in winter), using the HARMONIE run of 06:00 UTC. | `results/harmonie_audit/day_ahead_deadline_arithmetic.csv` |
| Demand lags | `config.LAG_DAYS = (2, 7, 14)` | Same local hour 2, 7 and 14 days earlier. Lag 1 day is not complete at the origin (load after 06:00 UTC on D-1 is unknown), so 2 days is the most recent complete day. | `tests/test_data_alignment.py` |
| Calendar | `config.CALENDAR` | Hour, weekday and month, one-hot encoded with the first level dropped. A holiday indicator was tested in Sprint 3 only as an exploratory ablation. | `results/sprint3_exploratory/` |
| Weather sets | `config.WEATHER` | A: none. B: observed De Bilt temperature over the 24 hours before the origin (A2). C: HARMONIE temperature forecast for the target hour. D: C plus humidity and radiation forecasts. This is the design of RQ2. | `audit_harmonie.py` (alignment, skill 1.09 degC MAE) |
| No leakage | `config.FORBIDDEN_PREDICTORS`, `config.predictors` | Observations at the target time and retrospective labels exist in the table for analysis but can never be selected as predictors; `predictors()` raises an error if one is requested. | `models.fit_predict` asserts it again |
| Exploration | `src/eda.py` | Descriptive statistics on the 713 pre-test days only. | `results/sprint1/eda_summary.json` |

## 2. Validation design (Sprints 2 and 3)

| Step | Where | Decision and reason | Check |
|---|---|---|---|
| Folds | `config.FOLDS`, `data_utils.fold_frames` | Four expanding windows; each validates one quarter of the year before the held-out year (October 2021 to September 2022), so every season is validated once, and the training window grows like an operational retraining scheme. | `fold_frames` asserts day counts, chronology and that no validation day reaches the held-out year |
| Preprocessing | `models.make_pipeline` | Scaling (regressions only) and one-hot encoding are steps of a scikit-learn pipeline that is fitted on the fold's training rows only, so no statistics of validation days leak into training. | by construction; `tests/test_selection.py` checks that fold windows never touch the held-out year |
| Seeds | `config.SEEDS = (42, 1, 2, 3, 4)` | Random Forest and XGBoost are fitted with five seeds and scores are averaged, so a ranking does not depend on one lucky seed (A5). | seed standard deviations are reported next to every score |
| Benchmark | `run_validation.stage_ml` | Weekly naive (same hour seven days earlier): the standard benchmark for load with a weekly cycle. | |

## 3. Models (Sprints 3 and 4)

| Model | Where | Decision and reason |
|---|---|---|
| Linear and polynomial regression | `models.build_estimator` | Transparent baselines. The polynomial model adds squared temperature because demand rises at both ends of the temperature range. |
| Random Forest | `config.RF_GRID` | Non-linear benchmark without boosting; 300 trees, grid of leaf size and feature fraction. |
| XGBoost | `config.XGB_GRID` | Gradient boosting with histogram splits. Twelve configurations; four deeper ones were added before any corrected-data run (A4) so the search was not cut off at shallow trees. `n_jobs=1` keeps results bit-identical between runs. |
| SARIMA and SARIMAX | `src/sarimax_css.py`, `src/sarima_setup.py` | Regression with seasonal ARIMA errors (periods 24 and 168), estimated by conditional sum of squares with the regression coefficients profiled out. Own NumPy/SciPy implementation, so the forecasting models do not depend on statsmodels (which is used only for diagnostics); with the coefficients profiled out a fit takes a few seconds (40 fits in 71 s in the clean-room run). The order is chosen on set A only, so the weather does not influence the error model. Forecasts use only load published before the origin (Regulation 543/2013: within one hour). Checked in `tests/test_sarimax.py` (parameter recovery, closed-form forecasts, no look-ahead). |
| NumPy XGBoost replica | `src/hist_booster.py` | Used only before `xgboost` could be installed (post-hoc P1). It stays as a fallback and is never used with the pinned requirements. |

## 4. Tuning, selection and the held-out year (Sprint 4)

| Step | Where | Decision and reason | Check |
|---|---|---|---|
| Tuning | `run_validation.stage_tune` | Grids are searched on set D with seed 42; lowest mean-fold MAE wins, ties within 1 MW go to lower RMSE, then lower fold spread, then the simpler configuration. | `results/sprint4/tuning_summary.csv` |
| Selection | `evaluate_tables` | The validation winner is the model with the lowest mean-fold MAE over the frozen portfolio (XGBoost D, 469.4 MW). | `results/validation/selection.json` |
| Freeze | `run_test.manifest` | Before scoring, the hashes of the table, amendments and frozen choices are written to `freeze_manifest.json`. | `verification/independent_check.py` |
| Held-out year | `run_test.py` | Every model is refitted once on the 713 pre-test days and scores 357 held-out days. The script refuses to overwrite existing scores unless run with `--force`; that was used for P1, when the real `xgboost` library replaced the NumPy replica and XGBoost was scored again with the same configuration. Scores are reported for the full year and split at the 1 April 2023 change of the load series (A7). | `results/test/` |
| Inference | `src/inference.py` | 7-day moving-block bootstrap within folds (14-day check), Diebold-Mariano with HAC variance, corrected fold t-test with Holm adjustment (A8). | `tests/test_inference.py` |

## 5. Analyses after the held-out scoring (Sprints 4 to 6)

All of them are listed in `docs/post_hoc_analyses.md` (P1 to P12) with the reason they were added. Apart from P1, which replaced the XGBoost
scores by real-library results with the same configuration, none changes a score or a selection.

* **The April 2023 change** (`break_investigation.py`, P2): CBS, Energy-Charts and seven other countries show that the change is in the
  published Dutch series, not in demand. P3 refits on post-change data; P4 tries a corrected target and rejects it as a fix.
* **HARMONIE provenance** (`audit_harmonie_provenance.py`, P5): the weather inputs come from the run of D-1 06:00 UTC and contain no
  information from after the origin.
* **Error analysis, RQ4** (`sprint5_*.py`): errors by hour, day type, demand level and weather, regional weather, and two mitigations
  chosen on the validation folds only.
* **Robustness, P8 to P11** (`robustness.py`, `robustness_anchor.py`): equal information (recent load for the tabular models), tuning
  per set, monthly refits and anchored models. P8 to P10 follow `docs/robustness_plan.md`, hashed before the first run; P11 has its own
  addendum. Settings are chosen on the validation folds with the protocol rule; the held-out results are descriptive.
* **Test on unseen data, P12** (`new_test_2026.py`, `availability.py`): the frozen models score 1 February to 30 June 2026 with the
  operational HARMONIE runs of D-1 06:00 UTC. Choices and reasons:
  * the plan and its amendment are hashed before any 2026 forecast is extracted or load value analysed, and `check_plan()` stops the
    scoring stage if either changed, so the hypotheses cannot be adapted to the results;
  * the 2026 table is built with the readers of Sprint 1 (`read_entsoe_nl`, `local_clock_lookup`, `read_knmi`), the same lags, calendar
    inputs and set-B window, and the operational files are read with the reforecast arithmetic, so the only intended difference is the
    forecast source;
  * the models are not tuned or re-selected: the frozen settings are refitted on the 713 pre-test days (primary) and on all 1,070 days
    (secondary), with the five seeds of the held-out scoring;
  * the SARIMA filter runs from 1 January 2025 on a gap-free hourly series (amendment 1): with seasonal moving-average terms at 24 and
    168 hours, a filter started in January 2026 would still carry its start-up error in February;
  * days whose run or inputs are missing are dropped for every model and logged in `score_manifest.json`; the publication time of
    every run used is checked against gate closure (`run_publication_summary.json`).
  The descriptive extras added after scoring (two contrasts, accuracy of the operational forecasts) are written to separate files.

## 6. Explanations, RQ3 (Sprint 6)

`src/sprint6_explain.py` explains the best model of each of the four strongest families (all with set D): XGBoost D, SARIMAX D,
Polynomial LR D and Random Forest D.

| Step | Decision and reason |
|---|---|
| Refit and check | Each explained model is refitted exactly as in the validation and held-out stages, and its forecasts must match the stored forecasts to 0.01 MW, otherwise the run stops. The explanations therefore describe the scored models. |
| Primary method: permutation importance | Model-agnostic, so the four families are measured on one scale: the increase in MAE in MW, the same unit as the RQ2 gains. Computed on the validation folds, where every fold model is out of sample, as pre-registered. 20 repeats per input and fold; the same permutations for every model, so model comparisons are paired. |
| Semantic inputs | An input is permuted before encoding, so all 23 hour dummies move together and the squared temperature follows the permuted temperature. Otherwise a one-hot input would be split into many small importances. |
| Conditional permutation | Marginal permutation creates impossible rows when inputs are correlated (sunshine at midnight, a winter temperature in July). Swapping whole days within the same month and weekday keeps those patterns and removes only what is specific to the day. Added after the pre-registration (P6) as a sensitivity check; Lecture 3 names the correlated-input problem. |
| SHAP | TreeSHAP for XGBoost D, exact for tree ensembles, computed by xgboost itself and cross-checked with the `shap` package (largest difference 0 MW on 300 rows). Shows direction and size per forecast, which PFI does not. |
| ALE | Accumulated local effects instead of partial dependence, because ALE averages only over realistic rows when inputs are correlated (Apley and Zhu, 2020). |
| SARIMAX | Its forecast is linear in the weather regressors at the target hours, so permuting a regressor shifts the forecast by exactly (x_permuted - x) beta. The code checks this closed form against the full forecasting recursion. Demand history and calendar are part of its error model and have no importance value. |
| Held-out explanations | PFI and SHAP of the final models on the held-out year, before and after the change (P7). Descriptive only. |
| Model-internal measures | XGBoost gain, Random Forest impurity and regression coefficients are reported as supporting evidence only, because they describe the training fit, not out-of-sample reliance, and impurity favours inputs with many distinct values. |

Tests: `tests/test_sprint6.py` (permutation schemes, PFI arithmetic, ALE of a linear function, SARIMAX closed form, SHAP additivity,
squared-term handling) and `results/sprint6/checks.csv` (the built-in checks of the stored run).

## 7. Reproducibility engineering (Sprint 6)

| Element | Where | Reason |
|---|---|---|
| One entry point | `run_pipeline.py` | Runs all stages in order as separate processes, with logs and `run_summary.json` (versions, git commit, time and status per stage). Refuses to write a full run into the repository itself, so frozen results are never overwritten by accident. |
| Relocatable outputs | `config.OUTPUT` via `THESIS_OUTPUT` | A rerun writes to a separate folder and can be compared file by file with the frozen results. |
| Shipped data | `data/raw/`, `data/external/`, `data/README.md` | A fresh clone runs offline and without credentials. Subsets are cut by `scripts/make_raw_subsets.py` and reproduce the modelling table byte for byte. |
| Pinned environment | `requirements.txt`, `requirements-lock.txt` | Direct dependencies pinned; the lock file pins every package of the tested environment. |
| Seeds | `config.SEEDS`, `inference.moving_block_ci(seed=2026)`, `sprint5_common.SEED`, `sprint6_explain.PFI_SEED`, `PYTHONHASHSEED=0` in `run_pipeline.py` | Every random draw is seeded. |
| Comparison | `verification/compare_reproduction.py` | Compares every result file and figure of a rerun with the frozen copy, with a tolerance only for the last printed digit. |
| Version control | git history, tags `sprint5-delivered` and `sprint6` | Sprint 6 work is on its own branch, merged without fast-forward so the sprint stays visible. |
