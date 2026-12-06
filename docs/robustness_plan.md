# Robustness plan (post hoc analyses P8 to P10 and correction C1)

Written on 14 November 2026, after the held-out year had been scored for the pre-registered design and before any of the analyses
below was run. The held-out year is therefore not unseen for these analyses: they were designed after its results were known, and
their held-out results are descriptive. They do not replace the frozen pre-registered results, which remain the primary answer.
Settings are chosen on the four validation folds only, with the selection rule of the protocol. `src/robustness.py` stores the
SHA-256 hash of this file before its first run and refuses to score the held-out year if the file has changed since.

## Why

A read-through of thesis V1.4 left four weaknesses that new runs can address:

1. SARIMAX conditions on the load published up to the origin (last usable hour: the hour starting at 04:00 UTC on D-1), whereas the
   tabular models use lags of at least two days. Its robustness after 1 April 2023 may come from this fresher information rather than
   from the model class.
2. Random Forest and XGBoost were tuned on set D only and used with the same settings for sets A to C, which may favour set D in the
   RQ2 contrasts.
3. The held-out year was scored with models refitted once. Operational systems retrain regularly; how much of the failure after the
   change survives routine retraining is unknown.
4. The public-holiday list lacks Easter Sunday 2021 (4 April) and 2023 (9 April).

## P8: equal information (recent load)

Three columns per target day D, computed from the hourly ENTSO-E load in UTC with exactly the SARIMAX cut-off:

| Column | Definition |
| --- | --- |
| `recent_load_last_mw` | load in the hour starting 04:00 UTC on D-1 (the last hour published at the 06:00 UTC origin) |
| `recent_load_24h_mean_mw` | mean load over the 24 hours that end with that hour |
| `recent_load_24h_change_mw` | that mean minus the mean over the same 24 hours one week (168 hours) earlier |

Information sets A+, B+, C+ and D+ are sets A to D plus these columns, for Linear Regression, Polynomial LR (B+ to D+), Random
Forest and XGBoost. SARIMA/SARIMAX and the weekly naive benchmark are unchanged.

Pre-specified comparisons (paired daily losses, 7-day moving-block bootstrap with 2,000 resamples, 14-day check, Diebold-Mariano
with small-sample correction, Holm within each family of contrasts):

* value of recent load: X+ against X for every family and set, on the validation folds and on the held-out year (full, before and
  after 1 April 2023);
* equal-information model comparison: XGBoost D+, Random Forest D+ and Polynomial LR D+ against SARIMAX D, same periods;
* RQ2 under equal information: A+ to B+, A+ to C+, B+ to C+ and C+ to D+ per family.

Interpretation rule, fixed now: if XGBoost D+ is not reliably worse than SARIMAX D after the change (95% interval of the difference
includes zero or favours XGBoost D+), the robustness of SARIMAX is attributed to its access to recent load, not to the model class.

## P9: tuning per information set

The Random Forest and XGBoost grids of the protocol (`config.RF_GRID`, `config.XGB_GRID`) are searched separately for every set
(A, B, C, D and A+ to D+) on the four validation folds with seed 42, using the protocol rule (lowest unweighted mean of fold MAE;
within 1 MW the lower RMSE, then the lower fold standard deviation). For set D the search must reproduce the frozen choice. The
selected settings are then run with the five protocol seeds on the validation folds, refitted once on the 713 pre-test days and
scored on the held-out year. The RQ2 contrasts A to B, A to C, B to C and C to D are recomputed with these per-set settings and
compared with the frozen contrasts. B-mean is not re-tuned.

## P10: monthly refits over the held-out year

For every month of the held-out year, each model is refitted on all target days from 2 October 2020 to the end of the previous
month (expanding window) and forecasts the days of that month with the settings frozen above (protocol settings for the original
sets, P8/P9 selections for the plus sets). SARIMA/SARIMAX parameters are re-estimated monthly with the frozen order. Models:
weekly naive (no refit), Linear Regression D and D+, Polynomial LR D and D+, Random Forest D and D+, XGBoost C, D and D+, SARIMA A
and SARIMAX D. Five seeds for the tree ensembles. October 2022 uses the same training data as the one-time refit and must
reproduce its forecasts for the protocol settings. Reported: MAE by period (full, before, after) and by month, with the same paired
statistics for XGBoost D against SARIMAX D and for XGBoost D+ against SARIMAX D.

## C1: holiday correction

Easter Sunday 2021-04-04 and 2023-04-09 are added to `data/dutch_public_holidays.csv`. Every stage that reads the list is rerun
(`exploratory`, `sprint5-errors`, `sprint5-mitigation`, `sprint5-figures`, `sprint5-tables`). This is a data correction, not an
analysis choice; the changed numbers replace the old ones and the change is recorded in the changelog.

## What does not change

The modelling table, the protocol amendments, the frozen selections and every pre-registered score. The forecast origin stays at
D-1 06:00 UTC. No result of these analyses is used to change the primary model or its reported scores.
