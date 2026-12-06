# Protocol amendments to the Sprint 2 design

Written on 9 November 2026 **before** the corrected data were used to score the held-out year.
The amendments are motivated by data-provenance audits and by pre-registered parts of the Sprint 2 protocol
that had not yet been executed. None of them is motivated by held-out performance.

| ID | Amendment | Why | Scope |
|----|-----------|-----|-------|
| A1 | ENTSO-E timestamps are read as UTC (`DateShort` + `TimeFrom`). Local date, local hour and the same-local-hour lags are derived from them. | The earlier pipeline read UTC labels as Dutch local clock time. Three independent audits (OPSD comparison, morning-ramp behaviour at DST switches, solar cross-lag) show this shifted demand by 1 h (CET) or 2 h (CEST) relative to weather and calendar. | Whole dataset (target and lag columns). The day set, folds and held-out period do not change. |
| A2 | Set B uses the Sprint 2 window: KNMI observation times D-2 06:00 through D-1 05:00 UTC. | `model_ready.csv` used a window ending one hour later than the written protocol. | Feature set B. |
| A3 | Random Forest and SARIMA/SARIMAX are executed. | Pre-registered in Sprint 2 but not run in Sprints 3-4. | RQ1, RQ2. |
| A4 | The XGBoost search space keeps the eight Sprint 4 configurations and adds four higher-capacity candidates (`depth4_more`, `depth5_slow`, `depth6_slow`, `depth8_slow`). | The Sprint 4 grid only contained shallow trees; extending it upwards prevents a truncated search. Declared before any corrected-data XGBoost validation run. Selection stays on the four validation folds. | RQ1. |
| A5 | Five-seed repetition is applied to the selected Random Forest and XGBoost configurations in every validation fold and in the final refit. | Pre-registered in Sprint 2, not executed in Sprints 3-4. | RQ1, RQ2. |
| A6 | The held-out year is re-scored once on the corrected table. | The Sprint 4 scoring used the misaligned table, so those scores are not valid estimates. The re-scoring corrects a data error and is not another tuning round: all model choices are frozen on the validation folds beforehand. | Final evaluation. |
| A7 | The held-out year is reported in full (primary, as pre-registered) and additionally split into two sub-periods at the break date 2023-04-01. | A descriptive audit of the published target series shows an abrupt change around 1 April 2023, inside the held-out year, in the relation between midday load and solar radiation. The split is declared before any corrected held-out scoring. Its results are descriptive and do not change model selection. | Final evaluation, interpretation. |
| A8 | Inference is reported with: 7-day moving-block bootstrap (primary, Sprint 2), a 14-day sensitivity check, the Diebold-Mariano test with HAC variance and small-sample correction, and the fold-level corrected t-test (Nadeau & Bengio) with Holm or Bonferroni adjustment. | Sprint 2 fixed the moving-block bootstrap; the lecture material requires a corrected resampled test and multiplicity adjustment; forecasting practice uses DM tests. | Inference. |

## Selection rules (unchanged)

* Hyperparameters and SARIMA orders are selected only on the four expanding validation folds, by the lowest unweighted mean of fold MAE.
* The overall validation winner is the model with the lowest mean-fold MAE across the frozen portfolio. Its held-out score is the primary answer to "how accurate is the pre-selected model".
* The best model on the held-out year is reported only as a description, never as a selected model.

## Disclosure of what has already been seen

* The full 2020-2023 period was described in the Sprint 1 EDA, and the held-out year was scored once in Sprint 4 on the misaligned data. The held-out year is therefore not literally unseen.
* The structural break of A7 was found by a descriptive inspection of the target series that includes the held-out year.
* No held-out result on the corrected data had been computed when this document was written.

## Software note

The `xgboost` package could not be installed in the environment where this re-analysis was carried out. XGBoost was re-implemented for that
environment (`src/hist_booster.py`, same objective, same hyperparameters, histogram binning, depth-wise growth, per-tree row and column sampling) and
validated against the stored real XGBoost predictions of Sprint 3: the mean absolute difference between replica and real fold MAE is 2.7 MW, prediction
correlation is at least 0.996. Tables mark these results as `XGBoost†`. Run `python -m src.run_xgboost_real` on a machine with `xgboost` installed to
replace them with actual-library results before the thesis is submitted.
