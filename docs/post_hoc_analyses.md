# Analyses added after the held-out scoring

Written on 9 November 2026, after the held-out year had been scored. Nothing in this file changes a selection, a frozen configuration or a pre-registered score.
`docs/protocol_amendments.md` stays unchanged, because its hash is part of the freeze manifest.

| ID | Analysis | Why it was added | Script | Status |
|----|----------|------------------|--------|--------|
| P1 | Real `xgboost` library replaces the NumPy replica | Package installation became possible; announced in the software note of the amendments | `legacy/run_xgboost_real.py` (was `src/run_xgboost_real.py`) | Same selection rule and same configuration chosen; all XGBoost numbers updated |
| P2 | Audit of the 1 April 2023 change; on 14 November 2026 repeated with the CBS revision of 13 November 2026 | The cause of the target break was open; CBS revised its 2021-2025 figures after the audit | `src/break_investigation.py`, `scripts/cbs_revision_check.py` | Descriptive; the revision leaves the coverage ratios of March and April 2023 unchanged |
| P3 | Refit of the tabular models on data after the change, June to September 2023 | Checks whether the post-break failure comes from training on the old definition | `src/post_break_refit.py` | Sensitivity analysis |
| P4 | Scoring on a corrected post-break target | Tested as a possible repair | `src/harmonised_sensitivity.py` | Rejected as a fix: scores depend too strongly on the size of the correction |
| P5 | Provenance and leakage audit of the HARMONIE extraction | The extraction notebook was recovered after the held-out scoring | `src/audit_harmonie_provenance.py` | Descriptive; no score or selection changed |
| P6 | Conditional (day-swap) permutation importance and ALE curves, validation folds | The pre-registered RQ3 plan has marginal and grouped permutation importance and SHAP; marginal permutation is known to mislead with correlated inputs (Lecture 3), and SHAP gives no average effect shape | `src/sprint6_explain.py` | Sensitivity analysis next to the pre-registered methods |
| P7 | Permutation importance and SHAP of the final models on the held-out year, before and after the 1 April 2023 change | Links RQ3 with the RQ4 finding that the tabular models fail after the change | `src/sprint6_explain.py` | Descriptive; the held-out year is not used to change anything |
| P8 | Equal information: tabular models get the load published up to the origin (sets A+ to D+) | SARIMAX alone used the most recent load; its robustness after the change could be an information advantage | `src/robustness.py` | Planned in `docs/robustness_plan.md` before running; descriptive. Recent load helps before the change but not after it (XGBoost D+ 714.8 MW against 382.9 MW for SARIMAX D) |
| P9 | Random Forest and XGBoost tuned per information set | The protocol tuned on set D only, which could favour set D | `src/robustness.py` | Same plan; RQ2 conclusions unchanged (XGBoost C to D on the folds 122.3 MW against 127.4 MW) |
| P10 | Monthly expanding refits over the held-out year | Operational systems retrain regularly | `src/robustness.py` | Same plan; XGBoost D after the change 535.1 MW instead of 732.9 MW, still worse than SARIMAX D (380.2 MW) |
| P11 | Anchored tabular models: change against the same hour one week earlier, from changes of the inputs | Designed after P8's held-out result, to test whether the structure of SARIMAX explains its robustness | `src/robustness_anchor.py` | Exploratory, addendum `docs/robustness_plan_addendum_P11.md`; XGBoost D~ removes the bias after the change (-4.6 MW) and reaches 528.3 MW |
| P12 | Test of the frozen models on unseen data, 1 February to 30 June 2026, with KNMI's operational HARMONIE-AROME forecasts (models fitted on 713 days primary, refits on 1,070 days secondary) | The held-out year had been seen and P8 to P11 were designed after its scoring; a period nobody had looked at tests the frozen models and the explanation drawn from P8 to P11 | `src/new_test_2026.py`, `scripts/extract_harmonie_operational_2026.py` | Plan `docs/new_test_2026_plan.md` and amendment 1 hashed before the data were opened; H1 to H4 supported with both trainings (SARIMAX D 484.8 MW, XGBoost D 955.8 MW, XGBoost D~ 562.9 MW, XGBoost D+ 842.3 MW) |
| P13 | Independent re-implementation of sets A, C and D, Linear Regression D and the weekly naive from the raw files, without code from `src/`; checks of the time base of load (morning rise by month) and of the weather forecasts (forecast against observed radiation by hour offset) | A weekly naive beating the validation winner after the change and in 2026 could also point to an error in the pipeline | `verification/independent_reimplementation/reimplement.py`, `verification/independent_reimplementation/time_base_checks.py` | Descriptive; same days (1,070, 713, 357, 146) and every score reproduced to within 2 MW (deterministic models to the last printed digit); load and weather aligned in the same way in all periods; nothing changed |

Design choices of P3 were fixed before it was run: test months, training start on 15 April 2023, monthly refit, frozen hyperparameters, no month or season dummies.

P4 was run once with a correction estimated from monthly CBS data. It was not retuned to improve model scores. The three variants (central estimate and plus or minus two standard errors) are reported as they came out.

Design choices of P6 were fixed before it was run: days are swapped only within the same calendar month and weekday, every day receives the values of another day, 20 repeats seeded from the same constant as the marginal permutations (PFI_SEED = 2026), and 20 quantile bins for ALE pooled over the four validation folds.

`src/run_xgboost_real.py` moved to `legacy/` in Sprint 6. The software note in `docs/protocol_amendments.md` still names the old path, because that file is part of the freeze manifest and is not edited.

P8 to P10 were planned in `docs/robustness_plan.md` on 14 November 2026 before any of them was run; `src/robustness.py` stores the hash of that plan before its first stage and refuses to score the held-out year if the plan has changed. P11 was added afterwards, with its own addendum and hash. The same day the holiday list was corrected (Easter Sunday 2021 and 2023 added; correction C1); both days are outside the sample because their lagged values fall on clock-change days, so every rerun stage produced identical files.

P12 (16 November 2026). The plan (`docs/new_test_2026_plan.md`) was written and its SHA-256 hash stored in
`results/new_test_2026/plan_manifest.json` at 08:12:55 UTC, before any 2026 forecast was extracted and before any 2026 load value was
analysed; only the coverage of the ENTSO-E files and the KNMI file list with its publication times had been checked. Amendment 1 (the SARIMA filter runs from
1 January 2025, with KNMI observations as regressors before the first operational forecast; hours without a forecast are filled from
24 hours earlier for the filter only) was hashed at 08:19:22 UTC, also before the data were opened. The scoring stage refuses to run if
either file has changed. Deviations from the plan and additions:

* Days dropped: besides the clock-change day 29 March 2026, the days whose lags fall on it (31 March, 5 and 12 April) are excluded,
  as in the thesis ("as in the thesis" in the plan). 146 days were scored; no day was dropped for a missing run or input.
* Added after scoring, descriptive and labelled as such in the thesis: two contrasts that were not in the plan
  (`results/new_test_2026/exploratory_*.csv`: SARIMAX D against XGBoost D~, and XGBoost C~ against XGBoost D~) and the accuracy of the
  operational forecasts against the De Bilt observations next to the reforecast in the same months of 2021-2023
  (`forecast_accuracy.csv`).
* The plan's "Also recorded" item, the publication time of every run used, is in `run_publication_summary.json` (146 of 146 before gate
  closure). The publication times of all operational 06:00 UTC runs of 2026 (`results/availability/`, from the KNMI file list saved by
  `scripts/harmonie_publication_times.py`) were collected first and answer the timing question of the thesis for 2026 only.

P5 extension (16 November 2026). `verification/run_reproduction_incremental.py` downloaded 20 randomly drawn reforecast days again from
the KNMI Data Platform (sample seed 2026, the same sample and tolerances as `verification/reproduce_harmonie_sample.py`) and re-extracted
them: 480 of 480 hours within tolerance, maximum absolute differences 1.8e-15 degrees C, 1.4e-14 percentage points and 0 J/m2, no GRIB
header problems (`results/verification/harmonie_reproduction_*`). It used the anonymous key that KNMI publishes for its open data;
the key is read from `KNMI_API_KEY` and never printed or written.

