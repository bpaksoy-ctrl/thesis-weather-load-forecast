# P12: test on unseen data, January to June 2026 (plan written before the data were opened)

Written on 16 November 2026. At this moment no 2026 weather forecast has been extracted and no 2026 load value has been analysed.
Only the availability of the data was checked: the ENTSO-E file `monthly_hourly_load_values_2026.csv` contains Dutch hourly load
for 1 January to 30 June 2026 (row count and first and last date only), and the KNMI Data Platform keeps the operational
HARMONIE-AROME Cy43 P1 runs from 7 January 2026, 22 UTC, onwards (file list and publication times only).

The SHA-256 hash of this file is stored in `results/new_test_2026/plan_manifest.json` before the extraction starts. The scoring
stage refuses to run if this file has changed. Any deviation from the plan is listed, with its reason, in `docs/post_hoc_analyses.md`.

## Why

The held-out year (October 2022 to September 2023) was seen before the protocol was completed, and the robustness analyses P8 to P11
were designed after it had been scored. A period that nobody has looked at tests the frozen models, and the explanation drawn from
P8 to P11, honestly. It also replaces the retrospective reforecast by the forecasts that KNMI actually issued.

## Data

* Target: ENTSO-E Power Statistics, Monthly Hourly Load Values, files for 2025 and 2026, Netherlands, read exactly as in
  `src/build_dataset.py` (`DateShort` + `TimeFrom` as UTC). The 2025 file supplies the lags of the first target days.
* Weather forecasts: KNMI operational HARMONIE-AROME Cy43 P1 (`harmonie_arome_cy43_p1`, version 1.0), run of D-1 at 06:00 UTC,
  grid point nearest to 52.10 N, 5.18 E. Temperature and relative humidity at 2 m and global radiation, with the arithmetic of the
  reforecast extraction: Kelvin to degrees Celsius, fraction to percent, hourly radiation as the accumulation at lead + 1 minus the
  accumulation at the lead of the target hour. The fields are identified by the same GRIB parameter and level codes as in the
  reforecast; if the operational files use other codes, by parameter name, and the extraction log says so. Every field must come
  from the run of D-1 06:00 UTC with the expected lead time, or the day is dropped.
* Observed temperature for set B: KNMI hourly observations at De Bilt, if they cover 1 December 2025 to 30 June 2026. If they do
  not, the set-B models are not scored. This is decided now, not after looking at results.

## Period

* Target days: local days from 9 January to 30 June 2026 with 24 local hours, a weather run of D-1 06:00 UTC and the three load
  lags. The clock-change day 29 March 2026 is excluded, as in the thesis.
* Scored days: 1 February to 30 June 2026. The days before are a burn-in for the SARIMA filter, which starts again after the gap
  since September 2023, and for the inputs of the anchored models that need the forecast of one week earlier. All models are scored
  on the same days. A day without a valid run is dropped for every model.

## Models

No tuning and no new settings. No model is added or removed after the data are opened.

1. Primary: the protocol models as frozen, fitted on the 713 pre-test days (2 October 2020 to 30 September 2022), with the frozen
   settings and, for Random Forest and XGBoost, the five seeds as in the held-out scoring: weekly naive; Linear Regression A to D;
   Polynomial LR B to D; Random Forest A to D; XGBoost A to D; SARIMA A; SARIMAX B to D, with the frozen order and the parameters
   estimated on the same 713 days and the same scaling constants.
2. Primary: the robustness variants as frozen in `results/robustness/`, fitted on the same 713 days: the recent-load sets A+ to D+
   (P8, settings selected per set in P9) and the anchored sets A~, C~ and D~ (P11).
3. Secondary: all models of 1 and 2 refitted on all 1,070 days (2 October 2020 to 30 September 2023) with unchanged settings, to
   see whether six months of data after the April 2023 change help.

## Measures and inference

MAE in MW over all scored hours (primary), RMSE and mean bias (forecast minus actual). Paired daily losses; 7-day moving-block
bootstrap with 2,000 replications and seed 2026; Diebold-Mariano test with HAC variance; Holm correction within each hypothesis.
Monthly MAE is reported descriptively.

## Hypotheses (from the conclusions of the thesis, primary models)

* H1. SARIMAX D has a lower MAE than XGBoost D.
* H2. For each tabular family (Linear Regression, Polynomial LR, Random Forest, XGBoost), set D has a higher MAE than set C: the
  humidity and radiation forecasts hurt after the change. For SARIMAX the absolute C-to-D difference is smaller than for every
  tabular family (descriptive).
* H3. The anchored XGBoost D~ has a lower MAE than XGBoost D, and its mean bias is closer to zero.
* H4. XGBoost D+ does not reach SARIMAX D: its MAE is higher.

A hypothesis about a difference is supported when the 95% bootstrap interval of the paired daily difference excludes zero in the
predicted direction, contradicted when it excludes zero in the other direction, and inconclusive otherwise. All results are
reported, whatever their direction.

## Also recorded

The publication time of every run used, from the KNMI file list, and whether it was before the day-ahead gate closure (noon local
time) of its day.
