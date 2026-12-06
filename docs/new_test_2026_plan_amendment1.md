# P12 plan, amendment 1 (16 November 2026, before any 2026 load value was analysed)

Noticed while implementing the plan, before the data were opened. The plan itself (`docs/new_test_2026_plan.md`) is unchanged; this
file adds to it and is hashed in `results/new_test_2026/plan_manifest.json` as well.

## SARIMA and SARIMAX: history of the filter

The plan let the SARIMA filter start again on 9 January 2026. The frozen order has seasonal moving-average terms at 24 and 168
hours, whose start-up error dies out slowly, so a filter started on 9 January would still carry it in February and would put the
time-series models at a disadvantage that has nothing to do with their forecasting ability.

The filter therefore runs on a gap-free hourly series from 1 January 2025, 00:00 UTC, to the end of the test period, with the load
of the ENTSO-E files for 2025 and 2026. Before the first hour that is covered by an operational forecast, the weather regressors are
the KNMI hourly observations at De Bilt, aligned as in the HARMONIE audit (temperature and relative humidity at the hour, radiation
of the hour that ends one hour later), converted to the units of the forecasts and standardised with the original constants. These
values only enter the past residuals of the filter: every forecast uses operational forecasts for its own target hours. Parameters
and scaling constants stay as estimated on the training days.

## Hours without a forecast

Hours inside the test segment without an operational forecast (the clock-change day 29 March 2026 and any missing run) are filled
for the SARIMA filter from the same UTC hour one day earlier, as in the thesis. Such days are not scored.

## Status of the checks done so far

The ENTSO-E files for 2025 and 2026 were checked for gaps, duplicates and coverage only (complete hourly series, coverage ratio 100
for every hour). No load value, forecast error or score for 2026 has been computed.
