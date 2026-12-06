# Addendum to the robustness plan: P11, anchored tabular models (exploratory)

Written on 14 November 2026, after the held-out results of P8 were known. P11 is therefore an exploratory follow-up, chosen because
of what P8 showed, and its held-out results are descriptive evidence about a mechanism, not a test of a pre-specified hypothesis.
`docs/robustness_plan.md` is not changed; `src/robustness_anchor.py` stores the hash of this addendum before its first run.

## Why

P8 gave the tabular models the load published up to the origin (sets A+ to D+). They still failed after 1 April 2023 (XGBoost D+
714.8 MW against 382.9 MW for SARIMAX D). Fresher information alone does not explain the robustness of SARIMAX. A remaining
difference is structure: SARIMAX is a regression with seasonally differenced errors (lags 24 and 168 hours), so it effectively
relates changes in load to changes in the weather and anchors its forecasts to recently observed load at the same hour. The tabular
models relate the level of load to the level of the weather. If the structure explains the robustness, a tabular model that
predicts the change against the same hour one week earlier from changes in its inputs should behave like SARIMAX after the change.

## Design

Target: load at hour h of day D minus the load at the same local hour on D-7 (the weekly naive forecast); the forecast is the D-7
load plus the predicted change. Inputs, all known at the origin:

| Column | Definition |
| --- | --- |
| `anchor_lag2_minus_lag7_mw` | load at the same local hour on D-2 minus that on D-7 |
| `anchor_lag14_minus_lag7_mw` | load at the same local hour on D-14 minus that on D-7 |
| `recent_load_24h_change_mw` | as in P8: mean of the 24 published hours before the origin minus the same mean one week earlier |
| `anchor_temperature_change_c` | HARMONIE temperature forecast for hour h of D minus the forecast for hour h of D-7 |
| `anchor_humidity_change_pct` | the same for relative humidity |
| `anchor_radiation_change_j_m2` | the same for global radiation |
| hour, day of week, month | calendar, one-hot as in the protocol |

Sets: A~ (load changes and calendar), C~ (A~ plus the temperature change) and D~ (A~ plus all three weather changes). The D-7
forecasts come from the same reforecast file (run of D-8 06:00 UTC), so they were available at the origin.

Models: Linear Regression (no tuning) and XGBoost, tuned per set on the four validation folds with the protocol grid and rule
(seed 42), then five seeds. One refit on the 713 pre-test days, held-out scoring, the same periods and paired statistics as P8.

Comparisons: XGBoost D~ and Linear Regression D~ against SARIMAX D and against their level counterparts (XGBoost D, Linear
Regression D); C~ to D~ per family.

Reading rule, fixed now: if XGBoost D~ is not reliably worse than SARIMAX D after the change, while XGBoost D and D+ are, the
structure (anchoring on recent same-hour load and modelling changes) is the more likely source of the robustness of SARIMAX.
