# Independent re-implementation (P13)

Two scripts that check the tabular results without using any code from `src/`. They were written from the
method description in Chapter 3 of the thesis and read the raw files in `data/raw/` directly.

```
python -I verification/independent_reimplementation/reimplement.py data/raw results/independent_reimplementation
python -I verification/independent_reimplementation/time_base_checks.py data/raw results/independent_reimplementation
```

Both run in under a minute on two cores (Python packages as in `requirements-lock.txt`).

`reimplement.py` rebuilds the target days (24 local hours, clock-change days and days with lags on them excluded),
the load 2, 7 and 14 days earlier at the same local hour, hour, weekday and month indicators (first level dropped)
and sets A, C and D from the HARMONIE run of D-1 06:00 UTC. It refits XGBoost with the frozen settings (500 trees,
depth 4, learning rate 0.05, minimum child weight 10, subsample 0.8, column sample 0.9, lambda 10; seeds 0 to 4,
whereas the pipeline uses 42, 1, 2, 3, 4) and Linear Regression D, and scores the four validation folds, the
held-out year (split at 1 April 2023) and the 2026 test with the models fitted on the 713 pre-test days.

| MAE (MW) | Validation | Before change | After change | 2026 |
|---|---|---|---|---|
| XGBoost D, thesis / re-implementation | 469.4 / 469.4 | 508.2 / 509.1 | 732.9 / 733.9 | 955.8 / 956.8 |
| XGBoost C | 596.8 / 596.4 | 580.1 / 579.4 | 454.6 / 455.2 | 674.0 / 675.9 |
| XGBoost A | 616.1 / 616.1 | 606.6 / 605.9 | 452.3 / 452.8 | 633.3 / 633.8 |
| Linear Regression D | 528.8 / 528.8 | 587.1 / 587.1 | 745.4 / 745.4 | 931.5 / 931.5 |
| Weekly naive | 682.6 / 682.6 | 761.6 / 761.6 | 488.4 / 488.4 | 664.5 / 664.5 |

`time_base_checks.py` adds three checks that do not depend on any model:

* Load: the steepest weekday morning rise starts at 05:00 UTC from November to February and at 04:00 UTC from April
  to October in 2021, 2022, 2023 and 2026 (one exception, August 2022, at 03:00), the same local time all year,
  as expected for UTC labels.
* Weather: the HARMONIE radiation labelled t matches the De Bilt observation of the hour starting at t best in all four
  periods (MAE 35, 18, 49 and 42 W/m2 against 51, 26, 74 and 64 W/m2 for the hour ending at t), so the reforecast and
  the operational forecasts are aligned with the load hour in the same way.
* Data only: the weekday midday-minus-night load falls by 190.5 MW per MJ/m2 of daily radiation in April to September
  2022 but by 36.7 MW in 2023, and by 230.3 MW in February to June 2022 against 69.4 MW in 2026.

The hourly forecast files written next to the JSON results contain ENTSO-E values and are not shipped.
