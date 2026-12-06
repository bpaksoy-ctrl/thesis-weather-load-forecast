# Legacy scripts

These scripts document how the project moved from a NumPy replica of XGBoost to the real `xgboost` library (post-hoc
analysis P1 in `docs/post_hoc_analyses.md`). They are not part of the pipeline and no reported number depends on them.

- `run_xgboost_real.py` reran the XGBoost stages with the real library once it could be installed.
- `validate_replica.py` compared the replica (`src/hist_booster.py`) with stored outputs of the real library from the
  earlier project. It needs that earlier project, which is not part of this repository.

`src/hist_booster.py` stays in `src/` because `src/models.py` falls back to it when `xgboost` cannot be imported. With the
pinned requirements this fallback is never used, and results from it would carry a dagger (see `config.xgb_label`).
