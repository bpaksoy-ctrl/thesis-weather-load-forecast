# Day-ahead electricity demand in the Netherlands: what does weather information add?

Code, data and results of an MSc thesis in Data Science and Society, Tilburg University.
Student: Berkay Paksoy. Supervisor: dr. S. M. Kia.

The project forecasts hourly Dutch electricity demand one day ahead (forecast made on D-1 at 06:00 UTC for the 24 local hours of day D)
and measures how much the forecast improves when weather information is added: none (A), observed temperature (B), the HARMONIE
temperature forecast (C), or the temperature, humidity and radiation forecasts (D).

| Research question | Answered in | Main outputs |
|---|---|---|
| RQ1 Which model family forecasts best? | Sprints 3-4 | `results/validation/`, `results/test/` |
| RQ2 What does each kind of weather information add? | Sprints 3-4 | `results/validation/pairwise_contrasts.csv`, `results/test/test_pairwise_contrasts.csv` |
| RQ3 Which inputs drive the best models' forecasts? | Sprint 6 | `results/sprint6/`, `figures/sprint6/` |
| RQ4 Where and when do the forecasts fail? | Sprint 5 | `results/sprint5/`, `figures/sprint5/` |

## Quick start

Tested with Python 3.13.18 on Linux (two CPU cores, 7 GB memory).

```bash
git clone https://github.com/bpaksoy-ctrl/thesis-weather-load-forecast thesis && cd thesis
python3.13 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt      # exact versions of the tested environment (requirements.txt: direct dependencies only)
THESIS_DOWNLOADS=/path/to/downloads python scripts/restore_entsoe_opsd.py   # the ENTSO-E and OPSD files, which are not shipped (see below)
python run_pipeline.py --output reproduction --compare
```

The last command rebuilds everything from the raw data into `reproduction/` (the 27 original stages took 34 minutes on two cores in the
clean-room test; the robustness stages add about 41 minutes and the stages of the test on 2026 data about 11) and then compares
every result file and figure with the frozen copies in this repository. The report is written to
`reproduction/logs/reproduction_report.md`. No credentials are needed; the Energy-Charts responses of the break audit are downloaded
on the first run. The derived files that the public version leaves out are reported as new in the reproduction; the score files
computed from them are compared.

Useful variants:

```bash
python run_pipeline.py --list                                   # the 38 stages with a one-line description
python run_pipeline.py --output reproduction --only sprint6      # one stage (earlier outputs must exist in reproduction/)
python run_pipeline.py --output reproduction --from heldout      # resume from a stage
python -m unittest discover -s tests                            # 88 tests, under a minute; without the ENTSO-E files 23 are skipped
```

Single modules can also be run directly, for example `python -m src.sprint6_explain`. Without `THESIS_OUTPUT` they read and write the
results inside the repository, so only do that when you mean to replace the frozen results.

## How the pipeline is organised

![Pipeline](figures/sprint6/fig7_pipeline_flowchart.png)

| Folder | Content |
|---|---|
| `run_pipeline.py` | Single entry point; runs every stage as its own process, writes logs and `logs/run_summary.json` (versions, git commit, time and status per stage). |
| `src/config.py` | Every shared definition: paths, sample, folds, feature sets, search grids, seeds. |
| `src/build_dataset.py`, `src/data_utils.py` | Raw files to the modelling table; fold and held-out splits with built-in checks. |
| `src/audit_*.py`, `src/eda.py` | Sprint 1 audits of the time base, the April 2023 change and HARMONIE; exploration of the pre-test days. |
| `src/models.py`, `src/sarimax_css.py`, `src/sarima_setup.py` | Model factory (one preprocessing protocol for every family) and the SARIMA/SARIMAX estimator. |
| `src/run_validation.py`, `src/evaluate_tables.py`, `src/inference.py` | Tuning, validation forecasts, selection, bootstrap and Diebold-Mariano inference. |
| `src/run_test.py` | One-time held-out scoring with a freeze manifest; refuses to overwrite existing scores unless run with `--force`, which was used for P1 (real `xgboost` replacing the NumPy replica). |
| `src/break_investigation.py`, `src/post_break_refit.py`, `src/harmonised_sensitivity.py`, `src/audit_harmonie_provenance.py` | Analyses added after the held-out scoring (`docs/post_hoc_analyses.md`). |
| `src/robustness.py`, `src/robustness_anchor.py` | Post hoc robustness analyses P8 to P11 (`docs/robustness_plan.md` and its P11 addendum). |
| `src/new_test_2026.py`, `src/availability.py` | P12: test of the frozen models on unseen data from 2026 (`docs/new_test_2026_plan.md` and amendment 1, hashed before the data were opened) and the publication times of the operational HARMONIE runs. |
| `src/sprint5_*.py` | RQ4 error analysis, regional check and mitigation. |
| `src/sprint6_explain.py`, `src/sprint6_figures.py` | RQ3: permutation importance, SHAP, ALE and model-internal measures. |
| `src/make_report_assets.py`, `src/report_tables.py`, `src/plot_style.py` | Report figures and tables. |
| `tests/` | Unit and integration tests. |
| `verification/` | Independent re-derivation of key numbers (`independent_check.py`, `check_sprint5.py`), the reproduction comparison (`compare_reproduction.py`) and the HARMONIE re-extraction check (`reproduce_harmonie_sample.py`, resumable runner `run_reproduction_incremental.py`). |
| `scripts/make_raw_subsets.py` | Cuts the shipped raw subsets from the full downloads. |
| `scripts/extract_harmonie_operational_2026.py`, `scripts/harmonie_publication_times.py` | Download and point extraction of the operational 2026 forecasts, and the KNMI file list with publication times (need `KNMI_API_KEY`; not pipeline stages, their outputs are shipped in `data/raw/06_HARMONIE_operationeel_2026/`). |
| `legacy/` | Scripts of the switch from a NumPy XGBoost replica to the real library; not part of the pipeline. |
| `data/` | Inputs, see `data/README.md`. |
| `docs/` | Protocol amendments, post-hoc analyses, the code walkthrough and the reproducibility record. |

## Documentation

* `docs/design_decisions.md`: walkthrough of the code in run order, with the reason for every significant choice and how it is checked.
* `docs/REPRODUCIBILITY.md`: environment, seeds, runtimes and the result of the clean-room rerun.
* `docs/protocol_amendments.md`: amendments to the Sprint 2 protocol, written before the held-out year was scored (frozen by hash).
* `docs/post_hoc_analyses.md`: everything added after the held-out scoring (P1 to P12), with the deviations from the plans.
* `docs/robustness_plan.md`, `docs/robustness_plan_addendum_P11.md`, `docs/new_test_2026_plan.md`, `docs/new_test_2026_plan_amendment1.md`: plans written before the runs they govern; their hashes are checked by the pipeline.
* `data/README.md`: sources, subsets, hashes and licences of the data.
* `CHANGELOG.md`: what changed in which sprint.

## Results map

| Path | Content |
|---|---|
| `results/sprint1/` | Time-base audit, target-break audit, HARMONIE audit, EDA tables |
| `results/sprint3/`, `results/sprint3_exploratory/` | Assumption diagnostics; humidity, radiation and holiday ablations |
| `results/sprint4/` | Tuning results, frozen hyperparameters, SARIMA order selection |
| `results/validation/` | Fold metrics, forecasts, daily losses, paired contrasts, `selection.json` |
| `results/test/` | Freeze manifest, held-out scores (full year, before and after the change, quarters), forecasts, contrasts |
| `results/break_investigation/` | The April 2023 change: CBS reconciliation, Transparency Platform comparison, country control, refit check, correction attempt |
| `results/harmonie_audit/` | HARMONIE provenance and leakage tests |
| `results/sprint5/` | RQ4 group errors, residual diagnostics, peaks, extreme days, regional check, mitigation |
| `results/sprint6/` | RQ3 permutation importance (long and summary tables, by window and by daypart), SHAP, ALE, internal measures, checks |
| `results/robustness/` | P8 to P11: per-set tuning, validation and held-out scores, monthly refits, anchored models, thesis tables |
| `results/new_test_2026/` | P12: plan manifest, forecasts, scores, hypotheses H1 to H4, monthly MAE, descriptive extras, thesis tables |
| `results/availability/` | Publication times of the operational 06:00 UTC HARMONIE runs of 2026 |
| `results/verification/` | Re-extraction of 20 reforecast days from the KNMI archive, compared with the shipped CSV |
| `figures/` | All report figures, one folder per report |

## Data, licences and credentials

The code is released under the MIT licence (`LICENSE`); the data keep their own licences. All inputs are in `data/` except the ENTSO-E and OPSD files; `data/README.md` lists sources, licences and hashes. KNMI, CBS and
Energy-Charts data are CC BY 4.0. The ENTSO-E terms of use do not allow the Power Statistics files to be redistributed, and OPSD
re-publishes ENTSO-E data, so this public version leaves out these ten raw files and the 18 derived files that contain the hourly
load series. `EXCLUDED_FILES.csv` lists all 28 with size, SHA-256 and reason. Download the originals (URLs in `data/raw/MANIFEST.csv`
and `data/raw/07_ENTSOE_2025_2026/MANIFEST.csv`) and run `THESIS_DOWNLOADS=<folder> python scripts/restore_entsoe_opsd.py`: it cuts
them as the shipped subsets were cut and checks the hashes. ENTSO-E revises its files, so a later download can differ.
The repository contains no credentials. The HARMONIE extraction notebook of the project is not included because it contains a personal
KNMI API key; do not publish it, and regenerate the key if it was ever shared. The download scripts read a key from `KNMI_API_KEY`; the
anonymous key that KNMI publishes for its open data is enough for the operational forecasts and the re-extraction check.
