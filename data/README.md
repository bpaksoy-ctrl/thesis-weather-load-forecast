# Data

Everything the pipeline reads is in this folder, except the ENTSO-E and OPSD files, which may not be redistributed (see Licences and
attribution); `scripts/restore_entsoe_opsd.py` restores them from your own downloads. No credentials are needed.
`python run_pipeline.py` rebuilds every derived file from `data/raw/` and the other inputs listed here.

## Folder map

Files listed in `EXCLUDED_FILES.csv` (repository root) are not in the public version.

| Path | What it is | Produced by |
|---|---|---|
| `raw/` | Subsets of the original downloads, cut to what the pipeline reads (73 MB). Hashes in `raw/MANIFEST.csv`. | `scripts/make_raw_subsets.py` from the full downloads |
| `model_ready_v2.csv` | Modelling table: 1,070 target days x 24 local hours, lags, calendar, weather sets A to D, retrospective labels. | `src/build_dataset.py` (stage `dataset`) |
| `model_ready_v2_audit.json` | Row counts, excluded days and alignment checks of the table above. | `src/build_dataset.py` |
| `dutch_public_holidays.csv` | 33 Dutch public holidays, 25 December 2020 to 29 May 2023. Used for the holiday indicator (Sprint 3) and day types (Sprint 5). Easter Sunday 2021 and 2023 were added on 14 November 2026 (C1); both days are outside the sample, so no result changed. | compiled in Sprint 3; the source of the list was not recorded |
| `harmonie_notebook_facts.json` | Non-secret facts copied from the HARMONIE extraction notebook (file names, GRIB fields, run time, grid point). | copied from the notebook in the HARMONIE audit (9 November 2026) |
| `external/cbs_84575NED_monthly.json` | CBS StatLine 84575NED, monthly electricity balance of the Netherlands. Version with data up to August 2026 (CBS update of 30 October 2026), stored on 9 November 2026; SHA-256 `d93987535fd46a9495e01ba9cb2d7d286abcc020b02f6056db228d9662f4aaa0`. All CBS numbers in the thesis use this file. | downloaded by `src/break_investigation.py` |
| `external/cbs_84575NED_monthly_rev20261113.json` | The same table after the CBS revision of 13 November 2026 (2021-2025: distribution losses and net production from wind, solar, biomass and natural gas), downloaded on 14 November 2026 with the same query; SHA-256 `9aa887b6bc2c173b0d235652e4c3d278cbdd8be3f376d297fa307d15b3d0d7fc`. Only used by the revision check. | downloaded for `scripts/cbs_revision_check.py` |
| `external/energy_charts_nl_2021.json` to `_2024.json` | Energy-Charts API, public net power and load of the Netherlands, 15-minute values. Energy-Charts re-publishes ENTSO-E Transparency Platform data, so it is not independent of the ENTSO-E file; it only checks our own processing. | downloaded by `src/break_investigation.py` |
| `reference/` | Key columns and scores of the earlier, misaligned version of the table; only used for the old-versus-new comparison table. | earlier project |

The derived table contains the hourly ENTSO-E series, so the public version does not ship it. A full run writes it into the output
folder; rebuilt from downloads restored with `scripts/restore_entsoe_opsd.py`, it has SHA-256
`445e6bbbda20f3d1ae3fbe7bb80f00bd8492de679437d4419aa6c2dcc04f3cf3` (tested on 6 December 2026).

## Raw data and how the subsets were made

`scripts/make_raw_subsets.py` reads the full original downloads (set `THESIS_RAW_FULL`) and writes `raw/`. Rows and columns that are
kept are copied byte for byte, so the parsers of the pipeline see the same text as in the originals. `raw/MANIFEST.csv` lists, for every
file, the rule that was applied, the size and SHA-256 hash of the subset and of the original, the source and the licence.

| Folder | Source | Kept |
|---|---|---|
| `01_ENTSOE_Origineel/` | ENTSO-E Power Statistics, Monthly Hourly Load Values, yearly files 2019 to 2025 | Netherlands for every year; for 2021 to 2024 also BE, DE, AT, FR, DK, LU and CH (country control of the April 2023 change). All columns. |
| `02_KNMI_Uurmetingen_De_Bilt/` | KNMI hourly observations, station 260 De Bilt | unchanged |
| `03_OPSD_Raw/` | Open Power System Data, time series 60 min single index | `utc_timestamp` and `NL_load_actual_entsoe_transparency` (time-base audit) |
| `04_HARMONIE_Uit_GRIB_Geextraheerd/` | Point extraction (52.10 N, 5.18 E) from the KNMI HARMONIE-AROME Cy43 P1 reforecast, run of D-1 06:00 UTC | unchanged (raw and cleaned file) |
| `05_KNMI_Uurmetingen_10_stations/` | KNMI hourly observations of ten stations (Sprint 5 regional check) | columns STN, YYYYMMDD, HH, T, Q; dates 1 September 2021 to 31 October 2023; KNMI header kept |
| `06_HARMONIE_operationeel_2026/` | Point extraction (grid point nearest 52.10 N, 5.18 E) from the operational KNMI HARMONIE-AROME Cy43 P1 forecasts, run of D-1 06:00 UTC, target days 9 January to 30 June 2026 (P12, V2.2); `operational_files.csv` is the KNMI file list with publication times | written by `scripts/extract_harmonie_operational_2026.py`; `extraction_log.csv` lists every day; the per-day `cache/` is not needed |
| `07_ENTSOE_2025_2026/` | ENTSO-E Power Statistics, Monthly Hourly Load Values, yearly files 2025 and 2026 as downloaded on 16 November 2026 (2026: 1 January to 30 June) | Netherlands only, all columns; `MANIFEST.csv` has the hashes of the subsets and of the full downloads |

The subsets reproduce the modelling table byte for byte: `THESIS_OUTPUT=/tmp/rebuild python -m src.build_dataset` gives the hash above.

### The HARMONIE extraction

The weather forecasts were extracted from the KNMI Data Platform with a notebook (`01_eda_full.ipynb`) that is not shipped,
because it contains a personal API key. `harmonie_notebook_facts.json` holds what the audit needs from it.
`verification/reproduce_harmonie_sample.py` can re-extract a sample of days with your own key in the environment variable
`KNMI_API_KEY`; the key is never written to a file. The extraction itself is not part of `run_pipeline.py`.

## Licences and attribution

| Data | Licence | Attribution |
|---|---|---|
| KNMI hourly observations; HARMONIE-AROME reforecast | CC BY 4.0 | KNMI |
| CBS StatLine 84575NED | CC BY 4.0 | CBS |
| Energy-Charts API | CC BY 4.0 unless a response states otherwise (these responses carry no other licence) | energy-charts.info (Fraunhofer ISE) |
| ENTSO-E Power Statistics | ENTSO-E terms of use | ENTSO-E |
| Open Power System Data | OPSD attribution; the primary data are from the ENTSO-E Transparency Platform | Open Power System Data |

The ENTSO-E terms of use do not allow redistribution, so the public repository leaves out `raw/01_ENTSOE_Origineel/`, `raw/03_OPSD_Raw/`
and `raw/07_ENTSOE_2025_2026/01_ENTSOE_Origineel/`, together with the derived files that contain the hourly load series
(`EXCLUDED_FILES.csv`). Download the originals from the URLs in the two manifests and run
`THESIS_DOWNLOADS=<folder> python scripts/restore_entsoe_opsd.py`; it writes the subsets and checks them against the manifests.

## Known limits of the inputs

* The holiday list has Easter Sunday only for 2022 (17 April); 4 April 2021 and 9 April 2023 are missing, while Pentecost Sunday is
  listed every year. Both days are Sundays, so only the Sprint 3 holiday indicator and the Sprint 5 day-type labels of those two days
  are affected. The list is left as it was used, because changing it now would change frozen results.
* Days with a daylight-saving change have 23 or 25 local hours and are excluded from the modelling table (Sprint 2 protocol).
* ENTSO-E changed the definition of the Dutch load series on 1 April 2023 (see `results/break_investigation/`).
