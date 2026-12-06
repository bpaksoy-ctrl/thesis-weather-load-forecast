"""Restore the ENTSO-E and OPSD inputs that the public repository does not ship.

The ENTSO-E terms of use do not allow the Power Statistics files to be redistributed, and the OPSD file re-publishes
ENTSO-E data, so the public version of this repository leaves them out (see EXCLUDED_FILES.csv). Download the originals
yourself, put them in one folder, and let this script cut them exactly as the shipped subsets were cut
(scripts/make_raw_subsets.py). It then compares every file with the SHA-256 hashes in data/raw/MANIFEST.csv and
data/raw/07_ENTSOE_2025_2026/MANIFEST.csv.

Downloads:
  monthly_hourly_load_values_2019.csv to monthly_hourly_load_values_2026.csv   https://www.entsoe.eu/data/power-stats/
  time_series_60min_singleindex.csv                                            https://data.open-power-system-data.org/time_series/

Usage: THESIS_DOWNLOADS=/path/to/downloads python scripts/restore_entsoe_opsd.py

ENTSO-E revises its files, so a later download can differ from the one used in the thesis. The script then reports
DIFFERENT for that file, and a rerun of the pipeline may give slightly different numbers.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_raw_subsets import ROOT, sha256, subset_entsoe, subset_opsd  # noqa: E402

RAW = ROOT / "data" / "raw"
NEW = RAW / "07_ENTSOE_2025_2026"
TARGETS = {f"monthly_hourly_load_values_{year}.csv": [RAW / "01_ENTSOE_Origineel"] for year in range(2019, 2026)}
TARGETS["monthly_hourly_load_values_2025.csv"].append(NEW / "01_ENTSOE_Origineel")
TARGETS["monthly_hourly_load_values_2026.csv"] = [NEW / "01_ENTSOE_Origineel"]
TARGETS["time_series_60min_singleindex.csv"] = [RAW / "03_OPSD_Raw"]


def expected_hashes() -> dict[Path, str]:
    hashes = {}
    with open(RAW / "MANIFEST.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            hashes[RAW / row["path"]] = row["sha256"]
    with open(NEW / "MANIFEST.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            hashes[NEW / row["file"]] = row["sha256"]
    return hashes


def main() -> int:
    folder = os.environ.get("THESIS_DOWNLOADS")
    if not folder:
        print(__doc__)
        return 2
    expected, missing, different = expected_hashes(), 0, 0
    for name, folders in TARGETS.items():
        source = Path(folder) / name
        if not source.exists():
            print(f"missing download   {name}")
            missing += 1
            continue
        for out in folders:
            out.mkdir(parents=True, exist_ok=True)
            target = out / name
            (subset_opsd if name.startswith("time_series") else subset_entsoe)(source, target)
            same = sha256(target) == expected.get(target)
            different += not same
            print(f"{'OK       ' if same else 'DIFFERENT'}          {target.relative_to(ROOT)}")
    print(f"{missing} downloads missing; {different} files differ from the manifests")
    return 1 if missing or different else 0


if __name__ == "__main__":
    sys.exit(main())
