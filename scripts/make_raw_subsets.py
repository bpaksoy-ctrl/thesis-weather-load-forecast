"""Create the raw-data subsets that the repository ships in data/raw, from the full original downloads.

The pipeline only needs some rows and columns of two very large source files. This script keeps exactly those, without
changing any value, and copies the smaller sources unchanged. It records SHA-256 hashes of every original and every
subset in data/raw/MANIFEST.csv, so anyone can check that the shipped files come from the stated originals.

    ENTSO-E monthly hourly load values 2019-2025: rows of NL in every year, plus the seven control countries of the break
                                                  investigation in 2021-2024; all columns, original line text.
    OPSD time series (60 min, single index):      columns utc_timestamp and NL_load_actual_entsoe_transparency.
    KNMI De Bilt hourly observations:             copied unchanged.
    HARMONIE day-ahead extraction (two CSVs):     copied unchanged.

    KNMI ten stations (Sprint 5 regional check):  columns STN, YYYYMMDD, HH, T, Q for September 2021 to October 2023.

Usage: THESIS_RAW_FULL=/path/to/original/downloads THESIS_KNMI_STATIONS=/path/to/uurgeg_files python scripts/make_raw_subsets.py
(THESIS_KNMI_STATIONS defaults to data/external/knmi, the download cache of src/sprint5_regional.py.)
"""
from __future__ import annotations

import csv
import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
COUNTRIES = {"NL", "BE", "DE", "AT", "FR", "DK", "LU", "CH"}   # NL plus the control countries of src/break_investigation.py
CONTROL_YEARS = range(2021, 2025)                                # the years the break investigation reads; other years keep NL only
OPSD_COLUMNS = ["utc_timestamp", "NL_load_actual_entsoe_transparency"]

SOURCES = {
    "01_ENTSOE_Origineel": ("ENTSO-E Power Statistics, Monthly Hourly Load Values (yearly CSV files)", "https://www.entsoe.eu/data/power-stats/", "ENTSO-E terms of use; check before publishing the repository"),
    "02_KNMI_Uurmetingen_De_Bilt": ("KNMI hourly observations, station 260 De Bilt", "https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens", "CC BY 4.0, source KNMI"),
    "03_OPSD_Raw": ("Open Power System Data, Time series 60 min single index", "https://data.open-power-system-data.org/time_series/", "OPSD attribution; primary data ENTSO-E Transparency; check before publishing the repository"),
    "04_HARMONIE_Uit_GRIB_Geextraheerd": ("Point extraction from the KNMI HARMONIE-AROME Cy43 P1 reforecast", "https://dataplatform.knmi.nl/dataset/harmonie-arome-cy43-p1-reforecast-1-0", "CC BY 4.0, source KNMI"),
    "05_KNMI_Uurmetingen_10_stations": ("KNMI hourly observations of ten stations (Sprint 5 regional check)", "https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens", "CC BY 4.0, source KNMI"),
}
STATION_COLUMNS = ["STN", "YYYYMMDD", "HH", "T", "Q"]
STATION_DATES = (20210901, 20231031)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def subset_entsoe(source: Path, target: Path) -> str:
    """Keep the header and every line of the countries needed for that year. Lines are written back byte for byte."""
    year = int(source.stem.rsplit("_", 1)[-1])
    countries = COUNTRIES if year in CONTROL_YEARS else {"NL"}
    with open(source, "rb") as handle:
        header = handle.readline()
        text = header.decode("utf-8-sig", errors="replace")
        sep = "\t" if text.count("\t") > text.count(";") else ";"
        column = [c.strip() for c in text.rstrip("\r\n").split(sep)].index("CountryCode")
        kept = [header]
        for line in handle:
            fields = line.decode("utf-8", errors="replace").split(sep)
            if len(fields) > column and fields[column].strip() in countries:
                kept.append(line)
    with open(target, "wb") as handle:
        handle.writelines(kept)
    return f"rows of {', '.join(sorted(countries))}; all columns"


def subset_opsd(source: Path, target: Path) -> str:
    with open(source, newline="", encoding="utf-8") as handle, open(target, "w", newline="", encoding="utf-8") as out:
        reader = csv.DictReader(handle)
        writer = csv.writer(out)
        writer.writerow(OPSD_COLUMNS)
        for row in reader:
            writer.writerow([row[c] for c in OPSD_COLUMNS])
    return "columns " + ", ".join(OPSD_COLUMNS)


def subset_station(source: Path, target: Path) -> str:
    """Keep the KNMI comment header, then the columns STN, YYYYMMDD, HH, T and Q for the dates the regional check uses. Values are copied as text."""
    lines = source.read_text(encoding="latin-1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("# STN,YYYYMMDD"))
    names = [x.strip() for x in lines[start].lstrip("#").split(",")]
    keep = [names.index(c) for c in STATION_COLUMNS]
    out = lines[:start] + ["# " + ",".join(STATION_COLUMNS)]
    for line in lines[start + 1:]:
        fields = line.split(",")
        if len(fields) < len(names) or not fields[1].strip().isdigit():
            continue
        if STATION_DATES[0] <= int(fields[1]) <= STATION_DATES[1]:
            out.append(",".join(fields[k] for k in keep))
    target.write_text("\n".join(out) + "\n", encoding="latin-1")
    return f"columns {', '.join(STATION_COLUMNS)}; dates {STATION_DATES[0]} to {STATION_DATES[1]}"


def main() -> int:
    full = os.environ.get("THESIS_RAW_FULL")
    if not full:
        print("Set THESIS_RAW_FULL to the folder with the full original downloads.")
        return 2
    full = Path(full)
    stations = Path(os.environ.get("THESIS_KNMI_STATIONS", str(ROOT / "data" / "external" / "knmi")))
    rows = []
    for folder in SOURCES:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
        origin = stations if folder == "05_KNMI_Uurmetingen_10_stations" else full / folder
        for source in sorted(origin.iterdir()):
            if source.name.startswith("."):
                continue
            target = OUT / folder / source.name
            if folder == "01_ENTSOE_Origineel":
                rule = subset_entsoe(source, target)
            elif folder == "03_OPSD_Raw":
                rule = subset_opsd(source, target)
            elif folder == "05_KNMI_Uurmetingen_10_stations":
                rule = subset_station(source, target)
            else:
                shutil.copyfile(source, target)
                rule = "unchanged copy"
            name, url, licence = SOURCES[folder]
            rows.append(dict(path=f"{folder}/{source.name}", bytes=target.stat().st_size, sha256=sha256(target), rule=rule, original_bytes=source.stat().st_size, original_sha256=sha256(source), source=name, url=url, licence=licence))
            print(f"{folder}/{source.name}: {source.stat().st_size:,} -> {target.stat().st_size:,} bytes")
    with open(OUT / "MANIFEST.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
