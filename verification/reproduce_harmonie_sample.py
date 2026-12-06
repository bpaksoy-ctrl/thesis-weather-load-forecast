"""Re-extract a random sample of target days from the KNMI reforecast and compare them with the CSV used in the thesis.

Checks two things that the audit could not check without the GRIB files:
1. the GRIB header of every member used says that it belongs to the run of D-1 at 06:00 UTC, with the expected lead time;
2. the values in the CSV can be reproduced.

Needs: network access, the packages remotezip and eccodes, and your own KNMI API key.
This script was not run during the audit, because the audit environment has neither network access nor these packages. Its offline parts are covered by tests/test_reproduce_harmonie.py.

Usage (one line per command):
    export KNMI_API_KEY="your key"        # set it in the shell only; never write the key into a file
    python verification/reproduce_harmonie_sample.py --csv /path/to/harmonie_day_ahead_weather.csv --days 20

Expect about one minute per day. Use --dry-run to list the sample without contacting KNMI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "harmonie_arome_cy43_p1_reforecast"
VERSION = "1.0"
LAT, LON = 52.10, 5.18
FIELDS = {(11, 2): "temperature", (52, 2): "humidity", (117, 0): "radiation"}
TOLERANCE = {"temperature_fcst_c": 1e-6, "relative_humidity_fcst_pct": 1e-6, "solar_radiation_fcst_j_m2": 1e-2}
RUN_HOUR = "06"


def target_hours(date: str) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, list[int]] | None:
    """Local hours, UTC hours and lead hours of one target day, as in the extraction notebook. Clock-change days return None."""
    day = pd.Timestamp(date)
    start = pd.Timestamp(day.date(), tz="Europe/Amsterdam")
    local = pd.date_range(start=start, end=start + pd.DateOffset(days=1), inclusive="left", freq="h")
    if len(local) != 24:
        return None
    origin = pd.Timestamp((day - pd.Timedelta(days=1)).strftime("%Y-%m-%d") + f" {RUN_HOUR}:00:00", tz="UTC")
    utc = local.tz_convert("UTC")
    leads = [int((t - origin) / pd.Timedelta(hours=1)) for t in utc]
    return local, utc, leads


def issue_stamp(date: str) -> str:
    return (pd.Timestamp(date) - pd.Timedelta(days=1)).strftime("%Y%m%d")


def archive_name(date: str) -> str:
    return f"HA43_P1_{issue_stamp(date)}{RUN_HOUR}.zip"


def member_name(date: str, lead: int) -> str:
    return f"HA43_N20_{issue_stamp(date)}{RUN_HOUR}00_{lead:03d}00_GB"


def check_headers(date: str, parsed: dict) -> list[str]:
    """Every field read must come from the run of D-1 at 06:00 UTC and carry the lead of its file. Radiation is accumulated from step 0."""
    problems = []
    expected_date = int(issue_stamp(date))
    for lead, fields in parsed.items():
        for name in ("temperature", "humidity", "radiation"):
            if name not in fields:
                problems.append(f"{date} lead {lead}: {name} missing")
                continue
            item = fields[name]
            if int(item["data_date"]) != expected_date:
                problems.append(f"{date} lead {lead} {name}: dataDate {item['data_date']}")
            if int(item["data_time"]) != 600:
                problems.append(f"{date} lead {lead} {name}: dataTime {item['data_time']}")
            expected_step = f"0-{lead}" if name == "radiation" else str(lead)
            if str(item["step"]) != expected_step:
                problems.append(f"{date} lead {lead} {name}: stepRange {item['step']}")
    return problems


def rebuild_day(date: str, parsed: dict) -> pd.DataFrame:
    """The same arithmetic as the notebook: K to Celsius, fraction to percent, and the difference of accumulated radiation."""
    hours = target_hours(date)
    if hours is None:
        raise ValueError(f"{date} is a clock-change day.")
    _, utc, leads = hours
    rows = []
    for when, lead in zip(utc, leads):
        now, later = parsed[lead], parsed[lead + 1]
        rows.append({"target_time_utc": when, "lead_hour": lead, "temperature_fcst_c": now["temperature"]["value"] - 273.15, "relative_humidity_fcst_pct": now["humidity"]["value"] * 100, "solar_radiation_fcst_j_m2": later["radiation"]["value"] - now["radiation"]["value"]})
    return pd.DataFrame(rows)


def compare_day(csv_day: pd.DataFrame, rebuilt: pd.DataFrame) -> pd.DataFrame:
    """One row per hour with the absolute difference per variable and a pass flag."""
    merged = csv_day.merge(rebuilt, on="target_time_utc", suffixes=("_csv", "_grib"), validate="one_to_one")
    if len(merged) != 24:
        raise ValueError(f"Expected 24 matched hours, found {len(merged)}.")
    out = merged[["target_time_utc"]].copy()
    ok = np.ones(len(merged), dtype=bool)
    for column, tolerance in TOLERANCE.items():
        difference = (merged[f"{column}_csv"] - merged[f"{column}_grib"]).abs()
        out[f"abs_diff_{column}"] = difference
        ok &= difference.to_numpy() <= tolerance
    out["lead_equal"] = (merged["lead_hour_csv"] == merged["lead_hour_grib"]).to_numpy()
    out["pass"] = ok & out["lead_equal"].to_numpy()
    return out


def read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["target_time_utc"] = pd.to_datetime(frame["target_time_utc"], utc=True)
    frame["local_date"] = frame["target_time_utc"].dt.tz_convert("Europe/Amsterdam").dt.strftime("%Y-%m-%d")
    return frame


def sample_days(frame: pd.DataFrame, n: int, seed: int) -> list[str]:
    days = np.array(sorted(frame["local_date"].unique()))
    return sorted(np.random.default_rng(seed).choice(days, size=min(n, len(days)), replace=False).tolist())


def read_grib(grib_bytes: bytes) -> dict:
    """Read the three fields at the grid point nearest De Bilt, with the GRIB header of each message."""
    from eccodes import codes_get, codes_grib_find_nearest, codes_grib_new_from_file, codes_release

    result = {}
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(grib_bytes)
        path = handle.name
    try:
        with open(path, "rb") as grib:
            while True:
                gid = codes_grib_new_from_file(grib)
                if gid is None:
                    break
                try:
                    name = FIELDS.get((codes_get(gid, "indicatorOfParameter"), codes_get(gid, "level")))
                    if name is not None:
                        nearest = codes_grib_find_nearest(gid, LAT, LON)[0]
                        result[name] = {"value": nearest["value"], "data_date": codes_get(gid, "dataDate"), "data_time": codes_get(gid, "dataTime"), "step": codes_get(gid, "stepRange")}
                finally:
                    codes_release(gid)
    finally:
        os.remove(path)
    return result


def temporary_url(filename: str, key: str) -> str:
    url = f"https://api.dataplatform.knmi.nl/open-data/v1/datasets/{DATASET}/versions/{VERSION}/files/{filename}/url"
    request = urllib.request.Request(url, headers={"Authorization": key})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode())["temporaryDownloadUrl"]


def fetch_day(date: str, key: str, retries: int = 6) -> dict:
    """Download only the GRIB members needed for one day. A fresh temporary link is requested on each attempt."""
    from remotezip import RemoteZip

    hours = target_hours(date)
    if hours is None:
        raise ValueError(f"{date} is a clock-change day.")
    leads = hours[2]
    needed = sorted(set(leads + [lead + 1 for lead in leads]))
    for attempt in range(retries):
        try:
            with RemoteZip(temporary_url(archive_name(date), key)) as archive:
                return {lead: read_grib(archive.read(member_name(date, lead))) for lead in needed}
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == retries - 1:
                raise
            wait = int(error.headers.get("Retry-After") or 60 * (attempt + 1))
            print(f"KNMI rate limit; waiting {wait} seconds.")
            time.sleep(wait)
    raise RuntimeError(f"Could not read {date}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, type=Path, help="harmonie_day_ahead_weather.csv")
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("harmonie_reproduction_check.csv"))
    parser.add_argument("--dry-run", action="store_true", help="list the sample and the archive names without contacting KNMI")
    args = parser.parse_args()

    frame = read_csv(args.csv)
    days = sample_days(frame, args.days, args.seed)
    if args.dry_run:
        for day in days:
            print(day, archive_name(day))
        return 0
    key = os.environ.get("KNMI_API_KEY")
    if not key:
        print("Set KNMI_API_KEY in your shell first. The key is read from the environment and is never printed or saved.")
        return 2

    results, header_problems, failed = [], [], []
    for position, day in enumerate(days, start=1):
        print(f"[{position}/{len(days)}] {day}")
        try:
            parsed = fetch_day(day, key)
            header_problems += check_headers(day, parsed)
            part = compare_day(frame[frame["local_date"] == day], rebuild_day(day, parsed))
            part.insert(0, "local_date", day)
            results.append(part)
        except Exception as error:  # a failed day is reported and does not stop the check
            failed.append(f"{day}: {type(error).__name__}")
        time.sleep(3)
    if results:
        table = pd.concat(results, ignore_index=True)
        table.to_csv(args.out, index=False)
        print(f"\nDays compared: {table['local_date'].nunique()} of {len(days)}; hours: {len(table)}")
        for column in TOLERANCE:
            print(f"Largest absolute difference in {column}: {table['abs_diff_' + column].max():.8g}")
        print(f"Hours outside tolerance: {int((~table['pass']).sum())}")
        print(f"Results written to {args.out}")
        reproduced = bool(table["pass"].all())
    else:
        reproduced = False
    print(f"GRIB header problems: {len(header_problems)}")
    for line in header_problems[:30]:
        print("  ", line)
    print(f"Failed days: {len(failed)}")
    for line in failed:
        print("  ", line)
    clean = reproduced and not header_problems and not failed
    print("\nRESULT:", "All sampled days reproduced; every GRIB header confirms the D-1 06:00 UTC run." if clean else "Not fully reproduced: see the lines above.")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
