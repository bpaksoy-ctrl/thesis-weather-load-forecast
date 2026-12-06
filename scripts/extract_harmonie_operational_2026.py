"""Extract the operational HARMONIE-AROME Cy43 P1 forecasts for the 2026 test (P12), at the grid point nearest De Bilt.

Same choices as the reforecast extraction of the thesis data: the run of D-1 06:00 UTC, temperature and relative humidity at 2 m
(GRIB1 parameters 11 and 52 at level 2) and global radiation (parameter 117, accumulated from step 0), Kelvin to degrees Celsius,
fraction to percent, hourly radiation as the accumulation at lead + 1 minus the accumulation at the lead of the target hour, and
negative hourly radiation set to zero as in the cleaned thesis file. Every field must carry dataDate D-1, dataTime 600 and the
expected step, otherwise the day is dropped.

Only the needed GRIB members are downloaded: the tar headers are read with small range requests, then the members for the leads
of the target day. Access uses an API key from the environment variable KNMI_API_KEY; the key is never printed or written.

Usage: KNMI_API_KEY=... python scripts/extract_harmonie_operational_2026.py --start 2026-01-09 --end 2026-06-30 --out data/raw/06_HARMONIE_operationeel_2026/harmonie_operational_2026.csv
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:                     # only the download needs requests; the date and lead logic does not
    import requests
except ImportError:      # pragma: no cover
    requests = None

DATASET, VERSION = "harmonie_arome_cy43_p1", "1.0"
API = f"https://api.dataplatform.knmi.nl/open-data/v1/datasets/{DATASET}/versions/{VERSION}/files"
LAT, LON = 52.10, 5.18
FIELDS = {(11, 2): "temperature", (52, 2): "humidity", (117, 0): "radiation"}


def target_hours(day: str):
    start = pd.Timestamp(day, tz="Europe/Amsterdam")
    local = pd.date_range(start, start + pd.DateOffset(days=1), inclusive="left", freq="h")
    if len(local) != 24:
        return None
    origin = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1) + pd.Timedelta(hours=6)
    utc = local.tz_convert("UTC")
    leads = [int((t - origin) / pd.Timedelta(hours=1)) for t in utc]
    return origin, local, utc, leads


def api_url(session, filename, key, tries=20):
    for attempt in range(tries):
        r = session.get(f"{API}/{filename}/url", headers={"Authorization": key}, timeout=60)
        if r.status_code == 429:
            time.sleep(min(15 * (attempt + 1), 120)); continue
        r.raise_for_status()
        return r.json()["temporaryDownloadUrl"]
    raise RuntimeError("rate limit")


def get_range(session, url, start, length, tries=6):
    for attempt in range(tries):
        try:
            r = session.get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=180)
            if r.status_code in (200, 206) and len(r.content) == length:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"range {start}+{length} failed")


def tar_members(session, url):
    out, pos = {}, 0
    total = None
    while True:
        r = session.get(url, headers={"Range": f"bytes={pos}-{pos + 511}"}, timeout=120)
        if total is None:
            total = int(r.headers["Content-Range"].split("/")[-1])
        h = r.content
        name = h[:100].rstrip(b"\0").decode()
        if not name:
            break
        size = int(h[124:136].rstrip(b"\0 ").decode() or "0", 8)
        out[name] = (pos + 512, size)
        pos += 512 + ((size + 511) // 512) * 512
        if pos + 512 > total:
            break
    return out


def read_fields(grib_bytes: bytes) -> dict:
    from eccodes import codes_get, codes_grib_find_nearest, codes_grib_new_from_file, codes_release
    result = {}
    fd, path = tempfile.mkstemp(); os.write(fd, grib_bytes); os.close(fd)
    try:
        with open(path, "rb") as f:
            while True:
                gid = codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    key = (codes_get(gid, "indicatorOfParameter"), codes_get(gid, "level"))
                    if key in FIELDS:
                        near = codes_grib_find_nearest(gid, LAT, LON)[0]
                        result[FIELDS[key]] = {"value": near["value"], "lat": near["lat"], "lon": near["lon"], "data_date": codes_get(gid, "dataDate"),
                                               "data_time": codes_get(gid, "dataTime"), "step": str(codes_get(gid, "stepRange"))}
                finally:
                    codes_release(gid)
    finally:
        os.remove(path)
    return result


def extract_day(day: str, key: str) -> tuple[pd.DataFrame | None, dict]:
    hours = target_hours(day)
    if hours is None:
        return None, {"day": day, "status": "clock-change day"}
    origin, local, utc, leads = hours
    stamp = origin.strftime("%Y%m%d%H")
    filename = f"HARM43_V1_P1_{stamp}.tar"
    session = requests.Session()
    try:
        url = api_url(session, filename, key)
        members = tar_members(session, url)
        parsed = {}
        for lead in sorted(set(leads + [l + 1 for l in leads])):
            name = f"HA43_N20_{stamp}00_{lead:03d}00_GB"
            if name not in members:
                return None, {"day": day, "status": f"member missing: lead {lead}"}
            off, size = members[name]
            parsed[lead] = read_fields(get_range(session, url, off, size))
    except Exception as error:
        return None, {"day": day, "status": f"error {type(error).__name__}: {error}"[:200]}
    problems = []
    for lead, fields in parsed.items():
        for name in ("temperature", "humidity", "radiation"):
            item = fields.get(name)
            if item is None:
                problems.append(f"{name} missing at lead {lead}"); continue
            if int(item["data_date"]) != int(origin.strftime("%Y%m%d")) or int(item["data_time"]) != 600:
                problems.append(f"{name} lead {lead}: run {item['data_date']} {item['data_time']}")
            expected = f"0-{lead}" if name == "radiation" else str(lead)
            if item["step"] != expected:
                problems.append(f"{name} lead {lead}: step {item['step']}")
    if problems:
        return None, {"day": day, "status": "header problems: " + "; ".join(problems[:5])}
    rows = []
    for when_local, when, lead in zip(local, utc, leads):
        now, later = parsed[lead], parsed[lead + 1]
        raw_rad = later["radiation"]["value"] - now["radiation"]["value"]
        rows.append({"forecast_origin_utc": origin.isoformat(sep=" "), "target_time_utc": when.isoformat(sep=" "), "target_time_local": when_local.isoformat(sep=" "),
                     "local_date": day, "lead_hour": lead, "temperature_fcst_c": now["temperature"]["value"] - 273.15,
                     "relative_humidity_fcst_pct": now["humidity"]["value"] * 100, "solar_radiation_fcst_j_m2": max(raw_rad, 0.0),
                     "solar_radiation_fcst_j_m2_raw": raw_rad, "grid_lat": now["temperature"]["lat"], "grid_lon": now["temperature"]["lon"]})
    return pd.DataFrame(rows), {"day": day, "status": "ok", "file": filename}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    key = os.environ.get("KNMI_API_KEY")
    if not key:
        print("Set KNMI_API_KEY first."); return 2
    days = pd.date_range(args.start, args.end).strftime("%Y-%m-%d").tolist()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache = args.out.parent / "cache"          # one file per finished day, so an interrupted run can resume
    cache.mkdir(exist_ok=True)

    def run(day):
        done = cache / f"{day}.json"
        if done.exists():
            entry = json.loads(done.read_text())
            frame = pd.read_csv(cache / f"{day}.csv") if (cache / f"{day}.csv").exists() else None
            return frame, entry
        frame, entry = extract_day(day, key)
        if frame is not None:
            frame.to_csv(cache / f"{day}.csv", index=False, float_format="%.6f")
        if entry["status"] == "ok" or entry["status"] == "clock-change day" or entry["status"].startswith(("member missing", "header problems")):
            done.write_text(json.dumps(entry))
        return frame, entry

    frames, log = [], []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, d): d for d in days}
        for i, fut in enumerate(cf.as_completed(futures), start=1):
            frame, entry = fut.result()
            log.append(entry)
            if frame is not None:
                frames.append(frame)
            print(f"[{i}/{len(days)}] {entry['day']} {entry['status']}", flush=True)
    table = pd.concat(frames).sort_values("target_time_utc").reset_index(drop=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    pd.DataFrame(log).sort_values("day").to_csv(args.out.with_name("extraction_log.csv"), index=False)
    print(f"{table['local_date'].nunique()} days, {len(table)} hours written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
