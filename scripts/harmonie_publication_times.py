"""When does the 06:00 UTC HARMONIE run become available? Publication times of the operational runs on the KNMI Data Platform.

The KNMI Open Data API lists every file of the operational HARMONIE-AROME Cy43 P1 dataset with the time it was created on the
platform. For the runs of 06:00 UTC this script compares that time with the day-ahead gate closure (noon local time, so 10:00 UTC
in summer and 11:00 UTC in winter) and with the deadline for a TSO's own load forecast, two hours before gate closure
(Regulation 543/2013, Art. 6). According to the dataset page, KNMI has retained the operational P1 files only since 8 January 2026,
so the check covers recent operations, not 2020-2023.

Needs an API key in the environment variable KNMI_API_KEY (KNMI's anonymous key from developer.dataplatform.knmi.nl is enough);
the key is never printed or written.

    python scripts/harmonie_publication_times.py --out results/availability
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

sys_path_root = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(sys_path_root))
from src.availability import summarise  # noqa: E402

API = "https://api.dataplatform.knmi.nl/open-data/v1/datasets/harmonie_arome_cy43_p1/versions/1.0/files"


def list_files(key: str) -> pd.DataFrame:
    rows, token, session = [], None, requests.Session()
    while True:
        params = {"maxKeys": 1000, **({"nextPageToken": token} if token else {})}
        for attempt in range(12):
            r = session.get(API, headers={"Authorization": key}, params=params, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(min(20 * (attempt + 1), 90))
        r.raise_for_status()
        page = r.json()
        for f in page["files"]:
            run = dt.datetime.strptime(f["filename"].split("_")[-1].split(".")[0], "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
            created = dt.datetime.fromisoformat(f["created"])
            rows.append(dict(filename=f["filename"], run_utc=run.isoformat(), run_hour=run.hour, created_utc=created.isoformat(),
                             delay_min=round((created - run).total_seconds() / 60, 1), size_mb=round(f["size"] / 1e6, 1)))
        token = page.get("nextPageToken")
        if not page.get("isTruncated") or not token:
            return pd.DataFrame(rows)
        time.sleep(1.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/availability"))
    ap.add_argument("--files", type=Path, help="use a saved file list instead of calling the API")
    args = ap.parse_args()
    if args.files:
        files = pd.read_csv(args.files)
    else:
        key = os.environ.get("KNMI_API_KEY")
        if not key:
            print("Set KNMI_API_KEY first."); return 2
        files = list_files(key)
    args.out.mkdir(parents=True, exist_ok=True)
    files.to_csv(args.out / "operational_files.csv", index=False)   # copy to data/raw/06_HARMONIE_operationeel_2026/ for the pipeline
    r6, summary = summarise(files)
    r6.to_csv(args.out / "runs_06utc.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
