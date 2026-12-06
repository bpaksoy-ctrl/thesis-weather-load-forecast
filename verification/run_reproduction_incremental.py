"""Run verification/reproduce_harmonie_sample.py day by day and keep every finished day, so an interrupted run can resume.

Same sample (20 days, seed 2026), same checks and tolerances as the original script; results in
results/verification/harmonie_reproduction_check.csv and a summary in results/verification/harmonie_reproduction_summary.json.
Needs KNMI_API_KEY in the environment (KNMI's anonymous key is enough); the key is never printed or written.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
import reproduce_harmonie_sample as R  # noqa: E402

OUT = ROOT / "results" / "verification"
CSV = ROOT / "data" / "raw" / "04_HARMONIE_Uit_GRIB_Geextraheerd" / "harmonie_day_ahead_weather.csv"


def main() -> int:
    key = os.environ.get("KNMI_API_KEY")
    if not key:
        print("Set KNMI_API_KEY first."); return 2
    OUT.mkdir(parents=True, exist_ok=True)
    parts = OUT / "reproduction_days"
    parts.mkdir(exist_ok=True)
    frame = R.read_csv(CSV)
    days = R.sample_days(frame, 20, 2026)
    for i, day in enumerate(days, start=1):
        done = parts / f"{day}.json"
        if done.exists():
            continue
        print(f"[{i}/{len(days)}] {day}", flush=True)
        for attempt in range(30):
            try:
                parsed = R.fetch_day(day, key, retries=1)
                break
            except Exception as error:  # rate limit or network: wait and try again, never give up silently
                wait = min(60 * (attempt + 1), 300)
                print(f"   {type(error).__name__}; waiting {wait} s", flush=True)
                time.sleep(wait)
        else:
            print(f"   {day} failed"); continue
        problems = R.check_headers(day, parsed)
        part = R.compare_day(frame[frame["local_date"] == day], R.rebuild_day(day, parsed))
        part.insert(0, "local_date", day)
        part.to_csv(parts / f"{day}.csv", index=False)
        done.write_text(json.dumps({"day": day, "header_problems": problems}))
    files = sorted(parts.glob("*.csv"))
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    table.to_csv(OUT / "harmonie_reproduction_check.csv", index=False)
    problems = sum((json.loads(f.read_text())["header_problems"] for f in sorted(parts.glob("*.json"))), [])
    summary = {"days_sampled": len(days), "days_compared": int(table["local_date"].nunique()), "hours": int(len(table)),
               "hours_outside_tolerance": int((~table["pass"]).sum()), "grib_header_problems": len(problems),
               "max_abs_diff": {c: float(table[f"abs_diff_{c}"].max()) for c in R.TOLERANCE}, "tolerance": R.TOLERANCE}
    (OUT / "harmonie_reproduction_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if summary["days_compared"] == len(days) and summary["hours_outside_tolerance"] == 0 and not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
