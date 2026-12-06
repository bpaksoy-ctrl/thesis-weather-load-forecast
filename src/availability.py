"""Publication times of the operational 06:00 UTC HARMONIE runs, compared with the day-ahead gate closure (V2.2).

Reads the KNMI file list saved by scripts/harmonie_publication_times.py (data/raw/06_HARMONIE_operationeel_2026/operational_files.csv)
and writes results/availability/. Gate closure is noon local time (10:00 UTC in summer, 11:00 UTC in winter); a TSO's own load
forecast is due two hours earlier (Regulation 543/2013, Art. 6). The platform keeps about ten months of operational files, so the
check covers 2026 operations, not 2020-2023.

    python -m src.availability --files data/raw/06_HARMONIE_operationeel_2026/operational_files.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import config as C


def summarise(files: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    files = files.copy()
    files["run_utc"] = pd.to_datetime(files["run_utc"], utc=True)
    files["created_utc"] = pd.to_datetime(files["created_utc"], utc=True)
    r6 = files[files["run_hour"] == 6].copy()
    summer = r6["run_utc"].dt.tz_convert("Europe/Amsterdam").map(lambda x: x.utcoffset().total_seconds() == 7200)
    r6["season"] = summer.map({True: "summer time", False: "winter time"})
    gate = r6["run_utc"].dt.normalize() + pd.to_timedelta(summer.map({True: 10, False: 11}), unit="h")
    r6["before_gate_closure"] = r6["created_utc"] < gate
    r6["before_tso_deadline"] = r6["created_utc"] < gate - pd.Timedelta(hours=2)
    r6["margin_to_gate_closure_min"] = (gate - r6["created_utc"]).dt.total_seconds() / 60
    summary = {"dataset": "harmonie_arome_cy43_p1 1.0 (KNMI Data Platform)", "runs_06utc": int(len(r6)),
               "first_run": str(r6["run_utc"].min()), "last_run": str(r6["run_utc"].max()),
               "median_publication_utc": str((r6["created_utc"] - r6["run_utc"].dt.normalize()).median()),
               "delay_min_quantiles": r6["delay_min"].quantile([0.05, 0.5, 0.95, 0.99, 1.0]).round(1).to_dict(),
               "before_gate_closure": int(r6["before_gate_closure"].sum())}
    for season, g in r6.groupby("season"):
        summary[season] = {"runs": int(len(g)), "before_gate_closure": int(g["before_gate_closure"].sum()),
                           "before_tso_deadline": int(g["before_tso_deadline"].sum()),
                           "median_margin_to_gate_closure_min": round(float(g["margin_to_gate_closure_min"].median()), 1)}
    return r6, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=Path, default=C.ROOT / "data" / "raw" / "06_HARMONIE_operationeel_2026" / "operational_files.csv")
    ap.add_argument("--out", type=Path, default=C.RESULTS / "availability")
    args = ap.parse_args()
    files = pd.read_csv(args.files)
    args.out.mkdir(parents=True, exist_ok=True)
    r6, summary = summarise(files)
    r6.to_csv(args.out / "runs_06utc.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
