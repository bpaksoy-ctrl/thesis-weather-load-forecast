"""Post hoc check, part of P2: does the CBS revision of 13 November 2026 change the comparison with CBS?

On 13 November 2026 CBS revised table 84575NED for 2021-2025 (distribution losses and net production from wind, solar, biomass and
natural gas). The audit in src/break_investigation.py used the earlier version, which contains data up to August 2026 (added by CBS on
30 October 2026) and was stored as data/external/cbs_84575NED_monthly.json on 9 November 2026. The revised table was downloaded on
14 November 2026 with the same OData query as src/break_investigation.cbs_monthly() and stored as
data/external/cbs_84575NED_monthly_rev20261113.json.

This script repeats reconcile_with_cbs() with both versions and writes results/break_investigation/cbs_revision_check.json.
It changes no other output and is not one of the pipeline stages. Run from the repository root: python scripts/cbs_revision_check.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import break_investigation as B  # noqa: E402
from src import config as C  # noqa: E402

VERSIONS = {
    "version_2026-10-30": C.EXTERNAL / "cbs_84575NED_monthly.json",
    "revision_2026-11-13": C.EXTERNAL / "cbs_84575NED_monthly_rev20261113.json",
}
KEYS = ["coverage_ratio_mar_2023", "coverage_ratio_apr_2023", "mean_coverage_pre", "mean_coverage_post", "min_coverage_pre",
        "max_coverage_pre", "min_coverage_post", "max_coverage_post", "b_pre", "b_pre_se", "b_post", "b_shift", "b_shift_se",
        "c_shift_mw", "c_shift_se", "r2", "n_months"]
COLUMNS = ["NettoProductieTotaal_3", "Zonnestroom_15", "InvoerTotaal_17", "UitvoerTotaal_23", "Distributieverliezen_29",
           "NettoVerbruikBerekend_30"]


def read_cbs(path: Path) -> pd.DataFrame:
    """Same parsing as src/break_investigation.cbs_monthly(), for a given file."""
    frame = pd.DataFrame(json.loads(path.read_text())["value"])
    frame = frame[frame["Perioden"].str.contains("MM")].copy()
    frame["month"] = pd.PeriodIndex(frame["Perioden"].str[:4] + "-" + frame["Perioden"].str[-2:], freq="M")
    return frame.set_index("month").sort_index()


def main():
    load = B.read_entsoe_nl()
    frames, versions = {}, {}
    original = B.cbs_monthly
    try:
        for label, path in VERSIONS.items():
            frames[label] = read_cbs(path)
            B.cbs_monthly = lambda frame=frames[label]: frame
            _, model = B.reconcile_with_cbs(load)
            versions[label] = {"file": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "last_month": str(frames[label].dropna(subset=["NettoProductieTotaal_3"]).index.max()),
                               **{k: model[k] for k in KEYS}}
    finally:
        B.cbs_monthly = original
    old, new = (frames[k].loc["2021-01":"2024-12", COLUMNS] for k in VERSIONS)
    change = {c: float(((new[c] - old[c]) / old[c]).abs().max() * 100) for c in COLUMNS}
    out = {"description": "reconcile_with_cbs() repeated with the CBS version used in the thesis and with the CBS revision of "
                          "13 November 2026; 'revision_max_abs_change_pct' is the largest monthly relative change, January 2021 to "
                          "December 2024, per CBS column.",
           "versions": versions, "revision_max_abs_change_pct": change}
    B.OUT.mkdir(parents=True, exist_ok=True)
    (B.OUT / "cbs_revision_check.json").write_text(json.dumps(out, indent=2))
    for label, v in versions.items():
        print(f"{label}: coverage Mar 2023 {v['coverage_ratio_mar_2023']:.3f}, Apr 2023 {v['coverage_ratio_apr_2023']:.3f}, "
              f"mean before {v['mean_coverage_pre']:.3f}, after {v['mean_coverage_post']:.3f}; solar slope before {v['b_pre']:.2f}, "
              f"after {v['b_post']:.2f}")


if __name__ == "__main__":
    main()
