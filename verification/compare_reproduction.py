"""Compare a full rerun of the pipeline with the frozen results in the repository.

Usage:
    python verification/compare_reproduction.py --reproduced <output folder of run_pipeline.py> [--frozen <repository root>]

Every file under results/ and figures/, plus the derived table in data/, is compared with its frozen copy:
  * CSV: same columns and the same number of rows; text columns must match exactly; numeric columns may differ by at most
    ATOL + RTOL * |frozen value|. ATOL covers a flipped last printed digit (most tables are written with 3 or 4 decimals).
  * JSON: the same keys; numbers compared with the same tolerance; text must match.
  * PNG: decoded and compared pixel by pixel; reported as the share of differing pixels (figures are not part of the verdict,
    because text rendering can depend on the fonts installed).
  * Other text files (Markdown): exact match.
The verdict counts files that are byte-identical, equal within tolerance, different, or missing on either side.
Writes <reproduced>/logs/reproduction_report.json and reproduction_report.md. Exit code 0 when no data file differs or is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ATOL = 0.0011
RTOL = 1e-7
SCOPES = ("results", "figures", "data/model_ready_v2.csv", "data/model_ready_v2_audit.json")
# Files in the repository that run_pipeline.py does not write; they are reported but do not count against the verdict.
NOT_PIPELINE = {
    "results/sprint3/xgb_replica_validation.csv": "written by legacy/validate_replica.py (NumPy replica check of Sprint 3)",
    "results/sprint6_quick": "smoke-test output of src.sprint6_explain --quick",
}


def files_under(root: Path) -> dict[str, Path]:
    out = {}
    for scope in SCOPES:
        path = root / scope
        if path.is_file():
            out[scope] = path
        elif path.is_dir():
            for f in sorted(path.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("."):
                    out[str(f.relative_to(root))] = f
    return out


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _integer_like(column: pd.Series) -> bool:
    values = column.dropna().to_numpy(dtype=float)
    return len(values) > 0 and bool(np.all(values == np.round(values))) and column.nunique() <= 50


def align(fa: pd.DataFrame, fb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Put the columns of fb in the order of fa and sort both on their key (non-float) columns when these identify the rows.

    Row and column order carry no information in these tables. The frozen XGBoost files come from the P1 replay, which appended
    the refitted XGBoost rows and columns after the stored ones, so a full rerun lists the same rows in another order.
    """
    reordered = list(fb.columns) != list(fa.columns)
    fb = fb[list(fa.columns)]
    keys = [c for c in fa.columns if not pd.api.types.is_float_dtype(fa[c])]
    keys += [c for c in fa.columns if c not in keys and _integer_like(fa[c]) and _integer_like(fb[c])]   # e.g. a seed column with gaps
    if keys and not fa.duplicated(keys).any() and not fb.duplicated(keys).any():
        reordered = reordered or not fa[keys].reset_index(drop=True).equals(fb[keys].reset_index(drop=True))
        fa, fb = fa.sort_values(keys, kind="stable").reset_index(drop=True), fb.sort_values(keys, kind="stable").reset_index(drop=True)
    return fa, fb, reordered


def compare_csv(a: Path, b: Path) -> tuple[bool, str]:
    fa, fb = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
    if set(fa.columns) != set(fb.columns):
        return False, f"columns differ: {sorted(set(fa.columns) ^ set(fb.columns))[:5]}"
    if len(fa) != len(fb):
        return False, f"rows differ: {len(fa)} vs {len(fb)}"
    fa, fb, reordered = align(fa, fb)
    note = "; row or column order differs" if reordered else ""
    worst, worst_col = 0.0, ""
    for col in fa.columns:
        x, y = fa[col], fb[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            nan_x, nan_y = np.isnan(xv), np.isnan(yv)
            if not np.array_equal(nan_x, nan_y):
                return False, f"missing values differ in {col}"
            diff = np.abs(xv - yv)[~nan_x]
            limit = ATOL + RTOL * np.abs(xv)[~nan_x]
            if len(diff) and np.any(diff > limit):
                i = int(np.argmax(diff - limit))
                return False, f"{col}: largest difference {diff[i]:.6g}"
            if len(diff) and diff.max() > worst:
                worst, worst_col = float(diff.max()), col
        else:
            if not x.astype(str).equals(y.astype(str)):
                bad = int((x.astype(str) != y.astype(str)).sum())
                return False, f"{col}: {bad} text values differ{note}"
    if worst:
        return True, f"largest numeric difference {worst:.3g} ({worst_col})" + note
    return True, "values equal" + (note or "; only the text differs (for example -0.0000 against 0.0000)")


def _walk(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y):
            return [f"{path}: keys differ {sorted(set(x) ^ set(y))[:5]}"]
        return [d for k in x for d in _walk(x[k], y[k], f"{path}.{k}")]
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return [f"{path}: length {len(x)} vs {len(y)}"]
        return [d for i, (u, v) in enumerate(zip(x, y)) for d in _walk(u, v, f"{path}[{i}]")]
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        if math.isnan(x) and math.isnan(y):
            return []
        return [] if abs(x - y) <= ATOL + RTOL * abs(x) else [f"{path}: {x} vs {y}"]
    return [] if x == y else [f"{path}: {str(x)[:60]} vs {str(y)[:60]}"]


def compare_json(a: Path, b: Path) -> tuple[bool, str]:
    diffs = _walk(json.loads(a.read_text()), json.loads(b.read_text()))
    return (not diffs), ("values equal" if not diffs else "; ".join(diffs[:3]))


def compare_png(a: Path, b: Path) -> tuple[bool, str]:
    from PIL import Image

    x, y = np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB"))
    if x.shape != y.shape:
        return False, f"size {x.shape[1]}x{x.shape[0]} vs {y.shape[1]}x{y.shape[0]}"
    share = float(np.mean(np.any(x != y, axis=2)))
    return share == 0.0, f"{100 * share:.3f}% of pixels differ"


def compare(frozen: Path, reproduced: Path) -> tuple[dict, pd.DataFrame]:
    ref, new = files_under(frozen), files_under(reproduced)
    rows = []
    for rel in sorted(set(ref) | set(new)):
        entry = {"file": rel}
        if rel not in new:
            reason = next((why for prefix, why in NOT_PIPELINE.items() if rel == prefix or rel.startswith(prefix + "/")), "")
            entry.update(status="missing in reproduction", detail=reason, counts=not reason)
        elif rel not in ref:
            entry.update(status="new in reproduction", detail="", counts=False)
        elif sha(ref[rel]) == sha(new[rel]):
            entry.update(status="identical", detail="", counts=False)
        else:
            suffix = Path(rel).suffix.lower()
            if suffix == ".csv":
                ok, detail = compare_csv(ref[rel], new[rel])
            elif suffix == ".json":
                ok, detail = compare_json(ref[rel], new[rel])
            elif suffix == ".png":
                ok, detail = compare_png(ref[rel], new[rel])
                entry.update(status="equal pixels" if ok else "figure differs", detail=detail, counts=False)
                rows.append(entry)
                continue
            else:
                ok, detail = False, "text differs"
            entry.update(status="equal within tolerance" if ok else "different", detail=detail, counts=not ok)
        rows.append(entry)
    table = pd.DataFrame(rows)
    verdict = {
        "frozen_folder": str(frozen), "reproduction_folder": str(reproduced), "tolerance": {"absolute": ATOL, "relative": RTOL},
        "counts": table["status"].value_counts().to_dict(),
        "data_files_compared": int((~table["file"].str.endswith(".png") & table["status"].isin(["identical", "equal within tolerance", "different"])).sum()),
        "figures_compared": int((table["file"].str.endswith(".png") & table["status"].isin(["identical", "equal pixels", "figure differs"])).sum()),
        "failures": table[table["counts"]].drop(columns="counts").to_dict("records"),
        "reproduced": bool(not table["counts"].any()),
    }
    return verdict, table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reproduced", required=True, type=Path, help="output folder of run_pipeline.py")
    parser.add_argument("--frozen", default=ROOT, type=Path, help="folder with the frozen results (default: this repository)")
    args = parser.parse_args()
    verdict, table = compare(args.frozen.resolve(), args.reproduced.resolve())
    logs = args.reproduced / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "reproduction_report.json").write_text(json.dumps({**verdict, "files": table.drop(columns="counts").to_dict("records")}, indent=2))
    lines = ["# Reproduction report", "", f"Frozen results: `{args.frozen}`  ", f"Reproduction: `{args.reproduced}`  ",
             f"Tolerance for numbers: {ATOL} absolute plus {RTOL} relative.", "", "| Status | Files |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in verdict["counts"].items()]
    lines += ["", f"**Verdict: {'reproduced' if verdict['reproduced'] else 'NOT reproduced'}** "
              f"({verdict['data_files_compared']} data files and {verdict['figures_compared']} figures compared).", ""]
    notable = table[~table["status"].isin(["identical"])]
    if len(notable):
        lines += ["| File | Status | Detail |", "|---|---|---|"] + [f"| {r.file} | {r.status} | {r.detail} |" for r in notable.itertuples()]
    (logs / "reproduction_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12 + len(verdict["counts"])]))
    if len(notable):
        print(notable.drop(columns="counts").to_string(index=False, max_colwidth=90))
    return 0 if verdict["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
