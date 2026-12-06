"""Run the complete thesis pipeline, from the raw data to every table and figure, in one command.

    python run_pipeline.py                      # everything, written to ./reproduction (the frozen results stay untouched)
    python run_pipeline.py --list               # show the stages
    python run_pipeline.py --from heldout       # resume at a stage
    python run_pipeline.py --only sprint6       # run selected stages
    python run_pipeline.py --output /tmp/run    # write somewhere else
    python run_pipeline.py --compare            # afterwards, compare the new outputs with the frozen results

Each stage is one module of src/, started as a separate process with THESIS_OUTPUT pointing at the output folder and
THESIS_RAW at the raw data (default: the subsets shipped in data/raw). Logs go to <output>/logs/, together with
run_summary.json (software versions, git commit, duration and status of every stage).

The held-out year is scored once; src/run_test.py refuses to overwrite existing held-out scores. Writing into a fresh
output folder therefore reproduces the one-time scoring without touching the frozen results in results/.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "statsmodels", "matplotlib", "shap"]


@dataclass
class Stage:
    name: str
    sprint: str
    description: str
    command: list[str]
    note: str = ""
    args: list[str] = field(default_factory=list)


STAGES = [
    Stage("dataset", "1", "Build the modelling table from the raw data", ["src.build_dataset"]),
    Stage("audit-time", "1", "Time-base audit of the ENTSO-E hour labels", ["src.audit_alignment"]),
    Stage("audit-break", "1", "Audit of the change in the load series on 1 April 2023", ["src.audit_target_break"]),
    Stage("audit-harmonie", "1", "HARMONIE alignment and skill against KNMI observations", ["src.audit_harmonie"]),
    Stage("eda", "1", "Exploratory data analysis on the pre-test days", ["src.eda"]),
    Stage("tune", "3-4", "Hyperparameter search for XGBoost and Random Forest on the validation folds", ["src.run_validation", "--stage", "tune"]),
    Stage("sarima", "3-4", "SARIMA order selection and SARIMA/SARIMAX validation forecasts", ["src.run_validation", "--stage", "sarima"]),
    Stage("ml", "3-4", "Validation forecasts of all tabular models, five seeds for the stochastic ones", ["src.run_validation", "--stage", "ml"]),
    Stage("exploratory", "3", "Exploratory ablations (humidity, radiation, holiday indicator); never used for selection", ["src.run_validation", "--stage", "exploratory"]),
    Stage("diagnostics", "3", "Assumption checks of the validation models", ["src.diagnostics"]),
    Stage("selection", "4", "Validation tables, paired contrasts and the frozen selection", ["src.evaluate_tables"]),
    Stage("heldout", "4", "One-time scoring of the held-out year with the frozen choices", ["src.run_test"]),
    Stage("contrasts", "4", "Pairwise contrasts among the leading models", ["src.extra_contrasts"]),
    Stage("diagnostics-heldout", "4", "Descriptive diagnostics after the held-out scoring", ["src.sprint4_diagnostics"]),
    Stage("report-assets", "4", "Figures and tables of the Sprint 1-4 report", ["src.make_report_assets"]),
    Stage("break", "4", "Investigation of the 1 April 2023 change", ["src.break_investigation"], note="Reads the shipped Energy-Charts and CBS files in data/external; downloads them again only if they are absent."),
    Stage("post-break-refit", "4", "Refit on data after the change (sensitivity analysis)", ["src.post_break_refit"]),
    Stage("harmonised", "4", "Scores on a corrected post-change target (sensitivity analysis)", ["src.harmonised_sensitivity"]),
    Stage("harmonie-provenance", "5", "HARMONIE provenance and leakage audit", ["src.audit_harmonie_provenance"]),
    Stage("sprint5-errors", "5", "RQ4 error analysis by time, demand, weather and group", ["src.sprint5_errors"], note="The late-September data-version check reads the shipped Energy-Charts file in data/external."),
    Stage("sprint5-regional", "5", "Weather across ten KNMI stations against national errors", ["src.sprint5_regional"]),
    Stage("sprint5-mitigation", "5", "Holiday indicator and rolling bias correction", ["src.sprint5_mitigation"]),
    Stage("sprint5-figures", "5", "Figures of the Sprint 5 report", ["src.sprint5_figures"]),
    Stage("sprint5-tables", "5", "Tables of the Sprint 5 report", ["src.sprint5_tables"]),
    Stage("sprint6", "6", "RQ3 feature importance: permutation importance, SHAP, ALE and coefficients", ["src.sprint6_explain"], note="About 15 minutes on two cores; refits the explained models and checks them against the stored forecasts first."),
    Stage("sprint6-figures", "6", "Figures of the Sprint 6 report and the pipeline flowchart", ["src.sprint6_figures"]),
    Stage("robust-tune", "V2", "Post hoc P8/P9: tuning per information set, incl. recent-load sets A+ to D+ (validation folds only)", ["src.robustness", "--stage", "tune"]),
    Stage("robust-validate", "V2", "Post hoc P8/P9: five seeds on the validation folds and validation contrasts", ["src.robustness", "--stage", "validate"]),
    Stage("robust-heldout", "V2", "Post hoc P8/P9: held-out scores and contrasts (checks the plan hash first)", ["src.robustness", "--stage", "heldout"]),
    Stage("robust-monthly", "V2", "Post hoc P10: monthly refits over the held-out year", ["src.robustness", "--stage", "monthly"]),
    Stage("robust-anchor-tune", "V2", "Exploratory P11: anchored XGBoost tuned per set (validation folds only)", ["src.robustness_anchor", "--stage", "tune"]),
    Stage("robust-anchor-evaluate", "V2", "Exploratory P11: anchored models on the folds and the held-out year", ["src.robustness_anchor", "--stage", "evaluate"]),
    Stage("robust-report", "V2", "Tables and figure of the robustness analyses", ["src.robustness", "--stage", "report"]),
    Stage("availability", "V2.2", "Publication times of the operational 06:00 UTC HARMONIE runs (from the saved KNMI file list)", ["src.availability"]),
    Stage("newtest-build", "V2.2", "P12: modelling table for the unseen test period January to June 2026", ["src.new_test_2026", "--stage", "build"]),
    Stage("newtest-score", "V2.2", "P12: pre-registered models on 2026 (checks the plan hashes first)", ["src.new_test_2026", "--stage", "score"]),
    Stage("newtest-report", "V2.2", "P12: scores, hypotheses H1-H4, monthly MAE, tables and figure", ["src.new_test_2026", "--stage", "report"]),
    Stage("tests", "6", "Unit and integration tests against the new outputs", ["unittest", "discover", "-s", "tests"]),
]


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": run("rev-parse", "HEAD"), "describe": run("describe", "--tags", "--always", "--dirty"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def select(args) -> list[Stage]:
    names = [s.name for s in STAGES]
    for name in (args.only or []) + [n for n in (args.start, args.stop) if n]:
        if name not in names:
            raise SystemExit(f"Unknown stage '{name}'. Use --list to see the stages.")
    if args.only:
        return [s for s in STAGES if s.name in args.only]
    first = names.index(args.start) if args.start else 0
    last = names.index(args.stop) if args.stop else len(names) - 1
    return STAGES[first:last + 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(ROOT / "reproduction"), help="folder for all outputs (default: ./reproduction)")
    parser.add_argument("--raw", default=os.environ.get("THESIS_RAW", str(ROOT / "data" / "raw")), help="raw-data folder (default: the subsets in data/raw)")
    parser.add_argument("--from", dest="start", help="first stage to run")
    parser.add_argument("--to", dest="stop", help="last stage to run")
    parser.add_argument("--only", nargs="+", help="run only these stages")
    parser.add_argument("--list", action="store_true", help="list the stages and exit")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    parser.add_argument("--compare", action="store_true", help="compare the outputs with the frozen results afterwards")
    args = parser.parse_args()

    if args.list:
        for i, stage in enumerate(STAGES, start=1):
            print(f"{i:2d}. {stage.name:<20} Sprint {stage.sprint:<4} {stage.description}")
            if stage.note:
                print(f"    {'':<20} {'':<11} Note: {stage.note}")
        return 0

    output = Path(args.output).expanduser().resolve()
    if output == ROOT.resolve() and not args.only:
        raise SystemExit("Refusing a full run into the repository itself: the frozen results would be overwritten. Choose another --output.")
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, THESIS_OUTPUT=str(output), THESIS_RAW=str(Path(args.raw).expanduser().resolve()), PYTHONHASHSEED="0", MPLBACKEND="Agg")
    stages = select(args)
    summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "output": str(output), "raw": env["THESIS_RAW"], "versions": versions(), "git": git_state(), "stages": []}
    print(f"Output: {output}\nRaw data: {env['THESIS_RAW']}\n")
    status = 0
    for i, stage in enumerate(stages, start=1):
        log = logs / f"{STAGES.index(stage) + 1:02d}_{stage.name}.log"
        command = [sys.executable, "-m", *stage.command]
        t0 = time.time()
        print(f"[{i}/{len(stages)}] {stage.name:<20} {stage.description} ...", end=" ", flush=True)
        with open(log, "w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        seconds = time.time() - t0
        ok = result.returncode == 0
        print(f"{'done' if ok else 'FAILED'} in {seconds / 60:.1f} min")
        summary["stages"].append({"stage": stage.name, "command": " ".join(["python", "-m", *stage.command]), "returncode": result.returncode, "seconds": round(seconds, 1), "log": str(log.relative_to(output))})
        (logs / "run_summary.json").write_text(json.dumps(summary, indent=2))
        if not ok:
            status = 1
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            print("    Last lines of the log:\n    " + "\n    ".join(tail))
            if not args.keep_going:
                break
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["total_minutes"] = round(sum(s["seconds"] for s in summary["stages"]) / 60, 1)
    (logs / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nTotal: {summary['total_minutes']} min. Summary: {logs / 'run_summary.json'}")
    if args.compare and status == 0:
        status = subprocess.run([sys.executable, str(ROOT / "verification" / "compare_reproduction.py"), "--reproduced", str(output)], cwd=ROOT).returncode
    return status


if __name__ == "__main__":
    sys.exit(main())
