"""Replace the NumPy replica with the real xgboost library.

Run on any machine where `pip install xgboost` works, from the project root:
    python -m src.run_validation --stage tune --engine real
    python -m src.run_validation --stage ml --engine real
    python -m src.run_validation --stage exploratory --engine real
    python -m src.evaluate_tables
    python -m src.run_test --engine real --force
    python -m src.extra_contrasts
    python -m src.sprint4_diagnostics
    python -m src.make_report_assets
This script runs those commands in order and reproduces every XGBoost number with the actual library, using the same frozen selection logic.
"""
from __future__ import annotations

import subprocess
import sys


def main():
    only = ["--only-xgboost"] if "--only-xgboost" in sys.argv else []
    try:
        import xgboost  # noqa: F401
    except Exception as exc:
        sys.exit(f"xgboost is not importable: {exc}. Install it first: python -m pip install xgboost")
    for cmd in ([sys.executable, "-m", "src.run_validation", "--stage", "tune", "--engine", "real"] + only,
                [sys.executable, "-m", "src.run_validation", "--stage", "ml", "--engine", "real"] + only,
                [sys.executable, "-m", "src.run_validation", "--stage", "exploratory", "--engine", "real"],
                [sys.executable, "-m", "src.evaluate_tables"],
                [sys.executable, "-m", "src.run_test", "--engine", "real", "--force"] + only,
                [sys.executable, "-m", "src.extra_contrasts"],
                [sys.executable, "-m", "src.sprint4_diagnostics"],
                [sys.executable, "-m", "src.make_report_assets"]):
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print("Done. All XGBoost tables and figures now come from the real library.")


if __name__ == "__main__":
    main()
