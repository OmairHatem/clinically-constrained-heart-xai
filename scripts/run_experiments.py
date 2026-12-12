"""Run the full experiment, register champion/challenger and export the MLflow run table.

Usage (from the repository root):
    python scripts/run_experiments.py            # all 7 configurations x 10 seeds
    python scripts/run_experiments.py --quick    # 2 seeds, for a fast check

Owner: Omair Hatem
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from heartcc import config as C                       # noqa: E402
from heartcc.experiment import run_all                 # noqa: E402
from heartcc.registry import register                  # noqa: E402
from export_mlflow_runs import export_runs             # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds only")
    args = ap.parse_args()
    seeds = C.SEEDS[:2] if args.quick else C.SEEDS
    results = run_all(seeds=seeds)
    reg = register(results)
    reg["table"].to_csv(C.TABLES / "model_selection.csv", index=False)
    print("\nModel selection (validation only):\n", reg["table"].to_string(index=False))
    print(json.dumps({k: v for k, v in reg.items() if k != "table"}, indent=2))
    export_runs()


if __name__ == "__main__":
    main()
