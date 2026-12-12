"""Export the MLflow run table (all runs, params and metrics) to CSV for submission.

Owner: Omair Hatem
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow                                           # noqa: E402

from heartcc import config as C                         # noqa: E402
from heartcc.tracking import setup_mlflow               # noqa: E402


def export_runs() -> Path:
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[C.EXPERIMENT_NAME], max_results=5000)
    keep = [c for c in runs.columns if c.startswith(("run_id", "tags.mlflow.runName", "tags.level",
                                                     "tags.model", "tags.seed", "params.", "metrics.",
                                                     "start_time", "status"))]
    out = C.MLFLOW_DIR / "mlflow_runs_export.csv"
    runs[keep].sort_values("tags.mlflow.runName").to_csv(out, index=False)
    print(f"Exported {len(runs)} runs -> {out}")
    return out


if __name__ == "__main__":
    export_runs()
