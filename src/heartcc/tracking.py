"""MLflow helpers: experiment setup, safe metric names, figure logging.

Owner: Omair Hatem
"""
from __future__ import annotations

import os
import re

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # no usage statistics sent
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow  # noqa: E402

from . import config as C  # noqa: E402


def setup_mlflow() -> str:
    """Point MLflow at the local SQLite store and return the experiment id."""
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(C.EXPERIMENT_NAME)
    if exp is None:
        exp_id = mlflow.create_experiment(C.EXPERIMENT_NAME, artifact_location=C.MLFLOW_ARTIFACT_ROOT)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(C.EXPERIMENT_NAME)
    return exp_id


def metric_key(prefix: str, name: str) -> str:
    """MLflow-safe metric name, e.g. ('rvr_test', 'ST slope Up->Flat') -> rvr_test_ST_slope_Up_to_Flat."""
    name = name.replace("->", "_to_").replace("%", "pct")
    return f"{prefix}_" + re.sub(r"[^0-9A-Za-z_]+", "_", name).strip("_")


def export_runs():
    """Export the MLflow run table (all runs, params, metrics) to reports/mlflow/ for submission."""
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[C.EXPERIMENT_NAME], max_results=5000)
    keep = [c for c in runs.columns if c.startswith(("run_id", "tags.mlflow.runName", "tags.level",
                                                     "tags.model", "tags.seed", "params.", "metrics.",
                                                     "start_time", "status"))]
    out = C.MLFLOW_DIR / "mlflow_runs_export.csv"
    runs[keep].sort_values("tags.mlflow.runName").to_csv(out, index=False)
    return out
