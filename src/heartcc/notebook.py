"""Notebook helpers: quiet setup, common imports and 'make sure results exist'.

Usage in every notebook (after the setup cell has put src/ on the path):
    from heartcc.notebook import *

Owner: shared
"""
from __future__ import annotations

import logging
import os
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
warnings.filterwarnings("ignore")
for _name in ("mlflow", "alembic", "urllib3"):
    logging.getLogger(_name).setLevel(logging.ERROR)   # keep notebook output readable

import matplotlib.pyplot as plt          # noqa: E402,F401
import numpy as np                       # noqa: E402,F401
import pandas as pd                      # noqa: E402
from IPython.display import Image, display  # noqa: E402,F401

from . import config as C                # noqa: E402,F401

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 3)

__all__ = ["plt", "np", "pd", "Image", "display", "C", "show", "ensure_results"]


def show(path) -> None:
    """Display a saved figure."""
    display(Image(str(path)))


def ensure_results() -> pd.DataFrame:
    """Return the per-seed results. If the MLflow store or results are missing
    (e.g. a fresh Google Colab session), run the full experiment first (~15-20 min)."""
    results_path = C.TABLES / "results_per_seed.csv"
    db_path = C.ROOT / "mlflow.db"
    if results_path.exists() and db_path.exists():
        return pd.read_csv(results_path)
    print("MLflow results not found -> running the full experiment now (about 15-20 minutes).")
    from .experiment import run_all
    from .models import POSTHOC_SPECS
    from .registry import register
    results = run_all(verbose=False)
    register(results)["table"].to_csv(C.TABLES / "model_selection.csv", index=False)
    follow = run_all(specs=POSTHOC_SPECS, verbose=False, out_name="results_followup.csv")
    results = pd.concat([results, follow], ignore_index=True)
    results.to_csv(results_path, index=False)
    from .tracking import export_runs
    export_runs()                                    # MLflow run table -> reports/mlflow/
    print("Done: experiment tracked in MLflow and champion/challenger registered.")
    return results
