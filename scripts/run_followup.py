"""Follow-up experiment motivated by the SHAP shortcut check (Notebook 05).

SHAP showed that XGBoost (also CC-XGB) sends *missing* cholesterol down an unconstrained
default branch, so the zero-cholesterol shortcut survives inside the 'Cholesterol' feature.
This run tests CC-XGB with median imputation + the explicit Cholesterol_missing flag under
the identical protocol (10 seeds, CV tuning on train, test once). It is reported separately
and is not eligible for champion selection, because that rule was fixed in advance.

Usage:  python scripts/run_followup.py          (run AFTER scripts/run_experiments.py)
Owner: Omair Hatem
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import pandas as pd                                       # noqa: E402

from heartcc import config as C                           # noqa: E402
from heartcc.experiment import run_all                    # noqa: E402
from heartcc.models import POSTHOC_SPECS                  # noqa: E402
from export_mlflow_runs import export_runs                # noqa: E402

if __name__ == "__main__":
    main_path = C.TABLES / "results_per_seed.csv"
    main = pd.read_csv(main_path)
    new = run_all(specs=POSTHOC_SPECS, out_name="results_followup.csv")
    main = pd.concat([main[main["role"] != "follow-up"], new], ignore_index=True)
    main.to_csv(main_path, index=False)
    export_runs()
    print(new[["label", "seed", "roc_auc", "accuracy", "rvr_test_any_rule_pct"]].round(3).to_string(index=False))
