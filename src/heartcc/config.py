"""Project-wide configuration: paths, seeds, feature lists and clinical rules.

Owner: shared (Omair Hatem & Mostafa Shady)
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "heart.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
MLFLOW_DIR = REPORTS / "mlflow"

# MLflow: a local SQLite backend is needed for the Model Registry.
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACT_ROOT = (ROOT / "mlartifacts").as_uri()
EXPERIMENT_NAME = "heart-disease-cc-xgb"
REGISTERED_MODEL_NAME = "heart-disease-classifier"

# --------------------------------------------------------------- protocol
SEEDS = list(range(10))          # 10 repeated stratified splits
MAIN_SEED = 0                    # seed used for figures, registry and XAI
TEST_SIZE = 0.20                 # 80 / 20 stratified split
CV_FOLDS = 5                     # validation folds inside the training set

# --------------------------------------------------------------- features
TARGET = "HeartDisease"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY_NUMERIC = ["FastingBS"]                       # already 0/1
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
ALL_FEATURES = NUMERIC + BINARY_NUMERIC + CATEGORICAL

# Values that are physiologically impossible and really mean "not measured".
IMPOSSIBLE_ZERO = ["Cholesterol", "RestingBP"]

# --------------------------------------------------------- clinical rules
# Monotonic constraints for CC-XGB, keyed by the *encoded* feature name
# produced by the preprocessing pipeline (see preprocessing.py).
#   +1 : predicted risk may only increase when the feature increases
#   -1 : predicted risk may only decrease when the feature increases
# Features not listed are unconstrained (0).
MONOTONE_CONSTRAINTS = {
    "Age": +1,
    "RestingBP": +1,
    "Cholesterol": +1,
    "FastingBS": +1,
    "MaxHR": -1,
    "Oldpeak": +1,            # in the clinical variant this is |Oldpeak| (ST deviation size)
    "ExerciseAngina_Y": +1,
    "ST_Slope_Up": -1,
    "ST_Slope_Flat": +1,
    "ST_Slope_Down": +1,
}

# Rules used to audit *any* model (rule-violation rate, RVR).
# Each rule says how to move a patient "towards higher risk" in the RAW
# input space and which patients the rule applies to.
RULES = [
    {"name": "Age",            "kind": "numeric", "feature": "Age"},
    {"name": "RestingBP",      "kind": "numeric", "feature": "RestingBP"},
    {"name": "Cholesterol",    "kind": "numeric", "feature": "Cholesterol"},
    {"name": "MaxHR",          "kind": "numeric", "feature": "MaxHR", "direction": -1},
    {"name": "ST deviation",   "kind": "st_deviation", "feature": "Oldpeak"},
    {"name": "FastingBS",      "kind": "switch", "feature": "FastingBS", "from": 0, "to": 1},
    {"name": "ExerciseAngina", "kind": "switch", "feature": "ExerciseAngina", "from": "N", "to": "Y"},
    {"name": "ST slope Up->Flat", "kind": "switch", "feature": "ST_Slope", "from": "Up", "to": "Flat"},
    {"name": "ST slope Up->Down", "kind": "switch", "feature": "ST_Slope", "from": "Up", "to": "Down"},
]
RVR_STEP_SD = 0.25        # numeric step = 0.25 x training-set SD
RVR_EPSILON = 0.001       # tolerance on predicted probability (0.1 pp)

for d in (FIGURES, TABLES, MLFLOW_DIR):
    d.mkdir(parents=True, exist_ok=True)
