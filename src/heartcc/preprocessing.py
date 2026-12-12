"""Preprocessing pipelines. Everything that learns (medians, scaling, categories)
is fitted on the training data only because it lives inside a sklearn Pipeline.

Owner: Mostafa Shady
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .data import ClinicalCleaner


def _encoder() -> OneHotEncoder:
    # drop='if_binary' gives Sex_M and ExerciseAngina_Y; ST_Slope keeps all 3 levels
    return OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)


def build_preprocessor(variant: str, model_family: str) -> Pipeline:
    """Return the preprocessing pipeline.

    variant      : "raw"      -> zeros kept as real values (common practice)
                   "clinical" -> zeros = missing, missing flag, |Oldpeak|
    model_family : "linear" (needs imputation + scaling) | "rf" (needs imputation)
                   | "xgb" (handles NaN natively)
                   | "xgb_imputed" (XGBoost after median imputation)
    """
    steps = []
    numeric = list(C.NUMERIC)
    passthrough = list(C.BINARY_NUMERIC)
    if variant == "clinical":
        steps.append(("clinical_clean", ClinicalCleaner()))
        passthrough = passthrough + ["Cholesterol_missing"]
    elif variant != "raw":
        raise ValueError(f"unknown variant {variant!r}")

    num_steps = []
    if variant == "clinical" and model_family in ("linear", "rf", "xgb_imputed"):
        num_steps.append(("impute", SimpleImputer(strategy="median")))
    if model_family == "linear":
        num_steps.append(("scale", StandardScaler()))
    num_pipe = Pipeline(num_steps) if num_steps else "passthrough"

    ct = ColumnTransformer(
        [("num", num_pipe, numeric),
         ("bin", "passthrough", passthrough),
         ("cat", _encoder(), C.CATEGORICAL)],
        verbose_feature_names_out=False,
    )
    steps.append(("encode", ct))
    pipe = Pipeline(steps)
    pipe.set_output(transform="pandas")
    return pipe
