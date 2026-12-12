"""Model definitions: baseline, main models and the proposed CC-XGB.

Owner: Omair Hatem
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config as C
from .preprocessing import build_preprocessor


@dataclass
class ModelSpec:
    name: str              # run name in MLflow
    label: str             # label used in tables / figures
    family: str            # linear | rf | xgb
    variant: str           # raw | clinical
    constrained: bool      # True only for CC-XGB
    role: str              # baseline | main | proposed
    grid: dict = field(default_factory=dict)


XGB_FIXED = dict(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                 tree_method="hist", eval_metric="logloss", n_jobs=2)
XGB_GRID = {"model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.03, 0.1],
            "model__min_child_weight": [1, 5]}
RF_GRID = {"model__max_depth": [None, 6],
           "model__min_samples_leaf": [1, 3, 5],
           "model__max_features": ["sqrt", 0.5]}
LR_GRID = {"model__C": [0.01, 0.1, 1.0, 10.0]}

SPECS = [
    ModelSpec("lr_raw",       "LR (raw)",         "linear", "raw",      False, "baseline", LR_GRID),
    ModelSpec("lr_clinical",  "LR (clinical)",    "linear", "clinical", False, "baseline", LR_GRID),
    ModelSpec("rf_raw",       "RF (raw)",         "rf",     "raw",      False, "main",     RF_GRID),
    ModelSpec("rf_clinical",  "RF (clinical)",    "rf",     "clinical", False, "main",     RF_GRID),
    ModelSpec("xgb_raw",      "XGB (raw)",        "xgb",    "raw",      False, "main",     XGB_GRID),
    ModelSpec("xgb_clinical", "XGB (clinical)",   "xgb",    "clinical", False, "main",     XGB_GRID),
    ModelSpec("cc_xgb",       "CC-XGB (proposed)", "xgb",   "clinical", True,  "proposed", XGB_GRID),
]
# Follow-up configuration motivated by the SHAP shortcut check (Notebook 05): XGBoost routes
# missing cholesterol through an unconstrained default branch, so here missing values are
# imputed (training median) and missingness can only enter through the explicit flag.
# It is NOT eligible for champion selection (the selection rule was fixed in advance).
POSTHOC_SPECS = [
    ModelSpec("cc_xgb_imputed", "CC-XGB + imputation (follow-up)", "xgb_imputed", "clinical", True, "follow-up", XGB_GRID),
]
SPEC_BY_NAME = {s.name: s for s in SPECS + POSTHOC_SPECS}


def _estimator(spec: ModelSpec, seed: int):
    if spec.family == "linear":
        return LogisticRegression(max_iter=5000, random_state=seed)
    if spec.family == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=2)
    params = dict(XGB_FIXED, random_state=seed)
    if spec.constrained:
        # dict keyed by encoded feature names; unlisted features stay unconstrained
        params["monotone_constraints"] = dict(C.MONOTONE_CONSTRAINTS)
    return XGBClassifier(**params)


def build_pipeline(spec: ModelSpec, seed: int) -> Pipeline:
    """Full pipeline = preprocessing (fitted on train only) + model."""
    return Pipeline([("prep", build_preprocessor(spec.variant, spec.family)),
                     ("model", _estimator(spec, seed))])
