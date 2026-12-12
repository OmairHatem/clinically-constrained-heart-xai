"""Automated checks for leakage and for the clinical constraints.

Run with:  python -m pytest -q
Owner: Mostafa Shady (leakage tests), Omair Hatem (constraint test)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heartcc.data import ClinicalCleaner, load_data          # noqa: E402
from heartcc.models import SPEC_BY_NAME, build_pipeline      # noqa: E402
from heartcc.rules import rule_violation_rates               # noqa: E402
from heartcc.split import split_data                         # noqa: E402


def test_split_has_no_shared_rows_and_keeps_class_ratio():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = split_data(X, y, seed=0)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert len(X_te) == round(0.2 * len(X))


def test_imputer_is_fitted_on_training_data_only():
    """The median used to fill missing cholesterol must come from the TRAINING set."""
    X, y = load_data()
    X_tr, X_te, y_tr, _ = split_data(X, y, seed=0)
    pipe = build_pipeline(SPEC_BY_NAME["lr_clinical"], seed=0).fit(X_tr, y_tr)
    imputer = pipe.named_steps["prep"].named_steps["encode"].named_transformers_["num"].named_steps["impute"]
    chol_idx = list(imputer.feature_names_in_).index("Cholesterol")
    train_median = X_tr.loc[X_tr.Cholesterol > 0, "Cholesterol"].median()
    assert imputer.statistics_[chol_idx] == train_median


def test_clinical_cleaner_is_stateless_and_correct():
    X, _ = load_data()
    out = ClinicalCleaner().fit(X.iloc[:10]).transform(X)
    assert out["Cholesterol"].isna().sum() == (X.Cholesterol == 0).sum() == 172
    assert out["Cholesterol_missing"].sum() == 172
    assert (out["Oldpeak"] >= 0).all()


def test_cc_xgb_never_violates_clinical_rules():
    X, y = load_data()
    X_tr, X_te, y_tr, _ = split_data(X, y, seed=1)
    pipe = build_pipeline(SPEC_BY_NAME["cc_xgb"], seed=1).fit(X_tr, y_tr)
    rvr = rule_violation_rates(pipe, X_te, X_tr)
    assert all((v == 0) or np.isnan(v) for v in rvr.values()), rvr
