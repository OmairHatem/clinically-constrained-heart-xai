"""Data loading, auditing and the stateless clinical-cleaning transformer.

Owner: Mostafa Shady
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C


def load_data(path=C.DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load heart.csv and return (X, y). Text columns are plain ``object`` dtype."""
    df = pd.read_csv(path)
    for col in C.CATEGORICAL:
        df[col] = df[col].astype(object)
    y = df.pop(C.TARGET).astype(int)
    return df[C.ALL_FEATURES], y


def audit(X: pd.DataFrame, y: pd.Series) -> dict[str, pd.DataFrame]:
    """Return the tables used in the data-audit notebook and the paper."""
    df = X.assign(**{C.TARGET: y})
    out: dict[str, pd.DataFrame] = {}

    out["class_balance"] = (
        y.value_counts().sort_index().rename("n").to_frame()
        .assign(percent=lambda t: (100 * t["n"] / t["n"].sum()).round(1))
    )

    checks = {
        "empty cells": int(df.isna().sum().sum()),
        "duplicate rows (all columns)": int(df.duplicated().sum()),
        "duplicate rows (features only)": int(X.duplicated().sum()),
        "Cholesterol == 0": int((X["Cholesterol"] == 0).sum()),
        "RestingBP == 0": int((X["RestingBP"] == 0).sum()),
        "Oldpeak < 0 (ST elevation)": int((X["Oldpeak"] < 0).sum()),
    }
    out["checks"] = pd.Series(checks, name="count").to_frame()

    rows = []
    for col in C.NUMERIC:
        v = X[col]
        rows.append({
            "feature": col, "mean": v.mean(), "sd": v.std(), "min": v.min(),
            "median": v.median(), "max": v.max(),
            "mean_no_HD": v[y == 0].mean(), "mean_HD": v[y == 1].mean(),
        })
    out["numeric"] = pd.DataFrame(rows).set_index("feature").round(2)

    cat_rows = []
    for col in C.CATEGORICAL + C.BINARY_NUMERIC:
        g = df.groupby(col)[C.TARGET].agg(["count", "mean"])
        for level, r in g.iterrows():
            cat_rows.append({"feature": col, "category": level, "n": int(r["count"]),
                             "HD_rate_%": round(100 * r["mean"], 1)})
    out["categorical"] = pd.DataFrame(cat_rows)

    z = X["Cholesterol"] == 0
    out["cholesterol_zero"] = pd.DataFrame({
        "group": ["Cholesterol = 0", "Cholesterol > 0"],
        "n": [int(z.sum()), int((~z).sum())],
        "HD_rate_%": [round(100 * y[z].mean(), 1), round(100 * y[~z].mean(), 1)],
        "mean_chol_no_HD": [np.nan, round(X.loc[~z & (y == 0), "Cholesterol"].mean(), 1)],
        "mean_chol_HD": [np.nan, round(X.loc[~z & (y == 1), "Cholesterol"].mean(), 1)],
    }).set_index("group")

    iqr_rows = []
    for col in C.NUMERIC:
        v = X.loc[X[col] != 0, col] if col in C.IMPOSSIBLE_ZERO else X[col]
        q1, q3 = v.quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        iqr_rows.append({"feature": col, "IQR outliers": int(((v < lo) | (v > hi)).sum())})
    out["iqr_outliers"] = pd.DataFrame(iqr_rows).set_index("feature")
    return out


class ClinicalCleaner(BaseEstimator, TransformerMixin):
    """Stateless clinical cleaning (learns nothing from the data, so it cannot leak).

    * physiologically impossible zeros in Cholesterol / RestingBP -> NaN
    * adds ``Cholesterol_missing`` so missingness stays visible (not hidden in the value)
    * replaces Oldpeak by its magnitude |Oldpeak| (size of the ST deviation),
      because both ST depression and ST elevation are clinically abnormal.
    """

    def __init__(self, add_missing_flag: bool = True, abs_oldpeak: bool = True):
        self.add_missing_flag = add_missing_flag
        self.abs_oldpeak = abs_oldpeak

    def fit(self, X, y=None):  # noqa: D401 - nothing to learn
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        if self.add_missing_flag:
            X["Cholesterol_missing"] = (X["Cholesterol"] == 0).astype(int)
        for col in C.IMPOSSIBLE_ZERO:
            X[col] = X[col].astype(float).where(X[col] != 0, np.nan)
        if self.abs_oldpeak:
            X["Oldpeak"] = X["Oldpeak"].abs()
        return X

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_)
        if self.add_missing_flag:
            names.append("Cholesterol_missing")
        return np.asarray(names, dtype=object)
