"""Leakage-safe splitting: the split happens FIRST, before anything learns from data.

Owner: Mostafa Shady
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config as C


def split_data(X: pd.DataFrame, y: pd.Series, seed: int):
    """Stratified 80/20 train/test split for one seed."""
    return train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=seed)


def cv_folds(seed: int) -> StratifiedKFold:
    """Validation folds used for tuning *inside* the training set only."""
    return StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=seed)


def check_split(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Sanity table: sizes, class ratios and zero overlap between train and test rows."""
    overlap = len(set(X_train.index) & set(X_test.index))
    return pd.DataFrame({
        "n": [len(X_train), len(X_test)],
        "positive_%": [round(100 * y_train.mean(), 1), round(100 * y_test.mean(), 1)],
        "rows_shared_with_other_set": [overlap, overlap],
    }, index=["train", "test"])
