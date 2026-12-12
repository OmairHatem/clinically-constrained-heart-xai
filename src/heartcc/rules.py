"""Clinical-rule audit: the rule-violation rate (RVR).

For every rule we copy each applicable patient, move ONE feature towards
"higher clinical risk" (e.g. +0.25 SD blood pressure, N->Y exercise angina)
and check whether the model's predicted risk goes DOWN by more than epsilon.
That is a violation of established clinical knowledge.

The audit works on the RAW input, so it can be applied to any pipeline
(raw or clinical variant, constrained or not).

Owner: Omair Hatem
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _applicable(X: pd.DataFrame, feature: str) -> pd.Series:
    if feature in C.IMPOSSIBLE_ZERO:            # zeros are not real measurements
        return X[feature] != 0
    return pd.Series(True, index=X.index)


def rule_violation_rates(pipe, X: pd.DataFrame, X_train: pd.DataFrame,
                         rules=C.RULES, step_sd=C.RVR_STEP_SD, eps=C.RVR_EPSILON) -> dict[str, float]:
    """Return {rule name: % of applicable patients whose risk moves the wrong way}.

    X        : patients to audit (test set for reporting, training set for selection)
    X_train  : used only to get the SD for the numeric step size
    Also returns 'any_rule_%': share of patients violating at least one rule.
    """
    base = pipe.predict_proba(X)[:, 1]
    any_violation = np.zeros(len(X), dtype=bool)
    out: dict[str, float] = {}
    for rule in rules:
        f = rule["feature"]
        mask = _applicable(X, f).to_numpy()
        Xp = X.copy()
        direction = rule.get("direction", +1)
        if rule["kind"] == "numeric":
            valid = X_train.loc[_applicable(X_train, f), f]
            Xp[f] = X[f] + step_sd * valid.std()
        elif rule["kind"] == "st_deviation":
            step = step_sd * X_train[f].abs().std()
            sign = np.where(X[f] < 0, -1.0, 1.0)          # move AWAY from zero
            Xp[f] = X[f] + sign * step
        elif rule["kind"] == "switch":
            mask = mask & (X[f] == rule["from"]).to_numpy()
            Xp[f] = rule["to"]
        else:
            raise ValueError(rule["kind"])
        if mask.sum() == 0:
            out[rule["name"]] = np.nan
            continue
        moved = pipe.predict_proba(Xp)[:, 1]
        viol = (direction * (moved - base) < -eps) & mask
        any_violation |= viol
        out[rule["name"]] = 100.0 * viol.sum() / mask.sum()
    out["any_rule_%"] = 100.0 * any_violation.mean()
    return out
