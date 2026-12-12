"""SHAP explanations and the checks that test whether they can be trusted.

* global + local SHAP views
* clinical-consistency check (does each feature push risk in the expected direction?)
* stability across seeds
* label-randomisation sanity check
* zero-cholesterol shortcut check

Owner: Omair Hatem
"""
from __future__ import annotations

import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from . import config as C


def _base_feature(name: str) -> str:
    for cat in C.CATEGORICAL:
        if name.startswith(cat + "_"):
            return cat
    return name


def shap_values(pipe, X_background: pd.DataFrame, X: pd.DataFrame):
    """Return (SHAP DataFrame, transformed X DataFrame, base value).

    Values are in the model's raw output space: log-odds for LR and XGBoost,
    probability for random forest.
    """
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = prep.transform(X)
    if model.__class__.__name__ == "LogisticRegression":
        bg = prep.transform(X_background)
        masker = shap.maskers.Independent(bg, max_samples=len(bg))   # use the whole training set
        explainer = shap.LinearExplainer(model, masker)
        sv = explainer.shap_values(Xt)
        base = float(np.ravel(explainer.expected_value)[0])
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xt)
        base = explainer.expected_value
        if isinstance(sv, list):
            sv = sv[1]
        if np.ndim(sv) == 3:
            sv = sv[..., 1]
        base = float(np.ravel(base)[-1])
    return pd.DataFrame(sv, columns=Xt.columns, index=X.index), Xt, base


def global_importance(sv: pd.DataFrame, grouped: bool = True) -> pd.Series:
    """Mean |SHAP| per feature (one-hot columns summed back to the original feature)."""
    imp = sv.abs().mean()
    if grouped:
        imp = imp.groupby(_base_feature).sum()
    return imp.sort_values(ascending=False)


def direction_consistency(sv: pd.DataFrame, Xt: pd.DataFrame) -> pd.DataFrame:
    """For every constrained feature, compare the SHAP direction with the clinical rule."""
    rows = []
    for f, expected in C.MONOTONE_CONSTRAINTS.items():
        if f not in sv.columns or f.startswith("ST_Slope_"):
            continue
        x, s = Xt[f], sv[f]
        ok = x.notna()
        if x[ok].nunique() <= 2:                       # binary / one-hot
            effect = s[ok & (x == 1)].mean() - s[ok & (x == 0)].mean()
            stat_name = "mean SHAP(1) - mean SHAP(0)"
        else:
            effect = spearmanr(x[ok], s[ok]).statistic
            stat_name = "Spearman(value, SHAP)"
        rows.append({"feature": f, "expected": expected, "statistic": stat_name,
                     "observed": round(float(effect), 3),
                     "consistent": bool(np.sign(effect) == np.sign(expected))})
    # ST slope is one categorical feature: compare its TOTAL SHAP (sum of its
    # one-hot columns) between categories, relative to the normal 'Up' slope.
    st_cols = [c for c in sv.columns if c.startswith("ST_Slope_")]
    if st_cols:
        total = sv[st_cols].sum(axis=1)
        for level in ("Flat", "Down"):
            a, b = Xt.get(f"ST_Slope_{level}"), Xt.get("ST_Slope_Up")
            if a is None or b is None or (a == 1).sum() == 0:
                continue
            effect = total[a == 1].mean() - total[b == 1].mean()
            rows.append({"feature": f"ST_Slope {level} vs Up", "expected": +1,
                         "statistic": "mean SHAP(level) - mean SHAP(Up)",
                         "observed": round(float(effect), 3),
                         "consistent": bool(effect > 0)})
    return pd.DataFrame(rows).set_index("feature")


def stability(importances: list[pd.Series]) -> tuple[float, float]:
    """Mean and SD of pairwise Spearman rank correlations between seeds."""
    df = pd.concat(importances, axis=1).fillna(0)
    rhos = [spearmanr(df.iloc[:, i], df.iloc[:, j]).statistic
            for i, j in itertools.combinations(range(df.shape[1]), 2)]
    return float(np.mean(rhos)), float(np.std(rhos))


def label_randomisation_check(fitted_pipe, X_train, y_train, X_test, y_test, seed: int) -> dict:
    """Sanity check (Adebayo et al., 2018): retrain the SAME pipeline on shuffled
    labels. A trustworthy explanation should collapse (tiny, unstructured SHAP)."""
    rng = np.random.default_rng(seed)
    y_perm = pd.Series(rng.permutation(y_train.to_numpy()), index=y_train.index)
    rand_pipe = clone(fitted_pipe).fit(X_train, y_perm)
    sv_real, _, _ = shap_values(fitted_pipe, X_train, X_test)
    sv_rand, _, _ = shap_values(rand_pipe, X_train, X_test)
    imp_real, imp_rand = global_importance(sv_real), global_importance(sv_rand)
    imp_rand = imp_rand.reindex(imp_real.index).fillna(0)
    return {
        "test_auc_real": roc_auc_score(y_test, fitted_pipe.predict_proba(X_test)[:, 1]),
        "test_auc_random_labels": roc_auc_score(y_test, rand_pipe.predict_proba(X_test)[:, 1]),
        "total_importance_real": float(imp_real.sum()),
        "total_importance_random": float(imp_rand.sum()),
        "importance_ratio_random_over_real": float(imp_rand.sum() / imp_real.sum()),
        "rank_corr_real_vs_random": float(spearmanr(imp_real, imp_rand).statistic),
        "imp_real": imp_real, "imp_random": imp_rand,
    }


def cholesterol_shortcut(sv: pd.DataFrame, X_raw: pd.DataFrame) -> pd.DataFrame:
    """How much do zero-coded cholesterol records push predictions towards disease?"""
    z = (X_raw["Cholesterol"] == 0).to_numpy()
    cols = [c for c in ["Cholesterol", "Cholesterol_missing"] if c in sv.columns]
    rows = []
    for c in cols:
        rows.append({"shap_feature": c,
                     "mean_SHAP_when_chol_zero": float(sv.loc[z, c].mean()) if z.any() else np.nan,
                     "mean_SHAP_when_chol_real": float(sv.loc[~z, c].mean())})
    return pd.DataFrame(rows).set_index("shap_feature")


# ------------------------------------------------------------------ plots
def plot_importance_bars(imps: dict[str, pd.Series], path, top: int = 11) -> None:
    n = len(imps)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (label, imp) in zip(axes, imps.items()):
        s = (imp / imp.sum()).head(top)[::-1]
        colors = ["#c8553d" if "Cholesterol" in k else "#1f5fa8" for k in s.index]
        ax.barh(s.index, s.values * 100, color=colors)
        ax.set_title(label, fontsize=10); ax.set_xlabel("Share of total |SHAP| (%)")
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_dependence_grid(panels: dict[str, tuple], features: list[str], path) -> None:
    """panels: label -> (sv, Xt, X_raw). One row per model, one column per feature.
    x-axis shows the RAW clinical value so all models share the same axis."""
    nr, nc = len(panels), len(features)
    fig, axes = plt.subplots(nr, nc, figsize=(2.75 * nc, 2.3 * nr), squeeze=False)
    for r, (label, (sv, Xt, Xraw)) in enumerate(panels.items()):
        for c, f in enumerate(features):
            ax = axes[r, c]
            x = Xraw[f].astype(float)
            if f == "Oldpeak":
                x = x.abs()
            s = sv[f] if f in sv.columns else pd.Series(0.0, index=sv.index)
            zero = (Xraw[f] == 0).to_numpy() if f in C.IMPOSSIBLE_ZERO else np.zeros(len(x), bool)
            ax.scatter(x[~zero], s[~zero], s=7, alpha=0.6, color="#1f5fa8", lw=0)
            if zero.any():
                ax.scatter(x[zero], s[zero], s=12, alpha=0.8, color="#c8553d", lw=0, label="recorded as 0")
                ax.legend(fontsize=6, frameon=False, loc="best")
            ax.axhline(0, color="grey", lw=0.6)
            if r == 0:
                ax.set_title({"Oldpeak": "|Oldpeak| (ST deviation)"}.get(f, f), fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{label}\nSHAP", fontsize=8)
            ax.tick_params(labelsize=7)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_beeswarm(sv: pd.DataFrame, Xt: pd.DataFrame, title: str, path, max_display: int = 12) -> None:
    exp = shap.Explanation(values=sv.to_numpy(), data=Xt.to_numpy(), feature_names=list(sv.columns))
    plt.figure()
    shap.plots.beeswarm(exp, max_display=max_display, show=False)
    plt.title(title, fontsize=10)
    plt.gcf().set_size_inches(6.2, 4.4)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close("all")


def plot_waterfall(sv: pd.DataFrame, Xt: pd.DataFrame, base: float, idx, title: str, path) -> None:
    exp = shap.Explanation(values=sv.loc[idx].to_numpy(), base_values=base,
                           data=Xt.loc[idx].to_numpy(), feature_names=list(sv.columns))
    plt.figure()
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title(title, fontsize=9)
    plt.gcf().set_size_inches(6.0, 3.8)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close("all")
