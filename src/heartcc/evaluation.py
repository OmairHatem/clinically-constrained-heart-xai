"""Evaluation metrics and plots for the held-out test set.

Owner: Mostafa Shady
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, recall_score, roc_auc_score,
                             roc_curve)

THRESHOLD = 0.5


def compute_metrics(y_true, proba, threshold: float = THRESHOLD) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1_macro": f1_score(y_true, pred, average="macro"),
        "recall": recall_score(y_true, pred),                 # sensitivity, class 1
        "specificity": tn / (tn + fp),                       # recall of class 0
        "roc_auc": roc_auc_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "false_negatives": float(fn),
        "false_positives": float(fp),
    }


def summarise(results: pd.DataFrame, metrics: list[str], by: str = "label") -> pd.DataFrame:
    """mean +/- SD over seeds, formatted for tables."""
    g = results.groupby(by, sort=False)[metrics]
    mean, sd = g.mean(), g.std()
    out = pd.DataFrame(index=mean.index)
    for m in metrics:
        out[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(mean[m], sd[m])]
    return out


def paired_test(results: pd.DataFrame, a: str, b: str, metric: str, by: str = "label") -> dict:
    """Wilcoxon signed-rank test over seeds between two model labels."""
    xa = results[results[by] == a].sort_values("seed")[metric].to_numpy()
    xb = results[results[by] == b].sort_values("seed")[metric].to_numpy()
    diff = xa - xb
    if np.allclose(diff, 0):
        return {"mean_diff": 0.0, "p_value": 1.0}
    stat = wilcoxon(xa, xb, zero_method="zsplit")
    return {"mean_diff": float(diff.mean()), "p_value": float(stat.pvalue)}


def plot_confusion(y_true, proba, title: str, path) -> None:
    pred = (np.asarray(proba) >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["No HD", "HD"]); ax.set_yticks([0, 1], ["No HD", "HD"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_roc(curves: dict[str, tuple], path) -> None:
    """curves: label -> (y_true, proba)."""
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for label, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=1.6, label=f"{label} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
