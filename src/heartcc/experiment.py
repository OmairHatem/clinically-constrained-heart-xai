"""The full experiment: every model x data variant x seed, tracked in MLflow.

For each seed:  split FIRST -> tune with 5-fold CV inside the training set
-> refit on the training set -> test ONCE -> rule audit -> log to MLflow.

Owner: Omair Hatem
"""
from __future__ import annotations

import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import GridSearchCV

from . import config as C
from .data import load_data
from .evaluation import compute_metrics, plot_confusion
from .models import SPECS, ModelSpec, build_pipeline
from .rules import rule_violation_rates
from .split import cv_folds, split_data
from .tracking import metric_key, setup_mlflow

METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "recall", "specificity",
           "roc_auc", "brier", "false_negatives", "false_positives"]


def fit_one(spec: ModelSpec, seed: int, X: pd.DataFrame, y: pd.Series):
    """Train/tune/test one configuration for one seed (no MLflow)."""
    X_train, X_test, y_train, y_test = split_data(X, y, seed)
    search = GridSearchCV(build_pipeline(spec, seed), spec.grid, cv=cv_folds(seed),
                          scoring="roc_auc", n_jobs=1, refit=True)
    search.fit(X_train, y_train)                          # test set is never seen here
    pipe = search.best_estimator_
    proba = pipe.predict_proba(X_test)[:, 1]              # the single test evaluation
    row = {"model": spec.name, "label": spec.label, "role": spec.role,
           "variant": spec.variant, "constrained": spec.constrained, "seed": seed,
           "cv_val_auc": search.best_score_,
           "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()}}
    row.update(compute_metrics(y_test, proba))
    rvr_test = rule_violation_rates(pipe, X_test, X_train)                 # eps = 0.001
    rvr_test_loose = rule_violation_rates(pipe, X_test, X_train, eps=0.01)  # 1 percentage point
    rvr_train = rule_violation_rates(pipe, X_train, X_train)
    row.update({metric_key("rvr_test", k): v for k, v in rvr_test.items()})
    row["rvr01_test_any_rule_pct"] = rvr_test_loose["any_rule_%"]
    row["rvr_train_any_rule_pct"] = rvr_train["any_rule_%"]
    split = dict(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, proba=proba)
    return row, pipe, split


def refit_with_params(spec: ModelSpec, seed: int, params: dict, X: pd.DataFrame, y: pd.Series):
    """Rebuild one seed's model from its tuned hyperparameters (used by the XAI notebook
    to explain all 10 seeds without re-running the search). Same split as fit_one."""
    X_train, X_test, y_train, y_test = split_data(X, y, seed)
    pipe = build_pipeline(spec, seed).set_params(**{f"model__{k}": v for k, v in params.items()})
    pipe.fit(X_train, y_train)
    return pipe, dict(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def run_all(specs=SPECS, seeds=C.SEEDS, log_models_for_seed: int = C.MAIN_SEED, verbose=True,
            out_name: str = "results_per_seed.csv") -> pd.DataFrame:
    """Run the whole grid with MLflow tracking. Returns the per-seed results table."""
    setup_mlflow()
    X, y = load_data()
    rows = []
    for spec in specs:
        t0 = time.time()
        with mlflow.start_run(run_name=spec.name) as parent:
            mlflow.set_tags({"level": "config", "model": spec.name, "role": spec.role,
                             "variant": spec.variant, "constrained": str(spec.constrained)})
            mlflow.log_params({"model": spec.name, "family": spec.family, "variant": spec.variant,
                               "constrained": spec.constrained, "n_seeds": len(seeds),
                               "test_size": C.TEST_SIZE, "cv_folds": C.CV_FOLDS,
                               "grid": str(spec.grid)})
            spec_rows = []
            for seed in seeds:
                row, pipe, split = fit_one(spec, seed, X, y)
                with mlflow.start_run(run_name=f"{spec.name}_seed{seed}", nested=True) as child:
                    mlflow.set_tags({"level": "seed", "model": spec.name, "role": spec.role,
                                     "variant": spec.variant, "constrained": str(spec.constrained),
                                     "seed": str(seed)})
                    mlflow.log_params({"model": spec.name, "variant": spec.variant, "seed": seed,
                                       "constrained": spec.constrained,
                                       **{f"best_{k}": v for k, v in row["best_params"].items()}})
                    if spec.constrained:
                        mlflow.log_param("monotone_constraints", str(C.MONOTONE_CONSTRAINTS))
                    mlflow.log_metrics({("test_" + m): float(row[m]) for m in METRICS})
                    mlflow.log_metric("cv_val_auc", float(row["cv_val_auc"]))
                    mlflow.log_metrics({k: float(v) for k, v in row.items()
                                        if k.startswith("rvr_") and not pd.isna(v)})
                    if seed == log_models_for_seed:
                        fig = C.FIGURES / f"confusion_{spec.name}_seed{seed}.png"
                        plot_confusion(split["y_test"], split["proba"], spec.label, fig)
                        mlflow.log_artifact(str(fig), artifact_path="figures")
                        sig = infer_signature(split["X_train"], pipe.predict_proba(split["X_train"])[:, 1])
                        # cloudpickle + bundled package code: the model contains our custom
                        # ClinicalCleaner step and must load on any machine.
                        mlflow.sklearn.log_model(pipe, name="model", signature=sig,
                                                 input_example=split["X_train"].head(3),
                                                 serialization_format="cloudpickle",
                                                 code_paths=[str(Path(__file__).resolve().parent)])
                    row["run_id"] = child.info.run_id
                spec_rows.append(row)
                if verbose:
                    print(f"{spec.name:13s} seed {seed}: test AUC {row['roc_auc']:.3f} "
                          f"acc {row['accuracy']:.3f}  RVR(any) {row['rvr_test_any_rule_pct']:.1f}%")
            df = pd.DataFrame(spec_rows)
            agg = {}
            for m in METRICS + ["cv_val_auc", "rvr_test_any_rule_pct", "rvr01_test_any_rule_pct",
                                "rvr_train_any_rule_pct"]:
                agg[f"mean_{m}"] = float(df[m].mean())
                agg[f"sd_{m}"] = float(df[m].std())
            mlflow.log_metrics(agg)
            for r in spec_rows:
                r["parent_run_id"] = parent.info.run_id
            rows.extend(spec_rows)
        if verbose:
            print(f"--> {spec.name} done in {time.time() - t0:.0f}s")
    results = pd.DataFrame(rows)
    results.to_csv(C.TABLES / out_name, index=False)
    return results
