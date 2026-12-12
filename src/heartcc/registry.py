"""MLflow Model Registry: choose champion / challenger WITHOUT looking at the test set.

Selection rule (fixed in advance, see paper Section V):
  champion   = highest mean validation (CV) ROC-AUC among configurations whose
               rule-violation rate on the TRAINING data is 0 for every seed
  challenger = highest mean validation ROC-AUC among the remaining configurations

Owner: Omair Hatem
"""
from __future__ import annotations

import mlflow
import pandas as pd
from mlflow import MlflowClient

from . import config as C
from .tracking import setup_mlflow


def selection_table(results: pd.DataFrame) -> pd.DataFrame:
    results = results[results["role"] != "follow-up"]      # fixed rule: follow-ups not eligible
    t = (results.groupby(["model", "label"], sort=False)
         .agg(mean_cv_val_auc=("cv_val_auc", "mean"),
              max_rvr_train=("rvr_train_any_rule_pct", "max"))
         .reset_index())
    t["rule_compliant"] = t["max_rvr_train"] == 0
    return t.sort_values("mean_cv_val_auc", ascending=False)


def choose(results: pd.DataFrame) -> tuple[str, str, pd.DataFrame]:
    t = selection_table(results)
    compliant = t[t["rule_compliant"]]
    if compliant.empty:
        raise RuntimeError("No rule-compliant model found")
    champion = compliant.iloc[0]["model"]
    challenger = t[t["model"] != champion].iloc[0]["model"]
    return champion, challenger, t


def register(results: pd.DataFrame, seed: int = C.MAIN_SEED) -> dict:
    """Register the main-seed models of champion and challenger and set aliases."""
    setup_mlflow()
    client = MlflowClient()
    champion, challenger, table = choose(results)
    out = {"table": table}
    for alias, model_name in (("champion", champion), ("challenger", challenger)):
        run_id = results[(results.model == model_name) & (results.seed == seed)]["run_id"].iloc[0]
        mv = mlflow.register_model(f"runs:/{run_id}/model", C.REGISTERED_MODEL_NAME)
        client.set_registered_model_alias(C.REGISTERED_MODEL_NAME, alias, mv.version)
        client.set_model_version_tag(C.REGISTERED_MODEL_NAME, mv.version, "config", model_name)
        client.set_model_version_tag(C.REGISTERED_MODEL_NAME, mv.version, "alias", alias)
        client.update_model_version(C.REGISTERED_MODEL_NAME, mv.version,
                                    description=f"{alias}: {model_name} (seed {seed}); selected on "
                                                f"validation ROC-AUC and training rule compliance")
        out[alias] = {"model": model_name, "version": mv.version, "run_id": run_id}
    client.update_registered_model(C.REGISTERED_MODEL_NAME,
                                   description="Heart disease classifier (Kaggle 918). "
                                               "Load with models:/heart-disease-classifier@champion")
    return out


def load_alias(alias: str = "champion"):
    """Later steps load the model by alias, e.g. the XAI notebook."""
    setup_mlflow()
    return mlflow.sklearn.load_model(f"models:/{C.REGISTERED_MODEL_NAME}@{alias}")
