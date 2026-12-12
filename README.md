<div align="center">

# 🫀 Teaching the Model Medical Rules
### Clinically Constrained & Explainable Heart Disease Classification

**CSAI 496 – Selected Topics in AI · New Giza University · Project Phase 2**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-monotonic%20constraints-189AB4)
![SHAP](https://img.shields.io/badge/XAI-SHAP-8A2BE2)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-0194E2?logo=mlflow&logoColor=white)
![Tests](https://img.shields.io/badge/tests-4%20passed-2E8B57)

[**Omair Hatem**](https://github.com/OmairHatem) (202302252) · [**Mostafa Shady**](https://github.com/mostafashadyy) (202302432)

</div>

---

## 💡 The idea in 30 seconds

Machine-learning models for heart disease are usually judged only by **accuracy**. But a model can be accurate
*and* medically wrong. It can learn, for example, that **higher blood pressure lowers your risk**, or that
**a missing cholesterol test means you are sick**.

We built **CC-XGB**, a *Clinically Constrained XGBoost* that is **forced to follow established medical rules**, and
used **SHAP** to verify that it reasons like a doctor.

<table>
<tr>
<td align="center"><h2>~80%</h2>of test patients get a<br><b>rule-breaking</b> prediction<br>from normal RF / XGBoost</td>
<td align="center"><h2>0%</h2>rule violations<br>for <b>CC-XGB</b><br>(guaranteed by design)</td>
<td align="center"><h2>0.929</h2>ROC-AUC for CC-XGB:<br><b>no accuracy lost</b><br>(no significant difference)</td>
</tr>
</table>

---

## 🔍 The problem we found in the data

The popular [Kaggle Heart Failure Prediction dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
(918 patients) records **cholesterol = 0 for 172 patients**, which is impossible for a living person and actually means
*not measured*. **88% of them have heart disease**, so a model can learn the shortcut *"zero cholesterol = sick"*,
which **reverses** the real medical relationship.

<p align="center"><img src="reports/figures/cholesterol_audit.png" width="85%" alt="Cholesterol zeros audit"></p>

---

## 🎯 Research gap & questions

> **Gap:** studies on this dataset let their models learn *any* pattern, including medically impossible ones, and use
> SHAP only to *describe* the final model. None check whether the learned effects agree with clinical knowledge, and
> none build that knowledge into the model.

| | Research question | Answer |
|---|---|---|
| **RQ1** | Do standard models learn effects that contradict clinical knowledge? | **Yes:** RF/XGBoost break ≥1 rule for ~80% of patients |
| **RQ2** | Does enforcing clinical rules cost performance? | **No:** no significant difference (Wilcoxon p > 0.05) |
| **RQ3** | Are CC-XGB's explanations clinically consistent, stable and trustworthy? | **Yes:** 100% consistent, more stable, sanity check passed |

---

## ⚙️ Pipeline (leakage-free, as required by the brief)

```mermaid
flowchart LR
    A[A. Data audit<br/>zeros, duplicates] --> B[B. Split FIRST<br/>stratified 80/20<br/>10 seeds]
    B --> C[C. Preprocess<br/>fit on TRAIN only]
    C --> D[D. Baseline<br/>Logistic Regression]
    C --> E[E. Main models<br/>RF · XGBoost · <b>CC-XGB</b>]
    D --> F[F. Test ONCE<br/>mean ± SD]
    E --> F
    F --> R[(MLflow Registry<br/>champion / challenger)]
    R --> G[G. XAI<br/>SHAP checks]
    classDef key fill:#e7f4ea,stroke:#2e8b57;
    class E,G key;
```

- **Clinical rules in CC-XGB:** Age ↑ · Resting BP ↑ · Cholesterol ↑ · Fasting blood sugar ↑ · Max heart rate ↓ · ST deviation ↑ · Exercise angina ↑ · ST slope Flat/Down ↑ vs Up
  *(↑ = risk may only go up when the value goes up)*
- **Rule-violation rate (RVR):** we nudge one risk factor towards higher risk for each patient and check whether the model's predicted risk goes **down**. That is a violation.

---

## 📊 Results (10 seeds, test sets, mean ± SD)

| Model | Accuracy | Recall | ROC-AUC | Patients with ≥1 rule violation |
|---|---|---|---|---|
| Logistic Regression (raw), *baseline* | 0.860 ± 0.015 | 0.892 | 0.923 ± 0.014 | 🔴 81.0% |
| Logistic Regression (clinical) | 0.870 ± 0.015 | 0.905 | 0.925 ± 0.014 | 🟢 0.0% |
| Random Forest (raw) | 0.867 ± 0.019 | 0.911 | 0.930 ± 0.016 | 🔴 80.3% |
| Random Forest (clinical) | 0.871 ± 0.021 | 0.911 | 0.930 ± 0.016 | 🔴 76.2% |
| XGBoost (raw), *challenger* | 0.871 ± 0.018 | 0.903 | 0.932 ± 0.017 | 🔴 79.1% |
| XGBoost (clinical) | 0.874 ± 0.019 | 0.910 | 0.930 ± 0.017 | 🔴 79.6% |
| **🏆 CC-XGB (proposed), *champion*** | **0.869 ± 0.016** | **0.904** | **0.929 ± 0.017** | **🟢 0.0%** |

<p align="center"><img src="reports/figures/rule_violations.png" width="88%" alt="Rule violations per model"></p>

<table>
<tr>
<td width="55%"><img src="reports/figures/roc_seed0.png" alt="ROC curves"></td>
<td width="45%"><img src="reports/figures/confusion_champion.png" alt="Confusion matrix of the champion"></td>
</tr>
<tr>
<td align="center"><i>ROC curves (seed 0): all models are almost identical</i></td>
<td align="center"><i>Champion (CC-XGB) confusion matrix, seed 0</i></td>
</tr>
</table>

---

## 🧠 Explainable AI (SHAP)

### Does the model reason like a doctor?
Each dot is a test patient: x-axis = clinical value, y-axis = how much it pushes the prediction.
**Normal XGBoost (top rows) is jagged and sometimes goes the wrong way. CC-XGB (3rd row) always follows the medical direction.**

<p align="center"><img src="reports/figures/shap_dependence_grid.png" width="100%" alt="SHAP dependence plots"></p>

### What does each model rely on?
<p align="center"><img src="reports/figures/shap_importance_compare.png" width="100%" alt="Global SHAP importance"></p>

> 🔎 **SHAP caught a weakness in our own model:** XGBoost sends *missing* values down a branch the constraints don't
> control, so CC-XGB still used "cholesterol is missing" as a sign of disease. In one patient it **caused a false alarm**.
> A follow-up model (impute first) moved this signal into an explicit, labelled `Cholesterol_missing` flag at no cost.

<details>
<summary><b>👤 Local explanations: 4 individual patients (click to open)</b></summary>
<br>
<p align="center"><img src="reports/figures/shap_local_grid.png" width="100%" alt="Local SHAP explanations"></p>
Correct sick patient · correct healthy patient · missed disease · false alarm (driven by missing cholesterol).
</details>

<details>
<summary><b>✅ Sanity check & beeswarm (click to open)</b></summary>
<br>
<p align="center"><img src="reports/figures/shap_sanity_check.png" width="70%" alt="Label randomisation sanity check"></p>
Trained on <b>shuffled labels</b>, SHAP importance collapses to ~25%, so explanations really reflect what the model learned.
<p align="center"><img src="reports/figures/shap_beeswarm_ccxgb.png" width="70%" alt="SHAP beeswarm CC-XGB"></p>
</details>

---

## 🧪 MLOps: MLflow tracking & Model Registry

**89 tracked runs** (7 models × 10 seeds + follow-up + XAI run), each with parameters, metrics, figures and the model.
The best model is registered as **`heart-disease-classifier@champion`** and loaded by that name in the XAI notebook.

<table>
<tr>
<td><img src="reports/mlflow/01_mlflow_runs_table.png" alt="MLflow runs"></td>
<td><img src="reports/mlflow/05_mlflow_model_registry_aliases.png" alt="MLflow model registry"></td>
</tr>
<tr>
<td align="center"><i>Experiment runs (parent per model, 10 nested seed runs)</i></td>
<td align="center"><i>Model Registry: <b>champion</b> = CC-XGB, <b>challenger</b> = XGBoost</i></td>
</tr>
</table>

<details>
<summary><b>📈 MLflow metric comparison charts (click to open)</b></summary>
<br>
<img src="reports/mlflow/06_mlflow_runs_charts.png" width="100%" alt="MLflow charts">
</details>

📄 Full run table: [`reports/mlflow/mlflow_runs_export.csv`](reports/mlflow/mlflow_runs_export.csv)

### How MLflow is used in our code
| What | Where |
|---|---|
| Experiment setup (SQLite backend, needed for the Registry) | [`src/heartcc/tracking.py`](src/heartcc/tracking.py) |
| One **parent run per model** + one **nested run per seed**: params, metrics, figures, model | [`src/heartcc/experiment.py`](src/heartcc/experiment.py) |
| Champion / challenger selection (validation only) + **aliases** | [`src/heartcc/registry.py`](src/heartcc/registry.py) |
| Run everything + export the run table | [`scripts/run_experiments.py`](scripts/run_experiments.py), [`scripts/export_mlflow_runs.py`](scripts/export_mlflow_runs.py) |

```python
# experiment.py: every seed of every model is a tracked run
with mlflow.start_run(run_name=f"{spec.name}_seed{seed}", nested=True):
    mlflow.log_params({"model": spec.name, "variant": spec.variant, "seed": seed, **best_params})
    mlflow.log_metrics({"test_roc_auc": auc, "test_accuracy": acc, "test_recall": recall,
                        "cv_val_auc": cv_auc, "rvr_test_any_rule_pct": rvr})
    mlflow.log_artifact("confusion_matrix.png", artifact_path="figures")
    mlflow.sklearn.log_model(pipeline, name="model")

# registry.py: register the best model and mark it champion (chosen WITHOUT the test set)
mv = mlflow.register_model(f"runs:/{run_id}/model", "heart-disease-classifier")
MlflowClient().set_registered_model_alias("heart-disease-classifier", "champion", mv.version)

# later steps (XAI notebook) load the model by its alias
champion = mlflow.sklearn.load_model("models:/heart-disease-classifier@champion")
```

---

## 🚀 Run it yourself

### Option 1: Google Colab (no install)
| Notebook | What it does | Owner | |
|---|---|---|---|
| 01 Data audit | classes, duplicates, cholesterol zeros | Mostafa | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmairHatem/clinically-constrained-heart-xai/blob/main/notebooks/01_data_audit.ipynb) |
| 02 Split & baseline | leakage-safe split, train-only preprocessing, LR | Mostafa | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmairHatem/clinically-constrained-heart-xai/blob/main/notebooks/02_split_preprocessing_baseline.ipynb) |
| 03 Models & MLflow | CC-XGB, 70 tracked runs, registry | Omair | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmairHatem/clinically-constrained-heart-xai/blob/main/notebooks/03_models_mlflow_registry.ipynb) |
| 04 Evaluation | mean ± SD, Wilcoxon tests, rule audit, errors | Mostafa | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmairHatem/clinically-constrained-heart-xai/blob/main/notebooks/04_evaluation.ipynb) |
| 05 Explainability | SHAP global/local, shortcut, sanity, stability | Omair | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmairHatem/clinically-constrained-heart-xai/blob/main/notebooks/05_explainability_shap.ipynb) |

Click a badge, then **Runtime → Run all**. The first cell clones this repo and installs everything automatically.
In a fresh Colab session, notebooks 03–05 first run the full experiment automatically (≈15–20 min).

### Option 2: your laptop
```bash
git clone https://github.com/OmairHatem/clinically-constrained-heart-xai.git
cd clinically-constrained-heart-xai
pip install -r requirements.txt
python -m pytest -q                        # 4 tests: no leakage, constraints hold
python scripts/run_experiments.py          # 70 MLflow runs + registry (~20 min)
python scripts/run_followup.py             # follow-up model
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
```

---

## 📁 Repository structure

```
├── data/raw/heart.csv                 Kaggle Heart Failure Prediction (918 × 12)
├── src/heartcc/
│   ├── config.py                      paths, seeds, features, clinical rules
│   ├── data.py · split.py             audit, ClinicalCleaner, split FIRST          (Mostafa)
│   ├── preprocessing.py · evaluation.py   train-only pipelines, metrics            (Mostafa)
│   ├── models.py · rules.py           LR, RF, XGB, CC-XGB, rule-violation audit    (Omair)
│   ├── experiment.py · tracking.py    10-seed experiment with MLflow               (Omair)
│   ├── registry.py · explain.py       champion/challenger, SHAP checks             (Omair)
│   └── notebook.py                    notebook helpers (Colab-ready)
├── notebooks/                         01–05, saved WITH outputs
├── scripts/                           run_experiments.py · run_followup.py · export_mlflow_runs.py
├── tests/test_pipeline.py             leakage + constraint tests (pytest)
├── reports/figures · tables · mlflow  every figure, result table and MLflow evidence
└── GUIDE.md                           step-by-step guide for the team
```

---

## 👥 Team

| Member | Responsibilities |
|---|---|
| **[Mostafa Shady](https://github.com/mostafashadyy)** | Data audit, leakage-safe split, preprocessing, evaluation, leakage tests · notebooks 01, 02, 04 |
| **[Omair Hatem](https://github.com/OmairHatem)** | CC-XGB & models, rule audit, MLflow tracking & registry, SHAP explainability · notebooks 03, 05 |

## 📚 Data & key references
- fedesoriano, *Heart Failure Prediction Dataset*, Kaggle, 2021 (merged Cleveland, Hungarian, Switzerland, Long Beach VA and Statlog cohorts).
- S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
- T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," *KDD*, 2016.
- R. Caruana *et al.*, "Intelligible models for healthcare," *KDD*, 2015.

<div align="center"><sub>CSAI 496 · Selected Topics in AI · New Giza University · 2026</sub></div>
