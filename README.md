# Teaching the Model Medical Rules: Clinically Constrained, Explainable Heart Disease Classification

**CSAI 496 – Selected Topics in AI · New Giza University · Project Phase 2**
Omair Hatem (202302252) · Mostafa Shady (202302432)

## Research gap in one sentence
Studies on the Kaggle Heart Failure Prediction dataset let their models learn *any* pattern, including
medically impossible ones (e.g. "zero cholesterol means heart disease"), and use SHAP only to *describe* the
result. We build clinical rules **into** the model (**CC-XGB**, a monotonically constrained XGBoost), measure
how often normal models break those rules, and use SHAP to **verify** that the model reasons like a doctor.

| | Research question |
|---|---|
| **RQ1** | Do standard models (LR, RF, XGBoost) learn effects that contradict clinical knowledge, and how often? |
| **RQ2** | Does enforcing clinical rules (CC-XGB) cost predictive performance? |
| **RQ3** | Are CC-XGB's SHAP explanations more clinically consistent and stable, and do they pass sanity checks? |

## Key results (10 seeds, test sets, mean ± SD)
| Model | Accuracy | Recall | Specificity | ROC-AUC | Test patients with ≥1 rule violation |
|---|---|---|---|---|---|
| LR (raw) – baseline | 0.860 ± 0.015 | 0.892 | 0.820 | 0.923 ± 0.014 | 81.0 % |
| LR (clinical) | 0.870 ± 0.015 | 0.905 | 0.827 | 0.925 ± 0.014 | 0.0 % |
| RF (raw) | 0.867 ± 0.019 | 0.911 | 0.812 | 0.930 ± 0.016 | 80.3 % |
| RF (clinical) | 0.871 ± 0.021 | 0.911 | 0.821 | 0.930 ± 0.016 | 76.2 % |
| XGB (raw) – **challenger** | 0.871 ± 0.018 | 0.903 | 0.830 | 0.932 ± 0.017 | 79.1 % |
| XGB (clinical) | 0.874 ± 0.019 | 0.910 | 0.829 | 0.930 ± 0.017 | 79.6 % |
| **CC-XGB (proposed) – champion** | **0.869 ± 0.016** | **0.904** | **0.826** | **0.929 ± 0.017** | **0.0 %** |
| CC-XGB + imputation (follow-up) | 0.865 ± 0.017 | 0.899 | 0.823 | 0.929 ± 0.017 | 0.0 % |

* **RQ1:** unconstrained RF / XGBoost break at least one clinical rule for ~80 % of test patients; LR on raw data learns
  "higher cholesterol → lower risk" for 97 % of patients.
* **RQ2:** CC-XGB never breaks a rule and shows no significant performance loss (Wilcoxon p > 0.05 vs every RF/XGB model).
* **RQ3:** CC-XGB's SHAP explanations are 100 % clinically consistent, more stable than XGBoost's (ρ 0.938 vs 0.920–0.931)
  and pass the label-randomisation sanity check. SHAP also exposed a remaining shortcut (missing cholesterol routed through
  XGBoost's default branch), fixed in the follow-up model by imputing before XGBoost.

## Repository structure
```
heart-disease-cc-xgb/
├── data/raw/heart.csv                 Kaggle Heart Failure Prediction (fedesoriano), 918 x 12
├── src/heartcc/                       the project package
│   ├── config.py                      paths, seeds, features, clinical rules           (shared)
│   ├── data.py                        loading, audit, stateless ClinicalCleaner         (Mostafa)
│   ├── split.py                       stratified split FIRST, CV folds                  (Mostafa)
│   ├── preprocessing.py               raw / clinical pipelines, fitted on train only    (Mostafa)
│   ├── evaluation.py                  metrics, Wilcoxon test, ROC / confusion plots     (Mostafa)
│   ├── models.py                      LR, RF, XGB and the proposed CC-XGB               (Omair)
│   ├── rules.py                       rule-violation rate (clinical rule audit)         (Omair)
│   ├── experiment.py                  7 configs x 10 seeds with MLflow tracking         (Omair)
│   ├── registry.py                    champion / challenger selection + aliases         (Omair)
│   ├── explain.py                     SHAP global/local, consistency, sanity, stability (Omair)
│   └── tracking.py                    MLflow setup                                      (Omair)
├── notebooks/                         saved WITH outputs
│   ├── 01_data_audit.ipynb                                                              (Mostafa)
│   ├── 02_split_preprocessing_baseline.ipynb                                            (Mostafa)
│   ├── 03_models_mlflow_registry.ipynb                                                  (Omair)
│   ├── 04_evaluation.ipynb                                                              (Mostafa)
│   └── 05_explainability_shap.ipynb                                                     (Omair)
├── scripts/run_experiments.py         full experiment + registry + run-table export     (Omair)
├── scripts/export_mlflow_runs.py      MLflow run table -> CSV                           (Omair)
├── tests/test_pipeline.py             leakage + constraint tests (pytest)               (both)
└── reports/
    ├── figures/                       all figures used in the paper
    ├── tables/                        all result tables (CSV)
    └── mlflow/                        exported run table + MLflow UI screenshots
```

## How to reproduce
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                    # 4 tests: no leakage, constraints hold
python scripts/run_experiments.py                      # ~20 min: 70 MLflow runs + registry + export
python scripts/run_followup.py                         # follow-up model (10 more runs)
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db      # open http://127.0.0.1:5000
```
`python scripts/run_experiments.py --quick` runs only 2 seeds for a fast check.

### Google Colab
Open any notebook in Colab, paste your GitHub link into `REPO_URL` in the first cell and run all cells.
The first cell clones the repo and installs the requirements. In a fresh session, notebooks 03–05 automatically
run the full experiment first (≈15–20 min), then continue. See **GUIDE.md** for the full step-by-step.

## Pipeline (follows the brief: split first, test once)
1. **A. Data audit** – 172 cholesterol values and 1 blood-pressure value are 0 (impossible → missing);
   13 negative Oldpeak values (ST elevation) kept; outliers kept; classes 508 / 410 (no SMOTE).
2. **B. Split first** – stratified 80/20, seeds 0–9; tuning only by 5-fold CV *inside* the training set.
3. **C. Preprocess** – everything that learns (median, scaling, one-hot) lives in a sklearn `Pipeline`
   and is fitted on training data only. *Clinical* variant: zeros → missing + `Cholesterol_missing` flag, |Oldpeak|.
4. **D. Baseline** – logistic regression (raw and clinical).
5. **E. Main models** – random forest and XGBoost (raw and clinical) and the proposed **CC-XGB**
   (monotonic constraints: Age↑, RestingBP↑, Cholesterol↑, FastingBS↑, MaxHR↓, |Oldpeak|↑, ExerciseAngina↑, ST slope Flat/Down↑ vs Up).
6. **F. Test once** – accuracy, balanced accuracy, macro-F1, recall, specificity, ROC-AUC, Brier (mean ± SD),
   Wilcoxon tests, misclassified patients, and the **rule-violation rate**.
7. **Register** – champion = best *validation* ROC-AUC among models with zero rule violations on the
   training data; challenger = best of the rest. Aliases `champion` / `challenger` on
   `heart-disease-classifier`; later steps load `models:/heart-disease-classifier@champion`.
8. **G. XAI (SHAP)** – global + local views, clinical-consistency check, zero-cholesterol shortcut check,
   label-randomisation sanity check, stability across seeds, limits.

## MLflow evidence
* `reports/mlflow/mlflow_runs_export.csv` – exported run table (all runs, params, metrics)
* `reports/mlflow/*.png` – screenshots of the runs, a run page and the Model Registry

## Team contributions
| Member | Code | Notebooks |
|---|---|---|
| **Mostafa Shady** | `data.py`, `split.py`, `preprocessing.py`, `evaluation.py`, leakage tests | 01, 02, 04 |
| **Omair Hatem** | `models.py`, `rules.py`, `experiment.py`, `registry.py`, `explain.py`, `tracking.py`, scripts, constraint test | 03, 05 |
| Both | `config.py`, README, paper | – |

## Data source
fedesoriano, *Heart Failure Prediction Dataset*, Kaggle (2021). Merged from the Cleveland, Hungarian,
Switzerland, Long Beach VA and Statlog heart disease cohorts (UCI); 272 duplicates removed by the author.
