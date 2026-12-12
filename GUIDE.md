# Step-by-step guide (Omair & Mostafa)

## Step 1 — Put the project on GitHub (each person commits their own part)
1. **Omair** creates an empty GitHub repo called `heart-disease-cc-xgb` (no README) and adds Mostafa as a collaborator
   (Settings → Collaborators).
2. **Omair** unzips the project, then in a terminal inside the folder:
   ```bash
   git init
   git branch -M main
   git remote add origin https://github.com/<omair-username>/clinically-constrained-heart-xai.git
   git add README.md GUIDE.md requirements.txt .gitignore data/ src/heartcc/__init__.py src/heartcc/config.py src/heartcc/notebook.py
   git commit -m "Project setup: data, config, README"
   git push -u origin main
   ```
3. **Mostafa** clones the repo, copies in **his** files from the zip and commits from **his own account**:
   ```bash
   git clone https://github.com/<omair-username>/clinically-constrained-heart-xai.git && cd heart-disease-cc-xgb
   # copy these files from the zip into the same places:
   #   src/heartcc/data.py  split.py  preprocessing.py  evaluation.py
   #   notebooks/01_data_audit.ipynb  02_split_preprocessing_baseline.ipynb  04_evaluation.ipynb
   #   tests/test_pipeline.py
   git add src/heartcc/data.py src/heartcc/split.py src/heartcc/preprocessing.py src/heartcc/evaluation.py tests/
   git commit -m "Data audit, leakage-safe split, preprocessing, evaluation + leakage tests"
   git add notebooks/01_data_audit.ipynb notebooks/02_split_preprocessing_baseline.ipynb notebooks/04_evaluation.ipynb
   git commit -m "Notebooks 01, 02, 04 with outputs"
   git push
   ```
4. **Omair** pulls, copies in **his** files and commits:
   ```bash
   git pull
   # copy: src/heartcc/models.py rules.py experiment.py registry.py explain.py tracking.py
   #       scripts/   notebooks/03_models_mlflow_registry.ipynb  05_explainability_shap.ipynb
   #       reports/   (figures, tables, mlflow screenshots + run export)
   git add src/heartcc/models.py src/heartcc/rules.py src/heartcc/tracking.py src/heartcc/experiment.py
   git commit -m "Models incl. CC-XGB, clinical rule audit, MLflow tracking"
   git add src/heartcc/registry.py src/heartcc/explain.py scripts/
   git commit -m "Model registry (champion/challenger) and SHAP explainability"
   git add notebooks/03_models_mlflow_registry.ipynb notebooks/05_explainability_shap.ipynb reports/
   git commit -m "Notebooks 03, 05 with outputs; figures, tables and MLflow evidence"
   git push
   ```
   Splitting the commits like this gives a history that shows who did what, as the brief requires.

## Step 2 — Run it yourselves (needed for the discussion)
**Option A: Google Colab (easiest)**
1. Open `notebooks/01_data_audit.ipynb` in Colab (File → Open notebook → GitHub tab → paste your repo link).
2. In the first cell, replace `YOUR-USERNAME` in `REPO_URL` with your GitHub username. Then Runtime → Run all.
3. Do the same for notebooks 02–05 in order. In a fresh Colab session, notebook 03 (and 04/05) automatically
   runs the full experiment first (about 15–20 min), then continues.
4. If Colab says *"restart runtime"* after installing packages, restart and run the notebook again.

**Option B: your laptop**
```bash
pip install -r requirements.txt
python -m pytest -q                       # should print: 4 passed
python scripts/run_experiments.py         # ~20 min, 70 tracked runs + registry
python scripts/run_followup.py            # follow-up model
jupyter notebook                          # open the notebooks in notebooks/
```

## Step 3 — Show MLflow (the doctor may ask to see it live)
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000:
* **Experiments → heart-disease-cc-xgb**: one row per model, click **+** to see its 10 seed runs, and click a run
  to see its parameters, metrics and the logged model.
* **Models → heart-disease-classifier**: version 1 = **champion** (CC-XGB), version 2 = **challenger** (XGB raw).

(In Colab, MLflow UI needs extra setup. Show the screenshots in `reports/mlflow/` instead, or run it on a laptop.)

## Step 4 — What to submit on Moodle
1. The **GitHub repository link**.
2. The **updated paper PDF** (Phase 2).
3. The **MLflow evidence**: screenshots in `reports/mlflow/*.png` and the run table `reports/mlflow/mlflow_runs_export.csv`.

## Step 5 — Be ready to explain your own part
**Mostafa (data, split, baseline, evaluation)**
* Why are the 172 cholesterol zeros a problem? They are missing values, 88% of those patients are sick, and they reverse the cholesterol effect.
* How is leakage prevented? Split first; median, scaling and encoding live inside a sklearn Pipeline fitted on the training set only; tuning uses CV inside the training set; the test set is used once. The tests prove it.
* Why mean ± SD over 10 seeds? One split can move accuracy by about 2 points by luck.
* Main result: CC-XGB performs as well as the other models (no significant difference).

**Omair (models, CC-XGB, MLflow, registry, XAI)**
* What is CC-XGB? XGBoost with monotonic constraints, e.g. higher blood pressure can only raise risk.
* What is the rule-violation rate? Move one risk factor towards higher risk, and check whether the predicted risk goes down. Normal models do this for about 80% of patients; CC-XGB for 0%.
* How was the champion chosen? Best validation AUC among models with zero violations, never using the test set.
* XAI findings: the SHAP dependence plots show the rules; the sanity check passed; SHAP found the missing-cholesterol shortcut, and the follow-up model fixed it.
* The limits of SHAP: it shows what the model used, not what causes heart disease.
