# Project Audit Report — Hospital Readmission Risk Prediction

**Audit Scope:** Full code, data-leakage, preprocessing, modeling, evaluation, inference, and reproducibility audit of `Hospital_Readmission_Risk_Prediction`.
**Disclaimer:** This is an educational machine learning project and is **not** a clinically validated medical decision system.

---

## 1. Existing Project Strengths

1. **Leakage-Free Patient-Grouped Splitting (`StratifiedGroupKFold`):** Both `02_preprocessing.ipynb` and `05_tuning_and_benchmark.ipynb` split and cross-validate using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `patient_nbr`, achieving **0 overlapping patients** between `X_train` (`81,413` rows) and `X_test` (`20,353` rows).
2. **Leakage-Free Preprocessing & Resampling Inside Pipelines:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for 8 numeric features; `SimpleImputer` + `OneHotEncoder(handle_unknown='ignore')` for 38 categorical features) is fit strictly on `X_train`. `RandomOverSampler` and `RandomUnderSampler` are placed inside `imblearn.pipeline.Pipeline` during 5-fold CV and `GridSearchCV`.
3. **Imbalance-Aware Metric Selection:** Hyperparameter tuning in `05_tuning_and_benchmark.ipynb` optimizes **`average_precision` (PR-AUC)** rather than accuracy.
4. **Artifact Consistency & Reproducibility:** `models/preprocessor.pkl`, the preprocessor embedded in `models/final_readmission_model.pkl`, and `processed_data/X_train_processed.npz` / `X_test_processed.npz` produce `0.0` maximum absolute difference; refitting the winning configuration reproduces `models/final_readmission_model.pkl` within floating-point epsilon (`~2.78e-16`).

---

## 2. Identified Errors & Gaps

1. **Hardcoded Google Colab Paths & Colab-Only Calls:**
   - All notebooks (`01`–`05`) referenced `/content/...` paths that failed locally.
   - `05_tuning_and_benchmark.ipynb` contained `from google.colab import files` (`files.upload()`, `files.download()`), `os.listdir('/content')`, and `!pip install -q imbalanced-learn`.
   - `01_eda.ipynb` referenced `/content/IDS_mapping.csv` (not present in `data/`) and previously contained outputs from a truncated 71,967-row Colab session rather than the full 101,766-row `data/diabetic_data.csv`.
2. **Model Comparison Notebook Filename & Missing Models:**
   - `notebooks/04_model_comparisonipynb (1).ipynb` had a malformed Colab-download filename and omitted **Logistic Regression** and **Naive Bayes** from execution/comparison despite listing 6 models in its markdown header.
3. **Test-Set Peeking in Intermediate Imbalance Experiment:**
   - Original cells 30–36 of `05_tuning_and_benchmark.ipynb` evaluated Class Weighted RF, Random Oversampling, and Random Undersampling directly on `X_test, y_test` before running the 5-fold CV comparison in cells 37–38.
4. **Missing Validation Threshold Evaluation & Overfitting Diagnostics:**
   - `05_tuning_and_benchmark.ipynb` listed threshold optimization in its objective but evaluated `best_rf_model` only at the default `0.50` threshold.
   - No train-vs-validation-vs-test overfitting check or risk-decile lift analysis existed.
5. **Silent Inference Type-Casting Hazard (`int64` vs `str`):**
   - `admission_type_id`, `discharge_disposition_id`, and `admission_source_id` are `int64` in `diabetic_data.csv` but were cast to `str` before fitting `OneHotEncoder`. Passing raw `int64` values directly to `preprocessor.transform` / `final_model.predict_proba` silently triggers `handle_unknown='ignore'` and shifts predicted probabilities (e.g., `[0.3267, 0.5047, ...]` vs. `[0.3085, 0.4796, ...]`).
6. **Missing Inference Notebook & Core Project Docs:**
   - `06_final_evaluation.ipynb`, `07_readmission_prediction.ipynb`, `README.md`, `requirements.txt`, and `.gitignore` were missing.

---

## 3. Corrections & Additions Performed

- **Portable Paths & Local Execution (`01`, `02`, `03`, `04`, `05`):** Replaced all `/content/...` paths with `pathlib.Path` relative resolution (`BASE_DIR`), removed Colab-only `files.upload`/`files.download`/`!pip` cells, and added a fallback UCI disposition summary in `01_eda.ipynb` when `IDS_mapping.csv` is absent.
- **Complete 6-Model Comparison (`notebooks/04_model_comparison.ipynb`):** Created a clean notebook including Logistic Regression, KNN, Decision Tree, `BernoulliNB`, `LinearSVC`, and Random Forest, exporting `results/model_comparison_results.csv`. Preserved `notebooks/04_model_comparisonipynb (1).ipynb` untouched per the no-deletion rule.
- **Eliminated Test-Set Peeking (`notebooks/05_tuning_and_benchmark.ipynb`):** Removed the intermediate test-set evaluation cells (old cells 30–36), leaving only the leakage-free 5-fold `StratifiedGroupKFold` CV comparison on `X_train` prior to `GridSearchCV`.
- **Validation Threshold Optimization & Evaluation (`notebooks/06_final_evaluation.ipynb`):** Added 5-fold OOF validation threshold sweep (`0.25`–`0.65`) strictly on `X_train`, independent `X_test` evaluation, ROC/PR curves, side-by-side confusion matrices, Train/OOF/Test overfitting analysis, risk-decile lift table, and top-15 feature importances.
- **Inference & Resource Prioritization (`notebooks/07_readmission_prediction.ipynb`):** Implemented `prepare_patient_records()` enforcing `'?' -> NaN` and `str` casting for ID columns, verified parity between standalone `preprocessor.pkl` + `final_model.named_steps['model']` and the full pipeline, demonstrated single-patient and 50-patient unseen batch predictions, ranked patients by risk tier, allocated Tier 1/2/3 follow-up capacity, and exported CSVs.
- **Documentation:** Created `README.md`, `requirements.txt`, `.gitignore`, and `PROJECT_AUDIT.md`.

---

## 4. Files Created & Modified

- **Modified:** `notebooks/01_eda.ipynb`, `notebooks/02_preprocessing.ipynb`, `notebooks/03_baseline_model.ipynb`, `notebooks/05_tuning_and_benchmark.ipynb`, and regenerated outputs in `processed_data/`, `models/`, and `results/`.
- **Created:** `notebooks/04_model_comparison.ipynb`, `notebooks/06_final_evaluation.ipynb`, `notebooks/07_readmission_prediction.ipynb`, `results/model_comparison_results.csv`, `results/threshold_validation_results.csv`, `results/final_evaluation_summary.csv`, `results/sample_patient_predictions.csv`, `results/batch_follow_up_prioritization.csv`, `README.md`, `requirements.txt`, `.gitignore`, `PROJECT_AUDIT.md`.
- **Preserved Untouched:** `data/diabetic_data.csv`, `reference/ML_Project.ipynb`, `notebooks/04_model_comparisonipynb (1).ipynb`.

---

## 5. Sequential Clean Verification Summary

All 7 pipeline notebooks (`01_eda.ipynb` through `07_readmission_prediction.ipynb`) were executed sequentially via `jupyter nbconvert --to notebook --execute --inplace` after final edits and exited with status code `0`:
- `01_eda.ipynb` → `04_model_comparison.ipynb`: Executed cleanly in `6m04s`.
- `05_tuning_and_benchmark.ipynb` → `07_readmission_prediction.ipynb`: Executed cleanly in `27m28s`.
- Verified `0` patient overlap, `0.00e+00` preprocessor parity diff, reproducible test PR-AUC `0.2191` and ROC-AUC `0.6753`, and successful CSV exports in `results/`.
