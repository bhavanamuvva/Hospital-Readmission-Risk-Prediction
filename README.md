# Hospital Readmission Risk Prediction (30-Day Diabetes Readmission)

> **Educational & Research Disclaimer:** This is an **educational machine learning project** built on a historical public dataset. It is **not** a clinically validated medical decision system and must **not** be used for real-world clinical diagnosis, treatment, or patient triage without prospective clinical validation and regulatory oversight.

---

## Project Objective

Predict whether an inpatient diabetes encounter will result in **hospital readmission within 30 days (`<30`)** of discharge, and rank patients by predicted risk so limited post-discharge follow-up resources (such as transitional care coordinators and nurse phone calls) can be prioritized toward the highest-risk discharges.

---

## Dataset Source

- **Dataset:** Diabetes 130-US Hospitals for Years 1999–2008 ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), Strack et al., 2014).
- **Local File:** `data/diabetic_data.csv`
- **Dimensions:** `101,766` inpatient encounters across `71,518` unique patients (`patient_nbr`) and `50` raw columns.
- **Target Variable (`readmitted_binary`):**
  - `1` (`readmitted == '<30'`): **11,357** encounters (**11.16%**)
  - `0` (`readmitted` in `{'>30', 'NO'}`): **90,409** encounters (**88.84%**)

---

## Repository Structure

```text
Hospital_Readmission_Risk_Prediction/
├── data/
│   └── diabetic_data.csv                  # Original UCI dataset (101,766 rows x 50 cols)
├── models/
│   ├── preprocessor.pkl                   # Fitted ColumnTransformer (8 numeric + 38 categorical -> 2,427 features)
│   ├── logistic_regression_model.pkl      # Saved baseline Logistic Regression model
│   └── final_readmission_model.pkl        # Saved ImbPipeline (Preprocessor + RandomOverSampler + Tuned RF)
├── notebooks/
│   ├── 01_eda.ipynb                       # Exploratory data analysis, missingness, patient grouping
│   ├── 02_preprocessing.ipynb             # Leakage-free StratifiedGroupKFold split & ColumnTransformer
│   ├── 03_baseline_model.ipynb            # Class-weighted Logistic Regression baseline
│   ├── 04_model_comparison.ipynb          # 6-model comparison (LR, KNN, DT, BernoulliNB, LinearSVC, RF)
│   ├── 04_model_comparisonipynb (1).ipynb # Original preserved Colab export (kept intact)
│   ├── 05_tuning_and_benchmark.ipynb      # 5-fold group CV, imbalance comparison & GridSearchCV tuning
│   ├── 06_final_evaluation.ipynb          # OOF validation threshold tuning, test evaluation & overfitting check
│   └── 07_readmission_prediction.ipynb    # Unseen sample & batch inference, risk tiers, CSV export
├── processed_data/
│   ├── X_train_processed.npz              # Sparse training matrix (81,413 x 2,427)
│   ├── X_test_processed.npz               # Sparse testing matrix (20,353 x 2,427)
│   ├── y_train.csv
│   └── y_test.csv
├── reference/
│   └── ML_Project.ipynb                   # Original reference EDA notebook
├── results/
│   ├── baseline_results.csv
│   ├── model_comparison_results.csv
│   ├── imbalance_cv_results.csv
│   ├── hyperparameter_tuning_results.csv
│   ├── final_model_results.csv
│   ├── confusion_matrix.csv
│   ├── threshold_validation_results.csv
│   ├── final_evaluation_summary.csv
│   ├── sample_patient_predictions.csv
│   └── batch_follow_up_prioritization.csv
├── .gitignore
├── PROJECT_AUDIT.md                       # Detailed ML engineering & data-leakage audit report
├── README.md
└── requirements.txt
```

---

## Machine Learning Pipeline

1. **Data Cleaning & Target Construction (`02_preprocessing.ipynb`):**
   - Replace `'?'` placeholders with `NaN`; drop `weight` (96.86% missing).
   - Map `readmitted == '<30'` to `1` and `{'>30', 'NO'}` to `0`.
   - Drop identifiers (`encounter_id`, `patient_nbr`) from feature matrix `X`, retaining `patient_nbr` as the grouping variable.
   - Cast `admission_type_id`, `discharge_disposition_id`, and `admission_source_id` to strings (`str`) before categorical encoding.
2. **Leakage-Free Patient-Grouped Split:**
   - `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `patient_nbr`.
   - Training set: `81,413` encounters (11.08% positive); Independent test set: `20,353` encounters (11.47% positive); **0 overlapping patients**.
3. **Feature Preprocessing (`ColumnTransformer` fit strictly on `X_train`):**
   - **Numeric (8 features):** `SimpleImputer(strategy='median')` → `StandardScaler()`
   - **Categorical (38 features):** `SimpleImputer(strategy='constant', fill_value='Unknown')` → `OneHotEncoder(handle_unknown='ignore')`
   - Output dimensionality: `2,427` sparse features.
4. **Imbalance Handling & Hyperparameter Tuning (`05_tuning_and_benchmark.ipynb`):**
   - All resampling (`RandomOverSampler`, `RandomUnderSampler`) wrapped inside `imblearn.pipeline.Pipeline` during 5-fold `StratifiedGroupKFold` CV on `X_train` only.
   - `GridSearchCV` scored by **`average_precision` (PR-AUC)** rather than accuracy.
   - Selected final model: `RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=5, min_samples_split=20, random_state=42)` with `RandomOverSampler(random_state=42)`.
5. **Validation Threshold Tuning & Final Evaluation (`06_final_evaluation.ipynb`):**
   - Thresholds swept on 5-fold Out-of-Fold (OOF) validation predictions inside `X_train`, keeping `X_test` untouched until final evaluation.
6. **Batch Inference & Resource Allocation (`07_readmission_prediction.ipynb`):**
   - Ranks unseen patient records by predicted 30-day readmission probability, assigns risk tiers (`Low`, `Moderate`, `High`, `Very High`), allocates constrained follow-up slots, and exports CSVs.

---

## Model Comparison & Actual Evaluation Results

### 1. Six-Model Comparison on Independent Test Set (`04_model_comparison.ipynb`)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** (`class_weight='balanced'`) | 0.6644 | 0.1855 | **0.5681** | **0.2797** | **0.6736** | **0.2140** |
| **Logistic Regression** (`class_weight='balanced'`) | 0.6658 | 0.1848 | 0.5613 | 0.2781 | 0.6612 | 0.2119 |
| **Linear SVM** (`class_weight='balanced'`) | 0.6589 | 0.1805 | 0.5578 | 0.2728 | 0.6536 | 0.2031 |
| **Naive Bayes (`BernoulliNB`)** | 0.8689 | **0.2785** | 0.0900 | 0.1360 | 0.6625 | 0.1983 |
| **Decision Tree** (`class_weight='balanced'`) | 0.6110 | 0.1583 | 0.5540 | 0.2462 | 0.6071 | 0.1744 |
| **KNN** (`k=5, distance`) | **0.8755** | 0.2116 | 0.0313 | 0.0545 | 0.5644 | 0.1452 |

*(Note: KNN and BernoulliNB achieve high raw accuracy by heavily predicting the majority negative class while missing >90% of 30-day readmissions.)*

### 2. Imbalance Strategy 5-Fold Group CV on `X_train` (`05_tuning_and_benchmark.ipynb`)

| Strategy | Recall (Mean ± Std) | F1 (Mean ± Std) | ROC-AUC (Mean ± Std) | PR-AUC (Mean ± Std) |
|---|---:|---:|---:|---:|
| **Random Oversampling** | 0.5714 ± 0.0125 | **0.2746 ± 0.0087** | **0.6745 ± 0.0071** | **0.2109 ± 0.0096** |
| **Class Weighted RF** | 0.5559 ± 0.0072 | 0.2708 ± 0.0070 | 0.6704 ± 0.0070 | 0.2039 ± 0.0091 |
| **Random Undersampling** | **0.6305 ± 0.0117** | 0.2653 ± 0.0071 | 0.6674 ± 0.0070 | 0.2003 ± 0.0078 |

### 3. Final Tuned Model (`Tuned Random Forest + Random Oversampling`, `06_final_evaluation.ipynb`)

| Split / Threshold Setting | Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train (Default) | 0.50 | 0.6968 | 0.2258 | 0.7147 | 0.3432 | 0.7862 | 0.3842 |
| 5-Fold OOF Validation (Default) | 0.50 | 0.6815 | 0.1838 | 0.5445 | 0.2748 | 0.6747 | 0.2103 |
| **Independent Test (Default)** | **0.50** | **0.6666** | **0.1876** | **0.5724** | **0.2825** | **0.6753** | **0.2191** |
| 5-Fold OOF Validation (Val F1-Opt) | 0.51 | 0.7237 | 0.1966 | 0.4839 | 0.2796 | 0.6747 | 0.2103 |
| **Independent Test (Val F1-Opt)** | **0.51** | **0.7100** | **0.1997** | **0.5086** | **0.2868** | **0.6753** | **0.2191** |
| Independent Test (High-Recall) | 0.47 | 0.5353 | 0.1621 | 0.7322 | 0.2654 | 0.6753 | 0.2191 |

- **Default `0.50` Test Confusion Matrix (`n = 20,353`):** TN = `12,232`, FP = `5,787`, FN = `998`, TP = `1,336`.
- **Risk Decile Lift on Independent Test Set:** Actual 30-day readmission rate rises monotonically from **3.44%** in lowest-risk decile `D1` (`0.30x` baseline) to **26.47%** in highest-risk decile `D10` (**`2.31x`** lift over the `11.47%` baseline).

---

## Execution Instructions

1. **Create/activate a Python environment** (tested on Python 3.13.1) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch Jupyter and execute notebooks sequentially** from `notebooks/` (or execute via `nbconvert` from project root):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/03_baseline_model.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/04_model_comparison.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/05_tuning_and_benchmark.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/06_final_evaluation.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/07_readmission_prediction.ipynb
   ```

---

## Limitations & Future Improvements

- **Probability Calibration & Range:** `RandomOverSampler` shifts predicted probabilities into `[0.24, 0.66]`. Post-hoc probability calibration (isotonic/Platt scaling on OOF validation data) would produce well-calibrated risk probabilities in `[0, 1]`.
- **Mild-to-Moderate Overfitting:** Train ROC-AUC (`0.7862`) exceeds Test ROC-AUC (`0.6753`) due to `max_depth=20` with duplicated oversampled rows. Gradient-boosted trees (`HistGradientBoostingClassifier`, LightGBM, XGBoost) with regularization and class weights could improve PR-AUC and calibration.
- **High-Cardinality Raw ICD-9 Codes & Domain Cleaning:** `diag_1`, `diag_2`, `diag_3` contain ~700+ raw ICD-9 codes one-hot encoded without clinical grouping (e.g., grouping into 9–18 clinical categories). Additionally, ~1,652 encounters have expired/hospice discharge codes (`discharge_disposition_id` in `{11, 19, 20}` with zero readmissions) that future clinical iterations should filter before modeling.
- **Input Schema Sensitivity:** `admission_type_id`, `discharge_disposition_id`, and `admission_source_id` are integers in the raw CSV and must be cast to `str` before transformation; `07_readmission_prediction.ipynb` enforces this automatically via `prepare_patient_records()`.
