# Breast Cancer Classification & Automated Model CI Gate

An end-to-end Machine Learning classification system for breast tumor diagnosis (**Malignant** vs. **Benign**) paired with an automated **Continuous Integration (CI) Model Quality Gate** powered by GitHub Actions and Pytest.

Rather than implementing a complex, full-scale MLOps infrastructure, this project focuses specifically on **practical ML Engineering fundamentals** and **CI-driven model governance**, ensuring that any candidate model pushed to the repository must demonstrably outperform the current production champion before being accepted.

## Tech Stack

| Layer / Domain | Technologies | Purpose |
| :--- | :--- | :--- |
| **Core Language** | Python 3.10+ | Primary programming language across training, testing, and inference |
| **Machine Learning & Data** | Scikit-Learn, Pandas, NumPy | Data preprocessing, correlation filtering, modular `Pipeline`, and model tuning |
| **Model Serialization** | Joblib | Exporting trained pipelines and selected feature schemas (`.joblib`) |
| **Experimentation & EDA** | Google Colab, Matplotlib, Seaborn | Interactive model prototyping and feature correlation heatmap analysis |
| **Web Application & UI** | Streamlit | Interactive clinical web interface for real-time tumor risk prediction |
| **CI/CD & Automated Testing** | GitHub Actions, Pytest | Automated Champion vs. Challenger validation gate on every push to `main` |

## System Architecture & CI Workflow

The system decouples experimentation from automated validation and user-facing inference:

```text
┌──────────────────────────────────────────────────────────────────────┐
│ 1. ML ENGINEERING (Google Colab)                                     │
│    • Stratified Train/Test Split (for prevent Data Leakage)          │
│    • Correlation Filtering (|r| > 0.95 → 30 down to 23 features)     │
│    • Modular Pipelines + RandomizedSearchCV (F1-Macro Optimization)  │
│    • Artifact Serialization (.joblib)                                │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ Export Artifacts to models/
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 2. CONFIGURATION & VERSION CONTROL (IDE)                             │
│    • Select candidate model via ACTIVE_MODEL_PATH in config.py       │
│    • Commit & push changes to the `main` branch                      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ Trigger GitHub Actions
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 3. AUTOMATED MODEL CI GATE (.github/workflows/ci.yml)                │
│    • Execute `pytest test_model.py` against `data/test_data.csv`     │
│    • Verify output integrity (binary class 0 or 1)                   │
│    • Compare Challenger F1-Macro vs. Champion baseline (metrics.json)│
│                                                                      │
│    ├── [Challenger < Champion] ──► CI FAILS (Regression Blocked)     │
│    └── [Challenger ≥ Champion] ──► CI PASSES (Auto-update JSON)      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ Validated Model Artifact
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 4. INFERENCE (Streamlit)                                             │
│    • Loads validated pipeline & 23 selected features dynamically     │
│    • Provides real-time diagnostic predictions from lab parameters   │
└──────────────────────────────────────────────────────────────────────┘
```

## Machine Learning Engineering Methodology

### 1. Dataset & Data Leakage Prevention

* **Dataset:** Scikit-Learn Breast Cancer Wisconsin Diagnostic Dataset (`load_breast_cancer`), comprising **569 samples** and **30 numerical features** computed from digitized images of fine needle aspirate (FNA) breast masses.

* **Strict Splitting Protocol:** An **80/20 stratified split** (`random_state=42`) is performed at the very beginning of the workflow. All subsequent statistical analyses, feature filtering, and scaling operations are fitted strictly on `X_train` to prevent data leakage into the evaluation set.

### 2. Correlation-Based Feature Selection

To eliminate multicollinearity and reduce input dimensionality for the clinical UI, pairwise Pearson correlation is computed on `X_train`. Seven redundant features exceeding the threshold of |r| > 0.95 are removed:

* **Dropped Features (7):** `mean perimeter`, `mean area`, `perimeter error`, `area error`, `worst radius`, `worst perimeter`, `worst area`

* **Retained Features (23):** Serialized into `models/fitur_model.joblib` to enforce strict schema alignment between training, CI testing, and Streamlit inference.

### 3. Modular Pipelines & Efficient Hyperparameter Tuning

* **Scikit-Learn Pipelines:** Preprocessing (`StandardScaler`) and estimators are encapsulated inside `sklearn.pipeline.Pipeline` objects to guarantee reproducible transformations and prepare the codebase for future MLOps scaling.

* **RandomizedSearchCV:** Used with **5-Fold Cross-Validation** optimizing **`f1_macro`** instead of exhaustive `GridSearchCV`, achieving high predictive performance while significantly reducing compute overhead.

### 4. Model Benchmark & Evaluation Results

Two candidate classifiers were tuned and evaluated on the isolated 20% test set (n = 114):

| Model Architecture | Best Hyperparameters | CV F1-Macro | Test F1-Macro | Malignant Recall | Benign Recall | Test Accuracy | 
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | 
| **Logistic Regression** (`logreg_cancer.joblib`) | `C=0.6158`, `penalty='l2'`, `solver='liblinear'` | `0.9717` | **`0.9719`** | **`0.98`** | `0.97` | **`97.37%`** | 
| **Random Forest** (`ranforest_cancer.joblib`) | `n_estimators=100`, `max_depth=10`, `min_samples_split=5` | `0.9524` | `0.9619` | `0.93` | **`0.99`** | `96.49%` | 

> **Clinical Takeaway:** In medical screening, minimizing *False Negatives* (failing to detect a malignant tumor) is critical. Logistic Regression achieves a superior **0.98 Recall on Malignant cases** alongside the highest overall **F1-Macro (`0.9719`)**, making it the optimal production model.

## Champion vs. Challenger CI Simulation

This repository demonstrates how a **CI Model Quality Gate** prevents model performance regression in production through manual model promotion in `config.py`:

1. **Initial Baseline (`metrics.json` = `0.85`):**
   The repository starts with a baseline benchmark of `0.85` and `ACTIVE_MODEL_PATH = 'models/ranforest_cancer.joblib'` in `config.py`.

2. **Promoting Random Forest (`0.9619` vs. `0.85` == PASS):**
   Pushing Random Forest triggers GitHub Actions (`ci.yml`). Because `0.9619 >= 0.85`, Pytest passes and the CI bot automatically updates `metrics.json` to `0.9619` (`[skip ci]`).

3. **Promoting Logistic Regression (`0.9719` vs. `0.9619` == PASS):**
   Updating `ACTIVE_MODEL_PATH = 'models/logreg_cancer.joblib'` in `config.py` and pushing to `main` passes the quality gate (`0.9719 >= 0.9619`), promoting Logistic Regression to the new champion in `metrics.json`.

4. **Testing Regression Protection (`0.9619` vs. `0.9719` == FAIL):**
   Attempting to revert `ACTIVE_MODEL_PATH` back to `models/ranforest_cancer.joblib` and pushing causes `test_champion_vs_challenger()` in `test_model.py` to raise an assertion error, **blocking the pipeline** because the candidate underperforms the current champion.

*(Note: Because GitHub Actions commits updated `metrics.json` directly to `main` upon a successful run, always run `git pull` locally before pushing a subsequent candidate model.)*

## Repository Structure

```text
CANCER-MLOPS/
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions CI workflow (Pytest + auto-commit metrics)
├── data/
│   └── test_data.csv               # Isolated 23-feature test dataset for automated CI evaluation
├── models/
│   ├── fitur_model.joblib          # List of 23 selected feature names post-correlation filtering
│   ├── logreg_cancer.joblib        # Serialized Logistic Regression pipeline (F1-Macro: 0.9719)
│   └── ranforest_cancer.joblib     # Serialized Random Forest pipeline (F1-Macro: 0.9619)
├── .gitignore                      # Git ignore rules (virtual environments, cache files)
├── app.py                          # Streamlit web application for real-time tumor prediction
├── config.py                       # Centralized model and feature artifact path configuration
├── metrics.json                    # Persistent Champion F1-Macro score tracker
├── requirements.txt                # Project Python dependencies
└── test_model.py                   # Pytest suite for Champion vs. Challenger & output checks
```
