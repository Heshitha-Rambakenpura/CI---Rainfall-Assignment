# Computational Intelligence for Rainfall Prediction

A machine learning pipeline and deployed Streamlit application for Kaggle's **Rainfall Dataset** competition (a community-hosted rerun of Playground Series - Season 5, Episode 3, "Binary Prediction with a Rainfall Dataset").

The project trains and compares seven modelling approaches (Random Forest, LightGBM, XGBoost, CatBoost, a hand-picked and an optimised ensemble blend, logistic regression, and a Keras neural network) for binary next-day rainfall classification, selects the best-performing model via out-of-fold blend-weight optimisation, and packages it into a live inference web app.

**Kaggle competition:** https://www.kaggle.com/competitions/rainfall-dataset

---

## Project Structure

| File | Purpose |
|---|---|
| `01_eda.py` | Loads train/test data, reports shape/dtypes, plots target distribution and missing values |
| `02_baseline_model.py` | Random Forest baseline on raw features, 5-fold stratified CV, first Kaggle submission |
| `03_lightgbm_feature_engineering.py` | Adds engineered features; trains LightGBM with early stopping |
| `04_ensemble_and_export.py` | Trains LightGBM + XGBoost + CatBoost per fold; hand-picked blend; exports an interim model |
| `05_optimize_blend.py` | Solves for optimal ensemble blend weights via Nelder-Mead; saves `oof_arrays.npz` |
| `06_finalize_catboost.py` | Refits CatBoost on 100% of training data for deployment; builds the final Kaggle submission |
| `07_xgboost.py` | Standalone XGBoost model and submission, for comparison |
| `08_neural_network.py` | Keras/TensorFlow MLP (32-16-1, dropout), 5-fold CV with early stopping |
| `09_logistic_regression.py` | Standardised, feature-engineered logistic regression baseline |
| `app.py` | Streamlit inference application: loads the trained model, recomputes engineered features, serves live predictions |

---

## Software & Library Requirements

- **Python 3.10+**
- Core libraries (see `requirements.txt` for exact versions):
  - `pandas`, `numpy` - data handling
  - `matplotlib`, `seaborn` - visualisation
  - `scikit-learn` - Random Forest, Logistic Regression, cross-validation, metrics, preprocessing
  - `lightgbm`, `xgboost`, `catboost` - gradient-boosted tree ensembles
  - `tensorflow` (Keras) - neural network model
  - `scipy` - blend-weight optimisation (`scipy.optimize.minimize`)
  - `joblib` - model serialisation
  - `streamlit` - web application deployment

---

## Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the competition data**
   The dataset is **not included** in this repository (per competition rules). Download `train.csv`, `test.csv` and `sample_submission.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/rainfall-dataset) and place them in a `data/` folder in the project root:
   ```
   data/
     train.csv
     test.csv
     sample_submission.csv
   ```
   (Requires a Kaggle account and acceptance of the competition rules.)

---

## Execution Instructions

Run the scripts in numerical order from the project root - each stage depends on outputs from the previous one:

```bash
python 01_eda.py                             # exploratory data analysis + plots
python 02_baseline_model.py                  # Random Forest baseline
python 03_lightgbm_feature_engineering.py    # LightGBM + engineered features
python 04_ensemble_and_export.py             # LGBM + XGBoost + CatBoost ensemble
python 05_optimize_blend.py                  # optimises blend weights -> oof_arrays.npz
python 06_finalize_catboost.py               # final CatBoost model -> model_artifacts/final_rainfall_model.pkl
python 07_xgboost.py                         # standalone XGBoost comparison
python 08_neural_network.py                  # Keras MLP comparison
python 09_logistic_regression.py             # logistic regression comparison
```

**Note:** `06_finalize_catboost.py` requires `oof_arrays.npz` produced by `05_optimize_blend.py` to have already been run.

### Running the web application

Once `06_finalize_catboost.py` has produced `model_artifacts/final_rainfall_model.pkl`:

```bash
streamlit run app.py
```

This opens the app in your browser. Enter the eleven weather measurements and click "Calculate Rainfall Probability" to get a live prediction with a Low/Moderate/High risk banding.

---

## Additional Information

- **Kaggle competition link:** https://www.kaggle.com/competitions/rainfall-dataset
- **Dataset:** Excluded from this repository per the assignment brief and competition rules. Must be downloaded directly from Kaggle (see Installation Steps above).
- **Submissions:** Generated CSV files are written to a local `submissions/` folder (not tracked in the repository).
- **Trained model artifact:** `model_artifacts/final_rainfall_model.pkl` is produced by running the pipeline above; it is required for `app.py` to run.
