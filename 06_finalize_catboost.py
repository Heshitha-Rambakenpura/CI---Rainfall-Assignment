import os, joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from catboost import CatBoostClassifier

# Load data directly from root (updated path from 'data/' to current directory based on your environment)
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
target_col, id_col = 'rainfall', 'id'

def add_weather_features(df):
    df = df.copy()
    df['temp_range'] = df['maxtemp'] - df['mintemp']
    df['dew_spread'] = df['temparature'] - df['dewpoint']
    df['cloud_humidity_idx'] = (df['cloud'] / 100.0) * (df['humidity'] / 100.0)
    df['sunshine_cloud_ratio'] = df['sunshine'] / (df['cloud'] + 1.0)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 365.0)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 365.0)
    return df

train_fe = add_weather_features(train_df)
test_fe = add_weather_features(test_df)
features = [c for c in train_fe.columns if c not in [id_col, target_col]]
X, y, X_test = train_fe[features], train_fe[target_col], test_fe[features]

# Create validation split to prevent blind training and enable early stopping
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Optimized CatBoost Classifier configuration with validation, class balancing, and increased capacity
final_model = CatBoostClassifier(
    iterations=2000,
    learning_rate=0.03,
    depth=7,
    auto_class_weights='Balanced',
    eval_metric='AUC',
    random_seed=42,
    verbose=100
)

print("Training CatBoost with Validation Set and Early Stopping...")
final_model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    early_stopping_rounds=50,
    verbose=200
)

# Evaluate validation performance
y_pred = final_model.predict(X_val)
y_pred_proba = final_model.predict_proba(X_val)[:, 1]
print("\nValidation Report:")
print(classification_report(y_val, y_pred))
print(f"Validation AUC Score: {roc_auc_score(y_val, y_pred_proba):.4f}")

# Save updated model artifact for the Streamlit app
os.makedirs("model_artifacts", exist_ok=True)
joblib.dump({'model': final_model, 'features': features}, "model_artifacts/final_rainfall_model.pkl")
print("Saved CatBoost production model to model_artifacts/final_rainfall_model.pkl")

# Generate updated submission using the newly improved model predictions on the test set
test_preds_proba = final_model.predict_proba(X_test)[:, 1]
submission = pd.DataFrame({
    id_col: test_df[id_col],
    target_col: (test_preds_proba >= 0.5).astype(int)
})
os.makedirs("submissions", exist_ok=True)
submission.to_csv("submissions/submission_catboost_final.csv", index=False)
print("Saved submissions/submission_catboost_final.csv")
print(submission.head())