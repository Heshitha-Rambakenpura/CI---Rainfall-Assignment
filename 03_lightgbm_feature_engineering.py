import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

print("=== 1. LOADING DATA & FEATURE ENGINEERING ===")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

target_col = 'rainfall'
id_col = 'id'

def add_weather_features(df):
    df = df.copy()
    # 1. Diurnal Temperature Range
    df['temp_range'] = df['maxtemp'] - df['mintemp']

    # 2. Dewpoint Depression (Lower = closer to 100% relative humidity/rain)
    df['dew_spread'] = df['temparature'] - df['dewpoint']

    # 3. Cloud Cover & Humidity Interaction Index
    df['cloud_humidity_idx'] = (df['cloud'] / 100.0) * (df['humidity'] / 100.0)

    # 4. Sunshine Deficit (High clouds + low sunshine = precipitation)
    df['sunshine_cloud_ratio'] = df['sunshine'] / (df['cloud'] + 1.0)

    # 5. Cyclical Encoding for 'day' feature (assuming 365-day cycle)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 365.0)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 365.0)

    return df

train_fe = add_weather_features(train_df)
test_fe = add_weather_features(test_df)

features = [col for col in train_fe.columns if col not in [id_col, target_col]]
X = train_fe[features]
y = train_fe[target_col]
X_test = test_fe[features]

print(f"Total features after Feature Engineering: {len(features)}")

print("\n=== 2. TRAINING LIGHTGBM WITH 5-FOLD CV ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_preds_lgb = np.zeros(len(train_fe))
test_preds_lgb = np.zeros(len(test_fe))

# LightGBM hyperparameter config
lgb_params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'n_estimators': 300,
    'learning_rate': 0.03,
    'num_leaves': 31,
    'random_state': 42,
    'verbose': -1
}

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
    )

    val_probs = model.predict_proba(X_va)[:, 1]
    oof_preds_lgb[val_idx] = val_probs

    fold_auc = roc_auc_score(y_va, val_probs)
    print(f"Fold {fold+1} ROC-AUC: {fold_auc:.4f}")

    test_preds_lgb += model.predict_proba(X_test)[:, 1] / skf.n_splits

cv_auc = roc_auc_score(y, oof_preds_lgb)
cv_logloss = log_loss(y, oof_preds_lgb)
cv_acc = accuracy_score(y, (oof_preds_lgb >= 0.5).astype(int))

print("\n=== LIGHTGBM + FEATURE ENGINEERING RESULTS ===")
print(f"Overall CV ROC-AUC:  {cv_auc:.4f}  (Baseline was 0.8781)")
print(f"Overall CV Log Loss: {cv_logloss:.4f}  (Baseline was 0.4123)")
print(f"Overall CV Accuracy: {cv_acc:.4f}  (Baseline was 0.8607)")

print("\n=== 3. SAVING SUBMISSION #2 ===")
os.makedirs("submissions", exist_ok=True)
sub_path = "submissions/submission_lgb_fe.csv"

submission = pd.DataFrame({
    id_col: test_df[id_col],
    target_col: test_preds_lgb
})
submission.to_csv(sub_path, index=False)
print(f"Saved submission #2 to: {sub_path}")