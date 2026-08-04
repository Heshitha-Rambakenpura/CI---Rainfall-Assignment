import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
import xgboost as xgb

os.makedirs("submissions", exist_ok=True)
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

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_xgb = np.zeros(len(X))
test_xgb = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

    model = xgb.XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=5,
                               random_state=42, eval_metric='logloss')
    model.fit(X_tr, y_tr)
    oof_xgb[va_idx] = model.predict_proba(X_va)[:, 1]
    test_xgb += model.predict_proba(X_test)[:, 1] / 5

auc = roc_auc_score(y, oof_xgb)
print(f"XGBoost (standalone) CV ROC-AUC: {auc:.4f}")
print(f"XGBoost (standalone) Log Loss:   {log_loss(y, oof_xgb):.4f}")

submission = pd.DataFrame({id_col: test_df[id_col], target_col: test_xgb})
submission.to_csv('submissions/submission_xgboost.csv', index=False)
print("Saved submissions/submission_xgboost.csv")