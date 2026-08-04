import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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

# Logistic Regression can't handle NaN like the tree models can
# (test set has 1 missing 'winddirection' value) -> median-impute using TRAIN stats only
X_test = X_test.fillna(X.median())

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_lr = np.zeros(len(X))
test_lr = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

    scaler = StandardScaler().fit(X_tr)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(scaler.transform(X_tr), y_tr)

    oof_lr[va_idx] = model.predict_proba(scaler.transform(X_va))[:, 1]
    test_lr += model.predict_proba(scaler.transform(X_test))[:, 1] / 5

auc = roc_auc_score(y, oof_lr)
print(f"Logistic Regression CV ROC-AUC: {auc:.4f}")
print(f"Logistic Regression Log Loss:   {log_loss(y, oof_lr):.4f}")

submission = pd.DataFrame({id_col: test_df[id_col], target_col: test_lr})
submission.to_csv('submissions/submission_logistic_regression.csv', index=False)
print("Saved submissions/submission_logistic_regression.csv")