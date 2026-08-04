import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize

train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
target_col = 'rainfall'
id_col = 'id'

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
oof_lgb = np.zeros(len(X)); oof_xgb = np.zeros(len(X)); oof_cat = np.zeros(len(X))
test_lgb = np.zeros(len(X_test)); test_xgb = np.zeros(len(X_test)); test_cat = np.zeros(len(X_test))

for tr_idx, va_idx in skf.split(X, y):
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

    m_lgb = lgb.LGBMClassifier(objective='binary', n_estimators=300, learning_rate=0.03, num_leaves=31, random_state=42, verbose=-1)
    m_lgb.fit(X_tr, y_tr)
    oof_lgb[va_idx] = m_lgb.predict_proba(X_va)[:,1]
    test_lgb += m_lgb.predict_proba(X_test)[:,1] / 5

    m_xgb = xgb.XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=5, random_state=42, eval_metric='logloss')
    m_xgb.fit(X_tr, y_tr)
    oof_xgb[va_idx] = m_xgb.predict_proba(X_va)[:,1]
    test_xgb += m_xgb.predict_proba(X_test)[:,1] / 5

    # Aligned with tuned CatBoost parameters
    m_cat = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=7, auto_class_weights='Balanced', random_state=42, verbose=0)
    m_cat.fit(X_tr, y_tr)
    oof_cat[va_idx] = m_cat.predict_proba(X_va)[:,1]
    test_cat += m_cat.predict_proba(X_test)[:,1] / 5

print("Individual OOF AUCs:")
print(f"  LGBM:     {roc_auc_score(y, oof_lgb):.4f}")
print(f"  XGBoost:  {roc_auc_score(y, oof_xgb):.4f}")
print(f"  CatBoost: {roc_auc_score(y, oof_cat):.4f}")

# Optimize blend weights against OOF AUC
def neg_auc(w):
    w = np.abs(w) / np.sum(np.abs(w))
    blend = w[0]*oof_lgb + w[1]*oof_xgb + w[2]*oof_cat
    return -roc_auc_score(y, blend)

res = minimize(neg_auc, x0=[0.33,0.33,0.34], method='Nelder-Mead')
w_opt = np.abs(res.x) / np.sum(np.abs(res.x))
opt_auc = -res.fun

print(f"\nOriginal hand-picked blend (0.40/0.30/0.30) AUC: {roc_auc_score(y, 0.4*oof_lgb+0.3*oof_xgb+0.3*oof_cat):.4f}")
print(f"Optimized weights: LGBM={w_opt[0]:.3f}, XGB={w_opt[1]:.3f}, Cat={w_opt[2]:.3f}")
print(f"Optimized blend OOF AUC: {opt_auc:.4f}")
print(f"CatBoost alone AUC:      {roc_auc_score(y, oof_cat):.4f}")

np.savez('oof_arrays.npz', oof_lgb=oof_lgb, oof_xgb=oof_xgb, oof_cat=oof_cat,
         test_lgb=test_lgb, test_xgb=test_xgb, test_cat=test_cat, y=y.values)

