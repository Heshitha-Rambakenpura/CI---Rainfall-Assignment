import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

print("=== 1. PREPARING DATA ===")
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

features = [col for col in train_fe.columns if col not in [id_col, target_col]]
X = train_fe[features]
y = train_fe[target_col]
X_test = test_fe[features]

print(f"Features ({len(features)}): {features}")

print("\n=== 2. TRAINING TRIPLE ENSEMBLE (LGBM + XGBoost + CatBoost) ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(train_fe))
oof_xgb = np.zeros(len(train_fe))
oof_cat = np.zeros(len(train_fe))

test_lgb = np.zeros(len(test_fe))
test_xgb = np.zeros(len(test_fe))
test_cat = np.zeros(len(test_fe))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

    # 1. LightGBM
    model_lgb = lgb.LGBMClassifier(
        objective='binary', n_estimators=300, learning_rate=0.03,
        num_leaves=31, random_state=42, verbose=-1
    )
    model_lgb.fit(X_tr, y_tr)
    oof_lgb[val_idx] = model_lgb.predict_proba(X_va)[:, 1]
    test_lgb += model_lgb.predict_proba(X_test)[:, 1] / skf.n_splits

    # 2. XGBoost
    model_xgb = xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.03, max_depth=5,
        random_state=42, eval_metric='logloss'
    )
    model_xgb.fit(X_tr, y_tr)
    oof_xgb[val_idx] = model_xgb.predict_proba(X_va)[:, 1]
    test_xgb += model_xgb.predict_proba(X_test)[:, 1] / skf.n_splits

    # 3. CatBoost (Aligned with optimized parameters)
    model_cat = CatBoostClassifier(
        iterations=600, learning_rate=0.03, depth=7,
        auto_class_weights='Balanced', random_state=42, verbose=0
    )
    model_cat.fit(X_tr, y_tr)
    oof_cat[val_idx] = model_cat.predict_proba(X_va)[:, 1]
    test_cat += model_cat.predict_proba(X_test)[:, 1] / skf.n_splits

# Blend probabilities (40% LGB, 30% XGB, 30% CatBoost)
oof_blend = 0.40 * oof_lgb + 0.30 * oof_xgb + 0.30 * oof_cat
test_blend = 0.40 * test_lgb + 0.30 * test_xgb + 0.30 * test_cat

blend_auc = roc_auc_score(y, oof_blend)
blend_logloss = log_loss(y, oof_blend)
blend_acc = accuracy_score(y, (oof_blend >= 0.5).astype(int))

print("\n=== ENSEMBLE CROSS-VALIDATION RESULTS ===")
print(f"LGBM CV ROC-AUC:      {roc_auc_score(y, oof_lgb):.4f}")
print(f"XGBoost CV ROC-AUC:   {roc_auc_score(y, oof_xgb):.4f}")
print(f"CatBoost CV ROC-AUC:  {roc_auc_score(y, oof_cat):.4f}")
print(f"----------------------------------------")
print(f"BLENDED ENSEMBLE AUC:      {blend_auc:.4f}")
print(f"BLENDED ENSEMBLE Log Loss: {blend_logloss:.4f}")
print(f"BLENDED ENSEMBLE Accuracy: {blend_acc:.4f}")

print("\n=== 3. SAVING FINAL SUBMISSION & MODEL ARTIFACT ===")
os.makedirs("submissions", exist_ok=True)
os.makedirs("model_artifacts", exist_ok=True)

# Save Ensemble Submission
sub_path = "submissions/submission_ensemble_blend.csv"
submission = pd.DataFrame({
    id_col: test_df[id_col],
    target_col: test_blend
})
submission.to_csv(sub_path, index=False)
print(f"Saved Submission to: {sub_path}")

# Retrain final production model on full dataset for App Deployment
print("\nTraining final production CatBoost model on full dataset for App Deployment...")
final_model = CatBoostClassifier(
    iterations=600, learning_rate=0.03, depth=7,
    auto_class_weights='Balanced', random_state=42, verbose=0
)
final_model.fit(X, y)

artifact_path = "model_artifacts/final_rainfall_model.pkl"
joblib.dump({
    'model': final_model,
    'features': features
}, artifact_path)

print(f"Production model successfully exported to: {artifact_path}")
print("\n=== COMPLETE ===")