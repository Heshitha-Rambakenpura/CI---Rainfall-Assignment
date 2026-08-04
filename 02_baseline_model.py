import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

print("=== 1. LOADING DATA ===")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

target_col = 'rainfall'
id_col = 'id'

# Feature matrix X and target y
features = [col for col in train_df.columns if col not in [id_col, target_col]]
X = train_df[features].copy()
y = train_df[target_col].copy()
X_test = test_df[features].copy()

# Impute missing values with median if any exist
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
X_test_imputed = imputer.transform(X_test)

print(f"Features trained on ({len(features)}): {features}")

print("\n=== 2. TRAINING BASELINE MODEL (Random Forest with 5-Fold CV) ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_preds = np.zeros(len(train_df))
test_preds = np.zeros(len(test_df))

for fold, (train_idx, val_idx) in enumerate(skf.split(X_imputed, y)):
    X_train_fold, y_train_fold = X_imputed[train_idx], y.iloc[train_idx]
    X_val_fold, y_val_fold = X_imputed[val_idx], y.iloc[val_idx]

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_fold, y_train_fold)

    # Predict probabilities for class 1
    val_probs = model.predict_proba(X_val_fold)[:, 1]
    oof_preds[val_idx] = val_probs

    fold_auc = roc_auc_score(y_val_fold, val_probs)
    print(f"Fold {fold+1} ROC-AUC: {fold_auc:.4f}")

    # Accumulate test set predictions
    test_preds += model.predict_proba(X_test_imputed)[:, 1] / skf.n_splits

cv_auc = roc_auc_score(y, oof_preds)
cv_logloss = log_loss(y, oof_preds)
cv_acc = accuracy_score(y, (oof_preds >= 0.5).astype(int))

print("\n=== BASELINE CROSS-VALIDATION RESULTS ===")
print(f"Overall CV ROC-AUC:  {cv_auc:.4f}")
print(f"Overall CV Log Loss: {cv_logloss:.4f}")
print(f"Overall CV Accuracy: {cv_acc:.4f}")

print("\n=== 3. GENERATING SUBMISSION FILE ===")
os.makedirs("submissions", exist_ok=True)

# Prepare Kaggle submission
submission = pd.DataFrame({
    id_col: test_df[id_col],
    target_col: test_preds  # or (test_preds >= 0.5).astype(int) depending on evaluation metric
})

sub_path = "submissions/submission_baseline_rf.csv"
submission.to_csv(sub_path, index=False)

print(f"Saved baseline submission file to: {sub_path}")
print(submission.head())