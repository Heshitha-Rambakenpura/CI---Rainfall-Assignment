import os
import sys

print("--- STARTING ENHANCED EDA SCRIPT ---")

train_path = "data/train.csv"
test_path = "data/test.csv"

if not os.path.exists(train_path):
    print(f"ERROR: Cannot find '{train_path}'. Please ensure train.csv is in the workspace root.")
    sys.exit(1)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("eda_outputs", exist_ok=True)

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"\n[+] Train Shape: {train_df.shape}")
print(f"[+] Test Shape:  {test_df.shape}\n")

print("=== COLUMNS & DATA TYPES ===")
print(train_df.dtypes)

# Detect target column
target_cols = [c for c in train_df.columns if c not in test_df.columns]
if target_cols:
    target_col = target_cols[0]
    print(f"\n[+] Target Column Detected: '{target_col}'")
    print("\nTarget Class Distribution (%):")
    print(train_df[target_col].value_counts(normalize=True) * 100)

    # Plot 1: Target Class Imbalance
    plt.figure(figsize=(6, 4))
    sns.countplot(data=train_df, x=target_col, hue=target_col, palette='Blues_d', legend=False)
    plt.title(f'Target Variable Distribution ({target_col})')
    plt.savefig('eda_outputs/01_target_distribution.png', dpi=300)
    plt.close()
    print("Saved: eda_outputs/01_target_distribution.png")

# Check Missing Values
missing = train_df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if not missing.empty:
    plt.figure(figsize=(10, 5))
    missing.plot(kind='bar', color='crimson')
    plt.title('Missing Values Count per Feature')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('eda_outputs/02_missing_values.png', dpi=300)
    plt.close()
    print("Saved: eda_outputs/02_missing_values.png")
else:
    print("[+] No missing values found in train.csv.")

# Plot 2: Correlation Heatmap
plt.figure(figsize=(10, 8))
numeric_df = train_df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('eda_outputs/02_correlation_heatmap.png', dpi=300)
plt.close()
print("Saved: eda_outputs/02_correlation_heatmap.png")

# Plot 3: Key Numerical Features Distribution
key_features = ['maxtemp', 'temparature', 'humidity', 'pressure', 'dewpoint']
existing_key_features = [f for f in key_features if f in train_df.columns]

if existing_key_features:
    train_df[existing_key_features].hist(bins=30, figsize=(12, 8), color='skyblue', edgecolor='black')
    plt.suptitle('Distribution of Key Weather Features', fontsize=16)
    plt.tight_layout()
    plt.savefig('eda_outputs/03_key_features_distribution.png', dpi=300)
    plt.close()
    print("Saved: eda_outputs/03_key_features_distribution.png")

print("\n=== EDA STEP COMPLETE ===")